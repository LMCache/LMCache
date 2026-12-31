// SPDX-License-Identifier: Apache-2.0
#![allow(unknown_lints)]

//! Raw block device I/O extension for LMCache.
//! Provides direct block device access with optional O_DIRECT support.
//!
//! Design notes (for reviewers unfamiliar with Rust / Linux I/O):
//! - This module exposes a very small surface to Python via PyO3.
//! - We wrap Linux `pread` / `pwrite` on a file descriptor opened from a
//!   block device (e.g., /dev/nvmeXnY) or a regular file (for tests).
//! - When O_DIRECT is enabled, Linux requires aligned offsets and I/O sizes.
//!   If Python buffers are aligned, we use them directly; otherwise we fallback
//!   to a bounce buffer (aligned via `posix_memalign`) for safety.
//! - For io_uring case a dedicated worker thread drives the io_uring
//!   submission/completion loop. All alignment checks are performed before
//!   enqueuing; violations result in an immediate Python `ValueError`.

use pyo3::exceptions::{
    PyDeprecationWarning, PyMemoryError, PyOSError, PyRuntimeError, PyTimeoutError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::PyAny;
use std::collections::{HashMap, VecDeque};
use std::ffi::CString;
use std::io;
use std::os::unix::io::RawFd;
use std::slice;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use io_uring::opcode;
use io_uring::types::Fd;

mod align;
mod aligned_buf;
mod device;
mod error;

use align::round_up;
use aligned_buf::AlignedBuf;
use device::Device;
use error::DeviceError;
mod uring;

use uring::{IoCompletion, IoUringWrapper, UringEngine};
mod posix;
mod sys;

use posix::{fd_size_bytes, is_character_device, FdGuard};
use sys::{
    check_nvme_ioctl_result, os_err, NvmeIdNs, NvmeUringCmd, NVME_ADMIN_IDENTIFY,
    NVME_IDENTIFY_CNS_NS, NVME_IOCTL_ADMIN_CMD, NVME_IOCTL_ID, NVME_IOCTL_IO_CMD,
    NVME_IO_MGMT_RECV, NVME_IO_READ, NVME_IO_WRITE, NVME_URING_CMD_IO,
};

impl From<DeviceError> for PyErr {
    fn from(err: DeviceError) -> Self {
        device_error_to_pyerr(err)
    }
}

fn device_error_to_pyerr(err: DeviceError) -> PyErr {
    match err {
        DeviceError::Io { errno, message } => PyOSError::new_err((errno, message)),
        DeviceError::Runtime(message) => PyRuntimeError::new_err(message),
        DeviceError::Value(message) => PyValueError::new_err(message),
        DeviceError::NvmeStatus { status, message } => PyOSError::new_err((status, message)),
        DeviceError::NvmeUnrecoveredRead { status, message } => {
            NvmeUnrecoveredReadError::new_err((status, message))
        }
    }
}

// Buffer protocol flags (from CPython C-API).
const PYBUF_WRITABLE: i32 = 0x0001; // buffer must be writable
const PYBUF_ND: i32 = 0x0008; // request N-dimensional buffer
const PYBUF_STRIDES: i32 = 0x0010 | PYBUF_ND; // request strides info
const PYBUF_ANY_CONTIGUOUS: i32 = 0x0080 | PYBUF_STRIDES; // accept any contiguous layout

// O_DIRECT is Linux-only; define a no-op fallback for other platforms.
#[cfg(target_os = "linux")]
const O_DIRECT: i32 = libc::O_DIRECT;
#[cfg(not(target_os = "linux"))]
const O_DIRECT: i32 = 0;
const RING_SIZE: usize = 256;
const MAX_FIXED_BUFFER_REGION_SIZE: usize = 1 << 30;

fn parse_use_iouring(io_engine: Option<String>, use_iouring: bool) -> PyResult<bool> {
    match io_engine {
        Some(engine) if !engine.is_empty() => match engine.as_str() {
            "posix" => Ok(false),
            "io_uring" => Ok(true),
            other => Err(PyValueError::new_err(format!(
                "io_engine must be one of posix, io_uring; got {other}"
            ))),
        },
        _ => Ok(use_iouring),
    }
}

///Per batch tracking for in flight I/O operation
type BatchTracking = (Arc<AtomicU64>, Arc<Condvar>);
type IoUringBatchResults<E> = (Vec<bool>, Vec<(usize, E)>);

/// One kernel-registered fixed-buffer region.
///
/// Regions are stored in ascending `start` order and use half-open address
/// ranges: `[start, end)`. `index` remains the index assigned by the original
/// iovec order passed to io_uring, even when the userspace region list is
/// sorted for lookup.
#[derive(Clone, Copy, Debug)]
struct FixedBufferRegion {
    start: usize,
    end: usize,
    index: u16,
}

/// Resolve a request to one registered fixed-buffer index.
///
/// Fixed I/O is safe only when the complete half-open request range fits in a
/// single region. Requests that are empty, overflow the address space, cross a
/// region boundary, or are not covered fall back to ordinary io_uring I/O.
fn resolve_fixed_buffer_idx(regions: &[FixedBufferRegion], ptr: usize, len: usize) -> Option<u16> {
    if len == 0 {
        return None;
    }

    let request_end = ptr.checked_add(len)?;
    let insertion = regions.partition_point(|region| region.start <= ptr);
    if insertion == 0 {
        return None;
    }

    let region = &regions[insertion - 1];
    (request_end <= region.end).then_some(region.index)
}

/// Validate fixed-buffer inputs and return sorted lookup regions.
fn build_fixed_buffer_regions(
    buffer_ptrs: &[usize],
    buffer_sizes: &[usize],
) -> PyResult<Vec<FixedBufferRegion>> {
    if buffer_ptrs.len() != buffer_sizes.len() {
        return Err(PyValueError::new_err(
            "buffer_ptrs and buffer_sizes must have same length",
        ));
    }
    if buffer_ptrs.is_empty() {
        return Err(PyValueError::new_err(
            "at least one buffer must be provided",
        ));
    }
    if buffer_ptrs.len() > usize::from(u16::MAX) + 1 {
        return Err(PyValueError::new_err(format!(
            "too many fixed buffers: {} exceeds the u16 index space",
            buffer_ptrs.len()
        )));
    }

    let mut regions = Vec::with_capacity(buffer_ptrs.len());
    for (idx, (&ptr, &size)) in buffer_ptrs.iter().zip(buffer_sizes).enumerate() {
        if ptr == 0 {
            return Err(PyValueError::new_err(format!(
                "fixed buffer {idx} has a null pointer"
            )));
        }
        if size == 0 {
            return Err(PyValueError::new_err(format!(
                "fixed buffer {idx} has zero size"
            )));
        }
        if size > MAX_FIXED_BUFFER_REGION_SIZE {
            return Err(PyValueError::new_err(format!(
                "fixed buffer {idx} size {size} exceeds the 1 GiB limit"
            )));
        }
        let end = ptr.checked_add(size).ok_or_else(|| {
            PyValueError::new_err(format!("fixed buffer {idx} address range overflows"))
        })?;
        let index = u16::try_from(idx)
            .map_err(|_| PyValueError::new_err("fixed buffer index exceeds u16"))?;
        regions.push(FixedBufferRegion {
            start: ptr,
            end,
            index,
        });
    }

    regions.sort_unstable_by_key(|region| region.start);
    for pair in regions.windows(2) {
        if pair[0].end > pair[1].start {
            return Err(PyValueError::new_err(format!(
                "fixed buffer regions overlap: [{:#x}, {:#x}) and [{:#x}, {:#x})",
                pair[0].start, pair[0].end, pair[1].start, pair[1].end
            )));
        }
    }
    Ok(regions)
}

fn submission_capacity(ring_size: usize, in_flight: usize, queued_sqes: usize) -> usize {
    ring_size
        .saturating_sub(in_flight)
        .min(ring_size.saturating_sub(queued_sqes))
}

// NVMe helper functions for io_uring command support

// Calculate NVMe namespace size in bytes from identify namespace data
fn nvme_ns_size_bytes(id_ns: &NvmeIdNs, lba_size: u32) -> u64 {
    id_ns.nsze * lba_size as u64
}

/// Get namespace ID from NVMe device using ioctl.
fn nvme_get_nsid_from_fd(fd: RawFd) -> Result<u32, PyErr> {
    //SAFETY: ioctl call with request that returns an integer
    let ret = unsafe { libc::ioctl(fd, NVME_IOCTL_ID) };
    if ret < 0 {
        return Err(os_err("Failed to get namespace ID via ioctl"));
    }
    Ok(ret as u32)
}

/// Get LBA shift (log2 of LBA size) from identify namespace data
fn nvme_get_lba_shift(id_ns: &NvmeIdNs) -> Result<u32, PyErr> {
    // Extract LBA format index from FLBAS

    let lbaf_index = if id_ns.nlbaf < 16 {
        (id_ns.flbas & 0x0F) as usize
    } else {
        let lsb = (id_ns.flbas & 0x0F) as usize;
        let msb = ((id_ns.flbas >> 5) & 0x03) as usize;
        lsb + (msb << 4)
    };

    if lbaf_index >= 64 {
        return Err(PyValueError::new_err("Invalid LBA format index"));
    }

    // Get LBA data size from LBAF
    let ds = id_ns.lbaf[lbaf_index].ds;
    if ds == 0 {
        return Err(PyValueError::new_err("Invalid LBA data size"));
    }

    // Check for metadata support
    let ms = id_ns.lbaf[lbaf_index].ms;
    if ms != 0 {
        return Err(PyValueError::new_err(
            "Device is formatted with metadata, can't be supported.",
        ));
    }

    Ok(ds as u32)
}

/// Get LBA size in bytes from identify namespace data
fn nvme_get_lba_size(id_ns: &NvmeIdNs) -> Result<u32, PyErr> {
    let lba_shift = nvme_get_lba_shift(id_ns)?;
    Ok(1u32 << lba_shift)
}

/// NVMe passthrough command structure for ioctl
#[repr(C)]
struct NvmePassthruCmd {
    opcode: u8,
    flags: u8,
    rsvd1: u16,
    nsid: u32,
    cdw2: u32,
    cdw3: u32,
    metadata: u64,
    addr: u64,
    metadata_len: u32,
    data_len: u32,
    cdw10: u32,
    cdw11: u32,
    cdw12: u32,
    cdw13: u32,
    cdw14: u32,
    cdw15: u32,
    timeout_ms: u32,
    result: u32,
}

// NVMe FDP (Flexible Data Placement) reclaim unit handle status descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct NvmeFdpRuhStatusDesc {
    pid: u16,
    ruhid: u16,
    earutr: u32,
    ruamw: u64,
    rsvd16: [u8; 16],
}

// NVMe FDP reclaim unit handle status header.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct NvmeFdpRuhStatus {
    rsvd0: [u8; 14],
    nruhsd: u16,
}

/// Send NVMe identify namespace command via ioctl
fn nvme_identify_ns(fd: RawFd, nsid: u32) -> Result<NvmeIdNs, PyErr> {
    let mut id_ns: NvmeIdNs = unsafe { std::mem::zeroed() };

    let cmd = NvmePassthruCmd {
        opcode: NVME_ADMIN_IDENTIFY,
        nsid,
        addr: &mut id_ns as *mut NvmeIdNs as u64,
        data_len: std::mem::size_of::<NvmeIdNs>() as u32,
        cdw10: NVME_IDENTIFY_CNS_NS,
        timeout_ms: 0,
        ..unsafe { std::mem::zeroed() }
    };

    // SAFETY: ioctl with properly initialized command structure
    let rc = unsafe { libc::ioctl(fd, NVME_IOCTL_ADMIN_CMD, &cmd as *const NvmePassthruCmd) };

    check_nvme_ioctl_result(rc, "NVMe identify namespace ioctl failed")?;

    Ok(id_ns)
}

/// Send NVMe I/O management receive command to fetch FDP RUH status.
fn nvme_fdp_reclaim_unit_handle_status(
    fd: RawFd,
    nsid: u32,
    data_len: u32,
    data: *mut u8,
) -> Result<(), PyErr> {
    let mut cmd = NvmePassthruCmd {
        opcode: NVME_IO_MGMT_RECV,
        nsid,
        addr: data as u64,
        data_len,
        cdw10: 1,
        cdw11: (data_len >> 2) - 1,
        timeout_ms: 0,
        result: 0,
        ..unsafe { std::mem::zeroed() }
    };

    // SAFETY: ioctl with properly initialized command structure.
    let rc = unsafe { libc::ioctl(fd, NVME_IOCTL_IO_CMD, &mut cmd as *mut NvmePassthruCmd) };

    check_nvme_ioctl_result(rc, "NVMe FDP reclaim unit handle status ioctl failed")?;

    Ok(())
}

/// Fetch FDP status descriptors as (placement identifier, RUH identifier).
fn fetch_fdp_status(fd: RawFd, nsid: u32) -> Result<Vec<(u16, u16)>, PyErr> {
    let header_size = std::mem::size_of::<NvmeFdpRuhStatus>();
    let desc_size = std::mem::size_of::<NvmeFdpRuhStatusDesc>();
    let mut header: NvmeFdpRuhStatus = unsafe { std::mem::zeroed() };

    // Header-first query matches nvme-cli behavior and avoids assuming a
    // controller-specific descriptor count.
    nvme_fdp_reclaim_unit_handle_status(
        fd,
        nsid,
        header_size as u32,
        (&mut header as *mut NvmeFdpRuhStatus).cast::<u8>(),
    )?;

    let actual_ruhs = u16::from_le(header.nruhsd) as usize;
    let desc_bytes = actual_ruhs
        .checked_mul(desc_size)
        .ok_or_else(|| PyRuntimeError::new_err("NVMe FDP status descriptor size overflow"))?;
    let bytes = header_size
        .checked_add(desc_bytes)
        .ok_or_else(|| PyRuntimeError::new_err("NVMe FDP status payload size overflow"))?;
    let data_len = u32::try_from(bytes)
        .map_err(|_| PyRuntimeError::new_err("NVMe FDP status payload too large"))?;

    let mut buffer: Vec<u8> = Vec::new();
    buffer.try_reserve_exact(bytes).map_err(|e| {
        PyMemoryError::new_err(format!("failed to allocate NVMe FDP status buffer: {e}"))
    })?;
    buffer.resize(bytes, 0);
    nvme_fdp_reclaim_unit_handle_status(fd, nsid, data_len, buffer.as_mut_ptr())?;

    let mut status: Vec<(u16, u16)> = Vec::new();
    status.try_reserve_exact(actual_ruhs).map_err(|e| {
        PyMemoryError::new_err(format!("failed to allocate NVMe FDP status entries: {e}"))
    })?;
    for i in 0..actual_ruhs {
        let desc_ptr = unsafe {
            buffer
                .as_ptr()
                .add(header_size + i * desc_size)
                .cast::<NvmeFdpRuhStatusDesc>()
        };
        let desc = unsafe { std::ptr::read_unaligned(desc_ptr) };
        status.push((u16::from_le(desc.pid), u16::from_le(desc.ruhid)));
    }

    Ok(status)
}

fn placement_id_to_u16(pid: i32) -> PyResult<u16> {
    if pid == 0 {
        return Err(PyValueError::new_err(
            "placement_id must not be 0; use None to omit the FDP directive",
        ));
    }
    u16::try_from(pid).map_err(|_| PyValueError::new_err("placement_id must be in range 1..=65535"))
}

/// Prepare NVMe uring command for read/write operations
#[allow(clippy::too_many_arguments)]
fn nvme_uring_cmd_prep(
    cmd: &mut NvmeUringCmd,
    is_write: bool,
    nsid: u32,
    offset: u64,
    len: usize,
    lba_shift: u32,
    ptr: *const u8,
    dtype: u8,
    dspec: u16,
) -> Result<(), DeviceError> {
    let lba_size = 1usize << lba_shift;

    // Validate offset alignment
    if !(offset as usize).is_multiple_of(lba_size) {
        return Err(DeviceError::value(format!(
            "offset must be aligned to LBA size ({} bytes), got offset={}",
            lba_size, offset
        )));
    }

    // Validate length alignment
    if !len.is_multiple_of(lba_size) {
        return Err(DeviceError::value(format!(
            "length must be aligned to LBA size ({} bytes), got len={}",
            lba_size, len
        )));
    }

    // Validate non-zero length
    if len == 0 {
        return Err(DeviceError::value("length must be non-zero"));
    }

    // Calculate SLBA (Starting LBA) and NLB (Number of LBAs)
    let slba = offset >> lba_shift;
    let nlb = (len >> lba_shift) - 1; // NLB is 0-based

    // Validate NLB fits in NVMe field (16 bits, max 0xFFFF)
    if nlb > 0xFFFF {
        return Err(DeviceError::value(format!(
            "NLB ({}) exceeds NVMe field maximum (65535)",
            nlb
        )));
    }

    // Set opcode
    cmd.opcode = if is_write {
        NVME_IO_WRITE
    } else {
        NVME_IO_READ
    };
    cmd.nsid = nsid;

    // Set SLBA in cdw10 and cdw11
    cmd.cdw10 = (slba & 0xFFFFFFFF) as u32;
    cmd.cdw11 = (slba >> 32) as u32;

    // Set NLB in cdw12 (bits 0-15) and dtype in bits 20-23
    cmd.cdw12 = nlb as u32 | ((dtype as u32) << 20);

    // Set dspec in cdw13 bits 16-31
    cmd.cdw13 = (dspec as u32) << 16;

    // Set data address and length
    cmd.addr = ptr as u64;
    cmd.data_len = len as u32;

    // No metadata support for now
    cmd.metadata = 0;
    cmd.metadata_len = 0;

    Ok(())
}

/// NVMe command data for io_uring_cmd submissions.
///
/// This structure contains NVMe-specific information needed for
/// passthrough commands via io_uring_cmd.
#[derive(Clone, Debug)]
struct NvmeCmdData {
    nsid: u32,      // Namespace ID
    lba_shift: u32, // LBA shift (log2 of LBA size)
    dtype: u8,      // Directive Type
    dspec: u16,     // Directive Specific
}

/// Source description for one prepared io_uring write.
///
/// Fields:
/// - `ptr_addr`: Address to submit, either the caller buffer or the bounce
/// - `bounce`: Bounce buffer that must stay alive until the write completes
/// - `fixed_buffer_idx`: Registered fixed-buffer index, cleared when bouncing
struct PreparedWriteBuffer {
    ptr_addr: usize,
    bounce: Option<Arc<AlignedBuf>>,
    fixed_buffer_idx: Option<u16>,
}

// Report whether `len` bytes starting at `ptr_addr + offset` are all zero.
fn buffer_range_is_zero(ptr_addr: usize, offset: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let ptr = (ptr_addr as *const u8).wrapping_add(offset);
    // SAFETY: callers only pass ranges inside the buffer they hold, so
    // [offset, offset + len) is readable for the lifetime of this call.
    unsafe {
        slice::from_raw_parts(ptr, len)
            .iter()
            .all(|byte| *byte == 0)
    }
}

// Prepare one regular io_uring write so that `total_len` bytes can be submitted
// while reading only within the source buffer bounds.
//
// The padding region [payload_len, total_len) is always written as zeroes. The
// caller buffer is submitted directly when it can already satisfy that, which
// keeps the fixed-buffer zero-copy path. A bounce buffer is used when the
// source is shorter than `total_len`, its padding tail is not already zero, or
// O_DIRECT requires an aligned address. The source buffer is never modified.
fn prepare_iouring_write_buffer(
    ptr_addr: usize,
    cap: usize,
    payload_len: usize,
    total_len: usize,
    use_odirect: bool,
    alignment: usize,
    fixed_buffer_idx: Option<u16>,
) -> PyResult<PreparedWriteBuffer> {
    if cap < payload_len {
        return Err(PyValueError::new_err(format!(
            "input buffer too small: cap={cap} need={payload_len}"
        )));
    }
    if total_len < payload_len {
        return Err(PyValueError::new_err("total_len must be >= payload_len"));
    }

    let needs_alignment_bounce = use_odirect && !ptr_addr.is_multiple_of(alignment);
    let needs_capacity_bounce = cap < total_len;
    let has_padding = payload_len < total_len;
    let tail_is_zero = !has_padding
        || (!needs_capacity_bounce
            && buffer_range_is_zero(ptr_addr, payload_len, total_len - payload_len));
    let needs_zero_bounce = has_padding && !tail_is_zero;
    let needs_bounce = needs_alignment_bounce || needs_capacity_bounce || needs_zero_bounce;

    if !needs_bounce {
        return Ok(PreparedWriteBuffer {
            ptr_addr,
            bounce: None,
            fixed_buffer_idx,
        });
    }

    let bounce = AlignedBuf::new(total_len, alignment)?;
    let bounce_ptr = bounce.as_mut_ptr();
    // SAFETY: the bounce holds total_len bytes and cap >= payload_len was
    // checked above, so both the copy and the zero-fill stay in bounds.
    unsafe {
        if payload_len > 0 {
            std::ptr::copy_nonoverlapping(ptr_addr as *const u8, bounce_ptr, payload_len);
        }
        if total_len > payload_len {
            std::ptr::write_bytes(bounce_ptr.add(payload_len), 0u8, total_len - payload_len);
        }
    }
    let bounce_arc = Arc::new(bounce);
    Ok(PreparedWriteBuffer {
        ptr_addr: bounce_arc.as_ptr() as usize,
        bounce: Some(bounce_arc),
        fixed_buffer_idx: None,
    })
}

// Acquire a Python buffer view with the requested mutability.
fn get_pybuffer<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    writable: bool,
) -> Result<pyo3::ffi::Py_buffer, PyErr> {
    // SAFETY: PyObject_GetBuffer follows CPython buffer protocol.
    unsafe {
        let mut view: pyo3::ffi::Py_buffer = std::mem::zeroed();
        // Request a contiguous byte-view. This lets Rust issue a single syscall
        // against a flat pointer instead of handling Python strides/shapes.
        let flags = if writable {
            PYBUF_WRITABLE | PYBUF_ANY_CONTIGUOUS
        } else {
            PYBUF_ANY_CONTIGUOUS
        };
        let rc = pyo3::ffi::PyObject_GetBuffer(obj.as_ptr(), &mut view, flags);
        if rc != 0 {
            return Err(PyErr::fetch(py));
        }
        Ok(view)
    }
}

// Release a buffer view previously acquired by get_pybuffer.
fn release_pybuffer(mut view: pyo3::ffi::Py_buffer) {
    // SAFETY: view was created by PyObject_GetBuffer.
    unsafe {
        pyo3::ffi::PyBuffer_Release(&mut view);
    }
}

// Convert a batch's completion objects into a success bitmap and sparse errors.
fn collect_iouring_completion_results(
    completions: Option<Vec<Arc<IoCompletion>>>,
) -> IoUringBatchResults<DeviceError> {
    let Some(completions) = completions else {
        return (Vec::new(), Vec::new());
    };

    let mut results = Vec::with_capacity(completions.len());
    let mut errors = Vec::new();
    for (operation_index, completion) in completions.iter().enumerate() {
        match completion.wait() {
            Ok(()) => results.push(true),
            Err(error) => {
                results.push(false);
                errors.push((operation_index, error));
            }
        }
    }
    (results, errors)
}

/// Represents a single I/O submission to io_uring.
///
/// This struct is sent from Python threads to the worker thread via a queue.
/// It contains all information needed to perform the I/O operation.
///
/// Fields:
/// - `fd`: File descriptor for the block device
/// - `offset`: Byte offset on the device to read/write
/// - `len`: Number of bytes to transfer
/// - `ptr_addr`: Memory address of the buffer (as usize for Send)
/// - `is_write`: true for write, false for read
/// - `completion`: Shared completion primitive for signaling result
/// - `fixed_buffer_idx`: Index into registered fixed buffers (if using zero-copy)
/// - `bounce`: optional bounce buffer when O_DIRECT requires alignment.
/// - `original_ptr`: For reads with bounce buffer, the original destination pointer.
/// - `payload_len`: For reads with bounce buffer, the actual payload length to copy back.
/// - `batch_id`: The batch ID this submission belongs to (for per-batch tracking)
/// - `nvme_cmd_data`: Optional NVMe command for io_uring_cmd submission
#[derive(Clone)]
struct IoSubmission {
    fd: RawFd,
    offset: u64,
    len: usize,
    ptr_addr: usize,
    is_write: bool,
    completion: Arc<IoCompletion>,
    fixed_buffer_idx: Option<u16>,
    bounce: Option<std::sync::Arc<AlignedBuf>>,
    original_ptr: Option<usize>,        // For bounce buffer reads
    payload_len: Option<usize>,         // For bounce buffer reads
    batch_id: u64,                      // Batch ID for per-batch tracking
    nvme_cmd_data: Option<NvmeCmdData>, // NVMe command data for io_uring_cmd
}

fn enqueue_if_running(
    queue: &Mutex<Vec<IoSubmission>>,
    shutdown: &AtomicBool,
    in_flight: &AtomicU64,
    submission: IoSubmission,
) -> Result<(), DeviceError> {
    let mut queue = queue.lock().unwrap();
    if shutdown.load(Ordering::Relaxed) {
        return Err(DeviceError::runtime("io_uring worker stopped"));
    }
    in_flight.fetch_add(1, Ordering::Relaxed);
    queue.push(submission);
    Ok(())
}

fn stop_submissions(queue: &Mutex<Vec<IoSubmission>>, shutdown: &AtomicBool) {
    let _queue = queue.lock().unwrap();
    shutdown.store(true, Ordering::Relaxed);
}

fn fail_submissions(
    queue: &Mutex<Vec<IoSubmission>>,
    shutdown: &AtomicBool,
    worker_error: &Mutex<Option<String>>,
    error: io::Error,
) {
    let _queue = queue.lock().unwrap();
    *worker_error.lock().unwrap() = Some(format!("io_uring worker submission failed: {error}"));
    shutdown.store(true, Ordering::Relaxed);
}

pyo3::create_exception!(
    lmcache_rust_raw_block_io,
    NvmeUnrecoveredReadError,
    PyOSError
);

fn nvme_completion_error(sub: &IoSubmission, status: i32) -> DeviceError {
    if is_unrecovered_read_error(sub.nvme_cmd_data.is_some(), sub.is_write, status) {
        DeviceError::nvme_unrecovered_read(
            status,
            format!(
                "offset={} len={} status=0x{status:04x}",
                sub.offset, sub.len
            ),
        )
    } else {
        DeviceError::nvme_status(status, "io_uring_cmd NVMe error")
    }
}

/// Return whether a completion result is an NVMe Unrecovered Read Error.
///
/// UECC is only observable on passthrough (`io_uring_cmd`) reads: plain
/// io_uring and POSIX reads surface the kernel's `-ENODATA`/`-EIO` errno
/// instead of the NVMe status word. `res` is the completion result, which
/// for `io_uring_cmd` carries the NVMe status field (SCT in bits 10:8 via
/// the masked compare, SC in bits 7:0). The `0x07ff` mask ignores the CRD,
/// More and DNR bits, so every retry/durability variant of SCT 2 / SC 0x81
/// counts. Every other result keeps its current handling.
fn is_unrecovered_read_error(is_passthrough: bool, is_write: bool, res: i32) -> bool {
    is_passthrough && !is_write && res > 0 && (res & 0x07ff) == 0x0281
}

#[cfg(test)]
mod unrecovered_read_error_tests {
    use super::*;

    #[test]
    fn matches_unrecovered_read_error_statuses() {
        assert!(is_unrecovered_read_error(true, false, 0x0281));
        // DNR set in bit 14 (0x4000) is ignored by the status mask.
        assert!(is_unrecovered_read_error(true, false, 0x4281));
    }

    #[test]
    fn batch_reports_uecc_on_only_the_failed_entry() {
        pyo3::prepare_freethreaded_python();
        let sub = IoSubmission {
            offset: 8192,
            len: 4096,
            nvme_cmd_data: Some(NvmeCmdData {
                nsid: 1,
                lba_shift: 12,
                dtype: 0,
                dspec: 0,
            }),
            ..IoSubmission::default()
        };
        let sibling = Arc::new(IoCompletion::new());
        sibling.set(Ok(()));
        sub.completion.set(Err(nvme_completion_error(&sub, 0x4281)));
        let (hits, errors) =
            collect_iouring_completion_results(Some(vec![sibling, sub.completion]));
        assert_eq!(hits, vec![true, false]);
        assert_eq!(errors.len(), 1);
        let (index, error) = &errors[0];
        assert_eq!(*index, 1);
        let error: PyErr = error.clone().into();
        Python::with_gil(|py| {
            assert!(error.is_instance_of::<NvmeUnrecoveredReadError>(py));
            let value = error.value(py);
            assert_eq!(
                value.getattr("errno").unwrap().extract::<i32>().unwrap(),
                0x4281
            );
            assert_eq!(
                value
                    .getattr("strerror")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "offset=8192 len=4096 status=0x4281"
            );
        });
    }

    #[test]
    fn rejects_other_statuses_and_errnos() {
        for res in [
            -libc::EIO,
            -libc::ENODATA,
            -libc::EINTR,
            0x0081,
            0x0282,
            0x0287,
        ] {
            assert!(!is_unrecovered_read_error(true, false, res), "res={res}");
        }
    }

    #[test]
    fn generic_nvme_status_maps_to_oserror() {
        let error: PyErr = DeviceError::nvme_status(0x1234, "io_uring_cmd NVMe error").into();
        Python::with_gil(|py| {
            assert!(error.is_instance_of::<PyOSError>(py));
            let value = error.value(py);
            assert_eq!(
                value.getattr("errno").unwrap().extract::<i32>().unwrap(),
                0x1234
            );
            assert_eq!(
                value
                    .getattr("strerror")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "io_uring_cmd NVMe error"
            );
        });
    }

    #[test]
    fn rejects_regular_reads_and_passthrough_writes() {
        // A non-passthrough read completing with a byte count must keep its
        // regular-I/O handling even when the value collides with the mask.
        assert!(!is_unrecovered_read_error(false, false, 641));
        assert!(!is_unrecovered_read_error(true, true, 0x0281));
    }
}

const SUBMISSION_RETRY_INITIAL_DELAY: Duration = Duration::from_millis(1);
const SUBMISSION_RETRY_MAX_DELAY: Duration = Duration::from_millis(100);
const SUBMISSION_STALL_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Default)]
struct SubmissionRetry {
    stalled_since: Option<Instant>,
    retry_at: Option<Instant>,
    delay: Duration,
}

impl SubmissionRetry {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn remaining_delay(&self, now: Instant) -> Option<Duration> {
        self.retry_at
            .and_then(|deadline| deadline.checked_duration_since(now))
            .filter(|delay| !delay.is_zero())
    }

    fn record_result(&mut self, result: io::Result<usize>, now: Instant) -> io::Result<()> {
        let error = match result {
            Ok(submitted) if submitted > 0 => {
                self.reset();
                return Ok(());
            }
            Ok(_) => io::Error::new(
                io::ErrorKind::WouldBlock,
                "io_uring submit accepted no requests",
            ),
            Err(error)
                if matches!(
                    error.raw_os_error(),
                    Some(libc::EAGAIN) | Some(libc::EINTR) | Some(libc::EBUSY)
                ) =>
            {
                error
            }
            Err(error) => return Err(error),
        };
        let stalled_since = *self.stalled_since.get_or_insert(now);
        if now.duration_since(stalled_since) >= SUBMISSION_STALL_TIMEOUT {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "io_uring submission made no progress for {}s: {error}",
                    SUBMISSION_STALL_TIMEOUT.as_secs()
                ),
            ));
        }
        self.delay = if self.delay.is_zero() {
            SUBMISSION_RETRY_INITIAL_DELAY
        } else {
            (self.delay * 2).min(SUBMISSION_RETRY_MAX_DELAY)
        };
        self.retry_at = Some(now + self.delay);
        Ok(())
    }
}

fn submit_pending(ring: &IoUringWrapper, pending: &mut VecDeque<u64>) -> io::Result<usize> {
    if pending.is_empty() {
        return Ok(0);
    }
    record_submission_result(pending, ring.submit())
}

fn record_submission_result(
    pending: &mut VecDeque<u64>,
    result: io::Result<usize>,
) -> io::Result<usize> {
    let submitted = result?;
    pending.drain(..submitted.min(pending.len()));
    Ok(submitted)
}

#[cfg(test)]
mod submission_lifecycle_tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn partial_submission_preserves_the_unaccepted_suffix() {
        let mut pending = VecDeque::from([10, 11, 12]);
        record_submission_result(&mut pending, Ok(1)).unwrap();
        assert_eq!(pending, VecDeque::from([11, 12]));
        record_submission_result(&mut pending, Ok(0)).unwrap();
        assert_eq!(pending, VecDeque::from([11, 12]));
        record_submission_result(&mut pending, Ok(2)).unwrap();
        assert!(pending.is_empty());
    }

    #[test]
    fn submission_errors_preserve_pending_entries() {
        for error_code in [libc::EAGAIN, libc::EINTR, libc::EBUSY, libc::EIO] {
            let mut pending = VecDeque::from([10, 11, 12]);
            let error = record_submission_result(
                &mut pending,
                Err(io::Error::from_raw_os_error(error_code)),
            )
            .unwrap_err();
            assert_eq!(error.raw_os_error(), Some(error_code));
            assert_eq!(pending, VecDeque::from([10, 11, 12]));
        }
    }

    #[test]
    fn fatal_error_after_partial_submission_keeps_only_unaccepted_entries_pending() {
        let mut pending = VecDeque::from([10, 11, 12]);
        record_submission_result(&mut pending, Ok(1)).unwrap();
        assert!(record_submission_result(
            &mut pending,
            Err(io::Error::from_raw_os_error(libc::EIO)),
        )
        .is_err());
        assert_eq!(pending, VecDeque::from([11, 12]));
    }

    #[test]
    fn stopped_queue_rejects_without_lifecycle_updates() {
        let queue = Mutex::new(Vec::new());
        let shutdown = AtomicBool::new(false);
        let in_flight = AtomicU64::new(0);
        stop_submissions(&queue, &shutdown);
        let result = enqueue_if_running(&queue, &shutdown, &in_flight, IoSubmission::default());
        assert!(result.is_err());
        assert!(queue.lock().unwrap().is_empty());
        assert_eq!(in_flight.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn stop_and_enqueue_have_a_single_admission_boundary() {
        for _ in 0..64 {
            let queue = Mutex::new(Vec::new());
            let shutdown = AtomicBool::new(false);
            let in_flight = AtomicU64::new(0);
            let barrier = Barrier::new(2);
            thread::scope(|scope| {
                let producer = scope.spawn(|| {
                    barrier.wait();
                    enqueue_if_running(&queue, &shutdown, &in_flight, IoSubmission::default())
                        .is_ok()
                });
                barrier.wait();
                stop_submissions(&queue, &shutdown);
                let accepted = producer.join().unwrap();
                assert_eq!(queue.lock().unwrap().len(), usize::from(accepted));
                assert_eq!(in_flight.load(Ordering::Relaxed), u64::from(accepted));
                assert!(
                    enqueue_if_running(&queue, &shutdown, &in_flight, IoSubmission::default(),)
                        .is_err()
                );
            });
        }
    }
}

impl Default for IoSubmission {
    fn default() -> Self {
        IoSubmission {
            fd: -1 as RawFd,
            offset: 0,
            len: 0,
            ptr_addr: 0,
            is_write: false,
            completion: Arc::new(IoCompletion::new()),
            fixed_buffer_idx: None,
            bounce: None,
            original_ptr: None,
            payload_len: None,
            batch_id: 0,
            nvme_cmd_data: None,
        }
    }
}

/// Raw block device I/O interface for Python.
///
/// - Synchronous I/O (pread/pwrite) - always available
/// - Asynchronous I/O via io_uring - optional, enabled with use_iouring flag
/// Higher-level policies (slotting, manifests, etc.) live in Python.
#[pyclass]
struct RawBlockDevice {
    device: Device,      // synchronous descriptor + cached size
    closed: AtomicBool,  // uring drain/re-entry gate; FdGuard owns the fd
    use_odirect: bool,   // enforce alignment + bypass page cache
    alignment: usize,    // required alignment in bytes
    use_iouring: bool,   // Enable io_uring
    use_uring_cmd: bool, // Enable io_uring_cmd for NVMe passthrough
    // NVMe device data (only when use_uring_cmd=true)
    nvme_nsid: Option<u32>,      // Namespace ID
    nvme_lba_shift: Option<u32>, // LBA shift (log2 of LBA size)
    nvme_lba_size: Option<u32>,  // LBA size in bytes
    // Rust io_uring engine; None when the POSIX engine is selected.
    uring: Option<UringEngine>,
}

impl RawBlockDevice {
    fn uring(&self) -> &UringEngine {
        self.uring.as_ref().expect("io_uring engine must exist")
    }
}

impl RawBlockDevice {
    /// Internal constructor performs all low level setup.
    #[allow(clippy::too_many_arguments)]
    fn new_internal(
        path: String,
        writable: bool,
        use_odirect: bool,
        alignment: usize,
        use_iouring: bool,
        use_uring_cmd: bool,
        io_engine: Option<String>,
        iouring_queue_depth: usize,
    ) -> PyResult<Self> {
        let use_iouring = parse_use_iouring(io_engine, use_iouring)?;
        let iouring_queue_depth = iouring_queue_depth.max(1);
        // use_uring_cmd requires use_iouring to be enabled
        if use_uring_cmd && !use_iouring {
            return Err(PyValueError::new_err(
                "use_uring_cmd requires use_iouring to be enabled",
            ));
        }
        let cpath =
            CString::new(path.clone()).map_err(|_| PyValueError::new_err("path contains NUL"))?;
        let mut flags = if writable {
            libc::O_RDWR
        } else {
            libc::O_RDONLY
        };
        if use_odirect && !use_uring_cmd {
            flags |= O_DIRECT;
        }
        // SAFETY: open returns fd or -1.
        let fd = unsafe { libc::open(cpath.as_ptr(), flags) };
        if fd < 0 {
            return Err(os_err("open failed"));
        }
        // Take ownership of the fd so it is closed if any fallible setup step
        // below returns early before the fd is moved into the RawBlockDevice.
        // Disarmed once the struct is successfully constructed.
        let fd_guard = FdGuard::new(fd);

        // Initialize NVMe data if io_uring command support is enabled
        let (nvme_nsid, nvme_lba_shift, nvme_lba_size, nvme_id_ns) = if use_uring_cmd {
            // Validate that device is a character device (required for io_uring_cmd)
            let is_char_dev = is_character_device(&path)?;
            if !is_char_dev {
                return Err(PyValueError::new_err(
                    "use_uring_cmd requires an NVMe namespace character device (e.g., /dev/ng0n1)",
                ));
            }

            // Get namespace ID from device path
            let nsid = nvme_get_nsid_from_fd(fd)?;
            // Send identify namespace command to get LBA size
            let id_ns = nvme_identify_ns(fd, nsid)?;
            let lba_shift = nvme_get_lba_shift(&id_ns)?;
            let lba_size = nvme_get_lba_size(&id_ns)?;
            if alignment == 0 || !alignment.is_multiple_of(lba_size as usize) {
                return Err(PyValueError::new_err(format!(
                    "alignment ({alignment}) must be a non-zero multiple of NVMe LBA size \
                     ({lba_size})"
                )));
            }

            (Some(nsid), Some(lba_shift), Some(lba_size), Some(id_ns))
        } else {
            (None, None, None, None)
        };

        // Calculate device size. Use NVMe ns info for character device
        // Use ioctl/fstat for block devices and regular files
        let size = if use_uring_cmd {
            if let (Some(id_ns), Some(lba_size)) = (nvme_id_ns, nvme_lba_size) {
                nvme_ns_size_bytes(&id_ns, lba_size)
            } else {
                0
            }
        } else {
            fd_size_bytes(fd)?
        };

        let uring = if use_iouring {
            Some(UringEngine::new(&path, use_uring_cmd, iouring_queue_depth)?)
        } else {
            None
        };

        // All fallible setup succeeded: hand the fd over to the struct, whose
        // Drop is now responsible for closing it. Disarm so the guard does not
        // close the same descriptor a second time.
        let fd = fd_guard.disarm();

        Ok(Self {
            device: Device::new(fd, size),
            uring,
            closed: AtomicBool::new(false),
            use_odirect,
            alignment,
            use_iouring,
            use_uring_cmd,
            nvme_nsid,
            nvme_lba_shift,
            nvme_lba_size,
        })
    }

    /// Build NVMe command data for io_uring_cmd operations.
    /// Returns None if use_uring_cmd is disabled.
    fn _build_nvme_cmd_data(&self, dtype: u8, dspec: u16) -> PyResult<Option<NvmeCmdData>> {
        if !self.use_uring_cmd {
            return Ok(None);
        }
        Ok(Some(NvmeCmdData {
            nsid: self
                .nvme_nsid
                .ok_or_else(|| PyRuntimeError::new_err("NVMe namespace ID not available"))?,
            lba_shift: self
                .nvme_lba_shift
                .ok_or_else(|| PyRuntimeError::new_err("NVMe LBA shift not available"))?,
            dtype,
            dspec,
        }))
    }
}

#[pymethods]
impl RawBlockDevice {
    #[new]
    #[pyo3(
        signature = (
            path,
            writable,
            use_odirect = false,
            use_iouring = false,
            use_uring_cmd = false,
            alignment = 4096,
            io_engine = None,
            iouring_queue_depth = RING_SIZE
        )
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        path: String,
        writable: bool,
        use_odirect: bool,
        use_iouring: bool,
        use_uring_cmd: bool,
        alignment: usize,
        io_engine: Option<String>,
        iouring_queue_depth: usize,
    ) -> PyResult<Self> {
        Self::new_internal(
            path,
            writable,
            use_odirect,
            alignment,
            use_iouring,
            use_uring_cmd,
            io_engine,
            iouring_queue_depth,
        )
    }

    // Expose cached size to Python.
    fn size_bytes(&self) -> PyResult<u64> {
        Ok(self.device.size())
    }

    /// Return the terminal io_uring submission error, or None if none occurred.
    ///
    /// Recoverable errors are retried with 1-100 ms backoff, waking on completions.
    /// After 30 seconds without submission or completion progress, the worker
    /// stops accepting requests. The error is available before accepted I/O
    /// finishes draining. Normal shutdown and POSIX mode do not set an error.
    fn worker_error(&self) -> Option<String> {
        self.uring
            .as_ref()
            .and_then(|engine| engine.worker_error.lock().unwrap().clone())
    }

    /// Get NVMe namespace ID (only available when use_uring_cmd=true)
    fn nvme_nsid(&self) -> PyResult<u32> {
        self.nvme_nsid.ok_or_else(|| {
            PyRuntimeError::new_err("NVMe namespace ID not available (use_uring_cmd not enabled)")
        })
    }

    /// Get NVMe LBA shift (log2 of LBA size, only available when use_uring_cmd=true)
    fn nvme_lba_shift(&self) -> PyResult<u32> {
        self.nvme_lba_shift.ok_or_else(|| {
            PyRuntimeError::new_err("NVMe LBA shift not available (use_uring_cmd not enabled)")
        })
    }

    /// Get NVMe LBA size in bytes (only available when use_uring_cmd=true)
    fn nvme_lba_size(&self) -> PyResult<u32> {
        self.nvme_lba_size.ok_or_else(|| {
            PyRuntimeError::new_err("NVMe LBA size not available (use_uring_cmd not enabled)")
        })
    }

    /// Fetch FDP status descriptors for the NVMe namespace.
    fn fetch_fdp_status(&self) -> PyResult<Vec<(u16, u16)>> {
        if !self.use_uring_cmd {
            return Err(PyRuntimeError::new_err(
                "fetch_fdp_status requires use_uring_cmd to be enabled",
            ));
        }
        let nsid = self
            .nvme_nsid
            .ok_or_else(|| PyRuntimeError::new_err("NVMe namespace ID not available"))?;
        fetch_fdp_status(self.device.fd(), nsid)
    }

    /// Return a consistent snapshot of fixed-buffer registration.
    ///
    /// Returns `(registered, registered_bytes)` for buffers accepted by the
    /// kernel. Before successful registration and after close, this is
    /// `(false, 0)`. Failed registration attempts do not contribute bytes.
    fn fixed_buffer_status(&self) -> (bool, usize) {
        let Some(engine) = self.uring.as_ref() else {
            return (false, 0);
        };
        let regions = engine.fixed_buffer_regions.lock().unwrap();
        let registered = engine.fixed_buffers_registered.load(Ordering::Acquire);
        let registered_bytes = if registered {
            regions.iter().map(|region| region.end - region.start).sum()
        } else {
            0
        };
        (registered, registered_bytes)
    }

    /// Register fixed buffers for zero-copy io_uring operations.
    ///
    /// - Pre-registering memory buffers with the kernel
    /// - Using indexed descriptors (instead of pointers) in I/O operations
    /// - The kernel then does DMA directly from/to the registered buffers
    ///
    /// This is more efficient than regular I/O because:
    /// - No buffer copying between user space and kernel
    /// - The kernel can pin the memory pages for the duration of I/O
    ///
    /// Registration must happen BEFORE any I/O using these buffers.
    /// The buffers must remain valid (not freed) until unregistered.
    /// Registration is one-shot for the lifetime of the device.
    #[pyo3(signature = (buffer_ptrs, buffer_sizes))]
    fn register_fixed_buffers(
        &self,
        buffer_ptrs: Vec<usize>,
        buffer_sizes: Vec<usize>,
    ) -> PyResult<()> {
        if !self.use_iouring {
            return Err(PyRuntimeError::new_err("io_uring not enabled"));
        }
        let regions = build_fixed_buffer_regions(&buffer_ptrs, &buffer_sizes)?;
        let iovecs = buffer_ptrs
            .iter()
            .zip(&buffer_sizes)
            .map(|(&ptr, &size)| libc::iovec {
                iov_base: ptr as *mut libc::c_void,
                iov_len: size,
            })
            .collect::<Vec<_>>();

        // Serialize registration and userspace publication. The region table is
        // published only after the kernel has accepted the matching iovec table.
        let mut published_regions = self.uring().fixed_buffer_regions.lock().unwrap();
        if self.closed.load(Ordering::Acquire) {
            return Err(PyRuntimeError::new_err("device is closed"));
        }
        if self
            .uring()
            .fixed_buffers_registered
            .load(Ordering::Acquire)
        {
            return Err(PyRuntimeError::new_err(
                "fixed buffers are already registered",
            ));
        }

        let ring = self
            .uring()
            .ring
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("io_uring ring is unavailable"))?;
        let result = unsafe {
            match ring {
                IoUringWrapper::Standard(ring) => {
                    let ring = ring.lock().unwrap();
                    ring.submitter().register_buffers(&iovecs)
                }
                IoUringWrapper::Big(ring) => {
                    let ring = ring.lock().unwrap();
                    ring.submitter().register_buffers(&iovecs)
                }
            }
        };
        if let Err(e) = result {
            return Err(PyRuntimeError::new_err(format!(
                "register_buffers failed: {}",
                e
            )));
        }

        *published_regions = regions;
        self.uring()
            .fixed_buffers_registered
            .store(true, Ordering::Release);
        Ok(())
    }

    /// Batched write: submit multiple writes at once via io_uring.
    /// All writes are queued to the worker thread, which processes them
    /// in batches to maximize throughput.
    ///
    /// `total_lens` gives the physical transfer length of each write and
    /// `payload_lens` the logical length of the source data; omitting
    /// `payload_lens` makes it equal to `total_lens`. Each source buffer is
    /// read only within its bounds and is never modified, and the
    /// padding region `[payload_len, total_len)` is always written as zeroes.
    ///
    /// Returns a batch ID that must be passed to `wait_iouring()` to wait for
    /// completion and obtain a success bitmap plus sparse completion errors.
    /// Validation or request-preparation errors are raised instead of returning
    /// a batch ID.
    #[pyo3(signature = (
        offsets,
        buffers,
        total_lens,
        placement_ids = None,
        payload_lens = None,
    ))]
    fn batched_write(
        &self,
        py: Python<'_>,
        offsets: Vec<u64>,
        buffers: Vec<Bound<'_, PyAny>>,
        total_lens: Vec<usize>,
        placement_ids: Option<Vec<Option<i32>>>,
        payload_lens: Option<Vec<usize>>,
    ) -> PyResult<u64> {
        if !self.use_iouring {
            return Err(PyRuntimeError::new_err("io_uring not enabled"));
        }
        if self.closed.load(Ordering::Relaxed) {
            return Err(PyRuntimeError::new_err("device is closed"));
        }
        if self.uring().shutdown.load(Ordering::Relaxed) {
            return Err(PyRuntimeError::new_err("io_uring worker stopped"));
        }

        let n = offsets.len();
        if n == 0 {
            // Return a valid batch_id even for empty batches
            return Ok(self.uring().next_batch_id.fetch_add(1, Ordering::Relaxed));
        }
        if buffers.len() != n || total_lens.len() != n {
            return Err(PyValueError::new_err("All vectors must have same length"));
        }
        let placement_ids = if let Some(pids) = placement_ids {
            if pids.len() != n {
                return Err(PyValueError::new_err(
                    "placement_ids must have same length as offsets",
                ));
            }
            pids.into_iter()
                .map(|pid| pid.map(placement_id_to_u16).transpose())
                .collect::<PyResult<Vec<_>>>()?
        } else {
            vec![None; n]
        };

        // payload_lens carries the logical (unpadded) length of each buffer. When
        // omitted it equals total_lens, which reproduces the legacy behavior where
        // the full transfer length is also the valid payload length.
        let payload_lens: Vec<usize> = match payload_lens {
            Some(p) => {
                if p.len() != n {
                    return Err(PyValueError::new_err(
                        "payload_lens must have same length as offsets",
                    ));
                }
                p
            }
            None => total_lens.clone(),
        };
        for i in 0..n {
            if payload_lens[i] > total_lens[i] {
                return Err(PyValueError::new_err("total_len must be >= payload_len"));
            }
        }
        let align = self.alignment;
        if self.use_odirect {
            for i in 0..n {
                #[allow(clippy::manual_is_multiple_of)]
                if (offsets[i] as usize) % align != 0 {
                    return Err(PyValueError::new_err("O_DIRECT requires aligned offset"));
                }
                #[allow(clippy::manual_is_multiple_of)]
                if total_lens[i] % align != 0 {
                    return Err(PyValueError::new_err("O_DIRECT requires aligned total_len"));
                }
            }
        }

        // Acquire buffer views to keep them alive until wait_iouring() completes
        let mut views = Vec::with_capacity(n);
        for buffer in &buffers {
            let view = get_pybuffer(py, buffer, false)?;
            if view.buf.is_null() {
                for v in views {
                    release_pybuffer(v);
                }
                release_pybuffer(view);
                return Err(PyValueError::new_err("null buffer pointer"));
            }
            views.push(view);
        }

        // Validate buffer capacities before allocating any batch tracking so the
        // error path stays simple (just release the views).
        let mut cap_err: Option<(usize, usize)> = None;
        for (i, view) in views.iter().enumerate() {
            let cap = view.len as usize;
            if cap < payload_lens[i] {
                cap_err = Some((cap, payload_lens[i]));
                break;
            }
        }
        if let Some((cap, need)) = cap_err {
            for v in views {
                release_pybuffer(v);
            }
            return Err(PyValueError::new_err(format!(
                "input buffer too small: cap={cap} need={need}"
            )));
        }

        // Generate a unique batch ID for this batch
        let batch_id = self.uring().next_batch_id.fetch_add(1, Ordering::Relaxed);

        // Initialize per-batch tracking for this batch
        {
            let mut batch_map = self.uring().batch_in_flight.lock().unwrap();
            batch_map.insert(
                batch_id,
                (Arc::new(AtomicU64::new(0)), Arc::new(Condvar::new())),
            );
        }

        // Store buffer objects to keep them alive until they are complete
        {
            let mut stored_objs = self.uring().batched_buffer_objs.lock().unwrap();
            let batch_buffers = stored_objs.entry(batch_id).or_default();
            for buffer in &buffers {
                batch_buffers.push(buffer.clone().unbind());
            }
        }

        // Extract pointers and capacities as usize before releasing GIL (raw
        // pointers are not Send).
        let mut ptrs = Vec::with_capacity(n);
        let mut caps = Vec::with_capacity(n);
        for view in &views {
            ptrs.push(view.buf as usize);
            caps.push(view.len as usize);
        }

        for view in views {
            release_pybuffer(view);
        }

        let fd = self.device.fd();
        let use_odirect = self.use_odirect;
        let alignment = self.alignment;
        let use_uring_cmd = self.use_uring_cmd;
        let fixed_buffers_registered = self
            .uring()
            .fixed_buffers_registered
            .load(Ordering::Acquire);
        // Clone the fixed-buffer regions before releasing the GIL to avoid lock contention.
        let fixed_buffer_regions = if fixed_buffers_registered {
            let regions = self.uring().fixed_buffer_regions.lock().unwrap();
            regions.clone()
        } else {
            Vec::new()
        };

        let nvme_cmd_data_base = if use_uring_cmd {
            Some((
                self.nvme_nsid
                    .ok_or_else(|| PyRuntimeError::new_err("NVMe namespace ID not available"))?,
                self.nvme_lba_shift
                    .ok_or_else(|| PyRuntimeError::new_err("NVMe LBA shift not available"))?,
            ))
        } else {
            None
        };
        let in_flight_count = Arc::clone(&self.uring().in_flight_count);
        let queue = Arc::clone(&self.uring().queue);
        let batch_ready = Arc::clone(self.uring().batch_ready.as_ref().unwrap());
        let batched_completions = Arc::clone(&self.uring().batched_completions);
        let batch_in_flight = Arc::clone(&self.uring().batch_in_flight);
        // Additional clones for cleanup on error path
        let batch_in_flight_cleanup = Arc::clone(&batch_in_flight);
        let batched_completions_cleanup = Arc::clone(&batched_completions);
        let batched_buffer_objs_cleanup = Arc::clone(&self.uring().batched_buffer_objs);

        // Release the GIL while submitting I/O operations
        let res = py.allow_threads(move || {
            let mut submissions: Vec<(IoSubmission, Arc<IoCompletion>)> = Vec::with_capacity(n);

            // Prepare all requests, bounce buffers (if needed) and collect submission data.
            for i in 0..n {
                let total_len = total_lens[i];
                let payload_len = payload_lens[i];
                let cap = caps[i];
                let offset = offsets[i];

                let comp = Arc::new(IoCompletion::new());

                // Fixed buffers are pre-registered with io_uring, enabling true zero-copy I/O
                let fixed_idx = resolve_fixed_buffer_idx(&fixed_buffer_regions, ptrs[i], total_len);

                let prepared = prepare_iouring_write_buffer(
                    ptrs[i],
                    cap,
                    payload_len,
                    total_len,
                    use_odirect,
                    alignment,
                    fixed_idx,
                )?;

                // Build NVMe command data
                let placement_id_u16 = placement_ids[i];

                // None means no directive. Some(pid) sets the FDP directive.
                // Placement identifier 0 is reserved for default writes and is
                // rejected by placement_id_to_u16().
                let nvme_cmd_data = if let Some((nsid, lba_shift)) = nvme_cmd_data_base {
                    Some(NvmeCmdData {
                        nsid,
                        lba_shift,
                        dtype: if placement_id_u16.is_some() { 0x2 } else { 0x0 },
                        dspec: placement_id_u16.unwrap_or(0),
                    })
                } else {
                    None
                };

                let sub = IoSubmission {
                    fd,
                    offset,
                    len: total_len,
                    ptr_addr: prepared.ptr_addr,
                    is_write: true,
                    completion: comp.clone(),
                    fixed_buffer_idx: prepared.fixed_buffer_idx,
                    bounce: prepared.bounce,
                    original_ptr: None,
                    payload_len: None,
                    batch_id,
                    nvme_cmd_data,
                };

                submissions.push((sub, comp));
            }

            for (sub, comp) in submissions {
                // Increment per-batch in-flight count
                {
                    let batch_map = batch_in_flight.lock().unwrap();
                    if let Some((batch_count, _)) = batch_map.get(&batch_id) {
                        batch_count.fetch_add(1, Ordering::Relaxed);
                    }
                }
                {
                    if let Err(error) =
                        enqueue_if_running(&queue, &self.uring().shutdown, &in_flight_count, sub)
                    {
                        comp.set(Err(error));
                        let batch_map = batch_in_flight.lock().unwrap();
                        if let Some((batch_count, batch_cvar)) = batch_map.get(&batch_id) {
                            if batch_count.fetch_sub(1, Ordering::Relaxed) == 1 {
                                batch_cvar.notify_all();
                            }
                        }
                    }
                }
                batch_ready.signal_producer();

                // Store completion for error checking in wait_iouring
                {
                    let mut completions = batched_completions.lock().unwrap();
                    let batch_completions = completions.entry(batch_id).or_default();
                    batch_completions.push(comp);
                }
            }
            Ok::<(), PyErr>(())
        });

        // Preparation failed, clean up the tracking entries to prevent leaks
        if let Err(e) = res {
            {
                let mut batch_map = batch_in_flight_cleanup.lock().unwrap();
                batch_map.remove(&batch_id);
            }
            {
                let mut stored_objs = batched_buffer_objs_cleanup.lock().unwrap();
                stored_objs.remove(&batch_id);
            }
            {
                let mut completions = batched_completions_cleanup.lock().unwrap();
                completions.remove(&batch_id);
            }
            return Err(e);
        }

        Ok(batch_id)
    }

    /// Request logical cancellation of a batch.
    ///
    /// Pending submissions are failed without being submitted; submitted I/O is
    /// drained to its terminal CQE and reported as cancelled. Buffers stay owned
    /// until wait_iouring() consumes the terminal results. Returns whether the
    /// batch was still tracked.
    #[pyo3(signature = (batch_id))]
    fn cancel_iouring(&self, batch_id: u64) -> bool {
        if !self.use_iouring {
            return false;
        }
        let known = self
            .uring()
            .batch_in_flight
            .lock()
            .unwrap()
            .contains_key(&batch_id)
            || self
                .uring()
                .batched_completions
                .lock()
                .unwrap()
                .contains_key(&batch_id);
        if known {
            self.uring()
                .batch_cancelled
                .lock()
                .unwrap()
                .insert(batch_id);
            if let Some(batch_ready) = &self.uring().batch_ready {
                batch_ready.signal_producer();
            }
        }
        known
    }

    /// Wait for all in-flight I/O for a specific batch to complete.
    /// The method waits on a per-batch condition variable that gets signaled
    /// when the batch's in-flight count reaches 0.
    ///
    /// Args:
    ///     batch_id: The batch ID returned by batched_write() or batched_read().
    ///               Only completions from this batch are checked.
    ///     timeout_ms: Optional wait timeout. A timeout raises TimeoutError and
    ///                 leaves the batch in flight, with its buffers still owned,
    ///                 so the caller can wait again or close().
    ///
    /// Returns a success bitmap aligned with the operations submitted in this
    /// batch and a sparse list of `(operation_index, error_message)` entries.
    /// `batched_read()` and `batched_write()` can raise validation or
    /// request-preparation errors instead of returning a batch ID. After a
    /// batch ID is returned, I/O completion failures are reported in both
    /// returned collections.
    #[pyo3(signature = (batch_id, timeout_ms = None))]
    fn wait_iouring(
        &self,
        py: Python<'_>,
        batch_id: u64,
        timeout_ms: Option<u64>,
    ) -> PyResult<IoUringBatchResults<String>> {
        let (results, errors) = self.wait_iouring_exceptions(py, batch_id, timeout_ms)?;
        Ok((
            results,
            errors
                .into_iter()
                .map(|(i, err)| (i, err.to_string()))
                .collect(),
        ))
    }

    /// Consume a batch like wait_iouring, returning the original Python exception
    /// objects in the sparse (operation_index, exception) list.
    #[pyo3(signature = (batch_id, timeout_ms = None))]
    fn wait_iouring_exceptions(
        &self,
        py: Python<'_>,
        batch_id: u64,
        timeout_ms: Option<u64>,
    ) -> PyResult<IoUringBatchResults<PyErr>> {
        if !self.use_iouring {
            return Ok((Vec::new(), Vec::new()));
        }

        // Get the per-batch tracking for this batch
        let (batch_count, batch_cvar) = {
            let batch_map = self.uring().batch_in_flight.lock().unwrap();
            match batch_map.get(&batch_id) {
                Some((count, cvar)) => (Arc::clone(count), Arc::clone(cvar)),
                None => {
                    // Batch not found. This could be an empty batch or already completed
                    // Check if there are any completions for this batch
                    let mut completions = self.uring().batched_completions.lock().unwrap();
                    let batch_completions = completions.remove(&batch_id);
                    self.uring()
                        .batch_cancelled
                        .lock()
                        .unwrap()
                        .remove(&batch_id);
                    drop(completions);
                    let (success, errors) = collect_iouring_completion_results(batch_completions);
                    // Clear stored buffer objects for this batch
                    let mut stored_objs = self.uring().batched_buffer_objs.lock().unwrap();
                    stored_objs.remove(&batch_id);
                    return Ok((
                        success,
                        errors.into_iter().map(|(i, e)| (i, e.into())).collect(),
                    ));
                }
            }
        };

        // Release the GIL while waiting for I/O to complete. A timeout leaves the
        // batch intact so the caller can wait again (or close) with buffers alive.
        let deadline = timeout_ms.map(|ms| Instant::now() + Duration::from_millis(ms));
        let worker_error = Arc::clone(&self.uring().worker_error);
        let batch_count_for_wait = Arc::clone(&batch_count);
        let timed_out = py.allow_threads(move || {
            let mutex = Mutex::new(());
            let mut guard = mutex.lock().unwrap();
            while batch_count_for_wait.load(Ordering::Relaxed) > 0 {
                if worker_error.lock().unwrap().is_some() {
                    return false;
                }
                if let Some(deadline) = deadline {
                    let now = Instant::now();
                    if now >= deadline {
                        return true;
                    }
                    let remaining = deadline.saturating_duration_since(now);
                    let wait = remaining.min(Duration::from_micros(10));
                    let (g, _) = batch_cvar.wait_timeout(guard, wait).unwrap();
                    guard = g;
                } else {
                    let (g, _) = batch_cvar
                        .wait_timeout(guard, Duration::from_micros(10))
                        .unwrap();
                    guard = g;
                }
            }
            false
        });
        if let Some(error) = self.uring().worker_error.lock().unwrap().clone() {
            if batch_count.load(Ordering::Relaxed) > 0 {
                return Err(PyRuntimeError::new_err(error));
            }
        }
        if timed_out {
            return Err(PyTimeoutError::new_err(format!(
                "io_uring batch {batch_id} wait timed out"
            )));
        }

        // Check all completion results for errors for this specific batch
        let mut completions = self.uring().batched_completions.lock().unwrap();
        let batch_completions = completions.remove(&batch_id);
        self.uring()
            .batch_cancelled
            .lock()
            .unwrap()
            .remove(&batch_id);
        drop(completions);
        let (success, errors) = collect_iouring_completion_results(batch_completions);
        let results = (
            success,
            errors.into_iter().map(|(i, e)| (i, e.into())).collect(),
        );

        // Clear stored buffer objects for this batch now that I/O is complete
        let mut stored_objs = self.uring().batched_buffer_objs.lock().unwrap();
        stored_objs.remove(&batch_id);

        // Clean up per-batch tracking
        let mut batch_map = self.uring().batch_in_flight.lock().unwrap();
        batch_map.remove(&batch_id);

        Ok(results)
    }

    /// Synchronous read using io_uring.
    ///
    /// Deprecated: use ``batched_read()`` followed by ``wait_iouring()`` instead.
    #[pyo3(signature = (offset, data, payload_len, total_len = None))]
    fn read_uring(
        &self,
        py: Python<'_>,
        offset: u64,
        data: &Bound<'_, PyAny>,
        payload_len: usize,
        total_len: Option<usize>,
    ) -> PyResult<()> {
        PyErr::warn(
            py,
            &py.get_type::<PyDeprecationWarning>(),
            c"RawBlockDevice.read_uring() is deprecated; \
              use batched_read() followed by wait_iouring() instead.",
            1,
        )?;

        if !self.use_iouring {
            return Err(PyRuntimeError::new_err("io_uring not enabled"));
        }
        if self.closed.load(Ordering::Relaxed) {
            return Err(PyRuntimeError::new_err("device is closed"));
        }
        if self.uring().shutdown.load(Ordering::Relaxed) {
            return Err(PyRuntimeError::new_err("io_uring worker stopped"));
        }

        let view = get_pybuffer(py, data, true)?;
        if view.readonly != 0 {
            release_pybuffer(view);
            return Err(PyValueError::new_err("output buffer is readonly"));
        }
        let ptr = view.buf as *mut u8;
        if ptr.is_null() {
            release_pybuffer(view);
            return Err(PyValueError::new_err("null buffer pointer"));
        }

        let cap = view.len as usize;
        let total_len = total_len.unwrap_or(payload_len);
        if cap < payload_len {
            release_pybuffer(view);
            return Err(PyValueError::new_err(format!(
                "output buffer too small: cap={cap} need={payload_len}"
            )));
        }
        if total_len < payload_len {
            release_pybuffer(view);
            return Err(PyValueError::new_err("total_len must be >= payload_len"));
        }

        let align = self.alignment;
        if self.use_odirect {
            #[allow(clippy::manual_is_multiple_of)]
            if (offset as usize) % align != 0 {
                release_pybuffer(view);
                return Err(PyValueError::new_err("O_DIRECT requires aligned offset"));
            }
            #[allow(clippy::manual_is_multiple_of)]
            if total_len % align != 0 {
                release_pybuffer(view);
                return Err(PyValueError::new_err("O_DIRECT requires aligned total_len"));
            }
        }

        // O_DIRECT and NVMe io_uring_cmd both require a page-aligned ptr for
        // multi-page transfers (kernel / PRP list entries).
        let needs_align = self.use_odirect || self.use_uring_cmd;
        let ptr_aligned = if needs_align {
            (ptr as usize).is_multiple_of(align)
        } else {
            true
        };

        // Fixed buffers are pre-registered with io_uring, enabling true zero-copy I/O
        let use_fixed = self
            .uring()
            .fixed_buffers_registered
            .load(Ordering::Acquire);
        let fixed_idx = if use_fixed && ptr_aligned {
            let regions = self.uring().fixed_buffer_regions.lock().unwrap();
            let ptr_addr = ptr as usize;
            resolve_fixed_buffer_idx(&regions, ptr_addr, total_len)
        } else {
            None
        };

        // Use bounce buffer if:
        // Buffer is not aligned (O_DIRECT or io_uring_cmd PRP requirement)
        // Buffer capacity is less than total_len
        let use_bounce = !ptr_aligned || cap < total_len;

        let res = if !use_bounce {
            let comp = Arc::new(IoCompletion::new());
            let sub = IoSubmission {
                fd: self.device.fd(),
                offset,
                len: total_len,
                ptr_addr: ptr as usize,
                is_write: false,
                completion: comp.clone(),
                fixed_buffer_idx: fixed_idx,
                bounce: None,
                original_ptr: None,
                payload_len: None,
                batch_id: 0,
                nvme_cmd_data: self._build_nvme_cmd_data(0, 0)?,
            };
            if let Err(error) = enqueue_if_running(
                &self.uring().queue,
                &self.uring().shutdown,
                &self.uring().in_flight_count,
                sub,
            ) {
                release_pybuffer(view);
                return Err(error.into());
            }
            if let Some(batch_ready) = &self.uring().batch_ready {
                batch_ready.signal_producer();
            }
            py.allow_threads(move || comp.wait())
        } else {
            let bounce = AlignedBuf::new(total_len, align)?;
            let bounce_arc = std::sync::Arc::new(bounce);
            let bounce_ptr = bounce_arc.as_mut_ptr();
            let comp = Arc::new(IoCompletion::new());
            let sub = IoSubmission {
                fd: self.device.fd(),
                offset,
                len: total_len,
                ptr_addr: bounce_ptr as usize,
                is_write: false,
                completion: comp.clone(),
                fixed_buffer_idx: None,
                bounce: Some(bounce_arc),
                original_ptr: Some(ptr as usize),
                payload_len: Some(payload_len),
                batch_id: 0,
                nvme_cmd_data: self._build_nvme_cmd_data(0, 0)?,
            };
            if let Err(error) = enqueue_if_running(
                &self.uring().queue,
                &self.uring().shutdown,
                &self.uring().in_flight_count,
                sub,
            ) {
                release_pybuffer(view);
                return Err(error.into());
            }
            if let Some(batch_ready) = &self.uring().batch_ready {
                batch_ready.signal_producer();
            }
            py.allow_threads(move || comp.wait())
        };

        release_pybuffer(view);
        res?;
        Ok(())
    }

    /// Synchronous write using io_uring.
    ///
    /// `total_len` defaults to `payload_len`. The source buffer is read only
    /// within its bounds and is never modified, and the padding region
    /// `[payload_len, total_len)` is always written as zeroes.
    #[pyo3(signature = (offset, data, payload_len, total_len = None, placement_id = None))]
    fn write_uring(
        &self,
        py: Python<'_>,
        offset: u64,
        data: &Bound<'_, PyAny>,
        payload_len: usize,
        total_len: Option<usize>,
        placement_id: Option<i32>,
    ) -> PyResult<()> {
        if !self.use_iouring {
            return Err(PyRuntimeError::new_err("io_uring not enabled"));
        }
        if self.closed.load(Ordering::Relaxed) {
            return Err(PyRuntimeError::new_err("device is closed"));
        }
        if self.uring().shutdown.load(Ordering::Relaxed) {
            return Err(PyRuntimeError::new_err("io_uring worker stopped"));
        }

        let view = get_pybuffer(py, data, false)?;
        let ptr = view.buf as *const u8;
        if ptr.is_null() {
            release_pybuffer(view);
            return Err(PyValueError::new_err("null buffer pointer"));
        }

        let cap = view.len as usize;
        let total_len = total_len.unwrap_or(payload_len);
        if cap < payload_len {
            release_pybuffer(view);
            return Err(PyValueError::new_err(format!(
                "input buffer too small: cap={cap} need={payload_len}"
            )));
        }
        if total_len < payload_len {
            release_pybuffer(view);
            return Err(PyValueError::new_err("total_len must be >= payload_len"));
        }

        let align = self.alignment;
        if self.use_odirect {
            #[allow(clippy::manual_is_multiple_of)]
            if (offset as usize) % align != 0 {
                release_pybuffer(view);
                return Err(PyValueError::new_err("O_DIRECT requires aligned offset"));
            }
            #[allow(clippy::manual_is_multiple_of)]
            if total_len % align != 0 {
                release_pybuffer(view);
                return Err(PyValueError::new_err("O_DIRECT requires aligned total_len"));
            }
        }

        // Check if the buffer is aligned for O_DIRECT
        let ptr_aligned = if self.use_odirect {
            (ptr as usize).is_multiple_of(align)
        } else {
            true
        };

        // Fixed buffers are pre-registered with io_uring, enabling true zero-copy I/O
        let use_fixed = self
            .uring()
            .fixed_buffers_registered
            .load(Ordering::Acquire);
        let fixed_idx = if use_fixed && ptr_aligned {
            let regions = self.uring().fixed_buffer_regions.lock().unwrap();
            let ptr_addr = ptr as usize;
            resolve_fixed_buffer_idx(&regions, ptr_addr, total_len)
        } else {
            None
        };

        let placement_id_u16 = placement_id.map(placement_id_to_u16).transpose()?;
        let prepared = prepare_iouring_write_buffer(
            ptr as usize,
            cap,
            payload_len,
            total_len,
            self.use_odirect,
            align,
            fixed_idx,
        )?;

        let res = if prepared.bounce.is_none() {
            let comp = Arc::new(IoCompletion::new());
            let sub = IoSubmission {
                fd: self.device.fd(),
                offset,
                len: total_len,
                ptr_addr: prepared.ptr_addr,
                is_write: true,
                completion: comp.clone(),
                fixed_buffer_idx: prepared.fixed_buffer_idx,
                bounce: None,
                original_ptr: None,
                payload_len: None,
                batch_id: 0,
                nvme_cmd_data: self._build_nvme_cmd_data(
                    if placement_id_u16.is_some() { 0x2 } else { 0x0 },
                    placement_id_u16.unwrap_or(0),
                )?,
            };
            if let Err(error) = enqueue_if_running(
                &self.uring().queue,
                &self.uring().shutdown,
                &self.uring().in_flight_count,
                sub,
            ) {
                release_pybuffer(view);
                return Err(error.into());
            }
            if let Some(batch_ready) = &self.uring().batch_ready {
                batch_ready.signal_producer();
            }
            py.allow_threads(move || comp.wait())
        } else {
            let bounce = prepared.bounce;
            let comp = Arc::new(IoCompletion::new());
            let sub = IoSubmission {
                fd: self.device.fd(),
                offset,
                len: total_len,
                ptr_addr: prepared.ptr_addr,
                is_write: true,
                completion: comp.clone(),
                fixed_buffer_idx: None,
                bounce,
                original_ptr: None,
                payload_len: Some(payload_len),
                batch_id: 0,
                nvme_cmd_data: self._build_nvme_cmd_data(
                    if placement_id_u16.is_some() { 0x2 } else { 0x0 },
                    placement_id_u16.unwrap_or(0),
                )?,
            };
            if let Err(error) = enqueue_if_running(
                &self.uring().queue,
                &self.uring().shutdown,
                &self.uring().in_flight_count,
                sub,
            ) {
                release_pybuffer(view);
                return Err(error.into());
            }
            if let Some(batch_ready) = &self.uring().batch_ready {
                batch_ready.signal_producer();
            }
            py.allow_threads(move || comp.wait())
        };

        release_pybuffer(view);
        res?;
        Ok(())
    }

    /// Batched read: submit multiple reads at once via io_uring.
    /// All reads are queued to the worker thread, which processes them
    /// in batches to maximize throughput.
    ///
    /// Returns a batch ID that must be passed to `wait_iouring()` to wait for
    /// completion and obtain a success bitmap plus sparse completion errors.
    /// Validation or request-preparation errors are raised instead of returning
    /// a batch ID.
    #[pyo3(signature = (offsets, buffers, total_lens))]
    fn batched_read(
        &self,
        py: Python<'_>,
        offsets: Vec<u64>,
        buffers: Vec<Bound<'_, PyAny>>,
        total_lens: Vec<usize>,
    ) -> PyResult<u64> {
        if !self.use_iouring {
            return Err(PyRuntimeError::new_err("io_uring not enabled"));
        }
        if self.closed.load(Ordering::Relaxed) {
            return Err(PyRuntimeError::new_err("device is closed"));
        }
        if self.uring().shutdown.load(Ordering::Relaxed) {
            return Err(PyRuntimeError::new_err("io_uring worker stopped"));
        }

        let n = offsets.len();
        if n == 0 {
            // Return a valid batch_id even for empty batches
            return Ok(self.uring().next_batch_id.fetch_add(1, Ordering::Relaxed));
        }
        if buffers.len() != n || total_lens.len() != n {
            return Err(PyValueError::new_err("All vectors must have same length"));
        }

        // Acquire buffer views to keep them alive until wait_iouring() completes
        let mut views = Vec::with_capacity(n);
        let mut caps = Vec::with_capacity(n);
        for buffer in &buffers {
            let view = get_pybuffer(py, buffer, true)?;
            if view.readonly != 0 {
                for v in views {
                    release_pybuffer(v);
                }
                release_pybuffer(view);
                return Err(PyValueError::new_err("output buffer is readonly"));
            }
            if view.buf.is_null() {
                for v in views {
                    release_pybuffer(v);
                }
                release_pybuffer(view);
                return Err(PyValueError::new_err("null buffer pointer"));
            }
            caps.push(view.len as usize);
            views.push(view);
        }

        // Generate a unique batch ID for this batch
        let batch_id = self.uring().next_batch_id.fetch_add(1, Ordering::Relaxed);

        // Initialize per-batch tracking for this batch
        {
            let mut batch_map = self.uring().batch_in_flight.lock().unwrap();
            batch_map.insert(
                batch_id,
                (Arc::new(AtomicU64::new(0)), Arc::new(Condvar::new())),
            );
        }

        // Store buffer objects to keep them alive until they complete
        {
            let mut stored_objs = self.uring().batched_buffer_objs.lock().unwrap();
            let batch_buffers = stored_objs.entry(batch_id).or_default();
            for buffer in &buffers {
                batch_buffers.push(buffer.clone().unbind());
            }
        }

        // Extract pointers as usize before releasing GIL (raw pointers are not Send)
        let mut ptrs = Vec::with_capacity(n);
        for view in &views {
            ptrs.push(view.buf as usize);
        }

        for view in views {
            release_pybuffer(view);
        }

        let fd = self.device.fd();
        let use_odirect = self.use_odirect;
        let use_uring_cmd = self.use_uring_cmd;
        let alignment = self.alignment;
        let fixed_buffers_registered = self
            .uring()
            .fixed_buffers_registered
            .load(Ordering::Acquire);
        // Clone the fixed-buffer regions before releasing the GIL to avoid lock contention.
        let fixed_buffer_regions = if fixed_buffers_registered {
            let regions = self.uring().fixed_buffer_regions.lock().unwrap();
            regions.clone()
        } else {
            Vec::new()
        };
        // Get NVMe data for io_uring_cmd
        let nvme_cmd_data = self._build_nvme_cmd_data(0, 0)?;
        let in_flight_count = Arc::clone(&self.uring().in_flight_count);
        let queue = Arc::clone(&self.uring().queue);
        let batch_ready = Arc::clone(self.uring().batch_ready.as_ref().unwrap());
        let batched_completions = Arc::clone(&self.uring().batched_completions);
        let batch_in_flight = Arc::clone(&self.uring().batch_in_flight);

        // Additional clones for cleanup on error path
        let batch_in_flight_cleanup = Arc::clone(&batch_in_flight);
        let batched_completions_cleanup = Arc::clone(&batched_completions);
        let batched_buffer_objs_cleanup = Arc::clone(&self.uring().batched_buffer_objs);

        // Release the GIL while submitting I/O operations
        let res = py.allow_threads(move || {
            let mut submissions: Vec<(IoSubmission, Arc<IoCompletion>)> = Vec::with_capacity(n);

            // Per-item bounce decision mirrors `read_uring`.
            let needs_align = use_odirect || use_uring_cmd;
            for i in 0..n {
                let total_len = total_lens[i];
                let offset = offsets[i];
                let cap = caps[i];

                if use_odirect {
                    #[allow(clippy::manual_is_multiple_of)]
                    if (offset as usize) % alignment != 0 {
                        return Err(PyValueError::new_err("O_DIRECT requires aligned offset"));
                    }
                    #[allow(clippy::manual_is_multiple_of)]
                    if total_len % alignment != 0 {
                        return Err(PyValueError::new_err("O_DIRECT requires aligned total_len"));
                    }
                }

                // cap < total_len is OK (bounce handles it); cap == 0 is invalid.
                if cap == 0 {
                    return Err(PyValueError::new_err(format!(
                        "output buffer too small: cap={} need={}",
                        cap, total_len
                    )));
                }

                let ptr_aligned = if needs_align {
                    ptrs[i].is_multiple_of(alignment)
                } else {
                    true
                };
                let use_bounce = !ptr_aligned || cap < total_len;

                let comp = Arc::new(IoCompletion::new());

                let (ptr_addr, fixed_idx, bounce_opt, original_ptr_opt, payload_len_opt) =
                    if use_bounce {
                        let bounce = AlignedBuf::new(total_len, alignment)?;
                        let bounce_arc = Arc::new(bounce);
                        let bounce_ptr = bounce_arc.as_mut_ptr() as usize;
                        // Copy-back bounded by caller capacity.
                        let payload_len = std::cmp::min(cap, total_len);
                        (
                            bounce_ptr,
                            None,
                            Some(bounce_arc),
                            Some(ptrs[i]),
                            Some(payload_len),
                        )
                    } else {
                        // Fixed buffers are pre-registered with io_uring,
                        // enabling true zero-copy I/O.
                        let fixed_idx =
                            resolve_fixed_buffer_idx(&fixed_buffer_regions, ptrs[i], total_len);
                        (ptrs[i], fixed_idx, None, None, None)
                    };

                let sub = IoSubmission {
                    fd,
                    offset,
                    len: total_len,
                    ptr_addr,
                    is_write: false, // read operation
                    completion: comp.clone(),
                    fixed_buffer_idx: fixed_idx,
                    bounce: bounce_opt,
                    original_ptr: original_ptr_opt,
                    payload_len: payload_len_opt,
                    batch_id,
                    nvme_cmd_data: nvme_cmd_data.clone(),
                };

                submissions.push((sub, comp));
            }

            for (sub, comp) in submissions {
                // Increment per-batch in-flight count
                {
                    let batch_map = batch_in_flight.lock().unwrap();
                    if let Some((batch_count, _)) = batch_map.get(&batch_id) {
                        batch_count.fetch_add(1, Ordering::Relaxed);
                    }
                }

                {
                    if let Err(error) =
                        enqueue_if_running(&queue, &self.uring().shutdown, &in_flight_count, sub)
                    {
                        comp.set(Err(error));
                        let batch_map = batch_in_flight.lock().unwrap();
                        if let Some((batch_count, batch_cvar)) = batch_map.get(&batch_id) {
                            if batch_count.fetch_sub(1, Ordering::Relaxed) == 1 {
                                batch_cvar.notify_all();
                            }
                        }
                    }
                }
                batch_ready.signal_producer();

                // Store completion for error checking in wait_iouring
                {
                    let mut completions = batched_completions.lock().unwrap();
                    let batch_completions = completions.entry(batch_id).or_default();
                    batch_completions.push(comp);
                }
            }
            Ok::<(), PyErr>(())
        });

        // Preparation failed, clean up the tracking entries to prevent leaks
        if let Err(e) = res {
            {
                let mut batch_map = batch_in_flight_cleanup.lock().unwrap();
                batch_map.remove(&batch_id);
            }
            {
                let mut stored_objs = batched_buffer_objs_cleanup.lock().unwrap();
                stored_objs.remove(&batch_id);
            }
            {
                let mut completions = batched_completions_cleanup.lock().unwrap();
                completions.remove(&batch_id);
            }
            return Err(e);
        }

        Ok(batch_id)
    }

    /// Write bytes from any Python buffer object into the device.
    /// For O_DIRECT, we use direct pointer I/O when aligned and fallback to
    /// bounce buffering only for the unaligned/padded tail.
    #[pyo3(signature=(offset, data, payload_len=None, total_len=None))]
    fn pwrite_from_buffer(
        &self,
        py: Python<'_>,
        offset: u64,
        data: &Bound<'_, PyAny>,
        payload_len: Option<usize>,
        total_len: Option<usize>,
    ) -> PyResult<()> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(PyRuntimeError::new_err("device is closed"));
        }

        let view = get_pybuffer(py, data, false)?;
        let ptr = view.buf as *const u8;
        let buf_len = view.len as usize;
        if ptr.is_null() {
            release_pybuffer(view);
            return Err(PyValueError::new_err("null buffer pointer"));
        }

        // `payload_len`: user bytes to write.
        // `total_len`: actual I/O length. For O_DIRECT this is often aligned up.
        // Example: payload=4100, align=4096 -> total_len=8192.
        let payload_len = payload_len.unwrap_or(buf_len);
        if payload_len > buf_len {
            release_pybuffer(view);
            return Err(PyValueError::new_err("payload_len exceeds buffer length"));
        }
        let total_len = total_len.unwrap_or(payload_len);
        if total_len < payload_len {
            release_pybuffer(view);
            return Err(PyValueError::new_err("total_len must be >= payload_len"));
        }

        let align = self.alignment;
        let use_odirect = self.use_odirect;
        if use_odirect {
            #[allow(clippy::manual_is_multiple_of)]
            if (offset as usize) % align != 0 {
                release_pybuffer(view);
                return Err(PyValueError::new_err("O_DIRECT requires aligned offset"));
            }
            #[allow(clippy::manual_is_multiple_of)]
            if total_len % align != 0 {
                release_pybuffer(view);
                return Err(PyValueError::new_err("O_DIRECT requires aligned total_len"));
            }
        }

        // Store pointer as integer before releasing the GIL. The closure passed
        // to `allow_threads` must own plain data and cannot borrow `view`.
        // We still keep `view` alive until I/O finishes, then release it below.
        let ptr_usize = ptr as usize;
        let device = &self.device;
        let res = py.allow_threads(move || {
            let src = ptr_usize as *const u8;
            let src_aligned = (src as usize).is_multiple_of(align);
            if total_len == payload_len && !use_odirect {
                // direct write without padding
                return unsafe { device.write(offset, src, payload_len) };
            }

            if use_odirect && src_aligned {
                if total_len == payload_len {
                    // Fully aligned fast path: no copies.
                    return unsafe { device.write(offset, src, total_len) };
                }

                // Hybrid path for O_DIRECT with padding:
                // - If the Python pointer is aligned, we avoid copying the large
                //   aligned prefix and write it directly.
                // - Only the tail is copied into an aligned bounce buffer, then
                //   zero-padded to satisfy O_DIRECT full-block writes.
                //
                // This keeps copy cost proportional to tail size, not payload size.
                let aligned_prefix = payload_len / align * align;
                if aligned_prefix > 0 {
                    unsafe { device.write(offset, src, aligned_prefix) }?;
                }
                let tail_payload = payload_len - aligned_prefix;
                let tail_total = total_len - aligned_prefix;
                if tail_total > 0 {
                    let tail_offset = offset
                        .checked_add(aligned_prefix as u64)
                        .ok_or_else(|| DeviceError::value("offset overflow"))?;
                    let bounce = AlignedBuf::new(tail_total, align)?;
                    unsafe {
                        if tail_payload > 0 {
                            libc::memcpy(
                                bounce.as_mut_ptr() as *mut libc::c_void,
                                src.add(aligned_prefix) as *const libc::c_void,
                                tail_payload,
                            );
                        }
                        if tail_total > tail_payload {
                            libc::memset(
                                bounce.as_mut_ptr().add(tail_payload) as *mut libc::c_void,
                                0,
                                tail_total - tail_payload,
                            );
                        }
                    }
                    unsafe { device.write(tail_offset, bounce.as_ptr(), tail_total) }?;
                }
                return Ok(());
            }

            // Full bounce path:
            // - required when source pointer is not alignment-safe for O_DIRECT.
            // - also used when non-O_DIRECT call asks for padding behavior.
            let bounce = AlignedBuf::new(total_len, align)?;
            unsafe {
                libc::memcpy(
                    bounce.as_mut_ptr() as *mut libc::c_void,
                    src as *const libc::c_void,
                    payload_len,
                );
                if total_len > payload_len {
                    libc::memset(
                        bounce.as_mut_ptr().add(payload_len) as *mut libc::c_void,
                        0,
                        total_len - payload_len,
                    );
                }
            }
            unsafe { device.write(offset, bounce.as_ptr(), total_len) }
        });
        // Always release the CPython buffer view once the blocking I/O closure
        // completes. This decrements exporter-side view count correctly.
        release_pybuffer(view);
        res.map_err(device_error_to_pyerr)?;
        Ok(())
    }

    /// Read exactly `payload_len` bytes into a writable Python buffer.
    /// For O_DIRECT, use direct reads when destination is aligned and fallback
    /// to a hybrid/read-bounce path when needed.
    #[pyo3(signature=(offset, out, payload_len, total_len=None))]
    fn pread_into(
        &self,
        py: Python<'_>,
        offset: u64,
        out: &Bound<'_, PyAny>,
        payload_len: usize,
        total_len: Option<usize>,
    ) -> PyResult<()> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(PyRuntimeError::new_err("device is closed"));
        }
        let view = get_pybuffer(py, out, true)?;
        if view.readonly != 0 {
            release_pybuffer(view);
            return Err(PyValueError::new_err("output buffer is readonly"));
        }
        let cap = view.len as usize;
        if cap < payload_len {
            release_pybuffer(view);
            return Err(PyValueError::new_err(format!(
                "output buffer too small: cap={cap} need={payload_len}"
            )));
        }
        let ptr = view.buf as *mut u8;
        if ptr.is_null() {
            release_pybuffer(view);
            return Err(PyValueError::new_err("null buffer pointer"));
        }

        // `payload_len`: bytes caller wants copied into `out`.
        // `total_len`: bytes to read from device. For O_DIRECT this is usually
        // aligned up and can be larger than payload_len.
        let total_len = total_len.unwrap_or(payload_len);
        if total_len < payload_len {
            release_pybuffer(view);
            return Err(PyValueError::new_err("total_len must be >= payload_len"));
        }

        let align = self.alignment;
        let use_odirect = self.use_odirect;
        if use_odirect {
            #[allow(clippy::manual_is_multiple_of)]
            if (offset as usize) % align != 0 {
                release_pybuffer(view);
                return Err(PyValueError::new_err("O_DIRECT requires aligned offset"));
            }
            #[allow(clippy::manual_is_multiple_of)]
            if total_len % align != 0 {
                release_pybuffer(view);
                return Err(PyValueError::new_err("O_DIRECT requires aligned total_len"));
            }
        }

        // Same pattern as write path: move raw address into closure-safe value
        // while retaining `view` lifetime until closure completion.
        let dst_usize = ptr as usize;
        let device = &self.device;
        let res = py.allow_threads(move || {
            let dst = dst_usize as *mut u8;
            let dst_aligned = (dst as usize).is_multiple_of(align);
            if total_len == payload_len && !use_odirect {
                return unsafe { device.read(offset, dst, payload_len) };
            }

            if use_odirect && dst_aligned {
                if cap >= total_len {
                    // Fully aligned fast path: no copies.
                    return unsafe { device.read(offset, dst, total_len) };
                }

                // Hybrid path for O_DIRECT with smaller destination capacity:
                // - read aligned prefix directly into destination.
                // - read aligned tail into bounce buffer.
                // - copy only payload tail bytes back into destination.
                //
                // This avoids writing beyond Python buffer capacity while still
                // honoring O_DIRECT aligned read requirements.
                let aligned_prefix = payload_len / align * align;
                if aligned_prefix > 0 {
                    unsafe { device.read(offset, dst, aligned_prefix) }?;
                }
                let tail_payload = payload_len - aligned_prefix;
                let tail_total = total_len - aligned_prefix;
                if tail_total > 0 {
                    let tail_offset = offset
                        .checked_add(aligned_prefix as u64)
                        .ok_or_else(|| DeviceError::value("offset overflow"))?;
                    let bounce = AlignedBuf::new(tail_total, align)?;
                    unsafe { device.read(tail_offset, bounce.as_mut_ptr(), tail_total) }?;
                    unsafe {
                        if tail_payload > 0 {
                            libc::memcpy(
                                dst.add(aligned_prefix) as *mut libc::c_void,
                                bounce.as_ptr() as *const libc::c_void,
                                tail_payload,
                            );
                        }
                    }
                }
                return Ok(());
            }

            // Full bounce read path:
            // read aligned size into temporary aligned memory, then copy the
            // requested payload portion to Python output buffer.
            let bounce = AlignedBuf::new(round_up(total_len, align), align)?;
            unsafe { device.read(offset, bounce.as_mut_ptr(), total_len) }?;
            unsafe {
                libc::memcpy(
                    dst as *mut libc::c_void,
                    bounce.as_ptr() as *const libc::c_void,
                    payload_len,
                );
            }
            Ok(())
        });
        release_pybuffer(view);
        res.map_err(device_error_to_pyerr)?;
        Ok(())
    }

    /// Close the device after draining accepted I/O, without holding the GIL.
    ///
    /// Repeated calls are harmless. This may wait indefinitely if an accepted
    /// request cannot complete or be cancelled. Raises `OSError` if closing
    /// the underlying file descriptor fails.
    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        if !self.closed.load(Ordering::Relaxed) {
            py.allow_threads(|| self.do_close())?;
        }
        Ok(())
    }
}

impl RawBlockDevice {
    /// Internal function to perform the cleanup operation.
    ///
    /// Accepted io_uring requests retain their buffers until terminal completion.
    /// Shutdown may wait indefinitely if they cannot complete or be cancelled.
    fn do_close(&mut self) -> Result<(), PyErr> {
        // Serialize close with fixed-buffer registration. Holding this guard
        // until `closed` is published prevents a concurrent registration from
        // succeeding after the ring has already been torn down.
        if self.use_iouring {
            let fixed_regions_state = Arc::clone(&self.uring().fixed_buffer_regions);
            let mut published_regions = fixed_regions_state.lock().unwrap();
            stop_submissions(&self.uring().queue, &self.uring().shutdown);
            if let Some(batch_ready) = &self.uring().batch_ready {
                batch_ready.signal_producer();
            }

            let mutex = Mutex::new(());
            let mut guard = mutex.lock().unwrap();
            while self.uring().in_flight_count.load(Ordering::Relaxed) > 0 {
                let (g, _) = self
                    .uring()
                    .in_flight_cvar
                    .wait_timeout(guard, Duration::from_millis(10))
                    .unwrap();
                guard = g;
            }

            if self
                .uring()
                .fixed_buffers_registered
                .load(Ordering::Acquire)
            {
                if let Some(ring) = &self.uring().ring {
                    let _ = match ring {
                        IoUringWrapper::Standard(ring) => {
                            let ring = ring.lock().unwrap();
                            ring.submitter().unregister_buffers()
                        }
                        IoUringWrapper::Big(ring) => {
                            let ring = ring.lock().unwrap();
                            ring.submitter().unregister_buffers()
                        }
                    };
                }
                self.uring()
                    .fixed_buffers_registered
                    .store(false, Ordering::Release);
                published_regions.clear();
            }
        }

        if let Some(engine) = self.uring.as_mut() {
            if let Some(handle) = engine.worker.take() {
                let _ = handle.join();
            }
        }

        self.device.close().map_err(device_error_to_pyerr)?;
        self.closed.store(true, Ordering::Relaxed);
        Ok(())
    }
}

impl Drop for RawBlockDevice {
    fn drop(&mut self) {
        if !self.closed.load(Ordering::Relaxed) {
            Python::with_gil(|py| {
                let _ = py.allow_threads(|| self.do_close());
            });
        }
    }
}

#[pymodule]
fn lmcache_rust_raw_block_io(py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "NvmeUnrecoveredReadError",
        py.get_type::<NvmeUnrecoveredReadError>(),
    )?;
    m.add_class::<RawBlockDevice>()?;
    Ok(())
}

#[cfg(test)]
mod tests;
