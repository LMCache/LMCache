// SPDX-License-Identifier: Apache-2.0

//! libblkio session for [`RawBlockDevice`](super::RawBlockDevice).
//!
//! When `io_engine = "libblkio"` is passed to [`RawBlockDevice::new()`], the
//! constructor opens a [`BlkioSession`] and the I/O paths dispatch through
//! [`BlkioSession::do_aligned_io()`].
//!
//! Design notes:
//! - Each device owns a single `blkio` handle + queue 0.
//! - libblkio queues are not thread-safe, but `RawBlockDevice` releases the
//!   GIL during I/O, so several Python threads can issue reads/writes on the
//!   same device concurrently.  The handle and queue pointers are therefore
//!   kept *inside* a `Mutex`; the only way to reach them is through the lock,
//!   which serializes the whole map -> submit -> wait -> unmap sequence.
//! - Per-I/O buffer registration (`map_mem_region` / `unmap_mem_region`) is
//!   used.  This matches the NIXL `registerBlkioBuf` pattern and keeps the
//!   implementation simple at the cost of some overhead per I/O.

use std::ffi::CString;
use std::os::raw::c_void;
use std::ptr;
use std::sync::Mutex;

use crate::blkio_ffi;
use crate::error::DeviceError;

/// Convert a negative libblkio error code to a `DeviceError` (raised to Python
/// as `RuntimeError`).
fn blkio_err(msg: &str, code: i32) -> DeviceError {
    let errno_str = unsafe {
        let p = libc::strerror(-code);
        if p.is_null() {
            "unknown error".to_string()
        } else {
            std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    DeviceError::runtime(format!("{msg}: {errno_str}"))
}

/// Raw libblkio pointers.  Only reachable through [`BlkioSession`]'s mutex.
struct BlkioHandles {
    handle: *mut blkio_ffi::blkio,
    queue: *mut blkio_ffi::blkioq,
}

// SAFETY: libblkio handles may be used from any thread as long as access is
// not concurrent.  `BlkioHandles` is only ever accessed through
// `BlkioSession::inner`, whose `Mutex` guarantees exclusive access.
unsafe impl Send for BlkioHandles {}

/// An open libblkio instance with a single queue, safe to share across threads.
///
/// All I/O is serialized by an internal mutex.  The instance is destroyed
/// when the session is dropped.
pub(crate) struct BlkioSession {
    inner: Mutex<BlkioHandles>,
}

impl BlkioSession {
    /// Open a block device via libblkio.
    ///
    /// Args:
    ///     path: block device or file path.
    ///     writable: open for writing as well.
    ///     use_odirect: enable O_DIRECT.
    ///     blkio_driver: libblkio driver name (e.g. "io_uring",
    ///         "virtio-blk-vhost-user").
    ///
    /// Returns:
    ///     `(session, capacity_bytes)` on success.
    ///
    /// Errors (raised to Python by the adapter):
    ///     ValueError: if `path` is empty or an argument contains a NUL byte.
    ///     RuntimeError: if any libblkio setup call fails.
    pub(crate) fn open(
        path: &str,
        writable: bool,
        use_odirect: bool,
        blkio_driver: &str,
    ) -> Result<(Self, u64), DeviceError> {
        if path.is_empty() {
            return Err(DeviceError::value("path must not be empty"));
        }

        let c_driver = CString::new(blkio_driver)
            .map_err(|_| DeviceError::value("blkio_driver contains null byte"))?;
        let c_path =
            CString::new(path).map_err(|_| DeviceError::value("path contains null byte"))?;

        let mut handle: *mut blkio_ffi::blkio = ptr::null_mut();
        let ret = unsafe { blkio_ffi::blkio_create(c_driver.as_ptr(), &mut handle) };
        if ret < 0 {
            return Err(blkio_err("blkio_create failed", ret));
        }
        // From here on, `session` owns `handle` and destroys it on any early
        // return via `Drop`.
        let session = Self {
            inner: Mutex::new(BlkioHandles {
                handle,
                queue: ptr::null_mut(),
            }),
        };

        let c_name_path = CString::new("path").unwrap();
        let ret =
            unsafe { blkio_ffi::blkio_set_str(handle, c_name_path.as_ptr(), c_path.as_ptr()) };
        if ret < 0 {
            return Err(blkio_err("blkio set path failed", ret));
        }

        if use_odirect {
            let c_name = CString::new("direct").unwrap();
            let ret = unsafe { blkio_ffi::blkio_set_bool(handle, c_name.as_ptr(), true) };
            if ret < 0 {
                return Err(blkio_err("blkio enable O_DIRECT failed", ret));
            }
        }

        if !writable {
            let c_name = CString::new("read-only").unwrap();
            let ret = unsafe { blkio_ffi::blkio_set_bool(handle, c_name.as_ptr(), true) };
            if ret < 0 {
                return Err(blkio_err("blkio set read-only failed", ret));
            }
        }

        let ret = unsafe { blkio_ffi::blkio_connect(handle) };
        if ret < 0 {
            return Err(blkio_err("blkio_connect failed", ret));
        }
        let ret = unsafe { blkio_ffi::blkio_start(handle) };
        if ret < 0 {
            return Err(blkio_err("blkio_start failed", ret));
        }

        let queue = unsafe { blkio_ffi::blkio_get_queue(handle, 0) };
        if queue.is_null() {
            return Err(DeviceError::runtime("blkio_get_queue(0) returned null"));
        }

        let mut capacity: u64 = 0;
        let c_cap = CString::new("capacity").unwrap();
        let ret = unsafe { blkio_ffi::blkio_get_uint64(handle, c_cap.as_ptr(), &mut capacity) };
        if ret < 0 {
            return Err(blkio_err("blkio query capacity failed", ret));
        }

        session.lock()?.queue = queue;
        Ok((session, capacity))
    }

    /// Submit one I/O and synchronously wait for its completion.
    ///
    /// Holds the session lock for the full map -> submit -> wait -> unmap
    /// sequence so concurrent callers never share the queue or overlap
    /// mapped regions.
    ///
    /// Args:
    ///     is_read: `true` for a read into `buf`, `false` for a write from it.
    ///     offset: device byte offset.
    ///     buf: buffer pointer; must satisfy the device alignment rules and
    ///         stay valid for `len` bytes until this call returns.
    ///     len: transfer length in bytes.
    ///
    /// Errors (raised to Python by the adapter):
    ///     RuntimeError: if the lock is poisoned or any libblkio call fails.
    pub(crate) fn do_aligned_io(
        &self,
        is_read: bool,
        offset: u64,
        buf: *mut u8,
        len: usize,
    ) -> Result<(), DeviceError> {
        let guard = self.lock()?;
        let (handle, queue) = (guard.handle, guard.queue);

        let region = blkio_ffi::blkio_mem_region {
            addr: buf as *mut c_void,
            len,
            iova: 0,
            fd_offset: 0,
            fd: -1,
            flags: 0,
        };
        let ret = unsafe { blkio_ffi::blkio_map_mem_region(handle, &region) };
        if ret < 0 {
            return Err(blkio_err("blkio_map_mem_region failed", ret));
        }

        let mut comp = blkio_ffi::blkio_completion {
            user_data: ptr::null_mut(),
            error_msg: ptr::null(),
            ret: 0,
            reserved_: [0u8; 12],
        };
        unsafe {
            if is_read {
                blkio_ffi::blkioq_read(queue, offset, buf as *mut c_void, len, ptr::null_mut(), 0);
            } else {
                blkio_ffi::blkioq_write(
                    queue,
                    offset,
                    buf as *const c_void,
                    len,
                    ptr::null_mut(),
                    0,
                );
            }
        }
        let ret = unsafe { blkio_ffi::blkioq_do_io(queue, &mut comp, 1, 1, ptr::null_mut()) };
        unsafe { blkio_ffi::blkio_unmap_mem_region(handle, &region) };

        if ret < 0 {
            return Err(blkio_err("blkioq_do_io failed", ret));
        }
        if comp.ret < 0 {
            return Err(blkio_err("blkio I/O completion error", comp.ret));
        }
        Ok(())
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, BlkioHandles>, DeviceError> {
        self.inner
            .lock()
            .map_err(|_| DeviceError::runtime("blkio session lock poisoned"))
    }
}

impl Drop for BlkioSession {
    fn drop(&mut self) {
        let h = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        if !h.handle.is_null() {
            unsafe { blkio_ffi::blkio_destroy(&mut h.handle) };
            h.handle = ptr::null_mut();
            h.queue = ptr::null_mut();
        }
    }
}
