// SPDX-License-Identifier: Apache-2.0

use std::ffi::CString;
use std::os::unix::io::RawFd;

use crate::error::DeviceError;
use crate::sys::{errno, BLKGETSIZE64};

// POSIX guarantees EINTR means no bytes were transferred, so the same
// pointer/length can be retried. Keep this policy next to the syscall so it
// stays aligned with the io_uring retry set.
pub(crate) fn retryable_sync_errno(err: i32) -> bool {
    err == libc::EINTR
}

// Low-level write loop that retries until all bytes are written.
// This isolates the raw syscalls from Python-facing logic.
pub(crate) unsafe fn pwrite_from_ptr(
    fd: RawFd,
    mut offset: u64,
    mut ptr: *const u8,
    mut len: usize,
) -> Result<(), DeviceError> {
    while len > 0 {
        // SAFETY: caller guarantees ptr is valid for len bytes.
        let n = unsafe { libc::pwrite(fd, ptr as *const libc::c_void, len, offset as libc::off_t) };
        if n < 0 {
            let err = errno();
            if retryable_sync_errno(err) {
                continue;
            }
            return Err(DeviceError::io(err, "pwrite failed"));
        }
        let n = n as usize;
        offset += n as u64;
        // SAFETY: advance ptr by n bytes.
        unsafe {
            ptr = ptr.add(n);
        }
        len -= n;
    }
    Ok(())
}

// Low-level read loop that retries until all bytes are read.
// We treat EOF as an error because the caller expects a full read.
pub(crate) unsafe fn pread_into(
    fd: RawFd,
    offset: u64,
    mut dst: *mut u8,
    mut size: usize,
) -> Result<(), DeviceError> {
    let mut off = offset;
    while size > 0 {
        // SAFETY: pread writes into dst for size bytes.
        let n = unsafe { libc::pread(fd, dst as *mut libc::c_void, size, off as libc::off_t) };
        if n < 0 {
            let err = errno();
            if retryable_sync_errno(err) {
                continue;
            }
            return Err(DeviceError::io(err, "pread failed"));
        }
        if n == 0 {
            return Err(DeviceError::runtime("unexpected EOF"));
        }
        let n = n as usize;
        // SAFETY: advance dst by n bytes.
        unsafe {
            dst = dst.add(n);
        }
        off += n as u64;
        size -= n;
    }
    Ok(())
}

// Determine file/device size in bytes (ioctl for block device, fstat fallback).
pub(crate) fn fd_size_bytes(fd: RawFd) -> Result<u64, DeviceError> {
    // Try ioctl first (block device / loop device).
    let mut size: u64 = 0;
    // SAFETY: ioctl expects pointer to u64 for BLKGETSIZE64.
    let rc = unsafe { libc::ioctl(fd, BLKGETSIZE64, &mut size as *mut u64) };
    if rc == 0 {
        return Ok(size);
    }

    // Fallback to fstat for regular files.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let rc2 = unsafe { libc::fstat(fd, &mut st as *mut libc::stat) };
    if rc2 != 0 {
        return Err(DeviceError::io(errno(), "fstat failed"));
    }
    Ok(st.st_size as u64)
}

/// Check if device path is a character device (e.g., /dev/ng0n1)
pub(crate) fn is_character_device(path: &str) -> Result<bool, DeviceError> {
    let cpath = CString::new(path).map_err(|_| DeviceError::value("path contains NUL"))?;

    // SAFETY: stat call
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::stat(cpath.as_ptr(), &mut st as *mut libc::stat) };

    if rc != 0 {
        return Err(DeviceError::io(errno(), "stat failed"));
    }

    Ok((st.st_mode & libc::S_IFMT) == libc::S_IFCHR)
}

pub(crate) struct FdGuard {
    fd: RawFd,
}

impl FdGuard {
    /// Takes ownership of an open file descriptor.
    ///
    /// Args:
    /// - `fd`: a descriptor returned by a successful `open()`.
    pub(crate) fn new(fd: RawFd) -> Self {
        debug_assert!(fd >= 0);
        FdGuard { fd }
    }

    pub(crate) fn fd(&self) -> RawFd {
        self.fd
    }

    // `close(2)` releases the descriptor even when it reports an error, so a
    // retry could close a descriptor number that another thread has reused.
    // Publish the closed state before checking the return value.
    pub(crate) fn close(&mut self) -> Result<(), DeviceError> {
        if self.fd >= 0 {
            let rc = unsafe { libc::close(self.fd) };
            self.fd = -1;
            if rc != 0 {
                return Err(DeviceError::io(errno(), "close failed"));
            }
        }
        Ok(())
    }

    /// Releases ownership of the fd to the caller, disarming the guard so the
    /// descriptor is not closed on drop.
    ///
    /// Returns the raw descriptor, now owned by the caller.
    pub(crate) fn disarm(self) -> RawFd {
        let fd = self.fd;
        std::mem::forget(self);
        fd
    }
}

impl Drop for FdGuard {
    fn drop(&mut self) {
        // SAFETY: `fd` was returned by a successful `open()` and ownership has
        // not been released via `disarm()`, so this is the only close of this
        // descriptor. A close error is intentionally swallowed: `close()` is
        // the reporting path, and retrying could close a reused descriptor.
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
        }
    }
}
