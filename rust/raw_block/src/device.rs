// SPDX-License-Identifier: Apache-2.0

use std::os::unix::io::RawFd;

use crate::blkio_device::BlkioSession;
use crate::error::DeviceError;
use crate::posix::{pread_into, pwrite_from_ptr, FdGuard};

/// Synchronous raw-device handle.
///
/// This type owns the descriptor and cached size but knows nothing about
/// Python. The PyO3 `RawBlockDevice` is the adapter around it; io_uring stays
/// in the adapter until Phase 2b.
///
/// A device is backed either by a POSIX descriptor or, for
/// `io_engine="libblkio"`, by a libblkio session that owns its own connection
/// to the device. `read`/`write`/`close` dispatch to whichever is present.
pub(crate) struct Device {
    fd: Option<FdGuard>,
    blkio: Option<BlkioSession>,
    size: u64,
}

impl Device {
    pub(crate) fn new(fd: RawFd, size: u64) -> Self {
        Self {
            fd: Some(FdGuard::new(fd)),
            blkio: None,
            size,
        }
    }

    /// Wrap an open libblkio session; the device has no POSIX descriptor.
    #[cfg(feature = "blkio")]
    pub(crate) fn from_blkio(session: BlkioSession, size: u64) -> Self {
        Self {
            fd: None,
            blkio: Some(session),
            size,
        }
    }

    /// Return the POSIX descriptor, or -1 for a libblkio-backed device.
    pub(crate) fn fd(&self) -> RawFd {
        self.fd.as_ref().map_or(-1, FdGuard::fd)
    }

    pub(crate) fn size(&self) -> u64 {
        self.size
    }

    /// # Safety
    ///
    /// - `dst` must be valid for writes of `len` bytes for the duration of the call.
    /// - The caller must ensure no concurrent write aliases the same bytes.
    /// - The descriptor must stay open for the duration of the call; `&self` keeps it alive.
    /// - `pread` is positional, so concurrent `&self` reads are sound.
    pub(crate) unsafe fn read(
        &self,
        offset: u64,
        dst: *mut u8,
        len: usize,
    ) -> Result<(), DeviceError> {
        #[cfg(feature = "blkio")]
        if let Some(session) = &self.blkio {
            return session.do_aligned_io(true, offset, dst, len);
        }
        unsafe { pread_into(self.fd(), offset, dst, len) }
    }

    /// # Safety
    ///
    /// - `src` must be valid for reads of `len` bytes for the duration of the call.
    /// - The caller must ensure no concurrent write aliases the same bytes.
    /// - The descriptor must stay open for the duration of the call; `&self` keeps it alive.
    /// - `pwrite` is positional, so concurrent `&self` writes at disjoint offsets are sound.
    pub(crate) unsafe fn write(
        &self,
        offset: u64,
        src: *const u8,
        len: usize,
    ) -> Result<(), DeviceError> {
        #[cfg(feature = "blkio")]
        if let Some(session) = &self.blkio {
            return session.do_aligned_io(false, offset, src as *mut u8, len);
        }
        unsafe { pwrite_from_ptr(self.fd(), offset, src, len) }
    }

    /// Release the descriptor or libblkio session. Idempotent.
    pub(crate) fn close(&mut self) -> Result<(), DeviceError> {
        // Dropping the session destroys the libblkio instance.
        self.blkio = None;
        match self.fd.as_mut() {
            Some(fd) => fd.close(),
            None => Ok(()),
        }
    }
}
