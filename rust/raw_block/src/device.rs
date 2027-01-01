// SPDX-License-Identifier: Apache-2.0

use std::os::unix::io::RawFd;

use crate::error::DeviceError;
use crate::posix::{discard_range, pread_into, pwrite_from_ptr, FdGuard};

/// Synchronous raw-device handle.
///
/// This type owns the descriptor and cached size but knows nothing about
/// Python. The PyO3 `RawBlockDevice` is the adapter around it; io_uring stays
/// in the adapter until Phase 2b.
pub(crate) struct Device {
    fd: FdGuard,
    size: u64,
}

impl Device {
    pub(crate) fn new(fd: RawFd, size: u64) -> Self {
        Self {
            fd: FdGuard::new(fd),
            size,
        }
    }

    pub(crate) fn fd(&self) -> RawFd {
        self.fd.fd()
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
        unsafe { pwrite_from_ptr(self.fd(), offset, src, len) }
    }

    /// Discard `length` bytes at `offset`; see `posix::discard_range`.
    pub(crate) fn discard(&self, offset: u64, length: u64) -> Result<(), DeviceError> {
        discard_range(self.fd(), offset, length)
    }

    pub(crate) fn close(&mut self) -> Result<(), DeviceError> {
        self.fd.close()
    }
}
