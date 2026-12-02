// SPDX-License-Identifier: Apache-2.0

use pyo3::exceptions::{PyOSError, PyRuntimeError};
use pyo3::prelude::*;

// NVMe identify namespace data structure
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct NvmeIdNs {
    pub(crate) nsze: u64,
    pub(crate) ncap: u64,
    pub(crate) nuse: u64,
    pub(crate) nsfeat: u8,
    pub(crate) nlbaf: u8,
    pub(crate) flbas: u8,
    pub(crate) mc: u8,
    pub(crate) dpc: u8,
    pub(crate) dps: u8,
    pub(crate) nmic: u8,
    pub(crate) rescap: u8,
    pub(crate) fpi: u8,
    pub(crate) dlfeat: u8,
    pub(crate) nawun: u16,
    pub(crate) nawupf: u16,
    pub(crate) nacwu: u16,
    pub(crate) nabsn: u16,
    pub(crate) nabo: u16,
    pub(crate) nabspf: u16,
    pub(crate) noiob: u16,
    pub(crate) nvmcap: [u8; 16],
    pub(crate) npwg: u16,
    pub(crate) npwa: u16,
    pub(crate) npdg: u16,
    pub(crate) npda: u16,
    pub(crate) nows: u16,
    pub(crate) mssrl: u16,
    pub(crate) mcl: u32,
    pub(crate) msrc: u8,
    pub(crate) rsvd81: [u8; 11],
    pub(crate) anagrpid: u32,
    pub(crate) rsvd96: [u8; 3],
    pub(crate) nsattr: u8,
    pub(crate) nvmsetid: u16,
    pub(crate) endgid: u16,
    pub(crate) nguid: [u8; 16],
    pub(crate) eui64: [u8; 8],
    pub(crate) lbaf: [NvmeLbaf; 64],
    pub(crate) vs: [u8; 3712],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct NvmeLbaf {
    pub(crate) ms: u16,
    pub(crate) ds: u8,
    pub(crate) rp: u8,
}

// NVMe admin opcodes
pub(crate) const NVME_ADMIN_IDENTIFY: u8 = 0x06;

// NVMe identify CNS values
pub(crate) const NVME_IDENTIFY_CNS_NS: u32 = 0x00;

// NVMe I/O opcodes
pub(crate) const NVME_IO_READ: u8 = 0x02;
pub(crate) const NVME_IO_WRITE: u8 = 0x01;
pub(crate) const NVME_IO_MGMT_RECV: u8 = 0x12;

// NVMe uring command structure (80 bytes)
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct NvmeUringCmd {
    pub(crate) opcode: u8,
    pub(crate) flags: u8,
    pub(crate) rsvd1: u16,
    pub(crate) nsid: u32,
    pub(crate) cdw2: u32,
    pub(crate) cdw3: u32,
    pub(crate) metadata: u64,
    pub(crate) addr: u64,
    pub(crate) metadata_len: u32,
    pub(crate) data_len: u32,
    pub(crate) cdw10: u32,
    pub(crate) cdw11: u32,
    pub(crate) cdw12: u32,
    pub(crate) cdw13: u32,
    pub(crate) cdw14: u32,
    pub(crate) cdw15: u32,
    pub(crate) rsvd2: [u32; 4],
}

// Linux ioctl for NVMe admin command
// Defined in <linux/nvme_ioctl.h>: NVME_IOCTL_ADMIN_CMD _IOWR ('N', 0x41)
pub(crate) const NVME_IOCTL_ADMIN_CMD: libc::c_ulong = 0xC048_4E41;

// Defined in <linux/nvme_ioctl.h>: NVME_IOCTL_IO_CMD _IOWR ('N', 0x43)
pub(crate) const NVME_IOCTL_IO_CMD: libc::c_ulong = 0xC048_4E43;

// NVMe io_uring_cmd opcodes
pub(crate) const NVME_URING_CMD_IO: u32 = 0xC048_4E80;

// Linux ioctl for NVMe namespace ID
// Defined in <linux/nvme_ioctl.h>: NVME_IOCTL_ID _IO ('N', 0x40)
pub(crate) const NVME_IOCTL_ID: libc::c_ulong = 0x4e40;

// Linux ioctl for block device size in bytes.
// Defined in <linux/fs.h>: BLKGETSIZE64 _IOR(0x12,114,size_t)
pub(crate) const BLKGETSIZE64: libc::c_ulong = 0x8008_1272; // ioctl op to query block size

// Linux ioctl that discards a byte range of a block device.
// Defined in <linux/fs.h>: BLKDISCARD _IO(0x12,119)
#[cfg(target_os = "linux")]
pub(crate) const BLKDISCARD: libc::c_ulong = 0x1277;

// Fetch errno for the last libc call on this thread.
pub(crate) fn errno() -> i32 {
    // SAFETY: libc call.
    #[cfg(target_os = "linux")]
    unsafe {
        *libc::__errno_location()
    }
    #[cfg(target_os = "macos")]
    unsafe {
        *libc::__error()
    }
}

// Convert errno to a Python OSError with a message.
pub(crate) fn os_err(msg: &str) -> PyErr {
    PyOSError::new_err((errno(), msg.to_string()))
}

// Convert an NVMe passthrough ioctl return value to a Python result.
// Negative values are syscall errors reported through errno, while positive
// values are NVMe command completion status codes returned by the kernel.
pub(crate) fn check_nvme_ioctl_result(rc: libc::c_int, msg: &str) -> Result<(), PyErr> {
    if rc < 0 {
        return Err(os_err(msg));
    }
    if rc > 0 {
        return Err(PyRuntimeError::new_err(format!(
            "{msg}: NVMe status 0x{rc:x}"
        )));
    }
    Ok(())
}
