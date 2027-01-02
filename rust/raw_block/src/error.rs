// SPDX-License-Identifier: Apache-2.0

/// Errors produced by the synchronous device path.
///
/// The core device layer does not construct Python exceptions; the PyO3
/// adapter owns that mapping so the same operations can later be reused by a
/// native caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DeviceError {
    /// A syscall failed with `errno`; the adapter maps this to `OSError`.
    Io { errno: i32, message: String },
    /// A non-syscall runtime failure, mapped to `RuntimeError`.
    Runtime(String),
    /// Invalid caller input, mapped to `ValueError`.
    Value(String),
    /// A non-zero NVMe status word, mapped to `OSError`.
    NvmeStatus { status: i32, message: String },
    /// An NVMe unrecovered read error (UECC), mapped to the existing
    /// `NvmeUnrecoveredReadError` Python subclass.
    NvmeUnrecoveredRead { status: i32, message: String },
}

impl DeviceError {
    pub(crate) fn io(errno: i32, message: impl Into<String>) -> Self {
        Self::Io {
            errno,
            message: message.into(),
        }
    }

    pub(crate) fn runtime(message: impl Into<String>) -> Self {
        Self::Runtime(message.into())
    }

    pub(crate) fn value(message: impl Into<String>) -> Self {
        Self::Value(message.into())
    }

    pub(crate) fn nvme_status(status: i32, message: impl Into<String>) -> Self {
        Self::NvmeStatus {
            status,
            message: message.into(),
        }
    }

    pub(crate) fn nvme_unrecovered_read(status: i32, message: impl Into<String>) -> Self {
        Self::NvmeUnrecoveredRead {
            status,
            message: message.into(),
        }
    }
}
