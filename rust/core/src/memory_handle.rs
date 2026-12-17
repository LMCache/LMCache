// SPDX-License-Identifier: Apache-2.0

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::sync::Arc;

/// A read lease over an immutable allocation. Only Rust can issue one.
#[pyclass(frozen, from_py_object, module = "lmcache.v1.distributed._rust_core")]
#[derive(Clone)]
pub struct MemoryHandle {
    allocation: Arc<[u8]>,
    #[pyo3(get)]
    offset: usize,
    #[pyo3(get)]
    used_size: usize,
}

impl MemoryHandle {
    /// Reject payloads outside the allocation and overflowing pool offsets.
    pub fn new(allocation: Arc<[u8]>, offset: usize, used_size: usize) -> Option<Self> {
        offset.checked_add(allocation.len())?;
        if used_size > allocation.len() {
            return None;
        }
        Some(Self {
            allocation,
            offset,
            used_size,
        })
    }

    /// Borrow the live payload, excluding allocation padding.
    pub fn as_bytes(&self) -> &[u8] {
        &self.allocation[..self.used_size]
    }
}

#[pymethods]
impl MemoryHandle {
    #[getter]
    fn extent(&self) -> usize {
        self.allocation.len()
    }

    /// Copy the payload only when a Python consumer requests it.
    fn read<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn last_reader_owns_the_allocation() {
        let block: Arc<[u8]> = Arc::from(&b"abc__"[..]);
        let owner = Arc::downgrade(&block);
        let first = MemoryHandle::new(block.clone(), 64, 3).unwrap();
        let second = first.clone();
        assert_eq!((first.offset, first.extent(), first.used_size), (64, 5, 3));
        assert_eq!(first.as_bytes().as_ptr(), block.as_ptr());
        drop(block);
        drop(first);
        std::thread::spawn(move || assert_eq!(second.as_bytes(), b"abc"))
            .join()
            .unwrap();
        assert!(owner.upgrade().is_none());
    }

    #[test]
    fn validate_physical_and_logical_bounds() {
        let block: Arc<[u8]> = Arc::from(&b"ab"[..]);
        assert!(MemoryHandle::new(block.clone(), 0, 3).is_none());
        assert!(MemoryHandle::new(block.clone(), usize::MAX - 1, 1).is_none());
        assert!(MemoryHandle::new(block, 0, 0)
            .unwrap()
            .as_bytes()
            .is_empty());
    }
}
