// SPDX-License-Identifier: Apache-2.0

use super::object_key_identity::{ObjectKeyContext, ObjectKeyIdentity, ObjectKeyRef};
use num_bigint::BigInt;
use pyo3::exceptions::{PyIndexError, PyOverflowError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyMapping, PySlice, PyString};
use std::sync::{Arc, Once};

struct ObjectKeyBatchData {
    hashes: Vec<u8>,
    hash_offsets: Vec<usize>,
    kv_ranks: Vec<BigInt>,
    context: Arc<ObjectKeyContext>,
}

/// A batch for one group, ordered by chunk hash then by KV rank.
#[pyclass(frozen, sequence, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct ObjectKeyBatch {
    data: Arc<ObjectKeyBatchData>,
    start: isize,
    step: isize,
    len: isize,
}

impl ObjectKeyBatch {
    pub(super) fn add_to_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
        static INIT_SEQUENCE_ITEM: Once = Once::new();
        let batch_type = module.py().get_type::<Self>();
        INIT_SEQUENCE_ITEM.call_once(|| {
            let type_ptr = batch_type.as_ptr().cast::<ffi::PyTypeObject>();
            // SAFETY: PyO3 creates the sequence table for __len__. Install the
            // callback once, before publishing this type to Python callers.
            unsafe {
                (*(*type_ptr).tp_as_sequence).sq_item = Some(Self::sequence_item);
            }
        });
        module.add("ObjectKeyBatch", batch_type)
    }

    unsafe extern "C" fn sequence_item(
        batch: *mut ffi::PyObject,
        index: ffi::Py_ssize_t,
    ) -> *mut ffi::PyObject {
        // SAFETY: CPython calls this slot with a live batch and an attached
        // thread. PyObject_GetItem uses the batch's mapping subscript slot.
        unsafe {
            // CPython has already adjusted negative sequence indices.
            if index < 0 {
                ffi::PyErr_SetString(
                    ffi::PyExc_IndexError,
                    c"object key batch index out of range".as_ptr(),
                );
                return std::ptr::null_mut();
            }
            let key = ffi::PyLong_FromSsize_t(index);
            if key.is_null() {
                return std::ptr::null_mut();
            }
            let item = ffi::PyObject_GetItem(batch, key);
            ffi::Py_DECREF(key);
            item
        }
    }

    pub(super) fn from_parts<'a>(
        chunk_hashes: impl ExactSizeIterator<Item = &'a [u8]>,
        kv_ranks: Vec<BigInt>,
        context: Arc<ObjectKeyContext>,
    ) -> Option<Self> {
        let len = chunk_hashes.len().checked_mul(kv_ranks.len())?;
        let len = isize::try_from(len).ok()?;
        let mut hashes = Vec::new();
        let mut hash_offsets = Vec::with_capacity(chunk_hashes.len() + 1);
        hash_offsets.push(0);
        for hash in chunk_hashes {
            hashes.extend_from_slice(hash);
            hash_offsets.push(hashes.len());
        }
        Some(Self {
            data: Arc::new(ObjectKeyBatchData {
                hashes,
                hash_offsets,
                kv_ranks,
                context,
            }),
            start: 0,
            step: 1,
            len,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.len as usize
    }

    /// Borrow a key without cloning its rank, hash bytes, or context.
    pub(super) fn get_key(&self, index: usize) -> Option<ObjectKeyRef<'_>> {
        if index >= self.len() {
            return None;
        }
        let position = (self.start + index as isize * self.step) as usize;
        let chunk = position / self.data.kv_ranks.len();
        let rank = position % self.data.kv_ranks.len();
        let start = self.data.hash_offsets[chunk];
        let end = self.data.hash_offsets[chunk + 1];
        Some(ObjectKeyRef {
            chunk_hash: &self.data.hashes[start..end],
            kv_rank: &self.data.kv_ranks[rank],
            context: &self.data.context,
        })
    }

    fn slice(&self, slice: &Bound<'_, PySlice>) -> PyResult<Self> {
        let indices = slice.indices(self.len)?;
        let len = indices.slicelength as isize;
        // Empty views never dereference their start. The stride is immaterial
        // for a singleton and need not multiply potentially huge slice steps.
        let start = if len == 0 {
            0
        } else {
            self.start + indices.start * self.step
        };
        let step = if len < 2 { 1 } else { self.step * indices.step };
        Ok(Self {
            data: Arc::clone(&self.data),
            start,
            step,
            len,
        })
    }
}

#[pymethods]
impl ObjectKeyBatch {
    /// Snapshot the hashes, ranks and one group's common identity fields.
    #[new]
    #[pyo3(signature = (chunk_hashes, kv_ranks, model_name, object_group_id=BigInt::ZERO, cache_salt=None, tags=None))]
    fn new(
        chunk_hashes: Vec<Bound<'_, PyBytes>>,
        kv_ranks: Vec<BigInt>,
        model_name: &Bound<'_, PyString>,
        object_group_id: BigInt,
        cache_salt: Option<&Bound<'_, PyString>>,
        tags: Option<&Bound<'_, PyMapping>>,
    ) -> PyResult<Self> {
        let context = ObjectKeyContext::new(model_name, object_group_id, cache_salt, tags)?;
        Self::from_parts(
            chunk_hashes.iter().map(|hash| hash.as_bytes()),
            kv_ranks,
            Arc::new(context),
        )
        .ok_or_else(|| PyOverflowError::new_err("too many keys in batch"))
    }

    fn __len__(&self) -> usize {
        self.len()
    }

    fn __getitem__(&self, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = item.py();
        if let Ok(slice) = item.cast::<PySlice>() {
            return Ok(Py::new(py, self.slice(slice)?)?.into_any());
        }

        // SAFETY: item is valid while attached to Python. PyNumber_Index returns
        // a new reference on success or null with a Python exception on failure.
        let index = unsafe {
            Bound::from_owned_ptr_or_err(py, pyo3::ffi::PyNumber_Index(item.as_ptr()))?
        };
        let index = index.extract::<isize>().map_err(|err| {
            if err.is_instance_of::<PyOverflowError>(py) {
                PyIndexError::new_err("object key batch index out of range")
            } else {
                err
            }
        })?;
        let index = if index < 0 { index + self.len } else { index };
        let key = usize::try_from(index)
            .ok()
            .and_then(|index| self.get_key(index))
            .ok_or_else(|| PyIndexError::new_err("object key batch index out of range"))?;
        Ok(Py::new(py, ObjectKeyIdentity::from_data(key.into_owned()))?.into_any())
    }
}
