// SPDX-License-Identifier: Apache-2.0

use super::object_key_identity::{ObjectKeyContext, ObjectKeyIdentity, ObjectKeyRef};
use num_bigint::BigInt;
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyIterator, PyMapping, PySlice, PyString};
use std::sync::Arc;

struct ObjectKeyBatchData {
    hashes: HashBytes,
    hash_ranges: HashRanges,
    kv_ranks: Vec<BigInt>,
    context: Arc<ObjectKeyContext>,
}

enum HashBytes {
    Owned(Vec<u8>),
    Packed(PyBackedBytes),
}

impl AsRef<[u8]> for HashBytes {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Packed(bytes) => bytes,
        }
    }
}

enum HashRanges {
    Offsets(Vec<usize>),
    Fixed(usize),
}

impl HashRanges {
    fn range(&self, position: usize) -> std::ops::Range<usize> {
        match self {
            Self::Offsets(offsets) => offsets[position]..offsets[position + 1],
            Self::Fixed(width) => position * width..(position + 1) * width,
        }
    }
}

/// A batch for one group, ordered by chunk hash then by KV rank.
// Keep the default slots so CPython leaves negative indexing to __getitem__.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct ObjectKeyBatch {
    data: Arc<ObjectKeyBatchData>,
    selection: Option<Arc<Vec<usize>>>,
    start: isize,
    step: isize,
    len: isize,
}

impl ObjectKeyBatch {
    pub(super) fn from_parts<'a>(
        chunk_hashes: impl ExactSizeIterator<Item = &'a [u8]>,
        kv_ranks: Vec<BigInt>,
        context: Arc<ObjectKeyContext>,
    ) -> Option<Self> {
        let len = chunk_hashes.len().checked_mul(kv_ranks.len())?;
        if len == 0 {
            return Some(Self::empty(context));
        }
        let len = isize::try_from(len).ok()?;
        let mut hashes = Vec::new();
        let mut hash_offsets = Vec::with_capacity(chunk_hashes.len() + 1);
        hash_offsets.push(0);
        for hash in chunk_hashes {
            hashes.extend_from_slice(hash);
            hash_offsets.push(hashes.len());
        }
        Some(Self::from_data(
            ObjectKeyBatchData {
                hashes: HashBytes::Owned(hashes),
                hash_ranges: HashRanges::Offsets(hash_offsets),
                kv_ranks,
                context,
            },
            len,
        ))
    }

    fn empty(context: Arc<ObjectKeyContext>) -> Self {
        Self::from_data(
            ObjectKeyBatchData {
                hashes: HashBytes::Owned(Vec::new()),
                hash_ranges: HashRanges::Offsets(Vec::new()),
                kv_ranks: Vec::new(),
                context,
            },
            0,
        )
    }

    fn from_data(data: ObjectKeyBatchData, len: isize) -> Self {
        Self {
            data: Arc::new(data),
            selection: None,
            start: 0,
            step: 1,
            len,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.len as usize
    }

    /// Borrow a key without cloning its rank, hash bytes, or context.
    pub(super) fn get_key(&self, index: usize) -> Option<ObjectKeyRef<'_>> {
        if index >= self.len() {
            return None;
        }
        let position = self.position(index);
        let chunk = position / self.data.kv_ranks.len();
        let rank = position % self.data.kv_ranks.len();
        Some(ObjectKeyRef {
            chunk_hash: &self.data.hashes.as_ref()[self.data.hash_ranges.range(chunk)],
            kv_rank: &self.data.kv_ranks[rank],
            context: &self.data.context,
        })
    }

    fn position(&self, index: usize) -> usize {
        let position = (self.start + index as isize * self.step) as usize;
        self.selection
            .as_ref()
            .map_or(position, |indices| indices[position])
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
            selection: self.selection.clone(),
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

    /// Build a batch from fixed-width hashes in the chunk range [start, end).
    /// Ranks expand inside each chunk. Invalid widths or ranges raise ValueError.
    #[staticmethod]
    #[pyo3(signature = (hashes, width, start, end, kv_ranks, model_name, object_group_id, cache_salt, tags))]
    #[allow(clippy::too_many_arguments)]
    fn from_packed(
        hashes: &Bound<'_, PyBytes>,
        width: BigInt,
        start: BigInt,
        end: BigInt,
        kv_ranks: Vec<BigInt>,
        model_name: &Bound<'_, PyString>,
        object_group_id: BigInt,
        cache_salt: &Bound<'_, PyString>,
        tags: &Bound<'_, PyMapping>,
    ) -> PyResult<Self> {
        let to_usize = |value: BigInt| {
            usize::try_from(value)
                .map_err(|_| PyValueError::new_err("invalid packed chunk hash range"))
        };
        let width = to_usize(width)?;
        let start = to_usize(start)?;
        let end = to_usize(end)?;
        let bytes = hashes.as_bytes();
        if width == 0 || bytes.len() % width != 0 || start > end || end > bytes.len() / width {
            return Err(PyValueError::new_err("invalid packed chunk hash range"));
        }
        let len = (end - start)
            .checked_mul(kv_ranks.len())
            .and_then(|len| isize::try_from(len).ok())
            .ok_or_else(|| PyOverflowError::new_err("too many keys in batch"))?;
        let context =
            ObjectKeyContext::new(model_name, object_group_id, Some(cache_salt), Some(tags))?;
        let context = Arc::new(context);
        if len == 0 {
            return Ok(Self::empty(context));
        }
        // Only retain an entire immutable buffer. Copy subranges to avoid
        // pinning unused chunks, and subclasses to avoid cycles via attributes.
        let hashes =
            if start == 0 && end * width == bytes.len() && hashes.is_exact_instance_of::<PyBytes>()
            {
                HashBytes::Packed(hashes.clone().into())
            } else {
                HashBytes::Owned(bytes[start * width..end * width].to_vec())
            };
        Ok(Self::from_data(
            ObjectKeyBatchData {
                hashes,
                hash_ranges: HashRanges::Fixed(width),
                kv_ranks,
                context,
            },
            len,
        ))
    }

    /// Gather nonnegative positions in this view, preserving order and duplicates.
    /// A position beyond the last key raises IndexError.
    fn select(&self, positions: Vec<BigInt>) -> PyResult<Self> {
        let len = isize::try_from(positions.len())
            .map_err(|_| PyOverflowError::new_err("too many keys in batch"))?;
        let limit = BigInt::from(self.len());
        let mut selection = Vec::with_capacity(positions.len());
        // Flatten nested selections so lookup never walks a chain of views.
        for pos in positions {
            if pos >= limit {
                return Err(PyIndexError::new_err("object key batch index out of range"));
            }
            let pos = usize::try_from(pos)
                .map_err(|_| PyOverflowError::new_err("can't convert negative int to unsigned"))?;
            selection.push(self.position(pos));
        }
        Ok(Self {
            data: Arc::clone(&self.data),
            selection: Some(Arc::new(selection)),
            start: 0,
            step: 1,
            len,
        })
    }

    fn __len__(&self) -> usize {
        self.len()
    }

    fn __reversed__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        let start = if self.len == 0 {
            self.start
        } else {
            self.start + (self.len - 1) * self.step
        };
        let view = Self {
            data: Arc::clone(&self.data),
            selection: self.selection.clone(),
            start,
            step: -self.step,
            len: self.len,
        };
        Py::new(py, view)?.bind(py).as_any().try_iter()
    }

    fn __getitem__(&self, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = item.py();
        if let Ok(slice) = item.cast::<PySlice>() {
            return Ok(Py::new(py, self.slice(slice)?)?.into_any());
        }

        // SAFETY: item is valid while attached to Python. PyNumber_Index returns
        // a new reference on success or null with a Python exception on failure.
        let index =
            unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Index(item.as_ptr()))? };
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
