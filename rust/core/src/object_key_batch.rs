// SPDX-License-Identifier: Apache-2.0

use super::object_key_identity::{
    KvRank, ObjectKeyContext, ObjectKeyData, ObjectKeyIdentity, ObjectKeyRef,
};
use num_bigint::BigInt;
use pyo3::exceptions::{PyIndexError, PyMemoryError, PyOverflowError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyIterator, PyMapping, PySlice, PyString};
use std::collections::HashSet;
use std::sync::Arc;

#[derive(Debug)]
pub(super) enum BatchBuildError {
    TooManyKeys,
    Allocation,
}

struct BatchIndex(isize);

impl<'py> FromPyObject<'_, 'py> for BatchIndex {
    type Error = PyErr;

    fn extract(item: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        // SAFETY: item is bound to Python. A null exception clips oversized
        // integers to isize limits, both out of bounds even for negative indexing.
        let index = unsafe { ffi::PyNumber_AsSsize_t(item.as_ptr(), std::ptr::null_mut()) };
        if index == -1 {
            if let Some(err) = PyErr::take(item.py()) {
                return Err(err);
            }
        }
        Ok(Self(index))
    }
}

enum ObjectKeyBatchData {
    Grid {
        hashes: HashBytes,
        hash_ranges: HashRanges,
        kv_ranks: Vec<KvRank>,
        context: Arc<ObjectKeyContext>,
    },
    Keys(Vec<ObjectKeyData>),
}

enum HashBytes {
    Owned(Vec<u8>),
    // Erase the Python owner so dropping an owned batch in a standalone
    // Rust executable does not link the CPython reference-counting API.
    Packed(Box<dyn AsRef<[u8]> + Send + Sync>),
}

impl AsRef<[u8]> for HashBytes {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Packed(bytes) => bytes.as_ref().as_ref(),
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

/// A view over a chunk/rank grid or an ordered list of individual identities.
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
        chunk_hashes: impl ExactSizeIterator<Item = &'a [u8]> + Clone,
        kv_ranks: Vec<BigInt>,
        context: Arc<ObjectKeyContext>,
    ) -> Result<Self, BatchBuildError> {
        let len = chunk_hashes
            .len()
            .checked_mul(kv_ranks.len())
            .and_then(|len| isize::try_from(len).ok())
            .ok_or(BatchBuildError::TooManyKeys)?;
        if len == 0 {
            return Ok(Self::from_data(ObjectKeyBatchData::Keys(Vec::new()), 0));
        }
        let hash_bytes = chunk_hashes
            .clone()
            .try_fold(0usize, |total, hash| total.checked_add(hash.len()))
            .ok_or(BatchBuildError::Allocation)?;
        let offset_count = chunk_hashes
            .len()
            .checked_add(1)
            .ok_or(BatchBuildError::Allocation)?;
        let mut hashes = Vec::new();
        hashes
            .try_reserve(hash_bytes)
            .map_err(|_| BatchBuildError::Allocation)?;
        let mut hash_offsets = Vec::new();
        hash_offsets
            .try_reserve(offset_count)
            .map_err(|_| BatchBuildError::Allocation)?;
        hash_offsets.push(0);
        for hash in chunk_hashes {
            hashes.extend_from_slice(hash);
            hash_offsets.push(hashes.len());
        }
        Ok(Self::from_data(
            ObjectKeyBatchData::Grid {
                hashes: HashBytes::Owned(hashes),
                hash_ranges: HashRanges::Offsets(hash_offsets),
                kv_ranks: kv_ranks.into_iter().map(KvRank::from).collect(),
                context,
            },
            len,
        ))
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

    pub(super) fn keys(
        &self,
    ) -> impl ExactSizeIterator<Item = ObjectKeyRef<'_>> + DoubleEndedIterator {
        (0..self.len()).map(|index| self.key_at(index))
    }

    /// Borrow a key without cloning its rank, hash bytes, or context.
    pub(super) fn get_key(&self, index: usize) -> Option<ObjectKeyRef<'_>> {
        (index < self.len()).then(|| self.key_at(index))
    }

    fn key_at(&self, index: usize) -> ObjectKeyRef<'_> {
        let position = self.position(index);
        match self.data.as_ref() {
            ObjectKeyBatchData::Grid {
                hashes,
                hash_ranges,
                kv_ranks,
                context,
            } => {
                let chunk = position / kv_ranks.len();
                let rank = position % kv_ranks.len();
                ObjectKeyRef {
                    chunk_hash: &hashes.as_ref()[hash_ranges.range(chunk)],
                    kv_rank: &kv_ranks[rank],
                    context,
                }
            }
            ObjectKeyBatchData::Keys(keys) => keys[position].as_key(),
        }
    }

    fn position(&self, index: usize) -> usize {
        let position = (self.start + index as isize * self.step) as usize;
        self.selection
            .as_ref()
            .map_or(position, |indices| indices[position])
    }

    fn slice(&self, start: isize, step: isize, len: isize) -> Self {
        // Empty views never dereference their start. The stride is immaterial
        // for a singleton and need not multiply potentially huge slice steps.
        let start = if len == 0 {
            0
        } else {
            self.start + start * self.step
        };
        let step = if len < 2 { 1 } else { self.step * step };
        Self {
            data: Arc::clone(&self.data),
            selection: self.selection.clone(),
            start,
            step,
            len,
        }
    }
}

#[pymethods]
impl ObjectKeyBatch {
    /// Snapshot mixed Python and native identities, preserving order and duplicates.
    #[staticmethod]
    fn from_identities(identities: Vec<Bound<'_, PyAny>>) -> PyResult<Self> {
        let len = isize::try_from(identities.len())
            .map_err(|_| PyOverflowError::new_err("too many keys in batch"))?;
        let keys = identities
            .iter()
            .map(ObjectKeyIdentity::snapshot)
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self::from_data(ObjectKeyBatchData::Keys(keys), len))
    }

    /// Compare the ordered identities of the two current views.
    fn matches(&self, other: &Self) -> bool {
        self.len() == other.len() && self.keys().eq(other.keys())
    }

    /// Check for repeated identities in the current view.
    fn has_duplicates(&self) -> PyResult<bool> {
        fn repeated<T: Eq + std::hash::Hash>(items: impl Iterator<Item = T>) -> PyResult<bool> {
            let mut seen = HashSet::new();
            for item in items {
                seen.try_reserve(1)
                    .map_err(|_| PyMemoryError::new_err("cannot allocate duplicate check"))?;
                if !seen.insert(item) {
                    return Ok(true);
                }
            }
            Ok(false)
        }

        if self.len() < 2 {
            return Ok(false);
        }
        if let ObjectKeyBatchData::Grid {
            hashes,
            hash_ranges,
            kv_ranks,
            ..
        } = self.data.as_ref()
        {
            let chunks = match hash_ranges {
                HashRanges::Offsets(offsets) => offsets.len() - 1,
                HashRanges::Fixed(width) => hashes.as_ref().len() / width,
            };
            // A complete grid repeats a key exactly when either axis repeats.
            if self.selection.is_none() && self.len() == chunks * kv_ranks.len() {
                let chunk_hashes = (0..chunks).map(|i| &hashes.as_ref()[hash_ranges.range(i)]);
                return Ok(repeated(kv_ranks.iter())? || repeated(chunk_hashes)?);
            }
        }
        repeated(self.keys())
    }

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
            context.shared(),
        )
        .map_err(|error| match error {
            BatchBuildError::TooManyKeys => PyOverflowError::new_err("too many keys in batch"),
            BatchBuildError::Allocation => PyMemoryError::new_err("cannot allocate batch hashes"),
        })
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
        let invalid = || PyValueError::new_err("invalid packed chunk hash range");
        let to_usize = |value: BigInt| usize::try_from(value).map_err(|_| invalid());
        let width = to_usize(width)?;
        let start = to_usize(start)?;
        let end = to_usize(end)?;
        let bytes = hashes.as_bytes();
        if width == 0 || bytes.len() % width != 0 || start > end || end > bytes.len() / width {
            return Err(invalid());
        }
        let len = (end - start)
            .checked_mul(kv_ranks.len())
            .and_then(|len| isize::try_from(len).ok())
            .ok_or_else(|| PyOverflowError::new_err("too many keys in batch"))?;
        let context =
            ObjectKeyContext::new(model_name, object_group_id, Some(cache_salt), Some(tags))?;
        let context = context.shared();
        if len == 0 {
            return Ok(Self::from_data(ObjectKeyBatchData::Keys(Vec::new()), 0));
        }
        // Only retain an entire immutable buffer. Copy subranges to avoid
        // pinning unused chunks, and subclasses to avoid cycles via attributes.
        let hashes =
            if start == 0 && end * width == bytes.len() && hashes.is_exact_instance_of::<PyBytes>()
            {
                HashBytes::Packed(Box::new(PyBackedBytes::from(hashes.clone())))
            } else {
                HashBytes::Owned(bytes[start * width..end * width].to_vec())
            };
        Ok(Self::from_data(
            ObjectKeyBatchData::Grid {
                hashes,
                hash_ranges: HashRanges::Fixed(width),
                kv_ranks: kv_ranks.into_iter().map(KvRank::from).collect(),
                context,
            },
            len,
        ))
    }

    /// Gather nonnegative positions in this view, preserving order and duplicates.
    /// A position beyond the last key raises IndexError.
    fn select(&self, positions: Vec<BatchIndex>) -> PyResult<Self> {
        let len = isize::try_from(positions.len())
            .map_err(|_| PyOverflowError::new_err("too many keys in batch"))?;
        let mut selection = Vec::with_capacity(positions.len());
        // Flatten nested selections so lookup never walks a chain of views.
        for BatchIndex(pos) in positions {
            if pos >= self.len {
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
        let view = self.slice(self.len - 1, -1, self.len);
        Py::new(py, view)?.bind(py).as_any().try_iter()
    }

    fn __getitem__(&self, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = item.py();
        if let Ok(slice) = item.cast::<PySlice>() {
            let s = slice.indices(self.len)?;
            let view = self.slice(s.start, s.step, s.slicelength as isize);
            return Ok(Py::new(py, view)?.into_any());
        }

        let BatchIndex(index) = item.extract()?;
        let index = if index < 0 { index + self.len } else { index };
        let key = usize::try_from(index)
            .ok()
            .and_then(|index| self.get_key(index))
            .ok_or_else(|| PyIndexError::new_err("object key batch index out of range"))?;
        Ok(Py::new(py, ObjectKeyIdentity::from_data(key.into_owned()))?.into_any())
    }
}
