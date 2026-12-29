// SPDX-License-Identifier: Apache-2.0

use self::ObjectKeyBatchData::{ChunkRankGrid, ExplicitKeys};
use super::object_key_identity::{
    KvRank, ObjectKeyContext, ObjectKeyIdentity, ObjectKeyRef, OwnedObjectKey,
};
use num_bigint::BigInt;
use pyo3::exceptions::{PyIndexError, PyMemoryError, PyOverflowError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyIterator, PyMapping, PySlice, PyString};
use std::collections::HashSet;
use std::sync::{Arc, LazyLock};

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

pub(super) enum ObjectKeyBatchData {
    ChunkRankGrid {
        hashes: PackedChunkHashes,
        kv_ranks: Vec<KvRank>,
        context: Arc<ObjectKeyContext>,
    },
    ExplicitKeys(Vec<OwnedObjectKey>),
}

// Erase the Python owner so standalone Rust tests need no CPython linkage.
type ChunkHashBuffer = Box<dyn std::ops::Deref<Target = [u8]> + Send + Sync>;

pub(super) struct PackedChunkHashes {
    pub(super) bytes: ChunkHashBuffer,
    pub(super) width: usize,
}

impl PackedChunkHashes {
    fn is_valid(&self) -> bool {
        self.width != 0 && self.bytes.len() % self.width == 0
    }

    fn len(&self) -> usize {
        self.bytes.len() / self.width
    }

    fn get(&self, i: usize) -> &[u8] {
        &self.bytes[i * self.width..(i + 1) * self.width]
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
    pub(super) fn checked_len(chunks: usize, ranks: usize) -> Option<isize> {
        isize::try_from(chunks.checked_mul(ranks)?).ok()
    }

    pub(super) fn from_data(data: ObjectKeyBatchData) -> Option<Self> {
        let len = match &data {
            ChunkRankGrid { hashes, .. } if !hashes.is_valid() => return None,
            ChunkRankGrid {
                hashes, kv_ranks, ..
            } => Self::checked_len(hashes.len(), kv_ranks.len())?,
            ExplicitKeys(keys) => isize::try_from(keys.len()).ok()?,
        };
        if len == 0 {
            return Some(Self::empty());
        }
        Some(Self::root(Arc::new(data), len))
    }

    fn empty() -> Self {
        static EMPTY: LazyLock<Arc<ObjectKeyBatchData>> =
            LazyLock::new(|| Arc::new(ExplicitKeys(Vec::new())));
        Self::root(Arc::clone(&EMPTY), 0)
    }

    fn root(data: Arc<ObjectKeyBatchData>, len: isize) -> Self {
        Self {
            data,
            selection: None,
            start: 0,
            step: 1,
            len,
        }
    }

    fn build(data: ObjectKeyBatchData) -> PyResult<Self> {
        Self::from_data(data).ok_or_else(|| PyOverflowError::new_err("too many keys in batch"))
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
            ChunkRankGrid {
                hashes,
                kv_ranks,
                context,
            } => ObjectKeyRef {
                chunk_hash: hashes.get(position / kv_ranks.len()),
                kv_rank: &kv_ranks[position % kv_ranks.len()],
                context,
            },
            ExplicitKeys(keys) => keys[position].as_key(),
        }
    }

    fn position(&self, index: usize) -> usize {
        let position = (self.start + index as isize * self.step) as usize;
        self.selection
            .as_ref()
            .map_or(position, |indices| indices[position])
    }

    fn slice(&self, start: isize, step: isize, len: isize) -> Self {
        if len == 0 {
            return Self::empty();
        }
        Self {
            data: Arc::clone(&self.data),
            selection: self.selection.clone(),
            start: self.start + start * self.step,
            // A singleton has no stride. Multiplying large slice steps can overflow.
            step: if len == 1 { 1 } else { self.step * step },
            len,
        }
    }
}

#[pymethods]
impl ObjectKeyBatch {
    /// Snapshot mixed Python and native identities, preserving order and duplicates.
    #[staticmethod]
    fn from_identities(identities: Vec<Bound<'_, PyAny>>) -> PyResult<Self> {
        if identities.is_empty() {
            return Ok(Self::empty());
        }
        let keys = identities.iter().map(ObjectKeyIdentity::snapshot);
        Self::build(ExplicitKeys(keys.collect::<PyResult<_>>()?))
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

        match (self.data.as_ref(), &self.selection) {
            _ if self.len() < 2 => Ok(false),
            // A complete grid repeats a key exactly when either axis repeats.
            (
                ChunkRankGrid {
                    hashes, kv_ranks, ..
                },
                None,
            ) if self.len() == hashes.len() * kv_ranks.len() => {
                let chunks = (0..hashes.len()).map(|i| hashes.get(i));
                Ok(repeated(kv_ranks.iter())? || repeated(chunks)?)
            }
            _ => repeated(self.keys()),
        }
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
        let context = ObjectKeyContext::from_python(model_name, object_group_id, cache_salt, tags)?;
        if chunk_hashes.is_empty() || kv_ranks.is_empty() {
            return Ok(Self::empty());
        }
        let kv_ranks: Vec<_> = kv_ranks.into_iter().map(KvRank::from).collect();
        let width = chunk_hashes[0].as_bytes().len();
        if width == 0 || chunk_hashes.iter().any(|h| h.as_bytes().len() != width) {
            // Preserve chunk-major order for hashes that cannot share a stride.
            let len = Self::checked_len(chunk_hashes.len(), kv_ranks.len())
                .ok_or_else(|| PyOverflowError::new_err("too many keys in batch"))?;
            let mut keys = Vec::new();
            keys.try_reserve_exact(len as usize)
                .map_err(|_| PyMemoryError::new_err("cannot allocate batch keys"))?;
            for hash in chunk_hashes {
                for kv_rank in &kv_ranks {
                    keys.push(
                        ObjectKeyRef {
                            chunk_hash: hash.as_bytes(),
                            kv_rank,
                            context: &context,
                        }
                        .into_owned(),
                    );
                }
            }
            return Self::build(ExplicitKeys(keys));
        }
        let allocation = || PyMemoryError::new_err("cannot allocate batch hashes");
        let size = chunk_hashes
            .len()
            .checked_mul(width)
            .ok_or_else(allocation)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).map_err(|_| allocation())?;
        for hash in chunk_hashes {
            bytes.extend_from_slice(hash.as_bytes());
        }
        let hashes = PackedChunkHashes {
            bytes: Box::new(bytes),
            width,
        };
        Self::build(ChunkRankGrid {
            hashes,
            kv_ranks,
            context,
        })
    }

    /// Build a batch from fixed-width hashes in the chunk range [start, end).
    /// Ranks expand inside each chunk. Invalid widths or ranges raise ValueError.
    #[staticmethod]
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
        let (width, start, end) = (to_usize(width)?, to_usize(start)?, to_usize(end)?);
        let bytes = hashes.as_bytes();
        if width == 0 || bytes.len() % width != 0 || start > end || end > bytes.len() / width {
            return Err(invalid());
        }
        let (salt, tags) = (Some(cache_salt), Some(tags));
        let context = ObjectKeyContext::from_python(model_name, object_group_id, salt, tags)?;
        if start == end || kv_ranks.is_empty() {
            return Ok(Self::empty());
        }
        // Only retain an entire immutable buffer. Copy subranges to avoid
        // pinning unused chunks, and subclasses to avoid cycles via attributes.
        let range = start * width..end * width;
        let packed: ChunkHashBuffer =
            if range == (0..bytes.len()) && hashes.is_exact_instance_of::<PyBytes>() {
                Box::new(PyBackedBytes::from(hashes.clone()))
            } else {
                Box::new(bytes[range].to_vec())
            };
        let kv_ranks = kv_ranks.into_iter().map(KvRank::from).collect();
        let hashes = PackedChunkHashes {
            bytes: packed,
            width,
        };
        Self::build(ChunkRankGrid {
            hashes,
            kv_ranks,
            context,
        })
    }

    /// Gather nonnegative positions in this view, preserving order and duplicates.
    /// A position beyond the last key raises IndexError.
    fn select(&self, positions: Vec<BatchIndex>) -> PyResult<Self> {
        if positions.is_empty() {
            return Ok(Self::empty());
        }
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
            len: selection.len() as isize,
            selection: Some(Arc::new(selection)),
            start: 0,
            step: 1,
        })
    }

    #[pyo3(name = "__len__")]
    pub(super) fn len(&self) -> usize {
        self.len as usize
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
        let key = self
            .get_key(index as usize)
            .ok_or_else(|| PyIndexError::new_err("object key batch index out of range"))?;
        Ok(Py::new(py, ObjectKeyIdentity::from_data(key.into_owned()))?.into_any())
    }
}
