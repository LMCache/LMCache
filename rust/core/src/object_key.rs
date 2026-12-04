// SPDX-License-Identifier: Apache-2.0

use num_bigint::{BigInt, Sign};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString};
use std::collections::{hash_map::DefaultHasher, BTreeMap};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

#[derive(PartialEq, Eq, Hash)]
struct KeyContext {
    model_name: Vec<u8>,
    kv_rank: BigInt,
    object_group_id: BigInt,
    cache_salt: Vec<u8>,
    tags: BTreeMap<Vec<u8>, Vec<u8>>,
}

// Keep Python code points losslessly while the batch is built without the GIL.
fn encode_string(value: &Bound<'_, PyString>) -> PyResult<Vec<u8>> {
    if let Ok(utf8) = value.to_str() {
        return Ok(utf8.as_bytes().to_vec());
    }
    value
        .call_method1("encode", ("utf-8", "surrogatepass"))?
        .extract()
}

fn decode_string<'py>(py: Python<'py>, value: &[u8]) -> PyResult<Bound<'py, PyString>> {
    if let Ok(utf8) = std::str::from_utf8(value) {
        return Ok(PyString::new(py, utf8));
    }
    PyBytes::new(py, value)
        .call_method1("decode", ("utf-8", "surrogatepass"))?
        .extract()
}

impl KeyContext {
    fn new(
        model_name: &Bound<'_, PyString>,
        kv_rank: BigInt,
        object_group_id: BigInt,
        cache_salt: Option<&Bound<'_, PyString>>,
        tags: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let mut encoded_tags = BTreeMap::new();
        if let Some(tags) = tags {
            for (key, value) in tags {
                encoded_tags.insert(
                    encode_string(&key.extract()?)?,
                    encode_string(&value.extract()?)?,
                );
            }
        }
        let context = Self {
            model_name: encode_string(model_name)?,
            kv_rank,
            object_group_id,
            cache_salt: cache_salt
                .map(encode_string)
                .transpose()?
                .unwrap_or_default(),
            tags: encoded_tags,
        };
        context.validate()?;
        Ok(context)
    }

    fn validate(&self) -> PyResult<()> {
        if self.model_name.contains(&b'@') {
            return Err(PyValueError::new_err("model_name must not contain '@'"));
        }
        if self.object_group_id.sign() == Sign::Minus {
            return Err(PyValueError::new_err("object_group_id must be >= 0"));
        }
        if self
            .cache_salt
            .iter()
            .any(|byte| matches!(*byte, b'@' | b'/' | b'\\' | 0))
        {
            return Err(PyValueError::new_err(
                "cache_salt must not contain '@', '/', '\\' or NUL",
            ));
        }
        if self
            .cache_salt
            .iter()
            .filter(|byte| **byte & 0xc0 != 0x80)
            .count()
            > 128
        {
            return Err(PyValueError::new_err("cache_salt exceeds max length 128"));
        }
        if self.tags.keys().any(Vec::is_empty) {
            return Err(PyValueError::new_err("tag names must not be empty"));
        }
        Ok(())
    }
}

struct KeyBatchData {
    context: KeyContext,
    packed_hashes: Vec<u8>,
    hash_size: usize,
    hashes: Vec<u64>,
}

impl KeyBatchData {
    fn new(context: KeyContext, packed_hashes: Vec<u8>, hash_size: usize, count: usize) -> Self {
        let mut hasher = DefaultHasher::new();
        context.hash(&mut hasher);
        let context_hash = hasher.finish();
        let hashes = (0..count)
            .map(|index| {
                let mut hasher = DefaultHasher::new();
                context_hash.hash(&mut hasher);
                packed_hashes[index * hash_size..(index + 1) * hash_size].hash(&mut hasher);
                hasher.finish()
            })
            .collect();
        Self {
            context,
            packed_hashes,
            hash_size,
            hashes,
        }
    }

    fn chunk_hash(&self, index: usize) -> &[u8] {
        &self.packed_hashes[index * self.hash_size..(index + 1) * self.hash_size]
    }
}

#[pyclass(frozen, module = "lmcache.lmcache_rust_core")]
#[derive(Clone)]
pub(super) struct ObjectKey {
    data: Arc<KeyBatchData>,
    index: usize,
}

impl PartialEq for ObjectKey {
    fn eq(&self, other: &Self) -> bool {
        (Arc::ptr_eq(&self.data, &other.data) || self.data.context == other.data.context)
            && self.data.chunk_hash(self.index) == other.data.chunk_hash(other.index)
    }
}

impl Eq for ObjectKey {}

impl Hash for ObjectKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.data.hashes[self.index]);
    }
}

#[pymethods]
impl ObjectKey {
    #[new]
    #[pyo3(signature = (chunk_hash, model_name, kv_rank, object_group_id=BigInt::ZERO, cache_salt=None, tags=None))]
    fn new(
        chunk_hash: Vec<u8>,
        model_name: &Bound<'_, PyString>,
        kv_rank: BigInt,
        object_group_id: BigInt,
        cache_salt: Option<&Bound<'_, PyString>>,
        tags: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let context = KeyContext::new(model_name, kv_rank, object_group_id, cache_salt, tags)?;
        let hash_size = chunk_hash.len();
        Ok(Self {
            data: Arc::new(KeyBatchData::new(context, chunk_hash, hash_size, 1)),
            index: 0,
        })
    }

    #[getter]
    fn chunk_hash<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.data.chunk_hash(self.index))
    }

    #[getter]
    fn model_name<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
        decode_string(py, &self.data.context.model_name)
    }

    #[getter]
    fn kv_rank(&self) -> BigInt {
        self.data.context.kv_rank.clone()
    }

    #[getter]
    fn object_group_id(&self) -> BigInt {
        self.data.context.object_group_id.clone()
    }

    #[getter]
    fn cache_salt<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
        decode_string(py, &self.data.context.cache_salt)
    }

    #[getter]
    fn tags<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let tags = PyDict::new(py);
        for (key, value) in &self.data.context.tags {
            tags.set_item(decode_string(py, key)?, decode_string(py, value)?)?;
        }
        Ok(tags)
    }

    fn __hash__(&self) -> u64 {
        self.data.hashes[self.index]
    }

    fn __eq__(&self, other: &Self) -> bool {
        self == other
    }
}

#[pyclass(frozen, sequence, module = "lmcache.lmcache_rust_core")]
pub(super) struct ObjectKeyBatch {
    data: Arc<KeyBatchData>,
}

#[pymethods]
impl ObjectKeyBatch {
    #[new]
    #[pyo3(signature = (packed_hashes, hash_size, model_name, kv_rank, object_group_id=BigInt::ZERO, cache_salt=None, tags=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        packed_hashes: &[u8],
        hash_size: usize,
        model_name: &Bound<'_, PyString>,
        kv_rank: BigInt,
        object_group_id: BigInt,
        cache_salt: Option<&Bound<'_, PyString>>,
        tags: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let count = match packed_hashes.len().checked_div(hash_size) {
            Some(count) if count * hash_size == packed_hashes.len() => count,
            _ => {
                return Err(PyValueError::new_err(
                    "packed_hashes must contain whole, nonzero-width hashes",
                ));
            }
        };
        let context = KeyContext::new(model_name, kv_rank, object_group_id, cache_salt, tags)?;
        let packed = packed_hashes.to_vec();
        let data = py.allow_threads(move || KeyBatchData::new(context, packed, hash_size, count));
        Ok(Self {
            data: Arc::new(data),
        })
    }

    fn __len__(&self) -> usize {
        self.data.hashes.len()
    }

    fn __getitem__(&self, mut index: isize) -> PyResult<ObjectKey> {
        if index < 0 {
            index += self.data.hashes.len() as isize;
        }
        if index < 0 || index as usize >= self.data.hashes.len() {
            return Err(PyIndexError::new_err("key index out of range"));
        }
        Ok(ObjectKey {
            data: Arc::clone(&self.data),
            index: index as usize,
        })
    }

    #[getter]
    fn packed_hashes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.data.packed_hashes)
    }
}
