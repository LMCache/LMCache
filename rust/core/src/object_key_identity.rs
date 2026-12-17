// SPDX-License-Identifier: Apache-2.0

use num_bigint::{BigInt, Sign};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyMapping, PyString, PyTuple, PyType};
use smallvec::SmallVec;
use std::cell::RefCell;
use std::collections::{hash_map::DefaultHasher, BTreeMap};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock, Weak};

#[derive(PartialEq, Eq, Hash)]
struct ContextFields {
    model_name: Vec<u8>,
    object_group_id: BigInt,
    cache_salt: Vec<u8>,
    tags: BTreeMap<Vec<u8>, Vec<u8>>,
}

/// A fingerprint speeds up probes but never determines identity. Two workers
/// can construct distinct contexts for the same key, or see a hash collision.
#[derive(PartialEq, Eq)]
pub(super) struct ObjectKeyContext {
    fingerprint: u64,
    fields: ContextFields,
}

impl Hash for ObjectKeyContext {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.fingerprint);
    }
}

impl From<ContextFields> for ObjectKeyContext {
    fn from(fields: ContextFields) -> Self {
        let mut hasher = DefaultHasher::new();
        fields.hash(&mut hasher);
        Self {
            fingerprint: hasher.finish(),
            fields,
        }
    }
}

/// Store the usual rank inline. The Python contract also accepts arbitrary
/// precision integers, so every constructor uses the same lossless conversion.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum KvRank {
    Small(i64),
    Large(Arc<BigInt>),
}

impl From<BigInt> for KvRank {
    fn from(value: BigInt) -> Self {
        match i64::try_from(&value) {
            Ok(rank) => Self::Small(rank),
            Err(_) => Self::Large(Arc::new(value)),
        }
    }
}

impl KvRank {
    fn to_bigint(&self) -> BigInt {
        match self {
            Self::Small(rank) => BigInt::from(*rank),
            Self::Large(rank) => (**rank).clone(),
        }
    }
}

#[derive(PartialEq, Eq, Hash)]
pub(super) struct ObjectKeyData {
    // Keep common digests inline. Longer byte strings retain
    // their full contents and the same slice hash as borrowed batch keys.
    chunk_hash: SmallVec<[u8; 32]>,
    kv_rank: KvRank,
    context: Arc<ObjectKeyContext>,
}

/// Borrowed identity used for lookups while the batch or owned key is live.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ObjectKeyRef<'a> {
    pub(super) chunk_hash: &'a [u8],
    pub(super) kv_rank: &'a KvRank,
    pub(super) context: &'a Arc<ObjectKeyContext>,
}

impl ObjectKeyRef<'_> {
    pub(super) fn into_owned(self) -> ObjectKeyData {
        ObjectKeyData {
            chunk_hash: SmallVec::from_slice(self.chunk_hash),
            kv_rank: self.kv_rank.clone(),
            context: Arc::clone(self.context),
        }
    }
}

impl ObjectKeyData {
    fn from_python(
        hash: &Bound<'_, PyBytes>,
        rank: &Bound<'_, PyAny>,
        context: Arc<ObjectKeyContext>,
    ) -> PyResult<Self> {
        Ok(Self {
            chunk_hash: SmallVec::from_slice(hash.as_bytes()),
            kv_rank: KvRank::from(rank.extract::<BigInt>()?),
            context,
        })
    }

    pub(super) fn as_key(&self) -> ObjectKeyRef<'_> {
        ObjectKeyRef {
            chunk_hash: &self.chunk_hash,
            kv_rank: &self.kv_rank,
            context: &self.context,
        }
    }
}

#[pyclass(frozen, eq, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct ObjectKeyIdentity {
    data: ObjectKeyData,
    cached_hash: OnceLock<u64>,
}

impl PartialEq for ObjectKeyIdentity {
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data
    }
}

impl ObjectKeyIdentity {
    pub(super) fn snapshot(identity: &Bound<'_, PyAny>) -> PyResult<ObjectKeyData> {
        if let Ok(native) = identity.cast::<Self>() {
            return Ok(native.get().data.as_key().into_owned());
        }
        let context = ObjectKeyContext::new(
            identity.getattr("model_name")?.cast()?,
            identity.getattr("object_group_id")?.extract()?,
            Some(identity.getattr("cache_salt")?.cast()?),
            Some(identity.getattr("tags")?.cast()?),
        )?;
        let hash = identity.getattr("chunk_hash")?.cast_into::<PyBytes>()?;
        let rank = identity.getattr("kv_rank")?;
        ObjectKeyData::from_python(&hash, &rank, context.shared())
    }

    pub(super) fn from_parts(
        chunk_hash: Vec<u8>,
        kv_rank: BigInt,
        context: Arc<ObjectKeyContext>,
    ) -> Self {
        Self::from_data(ObjectKeyData {
            chunk_hash: SmallVec::from_vec(chunk_hash),
            kv_rank: kv_rank.into(),
            context,
        })
    }

    pub(super) fn from_data(data: ObjectKeyData) -> Self {
        Self {
            data,
            cached_hash: OnceLock::new(),
        }
    }
}

// Python's identity fields can contain lone surrogates.
fn encode_string(value: &Bound<'_, PyString>) -> PyResult<Vec<u8>> {
    if let Ok(utf8) = value.to_str() {
        return Ok(utf8.as_bytes().to_vec());
    }
    value
        .py()
        .get_type::<PyString>()
        .call_method1("encode", (value, "utf-8", "surrogatepass"))?
        .extract()
}

fn decode_string<'py>(py: Python<'py>, value: &[u8]) -> PyResult<Bound<'py, PyString>> {
    if let Ok(utf8) = std::str::from_utf8(value) {
        return Ok(PyString::new(py, utf8));
    }
    PyBytes::new(py, value)
        .call_method1("decode", ("utf-8", "surrogatepass"))?
        .extract()
        .map_err(Into::into)
}

// Python unpacks any iterable pair, including mapping items returned as lists.
fn unpack_pair<'py>(
    item: &Bound<'py, PyAny>,
    message: &'static str,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let invalid = || PyValueError::new_err(message);
    let mut pair = item.try_iter()?;
    let first = pair.next().transpose()?.ok_or_else(invalid)?;
    let second = pair.next().transpose()?.ok_or_else(invalid)?;
    if pair.next().transpose()?.is_some() {
        return Err(invalid());
    }
    Ok((first, second))
}

impl ObjectKeyContext {
    // Reuse a live context for consecutive batches without retaining tenant
    // data or taking a process-wide lock. Arc equality still checks the fields
    // when a request moves to another worker or switches context.
    pub(super) fn shared(self) -> Arc<Self> {
        thread_local! {
            static LAST: RefCell<Weak<ObjectKeyContext>> = const { RefCell::new(Weak::new()) };
        }
        LAST.with_borrow_mut(|last| {
            if let Some(previous) = last.upgrade() {
                if *previous == self {
                    return previous;
                }
            }
            let context = Arc::new(self);
            *last = Arc::downgrade(&context);
            context
        })
    }

    pub(super) fn new(
        model_name: &Bound<'_, PyString>,
        object_group_id: BigInt,
        cache_salt: Option<&Bound<'_, PyString>>,
        tags: Option<&Bound<'_, PyMapping>>,
    ) -> PyResult<Self> {
        let model_name = encode_string(model_name)?;
        if model_name.contains(&b'@') {
            return Err(PyValueError::new_err("model_name must not contain '@'"));
        }
        if object_group_id.sign() == Sign::Minus {
            return Err(PyValueError::new_err("object_group_id must be >= 0"));
        }
        let cache_salt = cache_salt
            .map(encode_string)
            .transpose()?
            .unwrap_or_default();
        if cache_salt
            .iter()
            .any(|c| matches!(c, b'@' | b'/' | b'\\' | b'\0'))
        {
            return Err(PyValueError::new_err(
                "cache_salt must not contain '@', '/', '\\' or NUL",
            ));
        }
        // UTF-8 with surrogatepass has one leading byte per Python character,
        // including for lone surrogates.
        if cache_salt
            .iter()
            .filter(|&&byte| byte & 0xc0 != 0x80)
            .count()
            > 128
        {
            return Err(PyValueError::new_err("cache_salt exceeds max length 128"));
        }

        let mut encoded_tags = BTreeMap::new();
        if let Some(tags) = tags {
            let invalid =
                || PyValueError::new_err("tags require non-empty string names and string values");
            let mut insert_tag = |name: Bound<'_, PyAny>, value: Bound<'_, PyAny>| {
                let name = encode_string(name.cast::<PyString>().map_err(|_| invalid())?)?;
                let value = value.cast::<PyString>().map_err(|_| invalid())?;
                if name.is_empty() {
                    return Err(invalid());
                }
                if encoded_tags.insert(name, encode_string(value)?).is_some() {
                    return Err(PyValueError::new_err("duplicate encoded tag name"));
                }
                Ok(())
            };

            if let Ok(dict) = tags.as_any().cast_exact::<PyDict>() {
                // Snapshot under the dictionary lock before encoding on free-threaded Python.
                for (name, value) in dict.copy()? {
                    insert_tag(name, value)?;
                }
            } else {
                for item in tags.call_method0("items")?.try_iter()? {
                    let (name, value) =
                        unpack_pair(&item?, "tag items must contain exactly two elements")?;
                    insert_tag(name, value)?;
                }
            }
        }
        Ok(ContextFields {
            model_name,
            object_group_id,
            cache_salt,
            tags: encoded_tags,
        }
        .into())
    }
}

#[pymethods]
impl ObjectKeyIdentity {
    /// Build the comparison key and enforce the Python identity's field contract.
    #[new]
    #[pyo3(signature = (chunk_hash, kv_rank, model_name, object_group_id=BigInt::ZERO, cache_salt=None, tags=None))]
    fn new(
        chunk_hash: Vec<u8>,
        kv_rank: BigInt,
        model_name: &Bound<'_, PyString>,
        object_group_id: BigInt,
        cache_salt: Option<&Bound<'_, PyString>>,
        tags: Option<&Bound<'_, PyMapping>>,
    ) -> PyResult<Self> {
        let context = ObjectKeyContext::new(model_name, object_group_id, cache_salt, tags)?;
        Ok(Self::from_parts(chunk_hash, kv_rank, context.shared()))
    }

    /// Build a list of identities from (hash, rank) pairs sharing one context.
    #[staticmethod]
    #[pyo3(signature = (chunks, model_name, object_group_id=BigInt::ZERO, cache_salt=None, tags=None))]
    fn for_chunks(
        chunks: &Bound<'_, PyAny>,
        model_name: &Bound<'_, PyString>,
        object_group_id: BigInt,
        cache_salt: Option<&Bound<'_, PyString>>,
        tags: Option<&Bound<'_, PyMapping>>,
    ) -> PyResult<Vec<Self>> {
        let mut chunks = chunks.try_iter()?;
        let Some(first) = chunks.next() else {
            return Ok(Vec::new());
        };
        let first = first?;
        let context =
            ObjectKeyContext::new(model_name, object_group_id, cache_salt, tags)?.shared();
        let mut keys = Vec::new();
        for item in std::iter::once(Ok(first)).chain(chunks) {
            let (hash, rank) = unpack_pair(&item?, "expected a (chunk_hash, kv_rank) pair")?;
            let key = ObjectKeyData::from_python(hash.cast()?, &rank, Arc::clone(&context))?;
            keys.push(Self::from_data(key));
        }
        Ok(keys)
    }

    fn __hash__(&self) -> u64 {
        *self.cached_hash.get_or_init(|| {
            let mut hasher = DefaultHasher::new();
            // Preserve the original Python hash, including all context fields.
            self.data.chunk_hash.hash(&mut hasher);
            self.data.kv_rank.to_bigint().hash(&mut hasher);
            self.data.context.fields.hash(&mut hasher);
            hasher.finish()
        })
    }

    /// Reconstruct a directly pickled native identity from its constructor fields.
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyType>, Bound<'py, PyTuple>)> {
        let args = (
            self.chunk_hash(py),
            self.kv_rank(),
            self.model_name(py)?,
            &self.data.context.fields.object_group_id,
            self.cache_salt(py)?,
            self.tags_dict(py)?,
        );
        Ok((py.get_type::<Self>(), args.into_pyobject(py)?))
    }

    #[getter]
    fn chunk_hash<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.data.chunk_hash)
    }

    #[getter]
    fn kv_rank(&self) -> BigInt {
        self.data.kv_rank.to_bigint()
    }

    #[getter]
    fn object_group_id(&self) -> &BigInt {
        &self.data.context.fields.object_group_id
    }

    #[getter]
    fn model_name<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
        decode_string(py, &self.data.context.fields.model_name)
    }

    #[getter]
    fn cache_salt<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
        decode_string(py, &self.data.context.fields.cache_salt)
    }

    #[getter]
    fn has_tags(&self) -> bool {
        !self.data.context.fields.tags.is_empty()
    }

    #[getter]
    fn tags<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import("lmcache.v1.common.frozen_dict")?
            .getattr("FrozenDict")?
            .call1((self.tags_dict(py)?,))
    }
}

impl ObjectKeyIdentity {
    fn tags_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let tags = PyDict::new(py);
        for (name, value) in &self.data.context.fields.tags {
            tags.set_item(decode_string(py, name)?, decode_string(py, value)?)?;
        }
        Ok(tags)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object_key_batch::ObjectKeyBatch;
    use std::hash::BuildHasher;

    fn fields() -> ContextFields {
        ContextFields {
            model_name: b"model".to_vec(),
            object_group_id: 0.into(),
            cache_salt: Vec::new(),
            tags: BTreeMap::new(),
        }
    }

    #[test]
    fn batch_borrows_keys_and_hashes_them_like_owned_identities() {
        let hashes = [vec![], vec![1; 32], vec![2; 33]];
        let batch = ObjectKeyBatch::from_parts(
            hashes.iter().map(Vec::as_slice),
            vec![3.into(), 5.into()],
            Arc::new(fields().into()),
        )
        .unwrap();
        let first = batch.get_key(2).unwrap();
        assert!(std::ptr::eq(
            first.chunk_hash,
            batch.get_key(3).unwrap().chunk_hash
        ));
        let state = std::collections::hash_map::RandomState::new();
        for key in batch.keys() {
            let mut owned = key.into_owned();
            assert_eq!(owned.chunk_hash.spilled(), key.chunk_hash.len() > 32);
            // An equivalent request can come from a different worker.
            owned.context = Arc::new(fields().into());
            assert!(key == owned.as_key());
            assert_eq!(state.hash_one(key), state.hash_one(&owned));
        }
    }

    #[test]
    fn prefix_collisions_do_not_merge_tenants() {
        let context = |salt| {
            ObjectKeyContext {
                fingerprint: 7,
                fields: ContextFields {
                    cache_salt: vec![salt],
                    ..fields()
                },
            }
            .shared()
        };
        let a = context(b'a');
        assert!(Arc::ptr_eq(&a, &context(b'a')));
        assert!(a != context(b'b'));
        assert!(a == context(b'a'));
    }

    #[test]
    fn group_salt_and_tags_distinguish_identities() {
        let key = |fields: ContextFields| {
            ObjectKeyIdentity::from_parts(vec![1], 0.into(), Arc::new(fields.into()))
        };
        let original = key(fields());
        let mut variant = fields();
        variant.object_group_id = 1.into();
        assert!(original != key(variant));
        let mut variant = fields();
        variant.cache_salt = b"tenant".to_vec();
        assert!(original != key(variant));
        let mut variant = fields();
        variant.tags.insert(b"tenant".to_vec(), b"a".to_vec());
        assert!(original != key(variant));
    }
}
