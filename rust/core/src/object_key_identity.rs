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
        Ok(ObjectKeyData {
            chunk_hash: SmallVec::from_slice(
                identity
                    .getattr("chunk_hash")?
                    .cast::<PyBytes>()?
                    .as_bytes(),
            ),
            kv_rank: KvRank::from(identity.getattr("kv_rank")?.extract::<BigInt>()?),
            context: context.shared(),
        })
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
            let mut insert_tag =
                |name: Bound<'_, PyAny>, value: Bound<'_, PyAny>| -> PyResult<()> {
                    let (Ok(name), Ok(value)) = (name.cast::<PyString>(), value.cast::<PyString>())
                    else {
                        return Err(PyValueError::new_err(
                            "tags require non-empty string names and string values",
                        ));
                    };
                    let name = encode_string(name)?;
                    if name.is_empty() {
                        return Err(PyValueError::new_err(
                            "tags require non-empty string names and string values",
                        ));
                    }
                    if encoded_tags.insert(name, encode_string(value)?).is_some() {
                        return Err(PyValueError::new_err("duplicate encoded tag name"));
                    }
                    Ok(())
                };

            if let Ok(dict) = tags.as_any().cast_exact::<PyDict>() {
                for (name, value) in dict {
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
            keys.push(Self::from_data(ObjectKeyData {
                chunk_hash: SmallVec::from_slice(hash.cast::<PyBytes>()?.as_bytes()),
                kv_rank: KvRank::from(rank.extract::<BigInt>()?),
                context: Arc::clone(&context),
            }));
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

    #[test]
    fn batch_borrows_keys_and_hashes_them_like_owned_identities() {
        use crate::object_key_batch::ObjectKeyBatch;
        use std::collections::hash_map::RandomState;
        use std::hash::BuildHasher;

        let context = || {
            Arc::new(
                ContextFields {
                    model_name: b"model".to_vec(),
                    object_group_id: 2.into(),
                    cache_salt: b"tenant".to_vec(),
                    tags: BTreeMap::new(),
                }
                .into(),
            )
        };
        for width in [0, 8, 31, 32, 33, 128] {
            let key = ObjectKeyIdentity::from_parts(vec![7; width], 3.into(), context());
            let borrowed = key.data.as_key();
            let owned = borrowed.into_owned();
            let state = RandomState::new();
            assert_eq!(state.hash_one(borrowed), state.hash_one(&owned));
            assert!(owned == key.data);
            assert_eq!(owned.chunk_hash.spilled(), width > 32);
        }
        let first_context = context();
        let batch = ObjectKeyBatch::from_parts(
            [b"first".as_slice(), b"last".as_slice()].into_iter(),
            vec![3.into(), 5.into()],
            Arc::clone(&first_context),
        )
        .unwrap();

        assert_eq!(batch.len(), 4);
        let first = batch.get_key(0).unwrap();
        let same_chunk = batch.get_key(1).unwrap();
        let last = batch.get_key(3).unwrap();
        assert!(std::ptr::eq(first.chunk_hash, same_chunk.chunk_hash));
        assert!(std::ptr::eq(
            first.kv_rank,
            batch.get_key(2).unwrap().kv_rank
        ));
        assert!(Arc::ptr_eq(first.context, &first_context));
        assert_eq!(first.chunk_hash, b"first");
        assert_eq!(last.chunk_hash, b"last");
        assert_eq!(last.kv_rank, &KvRank::Small(5));
        assert!(batch.get_key(4).is_none());

        let owned = first.into_owned();
        assert!(owned.as_key() == first);
        let build_hasher = RandomState::new();
        assert_eq!(build_hasher.hash_one(&owned), build_hasher.hash_one(first));

        let other_batch = ObjectKeyBatch::from_parts(
            [b"first".as_slice()].into_iter(),
            vec![3.into()],
            context(),
        )
        .unwrap();
        let other_key = other_batch.get_key(0).unwrap();
        assert!(!Arc::ptr_eq(first.context, other_key.context));
        assert!(first == other_key);
        assert_eq!(
            build_hasher.hash_one(first),
            build_hasher.hash_one(other_key)
        );
    }

    #[test]
    fn prefix_collisions_do_not_merge_tenants() {
        let context = |salt: u8| ObjectKeyContext {
            fingerprint: 7,
            fields: ContextFields {
                model_name: b"model".to_vec(),
                object_group_id: 0.into(),
                cache_salt: vec![salt],
                tags: BTreeMap::new(),
            },
        };
        let a = context(b'a').shared();
        assert!(Arc::ptr_eq(&a, &context(b'a').shared()));
        let b = context(b'b').shared();
        assert!(a != b);
        assert!(a == context(b'a').shared());
    }

    #[test]
    fn group_salt_and_tags_distinguish_identities() {
        let key = |object_group_id: i32, salt: &[u8], tags| {
            ObjectKeyIdentity::from_parts(
                vec![1],
                0.into(),
                Arc::new(
                    ContextFields {
                        model_name: b"model".to_vec(),
                        object_group_id: object_group_id.into(),
                        cache_salt: salt.to_vec(),
                        tags,
                    }
                    .into(),
                ),
            )
        };
        let original = key(0, b"", BTreeMap::new());
        assert!(original != key(1, b"", BTreeMap::new()));
        assert!(original != key(0, b"tenant", BTreeMap::new()));
        assert!(
            original
                != key(
                    0,
                    b"",
                    BTreeMap::from([(b"tenant".to_vec(), b"a".to_vec())])
                )
        );
    }
}
