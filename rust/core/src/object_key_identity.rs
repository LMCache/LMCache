// SPDX-License-Identifier: Apache-2.0

use num_bigint::BigInt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString, PyTuple, PyType};
use std::collections::BTreeMap;

#[derive(Clone, PartialEq, Eq, Hash)]
#[pyclass(frozen, eq, hash, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct ObjectKeyIdentity {
    chunk_hash: Vec<u8>,
    #[pyo3(get)]
    kv_rank: BigInt,
    model_name: Vec<u8>,
    #[pyo3(get)]
    object_group_id: BigInt,
    cache_salt: Vec<u8>,
    tags: BTreeMap<Vec<u8>, Vec<u8>>,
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

#[pymethods]
impl ObjectKeyIdentity {
    /// Build the comparison key and enforce the Python identity's tag contract.
    #[new]
    #[pyo3(signature = (chunk_hash, kv_rank, model_name, object_group_id=BigInt::ZERO, cache_salt=None, tags=None))]
    pub(super) fn new(
        chunk_hash: Vec<u8>,
        kv_rank: BigInt,
        model_name: &Bound<'_, PyString>,
        object_group_id: BigInt,
        cache_salt: Option<&Bound<'_, PyString>>,
        tags: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let mut encoded_tags = BTreeMap::new();
        if let Some(tags) = tags {
            for (name, value) in tags {
                let (Ok(name), Ok(value)) =
                    (name.downcast::<PyString>(), value.downcast::<PyString>())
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
            }
        }
        Ok(Self {
            chunk_hash,
            kv_rank,
            model_name: encode_string(model_name)?,
            object_group_id,
            cache_salt: cache_salt
                .map(encode_string)
                .transpose()?
                .unwrap_or_default(),
            tags: encoded_tags,
        })
    }

    /// Reconstruct a directly pickled native identity from its constructor fields.
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyType>, Bound<'py, PyTuple>)> {
        let args = (
            self.chunk_hash(py),
            &self.kv_rank,
            self.model_name(py)?,
            &self.object_group_id,
            self.cache_salt(py)?,
            self.tags(py)?,
        );
        Ok((py.get_type::<Self>(), args.into_pyobject(py)?))
    }

    #[getter]
    fn chunk_hash<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.chunk_hash)
    }

    #[getter]
    fn model_name<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
        decode_string(py, &self.model_name)
    }

    #[getter]
    fn cache_salt<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
        decode_string(py, &self.cache_salt)
    }

    #[getter]
    fn tags<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let tags = PyDict::new(py);
        for (name, value) in &self.tags {
            tags.set_item(decode_string(py, name)?, decode_string(py, value)?)?;
        }
        Ok(tags)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_salt_and_tags_distinguish_identities() {
        let key = || ObjectKeyIdentity {
            chunk_hash: vec![1],
            kv_rank: 0.into(),
            model_name: b"model".to_vec(),
            object_group_id: 0.into(),
            cache_salt: Vec::new(),
            tags: BTreeMap::new(),
        };
        let original = key();
        let mut variant = key();
        variant.object_group_id = 1.into();
        assert!(variant != original);
        variant.object_group_id = 0.into();
        variant.cache_salt = b"tenant".to_vec();
        assert!(variant != original);
        variant.cache_salt.clear();
        variant.tags.insert(b"tenant".to_vec(), b"a".to_vec());
        assert!(variant != original);
    }
}
