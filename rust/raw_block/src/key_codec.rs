// SPDX-License-Identifier: Apache-2.0

//! The version-1 RawBlock key stored in checkpoints and hashed in slot headers.

use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use num_bigint::{BigInt, BigUint, Sign};
use percent_encoding::{percent_decode_str, utf8_percent_encode, AsciiSet, NON_ALPHANUMERIC};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::collections::BTreeMap;

const MODEL_ESCAPE: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'.')
    .remove(b'_')
    .remove(b'~');

type Tags = BTreeMap<String, String>;

fn encode_tags(tags: &Tags) -> PyResult<String> {
    // BTreeMap uses the same ordering as Python's sorted string keys.
    let json = serde_json::to_vec(tags).map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(URL_SAFE_NO_PAD.encode(json))
}

fn decode_tags(token: &str) -> PyResult<Tags> {
    if token.is_empty() {
        return Ok(Tags::new());
    }
    let invalid = || PyValueError::new_err("invalid RawBlock key tags");
    let encoded = token.strip_prefix("x1-").ok_or_else(invalid)?;
    let json = URL_SAFE_NO_PAD.decode(encoded).map_err(|_| invalid())?;
    let tags: Tags = serde_json::from_slice(&json).map_err(|_| invalid())?;
    if tags.is_empty() || tags.keys().any(String::is_empty) || encode_tags(&tags)? != encoded {
        return Err(invalid());
    }
    Ok(tags)
}

pub(super) fn encode_key(key: &Bound<'_, PyAny>) -> PyResult<String> {
    let model: String = key.getattr("model_name")?.extract()?;
    let rank: BigInt = key.getattr("kv_rank")?.extract()?;
    let group: BigUint = key.getattr("object_group_id")?.extract()?;
    let hash: Vec<u8> = key.getattr("chunk_hash")?.extract()?;
    let salt: String = key.getattr("cache_salt")?.extract()?;
    let tags: Tags = key.getattr("identity")?.getattr("tags")?.extract()?;

    let model = utf8_percent_encode(&model, MODEL_ESCAPE);
    // Match Python's #010x, including the sign before the prefix and zero padding.
    let prefix = if rank.sign() == Sign::Minus {
        "-0x"
    } else {
        "0x"
    };
    let width = 10 - prefix.len();
    let magnitude = rank.magnitude().to_str_radix(16);
    let mut encoded = format!(
        "{model}@{prefix}{magnitude:0>width$}@{group:x}@{}",
        hex::encode(hash)
    );
    if !salt.is_empty() || !tags.is_empty() {
        encoded.push('@');
        encoded.push_str(&salt);
    }
    if !tags.is_empty() {
        encoded.push_str("@x1-");
        encoded.push_str(&encode_tags(&tags)?);
    }
    Ok(encoded)
}

pub(super) fn decode_key<'py>(
    object_key_type: &Bound<'py, PyAny>,
    encoded: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let invalid = || PyValueError::new_err("invalid RawBlock key");
    let mut parts = encoded.split('@');
    let model = parts.next().ok_or_else(invalid)?;
    let rank = parts.next().ok_or_else(invalid)?;
    let group = parts.next().ok_or_else(invalid)?;
    let hash = parts.next().ok_or_else(invalid)?;
    let salt = parts.next().unwrap_or("");
    let tags = decode_tags(parts.next().unwrap_or(""))?;
    if parts.next().is_some() {
        return Err(invalid());
    }

    let rank = if let Some(magnitude) = rank.strip_prefix("-0x") {
        -BigInt::parse_bytes(magnitude.as_bytes(), 16).ok_or_else(invalid)?
    } else {
        let rank = rank.strip_prefix("0x").unwrap_or(rank);
        BigInt::parse_bytes(rank.as_bytes(), 16).ok_or_else(invalid)?
    };
    let group = BigUint::parse_bytes(group.as_bytes(), 16).ok_or_else(invalid)?;
    let hash = hex::decode(hash).map_err(|_| invalid())?;
    let model = percent_decode_str(model).decode_utf8_lossy();
    let py = object_key_type.py();
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("tags", tags)?;
    object_key_type.call(
        (PyBytes::new(py, &hash), model.as_ref(), rank, group, salt),
        Some(&kwargs),
    )
}
