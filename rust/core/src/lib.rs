// SPDX-License-Identifier: Apache-2.0

mod object_key;

use object_key::ObjectKey;
use pyo3::prelude::*;

#[pymodule]
fn lmcache_rust_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ObjectKey>()
}
