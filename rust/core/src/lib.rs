// SPDX-License-Identifier: Apache-2.0

mod object_key_batch;
mod object_key_identity;

use object_key_batch::ObjectKeyBatch;
use object_key_identity::ObjectKeyIdentity;
use pyo3::prelude::*;

#[pymodule]
fn _rust_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ObjectKeyIdentity>()?;
    ObjectKeyBatch::add_to_module(module)
}
