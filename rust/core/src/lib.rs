// SPDX-License-Identifier: Apache-2.0

mod dram_l1;
mod object_key_identity;

use object_key_identity::ObjectKeyIdentity;
use pyo3::prelude::*;

#[pymodule]
fn _rust_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ObjectKeyIdentity>()?;
    module.add_class::<dram_l1::RustDramL1Manager>()
}
