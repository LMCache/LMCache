// SPDX-License-Identifier: Apache-2.0

mod memory_handle;
mod object_key_batch;
mod object_key_identity;

pub use memory_handle::MemoryHandle;
use object_key_batch::ObjectKeyBatch;
use object_key_identity::ObjectKeyIdentity;
use pyo3::prelude::*;

#[pymodule(gil_used = false)]
fn _rust_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ObjectKeyIdentity>()?;
    module.add_class::<ObjectKeyBatch>()?;
    module.add_class::<MemoryHandle>()
}
