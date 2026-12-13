// SPDX-License-Identifier: Apache-2.0

mod controller_loop;
mod controller_state;
mod memory_handle;
mod object_key_batch;
mod object_key_identity;

use controller_loop::{PrefetchLoop, StoreLoop};
use controller_state::{PrefetchQueue, StoreBudget};
pub use memory_handle::MemoryHandle;
use object_key_batch::ObjectKeyBatch;
use object_key_identity::ObjectKeyIdentity;
use pyo3::prelude::*;

#[pymodule(gil_used = false)]
fn _rust_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ObjectKeyIdentity>()?;
    module.add_class::<ObjectKeyBatch>()?;
    module.add_class::<MemoryHandle>()?;
    module.add_class::<PrefetchQueue>()?;
    module.add_class::<StoreBudget>()?;
    module.add_class::<StoreLoop>()?;
    module.add_class::<PrefetchLoop>()
}
