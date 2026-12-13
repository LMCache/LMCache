// SPDX-License-Identifier: Apache-2.0

mod controller_state;
mod object_key_batch;
mod object_key_identity;

use controller_state::{PrefetchQueue, StoreBudget};
use object_key_batch::ObjectKeyBatch;
use object_key_identity::ObjectKeyIdentity;
use pyo3::prelude::*;

#[pymodule]
fn _rust_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ObjectKeyIdentity>()?;
    module.add_class::<ObjectKeyBatch>()?;
    module.add_class::<PrefetchQueue>()?;
    module.add_class::<StoreBudget>()
}
