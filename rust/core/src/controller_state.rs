// SPDX-License-Identifier: Apache-2.0

use crate::object_key_identity::{KvRank, ObjectKeyContext, ObjectKeyData, ObjectKeyRef};
use num_bigint::BigInt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyMapping, PyString};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex};

type Request = (u64, Py<PyAny>);

#[derive(Default)]
struct QueueState {
    next_id: u64,
    submissions: Vec<(Request, bool)>,
    normal: VecDeque<Request>,
    high: VecDeque<Request>,
}

impl QueueState {
    fn pending(&mut self) -> &mut VecDeque<Request> {
        if self.high.is_empty() {
            &mut self.normal
        } else {
            &mut self.high
        }
    }
}

/// Prefetch submission and admission order. Python keeps the request specs.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
#[derive(Default)]
pub(super) struct PrefetchQueue(Mutex<QueueState>);

#[pymethods]
impl PrefetchQueue {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn next_id(&self) -> u64 {
        let mut state = self.0.lock().unwrap();
        state.next_id += 1;
        state.next_id - 1
    }

    fn submit(&self, request_id: u64, spec: Py<PyAny>, high: bool) {
        self.0
            .lock()
            .unwrap()
            .submissions
            .push(((request_id, spec), high));
    }

    fn drain_submissions(&self) {
        let mut state = self.0.lock().unwrap();
        for (request, high) in std::mem::take(&mut state.submissions) {
            if high {
                state.high.push_back(request);
            } else {
                state.normal.push_back(request);
            }
        }
    }

    fn peek(&self, py: Python<'_>) -> Option<Request> {
        let mut state = self.0.lock().unwrap();
        let (id, spec) = state.pending().front()?;
        Some((*id, spec.clone_ref(py)))
    }

    fn pop(&self) -> Option<Request> {
        self.0.lock().unwrap().pending().pop_front()
    }

    fn sizes(&self) -> (usize, usize, usize) {
        let state = self.0.lock().unwrap();
        (
            state.submissions.len(),
            state.normal.len(),
            state.high.len(),
        )
    }
}

type TaskId = (u64, BigInt);

#[derive(Default)]
struct BudgetState {
    deadlines: BTreeSet<(u64, TaskId)>,
    tasks: HashMap<TaskId, (u64, Vec<Arc<ObjectKeyData>>)>,
    holders: HashMap<Arc<ObjectKeyData>, (usize, u64)>,
    bytes: u64,
}

impl BudgetState {
    fn retire(&mut self, task: &TaskId) {
        let Some((deadline, keys)) = self.tasks.remove(task) else {
            return;
        };
        self.deadlines.remove(&(deadline, task.clone()));
        for key in keys {
            let entry = self
                .holders
                .get_mut(&key)
                .expect("budget key without holder");
            entry.0 -= 1;
            if entry.0 == 0 {
                self.bytes -= entry.1;
                self.holders.remove(&key);
            }
        }
    }
}

/// Bytes read-locked by in-flight L2 stores. A key held by several stores
/// counts once, at the size its first store recorded.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
#[derive(Default)]
pub(super) struct StoreBudget(Mutex<BudgetState>);

#[pymethods]
impl StoreBudget {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn record(
        &self,
        task: TaskId,
        deadline_ns: u64,
        keys: Vec<Bound<'_, PyAny>>,
        sizes: Vec<u64>,
    ) -> PyResult<()> {
        if keys.len() != sizes.len() {
            return Err(PyValueError::new_err("one size per key is required"));
        }
        let keys = identities(&keys)?;
        let mut state = self.0.lock().unwrap();
        if state.tasks.contains_key(&task) {
            return Err(PyValueError::new_err("store task already recorded"));
        }
        for (key, &size) in keys.iter().zip(&sizes) {
            if let Some(entry) = state.holders.get_mut(key) {
                entry.0 += 1;
            } else {
                state.holders.insert(Arc::clone(key), (1, size));
                state.bytes += size;
            }
        }
        state.deadlines.insert((deadline_ns, task.clone()));
        state.tasks.insert(task, (deadline_ns, keys));
        Ok(())
    }

    fn expire(&self, now_ns: u64) {
        let mut state = self.0.lock().unwrap();
        while let Some((deadline, task)) = state.deadlines.first().cloned() {
            if deadline > now_ns {
                break;
            }
            state.retire(&task);
        }
    }

    fn finish(&self, task: TaskId) {
        self.0.lock().unwrap().retire(&task);
    }

    fn bytes(&self) -> u64 {
        self.0.lock().unwrap().bytes
    }

    fn clear(&self) {
        *self.0.lock().unwrap() = BudgetState::default();
    }
}

/// Convert ``ObjectKey`` objects. Consecutive keys with equal identity fields
/// share one context, so a batch from one request builds it once.
fn identities(keys: &[Bound<'_, PyAny>]) -> PyResult<Vec<Arc<ObjectKeyData>>> {
    let mut out = Vec::with_capacity(keys.len());
    let mut last: Option<([Py<PyAny>; 4], Arc<ObjectKeyContext>)> = None;
    for key in keys {
        let identity = key.getattr("identity")?;
        let fields = [
            identity.getattr("model_name")?,
            identity.getattr("object_group_id")?,
            identity.getattr("cache_salt")?,
            identity.getattr("tags")?,
        ];
        let mut reuse = None;
        if let Some((prev, context)) = &last {
            let mut same = true;
            for (a, b) in prev.iter().zip(&fields) {
                if !(a.is(b) || a.bind(key.py()).eq(b)?) {
                    same = false;
                    break;
                }
            }
            reuse = same.then_some(context);
        }
        let context = match reuse {
            Some(context) => Arc::clone(context),
            None => {
                let tags = fields[3].cast::<PyMapping>()?;
                let context = ObjectKeyContext::from_python(
                    fields[0].cast::<PyString>()?,
                    fields[1].extract::<BigInt>()?,
                    Some(fields[2].cast::<PyString>()?),
                    (tags.len()? > 0).then_some(tags),
                )?;
                last = Some((fields.map(Bound::unbind), Arc::clone(&context)));
                context
            }
        };
        let chunk_hash = identity.getattr("chunk_hash")?;
        let kv_rank = KvRank::from(identity.getattr("kv_rank")?.extract::<BigInt>()?);
        out.push(Arc::new(
            ObjectKeyRef {
                chunk_hash: chunk_hash.cast::<PyBytes>()?.as_bytes(),
                kv_rank: &kv_rank,
                context: &context,
            }
            .into_owned(),
        ));
    }
    Ok(out)
}
