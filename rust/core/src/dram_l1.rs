// SPDX-License-Identifier: Apache-2.0

use crate::object_key_identity::ObjectKeyIdentity;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::{PyDict, PyList};
use std::collections::{HashMap, VecDeque};
use std::sync::{Condvar, Mutex, MutexGuard};

type Obj = Py<PyAny>;
type Keys = Vec<Obj>;
type Rows = PyResult<Py<PyDict>>;

#[derive(Default)]
struct Index {
    entries: HashMap<ObjectKeyIdentity, Entry>,
    closed: bool,
    close_result: Option<PyResult<()>>,
}

struct Entry {
    key: Obj,
    buffer: Obj,
    writer: Option<String>,
    readers: usize,
    temporary: bool,
    prefetched: bool,
    size: usize,
}

enum Op<'a> {
    Publish(&'a str, usize),
    Abort(&'a str),
    Read(usize),
    Release(usize),
    Delete(bool),
}

impl Op<'_> {
    fn should_process<K: Clone + Eq + std::hash::Hash>(
        &self,
        seen: &mut std::collections::HashSet<K>,
        id: &K,
    ) -> bool {
        matches!(self, Op::Read(1..) | Op::Release(_)) || seen.insert(id.clone())
    }
}

impl Entry {
    // A key has one staged writer or a published value. Return whether
    // the caller must remove the entry and give the buffer back.
    fn apply(&mut self, op: &Op<'_>) -> Result<bool, &'static str> {
        match *op {
            Op::Publish(tag, _) | Op::Abort(tag) if self.writer.as_deref() != Some(tag) => {
                return Err("KEY_NOT_EXIST");
            }
            Op::Publish(_, count) => {
                self.writer = None;
                self.readers = count;
                return Ok(self.temporary && count == 0);
            }
            Op::Abort(_) => return Ok(true),
            Op::Delete(false) if self.writer.is_some() || self.readers > 0 => {
                return Err("KEY_IS_LOCKED");
            }
            Op::Delete(_) => return Ok(true),
            _ if self.writer.is_some() => return Err("KEY_NOT_EXIST"),
            Op::Read(0) if self.readers == 0 => return Err("KEY_NOT_READABLE"),
            Op::Read(count) => {
                self.readers = self.readers.checked_add(count).ok_or("KEY_NOT_READABLE")?;
            }
            Op::Release(_) if self.readers == 0 => return Err("KEY_IN_WRONG_STATE"),
            Op::Release(count) => {
                self.readers = self
                    .readers
                    .checked_sub(count)
                    .ok_or("KEY_IN_WRONG_STATE")?;
                if self.readers == 0 {
                    self.prefetched = false;
                    return Ok(self.temporary);
                }
            }
        }
        Ok(false)
    }
}

#[pyclass(frozen, weakref, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct RustDramL1Manager {
    #[pyo3(get)]
    config: Obj,
    #[pyo3(get)]
    l1_manager_id: Obj,
    #[pyo3(get)]
    backend_type: Obj,
    pool: Obj,
    errors: Obj,
    listeners: Py<PyList>,
    listener_lock: Obj,
    events: Mutex<VecDeque<(&'static str, Keys)>>,
    dispatching: Mutex<()>,
    index: Mutex<Index>,
    pending_frees: Mutex<usize>,
    frees_finished: Condvar,
    close_finished: Condvar,
}

fn count(n: &Bound<'_, PyAny>) -> PyResult<usize> {
    n.py()
        .import("lmcache.v1.distributed.l1_manager.base")?
        .call_method1("validate_read_locks", (n,))?
        .extract()
}

fn identity(key: &Bound<'_, PyAny>) -> PyResult<ObjectKeyIdentity> {
    let id = key.getattr("identity")?;
    ObjectKeyIdentity::new(
        id.getattr("chunk_hash")?.extract()?,
        id.getattr("kv_rank")?.extract()?,
        id.getattr("model_name")?.downcast()?,
        id.getattr("object_group_id")?.extract()?,
        Some(id.getattr("cache_salt")?.downcast()?),
        Some(id.getattr("tags")?.downcast()?),
    )
}

impl RustDramL1Manager {
    fn bytes(&self, py: Python<'_>, filter: fn(&Entry) -> bool) -> usize {
        let index = self.index.lock_py_attached(py).unwrap();
        index
            .entries
            .values()
            .filter(|e| filter(e))
            .map(|e| e.size)
            .sum()
    }

    fn with_listener_lock<T>(
        &self,
        py: Python<'_>,
        f: impl FnOnce() -> PyResult<T>,
    ) -> PyResult<T> {
        self.listener_lock.call_method0(py, "acquire")?;
        let result = f();
        self.listener_lock.call_method0(py, "release")?;
        result
    }

    fn enqueue(&self, method: &'static str, keys: Keys) {
        if !keys.is_empty() {
            self.events.lock().unwrap().push_back((method, keys));
        }
    }

    fn dispatch(&self, py: Python<'_>) -> PyResult<()> {
        self.with_listener_lock(py, || {
            // A reentrant callback leaves its events for the outer dispatcher.
            let Ok(_guard) = self.dispatching.try_lock() else {
                return Ok(());
            };
            let listeners = self.listeners.bind(py);
            loop {
                let event = self.events.lock().unwrap().pop_front();
                let Some((method, keys)) = event else {
                    return Ok(());
                };
                let keys = PyList::new(py, keys)?;
                for listener in listeners.to_tuple().iter() {
                    // An earlier callback may have unregistered this listener.
                    if listeners.iter().any(|current| current.is(&listener)) {
                        if let Err(err) = listener.call_method1(method, (&keys,)) {
                            err.write_unraisable(py, Some(&listener));
                        }
                    }
                }
            }
        })
    }

    fn free_buffers(
        &self,
        py: Python<'_>,
        index: MutexGuard<'_, Index>,
        buffers: Keys,
    ) -> PyResult<()> {
        if buffers.is_empty() {
            return Ok(());
        }
        // Register the free before close can observe the updated index.
        *self.pending_frees.lock().unwrap() += 1;
        drop(index);
        let result = self.pool.call_method1(py, "free", (buffers,));
        let mut pending = self.pending_frees.lock().unwrap();
        *pending -= 1;
        if *pending == 0 {
            self.frees_finished.notify_all();
        }
        drop(pending);
        result.map(|_| ())
    }

    fn run(&self, py: Python<'_>, keys: Keys, op: Op<'_>) -> Rows {
        let rows = PyDict::new(py);
        let mut done = Vec::new();
        let mut deleted = Vec::new();
        let mut free = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut validated = Vec::with_capacity(keys.len());
        for key in keys {
            let id = identity(key.bind(py))?;
            if !op.should_process(&mut seen, &id) {
                continue;
            }
            validated.push((id, key));
        }
        let mut index = self.index.lock_py_attached(py).unwrap();
        // Stage changes until every Python result key has been inserted successfully.
        let mut changes: HashMap<&ObjectKeyIdentity, Option<Entry>> =
            HashMap::with_capacity(validated.len());
        for (id, key) in &validated {
            let mut buffer = None;
            // A repeated key sees the preceding lock count or removal in this batch.
            let current = match changes.get(id) {
                Some(change) => change.as_ref(),
                None => index.entries.get(id),
            };
            let result = current.ok_or("KEY_NOT_EXIST").and_then(|entry| {
                let mut staged = Entry {
                    key: entry.key.clone_ref(py),
                    buffer: entry.buffer.clone_ref(py),
                    writer: entry.writer.clone(),
                    readers: entry.readers,
                    temporary: entry.temporary,
                    prefetched: entry.prefetched,
                    size: entry.size,
                };
                let remove = staged.apply(&op)?;
                if !(matches!(op, Op::Publish(_, 0)) && staged.temporary) {
                    done.push(key.clone_ref(py));
                }
                if !remove {
                    buffer = Some(staged.buffer.clone_ref(py));
                }
                Ok((!remove).then_some(staged))
            });
            let status = match result {
                Err(error) => error,
                Ok(change) => {
                    changes.insert(id, change);
                    "SUCCESS"
                }
            };
            let code = self.errors.getattr(py, status)?;
            if matches!(op, Op::Read(_) | Op::Publish(_, 1..)) {
                rows.set_item(key, (code, buffer))?;
            } else {
                rows.set_item(key, code)?;
            }
        }
        // Consume each change once in first-seen order, including buffer returns.
        for (id, _) in &validated {
            let Some(change) = changes.remove(id) else {
                continue;
            };
            if let Some(entry) = change {
                *index.entries.get_mut(id).unwrap() = entry;
            } else {
                let old = index.entries.remove(id).unwrap();
                deleted.push(old.key);
                free.push(old.buffer);
            }
        }
        self.enqueue("on_l1_keys_deleted_by_manager", deleted);
        match op {
            Op::Read(0) | Op::Abort(_) | Op::Delete(_) => {}
            Op::Publish(_, 0) => self.enqueue("on_l1_keys_write_finished", done),
            Op::Publish(_, _) => self.enqueue("on_l1_keys_finish_write_and_reserve_read", done),
            Op::Read(_) => self.enqueue("on_l1_keys_reserved_read", done),
            Op::Release(_) => self.enqueue("on_l1_keys_read_finished", done),
        }
        self.free_buffers(py, index, free)?;
        self.dispatch(py)?;
        Ok(rows.unbind())
    }
}

#[pymethods]
impl RustDramL1Manager {
    #[new]
    fn new(py: Python<'_>, config: Obj) -> PyResult<Self> {
        let base = py.import("lmcache.v1.distributed.l1_manager.base")?;
        let api = py.import("lmcache.v1.distributed.api")?;
        let memory = py.import("lmcache.v1.distributed.memory_manager")?;
        let cfg = config.getattr(py, "memory_config")?;
        let errors = py.import("lmcache.v1.distributed.error")?;
        Ok(Self {
            config,
            pool: memory.call_method1("L1MemoryManager", (cfg,))?.unbind(),
            errors: errors.getattr("L1Error")?.unbind(),
            l1_manager_id: base.call_method0("next_l1_manager_id")?.unbind(),
            backend_type: api.getattr("L1BackendType")?.getattr("DRAM")?.unbind(),
            listeners: PyList::empty(py).unbind(),
            listener_lock: py.import("threading")?.call_method0("RLock")?.unbind(),
            events: Mutex::default(),
            dispatching: Mutex::default(),
            index: Mutex::default(),
            pending_frees: Mutex::default(),
            frees_finished: Condvar::new(),
            close_finished: Condvar::new(),
        })
    }

    #[pyo3(signature=(keys, is_temporary, layout_desc, tag="", *, allow_resident=false))]
    fn reserve_write(
        &self,
        py: Python<'_>,
        keys: Keys,
        is_temporary: Vec<bool>,
        layout_desc: Obj,
        tag: &str,
        allow_resident: bool,
    ) -> Rows {
        if keys.len() != is_temporary.len() {
            return Err(PyValueError::new_err("one flag per key required"));
        }
        let rows = PyDict::new(py);
        // A resident key cannot accept a second writer in this single-slot index.
        let _ = allow_resident;
        let mut pending = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let rejected = self.errors.getattr(py, "KEY_NOT_WRITABLE")?;
        let mut index = self.index.lock_py_attached(py).unwrap();
        if index.closed {
            drop(index);
            for key in keys {
                rows.set_item(key, (&rejected, py.None()))?;
            }
            return Ok(rows.unbind());
        }
        for (key, temporary) in keys.into_iter().zip(is_temporary) {
            let id = identity(key.bind(py))?;
            if index.entries.contains_key(&id) {
                rows.set_item(key, (&rejected, py.None()))?;
            } else if seen.insert(id.clone()) {
                pending.push((id, key, temporary));
            }
        }
        if pending.is_empty() {
            return Ok(rows.unbind());
        }
        let (code, buffers): (Obj, Vec<Obj>) = self
            .pool
            .call_method1(py, "allocate", (layout_desc, pending.len()))?
            .extract(py)?;
        let mut wrote = Vec::new();
        let mut staged = Vec::with_capacity(buffers.len());
        let result = (|| -> PyResult<()> {
            for (i, (id, key, temporary)) in pending.into_iter().enumerate() {
                let buffer = buffers.get(i);
                rows.set_item(&key, (&code, buffer))?;
                if let Some(buffer) = buffer {
                    buffer.call_method1(py, "set_l1_manager", (&self.l1_manager_id,))?;
                    let size = buffer.call_method0(py, "get_size")?.extract(py)?;
                    wrote.push(key.clone_ref(py));
                    let entry = Entry {
                        key,
                        buffer: buffer.clone_ref(py),
                        writer: Some(tag.into()),
                        readers: 0,
                        temporary,
                        prefetched: false,
                        size,
                    };
                    staged.push((id, entry));
                }
            }
            Ok(())
        })();
        if let Err(err) = result {
            drop(staged);
            drop(rows);
            self.free_buffers(py, index, buffers)?;
            return Err(err);
        }
        index.entries.extend(staged);
        self.enqueue("on_l1_keys_reserved_write", wrote);
        drop(index);
        self.dispatch(py)?;
        Ok(rows.unbind())
    }

    #[pyo3(signature=(keys, tag=""))]
    fn finish_write(&self, py: Python<'_>, keys: Keys, tag: &str) -> Rows {
        self.run(py, keys, Op::Publish(tag, 0))
    }

    #[pyo3(signature=(keys, tag=""))]
    fn finish_write_and_delete(&self, py: Python<'_>, keys: Keys, tag: &str) -> Rows {
        self.run(py, keys, Op::Abort(tag))
    }

    #[pyo3(signature=(keys, read_locks=1, tag=""))]
    fn finish_write_and_reserve_read(
        &self,
        py: Python<'_>,
        keys: Keys,
        #[pyo3(from_py_with = count)] read_locks: usize,
        tag: &str,
    ) -> Rows {
        self.run(py, keys, Op::Publish(tag, read_locks))
    }

    #[pyo3(signature=(keys, read_locks=1))]
    fn reserve_read(
        &self,
        py: Python<'_>,
        keys: Keys,
        #[pyo3(from_py_with = count)] read_locks: usize,
    ) -> Rows {
        self.run(py, keys, Op::Read(read_locks))
    }

    fn unsafe_read(&self, py: Python<'_>, keys: Keys) -> Rows {
        self.run(py, keys, Op::Read(0))
    }

    #[pyo3(signature=(keys, read_locks=1))]
    fn finish_read(
        &self,
        py: Python<'_>,
        keys: Keys,
        #[pyo3(from_py_with = count)] read_locks: usize,
    ) -> Rows {
        self.run(py, keys, Op::Release(read_locks))
    }

    #[pyo3(signature=(keys, force=false))]
    fn delete(&self, py: Python<'_>, keys: Keys, force: bool) -> Rows {
        self.run(py, keys, Op::Delete(force))
    }

    #[pyo3(signature=(force=false))]
    fn clear(&self, py: Python<'_>, force: bool) -> PyResult<()> {
        let index = self.index.lock_py_attached(py).unwrap();
        let keys = index
            .entries
            .values()
            .map(|e| e.key.clone_ref(py))
            .collect();
        drop(index);
        self.delete(py, keys, force)?;
        Ok(())
    }

    fn is_key_evictable(&self, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        let id = identity(key)?;
        let index = self.index.lock_py_attached(key.py()).unwrap();
        Ok(index
            .entries
            .get(&id)
            .is_some_and(|e| e.writer.is_none() && e.readers == 0))
    }

    fn track_prefetch_locked(&self, py: Python<'_>, keys: Keys) -> PyResult<()> {
        let mut index = self.index.lock_py_attached(py).unwrap();
        for key in keys {
            if let Some(e) = index.entries.get_mut(&identity(key.bind(py))?) {
                e.prefetched = e.readers > 0;
            }
        }
        Ok(())
    }

    fn get_prefetch_locked_bytes(&self, py: Python<'_>) -> usize {
        self.bytes(py, |e| e.prefetched)
    }

    fn get_staging_memory_usage(&self, py: Python<'_>) -> usize {
        self.bytes(py, |e| e.writer.is_some())
    }

    fn register_listener(&self, py: Python<'_>, listener: Obj) -> PyResult<()> {
        self.with_listener_lock(py, || self.listeners.bind(py).append(listener))
    }

    fn unregister_listener(&self, py: Python<'_>, listener: Obj) -> PyResult<()> {
        self.with_listener_lock(py, || {
            let listeners = self.listeners.bind(py);
            if let Some(index) = listeners.iter().position(|current| current.is(&listener)) {
                listeners.del_item(index)?;
            }
            Ok(())
        })
    }

    fn touch_keys(&self, py: Python<'_>, keys: Keys) -> PyResult<()> {
        let index = self.index.lock_py_attached(py).unwrap();
        self.enqueue("on_l1_keys_accessed", keys);
        drop(index);
        self.dispatch(py)
    }

    fn get_memory_tags(&self, py: Python<'_>) -> PyResult<Obj> {
        let api = py.import("lmcache.v1.distributed.api")?;
        let segment = api.getattr("MemorySegment")?.getattr("DRAM")?;
        let locality = api.getattr("MemoryResidency")?.getattr("LOCAL")?;
        Ok(api
            .call_method1("MemoryTags", (segment, locality))?
            .unbind())
    }

    fn get_memory_usage(&self, py: Python<'_>) -> PyResult<(usize, usize)> {
        self.pool.call_method0(py, "get_memory_usage")?.extract(py)
    }

    fn get_capacity_bytes(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.get_memory_usage(py)?.1)
    }

    fn get_l1_memory_desc(&self, py: Python<'_>) -> PyResult<Obj> {
        self.pool.call_method0(py, "get_l1_memory_desc")
    }

    fn memcheck(&self, py: Python<'_>) -> PyResult<Obj> {
        self.pool.call_method0(py, "memcheck")
    }

    fn report_status(&self, py: Python<'_>) -> Rows {
        let status = PyDict::new(py);
        let (used, total) = self.get_memory_usage(py)?;
        let index = self.index.lock_py_attached(py).unwrap();
        let writes = index
            .entries
            .values()
            .filter(|e| e.writer.is_some())
            .count();
        let reads = index.entries.values().filter(|e| e.readers > 0).count();
        status.set_item("implementation", "rust")?;
        status.set_item("rust_core_loaded", true)?;
        status.set_item("backend", "dram")?;
        status.set_item("is_healthy", self.memcheck(py)?)?;
        status.set_item("memory_used_bytes", used)?;
        status.set_item("memory_total_bytes", total)?;
        status.set_item("total_object_count", index.entries.len())?;
        status.set_item("write_locked_count", writes)?;
        status.set_item("staging_object_count", writes)?;
        status.set_item("read_locked_count", reads)?;
        Ok(status.unbind())
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.with_listener_lock(py, || self.listeners.call_method0(py, "clear"))?;
        let entries = {
            let mut index = self.index.lock_py_attached(py).unwrap();
            if index.closed {
                drop(index);
                py.detach(|| {
                    let index = self.index.lock().unwrap();
                    drop(
                        self.close_finished
                            .wait_while(index, |i| i.close_result.is_none())
                            .unwrap(),
                    );
                });
                let index = self.index.lock_py_attached(py).unwrap();
                return match index.close_result.as_ref().unwrap() {
                    Ok(()) => Ok(()),
                    Err(err) => Err(err.clone_ref(py)),
                };
            }
            index.closed = true;
            std::mem::take(&mut index.entries)
        };
        // Allow Python free calls on other threads to finish while we wait.
        py.detach(|| {
            let pending = self.pending_frees.lock().unwrap();
            drop(
                self.frees_finished
                    .wait_while(pending, |n| *n != 0)
                    .unwrap(),
            );
        });
        let result = (|| -> PyResult<()> {
            let buffers: Vec<_> = entries.into_values().map(|entry| entry.buffer).collect();
            if !buffers.is_empty() {
                self.pool.call_method1(py, "free", (buffers,))?;
            }
            self.pool.call_method0(py, "close")?;
            Ok(())
        })();
        let saved = result.as_ref().map(|_| ()).map_err(|err| err.clone_ref(py));
        self.index.lock_py_attached(py).unwrap().close_result = Some(saved);
        self.close_finished.notify_all();
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_publication_processes_each_key_once() {
        for op in [Op::Publish("", 0), Op::Publish("", 1)] {
            let mut seen = std::collections::HashSet::new();
            let keys: Vec<_> = [1, 1, 2, 1]
                .into_iter()
                .filter(|id| op.should_process(&mut seen, id))
                .collect();
            assert_eq!(keys, vec![1, 2]);
        }
    }
}
