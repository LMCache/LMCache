// SPDX-License-Identifier: Apache-2.0

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::os::fd::RawFd;
use std::sync::Mutex;
use std::time::{Duration, Instant};

// Step and transition values mirror StoreStep, PrefetchStep and
// PrefetchTransition in controller_state.py.
const CONTROL: u32 = 0;
const STORE_WRITES: u32 = 1;
const STORE_COMPLETE: u32 = 2;
const STORE_SUBMIT: u32 = 3;
const STORE_DETACH: u32 = 4;
const STORE_RETRY: u32 = 5;
const PREFETCH_SUBMISSIONS: u32 = 1;
const PREFETCH_ADVANCE: u32 = 2;
const PREFETCH_ADMIT: u32 = 3;
const PREFETCH_DETACH: u32 = 4;
const PLAN: u32 = 0;
const FINISH: u32 = 1;

#[derive(Clone, Copy)]
enum Route {
    Control,
    Submissions,
    Completions(usize),
    Loads(usize),
}

type Tick = (Vec<u32>, BTreeSet<usize>, BTreeSet<usize>);

/// Notifier routes of one controller loop, waited on without the GIL.
struct Routes {
    routes: Mutex<BTreeMap<RawFd, Route>>,
    eventfd: bool,
}

struct Ready {
    submitted: bool,
    completed: BTreeSet<usize>,
    loaded: BTreeSet<usize>,
}

impl Routes {
    fn new(eventfd: bool) -> Self {
        Self {
            routes: Mutex::new(BTreeMap::new()),
            eventfd,
        }
    }

    fn watch(&self, fd: RawFd, route: Route) {
        self.routes.lock().unwrap().insert(fd, route);
    }

    fn unwatch(&self, fd: RawFd) -> PyResult<()> {
        self.routes
            .lock()
            .unwrap()
            .remove(&fd)
            .map(|_| ())
            .ok_or_else(|| PyKeyError::new_err(fd))
    }

    fn wait(&self, py: Python<'_>, timeout_ms: i32) -> PyResult<Ready> {
        if timeout_ms < 0 {
            return Err(PyValueError::new_err("timeout_ms must be non-negative"));
        }
        let routes = self.routes.lock().unwrap().clone();
        let eventfd = self.eventfd;
        py.detach(|| wait_and_consume(&routes, timeout_ms, eventfd))
            .map_err(PyErr::from)
    }
}

/// Schedules the store loop: each round applies control changes and L1
/// writes, handles completions, submits queued stores, detaches drained
/// adapters and retries refused deletions.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct StoreLoop(Routes);

#[pymethods]
impl StoreLoop {
    /// ``eventfd`` selects an 8-byte counter read instead of a pipe read.
    #[new]
    fn new(eventfd: bool) -> Self {
        Self(Routes::new(eventfd))
    }

    fn watch_control(&self, fd: RawFd) {
        self.0.watch(fd, Route::Control);
    }

    fn watch_writes(&self, fd: RawFd) {
        self.0.watch(fd, Route::Submissions);
    }

    fn watch_completions(&self, fd: RawFd, adapter: usize) {
        self.0.watch(fd, Route::Completions(adapter));
    }

    fn unwatch(&self, fd: RawFd) -> PyResult<()> {
        self.0.unwatch(fd)
    }

    fn poll(&self, py: Python<'_>, timeout_ms: i32) -> PyResult<Tick> {
        let ready = self.0.wait(py, timeout_ms)?;
        let mut steps = vec![CONTROL, STORE_WRITES];
        if !ready.completed.is_empty() {
            steps.push(STORE_COMPLETE);
        }
        steps.extend([STORE_SUBMIT, STORE_DETACH, STORE_RETRY]);
        Ok((steps, ready.completed, BTreeSet::new()))
    }
}

/// Schedules the prefetch loop and the phase transitions of its requests.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct PrefetchLoop(Routes);

#[pymethods]
impl PrefetchLoop {
    /// ``eventfd`` selects an 8-byte counter read instead of a pipe read.
    #[new]
    fn new(eventfd: bool) -> Self {
        Self(Routes::new(eventfd))
    }

    fn watch_control(&self, fd: RawFd) {
        self.0.watch(fd, Route::Control);
    }

    fn watch_submissions(&self, fd: RawFd) {
        self.0.watch(fd, Route::Submissions);
    }

    fn watch_lookups(&self, fd: RawFd, adapter: usize) {
        self.0.watch(fd, Route::Completions(adapter));
    }

    fn watch_loads(&self, fd: RawFd, adapter: usize) {
        self.0.watch(fd, Route::Loads(adapter));
    }

    fn unwatch(&self, fd: RawFd) -> PyResult<()> {
        self.0.unwatch(fd)
    }

    fn poll(&self, py: Python<'_>, timeout_ms: i32) -> PyResult<Tick> {
        let ready = self.0.wait(py, timeout_ms)?;
        let mut steps = vec![CONTROL];
        if ready.submitted {
            steps.push(PREFETCH_SUBMISSIONS);
        }
        if !ready.completed.is_empty() || !ready.loaded.is_empty() {
            steps.push(PREFETCH_ADVANCE);
        }
        steps.extend([PREFETCH_ADMIT, PREFETCH_DETACH]);
        Ok((steps, ready.completed, ready.loaded))
    }

    #[pyo3(signature = (*, in_lookup, lookups_done, loads_done))]
    fn next_transition(
        &self,
        in_lookup: bool,
        lookups_done: bool,
        loads_done: bool,
    ) -> Option<u32> {
        if in_lookup {
            lookups_done.then_some(PLAN)
        } else {
            loads_done.then_some(FINISH)
        }
    }
}

fn wait_and_consume(
    routes: &BTreeMap<RawFd, Route>,
    timeout_ms: i32,
    eventfd: bool,
) -> io::Result<Ready> {
    let mut entries: Vec<libc::pollfd> = routes
        .keys()
        .map(|&fd| libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        })
        .collect();
    let deadline = Instant::now() + Duration::from_millis(timeout_ms as u64);
    let mut remaining = timeout_ms;
    loop {
        // SAFETY: entries is a valid, writable pollfd array of the given length.
        let rc = unsafe {
            libc::poll(
                entries.as_mut_ptr(),
                entries.len() as libc::nfds_t,
                remaining,
            )
        };
        if rc >= 0 {
            break;
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
        // Like Python's select.poll, retry with what is left of the timeout.
        let left = deadline.saturating_duration_since(Instant::now());
        remaining = left.as_millis().min(i32::MAX as u128) as i32;
    }
    let mut ready = Ready {
        submitted: false,
        completed: BTreeSet::new(),
        loaded: BTreeSet::new(),
    };
    for (entry, route) in entries.iter().zip(routes.values()) {
        if entry.revents & libc::POLLIN == 0 {
            continue;
        }
        consume(entry.fd, eventfd);
        match *route {
            Route::Control => {}
            Route::Submissions => ready.submitted = true,
            Route::Completions(adapter) => {
                ready.completed.insert(adapter);
            }
            Route::Loads(adapter) => {
                ready.loaded.insert(adapter);
            }
        }
    }
    Ok(ready)
}

/// Read one notification. POLLIN guarantees the read does not block, even on
/// a blocking fd; bytes a pipe still holds wake the next poll.
fn consume(fd: RawFd, eventfd: bool) {
    let mut buffer = [0u8; 4096];
    let length = if eventfd { 8 } else { buffer.len() };
    loop {
        // SAFETY: buffer has at least `length` writable bytes.
        let rc = unsafe { libc::read(fd, buffer.as_mut_ptr().cast(), length) };
        if rc >= 0 || io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
            return;
        }
    }
}
