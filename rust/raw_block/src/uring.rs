// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::collections::HashSet;
use std::io;
use std::os::unix::io::RawFd;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use io_uring::cqueue::{Entry, Entry32};
use io_uring::squeue::{Entry as SqueueEntry, Entry128};
use io_uring::IoUring;

const CANCEL_USER_DATA_TAG: u64 = 1 << 63;

#[cfg(test)]
pub(crate) static PANIC_WORKER_PATH: Mutex<Option<String>> = Mutex::new(None);

pub(crate) fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

// Wrapper enum to support both standard and big io_uring entries
// This allows fallback to standard entries on kernels < 5.19
#[derive(Clone)]
pub(crate) enum IoUringWrapper {
    Standard(Arc<Mutex<IoUring<SqueueEntry, Entry>>>),
    Big(Arc<Mutex<IoUring<Entry128, Entry32>>>),
}

impl IoUringWrapper {
    pub(crate) fn submit(&self) -> io::Result<usize> {
        match self {
            Self::Standard(ring) => lock_unpoisoned(ring).submitter().submit(),
            Self::Big(ring) => lock_unpoisoned(ring).submitter().submit(),
        }
    }

    // Get the submission queue length
    pub(crate) fn submission_len(&self) -> usize {
        match self {
            IoUringWrapper::Standard(ring) => {
                let mut ring = lock_unpoisoned(ring);
                let len = ring.submission().len();
                len
            }
            IoUringWrapper::Big(ring) => {
                let mut ring = lock_unpoisoned(ring);
                let len = ring.submission().len();
                len
            }
        }
    }

    // Sync the submission queue
    pub(crate) fn submission_sync(&self) {
        match self {
            IoUringWrapper::Standard(ring) => {
                let mut ring = lock_unpoisoned(ring);
                ring.submission().sync();
            }
            IoUringWrapper::Big(ring) => {
                let mut ring = lock_unpoisoned(ring);
                ring.submission().sync();
            }
        }
    }

    pub(crate) fn cancel_submitted(&self) -> io::Result<()> {
        let timeout = Some(io_uring::types::Timespec::new().sec(1));
        let cancel = io_uring::types::CancelBuilder::any();
        match self {
            Self::Standard(ring) => lock_unpoisoned(ring)
                .submitter()
                .register_sync_cancel(timeout, cancel),
            Self::Big(ring) => lock_unpoisoned(ring)
                .submitter()
                .register_sync_cancel(timeout, cancel),
        }
    }

    pub(crate) fn reap_without_submitting(&self) -> io::Result<usize> {
        let flags = io_uring::EnterFlags::GETEVENTS.bits();
        match self {
            Self::Standard(ring) => unsafe {
                lock_unpoisoned(ring)
                    .submitter()
                    .enter::<libc::sigset_t>(0, 0, flags, None)
            },
            Self::Big(ring) => unsafe {
                lock_unpoisoned(ring)
                    .submitter()
                    .enter::<libc::sigset_t>(0, 0, flags, None)
            },
        }
    }
}

/// Completion primitive for synchronous io_uring operations.
///
/// When a Python call needs to wait for an I/O operation to complete,
/// we use this primitive. The worker thread will call `set()` with the
/// result, and the caller calls `wait()` to block until the result is ready.
///
/// Fields:
/// - `result`: Stores the completion status (Ok or Err)
/// - `cvar`: Condition variable for signaling when result is available
pub(crate) struct IoCompletion {
    result: Mutex<Option<Result<(), DeviceError>>>,
    cvar: Condvar,
}

impl IoCompletion {
    pub(crate) fn new() -> Self {
        Self {
            result: Mutex::new(None),
            cvar: Condvar::new(),
        }
    }
    pub(crate) fn set(&self, r: Result<(), DeviceError>) {
        let mut guard = self
            .result
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(r);
        self.cvar.notify_one();
    }
    pub(crate) fn wait(&self) -> Result<(), DeviceError> {
        let mut guard = self
            .result
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while guard.is_none() {
            guard = self
                .cvar
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        guard.take().unwrap()
    }
}

/// Manages io_uring worker thread notification, using one `epoll` instance
/// over two eventfds to wait on two event sources at once: a producer-side
/// eventfd signalled when Python pushes a new submission, and a CQ-side
/// eventfd signalled by the kernel when a completion is posted.
pub(crate) struct UringNotify {
    /// Epoll instance watching both `producer_efd` and `cq_efd`. A single
    /// `epoll_wait` on this fd blocks until either eventfd becomes readable,
    /// so the worker can react to user-space queue pushes and kernel CQE
    /// posts from the same call site.
    epoll_fd: RawFd,
    /// Eventfd written by Python producer threads after pushing into the
    /// submission queue. Replaces the `Condvar::notify_one` used in the
    /// pre-eventfd design. Also written by `do_close` so the worker can
    /// break out of `epoll_wait` and observe the shutdown flag.
    producer_efd: RawFd,
    /// Eventfd registered with the io_uring instance via
    /// `Submitter::register_eventfd`. The kernel writes to it whenever a
    /// CQE is posted, so the worker is woken without having to drain the
    /// completion queue speculatively.
    pub(crate) cq_efd: RawFd,
}

impl UringNotify {
    /// Builds the three fds (two eventfds + one epoll) and wires the
    /// eventfds into the epoll instance. Cleans up partially-built state
    /// on any error path so no fd leaks if construction fails midway.
    pub(crate) fn new() -> io::Result<Self> {
        // Producer-side eventfd. Counter starts at 0 (no pending events).
        // EFD_CLOEXEC prevents leaking the fd into a child process via
        // execve. EFD_NONBLOCK makes read() return EAGAIN (instead of
        // blocking) when the counter is already 0; wait() relies on this
        // non-blocking behaviour to drain safely without hanging.
        let producer_efd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        if producer_efd < 0 {
            // Nothing else has been allocated yet -- just bubble the error.
            return Err(io::Error::last_os_error());
        }

        // CQ-side eventfd. The kernel writes to this one after
        // register_eventfd() is called on the io_uring instance.
        let cq_efd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        if cq_efd < 0 {
            // producer_efd is live -- close it before bubbling the error.
            let e = io::Error::last_os_error();
            unsafe { libc::close(producer_efd) };
            return Err(e);
        }

        // Epoll instance fd. EPOLL_CLOEXEC for the same hygiene reason as
        // EFD_CLOEXEC above.
        let epoll_fd = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        if epoll_fd < 0 {
            // Both eventfds are live; close them before returning.
            let e = io::Error::last_os_error();
            unsafe {
                libc::close(producer_efd);
                libc::close(cq_efd);
            }
            return Err(e);
        }

        // Register both eventfds with the epoll instance so epoll_wait
        // can block on either source.
        //
        // We use EPOLLIN: wake when the counter becomes non-zero
        // (someone signalled). Alternatives we deliberately don't use:
        //   - EPOLLOUT (writable): pointless -- eventfd is effectively
        //     always writable, so it would just busy-loop epoll_wait.
        //   - EPOLLET (edge-triggered): would require fully draining
        //     every wake-up in one go to avoid missing edges. Default
        //     level-triggered fits our drain pattern in wait().
        //   - EPOLLONESHOT: would auto-disarm after each fire and force
        //     us to re-register; not worth the complexity.
        // u64 stores the fd value itself so wait() can identify which
        // fd fired without keeping a side map.
        for fd in [producer_efd, cq_efd] {
            let mut ev = libc::epoll_event {
                events: libc::EPOLLIN as u32,
                u64: fd as u64,
            };
            let rc = unsafe { libc::epoll_ctl(epoll_fd, libc::EPOLL_CTL_ADD, fd, &mut ev) };
            if rc < 0 {
                // All three fds are live; clean up all of them.
                let e = io::Error::last_os_error();
                unsafe {
                    libc::close(epoll_fd);
                    libc::close(producer_efd);
                    libc::close(cq_efd);
                }
                return Err(e);
            }
        }

        // Ownership of all three fds moves into Self; Drop handles the
        // happy-path close.
        Ok(Self {
            epoll_fd,
            producer_efd,
            cq_efd,
        })
    }

    /// Wakes the worker thread by writing 1 to `producer_efd`. Called by
    /// producers after pushing a submission into the queue and by `do_close`
    /// to break the worker out of `epoll_wait` for shutdown.
    pub(crate) fn signal_producer(&self) {
        let v: u64 = 1;
        // Given EFD_NONBLOCK and counter < u64::MAX - 1, the 8-byte write
        // always succeeds, so the return value is intentionally ignored.
        unsafe {
            libc::write(
                self.producer_efd,
                &v as *const u64 as *const libc::c_void,
                8,
            );
        }
    }

    /// Blocks until an eventfd is readable or the optional timeout expires, then drains
    /// each fired fd. Drain is required because epoll is level-triggered:
    /// without consuming the counter, the next epoll_wait would return
    /// immediately on the same already-handled signal.
    pub(crate) fn wait(&self, timeout: Option<Duration>) {
        // A capacity of 2 is enough: only two fds are registered with this
        // epoll instance, so at most two events can come back per call.
        let mut events = [libc::epoll_event { events: 0, u64: 0 }; 2];

        let timeout_ms = timeout.map_or(-1, |delay| {
            delay.as_millis().max(1).min(i32::MAX as u128) as i32
        });
        let event_count =
            unsafe { libc::epoll_wait(self.epoll_fd, events.as_mut_ptr(), 2, timeout_ms) };
        if event_count <= 0 {
            return;
        }

        // For each event reported, read 8 bytes from the corresponding
        // eventfd to reset its counter to 0. The fd value was stashed in
        // ev.u64 during epoll_ctl registration. We discard the read value
        // (we only care that a signal arrived, not how many).
        let mut buf = [0u8; 8];
        for ev in &events[..event_count as usize] {
            let fd = ev.u64 as RawFd;
            // Discard the result. The wake-up was already delivered by
            // epoll_wait; this read only exists to reset the eventfd
            // counter so epoll stops reporting the fd as readable. If it
            // fails, the worst case is one spurious wake-up next
            // iteration. No work is lost, because the real submissions
            // live in the queue and CQ, not in the bytes we just read.
            unsafe {
                libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, 8);
            }
        }
    }
}

impl Drop for UringNotify {
    fn drop(&mut self) {
        unsafe {
            libc::close(self.epoll_fd);
            libc::close(self.producer_efd);
            libc::close(self.cq_efd);
        }
    }
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct WorkerTestHooks {
    submit_pause: TestPause,
    panic_after_cqe_remove: std::sync::atomic::AtomicBool,
}

#[cfg(test)]
#[derive(Default)]
struct TestPause {
    state: Mutex<TestPauseState>,
    cvar: Condvar,
}

#[cfg(test)]
#[derive(Default)]
struct TestPauseState {
    armed: bool,
    paused: bool,
    released: bool,
}

#[cfg(test)]
pub(crate) struct WorkerPauseGuard {
    hooks: Arc<WorkerTestHooks>,
}

#[cfg(test)]
impl WorkerTestHooks {
    pub(crate) fn pause_after_next_submit(self: &Arc<Self>) -> WorkerPauseGuard {
        let mut state = self.submit_pause.state.lock().unwrap();
        assert!(!state.armed && !state.paused);
        state.armed = true;
        state.released = false;
        WorkerPauseGuard {
            hooks: Arc::clone(self),
        }
    }

    pub(crate) fn panic_after_next_cqe_remove(&self) {
        self.panic_after_cqe_remove
            .store(true, std::sync::atomic::Ordering::Release);
    }

    fn pause_after_submit_if_armed(&self) {
        let mut state = self.submit_pause.state.lock().unwrap();
        if !state.armed {
            return;
        }
        state.armed = false;
        state.paused = true;
        self.submit_pause.cvar.notify_all();
        while !state.released {
            state = self.submit_pause.cvar.wait(state).unwrap();
        }
        state.paused = false;
        state.released = false;
    }

    fn panic_after_cqe_remove_if_armed(&self) {
        if self
            .panic_after_cqe_remove
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            panic!("test-injected panic after removing an in-flight request");
        }
    }

    fn wait_until_submit_paused(&self, timeout: Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        let mut state = self.submit_pause.state.lock().unwrap();
        while !state.paused {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                return false;
            }
            let (next_state, result) = self
                .submit_pause
                .cvar
                .wait_timeout(state, remaining)
                .unwrap();
            state = next_state;
            if result.timed_out() && !state.paused {
                return false;
            }
        }
        true
    }

    fn resume_submit(&self) {
        let mut state = self.submit_pause.state.lock().unwrap();
        state.released = true;
        self.submit_pause.cvar.notify_all();
    }
}

#[cfg(test)]
impl WorkerPauseGuard {
    pub(crate) fn wait_until_paused(&self, timeout: Duration) -> bool {
        self.hooks.wait_until_submit_paused(timeout)
    }
}

#[cfg(test)]
impl Drop for WorkerPauseGuard {
    fn drop(&mut self) {
        self.hooks.resume_submit();
    }
}

pub(crate) struct UringEngine {
    pub(crate) ring: Option<IoUringWrapper>,
    pub(crate) queue: Arc<Mutex<Vec<IoSubmission>>>,
    pub(crate) worker: Option<thread::JoinHandle<()>>,
    pub(crate) shutdown: Arc<AtomicBool>,
    pub(crate) worker_error: Arc<Mutex<Option<String>>>,
    pub(crate) batch_ready: Option<Arc<UringNotify>>,
    pub(crate) in_flight_count: Arc<AtomicU64>,
    pub(crate) in_flight_cvar: Arc<Condvar>,
    pub(crate) batch_in_flight: Arc<Mutex<HashMap<u64, BatchTracking>>>,
    pub(crate) batch_cancelled: Arc<Mutex<HashSet<u64>>>,
    pub(crate) batched_buffer_objs: Arc<Mutex<HashMap<u64, Vec<Py<PyAny>>>>>,
    pub(crate) batched_completions: Arc<Mutex<HashMap<u64, Vec<Arc<IoCompletion>>>>>,
    pub(crate) next_batch_id: Arc<AtomicU64>,
    pub(crate) fixed_buffer_regions: Arc<Mutex<Vec<FixedBufferRegion>>>,
    pub(crate) fixed_buffers_registered: Arc<AtomicBool>,
    #[cfg(test)]
    pub(crate) test_hooks: Arc<WorkerTestHooks>,
}

impl UringEngine {
    pub(crate) fn new(
        path: &str,
        use_uring_cmd: bool,
        iouring_queue_depth: usize,
    ) -> PyResult<Self> {
        let worker_error = Arc::new(Mutex::new(None));
        let notify = UringNotify::new()
            .map_err(|e| PyRuntimeError::new_err(format!("UringNotify init failed: {}", e)))?;
        // Try to create IoUring with big entries (Entry128/Entry32) first
        // This is required for io_uring_cmd support (kernel 5.19+)
        // If that fails, fall back to standard entries (Entry/Entry) for kernel 5.4-5.18
        let ring = match IoUring::<Entry128, Entry32>::builder().build(iouring_queue_depth as u32) {
            Ok(big_ring) => {
                // Big entries supported - io_uring_cmd can be used
                if use_uring_cmd {
                    // Validate that device is a character device (required for io_uring_cmd)
                    let is_char_dev = is_character_device(path)?;
                    if !is_char_dev {
                        return Err(PyValueError::new_err(
                                "use_uring_cmd requires an NVMe namespace character device (e.g., /dev/ng0n1)",
                            ));
                    }
                }
                // Register the CQ eventfd with the ring so the kernel writes to it
                // whenever a CQE is posted. Must happen before the ring is wrapped
                // in a Mutex / handed to the worker.
                big_ring
                    .submitter()
                    .register_eventfd(notify.cq_efd)
                    .map_err(|e| {
                        PyRuntimeError::new_err(format!("register_eventfd failed: {}", e))
                    })?;
                let big_ring = Arc::new(Mutex::new(big_ring));
                IoUringWrapper::Big(big_ring)
            }
            Err(_) => {
                // Big entries not supported (kernel < 5.19), fall back to standard entries
                // io_uring_cmd is not available on these kernels
                if use_uring_cmd {
                    return Err(PyRuntimeError::new_err(
                            "io_uring_cmd requires kernel 5.19 or later (big SQE/CQE entries not supported)",
                        ));
                }
                let std_ring = IoUring::<SqueueEntry, Entry>::builder()
                    .build(iouring_queue_depth as u32)
                    .map_err(|e| PyRuntimeError::new_err(format!("io_uring init failed: {}", e)))?;
                // Register the CQ eventfd with the ring so the kernel writes to it
                // whenever a CQE is posted. Must happen before the ring is wrapped
                // in a Mutex / handed to the worker.
                std_ring
                    .submitter()
                    .register_eventfd(notify.cq_efd)
                    .map_err(|e| {
                        PyRuntimeError::new_err(format!("register_eventfd failed: {}", e))
                    })?;
                let std_ring = Arc::new(Mutex::new(std_ring));
                IoUringWrapper::Standard(std_ring)
            }
        };
        let queue = Arc::new(Mutex::new(Vec::<IoSubmission>::new()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let batch_ready = Arc::new(notify);
        let in_flight_count = Arc::new(AtomicU64::new(0));
        let in_flight_cvar = Arc::new(Condvar::new());
        let batched_buffer_objs = Arc::new(Mutex::new(HashMap::<u64, Vec<Py<PyAny>>>::new()));
        let batched_completions =
            Arc::new(Mutex::new(HashMap::<u64, Vec<Arc<IoCompletion>>>::new()));
        let next_batch_id = Arc::new(AtomicU64::new(1));
        let batch_in_flight = Arc::new(Mutex::new(HashMap::<u64, BatchTracking>::new()));
        let batch_cancelled = Arc::new(Mutex::new(HashSet::<u64>::new()));
        #[cfg(test)]
        let test_hooks = Arc::new(WorkerTestHooks::default());

        let ring_clone = ring.clone();
        let queue_clone = Arc::clone(&queue);
        let shutdown_clone = Arc::clone(&shutdown);
        let worker_error_clone = Arc::clone(&worker_error);
        let batch_ready_clone = Arc::clone(&batch_ready);
        let in_flight_count_clone = Arc::clone(&in_flight_count);
        let in_flight_cvar_clone = Arc::clone(&in_flight_cvar);
        let batch_in_flight_clone = Arc::clone(&batch_in_flight);
        let batch_cancelled_clone = Arc::clone(&batch_cancelled);
        #[cfg(test)]
        let worker_test_hooks_clone = Arc::clone(&test_hooks);
        #[cfg(test)]
        let panic_path = path.to_owned();
        let ring_size = iouring_queue_depth;

        // Helper function to copy data from bounce buffer to original buffer
        fn copy_from_bounce_buffer(bounce: &AlignedBuf, orig_ptr: usize, payload_len: usize) {
            unsafe {
                libc::memcpy(
                    orig_ptr as *mut libc::c_void,
                    bounce.as_ptr() as *const libc::c_void,
                    payload_len,
                );
            }
        }

        // Helper function to handle completion result and set IoCompletion
        // Returns Ok(()) for successful completion, Err for errors
        // Note: Short I/O resubmission for regular I/O is handled BEFORE calling this function
        // in the main completion loop. This function only handles:
        // - Full completions
        // - Errors (negative results)
        // - Short I/O during shutdown (cannot resubmit)
        fn handle_completion_result(
            sub: &mut IoSubmission,
            cqe_result: i32,
            is_shutdown: bool,
        ) -> Result<(), DeviceError> {
            let is_uring_cmd = sub.nvme_cmd_data.is_some();

            if cqe_result < 0 {
                let code = -cqe_result;
                let _ = sub.bounce.take();
                Err(DeviceError::io(code, "io_uring I/O error"))
            } else if is_uring_cmd {
                // Non-zero result indicates NVMe command error
                if cqe_result != 0 {
                    let _ = sub.bounce.take();
                    Err(nvme_completion_error(sub, cqe_result))
                } else {
                    // io_uring_cmd successful completion (result == 0)
                    // For reads with bounce buffer, copy data back to original buffer
                    if !sub.is_write {
                        if let (Some(bounce), Some(orig_ptr), Some(payload_len)) =
                            (sub.bounce.take(), sub.original_ptr, sub.payload_len)
                        {
                            copy_from_bounce_buffer(&bounce, orig_ptr, payload_len);
                        }
                    } else {
                        let _ = sub.bounce.take();
                    }
                    Ok(())
                }
            } else {
                // Regular io_uring read/write
                let bytes_transferred = cqe_result as usize;
                if bytes_transferred < sub.len {
                    if is_shutdown {
                        // Short read/write during shutdown: fail the request
                        let _ = sub.bounce.take();
                        Err(DeviceError::runtime(
                            "io_uring worker shutting down: short I/O during shutdown",
                        ))
                    } else {
                        // This should never happen
                        let _ = sub.bounce.take();
                        Err(DeviceError::runtime("Unexpected short I/O: internal error"))
                    }
                } else {
                    // Full completion
                    // For reads with bounce buffer, copy data back to original buffer
                    if !sub.is_write {
                        if let (Some(bounce), Some(orig_ptr), Some(payload_len)) =
                            (sub.bounce.take(), sub.original_ptr, sub.payload_len)
                        {
                            copy_from_bounce_buffer(&bounce, orig_ptr, payload_len);
                        }
                    } else {
                        let _ = sub.bounce.take();
                    }
                    Ok(())
                }
            }
        }

        // Helper function to decrement in-flight counts and notify condition variables
        fn decrement_in_flight(
            in_flight_count: &Arc<AtomicU64>,
            in_flight_cvar: &Arc<Condvar>,
            batch_in_flight: &Arc<Mutex<HashMap<u64, BatchTracking>>>,
            batch_id: u64,
        ) {
            let prev = in_flight_count.fetch_sub(1, Ordering::Relaxed);
            if prev == 1 {
                in_flight_cvar.notify_all();
            }
            // Decrement per-batch in-flight count and notify if batch is complete
            if batch_id != 0 {
                let batch_map = lock_unpoisoned(batch_in_flight);
                if let Some((batch_count, batch_cvar)) = batch_map.get(&batch_id) {
                    let prev_batch = batch_count.fetch_sub(1, Ordering::Relaxed);
                    if prev_batch == 1 {
                        batch_cvar.notify_all();
                    }
                }
            }
        }

        // Helper function to build and submit an SQE for a submission
        fn build_and_submit_sqe(
            ring: &IoUringWrapper,
            sub: &IoSubmission,
            user_data: u64,
        ) -> Result<(), DeviceError> {
            let ptr = sub.ptr_addr as *mut u8;

            // Check if this is an io_uring_cmd submission
            if let Some(nvme_data) = &sub.nvme_cmd_data {
                // Prepare NVMe uring command
                let mut nvme_cmd: NvmeUringCmd = unsafe { std::mem::zeroed() };
                nvme_uring_cmd_prep(
                    &mut nvme_cmd,
                    sub.is_write,
                    nvme_data.nsid,
                    sub.offset,
                    sub.len,
                    nvme_data.lba_shift,
                    ptr,
                    nvme_data.dtype,
                    nvme_data.dspec,
                )?;

                // Convert NvmeUringCmd to byte array for UringCmd80
                let cmd_bytes: [u8; 80] = unsafe { std::mem::transmute_copy(&nvme_cmd) };

                // Build UringCmd80 with big SQE entry
                let mut uring_cmd =
                    opcode::UringCmd80::new(Fd(sub.fd), NVME_URING_CMD_IO).cmd(cmd_bytes);

                // Set buf_index if using fixed buffers
                if let Some(idx) = sub.fixed_buffer_idx {
                    uring_cmd = uring_cmd.buf_index(Some(idx));
                }

                let sqe128 = uring_cmd.build().user_data(user_data);

                // Push the big SQE entry (128 bytes)
                match ring {
                    IoUringWrapper::Big(ring) => {
                        let mut ring = lock_unpoisoned(ring);
                        unsafe {
                            ring.submission()
                                .push(&sqe128)
                                .map_err(|_| DeviceError::runtime("submission queue full"))?;
                        }
                    }
                    IoUringWrapper::Standard(_) => {
                        return Err(DeviceError::runtime(
                            "io_uring_cmd requires big entries (kernel 5.19+)",
                        ));
                    }
                }
            } else {
                // Regular read/write operations
                let sqe = if sub.is_write {
                    if let Some(idx) = sub.fixed_buffer_idx {
                        opcode::WriteFixed::new(Fd(sub.fd), ptr as *const u8, sub.len as u32, idx)
                            .offset(sub.offset)
                            .build()
                    } else {
                        opcode::Write::new(Fd(sub.fd), ptr as *const u8, sub.len as u32)
                            .offset(sub.offset)
                            .build()
                    }
                } else if let Some(idx) = sub.fixed_buffer_idx {
                    opcode::ReadFixed::new(Fd(sub.fd), ptr, sub.len as u32, idx)
                        .offset(sub.offset)
                        .build()
                } else {
                    opcode::Read::new(Fd(sub.fd), ptr, sub.len as u32)
                        .offset(sub.offset)
                        .build()
                };
                let sqe = sqe.user_data(user_data);
                // Convert to appropriate entry type based on ring type
                match ring {
                    IoUringWrapper::Big(ring) => {
                        let mut ring = lock_unpoisoned(ring);
                        let sqe128: Entry128 = sqe.into();
                        unsafe {
                            ring.submission()
                                .push(&sqe128)
                                .map_err(|_| DeviceError::runtime("submission queue full"))?;
                        }
                    }
                    IoUringWrapper::Standard(ring) => {
                        let mut ring = lock_unpoisoned(ring);
                        unsafe {
                            ring.submission()
                                .push(&sqe)
                                .map_err(|_| DeviceError::runtime("submission queue full"))?;
                        }
                    }
                }
            }
            Ok(())
        }

        // Worker thread that handles io_uring submissions and completions.
        //
        // Runs a continuous loop that:
        // - Processes completion queue events (CQ) from the kernel
        // - Waits for new I/O requests from Python via the queue
        // - Submits new requests to the kernel (SQ)
        //
        // On shutdown, we must process ALL pending requests to avoid deadlocks:
        // - Requests still in the queue
        // - Requests already submitted to kernel (in_flight)
        // Each waiting Python thread must be woken up with an error.
        //
        // Thread safety: All access to shared state (ring, queue, in_flight)
        // is protected by mutexes. The worker is the only thread that:
        // - Reads from the submission queue
        // - Submits to io_uring
        // - Processes completions
        let worker = thread::Builder::new()
            .name("rust-rawblock-uring".into())
            .spawn(move || {
                let mut in_flight: HashMap<u64, IoSubmission> = HashMap::new();
                let mut pending = VecDeque::with_capacity(ring_size);
                let mut next_user_data: u64 = 1;
                let mut submission_retry = SubmissionRetry::default();
                let mut cancel_requests: HashMap<u64, u64> = HashMap::new();
                let mut cancel_sent: HashSet<u64> = HashSet::new();
                let mut next_cancel_user_data = CANCEL_USER_DATA_TAG | 1;
                // Keep terminal accounting reachable if handling a CQE unwinds.
                let mut current_completion: Option<(u64, u64, Arc<IoCompletion>)> = None;

                let worker_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    #[cfg(test)]
                    {
                        let should_panic = {
                            let mut hook = lock_unpoisoned(&PANIC_WORKER_PATH);
                            if hook.as_deref() == Some(panic_path.as_str()) {
                                *hook = None;
                                true
                            } else {
                                false
                            }
                        };
                        if should_panic {
                            panic!("injected worker panic");
                        }
                    }
                    while !shutdown_clone.load(Ordering::Relaxed) {
                        // This drains all completed I/O operations from the completion queue (CQ).
                        // For each completion:
                        //   - Remove the request from our in_flight tracking HashMap
                        //   - Signal the waiting Python thread via IoCompletion
                        //   - Decrement the in_flight_count atomic
                        //   - Wake up any threads waiting for all I/O to complete
                        {
                            // Process completions for standard ring
                            if let IoUringWrapper::Standard(ring) = &ring_clone {
                                loop {
                                    let completions: Vec<_> = {
                                        let mut ring = lock_unpoisoned(ring);
                                        ring.completion().take(1).collect()
                                    };
                                    let Some(cqe) = completions.into_iter().next() else {
                                        break;
                                    };
                                    let user_data = cqe.user_data();
                                    if user_data & CANCEL_USER_DATA_TAG != 0 {
                                        cancel_requests.remove(&user_data);
                                        continue;
                                    }
                                    if let Some(mut sub) = in_flight.remove(&user_data) {
                                        current_completion = Some((
                                            user_data,
                                            sub.batch_id,
                                            Arc::clone(&sub.completion),
                                        ));
                                        #[cfg(test)]
                                        worker_test_hooks_clone.panic_after_cqe_remove_if_armed();
                                        cancel_sent.remove(&user_data);
                                        cancel_requests.retain(|_, target| *target != user_data);
                                        submission_retry.reset();
                                        let batch_id = sub.batch_id;
                                        let cqe_result = cqe.result();
                                        if cqe_result == -libc::ECANCELED
                                            && lock_unpoisoned(&batch_cancelled_clone)
                                                .contains(&batch_id)
                                        {
                                            sub.completion.set(Err(DeviceError::runtime(
                                                "io_uring batch cancelled",
                                            )));
                                            decrement_in_flight(
                                                &in_flight_count_clone,
                                                &in_flight_cvar_clone,
                                                &batch_in_flight_clone,
                                                batch_id,
                                            );
                                            current_completion = None;
                                            continue;
                                        }

                                        // Handle short I/O with resubmission (only for regular I/O, not io_uring_cmd)
                                        if cqe_result > 0
                                            && (cqe_result as usize) < sub.len
                                            && sub.nvme_cmd_data.is_none()
                                        {
                                            let bytes_transferred = cqe_result as usize;
                                            // Update offset and length for resubmission
                                            sub.offset += bytes_transferred as u64;
                                            sub.len -= bytes_transferred;
                                            // Update buffer pointer for writes and direct reads
                                            if sub.is_write || sub.bounce.is_none() {
                                                sub.ptr_addr += bytes_transferred;
                                            }
                                            // For read with bounce buffer, copy partial data back
                                            if !sub.is_write {
                                                if let (
                                                    Some(bounce),
                                                    Some(orig_ptr),
                                                    Some(payload_len),
                                                ) = (
                                                    sub.bounce.as_ref(),
                                                    sub.original_ptr,
                                                    sub.payload_len,
                                                ) {
                                                    copy_from_bounce_buffer(
                                                        bounce,
                                                        orig_ptr,
                                                        bytes_transferred.min(payload_len),
                                                    );
                                                    sub.original_ptr =
                                                        Some(orig_ptr + bytes_transferred);
                                                    sub.payload_len = Some(
                                                        payload_len
                                                            .saturating_sub(bytes_transferred),
                                                    );
                                                }
                                            }
                                            // Re-insert into in_flight with updated values
                                            // Don't decrement in_flight_count since we're resubmitting
                                            in_flight.insert(user_data, sub.clone());
                                            // Push a new SQE for the remaining data
                                            if ring_clone.submission_len() < ring_size {
                                                match build_and_submit_sqe(
                                                    &ring_clone,
                                                    &sub,
                                                    user_data,
                                                ) {
                                                    Ok(()) => pending.push_back(user_data),
                                                    Err(error) => {
                                                        in_flight.remove(&user_data);
                                                        sub.completion.set(Err(error));
                                                        decrement_in_flight(
                                                            &in_flight_count_clone,
                                                            &in_flight_cvar_clone,
                                                            &batch_in_flight_clone,
                                                            batch_id,
                                                        );
                                                    }
                                                }
                                            } else {
                                                in_flight.remove(&user_data);
                                                let mut queue = lock_unpoisoned(&queue_clone);
                                                queue.push(sub);
                                            }
                                            current_completion = None;
                                            continue;
                                        }

                                        // Handle completion result
                                        let result =
                                            handle_completion_result(&mut sub, cqe_result, false);
                                        sub.completion.set(result);

                                        // Decrement in-flight counts and notify
                                        decrement_in_flight(
                                            &in_flight_count_clone,
                                            &in_flight_cvar_clone,
                                            &batch_in_flight_clone,
                                            batch_id,
                                        );
                                        current_completion = None;
                                    }
                                }
                            } else if let IoUringWrapper::Big(ring) = &ring_clone {
                                loop {
                                    let completions: Vec<_> = {
                                        let mut ring = lock_unpoisoned(ring);
                                        ring.completion().take(1).collect()
                                    };
                                    let Some(cqe) = completions.into_iter().next() else {
                                        break;
                                    };
                                    let user_data = cqe.user_data();
                                    if user_data & CANCEL_USER_DATA_TAG != 0 {
                                        cancel_requests.remove(&user_data);
                                        continue;
                                    }
                                    if let Some(mut sub) = in_flight.remove(&user_data) {
                                        current_completion = Some((
                                            user_data,
                                            sub.batch_id,
                                            Arc::clone(&sub.completion),
                                        ));
                                        #[cfg(test)]
                                        worker_test_hooks_clone.panic_after_cqe_remove_if_armed();
                                        cancel_sent.remove(&user_data);
                                        cancel_requests.retain(|_, target| *target != user_data);
                                        submission_retry.reset();
                                        let batch_id = sub.batch_id;
                                        let cqe_result = cqe.result();
                                        if cqe_result == -libc::ECANCELED
                                            && lock_unpoisoned(&batch_cancelled_clone)
                                                .contains(&batch_id)
                                        {
                                            sub.completion.set(Err(DeviceError::runtime(
                                                "io_uring batch cancelled",
                                            )));
                                            decrement_in_flight(
                                                &in_flight_count_clone,
                                                &in_flight_cvar_clone,
                                                &batch_in_flight_clone,
                                                batch_id,
                                            );
                                            current_completion = None;
                                            continue;
                                        }

                                        // Handle short I/O with resubmission (only for regular I/O, not io_uring_cmd)
                                        if cqe_result > 0
                                            && (cqe_result as usize) < sub.len
                                            && sub.nvme_cmd_data.is_none()
                                        {
                                            let bytes_transferred = cqe_result as usize;
                                            // Update offset and length for resubmission
                                            sub.offset += bytes_transferred as u64;
                                            sub.len -= bytes_transferred;
                                            // Update buffer pointer for writes and direct reads
                                            if sub.is_write || sub.bounce.is_none() {
                                                sub.ptr_addr += bytes_transferred;
                                            }
                                            // For read with bounce buffer, copy partial data back
                                            if !sub.is_write {
                                                if let (
                                                    Some(bounce),
                                                    Some(orig_ptr),
                                                    Some(payload_len),
                                                ) = (
                                                    sub.bounce.as_ref(),
                                                    sub.original_ptr,
                                                    sub.payload_len,
                                                ) {
                                                    copy_from_bounce_buffer(
                                                        bounce,
                                                        orig_ptr,
                                                        bytes_transferred.min(payload_len),
                                                    );
                                                    sub.original_ptr =
                                                        Some(orig_ptr + bytes_transferred);
                                                    sub.payload_len = Some(
                                                        payload_len
                                                            .saturating_sub(bytes_transferred),
                                                    );
                                                }
                                            }
                                            // Re-insert into in_flight with updated values
                                            // Don't decrement in_flight_count since we're resubmitting
                                            in_flight.insert(user_data, sub.clone());
                                            // Push a new SQE for the remaining data
                                            if ring_clone.submission_len() < ring_size {
                                                match build_and_submit_sqe(
                                                    &ring_clone,
                                                    &sub,
                                                    user_data,
                                                ) {
                                                    Ok(()) => pending.push_back(user_data),
                                                    Err(error) => {
                                                        in_flight.remove(&user_data);
                                                        sub.completion.set(Err(error));
                                                        decrement_in_flight(
                                                            &in_flight_count_clone,
                                                            &in_flight_cvar_clone,
                                                            &batch_in_flight_clone,
                                                            batch_id,
                                                        );
                                                    }
                                                }
                                            } else {
                                                in_flight.remove(&user_data);
                                                let mut queue = lock_unpoisoned(&queue_clone);
                                                queue.push(sub);
                                            }
                                            current_completion = None;
                                            continue;
                                        }

                                        // Handle completion result
                                        let result =
                                            handle_completion_result(&mut sub, cqe_result, false);
                                        sub.completion.set(result);

                                        // Decrement in-flight counts and notify
                                        decrement_in_flight(
                                            &in_flight_count_clone,
                                            &in_flight_cvar_clone,
                                            &batch_in_flight_clone,
                                            batch_id,
                                        );
                                        current_completion = None;
                                    }
                                }
                            }
                            ring_clone.submission_sync();
                        }

                        // Ask the kernel to cancel submitted SQEs of cancelled batches.
                        let cancelled_batches: Vec<u64> = batch_cancelled_clone
                            .lock()
                            .unwrap()
                            .iter()
                            .copied()
                            .collect();
                        for (target, sub) in in_flight.iter() {
                            if !cancelled_batches.contains(&sub.batch_id)
                                || !cancel_sent.insert(*target)
                            {
                                continue;
                            }
                            let cqe_ud = next_cancel_user_data;
                            next_cancel_user_data = next_cancel_user_data.wrapping_add(1);
                            let sqe = io_uring::opcode::AsyncCancel::new(*target)
                                .build()
                                .user_data(cqe_ud);
                            let pushed = match &ring_clone {
                                IoUringWrapper::Standard(ring) => unsafe {
                                    lock_unpoisoned(ring).submission().push(&sqe).is_ok()
                                },
                                IoUringWrapper::Big(ring) => {
                                    let sqe128: io_uring::squeue::Entry128 = sqe.into();
                                    unsafe {
                                        lock_unpoisoned(ring).submission().push(&sqe128).is_ok()
                                    }
                                }
                            };
                            if pushed {
                                cancel_requests.insert(cqe_ud, *target);
                                pending.push_back(cqe_ud);
                            } else {
                                cancel_sent.remove(target);
                            }
                        }

                        if let Some(delay) = submission_retry.remaining_delay(Instant::now()) {
                            let _ = ring_clone.reap_without_submitting();
                            batch_ready_clone.wait(Some(delay));
                            continue;
                        }

                        // Block on epoll only if there's truly nothing pending. The empty +
                        // shutdown checks short-circuit so we don't sleep when a producer or
                        // do_close() already left work for us. Race-free against a late
                        // signal_producer(): eventfd is a counter, so a wake-up between the
                        // check and wait() is buffered, not lost.
                        if pending.is_empty() && !in_flight.is_empty() {
                            let _ = ring_clone.submit();
                        }
                        if !shutdown_clone.load(Ordering::Relaxed)
                            && pending.is_empty()
                            && lock_unpoisoned(&queue_clone).is_empty()
                        {
                            batch_ready_clone.wait(None);
                        }

                        let mut q = lock_unpoisoned(&queue_clone);
                        if !q.is_empty() {
                            // Take all pending requests from our queue and submit them to io_uring.
                            //
                            // - Remove all pending requests from queue
                            // - Check how much space is available in the ring (max 256 entries)
                            // - If batch is larger than available space, put excess back in queue
                            // - Increment in_flight_count for each request we're about to submit
                            // - Build SQE (Submission Queue Entry) for each request
                            // - Push SQEs to the ring
                            // - Call submit() to send them to the kernel
                            //
                            // Fixed Buffer Support:
                            // - If the buffer was pre-registered with register_fixed_buffers(),
                            //   we use ReadFixed/WriteFixed for true zero-copy I/O
                            // - Otherwise we use regular Read/Write with user-space pointers
                            let batch: Vec<IoSubmission> = std::mem::take(&mut *q);
                            let batch_len = batch.len();

                            // Submitted SQEs disappear from the SQ before completing.
                            // Keep their CQ capacity reserved until they are reaped.
                            ring_clone.submission_sync();
                            let available = submission_capacity(
                                ring_size,
                                in_flight.len(),
                                ring_clone.submission_len(),
                            );
                            let to_submit_count = std::cmp::min(available, batch_len);

                            if to_submit_count < batch_len {
                                let remaining: Vec<_> = batch[to_submit_count..].to_vec();
                                if !remaining.is_empty() {
                                    q.extend(remaining);
                                }
                            }

                            drop(q);

                            for sub in batch.iter().take(to_submit_count) {
                                if batch_cancelled_clone
                                    .lock()
                                    .unwrap()
                                    .contains(&sub.batch_id)
                                {
                                    sub.completion
                                        .set(Err(DeviceError::runtime("io_uring batch cancelled")));
                                    decrement_in_flight(
                                        &in_flight_count_clone,
                                        &in_flight_cvar_clone,
                                        &batch_in_flight_clone,
                                        sub.batch_id,
                                    );
                                    continue;
                                }
                                let user_data = next_user_data;
                                next_user_data = next_user_data.wrapping_add(1);
                                match build_and_submit_sqe(&ring_clone, sub, user_data) {
                                    Ok(()) => {
                                        pending.push_back(user_data);
                                        in_flight.insert(user_data, sub.clone());
                                    }
                                    Err(error) => {
                                        sub.completion.set(Err(error));
                                        decrement_in_flight(
                                            &in_flight_count_clone,
                                            &in_flight_cvar_clone,
                                            &batch_in_flight_clone,
                                            sub.batch_id,
                                        );
                                    }
                                }
                            }
                        } else {
                            drop(q);
                        }
                        if !pending.is_empty() {
                            let result = submit_pending(&ring_clone, &mut pending);
                            if let Err(error) =
                                submission_retry.record_result(result, Instant::now())
                            {
                                fail_submissions(
                                    &queue_clone,
                                    &shutdown_clone,
                                    &worker_error_clone,
                                    error,
                                );
                            }
                        }
                        #[cfg(test)]
                        if pending.is_empty() && !in_flight.is_empty() {
                            worker_test_hooks_clone.pause_after_submit_if_armed();
                        }
                    }
                }));
                if worker_result.is_err() {
                    if let Some((user_data, batch_id, completion)) = current_completion.take() {
                        in_flight.remove(&user_data);
                        pending.retain(|pending_user_data| *pending_user_data != user_data);
                        cancel_sent.remove(&user_data);
                        cancel_requests.retain(|_, target| *target != user_data);
                        completion.set(Err(DeviceError::runtime("io_uring worker panicked")));
                        decrement_in_flight(
                            &in_flight_count_clone,
                            &in_flight_cvar_clone,
                            &batch_in_flight_clone,
                            batch_id,
                        );
                    }
                    *lock_unpoisoned(&worker_error_clone) =
                        Some("io_uring worker panicked".to_string());
                    shutdown_clone.store(true, Ordering::Relaxed);
                }

                // SHUTDOWN: Wake up all waiting Python threads
                // Drain the queue and wake up all waiting threads with error
                {
                    let mut q = lock_unpoisoned(&queue_clone);
                    while let Some(mut sub) = q.pop() {
                        let batch_id = sub.batch_id;
                        let _ = sub.bounce.take();
                        sub.completion
                            .set(Err(DeviceError::runtime("io_uring worker shutting down")));
                        decrement_in_flight(
                            &in_flight_count_clone,
                            &in_flight_cvar_clone,
                            &batch_in_flight_clone,
                            batch_id,
                        );
                    }
                }

                for user_data in pending.drain(..) {
                    if let Some(mut sub) = in_flight.remove(&user_data) {
                        cancel_sent.remove(&user_data);
                        cancel_requests.retain(|_, target| *target != user_data);
                        let batch_id = sub.batch_id;
                        let _ = sub.bounce.take();
                        sub.completion.set(Err(DeviceError::runtime(
                            "io_uring worker stopped before submission",
                        )));
                        decrement_in_flight(
                            &in_flight_count_clone,
                            &in_flight_cvar_clone,
                            &batch_in_flight_clone,
                            batch_id,
                        );
                    }
                }
                if !in_flight.is_empty() {
                    let _ = ring_clone.cancel_submitted();
                }
                while !in_flight.is_empty() {
                    let _ = ring_clone.reap_without_submitting();
                    // Process completions for standard ring
                    if let IoUringWrapper::Standard(ring) = &ring_clone {
                        loop {
                            let completions: Vec<_> = {
                                let mut ring = lock_unpoisoned(ring);
                                ring.completion().take(1).collect()
                            };
                            let Some(cqe) = completions.into_iter().next() else {
                                break;
                            };
                            let user_data = cqe.user_data();
                            if user_data & CANCEL_USER_DATA_TAG != 0 {
                                cancel_requests.remove(&user_data);
                                continue;
                            }
                            if let Some(mut sub) = in_flight.remove(&user_data) {
                                cancel_sent.remove(&user_data);
                                cancel_requests.retain(|_, target| *target != user_data);
                                let batch_id = sub.batch_id;
                                if lock_unpoisoned(&batch_cancelled_clone).contains(&batch_id) {
                                    sub.completion
                                        .set(Err(DeviceError::runtime("io_uring batch cancelled")));
                                    decrement_in_flight(
                                        &in_flight_count_clone,
                                        &in_flight_cvar_clone,
                                        &batch_in_flight_clone,
                                        batch_id,
                                    );
                                    continue;
                                }
                                let result = handle_completion_result(&mut sub, cqe.result(), true);
                                sub.completion.set(result);
                                decrement_in_flight(
                                    &in_flight_count_clone,
                                    &in_flight_cvar_clone,
                                    &batch_in_flight_clone,
                                    batch_id,
                                );
                            }
                        }
                    } else if let IoUringWrapper::Big(ring) = &ring_clone {
                        loop {
                            let completions: Vec<_> = {
                                let mut ring = lock_unpoisoned(ring);
                                ring.completion().take(1).collect()
                            };
                            let Some(cqe) = completions.into_iter().next() else {
                                break;
                            };
                            let user_data = cqe.user_data();
                            if user_data & CANCEL_USER_DATA_TAG != 0 {
                                cancel_requests.remove(&user_data);
                                continue;
                            }
                            if let Some(mut sub) = in_flight.remove(&user_data) {
                                cancel_sent.remove(&user_data);
                                cancel_requests.retain(|_, target| *target != user_data);
                                let batch_id = sub.batch_id;
                                if lock_unpoisoned(&batch_cancelled_clone).contains(&batch_id) {
                                    sub.completion
                                        .set(Err(DeviceError::runtime("io_uring batch cancelled")));
                                    decrement_in_flight(
                                        &in_flight_count_clone,
                                        &in_flight_cvar_clone,
                                        &batch_in_flight_clone,
                                        batch_id,
                                    );
                                    continue;
                                }
                                let result = handle_completion_result(&mut sub, cqe.result(), true);
                                sub.completion.set(result);
                                decrement_in_flight(
                                    &in_flight_count_clone,
                                    &in_flight_cvar_clone,
                                    &batch_in_flight_clone,
                                    batch_id,
                                );
                            }
                        }
                    }
                    if !in_flight.is_empty() {
                        thread::sleep(Duration::from_millis(1));
                    }
                }

                // Final notification in case any thread is waiting on in_flight_count
                in_flight_cvar_clone.notify_all();
            })
            .expect("spawn rust-rawblock-uring worker");
        Ok(Self {
            ring: Some(ring),
            queue,
            worker: Some(worker),
            shutdown,
            worker_error,
            batch_ready: Some(batch_ready),
            in_flight_count,
            in_flight_cvar,
            batch_in_flight,
            batch_cancelled,
            batched_buffer_objs,
            batched_completions,
            next_batch_id,
            fixed_buffer_regions: Arc::new(Mutex::new(Vec::new())),
            fixed_buffers_registered: Arc::new(AtomicBool::new(false)),
            #[cfg(test)]
            test_hooks,
        })
    }
}

#[cfg(test)]
impl UringEngine {
    pub(crate) fn test_stub(worker: Option<thread::JoinHandle<()>>, in_flight: u64) -> Self {
        Self {
            ring: None,
            queue: Arc::new(Mutex::new(Vec::new())),
            worker,
            shutdown: Arc::new(AtomicBool::new(false)),
            worker_error: Arc::new(Mutex::new(None)),
            batch_ready: None,
            in_flight_count: Arc::new(AtomicU64::new(in_flight)),
            in_flight_cvar: Arc::new(Condvar::new()),
            batch_in_flight: Arc::new(Mutex::new(HashMap::new())),
            batch_cancelled: Arc::new(Mutex::new(HashSet::new())),
            batched_buffer_objs: Arc::new(Mutex::new(HashMap::new())),
            batched_completions: Arc::new(Mutex::new(HashMap::new())),
            next_batch_id: Arc::new(AtomicU64::new(1)),
            fixed_buffer_regions: Arc::new(Mutex::new(Vec::new())),
            fixed_buffers_registered: Arc::new(AtomicBool::new(false)),
            test_hooks: Arc::new(WorkerTestHooks::default()),
        }
    }
}
