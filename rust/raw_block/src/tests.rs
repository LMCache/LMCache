// SPDX-License-Identifier: Apache-2.0

use super::{
    build_fixed_buffer_regions, check_nvme_ioctl_result, fail_submissions, placement_id_to_u16,
    prepare_iouring_write_buffer, record_submission_result, resolve_fixed_buffer_idx,
    submission_capacity, FixedBufferRegion, RawBlockDevice, SubmissionRetry, UringNotify,
    MAX_FIXED_BUFFER_REGION_SIZE, SUBMISSION_RETRY_INITIAL_DELAY, SUBMISSION_RETRY_MAX_DELAY,
    SUBMISSION_STALL_TIMEOUT,
};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::collections::VecDeque;
use std::ffi::CString;
use std::io;
use std::os::unix::io::RawFd;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

enum ShutdownMethod {
    Close,
    Drop,
}

#[test]
fn submitted_requests_reserve_completion_capacity() {
    // SQ consumption must not admit a second ring-sized outstanding batch.
    assert_eq!(submission_capacity(4, 4, 0), 0);
    assert_eq!(submission_capacity(4, 3, 0), 1);
    assert_eq!(submission_capacity(4, 1, 3), 1);
    assert_eq!(submission_capacity(4, 0, 0), 4);
    assert_eq!(submission_capacity(4, 5, 0), 0);
    assert_eq!(submission_capacity(4, 0, 5), 0);
}

#[test]
fn repeated_submission_and_reaping_stays_within_ring_depth() {
    for depth in [1, 2, 4, 64, 256] {
        let mut outstanding = 0;
        let mut remaining = depth * 16;
        while remaining > 0 {
            let admitted = submission_capacity(depth, outstanding, 0).min(remaining);
            outstanding += admitted;
            remaining -= admitted;
            assert!(outstanding <= depth);
            outstanding = outstanding.saturating_sub(1);
        }
    }
}

enum ShutdownWait {
    Drain,
    Join,
}

fn assert_shutdown_releases_gil(method: ShutdownMethod, wait: ShutdownWait) {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let mut device = RawBlockDevice::new_internal(
            "/dev/null".to_string(),
            true,
            false,
            4096,
            false,
            false,
            Some("posix".to_string()),
            1,
        )
        .unwrap();
        device.use_iouring = true;
        device.queue = Some(Arc::default());
        device.shutdown = Some(Arc::new(AtomicBool::new(false)));
        device.in_flight_count.store(
            match wait {
                ShutdownWait::Drain => 1,
                ShutdownWait::Join => 0,
            },
            Ordering::Relaxed,
        );

        let in_flight_count = Arc::clone(&device.in_flight_count);
        let in_flight_cvar = Arc::clone(&device.in_flight_cvar);
        let python_progress = Arc::new(AtomicBool::new(false));
        let worker_progress = Arc::clone(&python_progress);
        let (progress_sender, progress_receiver) = mpsc::channel();
        device.worker = Some(thread::spawn(move || {
            let progressed = progress_receiver
                .recv_timeout(Duration::from_secs(5))
                .is_ok();
            worker_progress.store(progressed, Ordering::Relaxed);
            in_flight_count.store(0, Ordering::Relaxed);
            in_flight_cvar.notify_all();
        }));

        let device = Bound::new(py, device).unwrap();
        let python_thread = thread::spawn(move || {
            Python::with_gil(|_| {
                let _ = progress_sender.send(());
            });
        });

        let progressed_before_shutdown_returned = match method {
            ShutdownMethod::Close => {
                device.call_method0("close").unwrap();
                let progressed = python_progress.load(Ordering::Relaxed);
                device.call_method0("close").unwrap();
                drop(device);
                progressed
            }
            ShutdownMethod::Drop => {
                drop(device);
                python_progress.load(Ordering::Relaxed)
            }
        };
        py.allow_threads(|| python_thread.join()).unwrap();
        assert!(
            progressed_before_shutdown_returned,
            "another Python thread could not acquire the GIL during shutdown"
        );
    });
}

#[test]
fn check_nvme_ioctl_result_accepts_success() {
    assert!(check_nvme_ioctl_result(0, "NVMe ioctl failed").is_ok());
}

#[test]
fn check_nvme_ioctl_result_rejects_nvme_status() {
    assert!(check_nvme_ioctl_result(1, "NVMe ioctl failed").is_err());
}

#[test]
fn placement_id_to_u16_accepts_valid_bounds() {
    assert_eq!(placement_id_to_u16(1).unwrap(), 1);
    assert_eq!(placement_id_to_u16(65535).unwrap(), 65535);
}

#[test]
fn placement_id_to_u16_rejects_reserved_and_out_of_range_values() {
    assert!(placement_id_to_u16(0).is_err());
    assert!(placement_id_to_u16(-1).is_err());
    assert!(placement_id_to_u16(65536).is_err());
}

#[test]
fn prepare_iouring_write_buffer_keeps_fixed_buffer_for_zero_tail() {
    let mut buf = vec![0u8; 4096];
    buf[..4].copy_from_slice(b"data");
    let ptr = buf.as_ptr() as usize;

    let prepared = prepare_iouring_write_buffer(ptr, 4096, 4, 4096, false, 4096, Some(3)).unwrap();

    assert_eq!(prepared.ptr_addr, ptr);
    assert!(prepared.bounce.is_none());
    assert_eq!(prepared.fixed_buffer_idx, Some(3));
}

#[test]
fn close_releases_gil_while_draining() {
    assert_shutdown_releases_gil(ShutdownMethod::Close, ShutdownWait::Drain);
}

#[test]
fn close_releases_gil_while_joining_worker() {
    assert_shutdown_releases_gil(ShutdownMethod::Close, ShutdownWait::Join);
}

#[test]
fn drop_releases_gil_while_draining() {
    assert_shutdown_releases_gil(ShutdownMethod::Drop, ShutdownWait::Drain);
}

#[test]
fn drop_releases_gil_while_joining_worker() {
    assert_shutdown_releases_gil(ShutdownMethod::Drop, ShutdownWait::Join);
}

#[test]
fn recoverable_submission_errors_preserve_pending_until_retry_succeeds() {
    for error_code in [libc::EAGAIN, libc::EINTR, libc::EBUSY] {
        let mut pending = VecDeque::from([10, 11, 12]);
        let mut retry = SubmissionRetry::default();
        let now = Instant::now();
        let result =
            record_submission_result(&mut pending, Err(io::Error::from_raw_os_error(error_code)));
        retry.record_result(result, now).unwrap();
        assert_eq!(pending, VecDeque::from([10, 11, 12]));
        assert_eq!(
            retry.remaining_delay(now),
            Some(SUBMISSION_RETRY_INITIAL_DELAY)
        );

        let result = record_submission_result(&mut pending, Ok(1));
        retry
            .record_result(result, now + SUBMISSION_RETRY_INITIAL_DELAY)
            .unwrap();
        assert_eq!(pending, VecDeque::from([11, 12]));
        assert!(retry.remaining_delay(now).is_none());

        let result = record_submission_result(&mut pending, Ok(2));
        retry
            .record_result(result, now + SUBMISSION_RETRY_INITIAL_DELAY)
            .unwrap();
        assert!(pending.is_empty());
    }
}

#[test]
fn submission_retry_uses_capped_exponential_backoff() {
    let mut retry = SubmissionRetry::default();
    let mut now = Instant::now();
    for delay_ms in [1, 2, 4, 8, 16, 32, 64, 100, 100] {
        retry
            .record_result(Err(io::Error::from_raw_os_error(libc::EBUSY)), now)
            .unwrap();
        let delay = Duration::from_millis(delay_ms);
        assert_eq!(retry.remaining_delay(now), Some(delay));
        assert!(delay <= SUBMISSION_RETRY_MAX_DELAY);
        assert_eq!(retry.remaining_delay(now + delay / 2), Some(delay / 2));
        now += delay;
        assert!(retry.remaining_delay(now).is_none());
    }
}

#[test]
fn sustained_recoverable_submission_errors_become_terminal() {
    for error_code in [libc::EAGAIN, libc::EINTR, libc::EBUSY] {
        let mut retry = SubmissionRetry::default();
        let now = Instant::now();
        retry
            .record_result(Err(io::Error::from_raw_os_error(error_code)), now)
            .unwrap();
        let error = retry
            .record_result(
                Err(io::Error::from_raw_os_error(error_code)),
                now + SUBMISSION_STALL_TIMEOUT,
            )
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        assert!(error
            .to_string()
            .contains(&format!("os error {error_code}")));
    }
}

#[test]
fn zero_progress_submission_retries_are_bounded() {
    let mut retry = SubmissionRetry::default();
    let now = Instant::now();
    retry.record_result(Ok(0), now).unwrap();
    assert_eq!(
        retry.remaining_delay(now),
        Some(SUBMISSION_RETRY_INITIAL_DELAY)
    );
    let error = retry
        .record_result(Ok(0), now + SUBMISSION_STALL_TIMEOUT)
        .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::TimedOut);
    assert!(error.to_string().contains("accepted no requests"));
}

#[test]
fn completion_progress_resets_the_retry_delay_and_failure_budget() {
    let mut retry = SubmissionRetry::default();
    let now = Instant::now();
    retry
        .record_result(Err(io::Error::from_raw_os_error(libc::EBUSY)), now)
        .unwrap();
    retry.reset();
    assert!(retry.remaining_delay(now).is_none());
    let resumed = now + SUBMISSION_STALL_TIMEOUT;
    retry
        .record_result(Err(io::Error::from_raw_os_error(libc::EBUSY)), resumed)
        .unwrap();
    assert_eq!(
        retry.remaining_delay(resumed),
        Some(SUBMISSION_RETRY_INITIAL_DELAY)
    );
}

#[test]
fn permanent_submission_errors_are_not_retried() {
    for error_code in [libc::EBADF, libc::EINVAL, libc::EIO] {
        let mut retry = SubmissionRetry::default();
        let now = Instant::now();
        let error = retry
            .record_result(Err(io::Error::from_raw_os_error(error_code)), now)
            .unwrap_err();
        assert_eq!(error.raw_os_error(), Some(error_code));
        assert!(retry.remaining_delay(now).is_none());
    }
}

#[test]
fn retry_wait_times_out_without_an_event() {
    let notify = Arc::new(UringNotify::new().unwrap());
    let waiting_notify = Arc::clone(&notify);
    let (finished_sender, finished_receiver) = mpsc::channel();
    let worker = thread::spawn(move || {
        waiting_notify.wait(Some(Duration::from_millis(1)));
        finished_sender.send(()).unwrap();
    });
    let returned = finished_receiver
        .recv_timeout(Duration::from_secs(2))
        .is_ok();
    if !returned {
        notify.signal_producer();
    }
    worker.join().unwrap();
    assert!(returned);
}

#[test]
fn retry_wait_can_be_interrupted_by_shutdown_notification() {
    let notify = Arc::new(UringNotify::new().unwrap());
    let waiting_notify = Arc::clone(&notify);
    let (finished_sender, finished_receiver) = mpsc::channel();
    let worker = thread::spawn(move || {
        waiting_notify.wait(Some(Duration::from_secs(3)));
        finished_sender.send(()).unwrap();
    });
    notify.signal_producer();
    let returned = finished_receiver
        .recv_timeout(Duration::from_secs(2))
        .is_ok();
    worker.join().unwrap();
    assert!(returned);
}

#[test]
fn terminal_worker_failure_is_visible_to_python_before_cleanup() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let mut device = RawBlockDevice::new_internal(
            "/dev/null".to_string(),
            true,
            false,
            4096,
            false,
            false,
            Some("posix".to_string()),
            1,
        )
        .unwrap();
        assert!(device.worker_error().is_none());
        let queue = Arc::new(Mutex::new(VecDeque::new()));
        let shutdown = Arc::new(AtomicBool::new(false));
        fail_submissions(
            &queue,
            &shutdown,
            &device.worker_error,
            io::Error::from_raw_os_error(libc::EIO),
        );
        device.use_iouring = true;
        device.queue = Some(queue);
        device.shutdown = Some(shutdown);
        let device = Bound::new(py, device).unwrap();
        let error = device
            .call_method0("worker_error")
            .unwrap()
            .extract::<String>()
            .unwrap();
        assert!(error.contains("io_uring worker submission failed"));
        assert!(error.contains(&format!("os error {}", libc::EIO)));
        for method in ["batched_write", "batched_read"] {
            let error = device
                .call_method1(
                    method,
                    (Vec::<u64>::new(), Vec::<u64>::new(), Vec::<usize>::new()),
                )
                .unwrap_err();
            assert!(error.to_string().contains("io_uring worker stopped"));
        }
        device.call_method0("close").unwrap();
        assert_eq!(
            device
                .call_method0("worker_error")
                .unwrap()
                .extract::<String>()
                .unwrap(),
            error,
        );
    });
}

#[test]
fn normal_shutdown_does_not_report_a_terminal_worker_error() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let device = RawBlockDevice::new_internal(
            "/dev/null".to_string(),
            true,
            false,
            4096,
            false,
            false,
            Some("posix".to_string()),
            1,
        )
        .unwrap();
        let device = Bound::new(py, device).unwrap();
        assert!(device.call_method0("worker_error").unwrap().is_none());
        device.call_method0("close").unwrap();
        assert!(device.call_method0("worker_error").unwrap().is_none());
    });
}

#[test]
fn resolve_fixed_buffer_idx_accepts_complete_subranges() {
    let regions = [FixedBufferRegion {
        start: 100,
        end: 200,
        index: 7,
    }];

    assert_eq!(resolve_fixed_buffer_idx(&regions, 100, 100), Some(7));
    assert_eq!(resolve_fixed_buffer_idx(&regions, 125, 50), Some(7));
    assert_eq!(resolve_fixed_buffer_idx(&regions, 199, 1), Some(7));
}

#[test]
fn resolve_fixed_buffer_idx_rejects_uncovered_and_invalid_ranges() {
    let regions = [FixedBufferRegion {
        start: 100,
        end: 200,
        index: 7,
    }];

    assert_eq!(resolve_fixed_buffer_idx(&regions, 99, 1), None);
    assert_eq!(resolve_fixed_buffer_idx(&regions, 200, 1), None);
    assert_eq!(resolve_fixed_buffer_idx(&regions, 150, 51), None);
    assert_eq!(resolve_fixed_buffer_idx(&regions, 150, 0), None);
    assert_eq!(resolve_fixed_buffer_idx(&regions, usize::MAX, 2), None);
}

#[test]
fn resolve_fixed_buffer_idx_rejects_cross_region_requests() {
    let regions = [
        FixedBufferRegion {
            start: 100,
            end: 200,
            index: 3,
        },
        FixedBufferRegion {
            start: 200,
            end: 300,
            index: 9,
        },
    ];

    assert_eq!(resolve_fixed_buffer_idx(&regions, 199, 2), None);
    assert_eq!(resolve_fixed_buffer_idx(&regions, 200, 1), Some(9));
}

#[test]
fn resolve_fixed_buffer_idx_preserves_original_index_after_sort() {
    let mut regions = vec![
        FixedBufferRegion {
            start: 200,
            end: 300,
            index: 0,
        },
        FixedBufferRegion {
            start: 100,
            end: 200,
            index: 1,
        },
    ];
    regions.sort_unstable_by_key(|region| region.start);

    assert_eq!(resolve_fixed_buffer_idx(&regions, 100, 1), Some(1));
    assert_eq!(resolve_fixed_buffer_idx(&regions, 200, 1), Some(0));
}

#[test]
fn build_fixed_buffer_regions_accepts_adjacent_unsorted_regions() {
    let regions = build_fixed_buffer_regions(&[200, 100], &[100, 100]).unwrap();

    assert_eq!(regions.len(), 2);
    assert_eq!(regions[0].start, 100);
    assert_eq!(regions[0].end, 200);
    assert_eq!(regions[0].index, 1);
    assert_eq!(regions[1].start, 200);
    assert_eq!(regions[1].end, 300);
    assert_eq!(regions[1].index, 0);
}

#[test]
fn build_fixed_buffer_regions_rejects_invalid_inputs() {
    assert!(build_fixed_buffer_regions(&[100], &[]).is_err());
    assert!(build_fixed_buffer_regions(&[], &[]).is_err());
    assert!(build_fixed_buffer_regions(&[0], &[1]).is_err());
    assert!(build_fixed_buffer_regions(&[100], &[0]).is_err());
    assert!(build_fixed_buffer_regions(&[100], &[MAX_FIXED_BUFFER_REGION_SIZE + 1]).is_err());
    assert!(build_fixed_buffer_regions(&[usize::MAX], &[2]).is_err());
    assert!(build_fixed_buffer_regions(&[100, 150], &[100, 100]).is_err());

    let too_many = usize::from(u16::MAX) + 2;
    assert!(build_fixed_buffer_regions(&vec![1; too_many], &vec![1; too_many]).is_err());
}

fn temp_path(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "lmcache-rawblock-{tag}-{}-{nanos}",
        std::process::id()
    ))
}

fn open_temp(path: &PathBuf) -> RawFd {
    let cpath = CString::new(path.to_str().unwrap()).unwrap();
    let fd = unsafe {
        libc::open(
            cpath.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_TRUNC,
            0o600,
        )
    };
    assert!(fd >= 0, "open failed: {}", io::Error::last_os_error());
    fd
}

#[test]
fn device_error_mapping_preserves_exception_type_and_errno() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let err = super::device_error_to_pyerr(super::DeviceError::Io {
            errno: 5,
            message: "pwrite failed".into(),
        });
        assert!(err.is_instance_of::<PyOSError>(py));
        let args: (i32, String) = err.value(py).getattr("args").unwrap().extract().unwrap();
        assert_eq!(args, (5, "pwrite failed".to_string()));

        let runtime =
            super::device_error_to_pyerr(super::DeviceError::Runtime("unexpected EOF".into()));
        assert!(runtime.is_instance_of::<PyRuntimeError>(py));

        let value = super::device_error_to_pyerr(super::DeviceError::Value("bad input".into()));
        assert!(value.is_instance_of::<PyValueError>(py));
    });
}

#[test]
fn fd_guard_close_is_idempotent_and_disarm_transfers_ownership() {
    let path = temp_path("guard");
    let fd = open_temp(&path);
    let mut guard = crate::posix::FdGuard::new(fd);
    guard.close().unwrap();
    assert_eq!(guard.fd(), -1);
    guard.close().unwrap();
    drop(guard);

    let fd = open_temp(&path);
    let guard = crate::posix::FdGuard::new(fd);
    let raw = guard.disarm();
    assert!(unsafe { libc::fcntl(raw, libc::F_GETFD) } >= 0);
    unsafe {
        libc::close(raw);
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn device_read_past_eof_is_a_runtime_error() {
    let path = temp_path("eof");
    let fd = open_temp(&path);
    let mut device = crate::device::Device::new(fd, 4);
    let payload = b"abcd";
    unsafe {
        device.write(0, payload.as_ptr(), payload.len()).unwrap();
        let mut buffer = [0u8; 8];
        let err = device
            .read(0, buffer.as_mut_ptr(), buffer.len())
            .unwrap_err();
        assert_eq!(
            err,
            crate::error::DeviceError::Runtime("unexpected EOF".into())
        );
        device.close().unwrap();
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn device_round_trip_covers_multiple_offsets_and_lengths() {
    let path = temp_path("roundtrip");
    let fd = open_temp(&path);
    let mut device = crate::device::Device::new(fd, 9);
    let chunks: [&[u8]; 3] = [b"abc", b"defg", b"hi"];
    let offsets = [0u64, 3, 7];
    unsafe {
        for (chunk, offset) in chunks.iter().zip(offsets) {
            device.write(offset, chunk.as_ptr(), chunk.len()).unwrap();
        }
        let mut out = [0u8; 9];
        device.read(0, out.as_mut_ptr(), out.len()).unwrap();
        assert_eq!(&out, b"abcdefghi");
        device.close().unwrap();
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn fd_size_bytes_uses_fstat_fallback_for_regular_file() {
    let path = temp_path("size");
    let fd = open_temp(&path);
    let payload = vec![7u8; 123];
    unsafe {
        assert_eq!(
            libc::write(fd, payload.as_ptr() as *const libc::c_void, payload.len()),
            payload.len() as isize
        );
    }
    assert_eq!(
        crate::posix::fd_size_bytes(fd).unwrap(),
        payload.len() as u64
    );
    unsafe {
        libc::close(fd);
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn sync_retry_policy_only_retries_eintr() {
    assert!(crate::posix::retryable_sync_errno(libc::EINTR));
    assert!(!crate::posix::retryable_sync_errno(libc::EIO));
    assert!(!crate::posix::retryable_sync_errno(libc::EAGAIN));
}

#[test]
fn device_core_types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<crate::device::Device>();
    assert_send_sync::<crate::error::DeviceError>();
}

#[test]
fn device_read_after_close_reports_ebadf() {
    let path = temp_path("closed");
    let fd = open_temp(&path);
    let mut device = crate::device::Device::new(fd, 4);
    device.close().unwrap();
    let mut buffer = [0u8; 4];
    let err = unsafe { device.read(0, buffer.as_mut_ptr(), buffer.len()) }.unwrap_err();
    assert_eq!(
        err,
        crate::error::DeviceError::Io {
            errno: libc::EBADF,
            message: "pread failed".into(),
        }
    );
    let _ = std::fs::remove_file(path);
}

#[test]
fn device_rejects_offset_above_i64_max() {
    let path = temp_path("offset");
    let fd = open_temp(&path);
    let mut device = crate::device::Device::new(fd, 4);
    let mut buffer = [0u8; 4];
    let err = unsafe { device.read(1u64 << 63, buffer.as_mut_ptr(), buffer.len()) }.unwrap_err();
    assert_eq!(
        err,
        crate::error::DeviceError::Io {
            errno: libc::EINVAL,
            message: "pread failed".into(),
        }
    );
    device.close().unwrap();
    let _ = std::fs::remove_file(path);
}

fn thread_cpu_time(handle: &thread::JoinHandle<()>) -> Duration {
    use std::os::unix::thread::JoinHandleExt;

    let mut clock_id: libc::clockid_t = 0;
    let rc = unsafe { libc::pthread_getcpuclockid(handle.as_pthread_t(), &mut clock_id) };
    assert_eq!(rc, 0, "pthread_getcpuclockid failed: rc={rc}");

    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    assert_eq!(unsafe { libc::clock_gettime(clock_id, &mut ts) }, 0);
    Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
}

struct PipeGuard {
    rfd: RawFd,
    wfd: RawFd,
}

impl PipeGuard {
    fn new() -> Self {
        let mut fds = [0 as RawFd; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        Self {
            rfd: fds[0],
            wfd: fds[1],
        }
    }
}

impl Drop for PipeGuard {
    fn drop(&mut self) {
        unsafe {
            libc::close(self.rfd);
            libc::close(self.wfd);
        }
    }
}

fn wait_until_queue_len(
    queue: &Mutex<VecDeque<super::IoSubmission>>,
    expected: usize,
    timeout: Duration,
) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if queue.lock().unwrap().len() == expected {
            return;
        }
        thread::sleep(Duration::from_millis(1));
    }
    panic!(
        "timed out waiting for queue len to reach {expected} (actual={})",
        queue.lock().unwrap().len()
    );
}

#[test]
fn worker_sleeps_when_ring_is_full_with_queued_backlog() {
    pyo3::prepare_freethreaded_python();
    let path = temp_path("backpressure_sleep");
    let fd = open_temp(&path);
    unsafe {
        libc::close(fd);
    }

    // Declare pipe and buffers before `device` so on unwind `device` drops
    // (draining and joining the worker) before backing memory is freed.
    let pipe = PipeGuard::new();
    let ring_depth = 4usize;
    let backlog = 64usize;
    let total_ops = ring_depth + backlog;
    let mut bufs = vec![0u8; total_ops];

    let mut device = RawBlockDevice::new_internal(
        path.to_string_lossy().into_owned(),
        true,
        false,
        4096,
        true,
        false,
        Some("io_uring".to_string()),
        ring_depth,
    )
    .unwrap();

    let mut completions = Vec::with_capacity(total_ops);
    let queue = device.queue.as_ref().unwrap();
    let shutdown = device.shutdown.as_ref().unwrap();
    let notify = device.batch_ready.as_ref().unwrap();

    for i in 0..total_ops {
        let comp = Arc::new(super::IoCompletion::new());
        let sub = super::IoSubmission {
            fd: pipe.rfd,
            offset: u64::MAX,
            len: 1,
            ptr_addr: unsafe { bufs.as_mut_ptr().add(i) } as usize,
            is_write: false,
            completion: Arc::clone(&comp),
            ..super::IoSubmission::default()
        };
        super::enqueue_if_running(queue, shutdown, &device.in_flight_count, sub).unwrap();
        completions.push(comp);
    }
    notify.signal_producer();

    // Confirm the worker has filled the ring (4 in flight) and left 64 queued.
    wait_until_queue_len(queue, backlog, Duration::from_secs(2));
    // Give the worker a short moment to enter epoll_wait.
    thread::sleep(Duration::from_millis(5));

    let worker = device.worker.as_ref().expect("worker handle must exist");
    let cpu_before = thread_cpu_time(worker);
    thread::sleep(Duration::from_millis(80));
    let cpu_used = thread_cpu_time(worker).saturating_sub(cpu_before);

    // Unblock all pipe reads so the worker drains the backlog via cq_efd wakeups.
    let payload = vec![0x5Au8; total_ops];
    let written =
        unsafe { libc::write(pipe.wfd, payload.as_ptr() as *const libc::c_void, total_ops) };
    assert_eq!(written, total_ops as isize);

    for (idx, comp) in completions.into_iter().enumerate() {
        let res = comp
            .wait_timeout(Duration::from_secs(5))
            .unwrap_or_else(|| panic!("timed out waiting for completion {idx}"));
        res.unwrap();
    }
    assert!(bufs.iter().all(|&b| b == 0x5A));

    device.do_close().unwrap();
    let _ = std::fs::remove_file(path);

    // Without sleeping on a full ring, the worker thread burns ~80ms of CPU spinning.
    assert!(
        cpu_used < Duration::from_millis(10),
        "worker spun while ring was full with queued backlog: worker_cpu={cpu_used:?}"
    );
}

#[test]
fn shutdown_wakes_worker_sleeping_on_full_ring() {
    pyo3::prepare_freethreaded_python();
    let path = temp_path("backpressure_shutdown");
    let fd = open_temp(&path);
    unsafe {
        libc::close(fd);
    }

    let pipe = PipeGuard::new();
    let ring_depth = 4usize;
    let backlog = 16usize;
    let total_ops = ring_depth + backlog;
    let mut bufs = vec![0u8; total_ops];

    let mut device = RawBlockDevice::new_internal(
        path.to_string_lossy().into_owned(),
        true,
        false,
        4096,
        true,
        false,
        Some("io_uring".to_string()),
        ring_depth,
    )
    .unwrap();

    let mut completions = Vec::with_capacity(total_ops);
    let queue = device.queue.as_ref().unwrap();
    let shutdown = device.shutdown.as_ref().unwrap();
    let notify = device.batch_ready.as_ref().unwrap();

    for i in 0..total_ops {
        let comp = Arc::new(super::IoCompletion::new());
        let sub = super::IoSubmission {
            fd: pipe.rfd,
            offset: u64::MAX,
            len: 1,
            ptr_addr: unsafe { bufs.as_mut_ptr().add(i) } as usize,
            is_write: false,
            completion: Arc::clone(&comp),
            ..super::IoSubmission::default()
        };
        super::enqueue_if_running(queue, shutdown, &device.in_flight_count, sub).unwrap();
        completions.push(comp);
    }
    notify.signal_producer();
    wait_until_queue_len(queue, backlog, Duration::from_secs(2));
    thread::sleep(Duration::from_millis(5));

    // Close must wake the sleeping worker via producer_efd, cancel in-flight I/O,
    // fail all queued backlog items, and drain in_flight_count to 0 promptly.
    // Run `do_close` on a helper thread with a bounded receive so a lost wakeup
    // fails deterministically instead of hanging the test runner.
    let in_flight_count = Arc::clone(&device.in_flight_count);
    let (done_tx, done_rx) = mpsc::channel();
    let closer = thread::spawn(move || {
        // Keep `pipe` and `bufs` alive inside the thread until `device` closes.
        let _pipe = pipe;
        let _bufs = bufs;
        let result = device.do_close();
        drop(device);
        let _ = done_tx.send(result);
    });
    match done_rx.recv_timeout(Duration::from_secs(5)) {
        Ok(res) => {
            res.unwrap();
            closer.join().unwrap();
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            let _ = std::fs::remove_file(&path);
            closer.join().unwrap();
            panic!("do_close helper exited without sending result");
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            let _ = std::fs::remove_file(&path);
            panic!("do_close timed out while worker was sleeping on full ring");
        }
    }
    assert_eq!(in_flight_count.load(Ordering::Relaxed), 0);

    for (idx, comp) in completions.into_iter().enumerate() {
        let res = comp
            .wait_timeout(Duration::from_secs(2))
            .unwrap_or_else(|| panic!("completion {idx} was never settled on shutdown"));
        assert!(res.is_err(), "expected error on shutdown for item {idx}");
    }

    let _ = std::fs::remove_file(path);
}

#[test]
fn enqueue_batch_with_tracking_ignores_empty_batch() {
    use std::collections::HashMap;
    use std::sync::atomic::AtomicU64;
    use std::sync::Condvar;

    let queue = Mutex::new(VecDeque::new());
    let shutdown = AtomicBool::new(false);
    let in_flight_count = AtomicU64::new(0);
    let batch_count = Arc::new(AtomicU64::new(0));
    let batch_cvar = Arc::new(Condvar::new());
    let batch_in_flight = Mutex::new(HashMap::from([(
        11u64,
        (Arc::clone(&batch_count), Arc::clone(&batch_cvar)),
    )]));
    let batched_completions = Mutex::new(HashMap::new());
    let notify = UringNotify::new().unwrap();

    super::enqueue_batch_with_tracking(
        11,
        Vec::new(),
        Vec::new(),
        &queue,
        &shutdown,
        &in_flight_count,
        &batch_in_flight,
        &batched_completions,
        &notify,
    );

    assert!(queue.lock().unwrap().is_empty());
    assert_eq!(in_flight_count.load(Ordering::Relaxed), 0);
    assert_eq!(batch_count.load(Ordering::Relaxed), 0);
    assert!(!batched_completions.lock().unwrap().contains_key(&11));

    let mut pfd = libc::pollfd {
        fd: notify.producer_efd,
        events: libc::POLLIN,
        revents: 0,
    };
    assert_eq!(unsafe { libc::poll(&mut pfd, 1, 0) }, 0);
}

#[test]
fn enqueue_batch_with_tracking_signals_once_and_preserves_fifo() {
    use std::collections::HashMap;
    use std::sync::atomic::AtomicU64;
    use std::sync::Condvar;

    let queue = Mutex::new(VecDeque::new());
    let shutdown = AtomicBool::new(false);
    let in_flight_count = AtomicU64::new(0);
    let batch_count = Arc::new(AtomicU64::new(0));
    let batch_cvar = Arc::new(Condvar::new());
    let batch_in_flight = Mutex::new(HashMap::from([(
        7u64,
        (Arc::clone(&batch_count), Arc::clone(&batch_cvar)),
    )]));
    let batched_completions = Mutex::new(HashMap::new());
    let notify = UringNotify::new().unwrap();

    let n = 16usize;
    let mut subs = Vec::with_capacity(n);
    let mut comps = Vec::with_capacity(n);
    for i in 0..n {
        let comp = Arc::new(super::IoCompletion::new());
        subs.push(super::IoSubmission {
            offset: (i as u64) * 4096,
            completion: Arc::clone(&comp),
            batch_id: 7,
            ..super::IoSubmission::default()
        });
        comps.push(comp);
    }

    super::enqueue_batch_with_tracking(
        7,
        subs,
        comps,
        &queue,
        &shutdown,
        &in_flight_count,
        &batch_in_flight,
        &batched_completions,
        &notify,
    );

    assert_eq!(in_flight_count.load(Ordering::Relaxed), n as u64);
    assert_eq!(batch_count.load(Ordering::Relaxed), n as u64);
    assert_eq!(
        batched_completions.lock().unwrap().get(&7).unwrap().len(),
        n
    );
    let queued_offsets: Vec<u64> = queue.lock().unwrap().iter().map(|s| s.offset).collect();
    let expected_offsets: Vec<u64> = (0..n).map(|i| (i as u64) * 4096).collect();
    assert_eq!(queued_offsets, expected_offsets);

    // One eventfd write for the entire batch rather than one per item.
    let mut counter: u64 = 0;
    let rc = unsafe {
        libc::read(
            notify.producer_efd,
            &mut counter as *mut u64 as *mut libc::c_void,
            8,
        )
    };
    assert_eq!(rc, 8);
    assert_eq!(counter, 1);
}

#[test]
fn enqueue_batch_with_tracking_rejects_stopped_worker_cleanly() {
    use std::collections::HashMap;
    use std::sync::atomic::AtomicU64;
    use std::sync::Condvar;

    pyo3::prepare_freethreaded_python();
    let queue = Mutex::new(VecDeque::new());
    let shutdown = AtomicBool::new(false);
    super::stop_submissions(&queue, &shutdown);

    let in_flight_count = AtomicU64::new(0);
    let batch_count = Arc::new(AtomicU64::new(0));
    let batch_cvar = Arc::new(Condvar::new());
    let batch_in_flight = Mutex::new(HashMap::from([(
        9u64,
        (Arc::clone(&batch_count), Arc::clone(&batch_cvar)),
    )]));
    let batched_completions = Mutex::new(HashMap::new());
    let notify = UringNotify::new().unwrap();

    let n = 8usize;
    let mut subs = Vec::with_capacity(n);
    let mut comps = Vec::with_capacity(n);
    for _ in 0..n {
        let comp = Arc::new(super::IoCompletion::new());
        subs.push(super::IoSubmission {
            completion: Arc::clone(&comp),
            batch_id: 9,
            ..super::IoSubmission::default()
        });
        comps.push(comp);
    }

    super::enqueue_batch_with_tracking(
        9,
        subs,
        comps,
        &queue,
        &shutdown,
        &in_flight_count,
        &batch_in_flight,
        &batched_completions,
        &notify,
    );

    assert!(queue.lock().unwrap().is_empty());
    assert_eq!(in_flight_count.load(Ordering::Relaxed), 0);
    assert_eq!(batch_count.load(Ordering::Relaxed), 0);

    let recorded = batched_completions.lock().unwrap().remove(&9).unwrap();
    assert_eq!(recorded.len(), n);
    for comp in recorded {
        let err = comp
            .wait_timeout(Duration::from_secs(1))
            .expect("completion should already be settled")
            .unwrap_err();
        assert!(err.to_string().contains("io_uring worker stopped"));
    }

    // Stopped worker should not be signalled (non-blocking poll reports no readable event).
    let mut pfd = libc::pollfd {
        fd: notify.producer_efd,
        events: libc::POLLIN,
        revents: 0,
    };
    let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
    assert_eq!(rc, 0);
}

#[test]
fn batched_write_and_read_exceeding_ring_depth_round_trip() {
    use pyo3::types::{PyByteArray, PyBytes, PyList};

    pyo3::prepare_freethreaded_python();
    let path = temp_path("batch_over_depth");
    let block_size = 4096usize;
    let batch_size = 32usize;
    let file_size = (block_size * batch_size) as u64;
    {
        let f = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        f.set_len(file_size).unwrap();
    }

    Python::with_gil(|py| {
        let device = RawBlockDevice::new_internal(
            path.to_string_lossy().into_owned(),
            true,
            false,
            4096,
            true,
            false,
            Some("io_uring".to_string()),
            4,
        )
        .unwrap();
        let device = Bound::new(py, device).unwrap();

        let offsets: Vec<u64> = (0..batch_size).map(|i| (i * block_size) as u64).collect();
        let lens: Vec<usize> = vec![block_size; batch_size];
        let write_bufs = PyList::new(
            py,
            (0..batch_size)
                .map(|i| PyBytes::new(py, &vec![(i as u8).wrapping_add(1); block_size]).into_any()),
        )
        .unwrap();
        let read_bufs = PyList::new(
            py,
            (0..batch_size).map(|_| PyByteArray::new(py, &vec![0u8; block_size]).into_any()),
        )
        .unwrap();

        let write_id: u64 = device
            .call_method1("batched_write", (&offsets, &write_bufs, &lens))
            .unwrap()
            .extract()
            .unwrap();
        let (write_hits, write_errs): (Vec<bool>, Vec<(usize, String)>) = device
            .call_method1("wait_iouring", (write_id,))
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(write_hits, vec![true; batch_size]);
        assert!(write_errs.is_empty());

        let read_id: u64 = device
            .call_method1("batched_read", (&offsets, &read_bufs, &lens))
            .unwrap()
            .extract()
            .unwrap();
        let (read_hits, read_errs): (Vec<bool>, Vec<(usize, String)>) = device
            .call_method1("wait_iouring", (read_id,))
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(read_hits, vec![true; batch_size]);
        assert!(read_errs.is_empty());

        for i in 0..batch_size {
            let expected = vec![(i as u8).wrapping_add(1); block_size];
            let actual: Vec<u8> = read_bufs.get_item(i).unwrap().extract().unwrap();
            assert_eq!(actual, expected, "mismatch at block {i}");
        }

        device.call_method0("close").unwrap();
    });

    let _ = std::fs::remove_file(path);
}
