// SPDX-License-Identifier: Apache-2.0

use super::{
    build_fixed_buffer_regions, check_nvme_ioctl_result, fail_submissions, placement_id_to_u16,
    prepare_iouring_write_buffer, record_submission_result, resolve_fixed_buffer_idx,
    submission_capacity, FixedBufferRegion, RawBlockDevice, SubmissionRetry,
    MAX_FIXED_BUFFER_REGION_SIZE, SUBMISSION_RETRY_INITIAL_DELAY, SUBMISSION_RETRY_MAX_DELAY,
    SUBMISSION_STALL_TIMEOUT,
};
use crate::uring::{UringEngine, UringNotify, PANIC_WORKER_PATH};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use std::collections::VecDeque;
use std::ffi::CString;
use std::io;
use std::os::unix::io::RawFd;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar};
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

fn is_safe_io_uring_unavailable(error: &PyErr, py: Python<'_>) -> bool {
    let message = error.to_string().to_ascii_lowercase();
    let setup_error = [
        "uringnotify init failed",
        "register_eventfd failed",
        "io_uring init failed",
    ]
    .iter()
    .any(|marker| message.contains(marker));
    let unavailable_errno = [libc::EPERM, libc::EACCES, libc::ENOSYS, libc::EOPNOTSUPP]
        .iter()
        .any(|errno| message.contains(&format!("os error {errno}")));

    let expected_error_type =
        error.is_instance_of::<PyRuntimeError>(py) || error.is_instance_of::<PyOSError>(py);
    setup_error && unavailable_errno && expected_error_type
}

fn open_test_io_uring_device(
    path: String,
    queue_depth: usize,
    test_name: &str,
) -> Option<RawBlockDevice> {
    match RawBlockDevice::new_internal(
        path,
        true,
        false,
        4096,
        true,
        false,
        Some("io_uring".to_string()),
        queue_depth,
    ) {
        Ok(device) => Some(device),
        Err(error) => {
            let (unavailable, description) = Python::with_gil(|py| {
                (is_safe_io_uring_unavailable(&error, py), error.to_string())
            });
            if unavailable {
                eprintln!("skipping {test_name}: {description}");
                None
            } else {
                panic!("{test_name} failed to initialize io_uring: {description}");
            }
        }
    }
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
        let in_flight = match wait {
            ShutdownWait::Drain => 1,
            ShutdownWait::Join => 0,
        };
        let mut engine = UringEngine::test_stub(None, in_flight);
        let in_flight_count = Arc::clone(&engine.in_flight_count);
        let in_flight_cvar = Arc::clone(&engine.in_flight_cvar);
        let python_progress = Arc::new(AtomicBool::new(false));
        let worker_progress = Arc::clone(&python_progress);
        let (progress_sender, progress_receiver) = mpsc::channel();
        engine.worker = Some(thread::spawn(move || {
            let progressed = progress_receiver
                .recv_timeout(Duration::from_secs(5))
                .is_ok();
            worker_progress.store(progressed, Ordering::Relaxed);
            in_flight_count.store(0, Ordering::Relaxed);
            in_flight_cvar.notify_all();
        }));
        device.uring = Some(engine);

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
        let engine = UringEngine::test_stub(None, 0);
        fail_submissions(
            &engine.queue,
            &engine.shutdown,
            &engine.worker_error,
            io::Error::from_raw_os_error(libc::EIO),
        );
        device.use_iouring = true;
        device.uring = Some(engine);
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

#[test]
fn uring_engine_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<UringEngine>();
}

#[test]
fn posix_device_has_no_engine_and_reports_empty_uring_state() {
    pyo3::prepare_freethreaded_python();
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
    assert!(device.uring.is_none());
    assert!(device.worker_error().is_none());
    assert_eq!(device.fixed_buffer_status(), (false, 0));
}

#[test]
fn io_uring_test_skip_classifier_is_narrow() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let sandbox =
            PyRuntimeError::new_err("io_uring init failed: Operation not permitted (os error 1)");
        assert!(is_safe_io_uring_unavailable(&sandbox, py));

        let invalid_setup =
            PyRuntimeError::new_err("io_uring init failed: Invalid argument (os error 22)");
        assert!(!is_safe_io_uring_unavailable(&invalid_setup, py));

        let unrelated = PyOSError::new_err((libc::ENOENT, "device path not found"));
        assert!(!is_safe_io_uring_unavailable(&unrelated, py));
    });
}

#[test]
fn real_io_uring_engine_constructs_and_drops() {
    pyo3::prepare_freethreaded_python();
    let Some(device) = open_test_io_uring_device("/dev/null".to_string(), 1, "engine construction")
    else {
        return;
    };
    assert!(device.uring.is_some());
    drop(device);
}

#[test]
fn wait_timeout_preserves_the_in_flight_batch() {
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
        device.uring = Some(UringEngine::test_stub(None, 0));
        device
            .uring()
            .batch_in_flight
            .lock()
            .unwrap()
            .insert(7, (Arc::new(AtomicU64::new(1)), Arc::new(Condvar::new())));

        assert!(device.cancel_iouring(7));
        assert!(device.uring().batch_cancelled.lock().unwrap().contains(&7));
        let error = device.wait_iouring(py, 7, Some(0)).unwrap_err();
        assert!(error.to_string().contains("timed out"));
        assert!(device
            .uring()
            .batch_in_flight
            .lock()
            .unwrap()
            .contains_key(&7));

        device.uring().batch_in_flight.lock().unwrap().remove(&7);
    });
}

#[test]
fn cancellation_drains_submitted_and_queued_work_once() {
    pyo3::prepare_freethreaded_python();
    for depth in [1usize, 2, 4, 64, 256] {
        let objects = depth * 2 + 1;
        let path = std::env::temp_dir().join(format!(
            "lmcache-rawblock-cancel-{}-{depth}.bin",
            std::process::id()
        ));
        let file = std::fs::File::create(&path).unwrap();
        file.set_len((4096u64) * (objects as u64 + 1)).unwrap();
        drop(file);
        let Some(mut device) = open_test_io_uring_device(
            path.to_string_lossy().into_owned(),
            depth,
            "cancellation test",
        ) else {
            let _ = std::fs::remove_file(&path);
            return;
        };
        let pause = device.uring().test_hooks.pause_after_next_submit();
        Python::with_gil(|py| {
            let payload = vec![0x5Au8; 4096];
            let buffers: Vec<_> = (0..objects)
                .map(|_| pyo3::types::PyBytes::new(py, &payload).into_any())
                .collect();
            let offsets: Vec<u64> = (0..objects).map(|i| (i as u64 + 1) * 4096).collect();
            let lengths = vec![4096usize; objects];
            let batch = device
                .batched_write(py, offsets, buffers, lengths, None, None)
                .unwrap();
            assert!(
                pause.wait_until_paused(Duration::from_secs(5)),
                "worker did not reach the post-submit barrier"
            );
            assert!(device.uring().in_flight_count.load(Ordering::Relaxed) > 0);
            assert!(device.cancel_iouring(batch));
            assert!(device
                .uring()
                .batched_buffer_objs
                .lock()
                .unwrap()
                .contains_key(&batch));
            drop(pause);
            let (success, errors) = device.wait_iouring(py, batch, Some(5000)).unwrap();
            assert_eq!(success.len(), objects);
            assert!(!errors.is_empty());
            assert_eq!(
                success.iter().filter(|ok| **ok).count() + errors.len(),
                objects
            );
            let mut seen = std::collections::BTreeSet::new();
            for (index, error) in &errors {
                assert!(seen.insert(*index), "operation reported twice: {index}");
                assert!(error.contains("io_uring batch cancelled"));
            }
            assert!(!device
                .uring()
                .batched_buffer_objs
                .lock()
                .unwrap()
                .contains_key(&batch));
            device.close(py).unwrap();
        });
        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn wait_timeout_then_second_wait_preserves_real_buffers() {
    pyo3::prepare_freethreaded_python();
    let path = std::env::temp_dir().join(format!(
        "lmcache-rawblock-timeout-{}.bin",
        std::process::id()
    ));
    let file = std::fs::File::create(&path).unwrap();
    file.set_len(4096 * 65).unwrap();
    drop(file);
    let Some(mut device) = open_test_io_uring_device(
        path.to_string_lossy().into_owned(),
        1,
        "timeout ownership test",
    ) else {
        let _ = std::fs::remove_file(&path);
        return;
    };
    let pause = device.uring().test_hooks.pause_after_next_submit();
    Python::with_gil(|py| {
        let payload = vec![0x6Bu8; 4096];
        let buffers: Vec<_> = (0..64)
            .map(|_| pyo3::types::PyBytes::new(py, &payload).into_any())
            .collect();
        let offsets: Vec<u64> = (0..64).map(|i| (i as u64 + 1) * 4096).collect();
        let lengths = vec![4096usize; 64];
        let batch = device
            .batched_write(py, offsets, buffers, lengths, None, None)
            .unwrap();
        assert!(
            pause.wait_until_paused(Duration::from_secs(5)),
            "worker did not reach the post-submit barrier"
        );
        let timeout = device.wait_iouring(py, batch, Some(0)).unwrap_err();
        assert!(timeout.is_instance_of::<PyTimeoutError>(py));
        assert!(device
            .uring()
            .batched_buffer_objs
            .lock()
            .unwrap()
            .contains_key(&batch));
        drop(pause);
        let (success, errors) = device.wait_iouring(py, batch, Some(5000)).unwrap();
        assert_eq!(success.len(), 64);
        assert!(errors.is_empty());
        assert!(!device
            .uring()
            .batched_buffer_objs
            .lock()
            .unwrap()
            .contains_key(&batch));
        device.close(py).unwrap();
    });
    let _ = std::fs::remove_file(&path);
}

#[test]
fn worker_panic_after_in_flight_remove_completes_and_closes() {
    pyo3::prepare_freethreaded_python();
    let path =
        std::env::temp_dir().join(format!("lmcache-rawblock-panic-{}.bin", std::process::id()));
    let file = std::fs::File::create(&path).unwrap();
    file.set_len(8192).unwrap();
    drop(file);
    let Some(mut device) =
        open_test_io_uring_device(path.to_string_lossy().into_owned(), 1, "worker panic test")
    else {
        let _ = std::fs::remove_file(&path);
        return;
    };
    device.uring().test_hooks.panic_after_next_cqe_remove();

    Python::with_gil(|py| {
        let payload = pyo3::types::PyBytes::new(py, &[0xA5; 4096]).into_any();
        let batch = device
            .batched_write(py, vec![4096], vec![payload], vec![4096], None, None)
            .unwrap();
        let (success, errors) = device.wait_iouring(py, batch, Some(5000)).unwrap();
        assert_eq!(success, vec![false]);
        assert_eq!(errors.len(), 1);
        assert!(errors[0].1.contains("io_uring worker panicked"));
        assert_eq!(device.uring().in_flight_count.load(Ordering::Relaxed), 0);

        let deadline = Instant::now() + Duration::from_secs(2);
        while device.worker_error().is_none() && Instant::now() < deadline {
            thread::yield_now();
        }
        assert_eq!(
            device.worker_error().as_deref(),
            Some("io_uring worker panicked")
        );
        device.close(py).unwrap();
    });
    let _ = std::fs::remove_file(&path);
}

#[test]
fn worker_startup_panic_is_visible_to_waiters() {
    pyo3::prepare_freethreaded_python();
    let path = std::env::temp_dir().join(format!(
        "lmcache-rawblock-startup-panic-{}.bin",
        std::process::id()
    ));
    std::fs::File::create(&path).unwrap();
    *PANIC_WORKER_PATH.lock().unwrap() = Some(path.to_string_lossy().into_owned());
    let Some(device) =
        open_test_io_uring_device(path.to_string_lossy().into_owned(), 1, "startup panic test")
    else {
        *PANIC_WORKER_PATH.lock().unwrap() = None;
        let _ = std::fs::remove_file(&path);
        return;
    };

    let deadline = Instant::now() + Duration::from_secs(5);
    while device.worker_error().is_none() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(1));
    }
    assert!(device
        .worker_error()
        .as_deref()
        .is_some_and(|error| error.contains("io_uring worker panicked")));
    device
        .uring()
        .batch_in_flight
        .lock()
        .unwrap()
        .insert(9, (Arc::new(AtomicU64::new(1)), Arc::new(Condvar::new())));
    Python::with_gil(|py| {
        let error = device.wait_iouring(py, 9, Some(5000)).unwrap_err();
        assert!(error.to_string().contains("timed out"));
    });
    device.uring().batch_in_flight.lock().unwrap().remove(&9);
    drop(device);
    let _ = std::fs::remove_file(&path);
}
