# SPDX-License-Identifier: Apache-2.0
"""CI-only wrapper for the fault_tolerance job's grpc.aio server."""

# Standard
from collections import deque
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from itertools import count
from pathlib import Path
from time import monotonic
from typing import Callable, Iterator, TextIO
import faulthandler
import os
import re
import select
import subprocess
import sys
import threading

THRESHOLD_SECONDS = 8
NVML_READY_TIMEOUT_SECONDS = 1
REQUESTS = count(1)
PENDING_STACKS: dict[Path, tuple[float, float, TextIO, threading.Timer | None]] = {}


def run_diagnostic(command: list[str], timeout: int = 4) -> str:
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"{type(exc).__name__}: {exc}\n"
    if result.returncode:
        return f"exit={result.returncode}\n{result.stdout}"
    return result.stdout


def watch_gpu_events(
    stop: threading.Event, record_event: Callable[[float | None, str], None]
) -> None:
    """Subscribe to visible-device Xids without access to the host kernel log."""
    try:
        # Third Party
        import pynvml
    except ImportError as exc:
        record_event(None, f"NVML unavailable: {exc}")
        return

    try:
        pynvml.nvmlInit()
        try:
            event_set = pynvml.nvmlEventSetCreate()
            try:
                for index in range(pynvml.nvmlDeviceGetCount()):
                    device = pynvml.nvmlDeviceGetHandleByIndex(index)
                    pynvml.nvmlDeviceRegisterEvents(
                        device, pynvml.nvmlEventTypeXidCriticalError, event_set
                    )
                record_event(None, "NVML Xid subscription active")
                while not stop.is_set():
                    try:
                        event = pynvml.nvmlEventSetWait(event_set, 250)
                    except pynvml.NVMLError_Timeout:
                        continue
                    observed = monotonic()
                    stamp = datetime.now(timezone.utc).isoformat()
                    try:
                        uuid = pynvml.nvmlDeviceGetUUID(event.device)
                    except pynvml.NVMLError:
                        uuid = "unknown GPU"
                    message = f"{stamp} {uuid} Xid {event.eventData}"
                    record_event(observed, message)
            finally:
                pynvml.nvmlEventSetFree(event_set)
        finally:
            pynvml.nvmlShutdown()
    except pynvml.NVMLError as exc:
        record_event(None, f"NVML event collection failed: {exc}")


def capture_gpu_after_deadline(prefix: Path) -> None:
    # The parent sends the monotonic deadline and then the completion time.
    # If the parent exits before sending either timestamp, the helper sees EOF.
    events: deque[tuple[float | None, str]] = deque(maxlen=32)
    stop_events = threading.Event()
    completed: float | None = None
    log_path = prefix.with_suffix(".gpu.log")
    log_lock = threading.Lock()
    setup_reported = False

    def record_event(observed: float | None, message: str) -> None:
        nonlocal setup_reported
        with log_lock:
            events.append((observed, message))
        # The first status message reports subscription success or failure.
        if observed is None and not setup_reported:
            setup_reported = True
            try:
                os.write(sys.stdout.fileno(), b"\n")
            except BrokenPipeError:
                # The parent already continued after the readiness timeout.
                pass

    def read_completion() -> None:
        nonlocal completed
        try:
            completion = sys.stdin.readline()
            if completion:
                completed = float(completion)
        finally:
            stop_events.set()

    event_thread = threading.Thread(
        target=watch_gpu_events, args=(stop_events, record_event), daemon=True
    )
    event_thread.start()
    deadline_line = sys.stdin.readline()
    if not deadline_line:
        stop_events.set()
        return
    deadline = float(deadline_line)
    threading.Thread(target=read_completion, daemon=True).start()
    if stop_events.wait(timeout=max(0, deadline - monotonic())):
        if completed is None or completed <= deadline:
            return
    print(
        f"REGISTRATION_PROBE threshold exceeded: {prefix.name}",
        file=sys.stderr,
        flush=True,
    )
    with log_lock:
        # Keep collecting after the threshold until the completion time arrives.
        events = deque(events)
    with log_path.open("w", buffering=1) as output:
        print(datetime.now(timezone.utc).isoformat(), file=output)

    gpu_status = run_diagnostic(
        [
            "nvidia-smi",
            "--query-gpu=uuid,name,pci.bus_id,driver_version,memory.used,"
            "memory.total,utilization.gpu,temperature.gpu",
            "--format=csv",
        ]
    )
    kernel_log = run_diagnostic(
        ["dmesg", "--since", "1 minute ago", "--time-format", "iso"]
    )
    if not kernel_log.startswith(
        ("exit=", "FileNotFoundError", "TimeoutExpired", "PermissionError")
    ):
        matching = [
            line
            for line in kernel_log.splitlines()
            if re.search(r"\b(?:NVRM|Xid|SXid)\b", line, re.IGNORECASE)
        ]
        kernel_log = "\n".join(matching[-100:]) or "(none)"

    with log_path.open("a", buffering=1) as output:
        print("GPU status:", file=output)
        print(gpu_status, file=output)
        print("NVIDIA kernel messages from the preceding minute:", file=output)
        print(kernel_log, file=output)

    stop_events.wait()
    event_thread.join(timeout=0.5)
    with log_lock, log_path.open("a", buffering=1) as output:
        if completed is None:
            print("NVML events observed before probe shutdown:", file=output)
        else:
            print("NVML events during registration:", file=output)
        for observed, message in events:
            if observed is None or completed is None or observed <= completed:
                print(message, file=output)


def log_probe_failure(prefix: Path, phase: str, exc: Exception) -> None:
    try:
        print(
            f"REGISTRATION_PROBE {prefix.name} {phase} failed: {exc}",
            file=sys.stderr,
            flush=True,
        )
    except (OSError, ValueError):
        pass


def arm_stack_timer(deadline: float, seconds: float, stack_log: TextIO) -> None:
    remaining = deadline - monotonic()
    if remaining <= 0:
        if os.fstat(stack_log.fileno()).st_size == 0:
            faulthandler.dump_traceback(file=stack_log)
        remaining = seconds
    if remaining > 0:
        faulthandler.dump_traceback_later(
            remaining, repeat=remaining >= 1, file=stack_log
        )


def finish_stack_trace(prefix: Path, completed: float) -> None:
    was_oldest = next(iter(PENDING_STACKS)) == prefix
    deadline, _, stack_log, timer = PENDING_STACKS.pop(prefix)
    if was_oldest:
        faulthandler.cancel_dump_traceback_later()
    elif timer is not None:
        timer.cancel()
        timer.join()

    try:
        if completed > deadline and os.fstat(stack_log.fileno()).st_size == 0:
            faulthandler.dump_traceback(file=stack_log)
    finally:
        if was_oldest and PENDING_STACKS:
            next_deadline, seconds, next_log, next_timer = next(
                iter(PENDING_STACKS.values())
            )
            if next_timer is not None:
                next_timer.cancel()
                next_timer.join()
            arm_stack_timer(next_deadline, seconds, next_log)


@contextmanager
def trace_registration(
    prefix: Path, seconds: float = THRESHOLD_SECONDS
) -> Iterator[None]:
    stack_path = prefix.with_suffix(".stack.log")
    started = monotonic()
    deadline = started + seconds
    resources = ExitStack()
    stack_log = None
    completion_pipe = None
    try:
        stack_log = resources.enter_context(stack_path.open("w"))
        watchdog = subprocess.Popen(
            [
                sys.executable,
                __file__,
                "--capture-gpu",
                str(prefix),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        if watchdog.stdin is not None:
            completion_pipe = resources.enter_context(watchdog.stdin)
        threading.Thread(target=watchdog.wait, daemon=True).start()
        if watchdog.stdout is not None:
            with watchdog.stdout as ready_pipe:
                readable, _, _ = select.select(
                    [ready_pipe], [], [], NVML_READY_TIMEOUT_SECONDS
                )
                if not readable or ready_pipe.read(1) != b"\n":
                    print(
                        f"REGISTRATION_PROBE {prefix.name} NVML setup unconfirmed",
                        file=sys.stderr,
                        flush=True,
                    )
        started = monotonic()
        deadline = started + seconds
        # Keep the native watchdog on the oldest registration. Give each
        # overlapping registration a timer for its own deadline.
        timer = None
        if PENDING_STACKS:
            timer = threading.Timer(
                max(0, deadline - monotonic()),
                faulthandler.dump_traceback,
                kwargs={"file": stack_log},
            )
            timer.daemon = True
            timer.start()
        PENDING_STACKS[prefix] = (deadline, seconds, stack_log, timer)
        resources.callback(lambda: finish_stack_trace(prefix, completed))
        if timer is None:
            arm_stack_timer(deadline, seconds, stack_log)
        if completion_pipe is not None:
            completion_pipe.write(f"{deadline}\n".encode("ascii"))
    except Exception as exc:
        log_probe_failure(prefix, "setup", exc)

    try:
        yield
    finally:
        completed = monotonic()
        try:
            if completion_pipe is not None:
                completion_pipe.write(f"{completed}\n".encode("ascii"))
        except Exception as exc:
            log_probe_failure(prefix, "completion notification", exc)
        try:
            resources.close()
            if stack_log is not None and stack_path.stat().st_size == 0:
                stack_path.unlink()
        except Exception as exc:
            log_probe_failure(prefix, "cleanup", exc)
        try:
            elapsed = completed - started
            timing = f"REGISTRATION_PROBE {prefix.name} dispatch_seconds={elapsed:.3f}"
            print(timing, flush=True)
            prefix.with_suffix(".timing.log").write_text(f"{timing}\n")
        except Exception as exc:
            log_probe_failure(prefix, "timing output", exc)


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--capture-gpu":
        capture_gpu_after_deadline(Path(sys.argv[2]))
        return

    # First Party
    from lmcache.cli.main import main as lmcache_main
    from lmcache.v1.multiprocess.transport.grpc_impl.aio_server import (
        GrpcAioMultiprocessServer,
    )

    dispatch = GrpcAioMultiprocessServer.dispatch

    async def traced_dispatch(server, registered, request, context):
        if registered.operation != "register_kv_cache":
            return await dispatch(server, registered, request, context)
        prefix = Path(f"registration-probe-{os.getpid()}-{next(REQUESTS)}")
        with trace_registration(prefix):
            return await dispatch(server, registered, request, context)

    GrpcAioMultiprocessServer.dispatch = traced_dispatch  # type: ignore[method-assign]
    print(
        f"REGISTRATION_PROBE armed threshold={THRESHOLD_SECONDS}s pid={os.getpid()}",
        flush=True,
    )
    lmcache_main()


if __name__ == "__main__":
    main()
