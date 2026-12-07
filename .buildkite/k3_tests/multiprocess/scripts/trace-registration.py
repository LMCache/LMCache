# SPDX-License-Identifier: Apache-2.0
"""CI-only wrapper for the fault_tolerance job's grpc.aio server."""

# Standard
from collections import deque
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from itertools import count
from pathlib import Path
from time import monotonic
from typing import Iterator
import faulthandler
import os
import re
import subprocess
import sys
import threading

THRESHOLD_SECONDS = 8
REQUESTS = count(1)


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
    stop: threading.Event, events: deque[tuple[float | None, str]]
) -> None:
    """Subscribe to visible-device Xids without access to the host kernel log."""
    try:
        # Third Party
        import pynvml
    except ImportError as exc:
        events.append((None, f"NVML unavailable: {exc}"))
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
                events.append((None, "NVML Xid subscription active"))
                while not stop.is_set():
                    try:
                        event = pynvml.nvmlEventSetWait(event_set, 250)
                    except pynvml.NVMLError_Timeout:
                        continue
                    observed = monotonic()
                    if stop.is_set():
                        break
                    stamp = datetime.now(timezone.utc).isoformat()
                    uuid = pynvml.nvmlDeviceGetUUID(event.device)
                    events.append((observed, f"{stamp} {uuid} Xid {event.eventData}"))
            finally:
                pynvml.nvmlEventSetFree(event_set)
        finally:
            pynvml.nvmlShutdown()
    except pynvml.NVMLError as exc:
        events.append((None, f"NVML event collection failed: {exc}"))


def capture_gpu_after_deadline(prefix: Path, deadline: float) -> None:
    # The parent sends its monotonic completion time on this pipe. If it
    # exits before sending a timestamp, the helper sees EOF.
    events: deque[tuple[float | None, str]] = deque(maxlen=32)
    stop_events = threading.Event()
    completed: float | None = None

    def read_completion() -> None:
        nonlocal completed
        try:
            completion = sys.stdin.readline()
            if completion:
                completed = float(completion)
        finally:
            stop_events.set()

    threading.Thread(target=read_completion, daemon=True).start()
    event_thread = threading.Thread(
        target=watch_gpu_events, args=(stop_events, events), daemon=True
    )
    event_thread.start()
    if stop_events.wait(timeout=max(0, deadline - monotonic())):
        if completed is None or completed <= deadline:
            return
    print(f"REGISTRATION_PROBE threshold exceeded: {prefix.name}", flush=True)
    with prefix.with_suffix(".gpu.log").open("w", buffering=1) as output:
        print(datetime.now(timezone.utc).isoformat(), file=output)
        print(
            run_diagnostic(
                [
                    "nvidia-smi",
                    "--query-gpu=uuid,name,pci.bus_id,driver_version,memory.used,"
                    "memory.total,utilization.gpu,temperature.gpu",
                    "--format=csv",
                ]
            ),
            file=output,
        )
        print("NVIDIA kernel messages from the preceding minute:", file=output)
        kernel_log = run_diagnostic(
            ["dmesg", "--since", "1 minute ago", "--time-format", "iso"]
        )
        if kernel_log.startswith(
            ("exit=", "FileNotFoundError", "TimeoutExpired", "PermissionError")
        ):
            print(kernel_log, file=output)
        else:
            matching = [
                line
                for line in kernel_log.splitlines()
                if re.search(r"\b(?:NVRM|Xid|SXid)\b", line, re.IGNORECASE)
            ]
            print("\n".join(matching[-100:]) or "(none)", file=output)
        stop_events.wait()
        event_thread.join(timeout=0.5)
        print("NVML events during registration:", file=output)
        for observed, message in events.copy():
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
                str(deadline),
            ],
            stdin=subprocess.PIPE,
            bufsize=0,
        )
        if watchdog.stdin is not None:
            completion_pipe = resources.enter_context(watchdog.stdin)
        threading.Thread(target=watchdog.wait, daemon=True).start()
        remaining = deadline - monotonic()
        if remaining <= 0:
            faulthandler.dump_traceback(file=stack_log)
            remaining = seconds
        if remaining > 0:
            faulthandler.dump_traceback_later(
                remaining, repeat=remaining >= 1, file=stack_log
            )
            resources.callback(faulthandler.cancel_dump_traceback_later)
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
    if len(sys.argv) == 4 and sys.argv[1] == "--capture-gpu":
        capture_gpu_after_deadline(Path(sys.argv[2]), float(sys.argv[3]))
        return

    # First Party
    from lmcache.cli.main import main as lmcache_main
    from lmcache.v1.multiprocess.transport.grpc_impl.aio_server import (
        GrpcAioMultiprocessServer,
    )

    dispatch = GrpcAioMultiprocessServer.dispatch
    active = False

    async def traced_dispatch(server, registered, request, context):
        nonlocal active
        # faulthandler has one timer per process. This workload has one vLLM
        # worker. In case of overlap, monitor the oldest registration.
        if registered.operation != "register_kv_cache" or active:
            return await dispatch(server, registered, request, context)
        active = True
        prefix = Path(f"registration-probe-{os.getpid()}-{next(REQUESTS)}")
        try:
            with trace_registration(prefix):
                return await dispatch(server, registered, request, context)
        finally:
            active = False

    GrpcAioMultiprocessServer.dispatch = traced_dispatch  # type: ignore[method-assign]
    print(
        f"REGISTRATION_PROBE armed threshold={THRESHOLD_SECONDS}s pid={os.getpid()}",
        flush=True,
    )
    lmcache_main()


if __name__ == "__main__":
    main()
