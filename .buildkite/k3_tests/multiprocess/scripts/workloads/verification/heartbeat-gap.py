# SPDX-License-Identifier: Apache-2.0
"""Restart the real LMCache server before the next vLLM heartbeat can start."""

# Standard
from pathlib import Path
from typing import TypedDict
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

# Third Party
import grpc


class _ServerStatus(TypedDict):
    """Registration map exposed by the LMCache-driven server's status endpoint."""

    cache_context_meta: dict[str, object]


def _status(port: int, timeout: float = 5) -> _ServerStatus:
    """Read the public server status over HTTP.

    Args:
        port: LMCache HTTP port.
        timeout: Upper bound in seconds for the HTTP call.

    Returns:
        The JSON status, including the instance-keyed cache_context_meta map.

    Raises:
        OSError: If the HTTP call fails or times out.
        ValueError: If the status is not valid JSON.
    """
    with urllib.request.urlopen(
        f"http://localhost:{port}/status", timeout=timeout
    ) as response:
        return json.load(response)


def main() -> None:
    """Restart LMCache inside the gap and wait for the same worker registration.

    The CPU runner supplies the evidence directory, a monotonic timestamp from
    before vLLM was launched, and the heartbeat interval in seconds. It runs
    the strict cache round trip before and after this check.

    Raises:
        RuntimeError: If the restart misses its deadline, the engine process
            exits, or the original worker fails to register again.
        OSError: If artifacts cannot be written or processes cannot be started.
        subprocess.CalledProcessError: If stopping the old server fails.
    """
    directory = Path(sys.argv[1])
    interval = int(sys.argv[3])
    deadline = float(sys.argv[2]) + interval
    port = int(os.environ["LMCACHE_HTTP_PORT"])
    pid_file = Path(os.environ["MP_TEST_PID_FILE"])
    pids = pid_file.read_text().splitlines()
    old_server_pid, vllm_pid = map(int, pids[:2])
    before = _status(port)
    (directory / "status-before-restart.json").write_text(json.dumps(before, indent=2))
    retired = json.loads((directory / "status-before-vllm-start.json").read_text())
    workers = before["cache_context_meta"].keys() - retired["cache_context_meta"].keys()
    if len(workers) != 1:
        raise RuntimeError(f"Expected one newly registered vLLM worker, got {workers}")

    started_at = time.monotonic()
    if started_at >= deadline:
        raise RuntimeError("vLLM setup already exhausted the first heartbeat interval")
    stop_helper = Path(__file__).resolve().parents[2] / "stop-processes.py"
    subprocess.run(
        [
            sys.executable,
            str(stop_helper),
            str(old_server_pid),
            "--ports",
            os.environ["LMCACHE_PORT"],
            str(port),
        ],
        check=True,
    )
    if time.monotonic() >= deadline:
        raise RuntimeError("Stopping LMCache exhausted the heartbeat gap")

    with (directory / "server-restart.log").open("w") as log:
        server = subprocess.Popen(
            ["bash", os.environ["MP_TEST_LMCACHE_LAUNCH_SCRIPT"]],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    pids[0] = str(server.pid)
    pid_file.write_text("\n".join(pids) + "\n")

    request_endpoint = f"localhost:{os.environ['LMCACHE_PORT']}"
    with grpc.insecure_channel(request_endpoint) as channel:
        request_ready = grpc.channel_ready_future(channel)
        while (remaining := deadline - time.monotonic()) > 0:
            if server.poll() is not None:
                raise RuntimeError(
                    "Restarted LMCache server exited; see server-restart.log"
                )
            try:
                request_ready.result(timeout=min(remaining, 1))
            except grpc.FutureTimeoutError:
                continue

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                continue
            try:
                restarted = _status(port, timeout=min(remaining, 1))
            except (urllib.error.URLError, TimeoutError):
                time.sleep(min(0.2, max(0, deadline - time.monotonic())))
                continue
            observed_at = time.monotonic()
            if observed_at < deadline:
                break
        else:
            raise RuntimeError("LMCache did not restart before the heartbeat deadline")

    (directory / "status-after-restart.json").write_text(
        json.dumps(restarted, indent=2)
    )
    if restarted["cache_context_meta"]:
        raise RuntimeError("Restarted LMCache already has worker registrations")
    ready_at = observed_at
    print(
        f"Server restarted in {ready_at - started_at:.2f}s with "
        f"{deadline - ready_at:.2f}s before the earliest next heartbeat",
        flush=True,
    )

    recovery_deadline = ready_at + interval + 30
    engine_log = Path(os.environ["ENGINE_LOG_FILE"])
    while time.monotonic() < recovery_deadline:
        os.kill(vllm_pid, 0)
        if "entering degraded mode" in engine_log.read_text(errors="replace"):
            raise RuntimeError("vLLM entered degraded mode during the fast restart")
        remaining = recovery_deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            after = _status(port, timeout=min(remaining, 1))
        except (urllib.error.URLError, TimeoutError):
            time.sleep(min(0.2, max(0, recovery_deadline - time.monotonic())))
            continue
        observed_at = time.monotonic()
        if observed_at >= recovery_deadline:
            break
        if workers <= after["cache_context_meta"].keys():
            (directory / "status-after-recovery.json").write_text(
                json.dumps(after, indent=2)
            )
            print(
                f"Original vLLM worker re-registered after "
                f"{observed_at - ready_at:.2f}s: {sorted(workers)}",
                flush=True,
            )
            return
        time.sleep(min(0.5, recovery_deadline - observed_at))
    raise RuntimeError(f"Original vLLM worker did not re-register: {sorted(workers)}")


if __name__ == "__main__":
    main()
