# SPDX-License-Identifier: Apache-2.0
"""Exercise vLLM streaming and concurrent completions across the CPU E2E outage."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import time
import urllib.request


def completion(
    port: int, model: str, prompt: str, tokens: int, stream: bool
) -> urllib.request.Request:
    """Build a CPU completion request with a fixed generation budget.

    Args:
        port: Local vLLM port.
        model: Served model ID.
        prompt: Input with a unique prefix to avoid triggering the retrieve barrier.
        tokens: Number of output tokens.
        stream: Whether to request server-sent events.

    Returns:
        A POST request for the completions endpoint.
    """
    return urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "max_tokens": tokens,
                "ignore_eos": True,
                "stream": stream,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )


def batch(port: int, model: str, phase: str) -> None:
    """Require every CPU load request to generate tokens.

    Args:
        port: Local vLLM port.
        model: Served model ID.
        phase: Distinct prompt prefix for the fault or offline batch.

    Raises:
        RuntimeError: A completion generated no tokens.
        OSError: The engine could not serve a request.
    """

    def send(index: int) -> None:
        prompt = (
            f"{index} {phase} " + "The quick brown fox jumps over the lazy dog. " * 50
        )
        request = completion(port, model, prompt, 32, False)
        with urllib.request.urlopen(request, timeout=180) as response:
            if json.load(response)["usage"]["completion_tokens"] <= 0:
                raise RuntimeError(f"{phase} request {index} generated no tokens")

    # Reserve two CPU slots for the stream and the interrupted request.
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = []
        for index in range(16):
            results.append(pool.submit(send, index))
            time.sleep(0.5)
        for result in results:
            result.result()
    print(f"{phase}: all 16 requests generated tokens", flush=True)


def verify_stream(directory: Path, port: int, model: str) -> None:
    """Keep a stream open while the shared driver interrupts a separate retrieve.

    Args:
        directory: Per-run directory shared with the fault driver.
        port: Local vLLM port.
        model: Served model ID.

    Raises:
        RuntimeError: The stream fails or lacks text on either side of shutdown.
        OSError: The stream or marker files are unavailable.
    """
    request = completion(port, model, "Continue counting: one, two, three,", 1024, True)
    started = directory / "stream-started"
    stopped = directory / "server-stopped"
    after = finished = False
    with urllib.request.urlopen(request, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                if after and finished:
                    return
                raise RuntimeError(
                    "Stream did not finish normally with text after shutdown"
                )
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(event["error"])
            for choice in event["choices"]:
                if choice.get("finish_reason") is not None:
                    finished = choice["finish_reason"] in ("length", "stop")
                if choice.get("text"):
                    if stopped.exists():
                        after = True
                    elif not started.exists() and not finished:
                        started.touch()
    raise RuntimeError("Missing stream completion marker")


if __name__ == "__main__":
    fault_dir, engine_port, model_id = sys.argv[1:]
    with ThreadPoolExecutor(max_workers=1) as executor:
        load = executor.submit(batch, int(engine_port), model_id, "fault")
        verify_stream(Path(fault_dir), int(engine_port), model_id)
        load.result()
    batch(int(engine_port), model_id, "offline")
