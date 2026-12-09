# SPDX-License-Identifier: Apache-2.0
"""Compare Kimi-Linear TP=2 completions from local APC and LMCache."""

# Standard
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
import json
import os
import re
import time

# Third Party
from prometheus_client.parser import text_string_to_metric_families
from prometheus_client.samples import Sample
import requests

_REQUEST_SUCCESS_METRIC = "vllm:request_success_total"
_METRICS_WAIT_SECONDS = 10


@dataclass(frozen=True)
class _Completion:
    prompt_tokens: int
    token_ids: list[int]
    apc_counter: int


def _metric_samples(
    session: requests.Session, url: str, name: str, *, timeout: float = 10
) -> list[Sample]:
    """Scrape samples with the given metric name from the server at url."""
    response = session.get(f"{url}/metrics", timeout=timeout)
    response.raise_for_status()
    return [
        sample
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
        if sample.name == name
    ]


def _metric_counter(
    session: requests.Session, url: str, name: str, *, timeout: float = 10
) -> int:
    """Read a cumulative counter, summed across its label values."""
    samples = _metric_samples(session, url, name, timeout=timeout)
    if not samples:
        raise ValueError(f"Missing counter {name}")
    return int(sum(sample.value for sample in samples))


def _metric_poll_timeouts() -> Iterator[float]:
    """Yield the remaining scrape timeout for each poll, spaced one second apart."""
    deadline = time.monotonic() + _METRICS_WAIT_SECONDS
    while (remaining := deadline - time.monotonic()) > 0:
        yield remaining
        time.sleep(max(0.0, min(1.0, deadline - time.monotonic())))


def _wait_for_request_metrics(
    session: requests.Session, url: str, completed_before: int
) -> None:
    """Wait for the completion submitted after completed_before was measured."""
    completed = completed_before
    for timeout in _metric_poll_timeouts():
        completed = _metric_counter(
            session, url, _REQUEST_SUCCESS_METRIC, timeout=timeout
        )
        if completed > completed_before:
            return
    raise ValueError(
        f"Timed out waiting for vLLM request metrics after {_METRICS_WAIT_SECONDS}s: "
        f"expected {completed_before + 1} completed requests, observed {completed}"
    )


def _wait_for_restore_workers(session: requests.Session, url: str) -> set[str]:
    """Wait until at least two different workers report positive chunk loads."""
    workers: set[str] = set()
    for timeout in _metric_poll_timeouts():
        samples = _metric_samples(
            session, url, "lmcache_mp_num_chunks_loaded_total", timeout=timeout
        )
        workers = {sample.labels["worker_id"] for sample in samples if sample.value > 0}
        if len(workers) >= 2:
            return workers
    raise ValueError(
        f"Timed out waiting for LMCache worker metrics after {_METRICS_WAIT_SECONDS}s: "
        f"expected 2 workers with positive chunk loads, observed {sorted(workers)}"
    )


def _complete(
    session: requests.Session,
    url: str,
    request: dict[str, str | int | bool],
    artifact: Path,
    timeout: int,
) -> _Completion:
    """Run a completion, save its response, and read its cumulative APC hits."""
    completed_before = _metric_counter(session, url, _REQUEST_SUCCESS_METRIC)
    response = session.post(f"{url}/v1/completions", json=request, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    artifact.write_text(json.dumps(data, indent=2))
    _wait_for_request_metrics(session, url, completed_before)
    # vLLM records APC hits before incrementing request_success_total. Scrape
    # again so we cannot read the old APC count during that same update.
    return _Completion(
        data["usage"]["prompt_tokens"],
        data["choices"][0]["token_ids"],
        _metric_counter(session, url, "vllm:prefix_cache_hits_total"),
    )


def main() -> None:
    """Verify the TP=2 servers launched by kimi-linear-tp.sh.

    Raises:
        ValueError: If configuration, cache hits, or generated results are invalid.
        requests.HTTPError: If a server endpoint fails.
        OSError: If logs or artifacts cannot be accessed.
    """
    vllm = f"http://127.0.0.1:{os.environ['VLLM_PORT']}"
    lmcache = f"http://127.0.0.1:{os.environ['LMCACHE_HTTP_PORT']}"
    chunk_size = int(os.environ["CHUNK_SIZE"])
    max_tokens = int(os.environ["MAX_TOKENS"])
    if chunk_size <= 0 or max_tokens <= 0:
        raise ValueError("Chunk size and output token limit must be positive")

    log = Path(os.environ["LMCACHE_LOG"])
    startup_log = log.read_text()
    groups = set(re.findall(r"engine_group_idx=(\d+)", startup_log))
    if "Registered KV cache for GPU ID" not in startup_log or len(groups) < 2:
        raise ValueError("LMCache multi-group registration not confirmed")
    prompt_file = Path(os.environ["PROMPT_FILE"])
    output = prompt_file.parent
    timeout = int(os.environ.get("COMPLETION_TIMEOUT", "600"))
    drain = float(os.environ.get("STORE_DRAIN_SECONDS", "20"))
    request: dict[str, str | int | bool] = {
        "model": os.environ["MODEL"],
        "prompt": prompt_file.read_text(),
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 0,
        "logprobs": 5,
        "return_token_ids": True,
        "return_tokens_as_token_ids": True,
    }
    (output / "request.json").write_text(json.dumps(request, indent=2))
    retrieve_pattern = re.compile(r"Retrieved (\d+) tokens")
    with requests.Session() as session:
        session.trust_env = False
        cold = _complete(session, vllm, request, output / "cold.json", timeout)
        # At least the final prompt token must be computed to produce logits.
        expected = (cold.prompt_tokens - 1) // chunk_size * chunk_size
        if expected <= 0:
            raise ValueError("Prompt must have at least one reusable chunk")
        time.sleep(drain)
        apc = _complete(session, vllm, request, output / "gpu_apc.json", timeout)
        retrieves_before = retrieve_pattern.findall(log.read_text())
        if cold.apc_counter != 0 or any(int(n) for n in retrieves_before):
            raise ValueError("Expected both caches to miss cold, then only APC to hit")
        if apc.apc_counter != expected:
            raise ValueError(
                f"GPU APC must reuse exactly {expected} tokens alone, "
                f"observed {apc.apc_counter}"
            )

        reset = session.post(
            f"{vllm}/reset_prefix_cache", params={"reset_external": "false"}, timeout=60
        )
        reset.raise_for_status()
        if reset.json()["success"] is not True:
            raise ValueError("GPU prefix-cache reset failed")
        restored = _complete(session, vllm, request, output / "lmcache.json", timeout)
        if not (cold.prompt_tokens == apc.prompt_tokens == restored.prompt_tokens):
            raise ValueError("Prompt lengths differ")
        if restored.apc_counter != apc.apc_counter:
            raise ValueError("LMCache replay must complete without GPU APC hits")
        # LMCache publishes its worker counters through a separate event bus.
        workers = _wait_for_restore_workers(session, lmcache)

    # Worker counters count objects across KV groups. The log reports the
    # logical prefix length for each of the two retrieves.
    all_retrieves = retrieve_pattern.findall(log.read_text())
    retrieved = [int(n) for n in all_retrieves[len(retrieves_before) :]]
    if len(workers) != 2 or retrieved != [expected, expected]:
        raise ValueError(
            f"Expected 2 workers to restore {expected} tokens each. "
            f"Found workers {sorted(workers)} and retrieves {retrieved}"
        )
    if not all(result.token_ids for result in (cold, apc, restored)):
        raise ValueError("Expected a nonempty generation")
    if apc.token_ids != restored.token_ids:
        raise ValueError("GPU APC and LMCache token IDs differ")
    print(f"GPU APC reused {expected} tokens; LMCache retrieved {expected} per rank.")
    print("PASS: GPU APC and LMCache token IDs match exactly.")


if __name__ == "__main__":
    main()
