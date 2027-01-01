# SPDX-License-Identifier: Apache-2.0
"""Compare a vLLM native prefix-cache hit with an LMCache hit in CPU E2E.

A cold prefill computes every prompt token, while a cache hit computes only
the suffix after the cached prefix. CPU attention can reduce those two shapes
in a different floating-point order, so their greedy output may differ even
when the cached KV is byte-identical (vllm-project/vllm#71327). Two hits that
reuse the same prefix compute the same suffix, so this test runs three stages:

1. A cold request populates both caches and must miss both.
2. The second request hits the native prefix cache alone and is the reference.
3. After a reset of the native cache only, the third request must restore the
   same prefix from LMCache and reproduce the reference token IDs,
   selected-token logprobs and top-k candidate logprobs exactly.

The staging follows
.buildkite/k3_tests/multiprocess/scripts/workloads/vllm/hma_bit_correctness.py
without its GPU, tokenizer and multi-group requirements. The prompt is the one
that diverged between cold and hit in Buildkite build #7189.
"""

# Standard
from collections.abc import Callable
from dataclasses import dataclass
import argparse
import json
import time
import urllib.request

_PARAGRAPH = (
    "The poll() system call waits for one of a set of file descriptors to "
    "become ready to perform I/O. The set of file descriptors to be monitored "
    "is specified in the fds argument, which is an array of pollfd structures. "
    "The caller should specify the number of items in the fds array in nfds. "
    "The timeout argument specifies the number of milliseconds that poll() "
    "should block waiting for a file descriptor to become ready. The call will "
    "block until either a file descriptor becomes ready, the call is "
    "interrupted by a signal handler, or the timeout expires. "
)
# 498 facebook/opt-125m tokens, so both caches reuse three 128-token chunks.
BUILDKITE_7189_PROMPT = (
    "01a234e1-0a89-459f-aa1d-07d683eaef2f after_restart\n"
    + _PARAGRAPH * 4
    + "after_restart"
)
OUTPUT_TOKENS = 32
# vLLM serves at most 20 candidates per position unless --max-logprobs is set.
TOP_LOGPROBS = 20
_NATIVE_HITS = "vllm:prefix_cache_hits_total"
_LMCACHE_LOADED = "lmcache_mp_num_chunks_loaded_total"
_LMCACHE_STORED = "lmcache_mp_l1_write_chunks_total"


@dataclass(frozen=True)
class Result:
    """One greedy completion and the prefix tokens each cache served for it.

    Top-logprob keys are token IDs, encoded by vLLM as ``token_id:<id>``.
    """

    prompt_tokens: int
    token_ids: list[int]
    logprobs: list[float]
    top_logprobs: list[dict[str, float]]
    native_hit_tokens: int
    lmcache_hit_tokens: int


def _describe_hits(result: Result) -> str:
    """Format hit counts the way the stage log and the error messages print them."""
    return (
        f"native hit={result.native_hit_tokens}, "
        f"LMCache hit={result.lmcache_hit_tokens}"
    )


def _post(url: str, body: dict[str, object], timeout: float) -> bytes:
    """POST ``body`` as JSON and return the raw response body.

    ``timeout`` is the socket timeout in seconds; a server that stays silent
    for longer raises ``TimeoutError``. An unreachable server or an HTTP error
    status propagates as ``urllib.error.URLError``.
    """
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _scrape(base_url: str, counter: str) -> int:
    """Sum one Prometheus counter over all of its label sets."""
    with urllib.request.urlopen(f"{base_url}/metrics", timeout=10) as response:
        lines = response.read().decode().splitlines()
    return sum(
        int(float(line.rsplit(" ", 1)[1]))
        for line in lines
        if line.partition("{")[0].partition(" ")[0] == counter
    )


def _wait_for(done: Callable[[], bool], failure: str) -> None:
    """Poll ``done`` every half second until it returns true.

    Raises:
        ValueError: With ``failure`` as its message, if ``done`` is still
            false once 30 seconds have passed.
    """
    deadline = time.monotonic() + 30
    while not done():
        if time.monotonic() > deadline:
            raise ValueError(failure)
        time.sleep(0.5)


def _reset_native_cache(vllm_url: str) -> None:
    """Reset only the native prefix cache, keeping the LMCache entries."""
    # vLLM refuses the reset while a block is still held by an in-flight offload.
    _wait_for(
        lambda: json.loads(
            _post(f"{vllm_url}/reset_prefix_cache?reset_external=false", {}, 30)
        )["success"]
        is True,
        "vLLM native prefix-cache reset failed",
    )


def _complete(
    vllm_url: str,
    lmcache_url: str,
    body: dict[str, object],
    chunk_size: int,
    stage: str,
    awaited: tuple[int, int],
) -> Result:
    """Send one completion and measure the prefix tokens each cache served.

    Each hit length is the change of a server-wide counter across the request,
    so no other request may run on either server meanwhile. Both servers can
    publish a request's statistics after its HTTP response, so the counters
    are read one second after the response at the earliest, and then every
    half second for up to 30 seconds while a count is below ``awaited``. A
    count that never arrives is returned as read.

    Args:
        vllm_url: vLLM base URL.
        lmcache_url: LMCache HTTP base URL.
        body: Completion request that asks for OUTPUT_TOKENS tokens with
            TOP_LOGPROBS candidates each and for token IDs in the response.
        chunk_size: LMCache chunk size, which converts loaded chunks to tokens.
        stage: Stage name, which the error for an incomplete response cites.
        awaited: (native, LMCache) hit tokens this stage should reach. A zero
            is not waited for, so (0, 0) reads the counters once.

    Returns:
        The generated tokens, their logprobs and the per-cache hit lengths.

    Raises:
        ValueError: If the response does not hold OUTPUT_TOKENS tokens, each
            with a logprob and TOP_LOGPROBS candidates.
        urllib.error.URLError: If a vLLM or LMCache endpoint fails.
    """
    native_before = _scrape(vllm_url, _NATIVE_HITS)
    loaded_before = _scrape(lmcache_url, _LMCACHE_LOADED)
    data = json.loads(_post(f"{vllm_url}/v1/completions", body, 600))
    choice = data["choices"][0]
    token_ids = choice["token_ids"]
    logprobs = choice["logprobs"]["token_logprobs"]
    top_logprobs = choice["logprobs"]["top_logprobs"]
    if not (
        len(token_ids) == len(logprobs) == len(top_logprobs) == OUTPUT_TOKENS
        and all(len(candidates) == TOP_LOGPROBS for candidates in top_logprobs)
    ):
        raise ValueError(
            f"Expected {OUTPUT_TOKENS} output tokens, each with a logprob and "
            f"{TOP_LOGPROBS} candidate logprobs, in the {stage} response"
        )
    # Engine metrics publication can lag the final HTTP response.
    time.sleep(1)
    deadline = time.monotonic() + 30
    while True:
        hits = (
            _scrape(vllm_url, _NATIVE_HITS) - native_before,
            (_scrape(lmcache_url, _LMCACHE_LOADED) - loaded_before) * chunk_size,
        )
        # A stalled runner can publish an awaited hit later still. One that
        # never arrives is left for verify_results to report with both paths.
        if time.monotonic() > deadline or all(
            hit >= count for hit, count in zip(hits, awaited, strict=True)
        ):
            return Result(
                data["usage"]["prompt_tokens"], token_ids, logprobs, top_logprobs, *hits
            )
        time.sleep(0.5)


def verify_results(
    cold: Result, native: Result, lmcache: Result, chunk_size: int
) -> None:
    """Reject wrong cache paths and any difference between the two hits.

    Both hits must reuse the same whole-chunk prefix, each from its own cache
    alone. Their token IDs, selected-token logprobs and top-k candidate
    logprobs must then match exactly at every output position, independently
    of candidate order. The cold output is not compared.

    Args:
        cold: Initial request, which must miss both caches.
        native: Reference request served by the vLLM native prefix cache.
        lmcache: Request served by LMCache after the native cache was reset,
            for the same prompt as the other two and with as many output
            positions as ``native``.
        chunk_size: Positive LMCache chunk size, equal to the vLLM block size.

    Raises:
        ValueError: If a request used the wrong cache or reused a different
            prefix length, or if the two hits differ. A wrong hit path or an
            output mismatch reports both hit paths' hit counts, and an output
            mismatch names the first differing output position and what
            differs there: the token ID, else its logprob, else the candidates.
    """
    hits = (
        f"native path: {_describe_hits(native)}; "
        f"LMCache path: {_describe_hits(lmcache)}"
    )
    # At least the final prompt token must be computed to produce logits.
    expected = (native.prompt_tokens - 1) // chunk_size * chunk_size
    if expected == 0:
        raise ValueError(
            f"A {native.prompt_tokens}-token prompt has no {chunk_size}-token "
            "chunk to reuse"
        )
    if (cold.native_hit_tokens, cold.lmcache_hit_tokens) != (0, 0):
        raise ValueError(f"Initial request was not cold: {_describe_hits(cold)}")
    if (native.native_hit_tokens, native.lmcache_hit_tokens) != (expected, 0):
        raise ValueError(
            f"Native prefix cache must reuse exactly {expected} tokens alone ({hits})"
        )
    if (lmcache.native_hit_tokens, lmcache.lmcache_hit_tokens) != (0, expected):
        raise ValueError(f"LMCache must reuse exactly {expected} tokens alone ({hits})")
    fields = (
        ("Token IDs", native.token_ids, lmcache.token_ids),
        ("Selected-token logprobs", native.logprobs, lmcache.logprobs),
        ("Top-k candidate logprobs", native.top_logprobs, lmcache.top_logprobs),
    )
    for position in range(len(native.token_ids)):
        for name, reference, actual in fields:
            if reference[position] != actual[position]:
                raise ValueError(
                    f"{name} differ at output position {position}: "
                    f"native {reference[position]}, "
                    f"LMCache {actual[position]} ({hits})"
                )


def main(
    vllm_port: int,
    lmcache_http_port: int,
    model: str,
    chunk_size: int,
) -> None:
    """Run the three stages against running vLLM and LMCache servers.

    vLLM must run in development mode with native prefix caching enabled and
    a block size equal to the LMCache chunk size.

    Args:
        vllm_port: vLLM HTTP port on localhost.
        lmcache_http_port: LMCache HTTP port on localhost.
        model: Served model name.
        chunk_size: Positive LMCache chunk size.

    Raises:
        ValueError: If a response has the wrong number of tokens, logprobs
            or candidates, a server does not settle in time, or the cache
            paths or hit outputs are wrong.
        urllib.error.URLError: If a vLLM or LMCache endpoint fails.
    """
    vllm_url = f"http://localhost:{vllm_port}"
    lmcache_url = f"http://localhost:{lmcache_http_port}"
    body = {
        "model": model,
        "prompt": BUILDKITE_7189_PROMPT,
        "max_tokens": OUTPUT_TOKENS,
        # Besides fixing the output length, min_tokens gives the request logits
        # to process, which keeps vLLM's logprob kernels on FP32 logits (see
        # --logprobs-mode in run-cpu-e2e-validation.sh).
        "min_tokens": OUTPUT_TOKENS,
        "ignore_eos": True,
        "temperature": 0,
        "seed": 0,
        "logprobs": TOP_LOGPROBS,
        "return_token_ids": True,
        # Decoded strings can collide for distinct vocabulary tokens.
        "return_tokens_as_token_ids": True,
    }
    stored_before = _scrape(lmcache_url, _LMCACHE_STORED)
    cold = _complete(vllm_url, lmcache_url, body, chunk_size, "cold", (0, 0))
    print(f"cold: {_describe_hits(cold)}", flush=True)
    # The LMCache stage needs the asynchronous store to have finished.
    chunks = (cold.prompt_tokens - 1) // chunk_size
    _wait_for(
        lambda: _scrape(lmcache_url, _LMCACHE_STORED) - stored_before >= chunks,
        "LMCache did not store the prompt's chunks",
    )
    reusable = chunks * chunk_size
    native = _complete(vllm_url, lmcache_url, body, chunk_size, "native", (reusable, 0))
    print(f"native: {_describe_hits(native)}", flush=True)
    _reset_native_cache(vllm_url)
    lmcache = _complete(
        vllm_url, lmcache_url, body, chunk_size, "lmcache", (0, reusable)
    )
    print(f"lmcache: {_describe_hits(lmcache)}", flush=True)
    verify_results(cold, native, lmcache, chunk_size)
    print(
        f"PASS: native prefix-cache and LMCache hits each reuse "
        f"{native.native_hit_tokens} tokens and match exactly in token IDs, "
        f"selected-token logprobs and top-{TOP_LOGPROBS} candidate logprobs."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-port", type=int, required=True)
    parser.add_argument("--lmcache-http-port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--chunk-size", type=int, required=True)
    args = parser.parse_args()
    main(args.vllm_port, args.lmcache_http_port, args.model, args.chunk_size)
