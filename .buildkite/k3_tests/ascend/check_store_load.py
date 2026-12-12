# SPDX-License-Identifier: Apache-2.0
"""Check that vLLM stores one LMCache chunk and loads it back.

Sends one short completion to the baseline server, then the same prompt twice
to the LMCache server. The prompt is longer than one 256-token chunk. vLLM
prefix caching is off, so the second call can only skip prefill by reading
the chunk the first call wrote.

Fails unless L1 write and read counters increase and both completions match.

Usage: python check_store_load.py MODEL
"""

# Standard
import json
import sys
import time
import urllib.request

BASELINE_PORT = 9000
LMCACHE_PORT = 8000
METRICS_URL = "http://127.0.0.1:7555/metrics"
# Longer than the server chunk size (256). Only a full prompt chunk is stored.
PROMPT = "The lighthouse keeper logged the tide. " * 80


def _get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return resp.read().decode()


def _complete(port: int, model: str, text: str) -> str:
    body = json.dumps(
        {"model": model, "prompt": text, "max_tokens": 8, "temperature": 0}
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode())["choices"][0]["text"]


def _metric(name: str) -> int:
    total = 0.0
    for line in _get(METRICS_URL).splitlines():
        if line.startswith(name + " ") or line.startswith(name + "{"):
            total += float(line.rsplit(" ", 1)[1])
    return int(total)


def _wait_increase(name: str, base: int) -> int:
    deadline = time.monotonic() + 60
    while True:
        increase = _metric(name) - base
        if increase > 0 or time.monotonic() >= deadline:
            return increase
        time.sleep(0.5)


def main() -> None:
    if len(sys.argv) != 2 or not sys.argv[1]:
        raise SystemExit("usage: check_store_load.py MODEL")
    model = sys.argv[1]

    print("baseline", _complete(BASELINE_PORT, model, "Hello")[:180])
    writes = _metric("lmcache_mp_l1_write_chunks_total")
    first = _complete(LMCACHE_PORT, model, PROMPT)
    stored = _wait_increase("lmcache_mp_l1_write_chunks_total", writes)
    print(f"first: {first[:180]!r}; L1 chunks written: {stored}")
    if stored < 1:
        raise SystemExit("first request stored nothing into LMCache")
    reads = _metric("lmcache_mp_l1_read_chunks_total")
    second = _complete(LMCACHE_PORT, model, PROMPT)
    read = _wait_increase("lmcache_mp_l1_read_chunks_total", reads)
    print(f"second: {second[:180]!r}; L1 chunks read: {read}")
    if read < 1:
        raise SystemExit("second request did not hit LMCache")
    if first != second:
        raise SystemExit("completion changed after the LMCache hit")


if __name__ == "__main__":
    main()
