# SPDX-License-Identifier: Apache-2.0
"""Compare the first sampled token and logprobs on the two CPU cache paths."""

from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen
import json
import os
import sys
import time

PROMPT_HASH = "34e8f4cad254221c11380aa252efc5a8731127e768fe7615967122251a62e87d"
TRACK, PORT, MODEL, *OTHER = sys.argv[1:]
OUT = Path(os.environ["RR_7189_DIR"])
PROMPT_BYTES = Path(__file__).with_name("7189-prompt.txt").read_bytes()
assert sha256(PROMPT_BYTES).hexdigest() == PROMPT_HASH
PROMPT = PROMPT_BYTES.decode()
METRICS = {
    "write": "lmcache_mp_l1_write_chunks_total",
    "read": "lmcache_mp_l1_read_chunks_total",
    "loaded": "lmcache_mp_num_chunks_loaded_total",
}


def request(port, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request(f"http://127.0.0.1:{port}{path}", data=data)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urlopen(req, timeout=120) as response:
        return response.read()


def completion(label):
    response = json.loads(
        request(
            PORT,
            "/v1/completions",
            {
                "model": MODEL,
                "request_id": f"rr7189-{label}",
                "prompt": PROMPT,
                "max_tokens": 8,
                "temperature": 0,
                "seed": 0,
                "logprobs": 5,
                "return_token_ids": True,
                "return_tokens_as_token_ids": True,
            },
        )
    )
    choice = response["choices"][0]
    logs = choice["logprobs"]
    result = {
        "prompt_sha256": PROMPT_HASH,
        "text": choice["text"],
        "generated_token_ids": choice["token_ids"],
        "first_token_id": choice["token_ids"][0],
        "first_token_logprob": logs["token_logprobs"][0],
        "first_token_top_logprobs": logs["top_logprobs"][0],
        "token_logprobs": logs["token_logprobs"],
        "usage": response["usage"],
    }
    print(f"7189 {label} {json.dumps(result, sort_keys=True)}", flush=True)
    return result


def counters():
    lines = request(OTHER[0], "/metrics").decode().splitlines()
    result = dict.fromkeys(METRICS, 0)
    names = {name: label for label, name in METRICS.items()}
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        raw_name, value = line.rsplit(None, 1)
        label = names.get(raw_name.partition("{")[0])
        if label is not None:
            result[label] += int(float(value))
    return result


def save(name, result):
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"7189 summary {name} {json.dumps(result.get('comparison', {}))}", flush=True)


def divergence(pair):
    return pair["cold"]["generated_token_ids"] != pair["hit"]["generated_token_ids"]


def lmcache_pair(label, capture=False):
    capture_file = OUT / "capture-kv"
    if capture:
        capture_file.write_text("store")
    try:
        before = counters()
        cold = completion(f"{label}-cold")
        for _ in range(60):
            after_cold = counters()
            if after_cold["write"] > before["write"]:
                break
            time.sleep(0.5)
        else:
            raise RuntimeError(f"{label} did not record a completed KV store")
        request(PORT, "/reset_prefix_cache", {})
        if capture:
            capture_file.write_text("retrieve")
        hit = completion(f"{label}-hit")
        for _ in range(20):
            after_hit = counters()
            if all(after_hit[x] > after_cold[x] for x in ("read", "loaded")):
                break
            time.sleep(0.25)
        return {
            "cold": cold,
            "hit": hit,
            "comparison": {
                "cold_write_chunks": after_cold["write"] - before["write"],
                "cold_read_chunks": after_cold["read"] - before["read"],
                "hit_read_chunks": after_hit["read"] - after_cold["read"],
                "hit_loaded_chunks": after_hit["loaded"] - after_cold["loaded"],
            },
        }
    finally:
        capture_file.unlink(missing_ok=True)


def compare_kv():
    path = OUT / "kv-sha256.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    stores = {row["chunk"]: row for row in rows if row["direction"] == "store"}
    retrieves = {row["chunk"]: row for row in rows if row["direction"] == "retrieve"}
    sources = {row["chunk"]: row for row in rows if row["direction"] == "before_store"}
    matched = sorted(sources.keys() & stores.keys() & retrieves.keys())
    return {
        "store_chunks": sorted(stores),
        "retrieve_chunks": sorted(retrieves),
        "compared_chunks": len(matched),
        "bytes_compared": sum(sources[k]["paged_bytes"] for k in matched),
        "paged_bytes_equal": len(matched) == 3 and all(sources[k]["paged_sha256"] == retrieves[k]["paged_sha256"] for k in matched),
        "l1_bytes_equal": len(matched) == 3 and all(stores[k]["l1_sha256"] == retrieves[k]["l1_sha256"] for k in matched),
        "retrieve_skipped_tokens": {k: retrieves[k]["skip_tokens"] for k in matched},
    }


if TRACK == "native":
    pair = {"cold": completion("native-cold"), "hit": completion("native-hit")}
    cold, hit = (pair[key]["usage"].get("prompt_tokens_details") or {} for key in ("cold", "hit"))
    pair["comparison"] = {
        "cold_cached_tokens": cold.get("cached_tokens", 0),
        "hit_cached_tokens": hit.get("cached_tokens", 0),
        "generation_diverged": divergence(pair),
    }
    save("native", pair)
elif TRACK == "dev":
    request(PORT, "/reset_prefix_cache?reset_external=true", {})
    pair = lmcache_pair(TRACK)
    pair["comparison"]["generation_diverged"] = divergence(pair)
    save(TRACK, pair)
    assert not divergence(pair), "The fixed prompt diverged with split-KV disabled"
    assert pair["comparison"]["hit_read_chunks"] == 3 and pair["comparison"]["hit_loaded_chunks"] == 3
else:
    pair = lmcache_pair("lmcache")
    pair["comparison"]["generation_diverged"] = divergence(pair)
    save("lmcache", pair)
    native = json.loads((OUT / "native.json").read_text())
    if (
        native["comparison"]["hit_cached_tokens"] == 384
        and not divergence(native)
        and divergence(pair)
        and pair["comparison"]["hit_read_chunks"] == 3
    ):
        request(PORT, "/reset_prefix_cache?reset_external=true", {})
        checked = lmcache_pair("lmcache-byte-check", capture=True)
        checked["comparison"].update(compare_kv())
        checked["comparison"]["generation_diverged"] = divergence(checked)
        save("kv-comparison", checked)
