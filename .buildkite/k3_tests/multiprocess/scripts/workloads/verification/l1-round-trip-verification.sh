#!/usr/bin/env bash
# Shared L1 round-trip request and verification helpers.
# Callers provide the standard workload variables and source an engine adapter
# that implements engine_clear_local_cache().

l1_round_trip_build_prompt() {
    local prompt_file="$1"
    local prompt_suffix="$2"

    python3 - "$prompt_file" "$prompt_suffix" "${3:-80}" "${4:-}" "${5:-}" \
        "${ENGINE_PORT:-}" "${MODEL:-}" <<'PYEOF' || return 1
import json
import sys
import urllib.request

prompt_file, prompt_suffix, repetitions, chunk_size, prefix, port, model = sys.argv[1:]
paragraph = (
    "The poll() system call waits for one of a set of file descriptors to "
    "become ready to perform I/O. The set of file descriptors to be monitored "
    "is specified in the fds argument, which is an array of pollfd structures. "
    "The caller should specify the number of items in the fds array in nfds. "
    "The timeout argument specifies the number of milliseconds that poll() "
    "should block waiting for a file descriptor to become ready. The call will "
    "block until either a file descriptor becomes ready, the call is "
    "interrupted by a signal handler, or the timeout expires. "
)
prefix = prefix + "\n" if prefix else ""
body = paragraph * int(repetitions)

if chunk_size:
    chunk_size = int(chunk_size)
    if chunk_size <= 0:
        raise SystemExit("CHUNK_SIZE must be positive")

    def token_count(body):
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/tokenize",
            data=json.dumps({"model": model, "prompt": prefix + body + prompt_suffix}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)["count"]

    # Leave one trailing token beyond the full cacheable chunk.
    minimum = chunk_size + 1
    count = token_count(body)
    if count < minimum:
        low = len(body)
        while count < minimum:
            body += body
            next_count = token_count(body)
            if next_count <= count:
                raise SystemExit("Tokenizer stopped reporting growth before a full chunk")
            count = next_count
        # Trim the expanded body to leave room in the engine context.
        high = len(body)
        while high - low > 1:
            middle = (low + high) // 2
            if token_count(body[:middle]) >= minimum:
                high = middle
            else:
                low = middle
        body = body[:high]

with open(prompt_file, "w", encoding="utf-8") as output:
    output.write(prefix + body + prompt_suffix)
PYEOF
    echo "Prompt built ($(wc -w < "$prompt_file") words)."
    echo ""
}

l1_round_trip_send_completion() {
    local out_file="$1"
    local run_name="$2"

    echo "=== Sending completion ($run_name) on port $ENGINE_PORT ==="
    python3 - "$ENGINE_PORT" "$MODEL" "$PROMPT_FILE" "$MAX_TOKENS" \
        "$out_file" "${COMPLETION_TIMEOUT:-600}" <<'PYEOF' || return 1
import json
import sys
import urllib.request

port, model, prompt_file, max_tokens, out_file, timeout = sys.argv[1:7]
with open(prompt_file, encoding="utf-8") as prompt_input:
    prompt = prompt_input.read()
body = json.dumps(
    {
        "model": model,
        "prompt": prompt,
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
        "seed": 0,
    }
).encode()
request = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/completions",
    data=body,
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=int(timeout)) as response:
    data = json.load(response)
text = data["choices"][0]["text"]
if not text.strip() or data["usage"]["completion_tokens"] <= 0:
    raise SystemExit("Completion returned no generated text")
with open(out_file, "w", encoding="utf-8") as output:
    output.write(text)
print(f"  generated {len(text)} chars")
PYEOF
    echo "$run_name completed"
    echo ""
}

l1_round_trip_count_retrieves() {
    local count

    if [[ ! -f "$LMCACHE_LOG" ]]; then
        echo 0
        return 0
    fi
    count=$(grep -c "Retrieved" "$LMCACHE_LOG" 2>/dev/null || true)
    echo "${count:-0}"
}

l1_round_trip_run() {
    local test_name="$1"
    local retrieves_before
    local retrieves_after
    local failed=0

    if ! declare -F engine_clear_local_cache >/dev/null; then
        echo "The ${ENGINE_NAME:-inference engine} adapter cannot clear its local cache." \
            >&2
        return 1
    fi

    l1_round_trip_send_completion "$OUT_A" "cold run"

    echo "Waiting ${STORE_DRAIN_SECONDS}s for LMCache stores to drain..."
    sleep "$STORE_DRAIN_SECONDS"
    retrieves_before=$(l1_round_trip_count_retrieves)

    echo "=== Clearing ${ENGINE_NAME:-inference engine} local prefix cache" \
        "(LMCache preserved) ==="
    engine_clear_local_cache "$ENGINE_PORT"
    echo "Local prefix cache cleared."
    echo ""

    l1_round_trip_send_completion "$OUT_B" "LMCache retrieve run"
    retrieves_after=$(l1_round_trip_count_retrieves)

    echo "============================================"
    echo "=== Verifying ${test_name} correctness ==="
    echo "============================================"
    echo "LMCache retrieves logged: before=${retrieves_before}, after=${retrieves_after}"

    if cmp -s "$OUT_A" "$OUT_B"; then
        echo "PASS: ${ENGINE_NAME:-inference engine} cold-run and" \
            "LMCache-retrieve outputs are identical."
    else
        echo "FAILED: outputs differ between the cold run and the LMCache-served run."
        echo "--- ${ENGINE_NAME:-Inference engine} cold run (first 400 chars) ---"
        head -c 400 "$OUT_A"
        echo ""
        echo "--- LMCache retrieve run (first 400 chars) ---"
        head -c 400 "$OUT_B"
        echo ""
        failed=1
    fi

    if ((retrieves_after <= retrieves_before)); then
        echo "FAILED: LMCache served no retrieves during the retrieve run"
        echo "        (before=${retrieves_before}, after=${retrieves_after}); the"
        echo "        comparison would be vacuous."
        failed=1
    fi

    if ((failed != 0)); then
        return 1
    fi

    echo ""
    echo "============================================"
    echo "=== ${test_name} test passed ==="
    echo "  outputs identical; LMCache served" \
        "$((retrieves_after - retrieves_before)) retrieves."
    echo "============================================"
}

l1_round_trip_metric() {
    python3 - "$LMCACHE_HTTP_PORT" "$1" <<'PY'
import sys
import urllib.request

port, metric = sys.argv[1:]
with urllib.request.urlopen(f"http://localhost:{port}/metrics", timeout=10) as response:
    lines = response.read().decode().splitlines()
# OTel exports a counter only after its first measurement.
values = [float(line.rsplit(" ", 1)[1]) for line in lines
          if line.split("{", 1)[0].split(" ", 1)[0] == metric]
print(int(sum(values)))
PY
}

l1_round_trip_verify_cache_service() {
    local phase="$1"
    local writes_before writes_after reads_before reads_after
    local loaded_before loaded_after deadline
    local output_status=""
    writes_before=$(l1_round_trip_metric lmcache_mp_l1_write_chunks_total) || return 1
    l1_round_trip_send_completion "$OUT_A" "$phase store" || return 1
    deadline=$((SECONDS + 30))
    while :; do
        writes_after=$(l1_round_trip_metric lmcache_mp_l1_write_chunks_total) || return 1
        if ((writes_after > writes_before)); then break; fi
        if ((SECONDS >= deadline)); then
            echo "FAIL: $phase produced no completed L1 writes"
            return 1
        fi
        sleep 1
    done
    engine_clear_local_cache "$ENGINE_PORT" || return 1
    reads_before=$(l1_round_trip_metric lmcache_mp_l1_read_chunks_total) || return 1
    loaded_before=$(l1_round_trip_metric lmcache_mp_num_chunks_loaded_total) || return 1
    l1_round_trip_send_completion "$OUT_B" "$phase hit/retrieve" || return 1
    reads_after=$(l1_round_trip_metric lmcache_mp_l1_read_chunks_total) || return 1
    loaded_after=$(l1_round_trip_metric lmcache_mp_num_chunks_loaded_total) || return 1
    if ((reads_after <= reads_before || loaded_after <= loaded_before)); then
        echo "FAIL: $phase did not retrieve cached KV"
        return 1
    fi
    if [[ "${RR_COMPARE_COMPLETIONS:-1}" != "0" ]]; then
        if ! cmp -s "$OUT_A" "$OUT_B"; then
            echo "FAIL: $phase outputs differ after retrieving cached KV"
            return 1
        fi
        output_status="; outputs identical"
    fi
    printf '%s: write_chunks_delta=%s read_chunks_delta=%s loaded_chunks_delta=%s%s\n' \
        "$phase" "$((writes_after - writes_before))" "$((reads_after - reads_before))" \
        "$((loaded_after - loaded_before))" "$output_status"
}
