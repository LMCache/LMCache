#!/usr/bin/env bash
# Verify recovery on the same engine: re-registration, write volume, and retrieve.
set -o pipefail

COMMON_WORKLOAD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${COMMON_WORKLOAD_DIR}/../helpers.sh"
source "${COMMON_WORKLOAD_DIR}/../verification/l1-round-trip-verification.sh"

LMCACHE_PORT="${LMCACHE_PORT:-6555}"
LMCACHE_HTTP_PORT="${LMCACHE_HTTP_PORT:-8080}"
NUM_REQUESTS="${RR_NUM_REQUESTS:-100}"
REQUEST_LEN="${RR_REQUEST_LEN:-5000}"
KV_CACHE_VOLUME="${RR_KV_CACHE_VOLUME:-5}"
RECOVER_TIMEOUT="${RR_RECOVER_TIMEOUT:-150}"
PID_FILE="${MP_TEST_PID_FILE:-/tmp/lmcache_mp_pids_${BUILD_ID}}"
OUT_DIR="$RESULTS_DIR/restart_recovery"
LMCACHE_LOG="${LMCACHE_RESTART_LOG:-/tmp/build_${BUILD_ID}_lmcache_restart.log}"
mkdir -p "$OUT_DIR"

echo "=== Restart Recovery Test ==="
echo "Model: $MODEL"
echo "${ENGINE_NAME} URL: http://localhost:${ENGINE_PORT}"
echo "LMCache HTTP URL: http://localhost:${LMCACHE_HTTP_PORT}"
echo "Bench: ${NUM_REQUESTS} requests x ${REQUEST_LEN} tokens"
echo "Recovery timeout: ${RECOVER_TIMEOUT}s"
echo ""

run_bench_round() {
    local label="$1"
    local seed=$2
    local out_subdir="$OUT_DIR/$label"
    local -a token_budget_args=()
    if [[ -n "${RR_TOKENS_PER_GB:-}" ]]; then
        token_budget_args=(--tokens-per-gb-kvcache "$RR_TOKENS_PER_GB")
    fi
    mkdir -p "$out_subdir"
    echo "--- bench round: $label ---"

    # The client-only engine environment does not include the full CLI.
    if ! "${LMCACHE_SERVER_VENV:+${LMCACHE_SERVER_VENV}/bin/}lmcache" bench engine \
        --engine-url "http://localhost:${ENGINE_PORT}" \
        --lmcache-url "http://localhost:${LMCACHE_HTTP_PORT}" \
        --workload random-prefill \
        --rp-num-requests "$NUM_REQUESTS" \
        --rp-request-length "$REQUEST_LEN" \
        --kv-cache-volume "$KV_CACHE_VOLUME" \
        "${token_budget_args[@]}" \
        --no-interactive \
        --no-csv \
        --json \
        --quiet \
        --seed $seed \
        --output-dir "$out_subdir" \
        2>&1 | tee "$out_subdir/bench.log"; then
        echo "FAIL: bench round '$label' returned non-zero (failed requests)"
        return 1
    fi

    local successful failed
    successful=$(python3 -c "import json; print(json.load(open('$out_subdir/bench_summary.json'))['results']['successful_requests'])") || return 1
    failed=$(python3 -c "import json; print(json.load(open('$out_subdir/bench_summary.json'))['results']['failed_requests'])") || return 1
    echo "$label: successful=$successful failed=$failed"
    if [ "$failed" -ne 0 ] || [ "$successful" -ne "$NUM_REQUESTS" ]; then
        echo "FAIL: '$label' completed $successful/$NUM_REQUESTS requests with $failed failures"
        return 1
    fi
    return 0
}

write_lmcache_pid() {
    python3 - "$PID_FILE" "$1" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
_, _, remaining = path.read_text().partition("\n")
path.write_text(sys.argv[2] + "\n" + remaining)
PY
}

start_lmcache() {
    if [[ -n "${MP_TEST_LMCACHE_LAUNCH_SCRIPT:-}" ]]; then
        bash "$MP_TEST_LMCACHE_LAUNCH_SCRIPT" > "$LMCACHE_LOG" 2>&1 &
    else
        local -a server_environment=()
        if [[ "${ENGINE_USE_ALL_DEVICES:-false}" != "true" ]]; then
            server_environment+=("${DEVICE_AFFINITY_VAR}=${GPU_FOR_ENGINE}")
        fi
        engine_add_lmcache_server_environment server_environment
        local -a transfer_args=(
            --supported-transfer-mode "${LMCACHE_MP_TRANSFER_MODE:-lmcache_driven}"
        )
        if [[ -n "${CHUNK_SIZE:-}" ]]; then
            transfer_args+=(--chunk-size "$CHUNK_SIZE")
        fi
        if [[ "${L1_USE_LAZY:-true}" == "false" ]]; then
            transfer_args+=(--no-l1-use-lazy)
            if [[ "${LMCACHE_MP_TRANSFER_MODE:-}" == "engine_driven" ]]; then
                transfer_args+=(--shm-name "mp_${BUILD_ID}")
            fi
        fi
        env "${server_environment[@]}" lmcache server \
            --transport "$LMCACHE_REQUEST_TRANSPORT" \
            --l1-size-gb "${CPU_BUFFER_SIZE:-80}" \
            --eviction-policy LRU --max-workers "${MAX_WORKERS:-4}" \
            --port "$LMCACHE_PORT" --http-port "$LMCACHE_HTTP_PORT" \
            "${transfer_args[@]}" > "$LMCACHE_LOG" 2>&1 &
    fi
    write_lmcache_pid "$!"
}

wait_for_registrations() {
    python3 - "$LMCACHE_HTTP_PORT" "$RECOVER_TIMEOUT" \
        "${LMCACHE_MP_TRANSFER_MODE:-lmcache_driven}" "$OUT_DIR/registrations.json" "$1" \
        "${RR_EXCLUDE_REGISTRATIONS:-}" "${RR_EXPECTED_WORKERS:-}" <<'PY'
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

port, timeout, mode, snapshot, action, excluded_snapshot, worker_count = sys.argv[1:]
if action == "snapshot" and worker_count:
    if not worker_count.isascii() or not worker_count.isdecimal() or int(worker_count) < 1:
        raise SystemExit("RR_EXPECTED_WORKERS must be a positive integer")
    expected_count = int(worker_count)
else:
    expected_count = None
key = "non_cuda_context_meta" if mode == "engine_driven" else "cache_context_meta"
if action == "recover":
    expected = set(json.loads(Path(snapshot).read_text()))
    if not expected:
        raise SystemExit("No original Worker registrations were captured")
else:
    expected = set()
excluded = set()
if excluded_snapshot:
    excluded = set(json.loads(Path(excluded_snapshot).read_text()).get(key, {}))
deadline = time.monotonic() + float(timeout)
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/status", timeout=5) as response:
            status = json.load(response)
        ids = set(status.get(key, {})) - excluded
        Path(snapshot + "." + action).write_text(json.dumps(status, indent=2))
        if action == "snapshot" and expected_count is not None and len(ids) != expected_count:
            time.sleep(1)
            continue
        if ids and (action == "snapshot" or expected <= ids):
            if action == "snapshot":
                Path(snapshot).write_text(json.dumps(sorted(ids)))
            print(f"{action}: {key}={sorted(ids)}", flush=True)
            sys.exit(0)
    except (urllib.error.URLError, TimeoutError):
        pass
    time.sleep(1)
if expected_count is not None:
    raise SystemExit(f"Timed out waiting to snapshot {expected_count} Worker registrations")
raise SystemExit(f"Timed out waiting for {action} of registrations {sorted(expected)}")
PY
}

verify_cache_service() {
    local phase="$1"
    PROMPT_FILE="$OUT_DIR/${phase}_prompt.txt"
    export OUT_A="$OUT_DIR/${phase}_cold.txt"
    export OUT_B="$OUT_DIR/${phase}_hit.txt"
    export MAX_TOKENS=8
    # A unique prefix prevents a previous workload from supplying the cold run.
    l1_round_trip_build_prompt "$PROMPT_FILE" "$phase" 4 "${CHUNK_SIZE:-}" \
        "$BUILD_ID $phase" || return 1
    l1_round_trip_verify_cache_service "$phase" || return 1
}

measure_bench_writes() {
    local label="$1" seed="$2" before after current deadline
    local drain_seconds="${STORE_DRAIN_SECONDS:-5}"
    engine_clear_local_cache "$ENGINE_PORT" || return 1
    # Give earlier requests, including the recovery probe, time to finish storing.
    before=$(l1_round_trip_metric lmcache_mp_l1_write_chunks_total) || return 1
    deadline=$((SECONDS + RECOVER_TIMEOUT))
    while :; do
        sleep "$drain_seconds" || return 1
        current=$(l1_round_trip_metric lmcache_mp_l1_write_chunks_total) || return 1
        if ((current == before)); then break; fi
        if ((SECONDS >= deadline)); then
            echo "FAIL: L1 write counter did not settle before $label"
            return 1
        fi
        before=$current
    done
    run_bench_round "$label" "$seed" || return 1
    sleep "$drain_seconds"
    after=$(l1_round_trip_metric lmcache_mp_l1_write_chunks_total) || return 1
    printf '%s\n' "$((after - before))" > "$OUT_DIR/${label}_writes.txt"
}

# CPU prepares round 1 before fault tolerance, then resumes the same outage.
if [[ "${RR_SERVER_STOPPED:-0}" != "1" ]]; then
    measure_bench_writes round1 41 || exit 1
    wait_for_registrations snapshot || exit 1
    if [[ "${RR_PREPARE_ONLY:-0}" == "1" ]]; then exit 0; fi
fi
ROUND1_WRITES=$(cat "$OUT_DIR/round1_writes.txt") || exit 1
if ((ROUND1_WRITES <= 0)); then
    echo "FAIL: round 1 produced no completed L1 writes"
    exit 1
fi

if [[ "${RR_SERVER_STOPPED:-0}" == "1" ]]; then
    python3 "${COMMON_WORKLOAD_DIR}/../../stop-processes.py" \
        --ports "$LMCACHE_PORT" "$LMCACHE_HTTP_PORT" || exit 1
else
    old_pid=$(sed -n '1p' "$PID_FILE") || exit 1
    if [[ -z "$old_pid" ]]; then
        echo "FAIL: no LMCache PID in $PID_FILE"
        exit 1
    fi
    python3 "${COMMON_WORKLOAD_DIR}/../../stop-processes.py" "$old_pid" \
        --ports "$LMCACHE_PORT" "$LMCACHE_HTTP_PORT" || exit 1
    write_lmcache_pid "" || exit 1
fi

# Allow default 10s heartbeats to time out on every adapter before recovery.
sleep "${RR_OUTAGE_SECONDS:-30}"
start_lmcache || exit 1
wait_for_registrations recover || exit 1
# Registration is visible before the Worker finishes publishing recovery.
# Wait for a real store, clearing local KV so fallback cannot hide readiness.
deadline=$((SECONDS + RECOVER_TIMEOUT))
PROMPT_FILE="$OUT_DIR/recovery_probe.txt"
l1_round_trip_build_prompt "$PROMPT_FILE" recovery 4 "${CHUNK_SIZE:-}" \
    "$BUILD_ID recovery probe" || exit 1
MAX_TOKENS=8
writes_before=$(l1_round_trip_metric lmcache_mp_l1_write_chunks_total) || exit 1
while :; do
    engine_clear_local_cache "$ENGINE_PORT" || exit 1
    l1_round_trip_send_completion "$OUT_DIR/recovery_probe_output.txt" recovery_probe || exit 1
    sleep 1
    writes_after=$(l1_round_trip_metric lmcache_mp_l1_write_chunks_total) || exit 1
    if ((writes_after > writes_before)); then break; fi
    if ((SECONDS >= deadline)); then
        echo "FAIL: Worker registered but no completed L1 writes after recovery"
        exit 1
    fi
done

measure_bench_writes round2 42 || exit 1
ROUND2_WRITES=$(cat "$OUT_DIR/round2_writes.txt") || exit 1
if ((ROUND2_WRITES <= 0 || ROUND2_WRITES * 10 < ROUND1_WRITES * 8)); then
    echo "FAIL: round 2 writes=$ROUND2_WRITES; expected >=80% of round 1=$ROUND1_WRITES"
    exit 1
fi
echo "PASS: round 2 writes=$ROUND2_WRITES >=80% of round 1=$ROUND1_WRITES"
engine_clear_local_cache "$ENGINE_PORT" || exit 1
verify_cache_service after_restart || exit 1

echo "PASS: original workers re-registered; cache store, hit and retrieve succeeded"
