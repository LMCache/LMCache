#!/usr/bin/env bash
# Test LMCache fault tolerance: verify vLLM requests complete after
# the LMCache MP server is killed mid-flight.
#
# Flow:
#   1. Run a warmup bench (measures baseline timing)
#   2. Run bench again, killing LMCache server mid-flight
#   3. Run bench fully without LMCache server
#   4. Verify all prompts completed in every phase
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../../.." && pwd)"

source "${REPO_ROOT}/.buildkite/k3_tests/common_scripts/helpers.sh"
source "${SCRIPT_DIR}/../verification/l1-round-trip-verification.sh"

# Configuration (inherited from run-mp-test.sh)
export VLLM_PORT="${VLLM_PORT:-8000}"
export MODEL="${MODEL:-Qwen/Qwen3-14B}"
export BUILD_ID="${BUILD_ID:-local_$$}"
RESULTS_DIR="${RESULTS_DIR:-/tmp/lmcache_ci_results_${BUILD_ID}}"
export LMCACHE_PORT="${LMCACHE_PORT:-6555}"

# Bench parameters
NUM_PROMPTS="${NUM_PROMPTS:-50}"
RANDOM_INPUT_LEN="${RANDOM_INPUT_LEN:-10000}"
# A single random token can decode to whitespace even on a successful request.
RANDOM_OUTPUT_LEN="${RANDOM_OUTPUT_LEN:-8}"
RANDOM_SEED="${RANDOM_SEED:-42}"

export CPU_BUFFER_SIZE="${CPU_BUFFER_SIZE:-80}"
export MAX_WORKERS="${MAX_WORKERS:-4}"

# Output directory
FT_DIR="$RESULTS_DIR/fault_tolerance"
mkdir -p "$FT_DIR"

echo "=== Fault Tolerance Test ==="
echo "Model: $MODEL"
echo "vLLM Port: $VLLM_PORT"
echo "LMCache Port: $LMCACHE_PORT"
echo "Bench: $NUM_PROMPTS prompts, input_len=$RANDOM_INPUT_LEN, output_len=$RANDOM_OUTPUT_LEN"
echo "Results dir: $FT_DIR"
echo ""

# ── Step 0: Restart LMCache + vLLM with fresh state ─────────
# Previous steps may have left processes in an unknown state.
# Restart both so vLLM registers its GPU context with the new server.
echo "============================================"
echo "=== Preparing LMCache + vLLM ==="
echo "============================================"

PID_FILE="${MP_TEST_PID_FILE:-/tmp/lmcache_mp_pids_${BUILD_ID}}"

if [[ "${FT_REUSE_SERVICES:-0}" != "1" ]]; then
    # The launcher is a separate shell, so these PIDs are not our children.
    # Poll their termination rather than using shell wait before reusing ports.
    OLD_PIDS=()
    if [ -f "$PID_FILE" ]; then
        mapfile -t OLD_PIDS < "$PID_FILE"
    fi
    service_pids=()
    for pid in "${OLD_PIDS[@]:0:2}"; do
        if [[ -n "$pid" ]]; then
            service_pids+=("$pid")
        fi
    done
    if ! python3 "${SCRIPT_DIR}/../../stop-processes.py" "${service_pids[@]}" \
        --ports "$LMCACHE_PORT" 8080 "$VLLM_PORT"; then
        echo "FAIL: Previous LMCache + vLLM processes did not release their ports"
        exit 1
    fi

    export VLLM_KV_LOAD_FAILURE_POLICY=recompute
    launch_status=0
    LAUNCH_BASELINE=false "${SCRIPT_DIR}/../../launch-processes.sh" || launch_status=$?
    # The comprehensive runner still owns its existing baseline server.
    if [ "${#OLD_PIDS[@]}" -gt 2 ]; then
        printf '%s\n' "${OLD_PIDS[@]:2}" >> "$PID_FILE"
    fi
    if [ "$launch_status" -ne 0 ]; then
        echo "FAIL: Could not restart LMCache + vLLM"
        exit 1
    fi
    if ! LAUNCH_BASELINE=false "${SCRIPT_DIR}/../../wait-for-servers.sh"; then
        echo "FAIL: Restarted vLLM failed to become ready"
        exit 1
    fi
    echo ""

fi

# ── Helpers ──────────────────────────────────────────────────

run_bench() {
    local description="$1"
    local result_file="$2"
    local check_each_output="${3:-0}"
    local -a detail_args=()
    if [[ "$check_each_output" == "1" ]]; then
        detail_args=(--save-detailed)
    fi

    echo ""
    echo "--- $description ---"

    if ! vllm bench serve \
        --seed "$RANDOM_SEED" \
        --port "$VLLM_PORT" \
        --model "$MODEL" \
        --dataset-name random \
        --random-input-len "$RANDOM_INPUT_LEN" \
        --random-output-len "$RANDOM_OUTPUT_LEN" \
        --num-prompts "$NUM_PROMPTS" \
        --request-rate "${FT_REQUEST_RATE:-inf}" \
        --ignore-eos \
        --backend openai \
        --endpoint /v1/completions \
        --result-dir "$FT_DIR" \
        --result-filename "$result_file" \
        --save-result "${detail_args[@]}"; then
        return 1
    fi

    local completed
    completed=$(python3 - "$FT_DIR/$result_file" "$check_each_output" <<'PYRESULT'
import json
import sys

with open(sys.argv[1]) as f:
    data = json.load(f)
completed = data.get('completed', 0)
if data.get('total_output_tokens', 0) <= 0:
    raise SystemExit('No generated tokens in benchmark result')
if sys.argv[2] == '1':
    output_lengths = data.get('output_lens')
    if not isinstance(output_lengths, list) or len(output_lengths) != completed:
        raise SystemExit('Expected one output token count per completed request')
    if any(not isinstance(length, int) or length <= 0 for length in output_lengths):
        raise SystemExit('Every completed request must generate tokens')
    generated_texts = data.get('generated_texts')
    if not isinstance(generated_texts, list) or len(generated_texts) != completed:
        raise SystemExit('Expected one generated text entry per completed request')
    if any(not isinstance(text, str) or not text.strip() for text in generated_texts):
        raise SystemExit('Every completed request must return non-blank text')
print(completed)
PYRESULT
) || return 1

    echo "$description: $completed / $NUM_PROMPTS completed"

    if [ "$completed" -ne "$NUM_PROMPTS" ]; then
        echo "FAIL: Expected $NUM_PROMPTS completed, got $completed"
        return 1
    fi

    echo "PASS: All $NUM_PROMPTS prompts completed"
    return 0
}

get_lmcache_pid() {
    local pid_file="$PID_FILE"
    if [[ -f "$pid_file" ]]; then
        head -1 "$pid_file"
    fi
}

# ── Step 1: Warmup bench ─────────────────────────────────────
echo "============================================"
echo "=== Fault Tolerance Step 1: Warmup bench ==="
echo "============================================"

if ! run_bench "Warmup (with LMCache)" "ft_warmup.json"; then
    echo "FAIL: Warmup bench failed"
    exit 1
fi

# Warmup fills the cache, so the next benchmark can finish much faster.
# Time the fault from observed inference with a short default delay.
KILL_DELAY="${FT_KILL_DELAY:-1}"
echo "Fault injection will wait ${KILL_DELAY}s after inference is first observed."

curl -fsS --max-time 10 "http://localhost:${LMCACHE_HTTP_PORT:-8080}/status" \
    > "$FT_DIR/registrations.json" || exit 1

# ── Step 2: Bench with mid-flight LMCache kill ───────────────
echo ""
echo "============================================"
echo "=== Fault Tolerance Step 2: Mid-flight kill ==="
echo "============================================"

LMCACHE_PID=$(get_lmcache_pid)
if [ -z "$LMCACHE_PID" ] || ! kill -0 "$LMCACHE_PID" 2>/dev/null; then
    echo "FAIL: LMCache server not running (PID=$LMCACHE_PID)"
    exit 1
fi

echo "LMCache server PID: $LMCACHE_PID"

PROBE_PROMPT="$FT_DIR/ft_midflight_prompt.txt"
ENGINE_PORT="$VLLM_PORT" l1_round_trip_build_prompt "$PROBE_PROMPT" \
    "Continue this explanation." 4 "${CHUNK_SIZE:-}" "$BUILD_ID fault tolerance" || exit 1

# Start bench in background
run_bench "Mid-flight kill" "ft_midflight.json" 1 &
BENCH_PID=$!

# Start the delay when benchmark inference is first observed, then track one stream.
python3 - "$VLLM_PORT" "$BENCH_PID" "$LMCACHE_PID" "$KILL_DELAY" "$MODEL" \
    "${SCRIPT_DIR}/../../stop-processes.py" "$PID_FILE" \
    "$LMCACHE_PORT" "${LMCACHE_HTTP_PORT:-8080}" "$PROBE_PROMPT" <<'PYWAIT' || exit 1
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

port, bench_pid, lmcache_pid, delay, model, stop_script, pid_file, request_port, http_port, prompt_file = sys.argv[1:]
url = f"http://localhost:{port}/metrics"


def running_requests():
    with urllib.request.urlopen(url, timeout=5) as response:
        lines = response.read().decode().splitlines()
    return sum(float(line.rsplit(" ", 1)[1]) for line in lines
               if line.startswith("vllm:num_requests_running{"))


deadline = time.monotonic() + 120
delay_elapsed = False
while time.monotonic() < deadline:
    try:
        os.kill(int(bench_pid), 0)
    except ProcessLookupError:
        raise SystemExit("Benchmark finished before fault injection")
    try:
        running = running_requests()
    except (urllib.error.URLError, TimeoutError):
        running = 0
    if running > 0:
        if delay_elapsed:
            break
        time.sleep(float(delay))
        delay_elapsed = True
        deadline = time.monotonic() + 120
        continue
    time.sleep(0.05)
else:
    raise SystemExit("No active inference observed for fault injection")

probe = urllib.request.Request(
    f"http://localhost:{port}/v1/completions",
    data=json.dumps({
        "model": model,
        "prompt": Path(prompt_file).read_text(encoding="utf-8"),
        "max_tokens": 512,
        "ignore_eos": True,
        "stream": True,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
stop = None
chunks_before_shutdown = 0
chunks_after_shutdown = 0
finished = False
try:
    # The probe shares the engine with the benchmark's long prefills.
    # On XPU, those requests can delay its first SSE text past 120 seconds.
    with urllib.request.urlopen(probe, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[len(b"data:"):].strip()
            if payload == b"[DONE]":
                if chunks_after_shutdown and finished:
                    break
                raise SystemExit(
                    "Tracked request did not complete with text after LMCache shutdown "
                    f"(text chunks before confirmation: {chunks_before_shutdown}, "
                    f"after: {chunks_after_shutdown}, "
                    f"stop exit: {stop.poll() if stop is not None else 'not started'}, "
                    f"normal finish: {finished})"
                )
            event = json.loads(payload)
            if "error" in event:
                raise SystemExit(f"Tracked request failed: {event['error']}")
            for choice in event.get("choices", []):
                if choice.get("finish_reason") is not None:
                    finished = choice["finish_reason"] in ("stop", "length")
                if not choice.get("text"):
                    continue
                if stop is not None and stop.poll() == 0:
                    chunks_after_shutdown += 1
                    continue
                chunks_before_shutdown += 1
                if stop is None:
                    # This is a fault injection. Bound graceful shutdown so a
                    # fast decoder still has time to emit text after process
                    # exit and port release have both been verified.
                    stop = subprocess.Popen([
                        sys.executable, stop_script, lmcache_pid,
                        "--timeout", "1", "--ports", request_port, http_port,
                    ])
        else:
            raise SystemExit("Tracked request stream ended without a completion marker")
finally:
    if stop is not None:
        if stop.wait() != 0:
            raise SystemExit("LMCache did not release its ports")
        path = Path(pid_file)
        _, _, remaining = path.read_text().partition("\n")
        path.write_text("\n" + remaining)

print(
    "Tracked vLLM request generated before and after LMCache shutdown and completed "
    f"(text chunks before confirmation: {chunks_before_shutdown}, "
    f"after: {chunks_after_shutdown})",
    flush=True,
)
PYWAIT

# Wait for bench to finish
echo "Waiting for bench to complete..."
if ! wait "$BENCH_PID"; then
    echo "FAIL: Bench did not complete after mid-flight LMCache kill."
    echo "--- vLLM log (last 50 lines) ---"
    tail -50 "/tmp/build_${BUILD_ID}_vllm.log" 2>/dev/null || true
    exit 1
fi

# ── Step 3: Bench fully without LMCache server ───────────────
echo ""
echo "============================================"
echo "=== Fault Tolerance Step 3: Without LMCache ==="
echo "============================================"

if ! run_bench "Without LMCache" "ft_without_lmcache.json" 1; then
    echo "FAIL: Bench failed without LMCache server."
    echo "--- vLLM log (last 50 lines) ---"
    tail -50 "/tmp/build_${BUILD_ID}_vllm.log" 2>/dev/null || true
    exit 1
fi

# ── Summary ──────────────────────────────────────────────────
echo ""
echo "============================================"
echo "=== Fault Tolerance Test PASSED ==="
echo "============================================"

warmup_completed=$(python3 -c "import json; print(json.load(open('$FT_DIR/ft_warmup.json'))['completed'])")
warmup_duration=$(python3 -c "import json; print(f\"{json.load(open('$FT_DIR/ft_warmup.json'))['duration']:.1f}\")")
midflight_completed=$(python3 -c "import json; print(json.load(open('$FT_DIR/ft_midflight.json'))['completed'])")
midflight_duration=$(python3 -c "import json; print(f\"{json.load(open('$FT_DIR/ft_midflight.json'))['duration']:.1f}\")")
without_completed=$(python3 -c "import json; print(json.load(open('$FT_DIR/ft_without_lmcache.json'))['completed'])")
without_duration=$(python3 -c "import json; print(f\"{json.load(open('$FT_DIR/ft_without_lmcache.json'))['duration']:.1f}\")")

echo "  Warmup (with LMCache):  $warmup_completed/$NUM_PROMPTS in ${warmup_duration}s"
echo "  Mid-flight kill:        $midflight_completed/$NUM_PROMPTS in ${midflight_duration}s"
echo "  Without LMCache:        $without_completed/$NUM_PROMPTS in ${without_duration}s"
echo ""
