#!/usr/bin/env bash
# Run SGLang on the lmcache-client wheel against a server from the full lmcache.
#
# SGLang runs in the base environment (/opt/venv, installed from the
# CPython 3.12 nightly wheel by setup-sglang-client-wheel-env.sh) and gets
# only the lmcache-client wheel. The LMCache server runs from a
# second venv that holds only the full lmcache wheel and no SGLang. Both
# distributions provide the `lmcache` import namespace, so they never share an
# environment.
#
# Both wheels are built from this checkout with one version,
# 0.0.0+ci.g<revision>, unless LMCACHE_WHEEL_DIR holds prebuilt ones. That each
# is present once with the same version is checked before anything is installed.
# Two equivalent requests are sent with SGLang's local radix cache flushed in
# between; the second must report a non-zero LMCache hit (lmcache_driven only:
# the CPU-built client wheel has no lmcache.cuda_ops for engine_driven).
#
# Input: LMCACHE_WHEEL_DIR, an optional dir with one lmcache-*.whl and one
# lmcache_client-*.whl, instead of building them.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export INFERENCE_ENGINE="${INFERENCE_ENGINE:-sglang}"
source "${SCRIPT_DIR}/../helpers.sh"
source "${SCRIPT_DIR}/../verification/l1-round-trip-verification.sh"

PID_FILE="/tmp/lmcache_mp_pids_${BUILD_ID}"
WORK_DIR="/tmp/client_wheel_${BUILD_ID}"
SERVER_VENV="${WORK_DIR}/server-venv"
OUT_DIR="${RESULTS_DIR}/client_wheel"
MANIFEST="${OUT_DIR}/manifest.json"
BUILD_LOG="/tmp/build_${BUILD_ID}_client_wheel_build.log"
LMCACHE_LOG="/tmp/build_${BUILD_ID}_lmcache.log"
CPU_BUFFER_SIZE="${CPU_BUFFER_SIZE:-20}"
LMCACHE_PORT="$(find_free_port 16555)"
LMCACHE_HTTP_PORT="$(find_free_port 18580)"
ENGINE_PORT="$(find_free_port 18100)"
export LMCACHE_PORT LMCACHE_LOG ENGINE_PORT

cd "$REPO_ROOT"
rm -rf "$WORK_DIR"
mkdir -p "$WORK_DIR" "$OUT_DIR"
: > "$PID_FILE"

# Stop what this test started and fail if a port it owns is not released.
finish() {
    local status=$?
    local -a pids=()
    trap - EXIT
    mapfile -t pids < "$PID_FILE"
    engine_cleanup_processes
    if ! python3 "${MP_SCRIPT_DIR}/stop-processes.py" "${pids[@]}" \
            --ports "$ENGINE_PORT" "$LMCACHE_PORT" "$LMCACHE_HTTP_PORT"; then
        echo "FAIL: test-owned processes or ports were not released"
        status=1
    fi
    exit "$status"
}
trap finish EXIT

# Usage: check_env <python> <required dist> <forbidden dist>
# Prints the required distribution's version.
check_env() {
    "$1" -I - "$2" "$3" <<'PY'
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
import sys

required, forbidden = sys.argv[1:3]
dist = metadata.distribution(required)
try:
    metadata.distribution(forbidden)
except metadata.PackageNotFoundError:
    pass
else:
    raise SystemExit(f"FAIL: {forbidden} must not be installed next to {required}")
spec = find_spec("lmcache")
installed = dist.locate_file("lmcache/__init__.py")
if spec is None or not Path(spec.origin).samefile(str(installed)):
    raise SystemExit(f"FAIL: lmcache is not imported from {required}: {spec}")
print(dist.version)
PY
}

if [[ -n "${LMCACHE_WHEEL_DIR:-}" ]]; then
    WHEEL_DIR="$LMCACHE_WHEEL_DIR"
else
    WHEEL_DIR="${WORK_DIR}/wheels"
    REVISION="$(git rev-parse HEAD)"
    WHEEL_VERSION="0.0.0+ci.g${REVISION:0:12}"
    echo "--- :package: Building lmcache-client and lmcache ${WHEEL_VERSION}"
    . tools/ensure_rust.sh
    uv pip install build -r requirements/build.txt
    # Each build step checks its own status. Wrapping the whole block in a
    # || handler would suppress errexit inside it, letting a failed client
    # build be followed by a successful full build and go unreported.
    build_wheels() {
        # Against the pod's torch, which SGLang just installed. The client
        # wheel is the CPU build; the server needs the full wheel's CUDA ops.
        CLIENT_VERSION="$WHEEL_VERSION" .github/scripts/build_client_wheel.sh \
            "$WHEEL_DIR" --no-isolation --skip-dependency-check || return 1
        local full_src="${WORK_DIR}/full-src"
        mkdir -p "$full_src" || return 1
        git archive HEAD | tar -x -C "$full_src" || return 1
        (cd "$full_src" && \
            SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE="$WHEEL_VERSION" \
            python3 -m build --wheel --no-isolation --skip-dependency-check \
                --outdir "$WHEEL_DIR") || return 1
    }
    if ! build_wheels > "$BUILD_LOG" 2>&1; then
        echo "FAIL: building the lmcache wheels; last 100 lines of ${BUILD_LOG}:" >&2
        tail -n 100 "$BUILD_LOG" >&2
        exit 1
    fi
fi

# Exactly one wheel of each distribution, carrying one version, before either
# is installed. Wheel names are <dist>-<version>-<tags>.whl.
shopt -s nullglob
full_wheels=("${WHEEL_DIR}"/lmcache-*.whl)
client_wheels=("${WHEEL_DIR}"/lmcache_client-*.whl)
shopt -u nullglob
if ((${#full_wheels[@]} != 1 || ${#client_wheels[@]} != 1)); then
    echo "FAIL: expected one lmcache and one lmcache_client wheel in ${WHEEL_DIR}," \
        "found: ${full_wheels[*]} ${client_wheels[*]}"
    exit 1
fi
FULL_WHEEL="${full_wheels[0]}"
CLIENT_WHEEL="${client_wheels[0]}"
full_name="${FULL_WHEEL##*/}"
client_name="${CLIENT_WHEEL##*/}"
full_version="$(cut -d- -f2 <<<"$full_name")"
client_version="$(cut -d- -f2 <<<"$client_name")"
if [[ "$full_version" != "$client_version" ]]; then
    echo "FAIL: ${full_name} and ${client_name} carry different versions"
    exit 1
fi

echo "--- :python: Installing the wheels into separate environments"
TORCH_VERSION="$(python3 -c 'import torch; print(torch.__version__)')"
# The CUDA IPC path needs cupy and cuda-python, which the client wheel does
# not declare.
uv pip install "$CLIENT_WHEEL" -r requirements/cuda13_core.txt
uv venv --python "$(command -v python3)" "$SERVER_VENV"
uv pip install --python "${SERVER_VENV}/bin/python" \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    --index-strategy unsafe-best-match "torch==${TORCH_VERSION}" "$FULL_WHEEL"

# From here on nothing runs from the checkout, whose lmcache/ would shadow the
# installed wheels.
cd "$WORK_DIR"
export PYTHONSAFEPATH=1
unset PYTHONPATH
CLIENT_VERSION_INSTALLED="$(check_env python3 lmcache-client lmcache)"
FULL_VERSION_INSTALLED="$(check_env "${SERVER_VENV}/bin/python" lmcache lmcache-client)"
echo "Worker: lmcache-client ${CLIENT_VERSION_INSTALLED}; server: lmcache ${FULL_VERSION_INSTALLED}"

echo "--- :rocket: LMCache server from the full lmcache"
env "${DEVICE_AFFINITY_VAR}=${GPU_FOR_ENGINE}" LMCACHE_TRACK_USAGE=false \
    "${SERVER_VENV}/bin/lmcache" server --transport "$LMCACHE_REQUEST_TRANSPORT" \
        --port "$LMCACHE_PORT" --http-port "$LMCACHE_HTTP_PORT" \
        --l1-size-gb "$CPU_BUFFER_SIZE" --eviction-policy LRU --max-workers 2 \
        --supported-transfer-mode lmcache_driven > "$LMCACHE_LOG" 2>&1 &
server_pid=$!
echo "$server_pid" >> "$PID_FILE"
SERVER_READY_TIMEOUT="${LMCACHE_SERVER_READY_TIMEOUT:-120}"
health_url="http://127.0.0.1:${LMCACHE_HTTP_PORT}/healthcheck"
deadline=$((SECONDS + SERVER_READY_TIMEOUT))
healthy=0
while ((SECONDS < deadline)); do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "FAIL: LMCache server exited before becoming healthy" >&2
        tail -n 100 "$LMCACHE_LOG" >&2
        exit 1
    fi
    # Cap each probe so a server that accepts the connection but never
    # responds cannot hold the loop past the overall deadline.
    remaining=$((deadline - SECONDS))
    # curl treats --max-time 0 as "no timeout". SECONDS can tick past the
    # deadline between the loop check and here, so never probe with <= 0.
    if ((remaining <= 0)); then
        break
    fi
    remaining=$((remaining > 5 ? 5 : remaining))
    if curl --noproxy '*' -sf --connect-timeout 2 --max-time "$remaining" \
            "$health_url" > /dev/null; then
        healthy=1
        break
    fi
    sleep 1
done
if ((healthy == 0)); then
    echo "FAIL: LMCache server not healthy after ${SERVER_READY_TIMEOUT}s" >&2
    tail -n 100 "$LMCACHE_LOG" >&2
    exit 1
fi

echo "--- :rocket: SGLang from the lmcache-client environment"
engine_write_lmcache_config
engine_prepare_launch "$GPU_FOR_ENGINE"
engine_launch lmcache "$ENGINE_PORT" "$GPU_FOR_ENGINE" "$ENGINE_LOG_FILE" \
    --load-format dummy
echo "$ENGINE_PID" >> "$PID_FILE"
wait_for_server "$ENGINE_PORT" "${MAX_WAIT_SECONDS:-900}" "$ENGINE_LOG_FILE"

echo "--- Check shared DRAM reporting after SGLang registration"
status_url="http://127.0.0.1:${LMCACHE_HTTP_PORT}"
"${SERVER_VENV}/bin/lmcache" describe kvcache --url "$status_url" --format json > "$OUT_DIR/describe.json"
env "${DEVICE_AFFINITY_VAR}=${GPU_FOR_ENGINE}" "${SERVER_VENV}/bin/python" -I - \
    "$status_url" "$OUT_DIR/describe.json" <<'PYTHON'
import json
import sys
from urllib.request import urlopen

import torch

with urlopen(f"{sys.argv[1]}/status", timeout=10) as response:
    status = json.load(response)
with open(sys.argv[2]) as output:
    metrics = json.load(output)["metrics"]

# This workload gives both the daemon and the SGLang worker one visible CUDA device.
assert len(status["registered_gpu_ids"]) == 1, "expected one registered SGLang worker"
integrated = getattr(torch.cuda.get_device_properties(0), "is_integrated", None)
shared = bool(integrated) if integrated in (0, 1) else None
assert status["device_shares_host_dram"] == {"cuda:0": shared}, status["device_shares_host_dram"]
if shared:
    budget = metrics["shared_dram_budget"]
    assert budget["device"] == "cuda:0", budget
    configured = status["storage_manager"]["l1_capacity_bytes_by_backend"]["dram"]
    assert budget["l1_configured_gb"] == round(configured / 1024**3, 2), budget
else:
    assert "shared_dram_budget" not in metrics, metrics.get("shared_dram_budget")
PYTHON

DEVICE_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader \
    -i "$GPU_FOR_ENGINE" 2>/dev/null | head -n 1 || true)"
SGLANG_VERSION="$(python3 -c 'from importlib.metadata import version; print(version("sglang"))')"
export REPO_ROOT MANIFEST CLIENT_WHEEL FULL_WHEEL CLIENT_VERSION_INSTALLED \
    FULL_VERSION_INSTALLED TORCH_VERSION SGLANG_VERSION DEVICE_NAME MODEL \
    LMCACHE_REQUEST_TRANSPORT SGLANG_LMCACHE_CONFIG_FILE
python3 -I - <<'PY'
import json
import os
import subprocess

env = os.environ
revision = subprocess.run(
    ["git", "-C", env["REPO_ROOT"], "rev-parse", "HEAD"],
    capture_output=True, text=True, check=True).stdout.strip()
manifest = {
    "revision": revision,
    "worker": {"distribution": "lmcache-client", "version": env["CLIENT_VERSION_INSTALLED"], "wheel": env["CLIENT_WHEEL"]},
    "server": {"distribution": "lmcache", "version": env["FULL_VERSION_INSTALLED"], "wheel": env["FULL_WHEEL"]},
    "sglang": env["SGLANG_VERSION"],
    "torch": env["TORCH_VERSION"],
    "model": env["MODEL"],
    "device": env["DEVICE_NAME"],
    "request_transport": env["LMCACHE_REQUEST_TRANSPORT"],
    "lmcache_config": open(env["SGLANG_LMCACHE_CONFIG_FILE"]).read(),
}
with open(env["MANIFEST"], "w") as out:
    json.dump(manifest, out, indent=2)
PY

# Usage: generate <out.json>
generate() {
    python3 -I - "$ENGINE_PORT" "$PROMPT_FILE" "$1" <<'PY'
import json
import sys
import urllib.request

port, prompt_file, out_file = sys.argv[1:4]
body = json.dumps({
    "text": open(prompt_file, encoding="utf-8").read(),
    "sampling_params": {"temperature": 0, "max_new_tokens": 16},
}).encode()
request = urllib.request.Request(
    f"http://127.0.0.1:{port}/generate", data=body,
    headers={"Content-Type": "application/json"})
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(request, timeout=600) as response:
    data = json.load(response)
open(out_file, "w").write(json.dumps(data, indent=2))
details = data["meta_info"]["cached_tokens_details"] or {}
print(f"cached_tokens={data['meta_info']['cached_tokens']} details={details}")
PY
}

# LMCache publishes L1 counters from a background EventBus thread, so they can
# lag the request that caused them. Both waits below are bounded polls of the
# server's /metrics counters instead of fixed sleeps or log-file races.
L1_WRITE_METRIC="lmcache_mp_l1_write_chunks_total"
L1_READ_METRIC="lmcache_mp_l1_read_chunks_total"
METRIC_WAIT_TIMEOUT="${LMCACHE_METRIC_WAIT_TIMEOUT:-60}"

read_metric() {
    local body
    body="$(curl --noproxy '*' -fsS --max-time 10 \
        "http://127.0.0.1:${LMCACHE_HTTP_PORT}/metrics" 2>/dev/null || true)"
    printf '%s\n' "$body" \
        | awk -v name="$1" '$0 ~ "^" name "[ {]" { total += $NF } END { printf "%d", total + 0 }'
}

# Usage: wait_for_metric_increase <metric> <baseline> <label>
# Prints the increase on success; fails with the server log on timeout.
wait_for_metric_increase() {
    local metric="$1" baseline="$2" label="$3"
    local deadline=$((SECONDS + METRIC_WAIT_TIMEOUT)) value
    while :; do
        value="$(read_metric "$metric")"
        if ((value - baseline > 0)); then
            echo "$((value - baseline))"
            return 0
        fi
        if ((SECONDS >= deadline)); then
            echo "FAIL: ${label} did not increase within ${METRIC_WAIT_TIMEOUT}s" >&2
            tail -n 100 "$LMCACHE_LOG" >&2
            return 1
        fi
        sleep 1
    done
}

PROMPT_FILE="${OUT_DIR}/prompt.txt"
l1_round_trip_build_prompt "$PROMPT_FILE" ""
echo "--- :mag: Cold request"
writes_before="$(read_metric "$L1_WRITE_METRIC")"
generate "${OUT_DIR}/first.json"
# A slow runner can answer before the KV store lands; waiting here keeps the
# second request from racing the store into a miss.
write_delta="$(wait_for_metric_increase "$L1_WRITE_METRIC" "$writes_before" \
    "L1 write counter")" || exit 1
echo "L1 chunks written: ${write_delta}"

echo "--- :mag: Same request after clearing SGLang's local prefix cache"
engine_clear_local_cache "$ENGINE_PORT"
reads_before="$(read_metric "$L1_READ_METRIC")"
generate "${OUT_DIR}/second.json"
read_delta="$(wait_for_metric_increase "$L1_READ_METRIC" "$reads_before" \
    "L1 read counter")" || exit 1
echo "L1 chunks read: ${read_delta}"

python3 -I - "$OUT_DIR" "$write_delta" "$read_delta" <<'PY'
import json
import sys
from pathlib import Path

out, write, read = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
second = json.loads((out / "second.json").read_text())["meta_info"]
storage = (second["cached_tokens_details"] or {}).get("storage", 0)
result = {
    "second_request_lmcache_tokens": storage,
    "server_l1_write_chunks": write,
    "server_l1_read_chunks": read,
}
manifest = json.loads((out / "manifest.json").read_text())
manifest["cache_reuse"] = result
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(result)
if storage <= 0:
    raise SystemExit("FAIL: the second request obtained no LMCache cache reuse")
print("PASS: SGLang on the lmcache-client wheel reused KV from the full-wheel server")
PY
