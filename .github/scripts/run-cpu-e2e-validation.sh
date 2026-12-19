#!/usr/bin/env bash
set -euo pipefail

echo "Build ID: ${BUILDKITE_BUILD_ID:-local}"
echo "Python: $(python3 --version 2>&1 || true)"
if command -v uv >/dev/null 2>&1; then
  echo "uv: $(uv --version 2>&1 || true)"
else
  echo "uv: not installed"
fi

BUILD_ID="${BUILDKITE_BUILD_ID:-local_$$}"
VENV_DIR=".venv-${BUILD_ID}"
SHARED_SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LMCACHE_LOG="${LMCACHE_LOG_FILE:-/tmp/build_${BUILD_ID}_lmcache_cpu_validation.log}"
VLLM_LOG="${VLLM_LOG_FILE:-/tmp/build_${BUILD_ID}_vllm_cpu_validation.log}"
LMCACHE_PID=""
VLLM_PID=""
LMCACHE_HTTP_PORT="${LMCACHE_HTTP_PORT:-8080}"
LMCACHE_REQUEST_PORT="${LMCACHE_REQUEST_PORT:-5555}"
LMCACHE_REQUEST_TRANSPORT="${LMCACHE_REQUEST_TRANSPORT:-grpc}"
VLLM_PORT="${VLLM_PORT:-8000}"
LMCACHE_L1_SIZE_GB="${LMCACHE_L1_SIZE_GB:-1}"
LMCACHE_EVICTION_POLICY="${LMCACHE_EVICTION_POLICY:-LRU}"
LMCACHE_CHUNK_SIZE="${LMCACHE_CHUNK_SIZE:-128}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.1}"
# CPU-only KV cache pool size in GiB. vLLM defaults to 4 GiB when unset;
# 1 GiB is plenty for opt-125m e2e validation.
VLLM_CPU_KVCACHE_SPACE="${VLLM_CPU_KVCACHE_SPACE:-1}"
# Cap context length and concurrent sequences to shrink scheduler buffers.
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-2048}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-4}"
LMCACHE_HEALTHCHECK_TIMEOUT="${LMCACHE_HEALTHCHECK_TIMEOUT:-30}"
VLLM_READY_TIMEOUT="${VLLM_READY_TIMEOUT:-120}"
# Model selection knobs. Defaults keep the historical opt-125m path so
# existing callers see no behaviour change; matrix entries for other
# models (e.g. deepseek-ai/DeepSeek-V2-Lite-Chat) override these.
#   VLLM_MODEL_ID        HF repo id, passed to `vllm serve`
#   VLLM_LOAD_FORMAT     empty = default (real weights), "dummy" = random init
#                        (matches vLLM's --load-format flag)
#   VLLM_HF_OVERRIDES    optional JSON, passed via --hf-overrides. Used with
#                        dummy load to shrink layer/expert counts so large
#                        MoE models (MLA etc.) fit in CI runners.
#   VLLM_DOWNLOAD_SCRIPT relative filename under .github/scripts/ that
#                        prepares the model files locally. Defaults to
#                        the shared GH-Release downloader (which expects
#                        MODEL_ID/GH_REPO/GH_TAG/SNAPSHOT/TARBALL_NAME/
#                        TARBALL_TOP_DIR env vars, see the script for
#                        details). Set to "" to skip the step entirely
#                        (e.g. when weights are random-initialised and
#                        no HF metadata is needed).
#   VLLM_TARBALL_URL     Full https URL to the tar.gz consumed by the
#                        downloader. Defaults to the opt-125m GitHub
#                        release, so buildkite / historical callers keep
#                        working unchanged. GHA overrides this per-model
#                        via the matrix.
#   VLLM_TARBALL_CACHE_MARKER  Cache-hit marker filename passed through
#                              to the downloader. Defaults to
#                              `pytorch_model.bin`, which is what the
#                              opt-125m mirror ships.
#   VLLM_HF_OFFLINE      1 (default) = pin transformers/huggingface_hub
#                        to the local hub cache populated by
#                        VLLM_DOWNLOAD_SCRIPT. Set to 0 to allow HF
#                        network access during model load. Ignored when
#                        VLLM_DOWNLOAD_SCRIPT is empty (nothing local to
#                        serve from).
VLLM_MODEL_ID="${VLLM_MODEL_ID:-facebook/opt-125m}"
VLLM_LOAD_FORMAT="${VLLM_LOAD_FORMAT:-}"
VLLM_HF_OVERRIDES="${VLLM_HF_OVERRIDES:-}"
VLLM_DOWNLOAD_SCRIPT="${VLLM_DOWNLOAD_SCRIPT:-download_gh_release_model.sh}"
VLLM_TARBALL_URL="${VLLM_TARBALL_URL:-https://github.com/LMCache/opt-125m/releases/download/v1.0/opt-125m.tar.gz}"
VLLM_TARBALL_CACHE_MARKER="${VLLM_TARBALL_CACHE_MARKER:-pytorch_model.bin}"
VLLM_HF_OFFLINE="${VLLM_HF_OFFLINE:-1}"
# Transport mode selection:
#   LMCACHE_MP_TRANSFER_MODE=engine_driven  -> engine-driven data path,
#       sub-selected by LMCACHE_SHM_NAME:
#       LMCACHE_SHM_NAME=""              -> typed inline transport
#       LMCACHE_SHM_NAME=__default__     -> shm transport (default)
#   LMCACHE_MP_TRANSFER_MODE=lmcache_driven -> lmcache-driven IPC handle path
LMCACHE_SHM_NAME="${LMCACHE_SHM_NAME-__default__}"
LMCACHE_MP_TRANSFER_MODE="${LMCACHE_MP_TRANSFER_MODE:-engine_driven}"

# grpc-aio and grpc-native are the gRPC transport served by
# --grpc-server-mode aio and native.
LMCACHE_TRANSPORT_ARGS=(--transport "${LMCACHE_REQUEST_TRANSPORT}")
case "${LMCACHE_REQUEST_TRANSPORT}" in
  grpc) LMCACHE_REQUEST_SCHEME="grpc" ;;
  grpc-aio|grpc-native)
    LMCACHE_REQUEST_SCHEME="grpc"
    LMCACHE_TRANSPORT_ARGS=(--transport grpc
      --grpc-server-mode "${LMCACHE_REQUEST_TRANSPORT#grpc-}")
    ;;
  *)
    echo "Unknown LMCACHE_REQUEST_TRANSPORT='${LMCACHE_REQUEST_TRANSPORT}'" >&2
    echo "Valid values: grpc, grpc-aio, grpc-native" >&2
    exit 1
    ;;
esac
# Set SKIP_INSTALL=1 to skip Phase 1 (install) — useful when the caller
# has already installed everything (e.g. macOS CI workflow steps).
SKIP_INSTALL="${SKIP_INSTALL:-0}"

resolve_vllm_cpu_nightly_spec() {
  if [ -n "${VLLM_CPU_NIGHTLY_SPEC:-}" ]; then
    echo "Using caller-provided VLLM_CPU_NIGHTLY_SPEC=${VLLM_CPU_NIGHTLY_SPEC}"
    return
  fi

  local platform_label=""
  case "$(uname -s)" in
    Darwin) platform_label="macos-latest" ;;
    Linux) platform_label="ubuntu-22.04" ;;
  esac

  if [ -n "${platform_label}" ] && [ -z "${LMCACHE_VLLM_PIN_URL:-}" ]; then
    export LMCACHE_VLLM_PIN_URL="https://raw.githubusercontent.com/LMCache/LMCache/github_nightly_tested_vllm/latest_tested_vllm_${platform_label}.txt"
  fi

  local resolver="${SHARED_SCRIPTS_DIR}/../../.buildkite/k3_harness/resolve-pinned-vllm.sh"
  if [ -f "${resolver}" ]; then
    # shellcheck disable=SC1090
    source "${resolver}"
  else
    echo "Pinned vLLM resolver not found at ${resolver}; using latest CPU nightly"
  fi

  if [ -n "${PINNED_VLLM_VERSION:-}" ]; then
    export VLLM_CPU_NIGHTLY_SPEC="vllm-cpu-nightly==${PINNED_VLLM_VERSION}"
  else
    export VLLM_CPU_NIGHTLY_SPEC="vllm-cpu-nightly"
  fi
  echo "Resolved VLLM_CPU_NIGHTLY_SPEC=${VLLM_CPU_NIGHTLY_SPEC}"
}

# Directory to collect artifacts before workspace is deleted
ARTIFACT_DIR="/tmp/build_${BUILD_ID}_artifacts"
mkdir -p "${ARTIFACT_DIR}"

upload_artifacts() {
  # Copy logs to artifact dir (which survives workspace deletion)
  cp -f "${LMCACHE_LOG}" "${ARTIFACT_DIR}/lmcache_cpu_validation.log" 2>/dev/null || true
  cp -f "${VLLM_LOG}" "${ARTIFACT_DIR}/vllm_cpu_validation.log" 2>/dev/null || true

  if [ -n "${BUILDKITE_BUILD_ID:-}" ] && command -v buildkite-agent >/dev/null 2>&1; then
    buildkite-agent artifact upload "${ARTIFACT_DIR}/**/*" || true
  fi
}

cleanup_workspace() {
  if [ -n "${BUILDKITE_BUILD_ID:-}" ]; then
    export TARGET="$PWD"
    case "$TARGET" in
      ""|"/"|"/usr"|"/var"|"/etc"|"/bin"|"/sbin"|"/opt"|"/home"|"/tmp")
        echo "❌ Refusing to delete unsafe workspace path: ${TARGET:-<empty>}"
        return 1
        ;;
    esac
    if [ "$TARGET" = "$HOME" ]; then
      echo "❌ Refusing to delete unsafe workspace path: ${TARGET:-<empty>}"
      return 1
    fi
    if [ ! -d "$TARGET/.git" ] || [ ! -f "$TARGET/pyproject.toml" ]; then
      echo "❌ Refusing to delete unexpected workspace path: $TARGET"
      return 1
    fi
    echo "Deleting current workspace $TARGET"
    cd /
    if command -v sudo >/dev/null 2>&1; then
      sudo rm -rf "$TARGET"
    else
      rm -rf "$TARGET"
    fi
  fi
}

print_failure_logs() {
  echo "=== LMCache Server Log (${LMCACHE_LOG}) ==="
  if [ -f "${LMCACHE_LOG}" ]; then
    tail -n 200 "${LMCACHE_LOG}" || true
  else
    echo "Log not found"
  fi
  echo "=== vLLM Log (${VLLM_LOG}) ==="
  if [ -f "${VLLM_LOG}" ]; then
    tail -n 200 "${VLLM_LOG}" || true
  else
    echo "Log not found"
  fi
}

cleanup_processes() {
  set +e
  local cleanup_status=0
  if [ -n "${MP_TEST_PID_FILE:-}" ] && [ -f "$MP_TEST_PID_FILE" ]; then
    LMCACHE_PID=$(sed -n '1p' "$MP_TEST_PID_FILE")
  fi
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "Stopping vLLM (PID=${VLLM_PID})"
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
  if [ -n "${LMCACHE_PID}" ] && kill -0 "${LMCACHE_PID}" 2>/dev/null; then
    echo "Stopping LMCache server (PID=${LMCACHE_PID})"
    python3 "${SHARED_SCRIPTS_DIR}/../../.buildkite/k3_tests/multiprocess/scripts/stop-processes.py" \
      "$LMCACHE_PID" --ports "$LMCACHE_REQUEST_PORT" "$LMCACHE_HTTP_PORT" \
      || cleanup_status=$?
  fi
  set -e
  return "$cleanup_status"
}

wait_for_endpoint_contains() {
  local url="$1"
  local timeout="$2"
  local expected="$3"
  local label="$4"
  local response

  for _ in $(seq 1 "${timeout}"); do
    if response="$(curl -fsS "${url}" 2>/dev/null)"; then
      if [ -z "${expected}" ] || echo "${response}" | grep -q "${expected}"; then
        return 0
      fi
    fi
    sleep 1
  done

  echo "❌ ${label} did not become ready within ${timeout}s"
  return 1
}

# Same as wait_for_endpoint_contains, but aborts as soon as the vLLM
# process is gone instead of polling a dead PID for the full timeout.
# vLLM can die during engine construction (bad config, unreachable HF,
# missing native symbol); without the liveness check those failures show
# up ${VLLM_READY_TIMEOUT} seconds later as a misleading "did not become
# ready" message that hides the real traceback.
wait_for_vllm_ready() {
  local url="http://localhost:${VLLM_PORT}/v1/models"
  local response

  for _ in $(seq 1 "${VLLM_READY_TIMEOUT}"); do
    if response="$(curl -fsS "${url}" 2>/dev/null)"; then
      if echo "${response}" | grep -q "${VLLM_MODEL_ID}"; then
        return 0
      fi
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "❌ vLLM server (PID=${VLLM_PID}) exited before becoming ready"
      return 1
    fi
    sleep 1
  done

  echo "❌ vLLM server did not become ready within ${VLLM_READY_TIMEOUT}s"
  return 1
}

# Scrape a Prometheus counter value from LMCache /metrics endpoint
scrape_metric() {
  local metric_name="$1"
  python3 - <<EOF
import sys, urllib.request
url = "http://localhost:${LMCACHE_HTTP_PORT}/metrics"
try:
    body = urllib.request.urlopen(url, timeout=10).read().decode()
except Exception as e:
    print(f"ERROR fetching {url}: {e}", file=sys.stderr)
    print("0")
    sys.exit(0)
total = 0.0
for line in body.splitlines():
    if line.startswith("#"):
        continue
    if not line.startswith("${metric_name}"):
        continue
    parts = line.rsplit(" ", 1)
    if len(parts) != 2:
        continue
    try:
        total += float(parts[1])
    except ValueError:
        continue
print(int(total))
EOF
}

# Poll a Prometheus counter until its value differs from `baseline`,
# or until `timeout` seconds elapse. Returns 0 on change, 1 on timeout
# (callers typically `|| true` it because not every probe expects a
# change to actually happen).
wait_for_metric_change() {
  local metric_name="$1"
  local baseline="$2"
  local timeout="${3:-10}"
  local current
  for _ in $(seq 1 "${timeout}"); do
    current="$(scrape_metric "${metric_name}")"
    if [ "${current}" != "${baseline}" ]; then
      return 0
    fi
    sleep 1
  done
  return 1
}

# Send a completion request and print the text output
send_completion() {
  local prompt_file="$1"
  local max_tokens="${2:-50}"
  local body_file
  body_file="$(mktemp)"
  # Build the JSON body in a separate process to avoid nested-quote
  # quoting nightmares with -d "$(python3 -c "...")". Pass the prompt
  # file path and max_tokens via argv so the python snippet itself
  # does not need any shell interpolation inside its string body.
  PROMPT_FILE="${prompt_file}" MAX_TOKENS="${max_tokens}" \
  VLLM_MODEL_ID="${VLLM_MODEL_ID}" \
    python3 - >"${body_file}" <<'PYEOF'
import json
import os

prompt = open(os.environ['PROMPT_FILE']).read()
print(json.dumps({
    'model': os.environ['VLLM_MODEL_ID'],
    'prompt': prompt,
    'max_tokens': int(os.environ['MAX_TOKENS']),
    'temperature': 0,
}))
PYEOF
  local response
  response="$(curl -fsS "http://localhost:${VLLM_PORT}/v1/completions" \
    -H "Content-Type: application/json" \
    --data-binary "@${body_file}")"
  rm -f "${body_file}"
  echo "${response}" | python3 -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['text'])"
}

# Usage: start_vllm [native_hit_reference]
#   native_hit_reference  1 = also enable the native prefix cache and split-KV
#                         for the native-versus-LMCache hit comparison
#                         (Phase 2 / Step 5.7). Default: 0.
start_vllm() {
  echo "Starting vLLM server..."
  # Export so multiproc_executor worker children inherit these. Without
  # VLLM_CPU_KVCACHE_SPACE, CPU backend falls back to
  # `total_memory * gpu_memory_utilization`, which can request 100s of GiB
  # on big hosts and OOM (see vllm/v1/worker/cpu_worker.py:determine_available_memory).
  # VLLM_DEVICE is the modern env var (vLLM 0.8+); VLLM_TARGET_DEVICE is
  # kept for backwards-compatibility with older vLLM CPU wheels.
  export VLLM_DEVICE=cpu
  export VLLM_TARGET_DEVICE=cpu
  # reset_prefix_cache is a vLLM development endpoint. This E2E uses it to
  # exercise connector-managed cache reset through the vLLM HTTP server.
  export VLLM_SERVER_DEV_MODE=1
  # Split-KV reductions can change greedy output between cold and cached
  # prefill. Keep them disabled by default for exact output comparisons.
  local split_kv="${VLLM_CPU_ATTN_SPLIT_KV:-0}"
  local prefix_caching="--no-enable-prefix-caching"
  export VLLM_CPU_KVCACHE_SPACE="${VLLM_CPU_KVCACHE_SPACE}"
  export LMCACHE_MP_TRANSFER_MODE="${LMCACHE_MP_TRANSFER_MODE}"
  # Force non-MLA attention backend when the matrix profile asks for it.
  # vLLM's CPU backend now supports MLA (vllm-project/vllm#49453), so
  # DeepSeek-V2-family models route through the CPU MLA backend by
  # default. This knob only remains to opt *out* of MLA when a profile
  # still wants the standard MHA fallback.
  #
  # vLLM parses this env as `bool(int(os.getenv("VLLM_MLA_DISABLE","0")))`,
  # so any non-integer value (including the empty string GitHub Actions
  # injects for unset matrix fields) blows up with ValueError. We only
  # export it when the caller explicitly set "1".
  if [ "${VLLM_MLA_DISABLE:-0}" = "1" ]; then
    export VLLM_MLA_DISABLE=1
  else
    unset VLLM_MLA_DISABLE
  fi
  # Pin gloo / vLLM rendezvous to loopback. Otherwise vLLM's
  # network_utils.get_ip() picks a LAN address (e.g. 192.168.x.x on the
  # macOS GHA runner) and gloo's init_process_group sits there for ~16
  # minutes doing slow socket bind/connect retries before the engine
  # ever loads weights.
  export VLLM_HOST_IP="${VLLM_HOST_IP:-127.0.0.1}"
  if [ -z "${GLOO_SOCKET_IFNAME:-}" ]; then
    case "$(uname -s)" in
      Darwin) export GLOO_SOCKET_IFNAME=lo0 ;;
      Linux)  export GLOO_SOCKET_IFNAME=lo ;;
    esac
  fi
  local kv_cache_bytes
  kv_cache_bytes="$(python3 -c "print(int(${VLLM_CPU_KVCACHE_SPACE} * 1024 * 1024 * 1024))")"
  # Tell LMCacheMPConnector where the lmcache server actually listens.
  # Without this it falls back to the connector's default endpoint and dies
  # with "Cannot reach the LMCache MP server" whenever the selected request
  # transport or port differs from that default.
  local kv_transfer_config
  kv_transfer_config="$(python3 -c "
import json
print(json.dumps({
    'kv_connector': 'LMCacheMPConnector',
    'kv_role': 'kv_both',
    'kv_load_failure_policy': 'recompute',
    'kv_connector_module_path': 'lmcache.integration.vllm.lmcache_mp_connector',
    'kv_connector_extra_config': {
        'lmcache.mp.host': '${LMCACHE_REQUEST_SCHEME}://localhost',
        'lmcache.mp.port': int('${LMCACHE_REQUEST_PORT}'),
        # CPU tensors use shared memory, not CUDA driver-mapped allocations.
        'lmcache.mp.use_vmm_api': False,
        'lmcache.mp.heartbeat_interval': int('${VLLM_MP_HEARTBEAT_INTERVAL:-10}'),
    },
}))")"
  # Optional flags — appended only when set, so unrelated callers stay
  # bit-identical to the pre-refactor invocation.
  local -a extra_serve_args=()
  if [ "${1:-0}" = "1" ]; then
    # Two hits that reuse the same prefix compute the same suffix, so they
    # stay comparable with split-KV enabled. Both caches reuse the same
    # prefix only when the vLLM block size equals the LMCache chunk size.
    split_kv=1
    prefix_caching="--enable-prefix-caching"
    extra_serve_args+=(--block-size "${LMCACHE_CHUNK_SIZE}")
    # Raw logprobs hand BF16 logits to vLLM's Triton logprob kernels. On a CPU
    # without AVX512-BF16, Triton-CPU can take over 20 minutes and 9 GiB to
    # compile them, far past vLLM's 300 s worker timeout. Processed logits are
    # an FP32 copy for every request with logits to process, which the
    # comparison's min_tokens ensures, and those kernels compile in seconds.
    extra_serve_args+=(--logprobs-mode processed_logprobs)
  fi
  if [ -n "${VLLM_LOAD_FORMAT}" ]; then
    extra_serve_args+=(--load-format "${VLLM_LOAD_FORMAT}")
  fi
  if [ -n "${VLLM_HF_OVERRIDES}" ]; then
    extra_serve_args+=(--hf-overrides "${VLLM_HF_OVERRIDES}")
  fi
  # trust-remote-code is required for models with custom python modelling
  # code (e.g. DeepSeek-V2). Harmless for models that don't need it.
  if [ "${VLLM_TRUST_REMOTE_CODE:-0}" = "1" ]; then
    extra_serve_args+=(--trust-remote-code)
  fi
  # The shared random-prefill bench uses chat requests; OPT has no template.
  if [[ "$VLLM_MODEL_ID" == "facebook/opt-125m" ]]; then
    extra_serve_args+=(--chat-template "{% for message in messages %}{{ message['content'] }}{% endfor %}")
  fi
  echo "vLLM model: ${VLLM_MODEL_ID}"
  echo "vLLM extra args: ${extra_serve_args[*]:-<none>}"
  PYTHONFAULTHANDLER=1 VLLM_CPU_ATTN_SPLIT_KV="${split_kv}" \
    vllm serve "${VLLM_MODEL_ID}" \
    --port "${VLLM_PORT}" \
    --dtype bfloat16 \
    --disable-hybrid-kv-cache-manager \
    "${prefix_caching}" \
    --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
    --kv-cache-memory-bytes "${kv_cache_bytes}" \
    --max-model-len "${VLLM_MAX_MODEL_LEN}" \
    --max-num-seqs "${VLLM_MAX_NUM_SEQS}" \
    --kv-transfer-config "${kv_transfer_config}" \
    --enforce-eager \
    ${extra_serve_args[@]+"${extra_serve_args[@]}"} \
    >"${VLLM_LOG}" 2>&1 &
  VLLM_PID=$!
  echo "vLLM server started (PID=${VLLM_PID})"
  sleep 1
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "❌ vLLM server exited immediately after startup. See ${VLLM_LOG} for details"
    return 1
  fi
  echo "Waiting for vLLM readiness at http://localhost:${VLLM_PORT}/v1/models (timeout: ${VLLM_READY_TIMEOUT}s)"
  if ! wait_for_vllm_ready; then
    return 1
  fi
  echo "✅ vLLM server is ready"
}

stop_vllm() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "Stopping vLLM (PID=${VLLM_PID})"
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
    VLLM_PID=""
  fi
}

on_error() {
  local exit_code=$?
  trap - ERR
  echo "❌ CPU install validation failed (exit code: ${exit_code})"
  set +e
  print_failure_logs
  if [[ "${RUNNER_OS:-}" == "Linux" && -n "${VLLM_PID:-}" ]]; then
    # A worker killed by the kernel cannot write its own traceback.
    sudo -n journalctl -k -b --since "@${CPU_VALIDATION_STARTED_AT}" --no-pager \
      --grep='Out of memory|oom-kill|Killed process|segfault|invalid opcode|general protection' || true
  fi
  cleanup_processes || echo "❌ Process cleanup failed (exit code: $?)" >&2
  set +e
  upload_artifacts
  cleanup_workspace || echo "❌ Workspace cleanup failed"
  set -e
  exit "$exit_code"
}

CPU_VALIDATION_STARTED_AT=$(date +%s)
trap on_error ERR

if [ "${SKIP_INSTALL}" = "1" ]; then
  echo "=== CPU Install Validation (Phase 1) — SKIPPED (SKIP_INSTALL=1) ==="
else
  echo "=== CPU Install Validation (Phase 1) ==="
  echo "Creating virtual environment with uv at ${VENV_DIR}"
  uv venv --python 3.12 "${VENV_DIR}"
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"

  uv pip install --upgrade pip setuptools wheel

  # `--index-strategy unsafe-best-match` is required because uv's
  # default `first-index` strategy locks each package to the first
  # index that lists it; the pytorch CPU index ships an older mirror
  # of `setuptools` that would block the version vllm-cpu-nightly
  # pins.
  uv pip uninstall -y vllm vllm-cpu-nightly 2>/dev/null || true
  resolve_vllm_cpu_nightly_spec
  PIP_BIN="uv pip" \
  PIP_INSTALL_EXTRA_ARGS="--index-strategy unsafe-best-match" \
    bash "${SHARED_SCRIPTS_DIR}/install_vllm_cpu.sh"

  PIP_BIN="uv pip" \
    bash "${SHARED_SCRIPTS_DIR}/install_lmcache_cpu.sh"

  echo "Freezing installed package versions"
  uv pip freeze

  echo "✅ CPU install validation passed"
fi

echo "=== CPU E2E Validation (Phase 2) ==="

if [ "${SKIP_INSTALL}" = "1" ]; then
  echo "[Phase 2 / Step 1] numpy<2 install — SKIPPED (SKIP_INSTALL=1)"
else
  echo "[Phase 2 / Step 1] Installing numpy<2 for scipy/vLLM compatibility"
  uv pip install "numpy<2"
  echo "✅ numpy<2 installed"
fi

if [ -z "${VLLM_DOWNLOAD_SCRIPT}" ]; then
  echo "[Phase 2 / Step 2] Skipping model download (VLLM_DOWNLOAD_SCRIPT is empty)."
else
  echo "[Phase 2 / Step 2] Preparing model ${VLLM_MODEL_ID} via ${VLLM_DOWNLOAD_SCRIPT}"
  # The downloader reads MODEL_ID / TARBALL_URL / CACHE_MARKER from
  # env; thread them through explicitly so the buildkite path (which
  # relies on the defaults above) and the GHA path (which pins them
  # per matrix entry) both work without depending on the surrounding
  # shell's env-var visibility rules.
  MODEL_ID="${VLLM_MODEL_ID}" \
    TARBALL_URL="${VLLM_TARBALL_URL}" \
    CACHE_MARKER="${VLLM_TARBALL_CACHE_MARKER}" \
    bash "${SHARED_SCRIPTS_DIR}/${VLLM_DOWNLOAD_SCRIPT}"
  echo "✅ Model download/check complete"

  # The downloader has laid down a complete HF snapshot (config, tokenizer,
  # custom modelling code) and weights are either in the tarball or random
  # (`--load-format dummy`), so model load needs nothing from the network.
  # Pin the HF libraries to that local cache, because otherwise they HEAD
  # huggingface.co on every server start to re-resolve revision "main":
  #   - it makes a green CI run depend on HF being up and un-throttled;
  #     an HTTP 429 there aborts `vllm serve` during engine construction
  #     (transformers turns the 429 into "couldn't connect ... and couldn't
  #     find them in the cached files").
  #   - the commit sha a successful HEAD returns never matches our
  #     tarball-derived SNAPSHOT, so the pre-populated files are re-fetched
  #     from HF anyway and only ever used on the offline fallback path.
  # Going offline makes the local cache authoritative, which is both the
  # documented intent of the downloader and deterministic.
  if [ "${VLLM_HF_OFFLINE}" = "1" ]; then
    export HF_HUB_OFFLINE=1
    echo "HF_HUB_OFFLINE=1 — serving ${VLLM_MODEL_ID} from the local HF hub cache"
  else
    echo "VLLM_HF_OFFLINE=0 — HF network access left enabled"
  fi
fi

echo "[Phase 2 / Step 3] Starting LMCache server"
echo "LMCache log: ${LMCACHE_LOG}"
# Build lmcache server args
LMCACHE_ARGS=(
  "${LMCACHE_TRANSPORT_ARGS[@]}"
  --port "${LMCACHE_REQUEST_PORT}"
  --http-port "${LMCACHE_HTTP_PORT}"
  --l1-size-gb "${LMCACHE_L1_SIZE_GB}"
  --eviction-policy "${LMCACHE_EVICTION_POLICY}"
  --chunk-size "${LMCACHE_CHUNK_SIZE}"
)
# `engine_driven` / `lmcache_driven` resolve to different worker-side
# TransferContexts:
#   engine_driven -> EngineDrivenTransferContext (worker gathers/scatters data)
#     sub-mode: SHM (--shm-name __default__) or inline (--shm-name "")
#   lmcache_driven -> LMCacheDrivenTransferContext (server-side IPC handle)
# The server only loads the paths named by --supported-transfer-mode
# (default: lmcache_driven), so every leg passes it explicitly. Likewise
# the default --shm-name "" disables the SHM pool, so the shm legs name a
# segment explicitly. Keep segment names short: macOS caps POSIX SHM
# names at 31 chars including the server's lmcache_l1_pool_ prefix.
# Step 5.5 verifies which one the worker actually entered.
if [ "${LMCACHE_MP_TRANSFER_MODE}" = "engine_driven" ]; then
  LMCACHE_ARGS+=(--supported-transfer-mode engine_driven)
  if [ "${LMCACHE_SHM_NAME}" = "__default__" ]; then
    echo "Transport mode: engine-driven/shm (shared memory)"
    LMCACHE_ARGS+=(--shm-name "e2e_$$")
    EXPECTED_TRANSPORT="shm"
  else
    echo "Transport mode: engine-driven/inline (--shm-name '${LMCACHE_SHM_NAME}')"
    LMCACHE_ARGS+=(--shm-name "${LMCACHE_SHM_NAME}")
    EXPECTED_TRANSPORT="inline"
  fi
elif [ "${LMCACHE_MP_TRANSFER_MODE}" = "lmcache_driven" ]; then
  echo "Transport mode: lmcache-driven (IPC handle path)"
  LMCACHE_ARGS+=(--supported-transfer-mode lmcache_driven)
  EXPECTED_TRANSPORT="lmcache_driven"
else
  echo "Transport mode: unknown '${LMCACHE_MP_TRANSFER_MODE}',"
  echo "  falling back to LMCACHE_SHM_NAME-based detection"
  LMCACHE_ARGS+=(--supported-transfer-mode auto)
  if [ "${LMCACHE_SHM_NAME}" = "__default__" ]; then
    echo "Transport mode: data/shm (shared memory, fallback)"
    LMCACHE_ARGS+=(--shm-name "e2e_$$")
    EXPECTED_TRANSPORT="shm"
  else
    echo "Transport mode: data/inline (--shm-name '${LMCACHE_SHM_NAME}')"
    LMCACHE_ARGS+=(--shm-name "${LMCACHE_SHM_NAME}")
    EXPECTED_TRANSPORT="inline"
  fi
fi

# LMCACHE_SERVER_VENV: the server's own venv with the full wheel, while vLLM
# runs the lmcache-client wheel (install_lmcache_cpu.sh).
# Preserve the exact CPU server configuration for the shared restart workload.
MP_TEST_LMCACHE_LAUNCH_SCRIPT="$ARTIFACT_DIR/launch-lmcache.sh"
printf '#!/usr/bin/env bash\nexec ' > "$MP_TEST_LMCACHE_LAUNCH_SCRIPT"
printf '%q ' env VLLM_TARGET_DEVICE=cpu "${LMCACHE_SERVER_VENV:+${LMCACHE_SERVER_VENV}/bin/}lmcache" server "${LMCACHE_ARGS[@]}" \
  >> "$MP_TEST_LMCACHE_LAUNCH_SCRIPT"
printf '\n' >> "$MP_TEST_LMCACHE_LAUNCH_SCRIPT"
bash "$MP_TEST_LMCACHE_LAUNCH_SCRIPT" >"${LMCACHE_LOG}" 2>&1 &
LMCACHE_PID=$!
echo "LMCache server started (PID=${LMCACHE_PID})"
sleep 1
if ! kill -0 "${LMCACHE_PID}" 2>/dev/null; then
  echo "❌ LMCache server exited immediately after startup. See ${LMCACHE_LOG} for details"
  false
fi

echo "Waiting for LMCache healthcheck at http://localhost:${LMCACHE_HTTP_PORT}/healthcheck (timeout: ${LMCACHE_HEALTHCHECK_TIMEOUT}s)"
if ! wait_for_endpoint_contains "http://localhost:${LMCACHE_HTTP_PORT}/healthcheck" "${LMCACHE_HEALTHCHECK_TIMEOUT}" "" "LMCache server"; then
  false
fi
echo "✅ LMCache server is healthy"
case "${LMCACHE_REQUEST_TRANSPORT}" in
  grpc-aio|grpc-native)
    # A wrong flag would quietly start the sync server instead.
    if ! grep -q "gRPC cache server (${LMCACHE_REQUEST_TRANSPORT#grpc-})" "${LMCACHE_LOG}"; then
      echo "❌ LMCache server is not in ${LMCACHE_REQUEST_TRANSPORT#grpc-} mode. See ${LMCACHE_LOG}"
      false
    fi
    ;;
esac

echo "[Phase 2 / Step 4] Installing system libs (Linux only) and starting vLLM server"
if [ "$(uname -s)" = "Linux" ]; then
  # System libs vLLM's CPU serve path dlopens at import time:
  #   - libnuma1: needed by some vLLM CPU code paths.
  #   - ffmpeg:   provides libavutil.so.{56..60} etc. that torchcodec
  #               dlopens. Recent vLLM nightlies import torchcodec
  #               unconditionally, so `vllm serve` aborts with
  #               "libavutil.so.NN: cannot open shared object file"
  #               without FFmpeg — even for text-only models.
  # Prefer sudo if present (GitHub ubuntu runners need it). These packages
  # are runtime prerequisites for the vLLM CPU server, so an installation
  # failure must fail the validation instead of surfacing later as a missing
  # torch operator.
  MISSING_PKGS=()
  if [ ! -e /usr/lib/x86_64-linux-gnu/libnuma.so.1 ] \
     && [ ! -e /lib/x86_64-linux-gnu/libnuma.so.1 ]; then
    MISSING_PKGS+=(libnuma1)
  fi
  # torchcodec supports FFmpeg 4-8; the distro's ffmpeg package provides a
  # compatible libavutil. Detect via ldconfig so we match whichever
  # soname (56..60) the runner already ships.
  if ! ldconfig -p 2>/dev/null | grep 'libavutil\.so' >/dev/null; then
    MISSING_PKGS+=(ffmpeg)
  fi
  if [ "${#MISSING_PKGS[@]}" -gt 0 ]; then
    echo "Installing missing system packages: ${MISSING_PKGS[*]}"
    APT_GET=(apt-get)
    if command -v sudo >/dev/null 2>&1; then
      APT_GET=(sudo apt-get)
    fi
    # A mirror can remove a superseded .deb between the index refresh and
    # the download. Refresh the indexes again before retrying the install.
    for attempt in 1 2 3; do
      if "${APT_GET[@]}" update -o Acquire::Retries=3 \
           -o Acquire::http::No-Cache=true -o APT::Update::Error-Mode=any \
         && "${APT_GET[@]}" install -y --no-install-recommends "${MISSING_PKGS[@]}"; then
        break
      else
        apt_status=$?
      fi
      if [ "${attempt}" -eq 3 ]; then
        (exit "${apt_status}") # Run the existing ERR trap and preserve the APT exit code.
      fi
      echo "APT setup failed (attempt ${attempt}/3), retrying in 5 seconds" >&2
      sleep 5
    done
  else
    echo "libnuma1 and FFmpeg runtime libs already present, skipping apt install"
  fi

  # Do not let a missing runtime library turn into a misleading native
  # operator error from vLLM during worker initialization.
  if ! ldconfig -p 2>/dev/null | grep 'libnuma\.so\.1' >/dev/null; then
    echo "❌ Required runtime library libnuma.so.1 is unavailable"
    false
  fi
  if ! ldconfig -p 2>/dev/null | grep 'libavutil\.so' >/dev/null; then
    echo "❌ Required FFmpeg runtime library libavutil.so is unavailable"
    false
  fi
fi
# VLLM_DEVICE is the modern env var (vLLM 0.8+)
export VLLM_DEVICE=cpu
export VLLM_TARGET_DEVICE=cpu
# A cold prefill and a cached-prefix prefill may differ numerically on CPU, so
# Step 5.7 compares an LMCache hit with a native prefix-cache hit that reuses
# the same prefix. Only opt-125m is covered: for an MLA model on a CPU without
# AMX, vLLM turns its prefix cache off, so there is no native hit to compare.
# The comparison shares this instance because every lmcache-driven vLLM
# worker leaves its 1 GiB KV segment in /dev/shm, and a fourth instance would
# fill the 4 GiB /dev/shm of the Buildkite pods.
NATIVE_HIT_REFERENCE=0
if [ "${VLLM_MODEL_ID}" = "facebook/opt-125m" ]; then
  NATIVE_HIT_REFERENCE=1
fi
start_vllm "${NATIVE_HIT_REFERENCE}"

echo "[Phase 2 / Step 5] Sending E2E test request"
e2e_request_body="$(VLLM_MODEL_ID="${VLLM_MODEL_ID}" python3 -c "
import json, os
print(json.dumps({
    'model': os.environ['VLLM_MODEL_ID'],
    'prompt': 'Hello',
    'max_tokens': 5,
}))")"
completion_response="$(curl -fsS "http://localhost:${VLLM_PORT}/v1/completions" \
  -H "Content-Type: application/json" \
  -d "${e2e_request_body}")"
echo "Completion response: ${completion_response}"
if ! echo "${completion_response}" | grep -q '"choices"'; then
  echo "❌ E2E request response failed structural validation"
  false
fi
if ! echo "${completion_response}" | grep -q "${VLLM_MODEL_ID}"; then
  echo "❌ E2E request response missing expected model"
  false
fi
echo "✅ E2E request validation passed"

if [ -n "${LMCACHE_SERVER_VENV:-}" ]; then
  # Nothing but vLLM uses its environment, and the checkout has no built
  # lmcache_native, so this proves vLLM imported lmcache from the client wheel.
  client_native="$(cd /tmp && python3 -I -c 'import importlib.metadata as md
print(md.distribution("lmcache-client").locate_file("lmcache/lmcache_native"))')"
  if ! grep -qsF "${client_native}" /proc/[0-9]*/maps; then
    echo "❌ No process loaded ${client_native}*.so from the lmcache-client wheel"
    false
  fi
  echo "✅ vLLM runs lmcache from the lmcache-client wheel (${client_native%/*})"
fi

# Verify transport mode (logged after vLLM connects to LMCache server)
echo "[Phase 2 / Step 5.5] Verifying transport mode: expecting '${EXPECTED_TRANSPORT}'"
# Worker logs `Creating transfer context (device_type=<dev>, mode=<m>)`
# from worker_transfer.py:create_transfer_context, where <m> is the
# resolved MPTransferMode after env-var lookup. This is the single source
# of truth for which TransferContext the worker actually entered. Note:
# the worker is a child of `vllm serve`, so its LMCache log lines land in
# VLLM_LOG (vllm's stdout), not in LMCACHE_LOG (lmcache server's stdout).
# The shm/inline branches still grep LMCACHE_LOG because the strategy
# line is emitted by the lmcache server itself.
if [ "${EXPECTED_TRANSPORT}" = "lmcache_driven" ]; then
  if ! grep -q "Creating transfer context.*mode=lmcache_driven" "${VLLM_LOG}" 2>/dev/null; then
    echo "❌ Expected lmcache-driven worker context but 'mode=lmcache_driven' not found in vLLM log"
    tail -50 "${VLLM_LOG}"
    false
  fi
  echo "✅ Transport mode confirmed: lmcache-driven (IPC handle path)"
elif [ "${EXPECTED_TRANSPORT}" = "shm" ]; then
  if ! grep -q "Using shm engine-driven transfer strategy" "${LMCACHE_LOG}" 2>/dev/null; then
    echo "❌ Expected shm transport but server strategy line not found in log"
    tail -50 "${LMCACHE_LOG}"
    false
  fi
  echo "✅ Transport mode confirmed: shm"
elif [ "${EXPECTED_TRANSPORT}" = "inline" ]; then
  if ! grep -q "Using safe inline engine-driven transfer strategy" "${LMCACHE_LOG}" 2>/dev/null; then
    echo "❌ Expected inline transport but server strategy line not found in log"
    tail -50 "${LMCACHE_LOG}"
    false
  fi
  echo "✅ Transport mode confirmed: safe inline tensor codec"
fi

if [ "${NATIVE_HIT_REFERENCE}" = "1" ]; then
  echo "[Phase 2 / Step 5.7] Comparing native prefix-cache and LMCache hits"
  # Split-KV partitions depend on the thread count; record it for triage.
  echo "vLLM OpenMP threads: $(grep -o 'OMP_NUM_THREADS=[0-9]*' "${VLLM_LOG}" | head -1 || true)"
  python3 "${SHARED_SCRIPTS_DIR}/compare_cpu_cache_hits.py" \
    --vllm-port "${VLLM_PORT}" \
    --lmcache-http-port "${LMCACHE_HTTP_PORT}" \
    --model "${VLLM_MODEL_ID}" \
    --chunk-size "${LMCACHE_CHUNK_SIZE}"
  echo "✅ LMCache hit reproduces the native prefix-cache hit"
fi

echo "[Phase 2 / Step 6] Cleaning up Phase 2 vLLM"
stop_vllm
echo "✅ Phase 2 cleanup completed"

echo "✅ CPU E2E validation passed"

# ═══════════════════════════════════════════════════════════════════
# Phase 3: Cache Hit Validation
# ═══════════════════════════════════════════════════════════════════
# Scenario:
#   - LMCache server stays running the entire time
#   - vLLM instance 1: request A → LMCache store; request A again → LMCache hit
#   - Reset the external prefix cache through vLLM
#   - request A → LMCache miss/store; request A again → LMCache hit
#   - vLLM restart (instance 2): request A → LMCache hit (cross-instance)
#   - All outputs must be identical (bit-exact with temperature=0). opt-125m
#     compares cold with cold and hit with hit only: Phase 2 / Step 5.7 has
#     compared its LMCache hit with a native prefix-cache hit instead.
# ═══════════════════════════════════════════════════════════════════

echo "=== Cache Hit Validation (Phase 3) ==="

# Generate a fixed ~1000 token prompt
PROMPT_FILE="/tmp/build_${BUILD_ID}_phase3_prompt.txt"
python3 -c "
# A diverse, non-repetitive story prompt (~1000 tokens for opt-125m).
# The model will continue the narrative; correctness doesn't matter,
# only that all three runs produce identical output (cache consistency).
story = '''Once upon a time in a small coastal village, there lived an old lighthouse keeper named Thomas. Every evening, he climbed the one hundred and thirty-seven steps to the top of the lighthouse to light the great lamp. The sea was unpredictable in those parts. Ships from distant lands carried spices, silk, and stories of places Thomas had never seen. One stormy night in November, a merchant vessel called the Silver Heron appeared on the horizon, listing dangerously to starboard. Thomas watched through his brass telescope as the waves crashed against its hull. He knew that if the ship did not change course within the next ten minutes, it would strike the jagged rocks known locally as the Devil's Teeth. He grabbed the emergency flare gun from the wooden cabinet and fired three red flares into the sky. The captain of the Silver Heron saw the warning and ordered hard to port. The ship groaned as it turned, barely clearing the outermost rock by twenty meters. The next morning, the captain rowed ashore to thank Thomas personally. He brought a gift: a small wooden box containing a compass that always pointed not north, but toward home. Thomas kept it on his desk for the rest of his days. Years later, when Thomas retired, he passed the compass to his granddaughter Elena, who had inherited his love of the sea. Elena became a marine biologist studying the migration patterns of humpback whales along the Pacific coast. She traveled from Alaska to Mexico following the whale pods, documenting their songs and social behaviors. Her research revealed that whale families maintained bonds across thousands of miles, communicating through low-frequency calls that could travel entire ocean basins. One afternoon while diving near a coral reef off the coast of Baja California, Elena discovered something extraordinary beneath a rocky overhang:'''
print(story, end='')
" > "${PROMPT_FILE}"
echo "Generated prompt file: ${PROMPT_FILE} ($(wc -c < "${PROMPT_FILE}") bytes)"

# /metrics/reset is a no-op in MP mode (OTel counters are cumulative), so the
# checks below compare /metrics scrapes taken before and after each request.
echo "[Phase 3 / Step 1] Using before/after metric deltas (no metrics reset)"

# Start vLLM instance 1
echo "[Phase 3 / Step 2] Starting vLLM (instance 1)"
start_vllm

# Request A (first time) → should trigger store
echo "[Phase 3 / Step 3] Request A (first) — expecting LMCache store"
L1_WRITE_BEFORE=$(scrape_metric "lmcache_mp_l1_write_chunks_total")
OUTPUT_1=$(send_completion "${PROMPT_FILE}" 50)
echo "Output 1: ${OUTPUT_1}"
sleep 2  # allow async store to complete
L1_WRITE_AFTER=$(scrape_metric "lmcache_mp_l1_write_chunks_total")
STORE_DELTA=$((L1_WRITE_AFTER - L1_WRITE_BEFORE))
echo "L1 write chunks delta: ${STORE_DELTA}"
if [ "${STORE_DELTA}" -lt 1 ]; then
  echo "❌ No L1 write activity after first request (expected store)"
  false
fi
echo "✅ LMCache store verified (${STORE_DELTA} chunks written)"

# Request A (second time, same vLLM instance) → should trigger read/hit
echo "[Phase 3 / Step 4] Request A (second) — expecting LMCache hit"
L1_READ_BEFORE=$(scrape_metric "lmcache_mp_l1_read_chunks_total")
OUTPUT_2=$(send_completion "${PROMPT_FILE}" 50)
echo "Output 2: ${OUTPUT_2}"
sleep 2
L1_READ_AFTER=$(scrape_metric "lmcache_mp_l1_read_chunks_total")
READ_DELTA=$((L1_READ_AFTER - L1_READ_BEFORE))
echo "L1 read chunks delta: ${READ_DELTA}"
if [ "${READ_DELTA}" -lt 1 ]; then
  echo "❌ No L1 read activity on second request (expected cache hit)"
  false
fi
echo "✅ LMCache hit verified on same instance (${READ_DELTA} chunks read)"

# Reset through vLLM so this exercises LMCacheMPConnector.reset_cache(), not the
# LMCache HTTP management endpoint directly.
echo "[Phase 3 / Step 5] Resetting the external prefix cache through vLLM"
RESET_RESPONSE=$(curl -fsS -X POST \
  "http://localhost:${VLLM_PORT}/reset_prefix_cache?reset_external=true")
echo "Reset response: ${RESET_RESPONSE}"
if ! echo "${RESET_RESPONSE}" | python3 -c \
  "import json, sys; assert json.load(sys.stdin).get('success') is True"; then
  echo "❌ vLLM did not report a successful external prefix-cache reset"
  false
fi
echo "✅ vLLM external prefix-cache reset succeeded"

# The first request after reset must miss the cleared LMCache data and store it
# again. A read here would mean stale cache entries survived the reset.
echo "[Phase 3 / Step 6] Request A after reset — expecting LMCache miss/store"
L1_READ_BEFORE=$(scrape_metric "lmcache_mp_l1_read_chunks_total")
L1_WRITE_BEFORE=$(scrape_metric "lmcache_mp_l1_write_chunks_total")
OUTPUT_3=$(send_completion "${PROMPT_FILE}" 50)
echo "Output 3: ${OUTPUT_3}"
wait_for_metric_change \
  "lmcache_mp_l1_write_chunks_total" "${L1_WRITE_BEFORE}" 10 || true
L1_READ_AFTER=$(scrape_metric "lmcache_mp_l1_read_chunks_total")
L1_WRITE_AFTER=$(scrape_metric "lmcache_mp_l1_write_chunks_total")
READ_DELTA=$((L1_READ_AFTER - L1_READ_BEFORE))
STORE_DELTA=$((L1_WRITE_AFTER - L1_WRITE_BEFORE))
echo "L1 read chunks delta after reset: ${READ_DELTA}"
echo "L1 write chunks delta after reset: ${STORE_DELTA}"
if [ "${READ_DELTA}" -gt 0 ]; then
  echo "❌ LMCache read stale data after the external prefix-cache reset"
  false
fi
if [ "${STORE_DELTA}" -lt 1 ]; then
  echo "❌ LMCache did not repopulate after the external prefix-cache reset"
  false
fi
echo "✅ Reset verified: old data missed and ${STORE_DELTA} chunks were rewritten"

# The repopulated entry must be usable on the next request.
echo "[Phase 3 / Step 7] Request A again — expecting LMCache hit after repopulation"
L1_READ_BEFORE=$(scrape_metric "lmcache_mp_l1_read_chunks_total")
OUTPUT_4=$(send_completion "${PROMPT_FILE}" 50)
echo "Output 4: ${OUTPUT_4}"
sleep 2
L1_READ_AFTER=$(scrape_metric "lmcache_mp_l1_read_chunks_total")
READ_DELTA=$((L1_READ_AFTER - L1_READ_BEFORE))
echo "L1 read chunks delta after repopulation: ${READ_DELTA}"
if [ "${READ_DELTA}" -lt 1 ]; then
  echo "❌ No LMCache hit after repopulating the cleared cache"
  false
fi
echo "✅ LMCache hit verified after repopulation (${READ_DELTA} chunks read)"

# Restart vLLM
echo "[Phase 3 / Step 8] Restarting vLLM (instance 2)"
# Retain old IDs so recovery checks only the new engine's registrations.
curl -fsS --max-time 10 "http://localhost:${LMCACHE_HTTP_PORT}/status" \
  > "$ARTIFACT_DIR/registrations-before-vllm-restart.json"
stop_vllm
sleep 2
start_vllm

# Request A on a new vLLM instance should trigger read/hit from LMCache.
echo "[Phase 3 / Step 9] Request A — expecting LMCache hit after vLLM restart"
L1_READ_BEFORE=$(scrape_metric "lmcache_mp_l1_read_chunks_total")
OUTPUT_5=$(send_completion "${PROMPT_FILE}" 50)
echo "Output 5: ${OUTPUT_5}"
sleep 2
L1_READ_AFTER=$(scrape_metric "lmcache_mp_l1_read_chunks_total")
READ_DELTA=$((L1_READ_AFTER - L1_READ_BEFORE))
echo "L1 read chunks delta: ${READ_DELTA}"
if [ "${READ_DELTA}" -lt 1 ]; then
  echo "❌ No L1 read activity after vLLM restart (expected cross-instance cache hit)"
  false
fi
echo "✅ LMCache cross-instance hit verified (${READ_DELTA} chunks read)"

# Verify every output is identical. Where Phase 2 / Step 5.7 ran, only requests
# that took the same path are compared: cold (1, 3) and LMCache hit (2, 4, 5).
echo "[Phase 3 / Step 10] Verifying output consistency"
if [ "${NATIVE_HIT_REFERENCE}" = "1" ]; then
  OUTPUT_PAIRS="1:3 2:4 2:5"
else
  OUTPUT_PAIRS="1:2 1:3 1:4 1:5"
fi
for output_pair in ${OUTPUT_PAIRS}; do
  reference_var="OUTPUT_${output_pair%:*}"
  output_var="OUTPUT_${output_pair#*:}"
  if [ "${!reference_var}" != "${!output_var}" ]; then
    echo "❌ Output mismatch between request ${output_pair%:*} and request ${output_pair#*:}"
    echo "  Output ${output_pair%:*}: ${!reference_var}"
    echo "  Output ${output_pair#*:}: ${!output_var}"
    false
  fi
done
echo "✅ Outputs are identical (${OUTPUT_PAIRS}) — reset does not alter inference results"

# Negative test: a completely different prompt should NOT hit the cache
echo "[Phase 3 / Step 11] Request B (different prompt) — expecting cache MISS"
PROMPT_FILE_B="/tmp/build_${BUILD_ID}_phase3_prompt_b.txt"
python3 -c "
# A completely different prompt that shares no prefix with prompt A
story_b = '''In the year 2147, humanity established its first permanent colony on Mars. The settlement, named Arcadia, housed three thousand researchers and engineers working to terraform the red planet. Chief botanist Dr. Yuki Tanaka spent her days in the greenhouse domes, cultivating genetically modified crops that could thrive in Martian soil. The atmospheric processors hummed day and night, slowly converting carbon dioxide into breathable oxygen. It was tedious work measured in decades, but the colonists were patient. Every morning, Dr. Tanaka checked her instruments and recorded the oxygen levels in her logbook. Today the readings showed'''
print(story_b, end='')
" > "${PROMPT_FILE_B}"
L1_READ_BEFORE=$(scrape_metric "lmcache_mp_l1_read_chunks_total")
OUTPUT_B=$(send_completion "${PROMPT_FILE_B}" 50)
echo "Output B: ${OUTPUT_B}"
wait_for_metric_change "lmcache_mp_l1_read_chunks_total" "${L1_READ_BEFORE}" 5 || true
L1_READ_AFTER=$(scrape_metric "lmcache_mp_l1_read_chunks_total")
READ_DELTA=$((L1_READ_AFTER - L1_READ_BEFORE))
echo "L1 read chunks delta for new prompt: ${READ_DELTA}"
if [ "${READ_DELTA}" -gt 0 ]; then
  echo "❌ Unexpected cache hit on a completely different prompt — metrics may be unreliable"
  false
fi
echo "✅ Cache miss confirmed for different prompt — metrics are trustworthy"

# One representative model, transfer mode, and RPC transport reuse this environment.
if [[ "$VLLM_MODEL_ID" == "facebook/opt-125m" &&
      "$LMCACHE_MP_TRANSFER_MODE" == "lmcache_driven" &&
      "$LMCACHE_REQUEST_TRANSPORT" == "grpc" ]]; then
  echo "=== Shared fault tolerance and restart recovery (Phase 4) ==="
  MP_SCRIPTS="${SHARED_SCRIPTS_DIR}/../../.buildkite/k3_tests/multiprocess/scripts"
  export MP_TEST_PID_FILE="$ARTIFACT_DIR/recovery-pids.txt"
  printf '%s\n%s\n' "$LMCACHE_PID" "$VLLM_PID" > "$MP_TEST_PID_FILE"
  export MP_TEST_LMCACHE_LAUNCH_SCRIPT
  export MODEL="$VLLM_MODEL_ID" BUILD_ID VLLM_PORT LMCACHE_MP_TRANSFER_MODE
  export ENGINE_PORT="$VLLM_PORT"
  export CHUNK_SIZE="$LMCACHE_CHUNK_SIZE"
  export LMCACHE_PORT="$LMCACHE_REQUEST_PORT" LMCACHE_HTTP_PORT
  export ENGINE_LOG_FILE="$VLLM_LOG"
  export LMCACHE_RESTART_LOG="$ARTIFACT_DIR/lmcache_restart.log"
  export RESULTS_DIR="$ARTIFACT_DIR/recovery"
  export RR_NUM_REQUESTS=4 RR_REQUEST_LEN=512
  # BF16 OPT-125m: 12 layers * K/V * 12 heads * 64 dimensions * 2 bytes.
  # Offline vLLM registers its local model path instead of the served model ID.
  export RR_TOKENS_PER_GB=$((1024 * 1024 * 1024 / 36864))
  export RR_EXCLUDE_REGISTRATIONS="$ARTIFACT_DIR/registrations-before-vllm-restart.json"
  RR_PREPARE_ONLY=1 RR_EXPECTED_WORKERS=1 \
    bash "$MP_SCRIPTS/workloads/common/restart-recovery.sh"
  FT_REUSE_SERVICES=1 NUM_PROMPTS=16 RANDOM_INPUT_LEN=512 RANDOM_OUTPUT_LEN=32 \
    FT_REQUEST_RATE=2 FT_KILL_DELAY=1 \
    bash "$MP_SCRIPTS/workloads/vllm/fault-tolerance.sh"
  RR_SERVER_STOPPED=1 bash "$MP_SCRIPTS/workloads/common/restart-recovery.sh"
  LMCACHE_PID=$(sed -n '1p' "$MP_TEST_PID_FILE")
  echo "✅ Shared fault tolerance and restart recovery passed"

  echo "=== Restart between heartbeats (Phase 5) ==="
  stop_vllm
  cp "$VLLM_LOG" "$ARTIFACT_DIR/vllm-slow-recovery.log"
  GAP_DIR="$RESULTS_DIR/heartbeat_gap"
  mkdir -p "$GAP_DIR"
  curl -fsS --max-time 10 "http://localhost:${LMCACHE_HTTP_PORT}/status" \
    > "$GAP_DIR/status-before-vllm-start.json"
  VLLM_MP_HEARTBEAT_INTERVAL=90
  # Anchor the deadline before either heartbeat thread can start.
  HEARTBEAT_START_BOUND=$(python3 -c 'import time; print(time.monotonic())')
  start_vllm
  printf '%s\n%s\n' "$LMCACHE_PID" "$VLLM_PID" > "$MP_TEST_PID_FILE"

  (
    source "$MP_SCRIPTS/workloads/helpers.sh"
    source "$MP_SCRIPTS/workloads/verification/l1-round-trip-verification.sh"
    verify_fast_restart_cache() {
      local phase="$1"
      PROMPT_FILE="$GAP_DIR/$phase.prompt"
      OUT_A="$GAP_DIR/$phase.cold"
      OUT_B="$GAP_DIR/$phase.hit"
      MAX_TOKENS=8
      printf '%s %s\n' "$BUILD_ID" "$phase" > "$PROMPT_FILE"
      l1_round_trip_build_prompt "$GAP_DIR/$phase.body" "$phase" 4
      cat "$GAP_DIR/$phase.body" >> "$PROMPT_FILE"
      l1_round_trip_verify_cache_service "$phase"
    }
    wait_for_fast_restart_store() {
      local PROMPT_FILE="$GAP_DIR/recovery_probe.prompt"
      local MAX_TOKENS=8
      local writes_before writes_after deadline
      printf '%s recovery probe\n' "$BUILD_ID" > "$PROMPT_FILE"
      l1_round_trip_build_prompt "$GAP_DIR/recovery_probe.body" recovery_probe 4
      cat "$GAP_DIR/recovery_probe.body" >> "$PROMPT_FILE"
      writes_before=$(l1_round_trip_metric lmcache_mp_l1_write_chunks_total)
      deadline=$((SECONDS + 30))
      while ((SECONDS < deadline)); do
        COMPLETION_TIMEOUT=$((deadline - SECONDS + 1)) \
          l1_round_trip_send_completion "$GAP_DIR/recovery_probe.output" recovery_probe
        sleep 1
        writes_after=$(l1_round_trip_metric lmcache_mp_l1_write_chunks_total)
        if ((writes_after > writes_before)); then
          return 0
        fi
      done
      echo "FAIL: Worker re-registered but completed no L1 writes after the fast restart" >&2
      return 1
    }
    verify_fast_restart_cache before_fast_restart
    python3 "$MP_SCRIPTS/workloads/verification/heartbeat-gap.py" \
      "$GAP_DIR" "$HEARTBEAT_START_BOUND" "$VLLM_MP_HEARTBEAT_INTERVAL"
    wait_for_fast_restart_store
    verify_fast_restart_cache after_fast_restart
  )
  if grep -Fq "entering degraded mode" "$VLLM_LOG"; then
    echo "❌ vLLM entered degraded mode during the fast-restart scenario"
    false
  fi
  echo "✅ Fast restart recovered without entering degraded mode"
fi

echo "[Phase 3 / Step 12] Cleaning up"
stop_vllm
cleanup_processes
echo "✅ Phase 3 cleanup completed"

echo ""
echo "=========================================="
echo "✅ All enabled CPU E2E phases passed"
echo "=========================================="

# Make sure lmcache/vllm processes started in this run are reaped so
# the next CI step does not collide on their default request/HTTP ports.
cleanup_processes

# Upload artifacts BEFORE deleting the workspace
upload_artifacts
cleanup_workspace
