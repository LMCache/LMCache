#!/usr/bin/env bash
# Two-NPU vLLM end-to-end: one baseline completion, then the same prompt twice
# through LMCache. vLLM prefix caching is off, so the second call can only
# skip prefill by loading the chunk the first call stored.
# shortcut: not the AMD 50x10000-token bench, upgrade when comparing throughput on Qwen3-14B.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${BUILDKITE_BUILD_CHECKOUT_PATH:-}" ]]; then
    _script_real="$(readlink -f "${SCRIPT_DIR}")"
    _checkout_real="$(readlink -f "${BUILDKITE_BUILD_CHECKOUT_PATH}")"
    case "${_script_real}" in
        "${_checkout_real}"|"${_checkout_real}"/*)
            echo "[ascend-ci] ERROR: refusing to run Ascend CI scripts from the job checkout" >&2
            exit 1
            ;;
    esac
fi
_e2e_npus="$(python3 "${SCRIPT_DIR}/pick_free_npus.py" "${ASCEND_RT_VISIBLE_DEVICES:-}")"
export ASCEND_RT_VISIBLE_DEVICES="${_e2e_npus}"
IFS=',' read -ra npus <<< "${ASCEND_RT_VISIBLE_DEVICES}"
NPU_BASELINE="${npus[0]}"
NPU_LMCACHE="${npus[1]}"
echo "--- :ascend: E2E NPUs: baseline=${NPU_BASELINE}, lmcache=${NPU_LMCACHE}"

# shellcheck source=./setup-env.sh
source "${SCRIPT_DIR}/setup-env.sh"

MODEL="${ASCEND_E2E_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
LOG_DIR="${ASCEND_CI_JUNIT_DIR}"
export LMCACHE_DEVICE_BACKEND=npu
KV='{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_connector_module_path":"lmcache.integration.vllm.lmcache_mp_connector","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":6555}}'
VLLM_ARGS=(--host 127.0.0.1 --max-model-len 2048 --max-num-seqs 1 --enforce-eager --gpu-memory-utilization 0.4 --no-enable-prefix-caching)

ASCEND_RT_VISIBLE_DEVICES="${NPU_LMCACHE}" \
    python -m lmcache.cli.main server \
    --host 127.0.0.1 --port 6555 --http-host 127.0.0.1 --http-port 7555 \
    --l1-size-gb 2 --no-l1-use-lazy --eviction-policy LRU \
    --chunk-size 256 --supported-transfer-mode auto \
    > "${LOG_DIR}/e2e-lmcache.log" 2>&1 &
LMCACHE_PID=$!

ASCEND_RT_VISIBLE_DEVICES="${NPU_BASELINE}" \
    python -m vllm.entrypoints.cli.main serve "${MODEL}" \
    "${VLLM_ARGS[@]}" --port 9000 > "${LOG_DIR}/e2e-vllm-baseline.log" 2>&1 &
BASELINE_PID=$!

ASCEND_RT_VISIBLE_DEVICES="${NPU_LMCACHE}" \
    python -m vllm.entrypoints.cli.main serve "${MODEL}" \
    "${VLLM_ARGS[@]}" --port 8000 --kv-transfer-config "${KV}" > "${LOG_DIR}/e2e-vllm-lmcache.log" 2>&1 &
LMCACHE_VLLM_PID=$!

cleanup_e2e() {
    kill "${LMCACHE_PID}" "${BASELINE_PID}" "${LMCACHE_VLLM_PID}" 2>/dev/null || true
    wait "${LMCACHE_PID}" "${BASELINE_PID}" "${LMCACHE_VLLM_PID}" 2>/dev/null || true
    local f
    for f in "${LOG_DIR}"/e2e-*.log; do
        [[ -f "${f}" ]] || continue
        redact_addresses < "${f}" > "${f}.tmp" && mv -f "${f}.tmp" "${f}" || rm -f "${f}.tmp"
    done
    cleanup_inner
}
trap cleanup_e2e EXIT

wait_ready() {
    local url="$1" pid="$2" i
    for ((i = 0; i < 60; i++)); do
        kill -0 "${pid}" 2>/dev/null || { echo "process ${pid} for ${url} exited" >&2; return 1; }
        python -c "import urllib.request; urllib.request.urlopen('${url}', timeout=5)" >/dev/null 2>&1 && return 0
        sleep 5
    done
    echo "${url} not ready within 300s" >&2
    return 1
}

if ! (wait_ready "http://127.0.0.1:7555/healthcheck" "${LMCACHE_PID}" \
    && wait_ready "http://127.0.0.1:9000/v1/models" "${BASELINE_PID}" \
    && wait_ready "http://127.0.0.1:8000/v1/models" "${LMCACHE_VLLM_PID}"); then
    for f in e2e-lmcache.log e2e-vllm-baseline.log e2e-vllm-lmcache.log; do
        echo "--- ${f}" >&2
        tail -n 40 "${LOG_DIR}/${f}" 2>/dev/null | redact_addresses >&2 || true
    done
    fail "Ascend vLLM e2e failed to become ready"
fi

python "${SCRIPT_DIR}/check_store_load.py" "${MODEL}" || fail "Ascend vLLM e2e completion failed"
echo "Ascend vLLM e2e stored one LMCache chunk and loaded it"
