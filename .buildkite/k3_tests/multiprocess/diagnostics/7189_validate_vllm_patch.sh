# SPDX-License-Identifier: Apache-2.0

vllm_logs="$VLLM_LOG"
probe=.buildkite/k3_tests/multiprocess/diagnostics/7189_probe.py
run_pair() {
  local label="$1"
  VLLM_LOG="$RR_7189_DIR/$label-native-vllm.log"
  export VLLM_CPU_NUM_OF_RESERVED_CPU=2
  start_vllm native
  grep -q 'OMP_NUM_THREADS=30' "$VLLM_LOG"
  python "$probe" native "$VLLM_PORT" "$VLLM_MODEL_ID"
  mv "$RR_7189_DIR/native.json" "$RR_7189_DIR/$label-native.json"
  stop_vllm

  VLLM_LOG="$RR_7189_DIR/$label-lmcache-vllm.log"
  unset VLLM_CPU_NUM_OF_RESERVED_CPU
  start_vllm
  grep -q 'OMP_NUM_THREADS=30' "$VLLM_LOG"
  python "$probe" dev "$VLLM_PORT" "$VLLM_MODEL_ID" "$LMCACHE_HTTP_PORT"
  mv "$RR_7189_DIR/dev.json" "$RR_7189_DIR/$label-lmcache.json"
  stop_vllm
  VLLM_LOG="$vllm_logs"
}

export VLLM_CPU_ATTN_SPLIT_KV=1

checkout="$(mktemp -d)"
git -C "$checkout" init -q
git -C "$checkout" fetch --depth=1 https://github.com/maobaolong/vllm.git "$RR_7189_VLLM_PATCH"
git -C "$checkout" checkout --detach FETCH_HEAD
test "$(git -C "$checkout" rev-parse HEAD)" = "$RR_7189_VLLM_PATCH"
uv pip install cmake ninja jinja2 regex pytest tblib
if ! dpkg -s libnuma-dev >/dev/null 2>&1; then
  sudo -n apt-get update -y -o Acquire::Retries=3
  sudo -n apt-get install -y --no-install-recommends libnuma-dev
fi
build="$checkout/build"
cmake -S "$checkout" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVLLM_TARGET_DEVICE=cpu -DVLLM_PYTHON_EXECUTABLE="$(command -v python)" \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
cmake --build "$build" --target _C --parallel 8
site_dir="$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"
cmake --install "$build" --component _C --prefix "$checkout"
install -m 644 "$site_dir/vllm/_version.py" "$checkout/vllm/_version.py"
export PYTHONPATH="$checkout${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import vllm; print("7189 source checkout", vllm.__file__)'

export VLLM_CPU_ATTN_FIXED_KV_SPLITS=1
python - <<'PY'
import struct
import torch
from vllm import _cpu_ops as ops
from vllm.platforms import current_platform

current_platform.import_kernels()
for query_len in (498, 114, 1):
    seq_len = 499 if query_len == 1 else 498
    metadata = ops.cpu_attn_get_scheduler_metadata(
        1, 12, 12, 64, torch.tensor([seq_len], dtype=torch.int32),
        torch.bfloat16, torch.tensor([0, query_len], dtype=torch.int32),
        True, -1, 'vec', True, fixed_kv_splits=True,
    )
    # AttentionMetadata stores the ISA and three int32 counters after the
    # padded task counter. Inspect the reduction count in this diagnostic only.
    _, work_items, reduction_items, split_items = struct.unpack_from(
        '=4i', metadata.numpy().tobytes(), 64
    )
    print(f'7189 active split-KV query_len={query_len} work_items={work_items} '
          f'reduction_items={reduction_items} split_items={split_items}', flush=True)
    assert reduction_items > 0 and split_items >= 2 * reduction_items
PY
run_pair fixed

python - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ['RR_7189_DIR'])
for variant in ('fixed',):
    for path in ('native', 'lmcache'):
        row = json.loads((root / f'{variant}-{path}.json').read_text())
        comparison = row['comparison']
        assert comparison['generation_diverged'] == (variant == 'baseline'), row
        if path == 'native':
            assert comparison['cold_cached_tokens'] == 0
            assert comparison['hit_cached_tokens'] == 384
        else:
            assert comparison['cold_write_chunks'] == 3
            assert comparison['cold_read_chunks'] == 0
            assert comparison['hit_read_chunks'] == comparison['hit_loaded_chunks'] == 3
        print('7189 validated', variant, path, row['cold']['generated_token_ids'],
              row['hit']['generated_token_ids'], comparison, flush=True)
PY


(
  cd "$checkout"
  python -m pytest -q tests/kernels/attention/test_cpu_attn.py -k fixed_kv_splits_match_cached_prefill
)
