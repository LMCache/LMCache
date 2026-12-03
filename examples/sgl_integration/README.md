# SGLang & LMCache Integration

This example shows how to use SGLang & LMCache Integration.

## Install
```bash
pip install --upgrade pip
pip install sglang lmcache
```

## Run

LMCache's MP (multi-process) connector is the default. SGLang dials a
standalone `lmcache server` daemon over ZMQ at the host/port from the YAML.

Create `lmcache_config.yaml` with:
```yaml
# MP mode: SGLang dials the standalone `lmcache server` at this host/port.
mp_host: 127.0.0.1
mp_port: 5556

# Optional vLLM-compatible connector setting. Use `lmcache_driven` or `auto`
# instead when running a hybrid model with multiple KV transfer groups.
extra_config:
  lmcache.mp.mp_transfer_mode: engine_driven
```

When this setting is absent, `LMCACHE_MP_TRANSFER_MODE` may select the mode;
otherwise CUDA defaults to the existing LMCache-driven path.

Terminal 1 — start the LMCache daemon (host/port must match
`mp_host` / `mp_port` in `lmcache_config.yaml`):
```bash
lmcache server --host 127.0.0.1 --port 5556 --l1-size-gb 4 \
  --eviction-policy LRU --supported-transfer-mode engine_driven
```

The client and server must select compatible transfer modes. Engine-driven
transfer currently supports one transfer group, matching the vLLM connector.

Terminal 2 — start SGLang with LMCache enabled:
```bash
python -m sglang.launch_server --model-path Qwen/Qwen2.5-14B-Instruct --port 30000 --tp 2 --page-size 32 --enable-lmcache --lmcache-config-file lmcache_config.yaml
```

If you hope to run the benchmark, please refer to `https://github.com/sgl-project/sglang/tree/main/benchmark/hicache`

## Amazon Ergo

Use an [Ergo-enabled SGLang build](https://www.sglang.io/blog/amazon-ergo-day0-support)
and install LMCache from this checkout in the same environment. The example
uses the `Amazon-FMR/Ergo` MXFP4 **weight** checkpoint on four GB300 GPUs.
Its 16 full-attention and 48 sliding-window layers register as separate
LMCache object groups. The SWA group retains a 512-token window.

Start LMCache with separated object groups:

```bash
lmcache server --host 127.0.0.1 --port 5556 --l1-size-gb 16 \
  --eviction-policy LRU --chunk-size 256 --separate-object-groups \
  --supported-transfer-mode lmcache_driven 2>&1 | tee /tmp/lmcache-ergo.log
```

Use this connector config:

```yaml
mp_host: 127.0.0.1
mp_port: 5556
extra_config:
  lmcache.mp.mp_transfer_mode: lmcache_driven
```

Save it as `lmcache_config.yaml` and start SGLang:

```bash
SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK=4096 \
python -m sglang.launch_server \
  --model-path Amazon-FMR/Ergo --host 127.0.0.1 --port 30000 \
  --tp-size 4 --ep-size 4 --enable-shared-experts-attn-tp \
  --enable-fp32-lm-head --mem-fraction-static 0.85 --swa-full-tokens-ratio 0.03 \
  --page-size 64 --kv-cache-dtype bf16 \
  --enable-lmcache --lmcache-config-file "$PWD/lmcache_config.yaml"
```

Run the cache check from the LMCache checkout:

```bash
MODEL=Amazon-FMR/Ergo CHUNK_SIZE=256 SGLANG_PORT=30000 \
  BUILD_ID=ergo LMCACHE_LOG=/tmp/lmcache-ergo.log RESULTS_DIR=/tmp/lmcache-ergo \
  python .buildkite/k3_tests/multiprocess/scripts/workloads/sglang/sglang_bit_correctness.py \
  ergo_correctness --output-tokens 1
```

The check warms the cache, measures a GPU radix-cache hit, flushes SGLang's
cache, then requires a 1,024-token LMCache hit and matching output token IDs
and logprobs. Repeat with `--kv-cache-dtype fp8_e4m3`. Run one KV format at
a time per LMCache server for a given model and TP size. The dtype is part of
Ergo's external cache keys, so warm the cache again when upgrading from
untagged keys. The `--enable-lmcache` example uses colocated prefill/decode with
DSpark disabled.
