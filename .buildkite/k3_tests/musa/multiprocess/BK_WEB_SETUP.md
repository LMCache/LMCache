# Buildkite Web UI Setup: MUSA Unit and Multiprocess

These files back two Buildkite pipelines on the maintainer-provisioned
`MooreThreads` queue:

| Pipeline slug | Steps editor source | Uploaded definition |
| --- | --- | --- |
| `unit-tests-musa` | `unittests/buildkite-pipeline.yml` | `unittests/pipeline.yml` |
| `musa-mp-test` | `multiprocess/buildkite-pipeline.yml` | `multiprocess/pipeline.yml` |

The unit and multiprocess matrix steps use the MUSA container wrapper at
`.buildkite/k3_tests/musa/run-in-container.sh`. Serving checks deliberately
run through the shared multiprocess harness. There is no MUSA-specific serving
client or server lifecycle.

## Pipeline settings

Both uploaded definitions use:

```text
agents.queue = MooreThreads
MUSA_VISIBLE_DEVICES = 0
```

The unit and multiprocess hardware jobs share the
`lmcache/musa-hardware-smoke` concurrency group. Do not expose more than one
device to a job unless the pipeline and workload are explicitly updated for
multi-device coverage.

The multiprocess pipeline contains one matrix step with `vllm` and `sglang`
engine values. Both matrix jobs use the shared `lm_eval` workload and the same
MUSA container wrapper; the matrix value selects the vendor image and engine
adapter.

The vLLM and SGLang steps use separate images because their engine
dependencies differ. The test contract is shared:

1. run `lm_eval` once to populate LMCache;
2. clear the engine-local prefix/radix cache;
3. run `lm_eval` again;
4. require a positive LMCache L1 retrieval delta;
5. compare samples for vLLM and scores for SGLang.

SGLang uses score verification with `SCORE_TOLERANCE=0.01`. External-KV
restore is not required to produce byte-identical generated text.

## GitHub trigger settings

Use this condition for both pipelines:

```text
build.pull_request.labels includes "musa" || build.pull_request.labels includes "full"
```

Enable rebuild on PR label changes and cancel queued duplicate branch builds.
The common path filter loads `musa/filter.sh`, which keeps MUSA CI and MUSA
platform changes relevant while excluding unrelated device-specific platform
changes. Markdown, licenses, `docs/`, `asset/`, and `.github/` changes remain
trivial unless `force-ci` is used.

## Optional variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `MUSA_CI_IMAGE` | `registry.mthreads.com/mcctest/vllm-openai:v0.32.0-amd64-ph1-musa5.2.0-daily-20261219` | Override the unit/vLLM image |
| `MUSA_CI_PYTHON` | `python3` | Python executable inside the image |
| `TEST_SELECTOR` | unset | Pytest `-k` selector for unit tests |
| `MUSA_CI_MODEL_DIR` | `/data/models` | Host model directory mounted at `/models` in the serving container |
| `MODEL` | `/models/Qwen3-0.6B` | Model used by shared multiprocess workloads |
| `LIMIT` | `4` in MUSA pipeline | Number of `lm_eval` examples |
| `NUM_CONCURRENT` | `2` in MUSA pipeline | Concurrent `lm_eval` requests |
| `MUSA_E2E_STARTUP_TIMEOUT` | `600` | Engine readiness timeout in seconds |
| `MUSA_SGLANG_MAX_TOTAL_TOKENS` | `16384` | SGLang token budget |
| `MUSA_SGLANG_MEM_FRACTION_STATIC` | `0.50` | SGLang static memory fraction |
| `LMCACHE_METRIC_SETTLE_TIMEOUT_SECONDS` | `60` | Retrieval metric polling bound |
| `LMCACHE_METRIC_POLL_INTERVAL_SECONDS` | `1` | Retrieval metric polling interval |

## Required agent setup

The agent must provide:

1. a Linux MUSA host with a working driver and SDK;
2. Docker access with MUSA device integration;
3. the vendor vLLM image and the dedicated SGLang image;
4. compatible `torch`, `torch_musa`, `libmusart.so`, pip, curl, and engine
   dependencies;
5. `/data/models/Qwen3-0.6B` on the agent host;
6. package-index access for the current LMCache build and test requirements.

The wrapper mounts the checkout read-only, copies it to an ephemeral container
directory, installs the current requirements around the image's pinned
TorchMUSA stack, installs `musa-aiter==0.5.0`, and rebuilds LMCache with
`BUILD_WITH_MUSA=1`. Artifacts are written under `musa-ci-artifacts/`. Serving
logs are copied there on container exit, including on startup failure, before
ownership is restored.

## Buildkite UI snippets

```yaml
agents:
  queue: "MooreThreads"

steps:
  - label: ":pipeline: Upload pipeline"
    command: bash .buildkite/k3_tests/common_scripts/upload-pipeline.sh .buildkite/k3_tests/musa/unittests/pipeline.yml
```

```yaml
agents:
  queue: "MooreThreads"

steps:
  - label: ":pipeline: Upload pipeline"
    command: bash .buildkite/k3_tests/common_scripts/upload-pipeline.sh .buildkite/k3_tests/musa/multiprocess/pipeline.yml
```

## What is covered

- TorchMUSA import, device visibility, `libmusart.so`, and a tensor matmul;
- LMCache MUSA build and backend selection;
- the shared MUSA-compatible unit-test discovery and reports;
- vLLM and SGLang cold/warm `lm_eval` runs through the common multiprocess
  adapters and workloads;
- asynchronous-safe LMCache retrieval verification.

GDS/MuFile, MUSA memory/event IPC, multi-GPU coverage, and transfer
performance thresholds remain separate future lanes.
