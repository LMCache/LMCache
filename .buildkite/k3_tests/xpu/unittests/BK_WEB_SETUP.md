# Buildkite Web UI Setup: XPU Smoke Test

**Steps editor**: paste the contents of `buildkite-pipeline.yml`.

**GitHub trigger settings**:
- Filter: `build.pull_request.labels includes "xpu" || build.pull_request.labels includes "full"`
- Rebuild on PR label change: Yes
- Skip queued / cancel running branch builds: Yes

The scheduled nightly builds an XPU CI candidate from the current
`vllm/vllm-openai-xpu:nightly` digest. Its Dockerfile installs DPC++ using
`.buildkite/k3_tests/xpu/install_xpu_dpcpp_compiler.sh` and preinstalls
`requirements/common.txt`, `requirements/test.txt`, and MP extras
(`lm-eval[api]`, pandas, matplotlib), but does not install LMCache.
Job setup still resolves requirements so PR dependency changes are applied.
During nightly validation, both XPU pipelines install a wheel
built by this run. They download the GitHub Actions artifact by ID, verify
its SHA-256, take the wheel built for the candidate image's Python (the
artifact holds one per CPython ABI), and install it with its declared runtime
dependencies using `uv pip install` in the same immutable candidate image.
Dependency resolution may change installed package versions, as with source
installs.
Wheel validation uses a temporary import directory linking the repository's
`tests`, `benchmarks`, and `setup_extensions`, followed by site-packages;
the checkout itself is not on `PYTHONPATH`. Spawned workers can import test
helpers without importing source `lmcache` instead of the installed wheel.
The Buildkite checkout must match the GitHub Actions source commit; candidate
validation refuses PR-base pre-merges so tests and wheel use the same revision.
The temporary directory remains available for the lifetime of the job pod.
Ordinary Buildkite runs still install LMCache from source. Only when
both nightly Buildkite builds pass does the nightly pin that same candidate
image digest on `buildkite_latest_tested_vllm`; failures keep the previous pin.
No additional image is built after validation.
Both XPU pipelines print the installed vLLM version in the Buildkite job log
after setting up LMCache, rather than relying on the image tag.
The same verified run also records the upstream vLLM XPU base image digest on
`github_nightly_tested_vllm` for provenance; it is distinct from the CI image.
Candidate builds pass `XPU_CANDIDATE_IMAGE` to the XPU pod; ordinary builds
resolve the previously promoted image from the pin branch.
The image keeps the upstream `vllm serve` entrypoint. `BASH_ENV` loads oneAPI
in noninteractive Bash jobs (including those launched by Buildkite); a
non-Bash command must source `/opt/intel/oneapi/setvars.sh` separately if it
needs the compiler environment.

The verifier triggers the existing `unit-tests-xpu` and `xpu-mp-test` Buildkite
pipelines with `branch: xpu-nightly` and the exact GitHub Actions source commit.
This separates nightly builds from ordinary PR builds when Buildkite skips
queued or cancels running builds on the same branch; it does not require a
separate nightly pipeline or checkout of an `xpu-nightly` Git branch. Configure
`BUILD_KITE_API_TOKEN` as a secret with `read_builds` and `write_builds` scopes.
The existing `DOCKERHUB_USERNAME` / `DOCKERHUB_TOKEN` must be able to push to
the public `lmcache/vllm-openai-xpu-ci` repository; XPU nodes must be able to
pull it.
The `buildkite-git-creds` Kubernetes secret on the XPU queue must contain
`GITHUB_TOKEN` with GitHub Actions artifact read permission for `LMCache/LMCache`.
GitHub Actions must be able to update `buildkite_latest_tested_vllm`.

### Trigger strategy

The XPU pipeline is label-gated for PRs:

| Condition | Result |
|-----------|--------|
| PR label includes `xpu` | upload the XPU pipeline |
| PR label includes `full` | upload the XPU pipeline |
| any docs/asset-only change | path filter skips upload |
| any change under `.buildkite/` | path filter forces upload |

The path filter treats the following as trivial for the k3 test harness:

- `*.md`, `LICENSE*`, `NOTICE*`
- `.gitignore`, `.gitattributes`, `.editorconfig`, `.mailmap`, `CODEOWNERS`
- anything under `docs/`, `asset/`, or `.github/`

If you need the XPU pipeline to run for a docs/asset-only PR, add the
`force-ci` label.


## Required host setup

Before creating the pipeline, prepare the machine that will run the `intel-xpu` queue:

1. Run [setup-cluster.sh](../../../k3_harness/setup-cluster.sh) to install K3s, the GPU Operator, and the shared host volumes.
2. Run [install-agent-stack.sh](../../../k3_harness/install-agent-stack.sh) with a Buildkite agent token and a GitHub token.


## Buildkite UI snippet

If you want to create the pipeline manually, paste this into the Steps editor:

```yaml
agents:
  queue: "intel-xpu"

steps:
  - label: ":pipeline: Upload pipeline"
    command: bash .buildkite/k3_tests/common_scripts/upload-pipeline.sh .buildkite/k3_tests/xpu/unittests/pipeline.yml
```

## What this pipeline does

- Runs the XPU smoke test on the `intel-xpu` queue
- Uses the latest Buildkite-verified XPU `image@sha256:...` from
  `tested_runtimes.jsonl`; until the first pin, UT uses
  `vllm/vllm-openai-xpu:v0.26.0` and MP retains its previous public ECR image.
- Before installing dependencies or running tests, verifies that PyTorch sees
  exactly one XPU, matching the pod's request, and can read its Level Zero UUID.
  As a one-time troubleshooting exception, it logs only the canonical UUID
  (`level_zero_uuid=...`) when Buildkite reports the `intel-xpu` agent queue
  and the current time is strictly before **2026-12-29 05:34 UTC**. If the
  queue is missing or different, or the deadline has passed, the same checks
  still run without printing the UUID. Unexpected UUID formats are not logged.
  The probe does not collect the Kubernetes node name or PCI BDF. The UUID is
  a runtime identifier, not a board serial number; the cutoff does not remove
  UUIDs from previously published logs. This gate controls the probe's output,
  not what PR code can log.
- Installs LMCache from source via `setup-lmcache-only-env.sh`

## TODO

- Refine the XPU path filter if additional XPU-only subtrees need to be excluded

- Refactor unit tests targeting multiple devices.

- Enable more `xpu` tests within current CI architecture.
