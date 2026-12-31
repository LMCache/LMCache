# Buildkite Web UI Setup: Ascend 910B NPU Unit Tests

**Steps editor**: paste the contents of `buildkite-pipeline.yml` after that file is on `dev`.

**GitHub trigger settings**:
- Filter: `build.pull_request.labels includes "npu" && build.pull_request.draft != true`
- Rebuild on PR label change: Yes
- Skip queued / cancel running branch builds: Yes

Set the filter in Buildkite to avoid queuing the bootstrap for PRs without
`npu`. If the old filter still admits a `full` PR, the trusted bootstrap
checks for `npu` before uploading the unit and E2E jobs.

### Trigger strategy

| Condition | Result |
|-----------|--------|
| Draft PR or PR without `npu`, including `full` alone | No PR build |
| Ready PR with `npu`, with or without `full` | Apply the path filter |
| Ready PR with both `npu` and `force-ci` | Bypass the path filter |

The path filter treats the following as trivial:

- `*.md`, `LICENSE*`, `NOTICE*`
- `.gitignore`, `.gitattributes`, `.editorconfig`, `.mailmap`, `CODEOWNERS`
- anything under `docs/`, `asset/`, or `.github/`

## What this pipeline does

- Runs the Ascend NPU unit tests in `.buildkite/k3_tests/ascend/pipeline.yml` on queue `Ascend910B`
- Covers multiprocess tests and NPU platform tests
- Then runs a two-NPU vLLM end-to-end: a baseline server and an LMCache server, one completion each
