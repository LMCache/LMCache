# Buildkite Web UI Setup: Ascend 910B NPU Unit Tests

**Steps editor**: paste the contents of `buildkite-pipeline.yml` after that file is on `dev`.

**GitHub trigger settings**:
- Filter: `(build.pull_request.labels includes "npu" || build.pull_request.labels includes "full") && build.pull_request.draft != true`
- Rebuild on PR label change: Yes
- Skip queued / cancel running branch builds: Yes

This pipeline runs the Ascend 910B unit-test flow while making PR admission
opt-in so the NPU queue is only used when requested.

### Trigger strategy

| Condition | Result |
|-----------|--------|
| PR label includes `npu` | upload the Ascend pipeline |
| PR label includes `full` | upload the Ascend pipeline |
| any docs/asset-only change | path filter skips upload |
| a relevant code or test change | path filter uploads the pipeline |

The path filter treats the following as trivial:

- `*.md`, `LICENSE*`, `NOTICE*`
- `.gitignore`, `.gitattributes`, `.editorconfig`, `.mailmap`, `CODEOWNERS`
- anything under `docs/`, `asset/`, or `.github/`

If you need the Ascend pipeline to run for a docs/asset-only PR, add the
`force-ci` label.

## What this pipeline does

- Runs the Ascend NPU unit tests in `.buildkite/k3_tests/ascend/pipeline.yml` on queue `Ascend910B`
- Admits PRs carrying the `npu` or `full` label
- Covers multiprocess tests and NPU platform tests
- Then runs a two-NPU vLLM end-to-end: a baseline server and an LMCache server, one completion each
