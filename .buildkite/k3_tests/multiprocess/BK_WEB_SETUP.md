# Buildkite Web UI Setup: Multiprocess Tests

**Steps editor**: paste contents of `buildkite-pipeline.yml` (fill in `HF_TOKEN`).

**GitHub trigger settings**:
- Filter: `build.pull_request.labels includes "mp" || build.pull_request.labels includes "full"`
- Rebuild on PR label change: Yes
- Skip queued / cancel running branch builds: Yes

Heavy test (2 GPUs, Docker-in-Docker, ~45 min) — run on `"mp"`/`"full"` label, not every PR.
PRs labeled `"skip expensive ci"` still trigger the upload step, but the repo
wrapper exits green before uploading heavy multiprocess jobs. Add `force-ci` to
run the full suite anyway.

> Builds whose only changes are docs/`*.md`/`LICENSE`/`.github/**` auto-pass
> via the [path filter](../README.md#path-based-skip-auto-pass-on-docs-only-changes).
> Changes under `.buildkite/` always run. Add `force-ci` label to the PR to
> bypass.

## Optional smoke pipeline: `k3-multiprocess-smoke`

0/1-GPU checks from `smoke-pipeline.yml`. They run only on a PR that is not a
draft and has both the `smoke` and the `full` label. Enabling auto-merge adds
`full` (`.github/workflows/automerge-labeler.yml`); a maintainer can also add it
by hand, which starts every other `full` lane too. `smoke` is added by hand.

`buildkite/k3-multiprocess-smoke` is an **optional** check: do not add it to the
required checks on `dev`.

**Steps editor**: paste contents of `buildkite-smoke-pipeline.yml` (fill in
`HF_TOKEN` on the web only, never in the repo).

**GitHub trigger settings**:
- Filter:

  ```text
  build.pull_request.labels includes "smoke" && build.pull_request.labels includes "full" && build.pull_request.draft != true
  ```

- Rebuild on PR label change: Yes
- Build when pull request becomes ready for review: Yes
- Skip when pull request has existing build for commit and branch: **No**.
  Converting a PR to draft cancels its running build; with this setting on, the
  next ready-for-review on the same commit might not build again.

**Rollout after merge**, in this order:
1. Unarchive or enable the `k3-multiprocess-smoke` pipeline in Buildkite.
2. Paste the steps and fill in `HF_TOKEN`.
3. Set the filter and the three settings above.
4. In the GitHub branch protection of `dev`, confirm that
   `buildkite/k3-multiprocess-smoke` is not a required check.
5. Try it on a ready PR that changes code: `smoke` alone must not start a build;
   adding `full` must start one that runs the test jobs.

**Reading the result**:
- No build: a label is missing or the PR is a draft.
- Passed: open the build to see whether tests ran. If the PR changes only
  docs/`*.md`/`LICENSE`/`.github/**`, the path filter ends the build green
  without running a test. Add `force-ci` to bypass the filter. Any other change
  runs the whole smoke pipeline.
- Soft-failed with exit status 42 (`vllm / client_wheel`): only the
  `engine_driven` mode failed. The build stays green; read the job's log.
- Failed: read the log of the failed job. The PR is not blocked.

GitHub does not wait for an optional check, so a PR can merge before smoke
finishes or after it fails. The `"skip expensive ci"` label stops only the heavy
pipeline, not smoke.
