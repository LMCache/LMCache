# Buildkite Web UI Setup: Unit Tests

**Steps editor**: the upload step for `.buildkite/k3_tests/unit/pipeline.yml`.

**GitHub settings**:
- Filter builds using a conditional: `build.pull_request.labels includes "full" && build.pull_request.draft != true`
- Rebuild on PR label change: Yes
- Build when pull request is opened or updated: Yes
- Build when pull request becomes ready for review: Yes
- Skip when pull request has existing build for commit and branch: **No**

**Builds settings**: Cancel Intermediate Builds: Yes, so a new push cancels the
running build of the previous commit.

`buildkite/k3-unit-tests` is a required check on `dev`. Like the other
label-gated GPU pipelines, it only builds non-draft PRs carrying the `full`
label (added manually by a maintainer or automatically by
`.github/workflows/automerge-labeler.yml` when auto-merge is enabled), and
never builds draft commits. Non-draft PRs without `full` will show
`buildkite/k3-unit-tests` as pending until a maintainer adds `full` or enables
auto-merge; adding `full` or clicking "Ready for review" on a labeled PR builds
the current commit.

Converting the PR back to draft cancels its running build
(`.github/workflows/pr_draft_cancel_buildkite.yml`); that is why "Skip ...
existing build" must be off, or the next ready-for-review on the same commit
would leave the required check canceled. Removing the `full` label (for
example, by disabling auto-merge) does not cancel an already-running build; it
runs to completion unless canceled manually, superseded by a new push, or
converted to draft.

Why gate on `full` and non-draft (PR CI baseline, 2026-10-17 to 2026-11-15,
805 GPU-h of unit tests):
- 46% of those GPU-hours (372 GPU-h) ran on draft commits; `draft != true`
  removes them.
- Gate-on-GHA alternatives would delay labeled PRs by the GitHub runner queue
  (14 min p50 / 160 min p90 after Code Quality; 72 min p50 / 298 min p90 after
  `test.yml` and `cpu_device.yml`) for modest savings (~25–80 GPU-h).
- Requiring `full` instead defers 1-GPU unit-test runs across pre-approval
  ready-for-review pushes until a maintainer adds `full` or enables auto-merge,
  while still running immediately in parallel once labeled.

**Rollout order & open PRs**:
1. Before merging, have a Buildkite admin confirm the filter syntax and
   `Rebuild on PR label change: Yes` setting in the `k3-unit-tests` Web UI.
2. Merge this PR, then immediately apply the filter and `Rebuild on PR label
   change: Yes` in the Buildkite Web UI (between merge and the UI update, the
   old filter still triggers on ready-for-review PRs).
3. One-time open-PR sweep: after switching the Web UI filter, maintainers (or
   the rollout owner) should add `full` or enable auto-merge on any
   already-open ready PRs that are ready to land; remaining open ready PRs
   will stay pending until a maintainer labels them `full` or enables
   auto-merge.

> Builds whose only changes are docs/`*.md`/`LICENSE`/`.github/**` auto-pass
> via the [path filter](../README.md#path-based-skip-auto-pass-on-docs-only-changes).
> Add `force-ci` label to the PR to bypass.
