# LMCache Release Automation

This document describes the automated Release Candidate (RC) cutting and
Stable promotion workflows:

- `.github/workflows/auto_release_rc.yml`
- `.github/workflows/promote_stable_release.yml`
- `.github/scripts/auto_release.py`

Both workflows keep `.github/workflows/publish.yml`, all 14 sub-workflows, and
the existing PyPI Trusted Publishing (OIDC) configuration completely unchanged.

## 1. One-Time External Setup (Repository Admin)

1. **GitHub Environments (`release-rc` and `release-stable`) & Secret (`RELEASE_AUTOMATION_TOKEN`)**
   - Create two GitHub Environments, both with **deployment branches restricted
     strictly to `dev`**:
     - `release-rc` (no required reviewers; used by `publish-rc`).
     - `release-stable` (**Required reviewers:** Maintainers / Admins; used by
       `approve-and-create-stable`).
   - Create either a GitHub App installation token or a fine-grained PAT scoped
     **only** to `LMCache/LMCache` with **`Contents: write`** permission, and
     store it as Environment secret `RELEASE_AUTOMATION_TOKEN` in both
     `release-rc` and `release-stable` (never as an unrestricted repository
     secret).
   - Why a dedicated token is used: pushing the tag with `GITHUB_TOKEN` causes
     GitHub to skip `on: push: tags` on `publish.yml`, while creating the GitHub
     Release with `RELEASE_AUTOMATION_TOKEN` triggers `publish.yml`
     `on: release: types: [published]` **exactly once** without modifying
     `publish.yml` or PyPI Trusted Publishing.
   - Before pushing any tag, both workflows preflight `RELEASE_AUTOMATION_TOKEN`
     (`GET /repos/{repo}` checking `permissions.push == true`) and fail closed
     if the token is missing, expired, or lacks `Contents: write`.

2. **Pause / Resume (Kill Switch)**
   - Use GitHub Actions' built-in **Disable workflow / Enable workflow** control
     on `Auto Release RC` (Actions → Auto Release RC → `...` → Disable workflow)
     to pause or resume the 5-day RC schedule with 0 runner minutes.
   - To require human approval before each RC cut without pausing the schedule,
     temporarily add **Required reviewers** to the `release-rc` Environment.

## 2. Why `authorize` Requests `contents: write`

GitHub REST API `GET /repos/{owner}/{repo}/collaborators/{username}/permission`
requires push access on the repository; a read-only `GITHUB_TOKEN` receives
HTTP 403. To verify `role_name` (`admin`/`maintain`) fail-closed without falling
back to `author_association` and without exposing secrets on `dry_run`:

- Both workflows isolate actor verification into a dedicated `authorize` job
  with `permissions: { contents: write }`, **zero secrets**,
  `persist-credentials: false`, and only an HTTP GET call.
- `plan` and `validate` remain strictly read-only (`contents: read` /
  `actions: read`) with zero secrets.

## 3. RC Selection and Stable Promotion Rules

- **RC selection (`auto_release_rc.yml`):**
  - Runs automatically every 5 days (`0 2 */5 * *`), plus manual
    `workflow_dispatch` (`dry_run`, `base_version`, `target_sha`).
  - Walks `--first-parent` of `dev` since the previous release.
  - Requires `Detect changes`, all 11 core PyPI build jobs, and
    `Run code quality checks / Check code quality` to pass on `publish.yml`.
  - Commits validly skipped by `Detect changes` path filters are not cut; the
    script walks back to the latest green commit (or exits 0 with
    `should_release=false` if all new commits were validly skipped).
  - Does not require `Run tests / *` or optional hardware builds (ROCm, XPU,
    MUSA, RBLN) to cut an RC (`publish.yml` still enforces its full test and
    release gates before uploading to PyPI).
  - Automatically resets to `rc1` of the next patch version after a new Stable
    release is published (e.g. `v0.5.10` -> `v0.5.11rc1`).
  - Emits `::warning::` and logs details in `GITHUB_STEP_SUMMARY` and release
    notes whenever `target_sha != dev HEAD`.

- **Stable promotion (`promote_stable_release.yml`, `workflow_dispatch` only):**
  - Requires `rc_tag` (e.g. `v0.5.10rc1`) and optional `dry_run` (default
    `true`), allowing maintainers to promote **any specific RC** (not only the
    latest RC).
  - Verifies the GitHub Pre-release (`draft == false`, `prerelease == true`),
    dereferenced Git tag commit SHA, `target_sha` ancestry on `dev`, strict
    PEP 440 monotonicity (`stable_tag > latest_stable` and absent in git tags
    and GitHub Releases), and all 5 core packages (`lmcache`, `lmcache-cli`,
    `lmcache-client`, `lmcache-rust-raw-block-io`, `lmcache-nixl`) on both
    GitHub Pre-release assets (`size > 0`) and PyPI JSON API (HTTP 200,
    non-yanked, no `GITHUB_TOKEN` sent to `pypi.org`).
  - Re-verifies TOCTOU invariants (`target_sha` and `stable_tag`) after
    `release-stable` Environment approval before pushing `vX.Y.Z` and creating
    the Stable Release (`make_latest=true`).

## 4. Dry-Run Rehearsal and Recovery (PyPI Immutability)

1. **Dry-run rehearsal:** Run `workflow_dispatch` with `dry_run=true` on
   `auto_release_rc.yml` and `promote_stable_release.yml`. Confirm HTTP 200 in
   `authorize`, inspect `GITHUB_STEP_SUMMARY`, and confirm no tags or releases
   are created.
2. **Kill switch (0 minutes):** Click **Disable workflow** on `Auto Release RC`
   in the GitHub Actions UI to immediately stop scheduled RC runs.
3. **Failure before tag push (`authorize`/`plan`/`validate`/missing secret):**
   No external side effects occurred; fix configuration and re-run.
4. **Failure after Release creation, before PyPI upload (e.g., `publish.yml`
   tests fail):** Use "Re-run failed jobs" for transient failures, or fix `dev`
   and cut `rc(N+1)`.
5. **Failure in optional Docker/Device jobs after all 5 core PyPI packages
   succeeded:** Never delete or move tags; use "Re-run failed jobs" on the
   `publish.yml` run.
6. **Partial PyPI upload failure:** PyPI versions are immutable. Never delete or
   move tags or attempt to re-upload the same version. Yank the broken release
   on PyPI if needed and ship a new version (`rc(N+1)` or patch/`.post1`).
