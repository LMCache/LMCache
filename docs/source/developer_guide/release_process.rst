Automated RC and Stable Release Process
=======================================

This guide defines the release cadence, ownership, quality gates, and recovery
rules for automated release candidates (RCs) and manual stable promotions in
LMCache.

Release Period and Cadence
--------------------------

- **Automated RC cadence:** Every **3 days** (``0 2 */3 * *`` UTC via
  ``.github/workflows/auto_release.yml``), the workflow evaluates ``origin/dev``
  against the latest published stable release and the active RC. Maintainers
  can also trigger an immediate RC cut at any time via ``workflow_dispatch``
  with ``action=run_rc`` without waiting for the 3-day schedule.
- **Skip-if-unchanged:** If the newest passing ``dev`` source has not advanced
  since the active RC and the target version is unchanged (and no unfinished
  stable publication requires recovery), the automatic cycle is skipped.
- **Release Tracking Issue labels (``skip``, ``cut-rc``, & ``lgtm``):** Cutting
  an RC creates/updates an open Release Tracking Issue (``[Release] vX.Y.Z``,
  labeled ``release-tracker``), and comments on and closes any superseded
  tracker issue when the target version bumps:

  - Adding label ``skip`` (or ``release:skip``) pauses automatic RC generation
    (equivalent to checking ``[x] Freeze automatic RC generation`` in the Draft).
  - Adding label ``cut-rc`` (or ``release:rc``) by an ``admin`` or ``maintain``
    collaborator cuts a new RC immediately without waiting for the 3-day
    schedule (the label is automatically removed after the RC is published).
  - Adding label ``lgtm`` (or ``release:lgtm``) by an ``admin`` or ``maintain``
    collaborator triggers Stable promotion for the active RC recorded in the
    Draft manifest, still passing through ``stable-release`` Environment
    approval and all SHA/registry gates.

- **Stable promotion cadence:** Stable releases are **never** promoted
  automatically on a timer. A Maintainer promotes an approved RC either by
  adding the ``lgtm`` label on the Release Tracking Issue or manually via
  ``workflow_dispatch`` (``action=promote_stable``).

Roles and Responsibilities
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Role
     - Responsibilities
   * - **GH Admin**
     - Configures GitHub Environments (``rc-release`` for ``rc-publish`` and
       ``stable-release`` with required reviewers for ``stable-approve``),
       **repository-level** secret ``RELEASE_BOT_TOKEN`` (GitHub App / bot
       token used by ``rc-publish`` and ``stable-promote`` so created releases
       trigger ``publish.yml``), PyPI OIDC Trusted Publishers, Docker
       credentials, tag protection rules, and repository permissions
       (``admin`` / ``maintain``).
   * - **Maintainer (Release Management)**
     - Reviews the Draft Release Dashboard, edits manual release notes outside
       auto markers, freezes RC generation (``[x] Freeze automatic RC generation``
       or ``skip`` label) during validation, and triggers ``promote_stable`` or
       ``resume_stable`` via ``workflow_dispatch`` or the ``lgtm`` label.
   * - **GitHub Actions**
     - Executes ``auto_release.yml`` (planning, read-only note generation,
       RC/Stable gates, manifest persistence, SHA pinning, and atomic release
       publication) and existing build/publish workflows.
   * - **AI Agent (Read-only)**
     - Summarizes incremental PRs (``prev_rc..target_sha``) and cumulative PRs
       (``latest_stable..target_sha``), flags potential unlabeled breaking
       changes as advisories, and runs without publish credentials. AI outputs
       have URLs and ``@mentions`` stripped before publication.

End-to-End Lifecycle and State Machine
--------------------------------------

The release cycle tracks persisted manifest state in an embedded JSON block
inside the Draft (and later Published) GitHub release body, keyed by
``release_id``:

.. code-block:: text

   RC_ACTIVE ──(promote_stable + env approval)──► STABLE_PUBLISHING
       ▲                                                │       ▲
       │ (New cycle)                                    │       │ (resume_stable)
   STABLE_RELEASED ◄──(Core targets verified)───────────┤       │
                                       (Core failure)   ▼       │
                                                  STABLE_PARTIAL

1. **Unfinished stable guard:** Every 3-day cron run scans Draft releases,
   latest published stable releases, orphan stable tags, and registry versions.
   If ``STABLE_PUBLISHING``, ``STABLE_PARTIAL``, or an orphan stable tag is
   detected, RC generation halts (``HOLD_STABLE_RECOVERY``) until a Maintainer
   runs ``workflow_dispatch`` with ``action=resume_stable``.
2. **Freeze / Skip control:** Checking ``[x] Freeze automatic RC generation`` in
   the Draft or applying the ``skip`` label on the Release Tracking Issue pauses
   automatic RC cuts without introducing an extra persisted manifest state.
3. **Active RC reconciliation:** Only the active RC is checked for missing
   Pre-release/PyPI/Docker targets; older RCs are marked superseded. During
   ``plan``, unreachable external registries (``UNKNOWN``) emit a warning in the
   Step Summary rather than failing ``plan``; ``resume_stable`` remains
   fail-closed on ``UNKNOWN``.
4. **Draft Dashboard preservation:** Automation updates only sections enclosed
   within ``<!-- AUTO_NOTES_START/END -->``, ``<!-- AUTO_STATUS_START/END -->``,
   and ``<!-- RELEASE_MANIFEST_START/END -->``. Manual edits in
   ``## Maintainer Notes`` and ``<!-- RELEASE_CONTROL_START/END -->`` are
   preserved; if markers are corrupted or duplicated, automation refuses to
   overwrite the Draft.

Versioning Policy
-----------------

Only ``vX.Y.Z`` (stable) and ``vX.Y.ZrcN`` (release candidate) tags cut from
``dev`` are supported by this workflow.

- **Three-tier resolution:**

  1. **Explicit Maintainer override** (must be a valid ``X.Y.Z`` > latest
     stable; downgrading below the active RC base version requires explicit
     ``confirm_downgrade=true``; ``1.0.0`` requires explicit override).
  2. **Cumulative PR inspection** (``latest_stable..target_sha``): if any PR
     has label ``breaking`` or ``release:minor``, or a conventional breaking
     title/footer (``feat!:``, ``BREAKING CHANGE:``), bump minor (for example,
     ``v0.5.9`` -> ``v0.6.0``). Never auto-jump ``0.x`` to ``1.0.0``.
  3. **Default patch bump:** increment patch (for example, ``v0.5.9`` ->
     ``v0.5.10``).

- **Monotonic non-downgrade:** When no explicit override is set, the resolved
  version is ``max(computed, active_rc_base)`` so removing a PR label mid-cycle
  cannot downgrade ``0.6.0rc1`` back to ``0.5.10``.
- **Target upgrade without new commits:** If the resolved target upgrades
  mid-cycle (for example, ``0.5.10`` -> ``0.6.0``), existing RC tags remain
  immutable and automation cuts ``v0.6.0rc1`` even without new commits.

RC vs. Stable Quality Gates
---------------------------

- **Minimum RC Gate:** Evaluates required checks on the exact ``target_sha``.
  Built-in defaults are ``Build main / Build artifacts (amd64)`` and
  ``Run code quality checks / Check code quality`` (overridable via
  ``vars.RC_REQUIRED_CHECKS``).

  - The planner scans at most 32 first-parent ``dev`` commits, no earlier than
    the current release baseline. It pins the newest commit whose required
    checks actually passed on that SHA; a cancelled, pending or skipped build
    cannot qualify, including a docs-only commit that supersedes a build.
    No eligible commit means no new RC. PR ranges and notes use the pinned SHA.
  - The gate uses the latest ``publish.yml`` dev-push run and its exact attempt
    for required publisher jobs. Configured additional legacy status contexts
    can supplement, but do not replace, the default publisher check names.
  - ``rc-publish`` rechecks the same pinned SHA and its ancestry under the
    concurrency lock. It does not silently switch to a different commit.
    Scheduled cycles keep a confirmed downgrade while the Draft still binds
    it to the current higher RC anchor.

- **Strict Stable Gate (fail-closed):** Triggered via ``workflow_dispatch``
  (``promote_stable`` / ``resume_stable``) or the ``lgtm`` tracker label
  **before** making any GitHub Stable Release public:

  1. ``stable-approve`` waits for ``stable-release`` Environment approval
     **before** acquiring the shared release concurrency lock
     (``release-${{ github.repository }}`` with ``cancel-in-progress: false``
     and ``queue: max``, shared by both ``rc-publish`` and ``stable-promote``
     so they cannot mutate the Draft concurrently). Setting ``queue: max``
     buffers up to 100 pending jobs in FIFO order, preventing a newly queued RC
     from evicting an approved pending promotion while maintaining mutual
     exclusion.
  2. ``stable-promote`` acquires the shared release lock, verifies
     ``github.triggering_actor`` holds ``admin`` or ``maintain`` ``role_name``
     using ``RELEASE_BOT_TOKEN``, and revalidates that the candidate RC tag is
     the newest RC, matches the Draft manifest and ``release_id``, descends into
     ``origin/dev``, and satisfies monotonic version rules.
  3. Persist ``STABLE_PUBLISHING`` before publishing the GitHub Release.
     Both ``rc-publish`` and ``stable-promote`` let the GitHub Release API
     create the tag atomically on publish (no separate ``git push`` of
     ``refs/tags/...``) so ``publish.yml`` triggers only once
     (``release: published``).
  4. Verify 4-way SHA parity (``approved_sha == rc_tag_sha == stable_tag_sha
     == publish.yml head_sha``) and verify core targets:

     - All five PyPI packages (``lmcache``, ``lmcache-cli``, ``lmcache-client``,
       ``lmcache-nixl``, ``lmcache-rust-raw-block-io``) are ``PRESENT``.
     - Docker Hub ``lmcache/vllm-openai:<tag>`` and ``latest`` share a valid
       multi-arch (``linux/amd64`` + ``linux/arm64``) manifest digest.
     - All core publish jobs in ``publish.yml`` succeeded. Optional vendor
       build/publish failures (ROCm, XPU, MUSA, RBLN, SGLang, Ascend, etc.) are
       reported as non-blocking warnings in the Step Summary and manifest
       instead of leaving the release in ``STABLE_PARTIAL``.

  5. ``stable-promote`` currently uses bounded polling (up to 18000 s / 5 h) to
     wait for ``publish.yml`` completion; decoupling post-publish verification
     into a ``workflow_run`` listener is planned as a follow-up to eliminate
     runner idle time.
  6. When ``resume_stable`` detects that any of the five PyPI packages is
     already ``PRESENT`` or ``UNKNOWN``, it refuses blind
     ``gh run rerun --failed`` so operators reconcile artifacts before retrying.

Minimal Configuration and Environments
--------------------------------------

The workflow keeps operational configuration intentionally small:

- **GitHub Environments:**
  - ``rc-release``: used by ``rc-publish`` (scoped deployment protection).
  - ``stable-release``: used by ``stable-approve`` with required reviewers
    before ``stable-promote`` acquires the release concurrency lock.
- **Secrets:**
  - ``RELEASE_BOT_TOKEN`` *(required)*: creates RC/stable releases and Tracking
    Issue updates so GitHub triggers ``publish.yml``. No fallback to
    ``github.token`` is permitted. Required repository permissions:
    ``Contents: Read and write``, ``Issues: Read and write``,
    ``Actions: Read and write``, ``Checks: Read``, ``Commit statuses: Read``,
    ``Metadata: Read``.
  - ``RELEASE_AI_API_KEY`` *(optional)*: when set, enables advisory AI
    highlights in the read-only ``generate-notes`` job. When unset or
    unavailable, the workflow falls back cleanly to deterministic release notes.
- **Variables:**
  - ``AUTO_RELEASE_ENABLED``: set to ``true`` on ``LMCache/LMCache`` to enable
    the ~3-day cron schedule (``0 2 */3 * *`` UTC). Setting it to ``false``
    disables scheduled runs only; manual ``workflow_dispatch`` and authorized
    Tracking Issue labels remain available to ``admin``/``maintain`` actors.
  - ``RC_REQUIRED_CHECKS`` *(optional override)*: comma-separated list or JSON
    array of required RC checks. When unset, built-in defaults apply; explicit
    empty or malformed values fail closed.
  - ``RC_WAIT_TIMEOUT_SEC`` *(optional override)*: positive timeout in seconds
    for rechecking a pinned RC candidate (default ``9000``). The history scan
    itself does not wait on unqualified commits.
  - ``RELEASE_AI_ENDPOINT`` *(optional override)*: HTTPS chat-completions
    endpoint URL (default ``https://api.openai.com/v1/chat/completions``).
  - ``RELEASE_AI_MODEL`` *(optional override)*: AI model name (default
    ``gpt-4o-mini``).
- **Repository Labels (provisioned once by GH Admin):**
  ``release-tracker`` (``#5319E7``), ``skip`` (``#D93F0B``),
  ``cut-rc`` (``#1D76DB``), and ``lgtm`` (``#0E8A16``).

Draft Dashboard control uses a single active checkbox
(``[x] Freeze automatic RC generation``); QA, breaking-change, and release-note
items are informational guides, while GitHub Environment approval on
``stable-release`` is the authoritative promotion gate.

Rollback and Immutability Policy
--------------------------------

- Never delete, overwrite, or force-push published Git tags, PyPI artifacts, or
  immutable Docker release tags.
- If a regression is discovered in an RC, keep it immutable and advance to
  ``rc(N+1)``. If a regression is discovered after a stable tag is published,
  leave the stable tag intact and cut a forward patch release (``vX.Y.(Z+1)``)
  from ``dev``.
