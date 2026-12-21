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
- **Skip-if-unchanged:** If ``origin/dev`` has no new commits since the active
  RC and the resolved target version has not changed (and no unfinished stable
  publication requires recovery), the cycle is skipped.
- **Release Tracking Issue labels (``skip``, ``cut-rc``, & ``lgtm``):** Cutting
  an RC creates/updates an open Release Tracking Issue (``[Release] vX.Y.Z``,
  labeled ``release-tracker``):
  - Adding label ``skip`` (or ``release:skip``) pauses automatic RC generation
    (equivalent to checking ``[x] Freeze automatic RC generation`` in the Draft).
  - Adding label ``cut-rc`` (or ``release:rc``) by an ``admin`` or ``maintain``
    collaborator cuts a new RC immediately without waiting for the 3-day
    schedule (the label is automatically removed after the RC is published).
  - Adding label ``lgtm`` (or ``release:lgtm``) by an ``admin`` or ``maintain``
    collaborator triggers Stable promotion for the active RC recorded in the
    Draft manifest, still passing through ``stable-release`` Environment
    approval and all SHA/Dockerfile/registry gates.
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
     - Configures GitHub Environments (``rc-release``, ``stable-release`` with
       required reviewers), **repository-level** secret ``RELEASE_BOT_TOKEN``
       (GitHub App / bot token shared by ``rc-publish`` and
       ``stable-promote`` so created tags and releases trigger ``publish.yml``),
       PyPI OIDC Trusted Publishers, Docker credentials, tag protection rules,
       and repository permissions (``admin`` / ``maintain``).
   * - **Maintainer (Release Management)**
     - Reviews the Draft Release Dashboard, edits manual release notes outside
       auto markers, freezes RC generation (``[x] Freeze automatic RC generation``)
       during validation, and triggers ``promote_stable`` or ``resume_stable``
       via ``workflow_dispatch``.
   * - **GitHub Actions**
     - Executes ``auto_release.yml`` (planning, read-only note generation,
       RC/Stable gates, manifest persistence, SHA pinning, and tag/release
       coordination) and existing build/publish workflows.
   * - **AI Agent (Read-only)**
     - Summarizes incremental PRs (``prev_rc..target_sha``) and cumulative PRs
       (``latest_stable..target_sha``), flags potential unlabeled breaking
       changes as advisories, and runs without publish credentials.

End-to-End Lifecycle and State Machine
--------------------------------------

The release cycle tracks state in an embedded JSON manifest inside the Draft
(and later Published) GitHub release body, keyed by ``release_id``:

.. code-block:: text

   RC_ACTIVE ──(Freeze RC)──► FROZEN ──(promote_stable)──► STABLE_VALIDATING
       ▲                        │                                 │
       │ (Unfreeze)             │ (Gate failed)                   │ (Gate passed +
       └────────────────────────┘◄────────────────────────────────┤  manifest saved)
                                                                  ▼
   RC_ACTIVE ◄──(New cycle)── STABLE_RELEASED ◄──(All verified)── STABLE_PUBLISHING
                                                                  │       ▲
                                                  (Partial fail)  ▼       │ (resume_stable)
                                                            STABLE_PARTIAL

1. **Unfinished stable guard:** Every 3-day cron run scans Draft releases,
   latest published stable releases, orphan stable tags, and registry versions.
   If ``STABLE_PUBLISHING``, ``STABLE_PARTIAL``, or an orphan stable tag is
   detected, RC generation halts (``HOLD_STABLE_RECOVERY``) until a Maintainer
   runs ``workflow_dispatch`` with ``action=resume_stable``.
2. **Active RC reconciliation:** Only the active RC is checked for missing
   Pre-release/PyPI/Docker targets; older RCs are marked superseded.
3. **Draft Dashboard preservation:** Automation updates only sections enclosed
   within ``<!-- AUTO_NOTES_START/END -->``, ``<!-- AUTO_STATUS_START/END -->``,
   and ``<!-- RELEASE_MANIFEST_START/END -->``. Manual edits in
   ``## Maintainer Notes`` and ``<!-- RELEASE_CONTROL_START/END -->`` are
   preserved; if markers are corrupted or duplicated, automation refuses to
   overwrite the Draft.

Versioning Policy
-----------------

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

- **Minimum RC Gate (relaxed):** Blocks **only** on required core build,
  package metadata, and installation smoke checks on the exact ``target_sha``.
  Pending required checks wait up to a bounded timeout (default 15 minutes)
  before releasing the concurrency lock. Extended unit, integration, E2E, and
  vendor lanes record ``WARNING`` status in the Draft Dashboard without blocking
  RC cuts.
- **Strict Stable Gate (fail-closed):** Triggered via ``workflow_dispatch``
  (``promote_stable`` / ``resume_stable``) **before** making any GitHub Stable
  Release public:

  1. ``stable-approve`` waits for ``stable-release`` Environment approval
     **before** acquiring the shared release concurrency lock.
  2. ``stable-promote`` acquires the shared release lock, verifies the caller's
     ``admin`` or ``maintain`` ``role_name`` with ``RELEASE_BOT_TOKEN``, and
     revalidates the candidate RC tag, Draft manifest match (blocking stale
     superseded candidates), branch ancestry, and monotonic version rules.
  3. Verify SHA parity in two phases:
     - **Before publishing the GitHub Release:** require
       ``approved_sha == rc_tag_sha == stable_tag_sha``.
     - **After triggering ``publish.yml``:** verify ``publish.yml``'s
       ``head_sha`` matches ``approved_sha`` before marking ``STABLE_RELEASED``.
       Because GitHub triggers ``publish.yml`` on ``release.published``, a
       post-publish ``build_source_sha`` mismatch marks ``STABLE_PARTIAL`` for
       investigation rather than preventing the release event itself.
  4. Reject ``nightly``, ``latest``, or unset build pins in ``docker/Dockerfile``
     along the ``image-release`` stage chain (variant Dockerfiles such as
     ``Dockerfile.lightweight``, ``Dockerfile.standalone``, and
     ``Dockerfile.sglang`` keep upstream base tags per ``publish.yml``).
  5. Persist ``STABLE_PUBLISHING`` before creating the immutable stable tag,
     publish via ``RELEASE_BOT_TOKEN`` so ``publish.yml`` runs, poll
     ``publish.yml`` completion (up to 3600 s constant), and mark
     ``STABLE_RELEASED`` **only** when ``publish.yml`` finishes with
     ``conclusion=success``, matching ``head_sha``/``run_attempt``, and live PyPI
     plus Docker ``latest`` parity are verified. Otherwise record
     ``STABLE_PARTIAL``. When ``resume_stable`` detects that PyPI already has
     the version, it refuses blind ``gh run rerun --failed`` so operators
     reconcile artifacts before retrying.

Artifact Integrity and Registry Isolation
-----------------------------------------

- **Wheel METADATA and byte-hash helpers:** ``.github/scripts/release/gates.py``
  provides PEP 503 normalized ``Name`` and exact ``Version`` validation from
  ``*.dist-info/METADATA`` as well as SHA-256 partial-publish comparison
  helpers. These helpers are unit-tested and ready for direct upload paths; the
  existing ``publish.yml`` workflow is intentionally left unchanged, so
  ``resume_stable`` probes all five PyPI packages (``lmcache``, ``lmcache-cli``,
  ``lmcache-client``, ``lmcache-nixl``, ``lmcache-rust-raw-block-io``) and
  refuses blind ``gh run rerun --failed`` if any package is already ``PRESENT``
  or ``UNKNOWN``.

- **Docker multi-arch verification:** Require both ``linux/amd64`` and
  ``linux/arm64`` manifests with valid ``sha256:`` digests before marking a
  release complete.
- **TestPyPI vs. Production PyPI isolation:** ``dry_run`` and ``dev`` pipelines
  are blocked from targeting production ``pypi.org``, while ``rc`` and
  ``stable`` release jobs are blocked from targeting ``test.pypi.org``.

Minimal Configuration, Release Notes, and Skills
-------------------------------------------------

The workflow keeps operational configuration intentionally small:

- **Secrets:**
  - ``RELEASE_BOT_TOKEN`` *(required)*: creates RC/stable tags, releases, and
    Tracking Issue updates so GitHub triggers ``publish.yml``. Required
    repository permissions: ``Contents: Read and write``,
    ``Issues: Read and write``, ``Actions: Read and write``, ``Checks: Read``,
    ``Commit statuses: Read``, ``Metadata: Read``.
  - ``RELEASE_AI_API_KEY`` *(optional)*: when set, enables advisory AI
    highlights in the read-only ``generate-notes`` job using the default OpenAI
    Chat Completions endpoint (``https://api.openai.com/v1/chat/completions``,
    model ``gpt-4o-mini``). Setting this secret authorizes sending merged PR
    titles/labels to that provider. When unset or unavailable, the workflow
    falls back cleanly to deterministic release notes.
- **Variables:**
  - ``AUTO_RELEASE_ENABLED``: set to ``true`` on ``LMCache/LMCache`` to enable
    the ~3-day cron schedule (``0 2 */3 * *`` UTC). Setting it to ``false``
    disables scheduled runs only; manual ``workflow_dispatch`` and authorized
    Tracking Issue labels remain available to ``admin``/``maintain`` actors.
  - ``RC_REQUIRED_CHECKS`` *(optional override)*: comma-separated list or JSON
    array of required RC checks. When unset, built-in defaults apply; explicit
    empty or malformed values fail closed.
- **Repository Labels (provisioned once by GH Admin):**
  ``release-tracker`` (``#5319E7``), ``skip`` (``#D93F0B``),
  ``cut-rc`` (``#1D76DB``), and ``lgtm`` (``#0E8A16``).

Draft Dashboard control uses a single active checkbox
(``[x] Freeze automatic RC generation``); QA, breaking-change, and release-note
items are informational guides, while GitHub Environment approval on
``stable-release`` is the authoritative promotion gate.

For maintainer polishing of GitHub release notes and Slack announcements, two
standalone repository skills are provided under ``.claude/skills/`` (also
exposed via ``.agents/skills/``):

- ``.claude/skills/release-note-formalizer/SKILL.md``: organizes raw merged-PR
  changelogs into categorized Markdown release notes with Highlights, PR links,
  New Contributors, and Full Changelog.
- ``.claude/skills/release-message-formalizer/SKILL.md``: condenses release
  notes into a short Slack announcement using house formatting rules.

Rollback and Immutability Policy
--------------------------------

- Never delete, overwrite, or force-push published Git tags, PyPI artifacts, or
  immutable Docker release tags.
- If a regression is discovered in an RC, keep it immutable and advance to
  ``rc(N+1)``. If a regression is discovered after a stable tag is published,
  leave the stable tag intact and cut a forward patch or ``.post1`` release
  after fixing on the release branch.
