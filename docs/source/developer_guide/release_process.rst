Automated RC and Stable Release Process
=======================================

This guide defines the release cadence, ownership, quality gates, and recovery
rules for automated release candidates (RCs) and manual stable promotions in
LMCache.

Release Period and Cadence
--------------------------

- **Automated RC cadence:** Every **2 days** (``0 2 */2 * *`` UTC via
  ``.github/workflows/auto_release.yml``), the workflow evaluates ``origin/dev``
  against the latest published stable release and the active RC.
- **Skip-if-unchanged:** If ``origin/dev`` has no new commits since the active
  RC and the resolved target version has not changed (and no unfinished stable
  publication requires recovery), the cycle is skipped.
- **Stable promotion cadence:** Stable releases are **never** promoted
  automatically on a timer. A Maintainer promotes an approved RC manually after
  the RC soak period and area sign-offs (Core/MP, Storage, Accelerators,
  Packaging/Docker, Docs) are green.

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

1. **Unfinished stable guard:** Every 2-day cron run scans Draft releases,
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
     ``admin`` or ``maintain`` role with ``RELEASE_BOT_TOKEN``, and revalidates
     the candidate RC tag, Draft target match, branch ancestry, and monotonic
     version rules.
  3. Enforce 4-way SHA parity:
     ``approved_sha == rc_tag_sha == build_source_sha == stable_tag_sha``.
  4. Reject ``nightly``, ``latest``, or unset build pins in ``docker/Dockerfile``
     along the ``image-release`` stage chain (variant Dockerfiles such as
     ``Dockerfile.lightweight``, ``Dockerfile.standalone``, and
     ``Dockerfile.sglang`` keep upstream base tags per ``publish.yml``).
  5. Persist ``STABLE_PUBLISHING`` before creating the immutable stable tag,
     publish via ``RELEASE_BOT_TOKEN`` so ``publish.yml`` runs, poll
     ``publish.yml`` completion (bounded by ``STABLE_PUBLISH_WAIT_SEC``,
     default ``3600`` s; tune or follow up with ``resume_stable`` for longer
     multi-arch runs), and mark ``STABLE_RELEASED`` only once PyPI and Docker
     ``latest`` parity are verified (otherwise ``STABLE_PARTIAL`` so
     ``resume_stable`` can rerun failed ``publish.yml`` jobs and recover).

Artifact Integrity and Registry Isolation
-----------------------------------------

- **Wheel METADATA and byte-hash verification:** Every wheel must pass PEP 503
  normalized ``Name`` and exact ``Version`` checks from ``*.dist-info/METADATA``
  before upload (rejecting ``.dev`` or ``+local`` versions, rejecting ``rc`` on
  stable jobs, and rejecting stable versions on RC jobs).
- **Partial-publish reconciliation:** Before retrying any upload, compare live
  registry SHA-256 digests and versions against the persisted manifest:

  - Identical SHA-256 and version -> ``SKIP``
  - Missing from target registry -> ``RETRY`` (using verified bytes)
  - Mismatched SHA-256 or version -> ``HARD_FAIL`` (never overwrite or re-tag)

- **Docker multi-arch verification:** Require both ``linux/amd64`` and
  ``linux/arm64`` manifests with valid ``sha256:`` digests before marking a
  release complete.
- **TestPyPI vs. Production PyPI isolation:** ``dry_run`` and ``dev`` pipelines
  are blocked from targeting production ``pypi.org``, while ``rc`` and
  ``stable`` release jobs are blocked from targeting ``test.pypi.org``.

Release Notes, Skills, and Optional AI Summarizer
-------------------------------------------------

The read-only ``generate-notes`` job supports an optional HTTPS OpenAI-compatible
summarizer configured via repository variables and a placeholder secret:

- ``vars.RELEASE_AI_ENABLED``: set to ``true`` to enable AI summaries.
- ``vars.RELEASE_AI_ENDPOINT``: HTTPS chat-completions endpoint URL.
- ``vars.RELEASE_AI_MODEL``: model name sent to the endpoint (defaults to
  ``gpt-4o-mini`` when unset).
- ``secrets.RELEASE_AI_API_KEY``: placeholder GitHub Secret holding the bearer
  token. Leaving ``RELEASE_AI_ENABLED`` off or the secret unset falls back
  cleanly to deterministic release notes without blocking releases.

For maintainer polishing of GitHub release notes and Slack announcements, two
repository skills are provided under ``.claude/skills/`` (also exposed via
``.agents/skills/``):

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
