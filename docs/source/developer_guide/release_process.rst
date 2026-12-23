Automated RC and Stable Release Process
=======================================

This guide describes the v1 automated release candidate (RC) and manual stable
promotion workflow defined in ``.github/workflows/auto_release.yml`` and
``.github/scripts/release.py``.

Triggers and Cadence
--------------------

- **Scheduled RC cuts:** Runs every 3 days (``0 2 */3 * *`` UTC) on
  ``LMCache/LMCache`` only when the repository variable
  ``AUTO_RELEASE_ENABLED`` is set to ``true``.
- **Manual dispatch:** Maintainers with ``admin`` or ``maintain``
  ``role_name`` can run ``workflow_dispatch`` with:

  - ``dry_run``: Plans the next RC without creating a tag or release.
  - ``run_rc``: Publishes the next RC pre-release immediately.
  - ``promote_stable``: Promotes an existing ``candidate_rc_tag`` to a stable
    ``vX.Y.Z`` release at that RC tag's exact commit SHA.

Versioning Rules
----------------

Only ``vX.Y.Z`` (stable) and ``vX.Y.ZrcN`` (release candidate) tags are
supported.

- **Bump calculation:** Inspects merged PRs in ``latest_stable..target_sha``.
  A PR with label ``breaking`` or ``release:minor``, a conventional breaking
  title (``feat!:``), or a ``BREAKING CHANGE:`` footer bumps the minor version;
  otherwise the patch version is bumped.
- **Monotonic RC counter:** Active RCs greater than ``latest_stable`` prevent
  downgrades, and the next RC increments monotonically (``rc1``, ``rc2``, ...).

Quality Gates and Authorization
-------------------------------

- **Newest passing ``dev`` commit:** Scans at most 32 first-parent ``dev``
  commits strictly after ``latest_stable``. Only commits where the latest
  ``.github/workflows/publish.yml`` push run on ``dev`` reports literal
  ``success`` for every required check qualify (by default:
  ``Build main / Build artifacts (amd64)`` and
  ``Run code quality checks / Check code quality``), and no
  ``Run tests / `` job in that same workflow attempt is failed, cancelled, or
  pending (only ``success`` or ``skipped`` are allowed). ``skipped``,
  ``cancelled``, ``pending``, or missing required checks never qualify.
- **RC monotonicity and lock-time checks:** An RC is never cut from a commit
  equal to or behind the newest existing RC for the same base version. Both
  ``plan`` and ``publish-rc`` warn/abort when behind ``dev`` HEAD or when a
  newer stable tag or RC ordinal appears before the concurrency lock is
  acquired.
- **Stale HEAD warning:** ``plan`` prints both ``dev HEAD`` and the selected
  SHA to stdout and the step summary, and emits a ``::warning::`` annotation
  whenever the selected RC commit is behind ``dev`` HEAD.
- **One-shot PyPI RC check:** Before promoting an RC to stable,
  ``promote-stable`` performs a single ``GET`` request against
  ``https://pypi.org/pypi/lmcache/<PEP440>/json`` (no polling) and aborts if
  the RC package is not present.
- **Legacy statuses:** Commit statuses cannot supply or overwrite reserved
  workflow check names or ``Run tests / `` job names.
- **Authorization:** Manual ``run_rc``, ``rc-publish``, and ``stable-promote``
  verify that ``github.triggering_actor`` holds ``admin`` or ``maintain``
  ``role_name``.
- **Single publish trigger:** Releases are created via the GitHub Releases API
  with ``generate_release_notes: true`` and an explicit ``target_commitish``
  SHA (no separate ``git push`` of tags). ``publish.yml`` triggers once on
  ``release: published``.

Environments, Concurrency, and Secrets
--------------------------------------

- ``rc-release`` protects ``rc-publish``.
- ``stable-release`` gates ``stable-approve`` (lock-free) before
  ``stable-promote`` acquires the shared concurrency lock.
- Both ``rc-publish`` and ``stable-promote`` share
  ``release-${{ github.repository }}`` with ``cancel-in-progress: false`` and
  ``queue: max``.
- ``RELEASE_BOT_TOKEN`` is required for checkout and release creation in
  ``rc-publish`` and ``stable-promote`` with no fallback to ``github.token``
  (requires ``Contents: R/W``, ``Actions: R``, ``Checks: R``,
  ``Commit statuses: R``, and collaborator/push access).
- Optional variable ``RC_REQUIRED_CHECKS`` overrides the required RC check list
  (comma-separated or JSON array; empty explicit values fail closed).
