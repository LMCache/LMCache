# SPDX-License-Identifier: Apache-2.0
"""Shared git and GitHub REST helpers for the automated release workflow."""

# Standard
from datetime import datetime, timedelta, timezone
from typing import Any
import json
import logging
import subprocess

# Local
from .gates import DEFAULT_REQUIRED_RC_CHECKS, REQUIRED_RC_PARENT_JOBS

logger = logging.getLogger(__name__)
MAX_PR_PAGES = 50
_RESERVED_SCOPED_CHECKS = frozenset(
    {
        *DEFAULT_REQUIRED_RC_CHECKS,
        *REQUIRED_RC_PARENT_JOBS.values(),
        "Detect changes",
    }
)


def run_git(args: list[str]) -> str:
    """Execute a git command and return stripped stdout.

    Args:
        args: Arguments passed after ``git``.

    Returns:
        Stripped stdout string.
    """
    return subprocess.check_output(["git", *args], text=True).strip()


def run_gh_json(args: list[str], *, input_payload: Any | None = None) -> Any:
    """Execute a ``gh`` CLI call and parse its JSON stdout.

    Args:
        args: Arguments passed after ``gh``.
        input_payload: Optional JSON-serializable object passed via stdin.

    Returns:
        Parsed JSON response object.
    """
    kwargs: dict[str, Any] = {"text": True}
    if input_payload is not None:
        kwargs["input"] = json.dumps(input_payload)
    out = subprocess.check_output(["gh", *args], **kwargs)
    return json.loads(out) if out.strip() else None


def list_tags() -> dict[str, str]:
    """Return mapping of git tag name to peeled commit SHA.

    Returns:
        Dict mapping ``tag_name -> 40-char commit SHA``.
    """
    raw = subprocess.check_output(
        [
            "git",
            "for-each-ref",
            "refs/tags",
            "--format=%(refname:short) %(objecttype) %(objectname) %(*objectname)",
        ],
        text=True,
    )
    tags: dict[str, str] = {}
    for line in raw.splitlines():
        parts = line.strip().split()
        if len(parts) < 3:
            continue
        name, obj_type, obj_sha = parts[0], parts[1], parts[2]
        peeled = parts[3] if len(parts) >= 4 else ""
        tags[name] = peeled if (obj_type == "tag" and peeled) else obj_sha
    return tags


def tag_sha(tag: str) -> str | None:
    """Return peeled commit SHA for ``tag``, or None if it does not exist.

    Args:
        tag: Git tag name to resolve.

    Returns:
        40-char lowercase commit SHA, or None when absent.
    """
    proc = subprocess.run(
        ["git", "rev-parse", f"refs/tags/{tag}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip().lower()


def get_remote_commit_sha(repo: str, ref: str) -> str | None:
    """Resolve ``ref`` (tag or branch) to its 40-char commit SHA via GitHub API.

    Args:
        repo: Repository slug ``owner/name``.
        ref: Git ref or tag name.

    Returns:
        Lowercase 40-char commit SHA, or None if not found.
    """
    proc = subprocess.run(
        ["gh", "api", f"repos/{repo}/commits/{ref}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        logger.warning("Failed to parse commit response for %s: %s", ref, exc)
        return None
    sha = str(data.get("sha") or "").strip().lower()
    return sha or None


def is_ancestor(ancestor_sha: str, descendant_ref: str) -> bool:
    """Return True if ``ancestor_sha`` is reachable from ``descendant_ref``.

    Args:
        ancestor_sha: Commit SHA expected to be an ancestor.
        descendant_ref: Branch ref or commit SHA (for example ``origin/dev``).

    Returns:
        True when ``ancestor_sha`` is in the history of ``descendant_ref``.
    """
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor_sha, descendant_ref],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def list_releases(repo: str) -> list[dict[str, Any]]:
    """List all GitHub releases (including drafts) via paginated API.

    Args:
        repo: Repository slug ``owner/name``.

    Returns:
        Flattened list of release dictionaries.
    """
    pages = run_gh_json(
        ["api", "--paginate", "--slurp", f"repos/{repo}/releases?per_page=100"]
    )
    return [rel for page in (pages or []) for rel in page]


def get_release_by_id(repo: str, release_id: str | int) -> dict[str, Any]:
    """Fetch a single GitHub release by numeric ID.

    Args:
        repo: Repository slug ``owner/name``.
        release_id: Numeric GitHub release identifier.

    Returns:
        Release dictionary returned by GitHub REST API.
    """
    return run_gh_json(["api", f"repos/{repo}/releases/{release_id}"])


def patch_release(
    repo: str, release_id: str | int, payload: dict[str, Any]
) -> dict[str, Any]:
    """Update a GitHub release using PATCH with JSON stdin payload.

    Args:
        repo: Repository slug ``owner/name``.
        release_id: Numeric GitHub release identifier.
        payload: Fields to patch on the release.

    Returns:
        Updated release dictionary.
    """
    return run_gh_json(
        ["api", "-X", "PATCH", f"repos/{repo}/releases/{release_id}", "--input", "-"],
        input_payload=payload,
    )


def create_release(repo: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Create a GitHub release using POST with JSON stdin payload.

    Args:
        repo: Repository slug ``owner/name``.
        payload: Release creation fields.

    Returns:
        Created release dictionary.
    """
    return run_gh_json(
        ["api", "-X", "POST", f"repos/{repo}/releases", "--input", "-"],
        input_payload=payload,
    )


def list_commit_shas_in_range(base_ref: str | None, head_ref: str) -> list[str]:
    """Return commit SHAs in ``base_ref..head_ref``, failing closed on git error.

    Args:
        base_ref: Exclusive base ref/tag/SHA, or None to return empty list.
        head_ref: Inclusive head ref/tag/SHA.

    Returns:
        Ordered list of commit SHAs (empty only when range has zero commits).

    Raises:
        RuntimeError: If ``git rev-list`` fails (for example missing tag).
    """
    if not base_ref or not head_ref:
        return []
    proc = subprocess.run(
        ["git", "rev-list", f"{base_ref}..{head_ref}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git rev-list {base_ref}..{head_ref} failed: {proc.stderr.strip()}"
        )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _commit_timestamp_utc(sha: str) -> datetime | None:
    """Return the committer timestamp of ``sha`` in UTC, or None on git error."""
    proc = subprocess.run(
        ["git", "show", "-s", "--format=%cI", sha],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        dt = datetime.fromisoformat(proc.stdout.strip().replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc)
    except ValueError as exc:
        logger.warning(
            "Failed to parse commit timestamp %r for %s: %s",
            proc.stdout.strip(),
            sha,
            exc,
        )
        return None


def _parse_iso_utc(raw: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC datetime, or None."""
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.strip().replace("Z", "+00:00")).astimezone(
            timezone.utc
        )
    except ValueError as exc:
        logger.warning("Failed to parse ISO-8601 timestamp %r: %s", raw, exc)
        return None


def _extract_pr_record(pr: dict[str, Any]) -> dict[str, Any]:
    """Normalize a GitHub PR API object into release note metadata."""
    return {
        "number": int(pr["number"]),
        "title": pr.get("title", ""),
        "labels": [lbl.get("name", "") for lbl in pr.get("labels", [])],
        "author": (pr.get("user") or {}).get("login", ""),
        "body": pr.get("body") or "",
    }


def list_merged_prs_in_range(
    repo: str,
    base_ref: str | None,
    head_ref: str,
    *,
    base_branch: str = "dev",
    pr_cache: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Collect merged PR metadata for commits in ``base_ref..head_ref``.

    Uses paged ``pulls?state=closed&base=<base_branch>&sort=updated&direction=desc``
    instead of per-commit ``commits/{sha}/pulls`` calls to avoid N+1 API usage,
    stopping early once all commits are matched or ``updated_at`` predates the
    range.

    Args:
        repo: Repository slug ``owner/name``.
        base_ref: Exclusive base ref/tag/SHA, or None to return empty list.
        head_ref: Inclusive head ref/tag/SHA.
        base_branch: Target branch name to include (default ``dev``).
        pr_cache: Optional list populated with fetched closed PR pages so
            narrower sub-ranges can reuse them without additional API calls.

    Returns:
        List of PR dictionaries containing ``number``, ``title``, ``labels``,
        ``author``, and ``body``.
    """
    commit_shas = list_commit_shas_in_range(base_ref, head_ref)
    if not commit_shas:
        return []

    sha_set = {sha.lower() for sha in commit_shas}
    oldest_dt = _commit_timestamp_utc(commit_shas[-1])
    cutoff_dt = (oldest_dt - timedelta(days=1)) if oldest_dt else None

    if pr_cache is not None and pr_cache:
        source_prs = pr_cache
    else:
        source_prs = []
        matched_shas: set[str] = set()
        for page in range(1, MAX_PR_PAGES + 1):
            endpoint = (
                f"repos/{repo}/pulls?state=closed&base={base_branch}"
                f"&sort=updated&direction=desc&per_page=100&page={page}"
            )
            page_items = run_gh_json(["api", endpoint]) or []
            if not page_items:
                break
            source_prs.extend(page_items)
            for item in page_items:
                merge_sha = str(item.get("merge_commit_sha") or "").strip().lower()
                if item.get("merged_at") and merge_sha in sha_set:
                    matched_shas.add(merge_sha)
            if len(matched_shas) >= len(sha_set) or len(page_items) < 100:
                break
            last_updated = _parse_iso_utc(page_items[-1].get("updated_at"))
            if cutoff_dt and last_updated and last_updated < cutoff_dt:
                break
        if pr_cache is not None:
            pr_cache.extend(source_prs)

    seen_numbers: set[int] = set()
    prs: list[dict[str, Any]] = []
    for pr in source_prs:
        num = pr.get("number")
        if num is None or int(num) in seen_numbers:
            continue
        if not pr.get("merged_at"):
            continue
        merge_sha = str(pr.get("merge_commit_sha") or "").strip().lower()
        if merge_sha not in sha_set:
            continue
        seen_numbers.add(int(num))
        prs.append(_extract_pr_record(pr))
    return prs


def collect_ci_results(
    repo: str,
    sha: str,
    *,
    workflow_path: str | None = ".github/workflows/publish.yml",
    event: str | None = "push",
    head_branch: str | None = "dev",
    strict_rc: bool = False,
) -> dict[str, dict[str, str]]:
    """Collect check-runs and legacy commit statuses for a commit SHA.

    When ``workflow_path`` is provided and workflow runs for ``sha`` exist,
    selects the latest matching workflow run (further filtered by ``event``
    and ``head_branch`` when provided) and collects check runs strictly from
    that run's ``check_suite_id`` so checks from unrelated workflows or
    release-tag runs cannot leak into the RC gate. Duplicate check names are
    ordered strictly by monotonically increasing check-run ID so newer
    ``queued`` or ``in_progress`` runs always override older completed ones.
    Legacy commit statuses never overwrite scoped check-run entries.

    Args:
        repo: Repository slug ``owner/name``.
        sha: 40-char commit SHA.
        workflow_path: Optional workflow path used to isolate check suites.
        event: Optional workflow trigger event filter (default ``"push"``).
        head_branch: Optional workflow branch filter (default ``"dev"``).
        strict_rc: Require exact-SHA workflow provenance and read jobs from
            the selected run attempt, rather than all check runs in its suite.

    Returns:
        Mapping of check name to ``{"status": ..., "sha": ...}`` (plus
        ``check_suite_id``, ``run_id``, and ``run_attempt`` when available).
    """
    ci_map: dict[str, dict[str, str]] = {}
    suite_to_run: dict[int, tuple[int, int]] = {}
    has_workflow_listing = False
    if workflow_path:
        runs_pages = run_gh_json(
            [
                "api",
                "--paginate",
                "--slurp",
                f"repos/{repo}/actions/runs?head_sha={sha}&per_page=100",
            ]
        )
        if strict_rc and (
            not isinstance(runs_pages, list)
            or not runs_pages
            or any(
                not isinstance(page.get("workflow_runs"), list) for page in runs_pages
            )
        ):
            raise ValueError("Missing workflow run listing for RC check evidence")
        if runs_pages is not None:
            has_workflow_listing = True
            matching_runs: list[dict[str, Any]] = []
            for page in runs_pages:
                for run in page.get("workflow_runs", []):
                    if str(run.get("path") or "").strip() != workflow_path:
                        continue
                    if (
                        event is not None
                        and str(run.get("event") or "").strip() != event
                    ):
                        continue
                    if (
                        head_branch is not None
                        and str(run.get("head_branch") or "").strip() != head_branch
                    ):
                        continue
                    if strict_rc:
                        run_sha = str(run.get("head_sha") or "").lower()
                        if not run_sha:
                            raise ValueError("Dev publish run omitted its commit SHA")
                        if run_sha != sha:
                            continue
                        if not all(
                            int(run.get(field) or 0) > 0
                            for field in ("id", "run_attempt", "check_suite_id")
                        ):
                            raise ValueError(
                                "Dev publish run omitted attempt provenance"
                            )
                    if run.get("check_suite_id") is None or run.get("id") is None:
                        continue
                    matching_runs.append(run)
            if matching_runs:
                selected_run = max(
                    matching_runs,
                    key=lambda r: (
                        int(r.get("id") or 0),
                        int(r.get("run_attempt") or 0),
                    ),
                )
                suite_to_run[int(selected_run["check_suite_id"])] = (
                    int(selected_run["id"]),
                    int(selected_run.get("run_attempt") or 1),
                )

    if strict_rc:
        ci_map = _collect_rc_attempt_jobs(repo, sha, suite_to_run)
        return _with_additional_statuses(repo, sha, workflow_path, ci_map)

    cr_pages = run_gh_json(
        [
            "api",
            "--paginate",
            "--slurp",
            f"repos/{repo}/commits/{sha}/check-runs?per_page=100",
        ]
    )
    all_crs = sorted(
        (cr for page in (cr_pages or []) for cr in page.get("check_runs", [])),
        key=lambda c: int(c.get("id") or 0),
    )
    for cr in all_crs:
        suite_obj = cr.get("check_suite") or {}
        suite_id = suite_obj.get("id") if isinstance(suite_obj, dict) else None
        if workflow_path and has_workflow_listing:
            if suite_id is None or int(suite_id) not in suite_to_run:
                continue
        name = str(cr["name"])
        status = str(cr.get("conclusion") or cr.get("status") or "pending")
        head_sha = str(cr.get("head_sha") or sha)
        entry: dict[str, str] = {"status": status, "sha": head_sha}
        if suite_id is not None:
            suite_id_int = int(suite_id)
            entry["check_suite_id"] = str(suite_id_int)
            if suite_id_int in suite_to_run:
                run_id_int, run_attempt_int = suite_to_run[suite_id_int]
                entry["run_id"] = str(run_id_int)
                entry["run_attempt"] = str(run_attempt_int)
        ci_map[name] = entry

    return _with_additional_statuses(repo, sha, workflow_path, ci_map)


def _collect_rc_attempt_jobs(
    repo: str, sha: str, suite_to_run: dict[int, tuple[int, int]]
) -> dict[str, dict[str, str]]:
    """Read actual jobs in the trusted dev publisher attempt for this SHA."""
    if not suite_to_run:
        return {}
    suite_id, (run_id, run_attempt) = next(iter(suite_to_run.items()))
    pages = run_gh_json(
        [
            "api",
            "--paginate",
            "--slurp",
            f"repos/{repo}/actions/runs/{run_id}/attempts/{run_attempt}/jobs?per_page=100",
        ]
    )
    if not isinstance(pages, list) or not pages:
        raise ValueError("Missing workflow job listing for RC check evidence")
    jobs = sorted(
        (job for page in pages for job in page["jobs"]),
        key=lambda job: int(job["id"]),
    )
    results: dict[str, dict[str, str]] = {}
    for job in jobs:
        if str(job.get("head_sha") or "").lower() != sha:
            continue
        status = str(job.get("status") or "pending")
        if status == "completed":
            status = str(job.get("conclusion") or "missing")
        results[str(job["name"])] = {
            "status": status,
            "sha": sha,
            "check_suite_id": str(suite_id),
            "run_id": str(run_id),
            "run_attempt": str(run_attempt),
        }
    return results


def _with_additional_statuses(
    repo: str, sha: str, workflow_path: str | None, ci_map: dict[str, dict[str, str]]
) -> dict[str, dict[str, str]]:
    """Keep configured legacy status contexts without overriding Actions checks."""
    st_obj = run_gh_json(["api", f"repos/{repo}/commits/{sha}/status"]) or {}
    for cs in st_obj.get("statuses", []):
        ctx = str(cs["context"])
        if ctx in ci_map or (workflow_path and ctx in _RESERVED_SCOPED_CHECKS):
            continue
        ci_map[ctx] = {
            "status": str(cs.get("state") or "pending"),
            "sha": sha,
        }
    return ci_map


def check_actor_role(repo: str, actor: str) -> str:
    """Return the GitHub repository ``role_name`` for ``actor``.

    Uses ``role_name`` (not the legacy ``permission`` field, which collapses
    ``maintain`` into ``write``).

    Args:
        repo: Repository slug ``owner/name``.
        actor: GitHub username to inspect.

    Returns:
        Lowercase role name (for example ``admin``, ``maintain``, ``write``).
    """
    data = run_gh_json(["api", f"repos/{repo}/collaborators/{actor}/permission"]) or {}
    return str(data.get("role_name") or "").strip().lower()


def get_workflow_run_by_id(repo: str, run_id: str | int) -> dict[str, Any] | None:
    """Fetch a specific GitHub Actions workflow run by numeric ID.

    Args:
        repo: Repository slug ``owner/name``.
        run_id: Numeric workflow run ID.

    Returns:
        Workflow run dict, or None if not found.
    """
    proc = subprocess.run(
        ["gh", "api", f"repos/{repo}/actions/runs/{run_id}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return json.loads(proc.stdout)


def list_run_jobs(repo: str, run_id: str | int) -> list[dict[str, str]]:
    """Return all jobs with name, status, conclusion, and URL for a workflow run.

    Args:
        repo: Repository slug ``owner/name``.
        run_id: Numeric workflow run ID.

    Returns:
        List of job summary dicts.
    """
    proc = subprocess.run(
        [
            "gh",
            "api",
            "--paginate",
            "--slurp",
            f"repos/{repo}/actions/runs/{run_id}/jobs?per_page=100",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        pages = json.loads(proc.stdout) or []
    except json.JSONDecodeError as exc:
        logger.warning("Failed to parse jobs for run %s: %s", run_id, exc)
        return []
    jobs = [job for page in pages for job in page.get("jobs", [])]
    return [
        {
            "name": str(job.get("name") or "unknown"),
            "status": str(job.get("status") or ""),
            "conclusion": str(job.get("conclusion") or ""),
            "html_url": str(job.get("html_url") or ""),
        }
        for job in jobs
    ]


def list_failed_run_jobs(repo: str, run_id: str | int) -> list[dict[str, str]]:
    """Return names and URLs of failed jobs in a workflow run.

    Args:
        repo: Repository slug ``owner/name``.
        run_id: Numeric workflow run ID.

    Returns:
        List of dicts containing ``name`` and ``html_url`` for failed jobs.
    """
    return [
        {"name": job["name"], "html_url": job["html_url"]}
        for job in list_run_jobs(repo, run_id)
        if job.get("conclusion") == "failure"
    ]


def get_latest_publish_run(repo: str, tag: str) -> dict[str, Any] | None:
    """Return the most recent ``publish.yml`` release run for ``tag``.

    Paginates release workflow runs so older incomplete releases are still
    recoverable when more than 20 newer release events exist.

    Args:
        repo: Repository slug ``owner/name``.
        tag: Git tag name matching ``head_branch``.

    Returns:
        Workflow run dictionary, or None if not found.
    """
    pages = (
        run_gh_json(
            [
                "api",
                "--paginate",
                "--slurp",
                f"repos/{repo}/actions/workflows/publish.yml/runs"
                "?event=release&per_page=100",
            ]
        )
        or []
    )
    for page in pages:
        for run in page.get("workflow_runs", []):
            if run.get("head_branch") == tag and run.get("event") == "release":
                return run
    return None


def rerun_failed_jobs(repo: str, run_id: str | int) -> None:
    """Trigger ``gh run rerun --failed`` for a workflow run.

    Args:
        repo: Repository slug ``owner/name``.
        run_id: Numeric GitHub Actions workflow run ID.
    """
    subprocess.check_call(
        ["gh", "run", "rerun", str(run_id), "--failed", "--repo", repo]
    )


def list_open_release_trackers(
    repo: str, tracker_label: str = "release-tracker"
) -> list[dict[str, Any]]:
    """List open GitHub issues carrying the release tracker label.

    Args:
        repo: Repository slug ``owner/name``.
        tracker_label: Marker label identifying release tracking issues.

    Returns:
        List of open issue dicts (excluding pull requests).
    """
    pages = (
        run_gh_json(
            [
                "api",
                "--paginate",
                "--slurp",
                f"repos/{repo}/issues?state=open&labels={tracker_label}&per_page=100",
            ]
        )
        or []
    )
    issues = [item for page in pages for item in page]
    return [item for item in issues if "pull_request" not in item]


def upsert_release_tracker(
    repo: str,
    *,
    target_version: str,
    rc_tag: str,
    target_sha: str,
    tracker_label: str = "release-tracker",
) -> dict[str, Any]:
    """Create or update the open Release Tracking Issue for ``target_version``.

    Args:
        repo: Repository slug ``owner/name``.
        target_version: Target stable version string without leading ``v``.
        rc_tag: Active RC tag (for example ``v0.6.0rc2``).
        target_sha: 40-char commit SHA of ``rc_tag``.
        tracker_label: Marker label applied to tracking issues.

    Returns:
        Created or updated GitHub issue dictionary.
    """
    title = f"[Release] v{target_version}"
    body = "\n".join(
        [
            f"## Automated Release Tracker — `v{target_version}`",
            "",
            f"- **Active RC:** `{rc_tag}`",
            f"- **Candidate SHA:** `{target_sha}`",
            "",
            "### Maintainer Label Controls",
            "- Add label **`skip`** (or `release:skip`) to pause automatic RC "
            "generation every 3 days.",
            "- Add label **`lgtm`** (or `release:lgtm`, Admin/Maintainer only) "
            "to trigger Stable promotion for the active RC above.",
            "- Add label **`cut-rc`** (or `release:rc`, Admin/Maintainer only) "
            "to cut a new RC immediately without waiting for the 3-day schedule "
            "(auto-removed after the RC is created).",
            "- To cut an RC before a tracker issue exists, "
            "run `Actions -> Automated RC and Stable Release -> Run workflow -> "
            "run_rc`.",
        ]
    )
    existing = next(
        (
            iss
            for iss in list_open_release_trackers(repo, tracker_label=tracker_label)
            if str(iss.get("title") or "").strip() == title
        ),
        None,
    )
    if existing:
        return run_gh_json(
            [
                "api",
                "-X",
                "PATCH",
                f"repos/{repo}/issues/{existing['number']}",
                "--input",
                "-",
            ],
            input_payload={"body": body},
        )
    return run_gh_json(
        ["api", "-X", "POST", f"repos/{repo}/issues", "--input", "-"],
        input_payload={"title": title, "body": body, "labels": [tracker_label]},
    )


def comment_release_tracker(
    repo: str,
    issue_number: int | str,
    body: str,
    *,
    close: bool = False,
) -> None:
    """Post a status comment on a Release Tracking Issue and optionally close it.

    Args:
        repo: Repository slug ``owner/name``.
        issue_number: GitHub issue number.
        body: Markdown comment text.
        close: If True, transition the issue state to ``closed``.
    """
    run_gh_json(
        [
            "api",
            "-X",
            "POST",
            f"repos/{repo}/issues/{issue_number}/comments",
            "--input",
            "-",
        ],
        input_payload={"body": body},
    )
    if close:
        run_gh_json(
            [
                "api",
                "-X",
                "PATCH",
                f"repos/{repo}/issues/{issue_number}",
                "--input",
                "-",
            ],
            input_payload={"state": "closed"},
        )


def remove_issue_label(
    repo: str, issue_number: int | str, label: str
) -> tuple[bool, str | None]:
    """Remove a label from a GitHub issue, treating only 404 as idempotent.

    Args:
        repo: Repository slug ``owner/name``.
        issue_number: GitHub issue number.
        label: Exact label name to remove.

    Returns:
        Tuple of ``(ok, warning_message)``. ``ok`` is True when removed or
        already absent (HTTP 404); False with a warning message on auth,
        rate-limit, or other API failures.
    """
    proc = subprocess.run(
        [
            "gh",
            "api",
            "-X",
            "DELETE",
            f"repos/{repo}/issues/{issue_number}/labels/{label}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return True, None
    err_text = (proc.stderr or proc.stdout or "").strip()
    if "404" in err_text or "Not Found" in err_text:
        return True, None
    return (
        False,
        f"Failed to remove label {label!r} from issue #{issue_number}: {err_text}",
    )
