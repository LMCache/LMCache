# SPDX-License-Identifier: Apache-2.0
"""Minimal v1 automated RC and stable release helper."""

# Standard
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
TAG_RE = re.compile(
    r"^v(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:rc(?P<rc>[1-9]\d*))?$"
)
BREAKING_TITLE_RE = re.compile(r"^[a-zA-Z]+(?:\([^)]+\))?!:")
BREAKING_BODY_RE = re.compile(r"(?im)^\s*BREAKING[ -]CHANGE\s*:")
DEFAULT_REQUIRED_RC_CHECKS = (
    "Build main / Build artifacts (amd64)",
    "Run code quality checks / Check code quality",
)
RESERVED_SCOPED_CHECKS = frozenset(
    (
        *DEFAULT_REQUIRED_RC_CHECKS,
        "Build main",
        "Run code quality checks",
        "Run tests",
        "Detect changes",
    )
)
TEST_JOB_PREFIX = "Run tests / "
TEST_JOB_ALLOWED_STATUSES = frozenset({"success", "skipped"})
MINOR_LABELS = frozenset({"breaking", "release:minor"})
ALLOWED_ROLES = frozenset({"admin", "maintain"})
PUBLISH_WORKFLOW_PATH = ".github/workflows/publish.yml"
RC_HISTORY_LIMIT = 32
MAX_PR_PAGES = 20


@dataclass(frozen=True, order=True)
class ReleaseTag:
    """Parsed PEP 440 release tag supporting ``vX.Y.Z`` and ``vX.Y.ZrcN``."""

    major: int
    minor: int
    patch: int
    _is_stable_order: int
    rc: int

    @classmethod
    def from_parts(
        cls, major: int, minor: int, patch: int, rc: int | None = None
    ) -> "ReleaseTag":
        """Build a ``ReleaseTag`` from validated numeric components."""
        if rc is not None and rc < 1:
            raise ValueError(f"RC number must be >= 1, got {rc}")
        return cls(major, minor, patch, 1 if rc is None else 0, rc or 0)

    @classmethod
    def parse(cls, raw: str) -> "ReleaseTag":
        """Parse an immutable ``vX.Y.Z`` or ``vX.Y.ZrcN`` git tag."""
        match = TAG_RE.fullmatch(raw.strip())
        if not match:
            raise ValueError(
                f"Invalid release tag {raw!r}; expected vX.Y.Z or vX.Y.ZrcN"
            )
        rc_raw = match.group("rc")
        return cls.from_parts(
            int(match.group("major")),
            int(match.group("minor")),
            int(match.group("patch")),
            int(rc_raw) if rc_raw is not None else None,
        )

    @property
    def is_rc(self) -> bool:
        """Return True when this tag represents a release candidate."""
        return self._is_stable_order == 0

    def base_tuple(self) -> tuple[int, int, int]:
        """Return the ``(major, minor, patch)`` integer tuple."""
        return (self.major, self.minor, self.patch)

    def base_str(self) -> str:
        """Return ``X.Y.Z`` without leading ``v`` or RC suffix."""
        return f"{self.major}.{self.minor}.{self.patch}"

    def tag_name(self) -> str:
        """Return git tag name prefixed with ``v``."""
        suffix = f"rc{self.rc}" if self.is_rc else ""
        return f"v{self.base_str()}{suffix}"

    def with_rc(self, rc_num: int) -> "ReleaseTag":
        """Return an RC tag for this base version."""
        return ReleaseTag.from_parts(self.major, self.minor, self.patch, rc_num)

    def to_stable(self) -> "ReleaseTag":
        """Return the stable ``ReleaseTag`` for this base version."""
        return ReleaseTag.from_parts(self.major, self.minor, self.patch)


@dataclass(frozen=True)
class ReleasePlan:
    """Computed action plan for a scheduled or manual release run."""

    mode: str
    should_cut_rc: bool
    is_dry_run: bool
    next_rc_tag: str
    target_version: str
    target_sha: str
    latest_stable: str
    reason: str
    dev_head: str = ""


@dataclass(frozen=True)
class PromotionTarget:
    """Validated candidate RC tag and commit SHA for stable promotion."""

    candidate_rc_tag: str
    target_version: str
    target_sha: str


def parse_required_checks(raw: str | None) -> list[str]:
    """Parse ``RC_REQUIRED_CHECKS`` into a non-empty list of check names."""
    if raw is None or not raw.strip():
        return list(DEFAULT_REQUIRED_RC_CHECKS)
    stripped = raw.strip()
    if stripped.startswith(("[", "{")):
        parsed = json.loads(stripped)
        if not isinstance(parsed, list):
            raise ValueError("RC_REQUIRED_CHECKS JSON must be a list of strings")
        items = [str(item).strip() for item in parsed if str(item).strip()]
    else:
        items = [item.strip() for item in stripped.split(",") if item.strip()]
    if not items:
        raise ValueError("RC_REQUIRED_CHECKS cannot be empty")
    return items


def _pr_triggers_minor(pr: Mapping[str, Any]) -> bool:
    """Return True if a merged PR requires a minor version bump."""
    labels = {
        str(lbl).strip().lower() for lbl in pr.get("labels", []) if str(lbl).strip()
    }
    if labels & MINOR_LABELS:
        return True
    return bool(
        BREAKING_TITLE_RE.match(str(pr.get("title", "")))
        or BREAKING_BODY_RE.search(str(pr.get("body", "")))
    )


def resolve_next_rc(
    latest_stable: str,
    existing_rc_tags: list[str],
    merged_prs: list[dict[str, Any]],
) -> tuple[str, str]:
    """Resolve ``(target_version, next_rc_tag)`` monotonically without downgrades."""
    stable = ReleaseTag.parse(latest_stable)
    if stable.is_rc:
        raise ValueError(f"latest_stable must be a stable tag, got {latest_stable!r}")

    has_minor = any(_pr_triggers_minor(pr) for pr in merged_prs)
    if has_minor:
        computed = ReleaseTag.from_parts(stable.major, stable.minor + 1, 0)
    else:
        computed = ReleaseTag.from_parts(stable.major, stable.minor, stable.patch + 1)

    parsed_rcs: list[ReleaseTag] = []
    for raw in existing_rc_tags:
        try:
            tag = ReleaseTag.parse(raw)
        except ValueError:
            continue
        if tag.is_rc and tag.base_tuple() > stable.base_tuple():
            parsed_rcs.append(tag)

    highest_rc_base = max((tag.base_tuple() for tag in parsed_rcs), default=None)
    target_base = (
        max(computed.base_tuple(), highest_rc_base)
        if highest_rc_base is not None
        else computed.base_tuple()
    )
    target = ReleaseTag.from_parts(*target_base)
    max_rc = max(
        (tag.rc for tag in parsed_rcs if tag.base_tuple() == target_base), default=0
    )
    return target.base_str(), target.with_rc(max_rc + 1).tag_name()


def validate_promotion(
    candidate_rc_tag: str,
    latest_stable: str,
    tag_shas: Mapping[str, str],
) -> PromotionTarget:
    """Validate that ``candidate_rc_tag`` can be promoted to a stable release."""
    rc_tag = ReleaseTag.parse(candidate_rc_tag)
    if not rc_tag.is_rc:
        raise ValueError(f"Promotion requires an RC tag, got {candidate_rc_tag!r}")
    stable_anchor = ReleaseTag.parse(latest_stable)
    if rc_tag.base_tuple() <= stable_anchor.base_tuple():
        raise ValueError(
            f"Candidate base {rc_tag.base_str()} must exceed "
            f"latest stable {stable_anchor.base_str()}"
        )
    rc_sha = tag_shas.get(rc_tag.tag_name(), "").strip().lower()
    if not HEX40_RE.fullmatch(rc_sha):
        raise ValueError(
            f"Candidate RC tag {rc_tag.tag_name()!r} is missing or has invalid SHA"
        )
    stable_name = f"v{rc_tag.base_str()}"
    existing_stable_sha = tag_shas.get(stable_name, "").strip().lower()
    if existing_stable_sha:
        if existing_stable_sha != rc_sha:
            raise ValueError(
                f"Stable tag {stable_name!r} already exists at {existing_stable_sha}, "
                f"conflicting with {rc_tag.tag_name()} ({rc_sha})"
            )
        raise ValueError(f"Stable tag {stable_name!r} already exists at {rc_sha}")
    return PromotionTarget(rc_tag.tag_name(), rc_tag.base_str(), rc_sha)


def all_required_checks_passed(
    ci_results: Mapping[str, str], required_checks: list[str]
) -> bool:
    """Return True if required checks passed, no test failed, and >=1 test passed."""
    if not required_checks or not all(
        str(ci_results.get(name, "")).strip().lower() == "success"
        for name in required_checks
    ):
        return False
    parent_status = ci_results.get("Run tests")
    if parent_status is not None and str(parent_status).strip().lower() != "success":
        return False
    test_jobs = [
        (name, str(status).strip().lower())
        for name, status in ci_results.items()
        if name.startswith(TEST_JOB_PREFIX)
    ]
    if not all(status in TEST_JOB_ALLOWED_STATUSES for _, status in test_jobs):
        return False
    return any(
        name.startswith(f"{TEST_JOB_PREFIX}test: ") and status == "success"
        for name, status in test_jobs
    )


def verify_rc_on_pypi(
    rc_tag: str, *, package: str = "lmcache", timeout_sec: float = 15.0
) -> None:
    """Verify via a single PyPI JSON request that ``rc_tag`` is published."""
    parsed = ReleaseTag.parse(rc_tag)
    if not parsed.is_rc:
        raise ValueError(f"Expected an RC tag for PyPI check, got {rc_tag!r}")
    pep440 = f"{parsed.base_str()}rc{parsed.rc}"
    url = f"https://pypi.org/pypi/{package}/{pep440}/json"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise RuntimeError(
                    f"PyPI check for {package}=={pep440} returned HTTP {status}"
                )
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"PyPI check failed for {package}=={pep440}: HTTP {exc.code}"
        ) from exc
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"PyPI check failed for {package}=={pep440}: {exc}") from exc


def run_git(args: list[str]) -> str:
    """Execute a git command and return stripped stdout."""
    return subprocess.check_output(["git", *args], text=True).strip()


def run_gh_json(args: list[str], *, input_payload: dict[str, Any] | None = None) -> Any:
    """Execute a ``gh`` CLI call and parse its JSON stdout."""
    kwargs: dict[str, Any] = {"text": True}
    if input_payload is not None:
        kwargs["input"] = json.dumps(input_payload)
    out = subprocess.check_output(["gh", *args], **kwargs)
    return json.loads(out) if out.strip() else None


def list_tags() -> dict[str, str]:
    """Return mapping of git tag name to peeled lowercase 40-char commit SHA."""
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
        tags[name] = (peeled if obj_type == "tag" and peeled else obj_sha).lower()
    return tags


def is_ancestor(ancestor_sha: str, descendant_ref: str) -> bool:
    """Return True if ``ancestor_sha`` is reachable from ``descendant_ref``."""
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor_sha, descendant_ref],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def require_maintainer_role(repo: str, actor: str) -> None:
    """Verify ``actor`` holds ``admin`` or ``maintain`` ``role_name`` on ``repo``."""
    if not actor:
        raise ValueError("Missing triggering actor for authorization check")
    data = run_gh_json(["api", f"repos/{repo}/collaborators/{actor}/permission"]) or {}
    role = str(data.get("role_name") or "").strip().lower()
    if role not in ALLOWED_ROLES:
        raise PermissionError(
            f"Actor {actor!r} has role_name {role!r}; "
            f"requires one of {sorted(ALLOWED_ROLES)}"
        )


def _latest_stable_tag(tag_shas: Mapping[str, str]) -> str:
    """Return the highest stable ``vX.Y.Z`` tag name from ``tag_shas``."""
    stables: list[ReleaseTag] = []
    for name in tag_shas:
        try:
            tag = ReleaseTag.parse(name)
        except ValueError:
            continue
        if not tag.is_rc:
            stables.append(tag)
    if not stables:
        raise ValueError("No stable vX.Y.Z tags found in repository")
    return max(stables).tag_name()


def list_merged_prs_in_range(
    repo: str, base_ref: str, head_sha: str
) -> list[dict[str, Any]]:
    """Collect merged PR metadata for commits in ``base_ref..head_sha``."""
    rev_out = run_git(["rev-list", f"{base_ref}..{head_sha}"])
    sha_set = {line.strip().lower() for line in rev_out.splitlines() if line.strip()}
    if not sha_set:
        return []
    prs: list[dict[str, Any]] = []
    seen: set[int] = set()
    matched: set[str] = set()
    for page in range(1, MAX_PR_PAGES + 1):
        endpoint = (
            f"repos/{repo}/pulls?state=closed&base=dev&sort=updated&direction=desc"
            f"&per_page=100&page={page}"
        )
        items = run_gh_json(["api", endpoint]) or []
        if not items:
            break
        for pr in items:
            num = pr.get("number")
            merge_sha = str(pr.get("merge_commit_sha") or "").strip().lower()
            if (
                not pr.get("merged_at")
                or num is None
                or int(num) in seen
                or merge_sha not in sha_set
            ):
                continue
            seen.add(int(num))
            matched.add(merge_sha)
            prs.append(
                {
                    "number": int(num),
                    "title": str(pr.get("title") or ""),
                    "labels": [
                        str(lbl.get("name") or "") for lbl in pr.get("labels", [])
                    ],
                    "body": str(pr.get("body") or ""),
                }
            )
        if len(matched) >= len(sha_set) or len(items) < 100:
            break
    return prs


def collect_dev_ci_results(repo: str, sha: str) -> dict[str, str]:
    """Collect job results from the latest ``publish.yml`` ``dev`` push run for ``sha``.

    Legacy commit statuses are appended only for unreserved contexts not
    already reported by the scoped workflow run attempt.
    """
    norm_sha = sha.strip().lower()
    pages = run_gh_json(
        [
            "api",
            "--paginate",
            "--slurp",
            f"repos/{repo}/actions/runs?head_sha={norm_sha}&per_page=100",
        ]
    )
    if (
        not isinstance(pages, list)
        or not pages
        or any(not isinstance(page.get("workflow_runs"), list) for page in pages)
    ):
        raise ValueError(f"Malformed workflow runs response for {norm_sha}")

    matching = [
        run
        for page in pages
        for run in page["workflow_runs"]
        if str(run.get("path") or "").strip() == PUBLISH_WORKFLOW_PATH
        and str(run.get("event") or "").strip() == "push"
        and str(run.get("head_branch") or "").strip() == "dev"
        and str(run.get("head_sha") or "").strip().lower() == norm_sha
        and all(
            int(run.get(k) or 0) > 0 for k in ("id", "run_attempt", "check_suite_id")
        )
    ]
    results: dict[str, str] = {}
    if matching:
        selected = max(matching, key=lambda r: (int(r["id"]), int(r["run_attempt"])))
        run_id, attempt = int(selected["id"]), int(selected["run_attempt"])
        job_pages = run_gh_json(
            [
                "api",
                "--paginate",
                "--slurp",
                f"repos/{repo}/actions/runs/{run_id}/attempts/{attempt}/jobs?per_page=100",
            ]
        )
        if not isinstance(job_pages, list) or not job_pages:
            raise ValueError(
                f"Malformed jobs response for run {run_id} attempt {attempt}"
            )
        jobs = sorted(
            (job for page in job_pages for job in page["jobs"]),
            key=lambda job: int(job["id"]),
        )
        for job in jobs:
            if str(job.get("head_sha") or "").strip().lower() != norm_sha:
                continue
            status = str(job.get("status") or "pending").strip().lower()
            if status == "completed":
                status = str(job.get("conclusion") or "missing").strip().lower()
            results[str(job["name"])] = status

    status_obj = run_gh_json(["api", f"repos/{repo}/commits/{norm_sha}/status"]) or {}
    for item in status_obj.get("statuses", []):
        ctx = str(item["context"])
        if (
            ctx not in results
            and ctx not in RESERVED_SCOPED_CHECKS
            and not ctx.startswith(TEST_JOB_PREFIX)
        ):
            results[ctx] = str(item.get("state") or "pending").strip().lower()
    return results


def find_newest_passing_dev_commit(
    repo: str,
    dev_sha: str,
    baseline_sha: str | None,
    required_checks: list[str],
) -> str | None:
    """Return newest first-parent ``dev`` commit with all required checks passing."""
    history = run_git(
        ["rev-list", "--first-parent", f"--max-count={RC_HISTORY_LIMIT}", dev_sha]
    ).splitlines()
    if not history or history[0].strip().lower() != dev_sha.strip().lower():
        raise ValueError("Could not establish first-parent dev history")
    for raw_sha in history:
        sha = raw_sha.strip().lower()
        if baseline_sha and sha == baseline_sha.strip().lower():
            break
        if baseline_sha and not is_ancestor(baseline_sha, sha):
            break
        if all_required_checks_passed(
            collect_dev_ci_results(repo, sha), required_checks
        ):
            return sha
    return None


def _write_outputs(outputs: Mapping[str, str]) -> None:
    """Write key=value pairs to ``GITHUB_OUTPUT`` when running in Actions."""
    out_path = os.environ.get("GITHUB_OUTPUT")
    if out_path:
        with Path(out_path).open("a", encoding="utf-8") as fh:
            for key, value in outputs.items():
                fh.write(f"{key}={value}\n")


def _append_summary(text: str) -> None:
    """Append markdown text to ``GITHUB_STEP_SUMMARY`` when running in Actions."""
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as fh:
            fh.write(text + "\n")


def _plan_next_rc(
    repo: str,
    action: str,
    latest_stable: str,
    tag_shas: Mapping[str, str],
    required_checks: list[str],
) -> ReleasePlan:
    """Compute a ``ReleasePlan`` for ``dry_run`` or ``run_rc``."""
    dev_sha = run_git(["rev-parse", "origin/dev"]).lower()
    passing_sha = find_newest_passing_dev_commit(
        repo, dev_sha, tag_shas.get(latest_stable), required_checks
    )
    if passing_sha is None:
        return ReleasePlan(
            action,
            False,
            action == "dry_run",
            "",
            "",
            "",
            latest_stable,
            "No passing dev commit found",
            dev_sha,
        )
    parsed_rcs: list[ReleaseTag] = []
    for name in tag_shas:
        try:
            tag = ReleaseTag.parse(name)
        except ValueError:
            continue
        if tag.is_rc:
            parsed_rcs.append(tag)
    prs = list_merged_prs_in_range(repo, latest_stable, passing_sha)
    target_ver, next_rc = resolve_next_rc(
        latest_stable, [t.tag_name() for t in parsed_rcs], prs
    )
    same_base_rcs = [t for t in parsed_rcs if t.base_str() == target_ver]
    latest_rc = max(same_base_rcs, default=None)
    if latest_rc is not None:
        latest_rc_sha = tag_shas[latest_rc.tag_name()]
        if passing_sha == latest_rc_sha or not is_ancestor(latest_rc_sha, passing_sha):
            return ReleasePlan(
                action,
                False,
                action == "dry_run",
                next_rc,
                target_ver,
                passing_sha,
                latest_stable,
                f"No passing commit strictly newer than {latest_rc.tag_name()}",
                dev_sha,
            )
    should_cut = action == "run_rc"
    reason = "Ready to cut RC" if should_cut else "Dry run"
    return ReleasePlan(
        action,
        should_cut,
        action == "dry_run",
        next_rc,
        target_ver,
        passing_sha,
        latest_stable,
        reason,
        dev_sha,
    )


def cmd_plan(env: Mapping[str, str] = os.environ) -> int:
    """Evaluate schedule or manual dispatch inputs and emit plan outputs."""
    repo = env["GITHUB_REPOSITORY"]
    event = env.get("EVENT_NAME", "workflow_dispatch")
    action = (
        env.get("INPUT_ACTION", "dry_run") if event == "workflow_dispatch" else "run_rc"
    )

    tag_shas = list_tags()
    latest_stable = _latest_stable_tag(tag_shas)
    if action == "promote_stable":
        target = validate_promotion(
            env.get("INPUT_CANDIDATE_RC_TAG", ""), latest_stable, tag_shas
        )
        plan = ReleasePlan(
            "promote_stable",
            False,
            False,
            target.candidate_rc_tag,
            target.target_version,
            target.target_sha,
            latest_stable,
            "Ready for approval",
        )
    else:
        req_checks = parse_required_checks(env.get("RC_REQUIRED_CHECKS"))
        plan = _plan_next_rc(repo, action, latest_stable, tag_shas, req_checks)

    _write_outputs(
        {
            "mode": plan.mode,
            "should_cut_rc": str(plan.should_cut_rc).lower(),
            "is_dry_run": str(plan.is_dry_run).lower(),
            "next_rc_tag": plan.next_rc_tag,
            "target_version": plan.target_version,
            "target_sha": plan.target_sha,
            "latest_stable": plan.latest_stable,
        }
    )
    summary_lines = [
        f"### Release Plan ({plan.mode})",
        f"- Reason: {plan.reason}",
        f"- Latest stable: `{plan.latest_stable}`",
        f"- dev HEAD: `{plan.dev_head or 'none'}`",
        f"- Selected SHA: `{plan.target_sha or 'none'}`",
        f"- Target: `{plan.next_rc_tag or 'none'}` @ `{plan.target_sha or 'none'}`",
    ]
    print(f"dev HEAD: {plan.dev_head or 'none'}")
    print(f"selected SHA: {plan.target_sha or 'none'}")
    if plan.target_sha and plan.dev_head and plan.target_sha != plan.dev_head:
        warning = (
            f"::warning::Selected RC commit {plan.target_sha[:12]} is behind "
            f"dev HEAD {plan.dev_head[:12]}; newer commits are not included."
        )
        print(warning)
        summary_lines.append(
            f"- Warning: Selected RC commit `{plan.target_sha[:12]}` is behind "
            f"`dev` HEAD `{plan.dev_head[:12]}`; newer commits are not included."
        )
    _append_summary("\n".join(summary_lines))
    return 0


def _verify_rc_lock_state(
    rc_tag: ReleaseTag, target_sha: str, tags: Mapping[str, str]
) -> None:
    """Verify under lock that ``rc_tag`` is strictly newer than stable/prior RC."""
    latest_stable = _latest_stable_tag(tags)
    if not (rc_tag.to_stable() > ReleaseTag.parse(latest_stable)):
        raise RuntimeError(
            f"Refusing to publish {rc_tag.tag_name()}: "
            f"latest stable is already {latest_stable}"
        )
    if rc_tag.tag_name() in tags:
        raise ValueError(f"RC tag {rc_tag.tag_name()!r} already exists")
    stable_tag = ReleaseTag.parse(latest_stable)
    all_active_rcs: list[ReleaseTag] = []
    for name in tags:
        try:
            tag = ReleaseTag.parse(name)
        except ValueError:
            continue
        if tag.is_rc and tag.to_stable() > stable_tag:
            all_active_rcs.append(tag)
    if all_active_rcs:
        highest_base = max(t.to_stable() for t in all_active_rcs)
        if rc_tag.to_stable() < highest_base:
            raise RuntimeError(
                f"Refusing to publish {rc_tag.tag_name()}: "
                f"higher active RC base {highest_base.tag_name()} already exists"
            )
    same_base_rcs = [
        tag for tag in all_active_rcs if tag.base_tuple() == rc_tag.base_tuple()
    ]
    latest_rc = max(same_base_rcs, default=None)
    expected_rc = rc_tag.with_rc((latest_rc.rc if latest_rc else 0) + 1).tag_name()
    if rc_tag.tag_name() != expected_rc:
        raise RuntimeError(
            f"RC ordinal mismatch for {rc_tag.tag_name()}: expected {expected_rc}"
        )
    if latest_rc is not None:
        prev_sha = tags[latest_rc.tag_name()]
        if target_sha == prev_sha or not is_ancestor(prev_sha, target_sha):
            raise RuntimeError(
                f"Refusing to publish {rc_tag.tag_name()} at {target_sha}: "
                f"not strictly newer than {latest_rc.tag_name()} ({prev_sha})"
            )


def cmd_publish_rc(env: Mapping[str, str] = os.environ) -> int:
    """Re-verify authorization and passing CI under lock, then publish an RC release."""
    repo = env["GITHUB_REPOSITORY"]
    if env.get("EVENT_NAME") == "workflow_dispatch":
        require_maintainer_role(repo, env.get("ACTOR", ""))
    next_rc_tag = env["NEXT_RC_TAG"]
    target_sha = env["TARGET_SHA"].strip().lower()
    if not HEX40_RE.fullmatch(target_sha):
        raise ValueError(f"Invalid target SHA {target_sha!r}")
    rc_tag = ReleaseTag.parse(next_rc_tag)
    if not rc_tag.is_rc:
        raise ValueError(f"publish-rc requires an RC tag, got {next_rc_tag!r}")
    _verify_rc_lock_state(rc_tag, target_sha, list_tags())
    req_checks = parse_required_checks(env.get("RC_REQUIRED_CHECKS"))
    if not all_required_checks_passed(
        collect_dev_ci_results(repo, target_sha), req_checks
    ):
        raise RuntimeError(f"Required RC checks are not all passing on {target_sha}")

    run_gh_json(
        ["api", "-X", "POST", f"repos/{repo}/releases", "--input", "-"],
        input_payload={
            "tag_name": next_rc_tag,
            "target_commitish": target_sha,
            "name": next_rc_tag,
            "prerelease": True,
            "draft": False,
            "generate_release_notes": True,
        },
    )
    _append_summary(
        f"Published RC `{next_rc_tag}` @ `{target_sha}` "
        "with native generated release notes."
    )
    return 0


def cmd_promote_stable(env: Mapping[str, str] = os.environ) -> int:
    """Re-verify actor role and RC ancestry under lock, then publish stable release."""
    repo = env["GITHUB_REPOSITORY"]
    require_maintainer_role(repo, env.get("ACTOR", ""))
    tag_shas = list_tags()
    latest_stable = _latest_stable_tag(tag_shas)
    target = validate_promotion(env["CANDIDATE_RC_TAG"], latest_stable, tag_shas)
    expected_sha = env.get("CANDIDATE_SHA", "").strip().lower()
    if not HEX40_RE.fullmatch(expected_sha):
        raise ValueError(f"Missing or invalid CANDIDATE_SHA {expected_sha!r}")
    if target.target_sha != expected_sha:
        raise ValueError(
            f"{target.candidate_rc_tag} moved to {target.target_sha}, "
            f"expected approved {expected_sha}"
        )
    if not is_ancestor(target.target_sha, "origin/dev"):
        raise ValueError(
            f"{target.candidate_rc_tag} ({target.target_sha}) "
            "is not an ancestor of origin/dev"
        )
    verify_rc_on_pypi(target.candidate_rc_tag)

    stable_tag = f"v{target.target_version}"
    run_gh_json(
        ["api", "-X", "POST", f"repos/{repo}/releases", "--input", "-"],
        input_payload={
            "tag_name": stable_tag,
            "target_commitish": target.target_sha,
            "name": stable_tag,
            "draft": False,
            "prerelease": False,
            "make_latest": "true",
            "generate_release_notes": True,
        },
    )
    _append_summary(
        f"Published stable `{stable_tag}` "
        f"from `{target.candidate_rc_tag}` @ `{target.target_sha}`."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``plan``, ``publish-rc``, and ``promote-stable``."""
    args = sys.argv[1:] if argv is None else argv
    commands = {
        "plan": cmd_plan,
        "publish-rc": cmd_publish_rc,
        "promote-stable": cmd_promote_stable,
    }
    if len(args) != 1 or args[0] not in commands:
        raise SystemExit(f"Usage: release.py {{{'|'.join(commands)}}}")
    return commands[args[0]]()


if __name__ == "__main__":
    raise SystemExit(main())
