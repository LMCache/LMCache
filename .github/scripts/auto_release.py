# SPDX-License-Identifier: Apache-2.0
"""Automated RC cutting and Stable promotion helper for LMCache."""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import argparse
import json
import os
import re
import subprocess
import sys

TARGET_REPOSITORY = "LMCache/LMCache"
PUBLISH_WORKFLOW_FILE = "publish.yml"
DETECT_CHANGES_JOB = "Detect changes"
CODE_QUALITY_JOB = "Run code quality checks / Check code quality"

REQUIRED_CORE_BUILD_JOBS: tuple[str, ...] = (
    "Build main / Build artifacts (amd64)",
    "Build main / Build artifacts (arm64)",
    "Build CPU / Build Apple Silicon CPU wheel (CPython 3.12)",
    "Build CLI / Build CLI artifacts",
    "Build client / Build lmcache-client (CPU)",
    "Build client / Build lmcache-client release (amd64)",
    "Build client / Build lmcache-client release (arm64)",
    "Build raw-block Rust module / Build raw-block wheels (amd64)",
    "Build raw-block Rust module / Build raw-block wheels (arm64)",
    "Build NIXL connector / Build NIXL connector wheels (amd64)",
    "Build NIXL connector / Build NIXL connector wheels (arm64)",
)

CORE_PACKAGES: tuple[str, ...] = (
    "lmcache",
    "lmcache-cli",
    "lmcache-client",
    "lmcache-rust-raw-block-io",
    "lmcache-nixl",
)

CORE_ASSET_PREFIXES: dict[str, tuple[str, ...]] = {
    "lmcache": ("lmcache-",),
    "lmcache-cli": ("lmcache_cli-", "lmcache-cli-"),
    "lmcache-client": ("lmcache_client-", "lmcache-client-"),
    "lmcache-rust-raw-block-io": (
        "lmcache_rust_raw_block_io-",
        "lmcache-rust-raw-block-io-",
    ),
    "lmcache-nixl": ("lmcache_nixl-", "lmcache-nixl-"),
}

ALLOWED_MAINTAINER_ROLES: frozenset[str] = frozenset({"admin", "maintain"})
SEMVER_STABLE_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
SEMVER_RC_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)rc(\d+)$")
BASE_VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
HTTP_TIMEOUT_SECONDS = 30
MAX_CANDIDATE_COMMITS = 100
GITHUB_API_BASE = "https://api.github.com"
PYPI_API_BASE = "https://pypi.org/pypi"
TAG_BOT_NAME = "github-actions[bot]"
TAG_BOT_EMAIL = "41898282+github-actions[bot]@users.noreply.github.com"


class ReleaseError(RuntimeError):
    """Fail-closed operational error with a safe machine-readable error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ParsedVersion:
    """PEP 440 ordering for vX.Y.Z and vX.Y.ZrcN tags."""

    major: int
    minor: int
    patch: int
    rc: int | None

    @property
    def base(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    @property
    def base_str(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"

    @property
    def tag(self) -> str:
        if self.rc is None:
            return f"v{self.base_str}"
        return f"v{self.base_str}rc{self.rc}"

    @property
    def pypi_version(self) -> str:
        if self.rc is None:
            return self.base_str
        return f"{self.base_str}rc{self.rc}"

    def sort_key(self) -> tuple[int, int, int, int, int]:
        # In PEP 440, vX.Y.ZrcN < vX.Y.Z.
        is_final = 1 if self.rc is None else 0
        rc_num = 0 if self.rc is None else self.rc
        return (self.major, self.minor, self.patch, is_final, rc_num)


@dataclass(frozen=True)
class CommitGateStatus:
    """Evaluation result of publish.yml push run on a dev commit."""

    sha: str
    state: str  # "pass", "skipped", "pending", "failed", "missing"
    reason: str
    run_id: int | None = None
    run_url: str = ""


@dataclass(frozen=True)
class RCPlan:
    """Output of RC planning on dev."""

    should_release: bool
    rc_tag: str
    base_version: str
    target_sha: str
    dev_head: str
    head_skipped_reason: str
    latest_stable_tag: str
    summary_lines: tuple[str, ...]


@dataclass(frozen=True)
class PromotePlan:
    """Validated inputs for promoting a specific RC tag to Stable."""

    rc_tag: str
    stable_tag: str
    target_sha: str
    prerelease_url: str
    previous_stable_tag: str | None = None


JsonObject = dict[str, object]


def parse_version_tag(tag: str) -> ParsedVersion | None:
    """Parse vX.Y.Z or vX.Y.ZrcN into a ParsedVersion, or None if non-matching."""
    m_stable = SEMVER_STABLE_RE.match(tag)
    if m_stable is not None:
        return ParsedVersion(
            int(m_stable.group(1)),
            int(m_stable.group(2)),
            int(m_stable.group(3)),
            None,
        )
    m_rc = SEMVER_RC_RE.match(tag)
    if m_rc is not None:
        rc_num = int(m_rc.group(4))
        if rc_num <= 0:
            return None
        return ParsedVersion(
            int(m_rc.group(1)),
            int(m_rc.group(2)),
            int(m_rc.group(3)),
            rc_num,
        )
    return None


def parse_base_version(raw: str) -> tuple[int, int, int]:
    """Parse X.Y.Z or vX.Y.Z base version string."""
    match = BASE_VERSION_RE.match(raw.strip())
    if match is None:
        raise ReleaseError(
            "INVALID_BASE_VERSION",
            f"Invalid base_version format: {raw!r} (expected X.Y.Z)",
        )
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _as_dict(value: object, context: str) -> JsonObject:
    if not isinstance(value, dict):
        raise ReleaseError("API_SCHEMA_ERROR", f"Expected JSON object for {context}")
    result: JsonObject = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ReleaseError("API_SCHEMA_ERROR", f"Non-string key in {context}")
        result[key] = item
    return result


def _as_list(value: object, context: str) -> list[object]:
    if not isinstance(value, list):
        raise ReleaseError("API_SCHEMA_ERROR", f"Expected JSON list for {context}")
    return value


def _req_str(obj: JsonObject, key: str, context: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str):
        raise ReleaseError(
            "API_SCHEMA_ERROR",
            f"Missing or non-string key '{key}' in {context}",
        )
    return val


def _opt_int(obj: JsonObject, key: str, default: int) -> int:
    val = obj.get(key)
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return default


def _req_int(obj: JsonObject, key: str, context: str) -> int:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ReleaseError(
            "API_SCHEMA_ERROR",
            f"Missing or non-int key '{key}' in {context}",
        )
    return val


def _req_bool(obj: JsonObject, key: str, context: str) -> bool:
    val = obj.get(key)
    if not isinstance(val, bool):
        raise ReleaseError(
            "API_SCHEMA_ERROR",
            f"Missing or non-bool key '{key}' in {context}",
        )
    return val


def _http_json(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    payload: JsonObject | None = None,
    allow_404: bool = False,
) -> tuple[int, object]:
    """Perform a bounded HTTP JSON request; never leaks tokens on error."""
    headers: dict[str, str] = {
        "Accept": "application/vnd.github+json" if token else "application/json",
        "User-Agent": "lmcache-auto-release",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
        headers["X-GitHub-Api-Version"] = "2022-11-28"
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=HTTP_TIMEOUT_SECONDS) as resp:
            status = int(resp.status)
            raw = resp.read().decode("utf-8")
            if not raw.strip():
                return status, {}
            return status, json.loads(raw)
    except HTTPError as exc:
        if allow_404 and exc.code == 404:
            return 404, None
        raise ReleaseError(
            f"HTTP_{exc.code}",
            f"HTTP {exc.code} calling {method} {url.split('?')[0]}",
        ) from None
    except URLError as exc:
        raise ReleaseError(
            "HTTP_NETWORK_ERROR",
            f"Network error calling {method} {url.split('?')[0]}: {exc.reason}",
        ) from None
    except json.JSONDecodeError:
        raise ReleaseError(
            "API_INVALID_JSON",
            f"Invalid JSON response from {url.split('?')[0]}",
        ) from None


class GitHubClient:
    """Minimal paginated GitHub REST API client using stdlib urllib."""

    def __init__(self, repo: str, token: str) -> None:
        if not token.strip():
            raise ReleaseError("MISSING_TOKEN", "GitHub token is empty")
        self.repo = repo
        self._token = token

    def get_json(self, path: str, *, allow_404: bool = False) -> tuple[int, object]:
        url = f"{GITHUB_API_BASE}{path}"
        return _http_json(url, method="GET", token=self._token, allow_404=allow_404)

    def post_json(self, path: str, payload: JsonObject) -> JsonObject:
        url = f"{GITHUB_API_BASE}{path}"
        _, data = _http_json(url, method="POST", token=self._token, payload=payload)
        return _as_dict(data, path)

    def get_collaborator_role(self, actor: str) -> str:
        encoded = quote(actor, safe="")
        path = f"/repos/{self.repo}/collaborators/{encoded}/permission"
        _, data = self.get_json(path)
        obj = _as_dict(data, path)
        return _req_str(obj, "role_name", path)

    def verify_push_access(self) -> None:
        """Preflight token validity and Contents: write access before pushing tags."""
        path = f"/repos/{self.repo}"
        _, data = self.get_json(path)
        obj = _as_dict(data, path)
        perms = _as_dict(obj.get("permissions"), f"{path}.permissions")
        if perms.get("push") is not True:
            raise ReleaseError(
                "RELEASE_TOKEN_INSUFFICIENT_SCOPE",
                f"Release token lacks push permission on {self.repo}",
            )

    def list_release_assets(self, release_id: int) -> list[JsonObject]:
        results: list[JsonObject] = []
        page = 1
        while True:
            path = (
                f"/repos/{self.repo}/releases/{release_id}/assets"
                f"?per_page=100&page={page}"
            )
            _, data = self.get_json(path)
            items = _as_list(data, path)
            if not items:
                break
            for item in items:
                results.append(_as_dict(item, path))
            if len(items) < 100:
                break
            page += 1
        return results

    def list_releases(self) -> list[JsonObject]:
        results: list[JsonObject] = []
        page = 1
        while True:
            path = f"/repos/{self.repo}/releases?per_page=100&page={page}"
            _, data = self.get_json(path)
            items = _as_list(data, path)
            if not items:
                break
            for item in items:
                results.append(_as_dict(item, path))
            if len(items) < 100:
                break
            page += 1
        return results

    def get_release_by_tag(self, tag: str) -> JsonObject | None:
        encoded = quote(tag, safe="")
        path = f"/repos/{self.repo}/releases/tags/{encoded}"
        status, data = self.get_json(path, allow_404=True)
        if status == 404 or data is None:
            return None
        return _as_dict(data, path)

    def list_workflow_runs(
        self,
        workflow_file: str,
        *,
        event: str,
        branch: str | None = None,
        head_sha: str | None = None,
        per_page: int = 30,
    ) -> list[JsonObject]:
        params = [f"event={quote(event)}", f"per_page={per_page}"]
        if branch is not None:
            params.append(f"branch={quote(branch)}")
        if head_sha is not None:
            params.append(f"head_sha={quote(head_sha)}")
        path = (
            f"/repos/{self.repo}/actions/workflows/{quote(workflow_file)}"
            f"/runs?{'&'.join(params)}"
        )
        _, data = self.get_json(path)
        obj = _as_dict(data, path)
        raw_runs = _as_list(obj.get("workflow_runs"), f"{path}.workflow_runs")
        return [_as_dict(item, f"{path}.workflow_runs[]") for item in raw_runs]

    def list_run_jobs(self, run_id: int) -> list[JsonObject]:
        jobs: list[JsonObject] = []
        page = 1
        while True:
            path = (
                f"/repos/{self.repo}/actions/runs/{run_id}/jobs"
                f"?per_page=100&page={page}"
            )
            _, data = self.get_json(path)
            obj = _as_dict(data, path)
            batch = _as_list(obj.get("jobs"), f"{path}.jobs")
            if not batch:
                break
            for item in batch:
                jobs.append(_as_dict(item, f"{path}.jobs[]"))
            total_count = _req_int(obj, "total_count", path)
            if len(jobs) >= total_count or len(batch) < 100:
                break
            page += 1
        return jobs

    def generate_release_notes(
        self,
        *,
        tag_name: str,
        target_commitish: str,
        previous_tag_name: str | None = None,
    ) -> str:
        """Generate native GitHub release notes compared against previous_tag_name."""
        payload: JsonObject = {
            "tag_name": tag_name,
            "target_commitish": target_commitish,
        }
        if previous_tag_name:
            payload["previous_tag_name"] = previous_tag_name
        obj = self.post_json(f"/repos/{self.repo}/releases/generate-notes", payload)
        return _req_str(obj, "body", "generate-notes")

    def create_release(
        self,
        *,
        tag: str,
        target_sha: str,
        name: str,
        body: str,
        prerelease: bool,
        make_latest: str,
        generate_release_notes: bool = False,
    ) -> JsonObject:
        return self.post_json(
            f"/repos/{self.repo}/releases",
            {
                "tag_name": tag,
                "target_commitish": target_sha,
                "name": name,
                "body": body,
                "draft": False,
                "prerelease": prerelease,
                "generate_release_notes": generate_release_notes,
                "make_latest": make_latest,
            },
        )


def run_git(args: list[str], *, cwd: Path | None = None) -> str:
    """Run a git command and return stripped stdout, raising ReleaseError on failure."""
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ReleaseError(
            "GIT_COMMAND_FAILED",
            f"git {' '.join(args)} failed (rc={proc.returncode}): "
            f"{proc.stderr.strip()}",
        )
    return proc.stdout.strip()


def git_tag_to_commit_map(*, cwd: Path | None = None) -> dict[str, str]:
    """Return mapping of v* git tag name -> dereferenced commit SHA."""
    out = run_git(
        [
            "for-each-ref",
            "--format=%(refname:short) %(*objectname) %(objectname)",
            "refs/tags/v*",
        ],
        cwd=cwd,
    )
    mapping: dict[str, str] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        tag_name = parts[0]
        commit_sha = parts[1] if len(parts) == 3 and parts[1] else parts[-1]
        if SHA40_RE.match(commit_sha):
            mapping[tag_name] = commit_sha
    return mapping


def git_is_ancestor(ancestor: str, descendant: str, *, cwd: Path | None = None) -> bool:
    """Return True iff ancestor is an ancestor of (or equal to) descendant."""
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return True
    if proc.returncode == 1:
        return False
    raise ReleaseError(
        "GIT_ANCESTRY_ERROR",
        f"git merge-base failed for {ancestor}..{descendant}: {proc.stderr.strip()}",
    )


def git_first_parent_commits(
    base_ref: str,
    stop_ref: str | None,
    *,
    cwd: Path | None = None,
) -> list[str]:
    """List commit SHAs newest-first along --first-parent of base_ref since stop_ref."""
    rev_range = base_ref if stop_ref is None else f"{stop_ref}..{base_ref}"
    out = run_git(["rev-list", "--first-parent", rev_range], cwd=cwd)
    return [line.strip() for line in out.splitlines() if line.strip()]


def collect_known_releases(
    git_tags: dict[str, str],
    gh_releases: list[JsonObject],
) -> tuple[
    dict[str, ParsedVersion],
    ParsedVersion | None,
    dict[tuple[int, int, int], ParsedVersion],
    set[str],
]:
    """Merge git tags and non-draft GitHub Releases into canonical version state."""
    known_versions: dict[str, ParsedVersion] = {}
    released_shas: set[str] = set()

    for tag, sha in git_tags.items():
        parsed = parse_version_tag(tag)
        if parsed is not None:
            known_versions[tag] = parsed
            released_shas.add(sha)

    for rel in gh_releases:
        is_draft = _req_bool(rel, "draft", "release")
        if is_draft:
            continue
        tag = _req_str(rel, "tag_name", "release")
        parsed = parse_version_tag(tag)
        if parsed is not None:
            known_versions[tag] = parsed
            if tag in git_tags:
                released_shas.add(git_tags[tag])
            target = rel.get("target_commitish")
            if isinstance(target, str) and SHA40_RE.match(target):
                released_shas.add(target)

    latest_stable: ParsedVersion | None = None
    latest_rc_by_base: dict[tuple[int, int, int], ParsedVersion] = {}
    for ver in known_versions.values():
        if ver.rc is None:
            if latest_stable is None or ver.sort_key() > latest_stable.sort_key():
                latest_stable = ver
        else:
            prev = latest_rc_by_base.get(ver.base)
            if prev is None or ver.sort_key() > prev.sort_key():
                latest_rc_by_base[ver.base] = ver

    return known_versions, latest_stable, latest_rc_by_base, released_shas


def _is_valid_detect_changes_skip(
    by_name: dict[str, JsonObject],
    required_jobs: tuple[str, ...],
) -> bool:
    parent_names = (
        "Build main",
        "Build CPU",
        "Build CLI",
        "Build client",
        "Build raw-block Rust module",
        "Build NIXL connector",
        "Run code quality checks",
    )
    present_required = [name for name in required_jobs if name in by_name]
    if not present_required:
        present_parents = [name for name in parent_names if name in by_name]
        return bool(present_parents) and all(
            by_name[p].get("status") == "completed"
            and by_name[p].get("conclusion") == "skipped"
            for p in present_parents
        )
    return len(present_required) == len(required_jobs) and all(
        by_name[n].get("status") == "completed"
        and by_name[n].get("conclusion") == "skipped"
        for n in required_jobs
    )


def _classify_required_jobs(
    by_name: dict[str, JsonObject],
    required_jobs: tuple[str, ...],
    sha: str,
    run_id: int,
    run_url: str,
) -> CommitGateStatus:
    if _is_valid_detect_changes_skip(by_name, required_jobs):
        return CommitGateStatus(
            sha=sha,
            state="skipped",
            reason="Skipped by Detect changes path filter",
            run_id=run_id,
            run_url=run_url,
        )
    missing_jobs: list[str] = []
    pending_jobs: list[str] = []
    failed_jobs: list[str] = []
    for req_name in required_jobs:
        req_job = by_name.get(req_name)
        if req_job is None:
            missing_jobs.append(req_name)
            continue
        status = _req_str(req_job, "status", req_name)
        conclusion = req_job.get("conclusion")
        if status != "completed":
            pending_jobs.append(f"{req_name} ({status})")
        elif conclusion != "success":
            failed_jobs.append(f"{req_name} ({conclusion})")
    if failed_jobs:
        return CommitGateStatus(
            sha=sha,
            state="failed",
            reason="Failed required jobs: " + ", ".join(failed_jobs),
            run_id=run_id,
            run_url=run_url,
        )
    if pending_jobs or missing_jobs:
        details = pending_jobs + [f"{m} (missing)" for m in missing_jobs]
        return CommitGateStatus(
            sha=sha,
            state="pending",
            reason="Pending/missing required jobs: " + ", ".join(details),
            run_id=run_id,
            run_url=run_url,
        )
    return CommitGateStatus(
        sha=sha,
        state="pass",
        reason="All 11 core PyPI build jobs and Check code quality passed",
        run_id=run_id,
        run_url=run_url,
    )


def evaluate_publish_run_for_commit(
    client: GitHubClient,
    sha: str,
) -> CommitGateStatus:
    """Evaluate the newest publish.yml push run on dev for a given commit SHA."""
    runs = client.list_workflow_runs(
        PUBLISH_WORKFLOW_FILE,
        event="push",
        branch="dev",
        head_sha=sha,
    )
    matching = [
        run
        for run in runs
        if run.get("head_sha") == sha
        and run.get("event") == "push"
        and run.get("head_branch") == "dev"
    ]
    if not matching:
        return CommitGateStatus(
            sha=sha,
            state="missing",
            reason="No publish.yml push run on dev found for commit",
        )

    matching.sort(
        key=lambda r: (
            _req_int(r, "run_number", "workflow_run"),
            _opt_int(r, "run_attempt", 1),
            _req_int(r, "id", "workflow_run"),
        ),
        reverse=True,
    )
    latest_run = matching[0]
    run_id = _req_int(latest_run, "id", "workflow_run")
    run_url = _req_str(latest_run, "html_url", "workflow_run")
    jobs = client.list_run_jobs(run_id)
    if not jobs:
        return CommitGateStatus(
            sha=sha,
            state="pending",
            reason=f"publish.yml run {run_id} has no jobs yet",
            run_id=run_id,
            run_url=run_url,
        )

    by_name: dict[str, JsonObject] = {}
    for job in jobs:
        name = _req_str(job, "name", "job")
        prev = by_name.get(name)
        if prev is None or _req_int(job, "id", "job") > _req_int(prev, "id", "job"):
            by_name[name] = job

    detect_job = by_name.get(DETECT_CHANGES_JOB)
    if detect_job is None:
        return CommitGateStatus(
            sha=sha,
            state="pending",
            reason=f"Job '{DETECT_CHANGES_JOB}' missing in run {run_id}",
            run_id=run_id,
            run_url=run_url,
        )
    detect_status = _req_str(detect_job, "status", DETECT_CHANGES_JOB)
    detect_conclusion = detect_job.get("conclusion")
    if detect_status != "completed":
        return CommitGateStatus(
            sha=sha,
            state="pending",
            reason=f"Job '{DETECT_CHANGES_JOB}' still {detect_status}",
            run_id=run_id,
            run_url=run_url,
        )
    if detect_conclusion != "success":
        return CommitGateStatus(
            sha=sha,
            state="failed",
            reason=f"Job '{DETECT_CHANGES_JOB}' concluded '{detect_conclusion}'",
            run_id=run_id,
            run_url=run_url,
        )

    required_jobs = (*REQUIRED_CORE_BUILD_JOBS, CODE_QUALITY_JOB)
    return _classify_required_jobs(by_name, required_jobs, sha, run_id, run_url)


def _next_base_version(
    latest_stable: ParsedVersion | None,
    latest_rc_by_base: dict[tuple[int, int, int], ParsedVersion],
    requested_base: str | None,
) -> tuple[int, int, int]:
    highest_active_rc_base: tuple[int, int, int] | None = None
    for base in latest_rc_by_base:
        if latest_stable is None or base > latest_stable.base:
            if highest_active_rc_base is None or base > highest_active_rc_base:
                highest_active_rc_base = base

    if requested_base:
        base = parse_base_version(requested_base)
        if latest_stable is not None and base <= latest_stable.base:
            raise ReleaseError(
                "VERSION_DOWNGRADE",
                f"Requested base_version {base} must be strictly greater than "
                f"latest stable {latest_stable.tag}",
            )
        if highest_active_rc_base is not None and base < highest_active_rc_base:
            raise ReleaseError(
                "VERSION_DOWNGRADE",
                f"Requested base_version {base} is lower than active RC base "
                f"{highest_active_rc_base}",
            )
        return base

    if highest_active_rc_base is not None:
        return highest_active_rc_base
    if latest_stable is not None:
        return (latest_stable.major, latest_stable.minor, latest_stable.patch + 1)
    return (0, 1, 0)


def _next_rc_tag(
    base: tuple[int, int, int],
    known_versions: dict[str, ParsedVersion],
    latest_rc_by_base: dict[tuple[int, int, int], ParsedVersion],
) -> str:
    if f"v{base[0]}.{base[1]}.{base[2]}" in known_versions:
        raise ReleaseError(
            "STABLE_ALREADY_EXISTS",
            f"Stable release v{base[0]}.{base[1]}.{base[2]} already exists",
        )
    prev_rc = latest_rc_by_base.get(base)
    next_num = 1 if prev_rc is None or prev_rc.rc is None else prev_rc.rc + 1
    candidate = f"v{base[0]}.{base[1]}.{base[2]}rc{next_num}"
    while candidate in known_versions:
        next_num += 1
        candidate = f"v{base[0]}.{base[1]}.{base[2]}rc{next_num}"
    return candidate


def _plan_manual_target_rc(
    client: GitHubClient,
    *,
    manual_sha: str,
    dev_ref: str,
    dev_head: str,
    rc_tag: str,
    target_base: tuple[int, int, int],
    latest_stable_tag: str,
    git_tags: dict[str, str],
    floor_tags: list[str],
    released_shas: set[str],
    cwd: Path | None,
) -> RCPlan:
    resolved_sha = run_git(["rev-parse", f"{manual_sha}^{{commit}}"], cwd=cwd)
    if not git_is_ancestor(resolved_sha, dev_head, cwd=cwd):
        raise ReleaseError(
            "TARGET_NOT_ON_DEV",
            f"target_sha {resolved_sha} is not an ancestor of {dev_ref}",
        )
    if resolved_sha in released_shas:
        raise ReleaseError(
            "DUPLICATE_RELEASE_SHA",
            f"target_sha {resolved_sha} already has an RC or Stable release",
        )
    for floor_tag in floor_tags:
        floor_sha = git_tags[floor_tag]
        if not git_is_ancestor(floor_sha, resolved_sha, cwd=cwd):
            raise ReleaseError(
                "COMMIT_REGRESSION",
                f"target_sha {resolved_sha} is not a descendant of {floor_tag} "
                f"({floor_sha})",
            )
    gate = evaluate_publish_run_for_commit(client, resolved_sha)
    if gate.state != "pass":
        raise ReleaseError(
            "TARGET_CI_NOT_GREEN",
            f"Requested target_sha {resolved_sha} is not eligible "
            f"({gate.state}): {gate.reason}",
        )
    head_reason = ""
    if resolved_sha != dev_head:
        head_gate = evaluate_publish_run_for_commit(client, dev_head)
        head_reason = (
            f"Manual target_sha selected; dev HEAD {dev_head[:12]} status: "
            f"{head_gate.state} ({head_gate.reason})"
        )
    summary = (
        f"### RC Plan (`{rc_tag}`)",
        "- **Decision:** READY (`should_release=true`)",
        f"- **Target SHA:** `{resolved_sha}`",
        f"- **dev HEAD:** `{dev_head}`",
        f"- **Latest Stable:** `{latest_stable_tag}`",
        f"- **Gate:** {gate.reason} ({gate.run_url})",
        *((f"- **Warning (HEAD skipped):** {head_reason}",) if head_reason else ()),
    )
    return RCPlan(
        should_release=True,
        rc_tag=rc_tag,
        base_version=f"{target_base[0]}.{target_base[1]}.{target_base[2]}",
        target_sha=resolved_sha,
        dev_head=dev_head,
        head_skipped_reason=head_reason,
        latest_stable_tag=latest_stable_tag,
        summary_lines=summary,
    )


def plan_rc(
    client: GitHubClient,
    *,
    dev_ref: str = "origin/dev",
    requested_base_version: str = "",
    requested_target_sha: str = "",
    cwd: Path | None = None,
) -> RCPlan:
    """Plan the next RC release on dev according to RC-02..RC-05."""
    dev_head = run_git(["rev-parse", dev_ref], cwd=cwd)
    git_tags = git_tag_to_commit_map(cwd=cwd)
    gh_releases = client.list_releases()
    known_versions, latest_stable, latest_rc_by_base, released_shas = (
        collect_known_releases(git_tags, gh_releases)
    )

    latest_stable_tag = latest_stable.tag if latest_stable is not None else "none"
    target_base = _next_base_version(
        latest_stable,
        latest_rc_by_base,
        requested_base_version.strip() or None,
    )
    rc_tag = _next_rc_tag(target_base, known_versions, latest_rc_by_base)

    # Only use tags that are ancestors of dev_head as commit-regression floors
    # so hotfix tags on release-** branches never halt RC cuts on dev.
    floor_tags: list[str] = []
    if (
        latest_stable is not None
        and latest_stable.tag in git_tags
        and git_is_ancestor(git_tags[latest_stable.tag], dev_head, cwd=cwd)
    ):
        floor_tags.append(latest_stable.tag)

    highest_active_rc: ParsedVersion | None = None
    for base, ver in latest_rc_by_base.items():
        if latest_stable is None or base > latest_stable.base:
            if (
                highest_active_rc is None
                or ver.sort_key() > highest_active_rc.sort_key()
            ):
                highest_active_rc = ver
    if (
        highest_active_rc is not None
        and highest_active_rc.tag in git_tags
        and git_is_ancestor(git_tags[highest_active_rc.tag], dev_head, cwd=cwd)
    ):
        floor_tags.append(highest_active_rc.tag)

    # Fall back to newest known tag on dev_head if latest stable/RC lived on
    # a side release-** branch.
    stop_sha: str | None = None
    if floor_tags:
        stop_sha = git_tags[floor_tags[-1]]
    else:
        ancestor_vers = [
            ver
            for tag, ver in known_versions.items()
            if tag in git_tags and git_is_ancestor(git_tags[tag], dev_head, cwd=cwd)
        ]
        if ancestor_vers:
            newest_anc = max(ancestor_vers, key=lambda v: v.sort_key())
            floor_tags.append(newest_anc.tag)
            stop_sha = git_tags[newest_anc.tag]

    manual_sha = requested_target_sha.strip()
    if manual_sha:
        return _plan_manual_target_rc(
            client,
            manual_sha=manual_sha,
            dev_ref=dev_ref,
            dev_head=dev_head,
            rc_tag=rc_tag,
            target_base=target_base,
            latest_stable_tag=latest_stable_tag,
            git_tags=git_tags,
            floor_tags=floor_tags,
            released_shas=released_shas,
            cwd=cwd,
        )

    candidates = git_first_parent_commits(dev_head, stop_sha, cwd=cwd)
    truncated_scan = len(candidates) > MAX_CANDIDATE_COMMITS
    if truncated_scan:
        candidates = candidates[:MAX_CANDIDATE_COMMITS]
    base_str = f"{target_base[0]}.{target_base[1]}.{target_base[2]}"
    if not candidates:
        return RCPlan(
            should_release=False,
            rc_tag="",
            base_version=base_str,
            target_sha="",
            dev_head=dev_head,
            head_skipped_reason="",
            latest_stable_tag=latest_stable_tag,
            summary_lines=(
                "### RC Plan (No-op)",
                "- **Decision:** SKIP (`should_release=false`)",
                f"- **Reason:** No new commits on dev since "
                f"`{stop_sha or latest_stable_tag}`",
                f"- **dev HEAD:** `{dev_head}`",
            ),
        )

    evaluated: list[CommitGateStatus] = []
    chosen: CommitGateStatus | None = None
    for sha in candidates:
        if sha in released_shas:
            continue
        if any(not git_is_ancestor(git_tags[tag], sha, cwd=cwd) for tag in floor_tags):
            continue
        gate = evaluate_publish_run_for_commit(client, sha)
        evaluated.append(gate)
        if gate.state == "pass":
            chosen = gate
            break

    if chosen is None:
        if not truncated_scan and (
            not evaluated or all(item.state == "skipped" for item in evaluated)
        ):
            reason = (
                "All new commits since last release were validly skipped by "
                "`Detect changes` path filter"
                if evaluated
                else "All candidate commits already have an RC/Stable release"
            )
            return RCPlan(
                should_release=False,
                rc_tag="",
                base_version=base_str,
                target_sha="",
                dev_head=dev_head,
                head_skipped_reason="",
                latest_stable_tag=latest_stable_tag,
                summary_lines=(
                    "### RC Plan (No-op)",
                    "- **Decision:** SKIP (`should_release=false`)",
                    f"- **Reason:** {reason}",
                    f"- **dev HEAD:** `{dev_head}`",
                ),
            )
        report = "; ".join(
            f"{item.sha[:12]}={item.state} ({item.reason})" for item in evaluated[:5]
        )
        suffix = (
            f" (scan capped at {MAX_CANDIDATE_COMMITS} commits)"
            if truncated_scan
            else ""
        )
        raise ReleaseError(
            "NO_ELIGIBLE_COMMIT",
            f"No eligible green commit found on dev{suffix}: {report}",
        )

    head_reason = ""
    if chosen.sha != dev_head:
        head_eval = next((e for e in evaluated if e.sha == dev_head), None)
        head_reason = (
            f"dev HEAD {dev_head[:12]} skipped ({head_eval.state}: {head_eval.reason})"
            if head_eval is not None
            else f"dev HEAD {dev_head[:12]} was not eligible"
        )

    return RCPlan(
        should_release=True,
        rc_tag=rc_tag,
        base_version=base_str,
        target_sha=chosen.sha,
        dev_head=dev_head,
        head_skipped_reason=head_reason,
        latest_stable_tag=latest_stable_tag,
        summary_lines=(
            f"### RC Plan (`{rc_tag}`)",
            "- **Decision:** READY (`should_release=true`)",
            f"- **Target SHA:** `{chosen.sha}`",
            f"- **dev HEAD:** `{dev_head}`",
            f"- **Latest Stable:** `{latest_stable_tag}`",
            f"- **Gate:** {chosen.reason} ({chosen.run_url})",
            *((f"- **Warning (HEAD skipped):** {head_reason}",) if head_reason else ()),
        ),
    )


def verify_pypi_rc_package(package: str, version: str) -> None:
    """Verify a single RC package exists and is not yanked on PyPI (no GitHub token)."""
    url = f"{PYPI_API_BASE}/{quote(package, safe='')}/{quote(version, safe='')}/json"
    status, data = _http_json(url, method="GET", token=None, allow_404=True)
    if status == 404 or data is None:
        raise ReleaseError(
            "PYPI_PACKAGE_MISSING",
            f"Package '{package}' version '{version}' not found on PyPI (HTTP 404)",
        )
    obj = _as_dict(data, f"pypi:{package}:{version}")
    info = _as_dict(obj.get("info"), f"pypi:{package}:{version}.info")
    if _req_str(info, "version", f"pypi:{package}:{version}.info") != version:
        raise ReleaseError(
            "PYPI_VERSION_MISMATCH",
            f"PyPI returned mismatched version for {package}",
        )
    if info.get("yanked") is True:
        raise ReleaseError(
            "PYPI_PACKAGE_YANKED",
            f"PyPI package '{package}=={version}' is yanked",
        )
    urls = _as_list(obj.get("urls"), f"pypi:{package}:{version}.urls")
    if not urls:
        raise ReleaseError(
            "PYPI_NO_FILES",
            f"PyPI package '{package}=={version}' has no distribution files",
        )
    active_wheels = 0
    for entry in urls:
        file_obj = _as_dict(entry, f"pypi:{package}:{version}.urls[]")
        filename = _req_str(file_obj, "filename", f"pypi:{package}:{version}.urls[]")
        yanked = _req_bool(file_obj, "yanked", f"pypi:{package}:{version}.urls[]")
        if not yanked and filename.lower().endswith(".whl"):
            active_wheels += 1
    if active_wheels == 0:
        raise ReleaseError(
            "PYPI_NO_ACTIVE_WHEELS",
            f"No non-yanked wheel files found for '{package}=={version}' on PyPI",
        )


def verify_rc_artifacts(
    client: GitHubClient,
    prerelease: JsonObject,
    rc_version: ParsedVersion,
) -> None:
    """Verify all 5 core RC wheel packages on both GitHub Release assets and PyPI."""
    release_id = prerelease.get("id")
    if isinstance(release_id, int) and not isinstance(release_id, bool):
        assets_objs = client.list_release_assets(release_id)
    else:
        raw_assets = _as_list(prerelease.get("assets"), "prerelease.assets")
        assets_objs = [_as_dict(asset, "prerelease.assets[]") for asset in raw_assets]

    valid_wheel_names: list[str] = []
    for a_obj in assets_objs:
        name = _req_str(a_obj, "name", "prerelease.assets[]")
        size = _req_int(a_obj, "size", "prerelease.assets[]")
        if size > 0 and name.lower().endswith(".whl"):
            valid_wheel_names.append(name.lower())

    ver = rc_version.pypi_version.lower()
    missing_assets: list[str] = []
    for pkg in CORE_PACKAGES:
        prefixes = CORE_ASSET_PREFIXES[pkg]
        if not any(
            any(asset_name.startswith(f"{prefix}{ver}-") for prefix in prefixes)
            for asset_name in valid_wheel_names
        ):
            missing_assets.append(pkg)

    if missing_assets:
        raise ReleaseError(
            "MISSING_GITHUB_ASSETS",
            "Missing non-empty GitHub Pre-release wheel assets for: "
            + ", ".join(missing_assets),
        )

    for pkg in CORE_PACKAGES:
        verify_pypi_rc_package(pkg, rc_version.pypi_version)


def validate_promote(
    client: GitHubClient,
    *,
    rc_tag: str,
    dev_ref: str = "origin/dev",
    cwd: Path | None = None,
) -> PromotePlan:
    """Validate rc_tag against Pre-release, Git tag, dev, and 5 core packages."""
    cleaned_rc = rc_tag.strip()
    rc_ver = parse_version_tag(cleaned_rc)
    if rc_ver is None or rc_ver.rc is None:
        raise ReleaseError(
            "INVALID_RC_TAG",
            f"Invalid rc_tag '{cleaned_rc}' (expected vX.Y.ZrcN)",
        )

    prerelease = client.get_release_by_tag(cleaned_rc)
    if prerelease is None:
        raise ReleaseError(
            "PRERELEASE_NOT_FOUND",
            f"GitHub Pre-release for tag '{cleaned_rc}' not found",
        )
    if _req_bool(prerelease, "draft", "prerelease"):
        raise ReleaseError("PRERELEASE_IS_DRAFT", f"Release '{cleaned_rc}' is a draft")
    if not _req_bool(prerelease, "prerelease", "prerelease"):
        raise ReleaseError(
            "NOT_A_PRERELEASE",
            f"Release '{cleaned_rc}' is not marked as prerelease",
        )
    prerelease_url = _req_str(prerelease, "html_url", "prerelease")

    git_tags = git_tag_to_commit_map(cwd=cwd)
    if cleaned_rc not in git_tags:
        raise ReleaseError(
            "RC_TAG_MISSING",
            f"Git tag '{cleaned_rc}' not found in repository",
        )
    target_sha = git_tags[cleaned_rc]
    rel_commitish = prerelease.get("target_commitish")
    if (
        isinstance(rel_commitish, str)
        and SHA40_RE.match(rel_commitish)
        and rel_commitish != target_sha
    ):
        raise ReleaseError(
            "RC_TAG_SHA_MISMATCH",
            f"Git tag '{cleaned_rc}' ({target_sha}) does not match "
            f"Pre-release target_commitish ({rel_commitish})",
        )

    dev_head = run_git(["rev-parse", dev_ref], cwd=cwd)
    if not git_is_ancestor(target_sha, dev_head, cwd=cwd):
        raise ReleaseError(
            "TARGET_NOT_ON_DEV",
            f"Target SHA {target_sha} is not an ancestor of {dev_ref}",
        )

    stable_ver = ParsedVersion(rc_ver.major, rc_ver.minor, rc_ver.patch, None)
    stable_tag = stable_ver.tag
    gh_releases = client.list_releases()
    known_versions, latest_stable, _, _ = collect_known_releases(git_tags, gh_releases)
    if latest_stable is not None and stable_ver.sort_key() <= latest_stable.sort_key():
        raise ReleaseError(
            "STABLE_VERSION_NOT_HIGHER",
            f"Derived stable tag '{stable_tag}' is not strictly greater than "
            f"current stable '{latest_stable.tag}'",
        )
    if stable_tag in git_tags or stable_tag in known_versions:
        raise ReleaseError(
            "STABLE_ALREADY_EXISTS",
            f"Stable tag or release '{stable_tag}' already exists",
        )
    if client.get_release_by_tag(stable_tag) is not None:
        raise ReleaseError(
            "STABLE_ALREADY_EXISTS",
            f"GitHub Release '{stable_tag}' already exists",
        )

    verify_rc_artifacts(client, prerelease, rc_ver)

    prev_stable_tag = (
        latest_stable.tag
        if latest_stable is not None and latest_stable.tag in git_tags
        else None
    )
    return PromotePlan(
        rc_tag=cleaned_rc,
        stable_tag=stable_tag,
        target_sha=target_sha,
        prerelease_url=prerelease_url,
        previous_stable_tag=prev_stable_tag,
    )


def _write_github_output(values: dict[str, str]) -> None:
    out_path = os.environ.get("GITHUB_OUTPUT", "").strip()
    if not out_path:
        return
    with Path(out_path).open("a", encoding="utf-8") as fh:
        for key, val in values.items():
            if "\n" in val:
                delimiter = "EOF_LMCACHE_AUTO_RELEASE"
                fh.write(f"{key}<<{delimiter}\n{val}\n{delimiter}\n")
            else:
                fh.write(f"{key}={val}\n")


def _write_step_summary(lines: tuple[str, ...] | list[str]) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    content = "\n".join(lines) + "\n"
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as fh:
            fh.write(content)
    else:
        sys.stdout.write(content)


def cmd_authorize_actor(args: argparse.Namespace) -> int:
    token = os.environ.get("GITHUB_TOKEN", "")
    client = GitHubClient(args.repo, token)
    role = client.get_collaborator_role(args.actor)
    if role not in ALLOWED_MAINTAINER_ROLES:
        raise ReleaseError(
            "ACTOR_UNAUTHORIZED",
            f"Actor '{args.actor}' has role '{role}', requires 'admin' or 'maintain'",
        )
    _write_step_summary(
        [
            "### Actor Authorization",
            f"- **Actor:** `{args.actor}`",
            f"- **Verified Role:** `{role}`",
            "- **Decision:** AUTHORIZED",
        ]
    )
    return 0


def cmd_plan_rc(args: argparse.Namespace) -> int:
    token = os.environ.get("GITHUB_TOKEN", "")
    client = GitHubClient(args.repo, token)
    plan = plan_rc(
        client,
        dev_ref=args.dev_ref,
        requested_base_version=args.base_version,
        requested_target_sha=args.target_sha,
    )
    if plan.head_skipped_reason:
        sys.stdout.write(
            f"::warning::Selected RC commit {plan.target_sha} differs from "
            f"dev HEAD {plan.dev_head}: {plan.head_skipped_reason}\n"
        )
    _write_step_summary(plan.summary_lines)
    _write_github_output(
        {
            "should_release": "true" if plan.should_release else "false",
            "rc_tag": plan.rc_tag,
            "base_version": plan.base_version,
            "target_sha": plan.target_sha,
            "dev_head": plan.dev_head,
            "head_skipped_reason": plan.head_skipped_reason,
            "latest_stable_tag": plan.latest_stable_tag,
        }
    )
    return 0


def cmd_publish_rc(args: argparse.Namespace) -> int:
    gh_token = os.environ.get("GITHUB_TOKEN", "")
    release_token = os.environ.get("RELEASE_AUTOMATION_TOKEN", "").strip()
    if not release_token:
        raise ReleaseError(
            "MISSING_RELEASE_TOKEN",
            "RELEASE_AUTOMATION_TOKEN secret is not configured; refusing to push tag",
        )
    bot_client = GitHubClient(args.repo, gh_token)
    release_client = GitHubClient(args.repo, release_token)
    release_client.verify_push_access()

    # TOCTOU re-checks before mutating tags or releases.
    git_tags = git_tag_to_commit_map()
    gh_releases = bot_client.list_releases()
    known_versions, latest_stable, _, released_shas = collect_known_releases(
        git_tags, gh_releases
    )
    target_base = parse_base_version(args.base_version)
    stable_tag = f"v{target_base[0]}.{target_base[1]}.{target_base[2]}"
    if (
        stable_tag in known_versions
        or (latest_stable is not None and target_base <= latest_stable.base)
        or bot_client.get_release_by_tag(stable_tag) is not None
    ):
        raise ReleaseError(
            "STABLE_ALREADY_EXISTS",
            f"Stable release '{stable_tag}' (or higher) already exists; "
            f"refusing to cut '{args.rc_tag}'",
        )
    if (
        args.rc_tag in git_tags
        or args.rc_tag in known_versions
        or bot_client.get_release_by_tag(args.rc_tag) is not None
    ):
        raise ReleaseError(
            "RC_ALREADY_EXISTS",
            f"RC tag or release '{args.rc_tag}' already exists",
        )
    if args.target_sha in released_shas:
        raise ReleaseError(
            "DUPLICATE_RELEASE_SHA",
            f"Target commit '{args.target_sha}' already has a release tag",
        )

    previous_stable_tag = (
        latest_stable.tag
        if latest_stable is not None and latest_stable.tag in git_tags
        else None
    )
    # Generate native GitHub release notes against previous_stable BEFORE
    # pushing the tag so any API error fails closed without an orphan tag.
    generated_notes = release_client.generate_release_notes(
        tag_name=args.rc_tag,
        target_commitish=args.target_sha,
        previous_tag_name=previous_stable_tag,
    )

    # Push tag via GITHUB_TOKEN so GitHub does NOT trigger on: push: tags.
    run_git(["tag", args.rc_tag, args.target_sha])
    run_git(["push", "origin", f"refs/tags/{args.rc_tag}"])

    notes_parts = [
        f"Automated Release Candidate `{args.rc_tag}` from `{args.target_sha}`."
    ]
    if args.head_skipped_reason:
        notes_parts.append(
            f"> **Warning:** Selected commit differs from `dev` HEAD "
            f"(`{args.dev_head}`): {args.head_skipped_reason}"
        )
    if generated_notes.strip():
        notes_parts.append(generated_notes.strip())
    release_obj = release_client.create_release(
        tag=args.rc_tag,
        target_sha=args.target_sha,
        name=args.rc_tag,
        body="\n\n".join(notes_parts),
        prerelease=True,
        make_latest="false",
        generate_release_notes=False,
    )
    prerelease_url = _req_str(release_obj, "html_url", "create_release")

    _write_step_summary(
        [
            f"### RC Published (`{args.rc_tag}`)",
            f"- **Pre-release:** {prerelease_url}",
            f"- **Target SHA:** `{args.target_sha}`",
        ]
    )
    return 0


def cmd_validate_promote(args: argparse.Namespace) -> int:
    token = os.environ.get("GITHUB_TOKEN", "")
    client = GitHubClient(args.repo, token)
    plan = validate_promote(
        client,
        rc_tag=args.rc_tag,
        dev_ref=args.dev_ref,
    )
    _write_step_summary(
        [
            f"### Stable Promotion Validation (`{plan.stable_tag}`)",
            f"- **RC Tag:** `{plan.rc_tag}`",
            f"- **Derived Stable Tag:** `{plan.stable_tag}`",
            f"- **Target SHA:** `{plan.target_sha}`",
            f"- **Pre-release:** {plan.prerelease_url}",
            "- **Core RC Artifacts (5 packages, GitHub + PyPI):** VERIFIED",
        ]
    )
    _write_github_output(
        {
            "rc_tag": plan.rc_tag,
            "stable_tag": plan.stable_tag,
            "target_sha": plan.target_sha,
            "prerelease_url": plan.prerelease_url,
        }
    )
    return 0


def cmd_promote_stable(args: argparse.Namespace) -> int:
    gh_token = os.environ.get("GITHUB_TOKEN", "")
    release_token = os.environ.get("RELEASE_AUTOMATION_TOKEN", "").strip()
    if not release_token:
        raise ReleaseError(
            "MISSING_RELEASE_TOKEN",
            "RELEASE_AUTOMATION_TOKEN secret is not configured; "
            "refusing to create stable tag",
        )
    bot_client = GitHubClient(args.repo, gh_token)
    release_client = GitHubClient(args.repo, release_token)
    release_client.verify_push_access()

    # TOCTOU re-verification under release-stable environment approval.
    plan = validate_promote(
        bot_client,
        rc_tag=args.rc_tag,
        dev_ref=args.dev_ref,
    )
    if plan.stable_tag != args.stable_tag or plan.target_sha != args.target_sha:
        raise ReleaseError(
            "TOCTOU_SHA_MISMATCH",
            f"RC tag '{plan.rc_tag}' target SHA changed between validate "
            f"({args.target_sha}) and approval ({plan.target_sha})",
        )

    # Generate native GitHub release notes against previous_stable BEFORE
    # pushing the tag so any API error fails closed without an orphan tag.
    generated_notes = release_client.generate_release_notes(
        tag_name=plan.stable_tag,
        target_commitish=plan.target_sha,
        previous_tag_name=plan.previous_stable_tag,
    )

    # Push annotated stable tag via GITHUB_TOKEN so on: push: tags is skipped
    # and git describe --tags prefers vX.Y.Z over any lightweight/older RC tag.
    run_git(
        [
            "-c",
            f"user.name={TAG_BOT_NAME}",
            "-c",
            f"user.email={TAG_BOT_EMAIL}",
            "tag",
            "-a",
            plan.stable_tag,
            plan.target_sha,
            "-m",
            f"Release {plan.stable_tag}",
        ]
    )
    run_git(["push", "origin", f"refs/tags/{plan.stable_tag}"])

    body_parts = [
        f"Stable release `{plan.stable_tag}` promoted from RC `{plan.rc_tag}` "
        f"at commit `{plan.target_sha}`."
    ]
    if generated_notes.strip():
        body_parts.append(generated_notes.strip())
    rel = release_client.create_release(
        tag=plan.stable_tag,
        target_sha=plan.target_sha,
        name=plan.stable_tag,
        body="\n\n".join(body_parts),
        prerelease=False,
        make_latest="true",
        generate_release_notes=False,
    )
    release_url = _req_str(rel, "html_url", "create_release")
    _write_github_output(
        {
            "stable_created": "true",
            "stable_release_url": release_url,
        }
    )
    _write_step_summary(
        [
            f"### Stable Release Created (`{plan.stable_tag}`)",
            f"- **Release:** {release_url}",
            f"- **Target SHA:** `{plan.target_sha}`",
            f"- **Promoted From:** `{plan.rc_tag}`",
        ]
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LMCache automated release CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_auth = sub.add_parser("authorize-actor")
    p_auth.add_argument("--repo", required=True)
    p_auth.add_argument("--actor", required=True)
    p_auth.set_defaults(func=cmd_authorize_actor)

    p_plan = sub.add_parser("plan-rc")
    p_plan.add_argument("--repo", required=True)
    p_plan.add_argument("--dev-ref", default="origin/dev")
    p_plan.add_argument("--base-version", default="")
    p_plan.add_argument("--target-sha", default="")
    p_plan.set_defaults(func=cmd_plan_rc)

    p_pub = sub.add_parser("publish-rc")
    p_pub.add_argument("--repo", required=True)
    p_pub.add_argument("--rc-tag", required=True)
    p_pub.add_argument("--base-version", required=True)
    p_pub.add_argument("--target-sha", required=True)
    p_pub.add_argument("--dev-head", required=True)
    p_pub.add_argument("--head-skipped-reason", default="")
    p_pub.set_defaults(func=cmd_publish_rc)

    p_val = sub.add_parser("validate-promote")
    p_val.add_argument("--repo", required=True)
    p_val.add_argument("--rc-tag", required=True)
    p_val.add_argument("--dev-ref", default="origin/dev")
    p_val.set_defaults(func=cmd_validate_promote)

    p_pro = sub.add_parser("promote-stable")
    p_pro.add_argument("--repo", required=True)
    p_pro.add_argument("--rc-tag", required=True)
    p_pro.add_argument("--stable-tag", required=True)
    p_pro.add_argument("--target-sha", required=True)
    p_pro.add_argument("--dev-ref", default="origin/dev")
    p_pro.set_defaults(func=cmd_promote_stable)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ReleaseError as exc:
        sys.stderr.write(f"::error::[{exc.code}] {exc.message}\n")
        _write_step_summary(
            [
                "### Release Automation Failed (Fail-Closed)",
                f"- **Error Code:** `{exc.code}`",
                f"- **Detail:** {exc.message}",
            ]
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
