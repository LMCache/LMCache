# SPDX-License-Identifier: Apache-2.0
"""Unit and workflow-contract tests for automated RC and Stable release."""

# Future
from __future__ import annotations

# Standard
from pathlib import Path
from types import ModuleType
from unittest import mock
import importlib.util
import re
import sys

# Third Party
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / ".github" / "scripts" / "auto_release.py"
RC_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "auto_release_rc.yml"
PROMOTE_WORKFLOW_PATH = (
    REPO_ROOT / ".github" / "workflows" / "promote_stable_release.yml"
)
DOC_PATH = REPO_ROOT / ".github" / "RELEASE_AUTOMATION.md"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40
SHA_D = "d" * 40


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("auto_release", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {SCRIPT_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["auto_release"] = mod
    spec.loader.exec_module(mod)
    return mod


ar = _load_module()


def _green_jobs() -> list[dict[str, object]]:
    jobs: list[dict[str, object]] = [
        {
            "id": 1,
            "name": ar.DETECT_CHANGES_JOB,
            "status": "completed",
            "conclusion": "success",
        },
        {
            "id": 2,
            "name": ar.CODE_QUALITY_JOB,
            "status": "completed",
            "conclusion": "success",
        },
    ]
    for idx, name in enumerate(ar.REQUIRED_CORE_BUILD_JOBS, start=10):
        jobs.append(
            {
                "id": idx,
                "name": name,
                "status": "completed",
                "conclusion": "success",
            }
        )
    # Optional failing test & hardware jobs must NOT block RC selection (RC-02).
    jobs.extend(
        [
            {
                "id": 90,
                "name": "Run tests / test: 3.12 on ubuntu-24.04",
                "status": "completed",
                "conclusion": "failure",
            },
            {
                "id": 91,
                "name": "Build ROCm / Build ROCm wheel",
                "status": "completed",
                "conclusion": "failure",
            },
            {
                "id": 92,
                "name": "Build MUSA / Build MUSA wheel",
                "status": "completed",
                "conclusion": "failure",
            },
        ]
    )
    return jobs


def _skipped_jobs() -> list[dict[str, object]]:
    jobs: list[dict[str, object]] = [
        {
            "id": 1,
            "name": ar.DETECT_CHANGES_JOB,
            "status": "completed",
            "conclusion": "success",
        }
    ]
    for idx, parent in enumerate(
        (
            "Build main",
            "Build CPU",
            "Build CLI",
            "Build client",
            "Build raw-block Rust module",
            "Build NIXL connector",
            "Run code quality checks",
        ),
        start=10,
    ):
        jobs.append(
            {
                "id": idx,
                "name": parent,
                "status": "completed",
                "conclusion": "skipped",
            }
        )
    return jobs


def _all_core_assets(version: str) -> list[dict[str, object]]:
    return [
        {"name": f"lmcache-{version}-cp312-manylinux.whl", "size": 1024},
        {"name": f"lmcache_cli-{version}-py3-none-any.whl", "size": 512},
        {"name": f"lmcache_client-{version}-cp312-manylinux.whl", "size": 1024},
        {
            "name": f"lmcache_rust_raw_block_io-{version}-cp312-manylinux.whl",
            "size": 1024,
        },
        {"name": f"lmcache_nixl-{version}-cp312-manylinux.whl", "size": 1024},
    ]


class _FakeGitHubClient:
    def __init__(
        self,
        *,
        releases: list[dict[str, object]] | None = None,
        runs_by_sha: dict[str, list[dict[str, object]]] | None = None,
        jobs_by_run: dict[int, list[dict[str, object]]] | None = None,
        role_by_actor: dict[str, str] | None = None,
    ) -> None:
        self.repo = "LMCache/LMCache"
        self._releases = releases or []
        self._runs_by_sha = runs_by_sha or {}
        self._jobs_by_run = jobs_by_run or {}
        self._role_by_actor = role_by_actor or {}
        self.generated_notes_calls: list[dict[str, str | None]] = []
        self.created_releases: list[dict[str, object]] = []

    def get_collaborator_role(self, actor: str) -> str:
        if actor not in self._role_by_actor:
            raise ar.ReleaseError("HTTP_403", "Forbidden")
        return self._role_by_actor[actor]

    def list_releases(self) -> list[dict[str, object]]:
        return list(self._releases)

    def get_release_by_tag(self, tag: str) -> dict[str, object] | None:
        for rel in self._releases:
            if rel.get("tag_name") == tag:
                return rel
        return None

    def list_workflow_runs(
        self,
        workflow_file: str,
        *,
        event: str,
        branch: str | None = None,
        head_sha: str | None = None,
        per_page: int = 30,
    ) -> list[dict[str, object]]:
        if head_sha is None:
            return []
        return [
            r for r in self._runs_by_sha.get(head_sha, []) if r.get("event") == event
        ]

    def list_run_jobs(self, run_id: int) -> list[dict[str, object]]:
        return list(self._jobs_by_run.get(run_id, []))

    def list_release_assets(self, release_id: int) -> list[dict[str, object]]:
        for rel in self._releases:
            if rel.get("id") == release_id:
                assets = rel.get("assets")
                if isinstance(assets, list):
                    return list(assets)
        return []

    def verify_push_access(self) -> None:
        return None

    def generate_release_notes(
        self,
        *,
        tag_name: str,
        target_commitish: str,
        previous_tag_name: str | None = None,
    ) -> str:
        self.generated_notes_calls.append(
            {
                "tag_name": tag_name,
                "target_commitish": target_commitish,
                "previous_tag_name": previous_tag_name,
            }
        )
        return f"## What's Changed\n* Example PR since {previous_tag_name or 'init'}"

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
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "html_url": f"https://github.com/LMCache/LMCache/releases/tag/{tag}",
            "tag_name": tag,
            "target_commitish": target_sha,
            "body": body,
            "prerelease": prerelease,
            "make_latest": make_latest,
            "generate_release_notes": generate_release_notes,
        }
        self.created_releases.append(payload)
        return payload


def test_parse_version_and_pep440_ordering() -> None:
    rc1 = ar.parse_version_tag("v0.5.10rc1")
    rc2 = ar.parse_version_tag("v0.5.10rc2")
    rc10 = ar.parse_version_tag("v0.5.10rc10")
    stable = ar.parse_version_tag("v0.5.10")
    next_minor_rc1 = ar.parse_version_tag("v0.6.0rc1")
    assert (
        rc1 is not None
        and rc2 is not None
        and rc10 is not None
        and stable is not None
        and next_minor_rc1 is not None
    )
    assert (
        rc1.sort_key()
        < rc2.sort_key()
        < rc10.sort_key()
        < stable.sort_key()
        < next_minor_rc1.sort_key()
    )
    assert ar.parse_version_tag("v0.5.10rc0") is None
    assert ar.parse_version_tag("operator-v0.1.0") is None


def test_rc_plan_auto_increments_patch_rc_number_and_resets_after_new_stable() -> None:
    def _green_client(
        releases: list[dict[str, object]],
        sha: str,
    ) -> _FakeGitHubClient:
        return _FakeGitHubClient(
            releases=releases,
            runs_by_sha={
                sha: [
                    {
                        "id": 250,
                        "run_number": 25,
                        "run_attempt": 1,
                        "head_sha": sha,
                        "event": "push",
                        "head_branch": "dev",
                        "html_url": "https://example.invalid/runs/250",
                    }
                ]
            },
            jobs_by_run={250: _green_jobs()},
        )

    # 1. No prior tags/releases -> first RC is v0.1.0rc1.
    with (
        mock.patch.object(ar, "run_git", return_value=SHA_A),
        mock.patch.object(ar, "git_tag_to_commit_map", return_value={}),
        mock.patch.object(ar, "git_first_parent_commits", return_value=[SHA_A]),
        mock.patch.object(ar, "git_is_ancestor", return_value=True),
    ):
        plan_initial = ar.plan_rc(_green_client([], SHA_A))
    assert plan_initial.should_release is True
    assert plan_initial.rc_tag == "v0.1.0rc1"
    assert plan_initial.base_version == "0.1.0"

    # 2. After promoting v0.5.10 (with v0.5.10rc1..rc2 still present) -> v0.5.11rc1.
    releases_after_stable: list[dict[str, object]] = [
        {"tag_name": "v0.5.10rc1", "draft": False, "prerelease": True},
        {"tag_name": "v0.5.10rc2", "draft": False, "prerelease": True},
        {"tag_name": "v0.5.10", "draft": False, "prerelease": False},
    ]
    with (
        mock.patch.object(ar, "run_git", return_value=SHA_C),
        mock.patch.object(
            ar,
            "git_tag_to_commit_map",
            return_value={
                "v0.5.10rc1": SHA_A,
                "v0.5.10rc2": SHA_B,
                "v0.5.10": SHA_B,
            },
        ),
        mock.patch.object(ar, "git_first_parent_commits", return_value=[SHA_C]),
        mock.patch.object(ar, "git_is_ancestor", return_value=True),
    ):
        plan_reset = ar.plan_rc(_green_client(releases_after_stable, SHA_C))
    assert plan_reset.should_release is True
    assert plan_reset.rc_tag == "v0.5.11rc1"
    assert plan_reset.base_version == "0.5.11"

    # 3. Multi-digit patch & RC (v0.5.10 stable + v0.5.11rc9 + draft rc99)
    # -> v0.5.11rc10.
    releases_rc9: list[dict[str, object]] = [
        {"tag_name": "v0.5.10", "draft": False, "prerelease": False},
        {"tag_name": "v0.5.11rc9", "draft": False, "prerelease": True},
        {"tag_name": "v0.5.11rc99", "draft": True, "prerelease": True},
    ]
    with (
        mock.patch.object(ar, "run_git", return_value=SHA_C),
        mock.patch.object(
            ar,
            "git_tag_to_commit_map",
            return_value={"v0.5.10": SHA_A, "v0.5.11rc9": SHA_B},
        ),
        mock.patch.object(ar, "git_first_parent_commits", return_value=[SHA_C]),
        mock.patch.object(ar, "git_is_ancestor", return_value=True),
    ):
        plan_rc10 = ar.plan_rc(_green_client(releases_rc9, SHA_C))
    assert plan_rc10.should_release is True
    assert plan_rc10.rc_tag == "v0.5.11rc10"

    # 4. Merged git tag (rc1) + GitHub Release only (rc2) -> next RC is rc3.
    releases_merged: list[dict[str, object]] = [
        {"tag_name": "v0.5.9", "draft": False, "prerelease": False},
        {"tag_name": "v0.5.10rc2", "draft": False, "prerelease": True},
    ]
    with (
        mock.patch.object(ar, "run_git", return_value=SHA_C),
        mock.patch.object(
            ar,
            "git_tag_to_commit_map",
            return_value={"v0.5.9": SHA_A, "v0.5.10rc1": SHA_B},
        ),
        mock.patch.object(ar, "git_first_parent_commits", return_value=[SHA_C]),
        mock.patch.object(ar, "git_is_ancestor", return_value=True),
    ):
        plan_rc3 = ar.plan_rc(_green_client(releases_merged, SHA_C))
    assert plan_rc3.should_release is True
    assert plan_rc3.rc_tag == "v0.5.10rc3"


def test_rc_plan_manual_minor_and_major_version_bump_and_continuation() -> None:
    def _green_client(
        releases: list[dict[str, object]],
        sha: str,
    ) -> _FakeGitHubClient:
        return _FakeGitHubClient(
            releases=releases,
            runs_by_sha={
                sha: [
                    {
                        "id": 260,
                        "run_number": 26,
                        "run_attempt": 1,
                        "head_sha": sha,
                        "event": "push",
                        "head_branch": "dev",
                        "html_url": "https://example.invalid/runs/260",
                    }
                ]
            },
            jobs_by_run={260: _green_jobs()},
        )

    # 1. Manual minor bump from v0.5.10 -> v0.6.0rc1 (accepts optional leading 'v').
    with (
        mock.patch.object(ar, "run_git", return_value=SHA_B),
        mock.patch.object(ar, "git_tag_to_commit_map", return_value={"v0.5.10": SHA_A}),
        mock.patch.object(ar, "git_first_parent_commits", return_value=[SHA_B]),
        mock.patch.object(ar, "git_is_ancestor", return_value=True),
    ):
        plan_minor = ar.plan_rc(
            _green_client(
                [{"tag_name": "v0.5.10", "draft": False, "prerelease": False}], SHA_B
            ),
            requested_base_version="v0.6.0",
        )
    assert plan_minor.should_release is True
    assert plan_minor.rc_tag == "v0.6.0rc1"
    assert plan_minor.base_version == "0.6.0"

    # 2. Next automatic RC after v0.6.0rc1 continues on 0.6.0 -> v0.6.0rc2.
    with (
        mock.patch.object(ar, "run_git", return_value=SHA_C),
        mock.patch.object(
            ar,
            "git_tag_to_commit_map",
            return_value={"v0.5.10": SHA_A, "v0.6.0rc1": SHA_B},
        ),
        mock.patch.object(ar, "git_first_parent_commits", return_value=[SHA_C]),
        mock.patch.object(ar, "git_is_ancestor", return_value=True),
    ):
        plan_cont = ar.plan_rc(
            _green_client(
                [
                    {"tag_name": "v0.5.10", "draft": False, "prerelease": False},
                    {"tag_name": "v0.6.0rc1", "draft": False, "prerelease": True},
                ],
                SHA_C,
            )
        )
    assert plan_cont.should_release is True
    assert plan_cont.rc_tag == "v0.6.0rc2"

    # 3. Manual major bump from active v0.6.0rc1 -> v1.0.0rc1 on newer commit.
    with (
        mock.patch.object(ar, "run_git", return_value=SHA_C),
        mock.patch.object(
            ar,
            "git_tag_to_commit_map",
            return_value={"v0.5.10": SHA_A, "v0.6.0rc1": SHA_B},
        ),
        mock.patch.object(ar, "git_first_parent_commits", return_value=[SHA_C]),
        mock.patch.object(ar, "git_is_ancestor", return_value=True),
    ):
        plan_major = ar.plan_rc(
            _green_client(
                [
                    {"tag_name": "v0.5.10", "draft": False, "prerelease": False},
                    {"tag_name": "v0.6.0rc1", "draft": False, "prerelease": True},
                ],
                SHA_C,
            ),
            requested_base_version="1.0.0",
        )
    assert plan_major.should_release is True
    assert plan_major.rc_tag == "v1.0.0rc1"
    assert plan_major.base_version == "1.0.0"


def test_rc_plan_rejects_invalid_and_existing_stable_base_version() -> None:
    client = _FakeGitHubClient(
        releases=[{"tag_name": "v0.5.10", "draft": False, "prerelease": False}],
    )
    for bad_ver in ("0.6", "0.6.0rc1", "not-a-version"):
        with (
            mock.patch.object(ar, "run_git", return_value=SHA_B),
            mock.patch.object(
                ar, "git_tag_to_commit_map", return_value={"v0.5.10": SHA_A}
            ),
        ):
            with pytest.raises(ar.ReleaseError) as exc_info:
                ar.plan_rc(client, requested_base_version=bad_ver)
            assert exc_info.value.code == "INVALID_BASE_VERSION"

    for old_ver in ("0.5.10", "0.5.9"):
        with (
            mock.patch.object(ar, "run_git", return_value=SHA_B),
            mock.patch.object(
                ar, "git_tag_to_commit_map", return_value={"v0.5.10": SHA_A}
            ),
        ):
            with pytest.raises(ar.ReleaseError) as exc_info2:
                ar.plan_rc(client, requested_base_version=old_ver)
            assert exc_info2.value.code == "VERSION_DOWNGRADE"


def test_rc_plan_walks_back_over_skipped_head_and_ignores_test_and_rocm_failures() -> (
    None
):
    client = _FakeGitHubClient(
        releases=[{"tag_name": "v0.5.9", "draft": False, "prerelease": False}],
        runs_by_sha={
            SHA_C: [
                {
                    "id": 200,
                    "run_number": 20,
                    "run_attempt": 1,
                    "head_sha": SHA_C,
                    "event": "push",
                    "head_branch": "dev",
                    "html_url": "https://example.invalid/runs/200",
                }
            ],
            SHA_B: [
                {
                    "id": 199,
                    "run_number": 19,
                    "run_attempt": 1,
                    "head_sha": SHA_B,
                    "event": "push",
                    "head_branch": "dev",
                    "html_url": "https://example.invalid/runs/199",
                }
            ],
        },
        jobs_by_run={
            200: _skipped_jobs(),
            199: _green_jobs(),
        },
    )

    with (
        mock.patch.object(ar, "run_git", return_value=SHA_C),
        mock.patch.object(ar, "git_tag_to_commit_map", return_value={"v0.5.9": SHA_A}),
        mock.patch.object(ar, "git_first_parent_commits", return_value=[SHA_C, SHA_B]),
        mock.patch.object(ar, "git_is_ancestor", return_value=True),
    ):
        plan = ar.plan_rc(client)

    assert plan.should_release is True
    assert plan.rc_tag == "v0.5.10rc1"
    assert plan.target_sha == SHA_B
    assert plan.dev_head == SHA_C
    assert "skipped" in plan.head_skipped_reason.lower()


def test_rc_plan_noop_when_all_new_commits_skipped_by_detect_changes() -> None:
    client = _FakeGitHubClient(
        releases=[{"tag_name": "v0.5.9", "draft": False, "prerelease": False}],
        runs_by_sha={
            SHA_B: [
                {
                    "id": 300,
                    "run_number": 30,
                    "run_attempt": 1,
                    "head_sha": SHA_B,
                    "event": "push",
                    "head_branch": "dev",
                    "html_url": "https://example.invalid/runs/300",
                }
            ]
        },
        jobs_by_run={300: _skipped_jobs()},
    )
    with (
        mock.patch.object(ar, "run_git", return_value=SHA_B),
        mock.patch.object(ar, "git_tag_to_commit_map", return_value={"v0.5.9": SHA_A}),
        mock.patch.object(ar, "git_first_parent_commits", return_value=[SHA_B]),
        mock.patch.object(ar, "git_is_ancestor", return_value=True),
    ):
        plan = ar.plan_rc(client)

    assert plan.should_release is False
    assert plan.rc_tag == ""


def test_rc_plan_fails_closed_when_manual_target_sha_is_skipped_or_duplicate() -> None:
    client = _FakeGitHubClient(
        releases=[{"tag_name": "v0.5.9", "draft": False, "prerelease": False}],
        runs_by_sha={
            SHA_B: [
                {
                    "id": 301,
                    "run_number": 31,
                    "run_attempt": 1,
                    "head_sha": SHA_B,
                    "event": "push",
                    "head_branch": "dev",
                    "html_url": "https://example.invalid/runs/301",
                }
            ]
        },
        jobs_by_run={301: _skipped_jobs()},
    )
    with (
        mock.patch.object(ar, "run_git", side_effect=[SHA_B, SHA_B]),
        mock.patch.object(ar, "git_tag_to_commit_map", return_value={"v0.5.9": SHA_A}),
        mock.patch.object(ar, "git_is_ancestor", return_value=True),
    ):
        with pytest.raises(ar.ReleaseError) as exc_info:
            ar.plan_rc(client, requested_target_sha=SHA_B)
        assert exc_info.value.code == "TARGET_CI_NOT_GREEN"

    with (
        mock.patch.object(ar, "run_git", side_effect=[SHA_B, SHA_A]),
        mock.patch.object(ar, "git_tag_to_commit_map", return_value={"v0.5.9": SHA_A}),
        mock.patch.object(ar, "git_is_ancestor", return_value=True),
    ):
        with pytest.raises(ar.ReleaseError) as exc_info2:
            ar.plan_rc(client, requested_target_sha=SHA_A)
        assert exc_info2.value.code == "DUPLICATE_RELEASE_SHA"


def test_rc_plan_blocks_version_downgrade() -> None:
    client = _FakeGitHubClient(
        releases=[
            {"tag_name": "v0.5.9", "draft": False, "prerelease": False},
            {"tag_name": "v0.6.0rc1", "draft": False, "prerelease": True},
        ],
    )
    with (
        mock.patch.object(ar, "run_git", return_value=SHA_C),
        mock.patch.object(
            ar,
            "git_tag_to_commit_map",
            return_value={"v0.5.9": SHA_A, "v0.6.0rc1": SHA_B},
        ),
    ):
        with pytest.raises(ar.ReleaseError) as exc_info:
            ar.plan_rc(client, requested_base_version="0.5.10")
        assert exc_info.value.code == "VERSION_DOWNGRADE"


def test_rc_plan_blocks_commit_regression_across_manual_base_bump() -> None:
    client = _FakeGitHubClient(
        releases=[
            {"tag_name": "v0.5.9", "draft": False, "prerelease": False},
            {"tag_name": "v0.5.10rc1", "draft": False, "prerelease": True},
        ],
    )

    def _is_ancestor(ancestor: str, descendant: str, *, cwd: object = None) -> bool:
        order = {SHA_A: 0, SHA_B: 1, SHA_C: 2, SHA_D: 3}
        return order[ancestor] <= order[descendant]

    with (
        mock.patch.object(ar, "run_git", side_effect=[SHA_D, SHA_B]),
        mock.patch.object(
            ar,
            "git_tag_to_commit_map",
            return_value={"v0.5.9": SHA_A, "v0.5.10rc1": SHA_C},
        ),
        mock.patch.object(ar, "git_is_ancestor", side_effect=_is_ancestor),
    ):
        with pytest.raises(ar.ReleaseError) as exc_info:
            ar.plan_rc(
                client,
                requested_base_version="0.6.0",
                requested_target_sha=SHA_B,
            )
        assert exc_info.value.code == "COMMIT_REGRESSION"


def test_validate_promote_older_rc_and_no_github_token_sent_to_pypi() -> None:
    client = _FakeGitHubClient(
        releases=[
            {"tag_name": "v0.5.9", "draft": False, "prerelease": False},
            {
                "tag_name": "v0.5.10rc1",
                "draft": False,
                "prerelease": True,
                "html_url": "https://github.com/LMCache/LMCache/releases/tag/v0.5.10rc1",
                "assets": _all_core_assets("0.5.10rc1"),
            },
            {
                "tag_name": "v0.5.10rc2",
                "draft": False,
                "prerelease": True,
                "html_url": "https://github.com/LMCache/LMCache/releases/tag/v0.5.10rc2",
                "assets": _all_core_assets("0.5.10rc2"),
            },
        ],
    )

    seen_tokens: list[str | None] = []

    def _fake_http_json(
        url: str,
        *,
        method: str = "GET",
        token: str | None = None,
        payload: dict[str, object] | None = None,
        allow_404: bool = False,
    ) -> tuple[int, object]:
        seen_tokens.append(token)
        return (
            200,
            {
                "info": {"version": "0.5.10rc1", "yanked": False},
                "urls": [{"filename": "pkg-0.5.10rc1.whl", "yanked": False}],
            },
        )

    with (
        mock.patch.object(ar, "_http_json", side_effect=_fake_http_json),
        mock.patch.object(
            ar,
            "git_tag_to_commit_map",
            return_value={
                "v0.5.9": SHA_A,
                "v0.5.10rc1": SHA_B,
                "v0.5.10rc2": SHA_C,
            },
        ),
        mock.patch.object(ar, "run_git", return_value=SHA_D),
        mock.patch.object(ar, "git_is_ancestor", return_value=True),
    ):
        plan = ar.validate_promote(client, rc_tag="v0.5.10rc1")

    assert plan.rc_tag == "v0.5.10rc1"
    assert plan.stable_tag == "v0.5.10"
    assert plan.target_sha == SHA_B
    assert plan.previous_stable_tag == "v0.5.9"
    assert len(seen_tokens) == 5
    assert all(tok is None for tok in seen_tokens)


def test_validate_promote_rejects_missing_or_zero_byte_asset_and_invalid_rc() -> None:
    incomplete_assets = [
        {"name": "lmcache-0.5.10rc1-cp312-manylinux.whl", "size": 0},
        {"name": "lmcache-cli-0.5.10rc1-py3-none-any.whl", "size": 512},
        {"name": "lmcache_client-0.5.10rc1-cp312-manylinux.whl", "size": 1024},
        {
            "name": "lmcache_rust_raw_block_io-0.5.10rc1-cp312-manylinux.whl",
            "size": 1024,
        },
        {"name": "lmcache_nixl-0.5.10rc1-cp312-manylinux.whl", "size": 1024},
    ]
    client = _FakeGitHubClient(
        releases=[
            {"tag_name": "v0.5.9", "draft": False, "prerelease": False},
            {
                "tag_name": "v0.5.10rc1",
                "draft": False,
                "prerelease": True,
                "html_url": "https://example.invalid/rc1",
                "assets": incomplete_assets,
            },
        ],
    )
    with pytest.raises(ar.ReleaseError) as exc_bad:
        ar.validate_promote(client, rc_tag="v0.5.10")
    assert exc_bad.value.code == "INVALID_RC_TAG"

    with (
        mock.patch.object(
            ar,
            "git_tag_to_commit_map",
            return_value={"v0.5.9": SHA_A, "v0.5.10rc1": SHA_B},
        ),
        mock.patch.object(ar, "run_git", return_value=SHA_C),
        mock.patch.object(ar, "git_is_ancestor", return_value=True),
    ):
        with pytest.raises(ar.ReleaseError) as exc_asset:
            ar.validate_promote(client, rc_tag="v0.5.10rc1")
        assert exc_asset.value.code == "MISSING_GITHUB_ASSETS"


def test_rc_plan_hotfix_on_side_branch_does_not_halt_dev_rc() -> None:
    # v0.5.10 is on dev (SHA_A), v0.5.11 is a hotfix on release-0.5 (SHA_D,
    # NOT an ancestor of dev_head SHA_C). plan_rc must not halt dev RCs.
    client = _FakeGitHubClient(
        releases=[
            {"tag_name": "v0.5.10", "draft": False, "prerelease": False},
            {"tag_name": "v0.5.11", "draft": False, "prerelease": False},
        ],
        runs_by_sha={
            SHA_C: [
                {
                    "id": 700,
                    "run_number": 70,
                    "run_attempt": 1,
                    "head_sha": SHA_C,
                    "event": "push",
                    "head_branch": "dev",
                    "html_url": "https://example.invalid/runs/700",
                }
            ]
        },
        jobs_by_run={700: _green_jobs()},
    )

    def _is_ancestor(ancestor: str, descendant: str, *, cwd: object = None) -> bool:
        if ancestor == SHA_D:
            return False
        order = {SHA_A: 0, SHA_B: 1, SHA_C: 2}
        return order.get(ancestor, 99) <= order.get(descendant, -1)

    with (
        mock.patch.object(ar, "run_git", return_value=SHA_C),
        mock.patch.object(
            ar,
            "git_tag_to_commit_map",
            return_value={"v0.5.10": SHA_A, "v0.5.11": SHA_D},
        ),
        mock.patch.object(ar, "git_first_parent_commits", return_value=[SHA_C, SHA_B]),
        mock.patch.object(ar, "git_is_ancestor", side_effect=_is_ancestor),
    ):
        plan = ar.plan_rc(client)

    assert plan.should_release is True
    assert plan.rc_tag == "v0.5.12rc1"
    assert plan.target_sha == SHA_C


def test_rc_plan_caps_scan_at_max_candidate_commits() -> None:
    many_shas = [f"{i:040x}" for i in range(ar.MAX_CANDIDATE_COMMITS + 5)]
    runs = {
        sha: [
            {
                "id": idx + 1,
                "run_number": idx + 1,
                "run_attempt": 1,
                "head_sha": sha,
                "event": "push",
                "head_branch": "dev",
                "html_url": f"https://example.invalid/runs/{idx + 1}",
            }
        ]
        for idx, sha in enumerate(many_shas)
    }
    jobs = {idx + 1: _skipped_jobs() for idx in range(len(many_shas))}
    client = _FakeGitHubClient(runs_by_sha=runs, jobs_by_run=jobs)
    with (
        mock.patch.object(ar, "run_git", return_value=many_shas[0]),
        mock.patch.object(ar, "git_tag_to_commit_map", return_value={}),
        mock.patch.object(ar, "git_first_parent_commits", return_value=many_shas),
        mock.patch.object(ar, "git_is_ancestor", return_value=True),
    ):
        with pytest.raises(ar.ReleaseError) as exc_info:
            ar.plan_rc(client)
        assert exc_info.value.code == "NO_ELIGIBLE_COMMIT"
        assert "capped" in exc_info.value.message


def test_evaluate_publish_run_picks_newest_attempt_and_handles_failures() -> None:
    failed_jobs = list(_green_jobs())
    failed_jobs[1] = {
        "id": 2,
        "name": ar.CODE_QUALITY_JOB,
        "status": "completed",
        "conclusion": "failure",
    }
    client = _FakeGitHubClient(
        runs_by_sha={
            SHA_B: [
                {
                    "id": 100,
                    "run_number": 10,
                    "run_attempt": 1,
                    "head_sha": SHA_B,
                    "event": "push",
                    "head_branch": "dev",
                    "html_url": "https://example.invalid/runs/100",
                },
                {
                    "id": 101,
                    "run_number": 10,
                    "run_attempt": 2,
                    "head_sha": SHA_B,
                    "event": "push",
                    "head_branch": "dev",
                    "html_url": "https://example.invalid/runs/101",
                },
            ]
        },
        jobs_by_run={100: failed_jobs, 101: _green_jobs()},
    )
    gate = ar.evaluate_publish_run_for_commit(client, SHA_B)
    assert gate.state == "pass"
    assert gate.run_id == 101


def test_verify_pypi_and_validate_promote_error_branches() -> None:
    # 1. PyPI 404, yanked, and sdist-only (no .whl) all fail closed.
    with mock.patch.object(ar, "_http_json", return_value=(404, None)):
        with pytest.raises(ar.ReleaseError) as e404:
            ar.verify_pypi_rc_package("lmcache", "0.5.10rc1")
        assert e404.value.code == "PYPI_PACKAGE_MISSING"

    sdist_only = {
        "info": {"version": "0.5.10rc1", "yanked": False},
        "urls": [{"filename": "lmcache-0.5.10rc1.tar.gz", "yanked": False}],
    }
    with mock.patch.object(ar, "_http_json", return_value=(200, sdist_only)):
        with pytest.raises(ar.ReleaseError) as esdist:
            ar.verify_pypi_rc_package("lmcache", "0.5.10rc1")
        assert esdist.value.code == "PYPI_NO_ACTIVE_WHEELS"

    yanked_info = {
        "info": {"version": "0.5.10rc1", "yanked": True},
        "urls": [{"filename": "lmcache-0.5.10rc1-cp312.whl", "yanked": False}],
    }
    with mock.patch.object(ar, "_http_json", return_value=(200, yanked_info)):
        with pytest.raises(ar.ReleaseError) as eyanked:
            ar.verify_pypi_rc_package("lmcache", "0.5.10rc1")
        assert eyanked.value.code == "PYPI_PACKAGE_YANKED"

    # 2. Moved RC tag (prerelease target_commitish != git tag SHA) fails closed.
    client_moved = _FakeGitHubClient(
        releases=[
            {"tag_name": "v0.5.9", "draft": False, "prerelease": False},
            {
                "id": 99,
                "tag_name": "v0.5.10rc1",
                "target_commitish": SHA_B,
                "draft": False,
                "prerelease": True,
                "html_url": "https://example.invalid/rc1",
                "assets": _all_core_assets("0.5.10rc1"),
            },
        ]
    )
    with mock.patch.object(
        ar,
        "git_tag_to_commit_map",
        return_value={"v0.5.9": SHA_A, "v0.5.10rc1": SHA_C},
    ):
        with pytest.raises(ar.ReleaseError) as emoved:
            ar.validate_promote(client_moved, rc_tag="v0.5.10rc1")
        assert emoved.value.code == "RC_TAG_SHA_MISMATCH"


def test_authorize_publish_rc_and_promote_stable_commands() -> None:
    # 1. cmd_authorize_actor allows maintain, blocks write.
    auth_client = _FakeGitHubClient(
        role_by_actor={"maint": "maintain", "writer": "write"}
    )
    with (
        mock.patch.dict("os.environ", {"GITHUB_TOKEN": "tok"}),
        mock.patch.object(ar, "GitHubClient", return_value=auth_client),
    ):
        args_ok = ar.build_parser().parse_args(
            ["authorize-actor", "--repo", "LMCache/LMCache", "--actor", "maint"]
        )
        assert ar.cmd_authorize_actor(args_ok) == 0
        args_bad = ar.build_parser().parse_args(
            ["authorize-actor", "--repo", "LMCache/LMCache", "--actor", "writer"]
        )
        with pytest.raises(ar.ReleaseError) as eauth:
            ar.cmd_authorize_actor(args_bad)
        assert eauth.value.code == "ACTOR_UNAUTHORIZED"

    # 2. cmd_publish_rc blocks when stable v{base_version} appeared before lock
    #    AND fails closed before git push when token lacks push permission.
    pub_args = ar.build_parser().parse_args(
        [
            "publish-rc",
            "--repo",
            "LMCache/LMCache",
            "--rc-tag",
            "v0.5.10rc2",
            "--base-version",
            "0.5.10",
            "--target-sha",
            SHA_C,
            "--dev-head",
            SHA_C,
        ]
    )
    bot_client = _FakeGitHubClient()
    with (
        mock.patch.dict(
            "os.environ",
            {"GITHUB_TOKEN": "gh", "RELEASE_AUTOMATION_TOKEN": "pat"},
        ),
        mock.patch.object(ar, "GitHubClient", return_value=bot_client),
        mock.patch.object(
            ar,
            "git_tag_to_commit_map",
            return_value={"v0.5.10": SHA_B},
        ),
    ):
        with pytest.raises(ar.ReleaseError) as estable:
            ar.cmd_publish_rc(pub_args)
        assert estable.value.code == "STABLE_ALREADY_EXISTS"

    # 3. cmd_promote_stable pushes an annotated tag (-a) after TOCTOU check.
    git_calls: list[list[str]] = []

    def _fake_run_git(cmd: list[str], *, cwd: object = None) -> str:
        git_calls.append(cmd)
        return SHA_D

    pro_args = ar.build_parser().parse_args(
        [
            "promote-stable",
            "--repo",
            "LMCache/LMCache",
            "--rc-tag",
            "v0.5.10rc1",
            "--stable-tag",
            "v0.5.10",
            "--target-sha",
            SHA_B,
        ]
    )
    promote_plan = ar.PromotePlan(
        rc_tag="v0.5.10rc1",
        stable_tag="v0.5.10",
        target_sha=SHA_B,
        prerelease_url="https://example.invalid/rc1",
        previous_stable_tag="v0.5.9",
    )
    with (
        mock.patch.dict(
            "os.environ",
            {"GITHUB_TOKEN": "gh", "RELEASE_AUTOMATION_TOKEN": "pat"},
        ),
        mock.patch.object(ar, "GitHubClient", return_value=bot_client),
        mock.patch.object(ar, "validate_promote", return_value=promote_plan),
        mock.patch.object(ar, "run_git", side_effect=_fake_run_git),
    ):
        assert ar.cmd_promote_stable(pro_args) == 0

    assert any("tag" in call and "-a" in call for call in git_calls)
    assert bot_client.generated_notes_calls[-1] == {
        "tag_name": "v0.5.10",
        "target_commitish": SHA_B,
        "previous_tag_name": "v0.5.9",
    }
    assert bot_client.created_releases[-1]["generate_release_notes"] is False
    assert "Example PR since v0.5.9" in str(bot_client.created_releases[-1]["body"])

    # 4. cmd_publish_rc generates notes against previous stable v0.5.9 (not rc1).
    rc_client = _FakeGitHubClient(
        releases=[
            {"tag_name": "v0.5.9", "draft": False, "prerelease": False},
            {"tag_name": "v0.5.10rc1", "draft": False, "prerelease": True},
        ]
    )
    with (
        mock.patch.dict(
            "os.environ",
            {"GITHUB_TOKEN": "gh", "RELEASE_AUTOMATION_TOKEN": "pat"},
        ),
        mock.patch.object(ar, "GitHubClient", return_value=rc_client),
        mock.patch.object(
            ar,
            "git_tag_to_commit_map",
            return_value={"v0.5.9": SHA_A, "v0.5.10rc1": SHA_B},
        ),
        mock.patch.object(ar, "run_git", return_value=""),
    ):
        assert ar.cmd_publish_rc(pub_args) == 0

    assert rc_client.generated_notes_calls[-1] == {
        "tag_name": "v0.5.10rc2",
        "target_commitish": SHA_C,
        "previous_tag_name": "v0.5.9",
    }
    assert rc_client.created_releases[-1]["generate_release_notes"] is False
    assert "Example PR since v0.5.9" in str(rc_client.created_releases[-1]["body"])


def test_git_tag_to_commit_map_dereferences_annotated_and_lightweight() -> None:
    sample = f"v0.5.9 {SHA_A} {'f' * 40}\nv0.5.10rc1  {SHA_B}\n"
    with mock.patch.object(ar, "run_git", return_value=sample):
        mapping = ar.git_tag_to_commit_map()
    assert mapping == {"v0.5.9": SHA_A, "v0.5.10rc1": SHA_B}


def test_workflow_security_and_contract_invariants() -> None:
    sha_pin_re = re.compile(r"^[^@]+@[0-9a-f]{40}$")
    for wf_path in (RC_WORKFLOW_PATH, PROMOTE_WORKFLOW_PATH):
        raw = wf_path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw)
        assert data["permissions"] == {}
        assert data["concurrency"]["cancel-in-progress"] is False
        assert "github.run_id" in data["concurrency"]["group"]

        for job_name, job in data["jobs"].items():
            steps = job["steps"]
            assert any(
                str(s.get("uses", "")).startswith("step-security/harden-runner@")
                for s in steps
            ), f"{wf_path.name}:{job_name} missing harden-runner"
            for step in steps:
                uses = step.get("uses")
                if uses:
                    assert sha_pin_re.match(uses), f"Unpinned action: {uses}"
                run_cmd = step.get("run", "")
                assert "${{" not in run_cmd, (
                    f"{wf_path.name}:{job_name} interpolates ${{{{ in run:"
                )

    rc_wf = yaml.safe_load(RC_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert rc_wf[True]["schedule"] == [{"cron": "0 2 */5 * *"}]
    assert "lmcache-release-automation-live" in rc_wf["concurrency"]["group"]
    assert rc_wf["jobs"]["authorize"]["permissions"] == {"contents": "write"}
    assert "refs/heads/dev" in rc_wf["jobs"]["authorize"]["if"]
    assert rc_wf["jobs"]["authorize"]["steps"][1]["with"]["ref"] == "dev"
    assert rc_wf["jobs"]["plan"]["permissions"] == {
        "contents": "read",
        "actions": "read",
    }
    assert rc_wf["jobs"]["publish-rc"]["permissions"] == {"contents": "write"}
    assert rc_wf["jobs"]["publish-rc"]["environment"] == "release-rc"
    assert "AUTO_RELEASE_ENABLED" not in rc_wf["jobs"]["plan"]["if"]

    promote_wf = yaml.safe_load(PROMOTE_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert list(promote_wf[True].keys()) == ["workflow_dispatch"]
    assert "lmcache-release-automation-live" in promote_wf["concurrency"]["group"]
    dispatch_inputs = promote_wf[True]["workflow_dispatch"]["inputs"]
    assert dispatch_inputs["rc_tag"]["required"] is True
    assert "issue_number" not in dispatch_inputs
    assert "finalize-issue" not in promote_wf["jobs"]
    assert promote_wf["jobs"]["authorize"]["permissions"] == {"contents": "write"}
    assert "refs/heads/dev" in promote_wf["jobs"]["authorize"]["if"]
    assert promote_wf["jobs"]["authorize"]["steps"][1]["with"]["ref"] == "dev"
    assert promote_wf["jobs"]["validate"]["permissions"] == {"contents": "read"}
    assert (
        promote_wf["jobs"]["approve-and-create-stable"]["environment"]
        == "release-stable"
    )


def test_pyproject_cibuildwheel_environment_pass_and_docs_exist() -> None:
    pyproject_text = PYPROJECT_PATH.read_text(encoding="utf-8")
    assert '"SETUPTOOLS_SCM_PRETEND_VERSION"' in pyproject_text
    assert DOC_PATH.is_file()
    doc_text = DOC_PATH.read_text(encoding="utf-8")
    for token in (
        "RELEASE_AUTOMATION_TOKEN",
        "release-rc",
        "release-stable",
        "Disable workflow",
        "workflow_dispatch",
        "rc_tag",
        "contents: write",
    ):
        assert token in doc_text


def test_script_quality_constraints() -> None:
    src = SCRIPT_PATH.read_text(encoding="utf-8")
    assert src.startswith("# SPDX-License-Identifier: Apache-2.0\n")
    assert "from typing import Any" not in src
    assert "import pickle" not in src
    assert "eval(" not in src
    assert "\n    assert " not in src
    assert "\nassert " not in src
