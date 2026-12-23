# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the minimal v1 automated release script and workflows."""

# Standard
from pathlib import Path
from types import ModuleType
from typing import Any
import email.message
import importlib.util
import io
import sys
import urllib.error

# Third Party
import pytest
import yaml

# First Party
from tests.import_utils import repo_path

_SCRIPT_PATH = repo_path(".github", "scripts", "release.py")


def _load_release_module() -> ModuleType:
    """Load ``.github/scripts/release.py`` without mutating ``sys.path``."""
    mod_name = "_lmcache_release_v1"
    spec = importlib.util.spec_from_file_location(mod_name, _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


rel = _load_release_module()
SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40
SHA_D = "d" * 40


def test_release_tag_parsing_and_ordering() -> None:
    rc1 = rel.ReleaseTag.parse("v0.5.10rc1")
    rc2 = rel.ReleaseTag.parse("v0.5.10rc2")
    stable = rel.ReleaseTag.parse("v0.5.10")
    assert rc1.is_rc and not stable.is_rc
    assert rc1 < rc2 < stable
    assert rc2.tag_name() == "v0.5.10rc2"
    assert stable.base_str() == "0.5.10"
    for bad in ("v0.5.10.post1", "0.5.10", "v01.2.3", "v1.2.3rc0", "operator-v1.0.0"):
        with pytest.raises(ValueError):
            rel.ReleaseTag.parse(bad)


def test_resolve_next_rc_patch_minor_and_monotonic() -> None:
    assert rel.resolve_next_rc("v0.5.9", [], []) == ("0.5.10", "v0.5.10rc1")
    assert rel.resolve_next_rc(
        "v0.5.9", [], [{"title": "feat: add cache", "labels": ["release:minor"]}]
    ) == ("0.6.0", "v0.6.0rc1")
    assert rel.resolve_next_rc(
        "v0.5.9", [], [{"title": "feat!: change wire format", "labels": []}]
    ) == ("0.6.0", "v0.6.0rc1")
    assert rel.resolve_next_rc(
        "v0.5.9", [], [{"title": "chore: update", "body": "BREAKING CHANGE: api"}]
    ) == ("0.6.0", "v0.6.0rc1")
    # Never downgrade below existing active RC base.
    assert rel.resolve_next_rc("v0.5.9", ["v0.6.0rc1", "v0.6.0rc2"], []) == (
        "0.6.0",
        "v0.6.0rc3",
    )


def test_parse_required_checks_defaults_and_rejects_empty() -> None:
    assert rel.parse_required_checks(None) == list(rel.DEFAULT_REQUIRED_RC_CHECKS)
    assert rel.parse_required_checks("  ") == list(rel.DEFAULT_REQUIRED_RC_CHECKS)
    assert rel.parse_required_checks("A, B") == ["A", "B"]
    assert rel.parse_required_checks('["A", "B"]') == ["A", "B"]
    for bad in ("[]", ",", "{not-json}"):
        with pytest.raises(ValueError):
            rel.parse_required_checks(bad)


def test_collect_dev_ci_results_scopes_and_latest_run_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_gh(args: list[str], *, input_payload: Any = None) -> Any:
        url = args[-1]
        if "/actions/runs?" in url:
            return [
                {
                    "workflow_runs": [
                        {
                            "id": 10,
                            "run_attempt": 1,
                            "check_suite_id": 100,
                            "path": ".github/workflows/publish.yml",
                            "event": "push",
                            "head_branch": "dev",
                            "head_sha": SHA_A,
                        },
                        {
                            "id": 12,
                            "run_attempt": 1,
                            "check_suite_id": 102,
                            "path": ".github/workflows/publish.yml",
                            "event": "push",
                            "head_branch": "dev",
                            "head_sha": SHA_A,
                        },
                        {
                            "id": 99,
                            "run_attempt": 1,
                            "check_suite_id": 199,
                            "path": ".github/workflows/other.yml",
                            "event": "push",
                            "head_branch": "dev",
                            "head_sha": SHA_A,
                        },
                    ]
                }
            ]
        if "/attempts/1/jobs?" in url:
            assert "/runs/12/" in url
            return [
                {
                    "jobs": [
                        {
                            "id": 1,
                            "head_sha": SHA_A,
                            "name": rel.DEFAULT_REQUIRED_RC_CHECKS[0],
                            "status": "completed",
                            "conclusion": "success",
                        },
                        {
                            "id": 2,
                            "head_sha": SHA_A,
                            "name": rel.DEFAULT_REQUIRED_RC_CHECKS[0],
                            "status": "in_progress",
                            "conclusion": None,
                        },
                    ]
                }
            ]
        if "/status" in url:
            return {
                "statuses": [
                    {"context": rel.DEFAULT_REQUIRED_RC_CHECKS[1], "state": "success"},
                    {"context": "external/lint", "state": "success"},
                ]
            }
        raise AssertionError(f"Unexpected gh call: {args}")

    monkeypatch.setattr(rel, "run_gh_json", fake_gh)
    res = rel.collect_dev_ci_results("LMCache/LMCache", SHA_A)
    assert res[rel.DEFAULT_REQUIRED_RC_CHECKS[0]] == "in_progress"
    assert rel.DEFAULT_REQUIRED_RC_CHECKS[1] not in res
    assert res["external/lint"] == "success"


def test_find_newest_passing_dev_commit_skips_cancelled_and_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rel, "run_git", lambda args: f"{SHA_C}\n{SHA_B}\n{SHA_A}")
    monkeypatch.setattr(rel, "is_ancestor", lambda ancestor, desc: True)
    results = {
        SHA_C: {
            rel.DEFAULT_REQUIRED_RC_CHECKS[0]: "cancelled",
            rel.DEFAULT_REQUIRED_RC_CHECKS[1]: "success",
        },
        SHA_B: {
            rel.DEFAULT_REQUIRED_RC_CHECKS[0]: "skipped",
            rel.DEFAULT_REQUIRED_RC_CHECKS[1]: "success",
        },
        SHA_A: {
            rel.DEFAULT_REQUIRED_RC_CHECKS[0]: "success",
            rel.DEFAULT_REQUIRED_RC_CHECKS[1]: "success",
            "Run tests / test: 3.12 on ubuntu-24.04": "success",
        },
    }
    monkeypatch.setattr(rel, "collect_dev_ci_results", lambda repo, sha: results[sha])
    assert (
        rel.find_newest_passing_dev_commit(
            "LMCache/LMCache", SHA_C, None, list(rel.DEFAULT_REQUIRED_RC_CHECKS)
        )
        == SHA_A
    )
    results[SHA_A][rel.DEFAULT_REQUIRED_RC_CHECKS[0]] = "pending"
    assert (
        rel.find_newest_passing_dev_commit(
            "LMCache/LMCache", SHA_C, None, list(rel.DEFAULT_REQUIRED_RC_CHECKS)
        )
        is None
    )


def test_find_newest_passing_dev_commit_fails_closed_on_api_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rel, "run_git", lambda args: f"{SHA_B}\n{SHA_A}")
    monkeypatch.setattr(rel, "is_ancestor", lambda ancestor, desc: True)

    def boom(repo: str, sha: str) -> dict[str, str]:
        raise RuntimeError("API down")

    monkeypatch.setattr(rel, "collect_dev_ci_results", boom)
    with pytest.raises(RuntimeError, match="API down"):
        rel.find_newest_passing_dev_commit(
            "LMCache/LMCache", SHA_B, None, list(rel.DEFAULT_REQUIRED_RC_CHECKS)
        )


def test_validate_promotion_cases() -> None:
    tags = {"v0.5.9": SHA_A, "v0.6.0rc1": SHA_B}
    target = rel.validate_promotion("v0.6.0rc1", "v0.5.9", tags)
    assert target == rel.PromotionTarget("v0.6.0rc1", "0.6.0", SHA_B)

    for bad_tag in ("v0.6.0", "v0.6.0rc2", "v0.5.9rc1"):
        with pytest.raises(ValueError):
            rel.validate_promotion(
                bad_tag,
                "v0.5.9",
                {"v0.5.9": SHA_A, "v0.5.9rc1": SHA_B, "v0.6.0": SHA_B},
            )

    with pytest.raises(ValueError, match="conflicting"):
        rel.validate_promotion("v0.6.0rc1", "v0.5.9", {**tags, "v0.6.0": SHA_C})

    with pytest.raises(ValueError, match="already exists"):
        rel.validate_promotion("v0.6.0rc1", "v0.5.9", {**tags, "v0.6.0": SHA_B})


def test_cmd_publish_rc_calls_release_api_with_native_notes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(rel, "require_maintainer_role", lambda repo, actor: None)
    monkeypatch.setattr(rel, "list_tags", lambda: {"v0.5.9": SHA_A})
    monkeypatch.setattr(
        rel,
        "collect_dev_ci_results",
        lambda repo, sha: {
            **{name: "success" for name in rel.DEFAULT_REQUIRED_RC_CHECKS},
            "Run tests / test: 3.12 on ubuntu-24.04": "success",
        },
    )
    monkeypatch.setattr(
        rel,
        "run_gh_json",
        lambda args, input_payload=None: calls.append(
            {"args": args, "payload": input_payload}
        ),
    )
    rc = rel.cmd_publish_rc(
        {
            "GITHUB_REPOSITORY": "LMCache/LMCache",
            "EVENT_NAME": "workflow_dispatch",
            "ACTOR": "maintainer",
            "NEXT_RC_TAG": "v0.5.10rc1",
            "TARGET_SHA": SHA_B,
        }
    )
    assert rc == 0
    assert len(calls) == 1
    assert calls[0]["payload"] == {
        "tag_name": "v0.5.10rc1",
        "target_commitish": SHA_B,
        "name": "v0.5.10rc1",
        "prerelease": True,
        "draft": False,
        "generate_release_notes": True,
    }


def test_cmd_promote_stable_calls_release_api_with_exact_sha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    pypi_checks: list[str] = []
    monkeypatch.setattr(rel, "require_maintainer_role", lambda repo, actor: None)
    monkeypatch.setattr(rel, "list_tags", lambda: {"v0.5.9": SHA_A, "v0.6.0rc1": SHA_B})
    monkeypatch.setattr(rel, "is_ancestor", lambda ancestor, ref: True)
    monkeypatch.setattr(rel, "verify_rc_on_pypi", lambda tag: pypi_checks.append(tag))
    monkeypatch.setattr(
        rel,
        "run_gh_json",
        lambda args, input_payload=None: calls.append(
            {"args": args, "payload": input_payload}
        ),
    )
    rc = rel.cmd_promote_stable(
        {
            "GITHUB_REPOSITORY": "LMCache/LMCache",
            "ACTOR": "maintainer",
            "CANDIDATE_RC_TAG": "v0.6.0rc1",
            "CANDIDATE_SHA": SHA_B,
        }
    )
    assert rc == 0
    assert pypi_checks == ["v0.6.0rc1"]
    assert len(calls) == 1
    assert calls[0]["payload"] == {
        "tag_name": "v0.6.0",
        "target_commitish": SHA_B,
        "name": "v0.6.0",
        "draft": False,
        "prerelease": False,
        "make_latest": "true",
        "generate_release_notes": True,
    }


def test_cmd_promote_stable_rejects_missing_or_mismatched_candidate_sha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(rel, "require_maintainer_role", lambda repo, actor: None)
    monkeypatch.setattr(rel, "list_tags", lambda: {"v0.5.9": SHA_A, "v0.6.0rc1": SHA_B})
    monkeypatch.setattr(rel, "is_ancestor", lambda ancestor, ref: True)
    monkeypatch.setattr(
        rel,
        "run_gh_json",
        lambda args, input_payload=None: calls.append(
            {"args": args, "payload": input_payload}
        ),
    )
    base_env = {
        "GITHUB_REPOSITORY": "LMCache/LMCache",
        "ACTOR": "maintainer",
        "CANDIDATE_RC_TAG": "v0.6.0rc1",
    }
    for bad_env in (base_env, {**base_env, "CANDIDATE_SHA": "not-a-sha"}):
        with pytest.raises(ValueError, match="Missing or invalid CANDIDATE_SHA"):
            rel.cmd_promote_stable(bad_env)
    with pytest.raises(ValueError, match="expected approved"):
        rel.cmd_promote_stable({**base_env, "CANDIDATE_SHA": SHA_C})
    assert calls == []


def test_find_newest_passing_dev_commit_stops_before_latest_stable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checked: list[str] = []
    monkeypatch.setattr(rel, "run_git", lambda args: f"{SHA_B}\n{SHA_A}")
    monkeypatch.setattr(rel, "is_ancestor", lambda ancestor, desc: True)

    def fake_ci(repo: str, sha: str) -> dict[str, str]:
        checked.append(sha)
        if sha == SHA_A:
            return {name: "success" for name in rel.DEFAULT_REQUIRED_RC_CHECKS}
        return {name: "failure" for name in rel.DEFAULT_REQUIRED_RC_CHECKS}

    monkeypatch.setattr(rel, "collect_dev_ci_results", fake_ci)
    assert (
        rel.find_newest_passing_dev_commit(
            "LMCache/LMCache", SHA_B, SHA_A, list(rel.DEFAULT_REQUIRED_RC_CHECKS)
        )
        is None
    )
    assert checked == [SHA_B]


def test_require_maintainer_role(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="Missing triggering actor"):
        rel.require_maintainer_role("LMCache/LMCache", "")

    for role in ("admin", "maintain"):
        monkeypatch.setattr(rel, "run_gh_json", lambda args, r=role: {"role_name": r})
        rel.require_maintainer_role("LMCache/LMCache", "alice")

    for role in ("write", "triage", "read", ""):
        monkeypatch.setattr(rel, "run_gh_json", lambda args, r=role: {"role_name": r})
        with pytest.raises(PermissionError, match="requires one of"):
            rel.require_maintainer_role("LMCache/LMCache", "bob")


def test_cmd_publish_rc_aborts_when_ci_fails_under_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(rel, "require_maintainer_role", lambda repo, actor: None)
    monkeypatch.setattr(rel, "list_tags", lambda: {"v0.5.9": SHA_A})
    monkeypatch.setattr(
        rel,
        "collect_dev_ci_results",
        lambda repo, sha: {
            rel.DEFAULT_REQUIRED_RC_CHECKS[0]: "success",
            rel.DEFAULT_REQUIRED_RC_CHECKS[1]: "failure",
        },
    )
    monkeypatch.setattr(
        rel,
        "run_gh_json",
        lambda args, input_payload=None: calls.append(
            {"args": args, "payload": input_payload}
        ),
    )
    with pytest.raises(RuntimeError, match="not all passing"):
        rel.cmd_publish_rc(
            {
                "GITHUB_REPOSITORY": "LMCache/LMCache",
                "EVENT_NAME": "workflow_dispatch",
                "ACTOR": "maintainer",
                "NEXT_RC_TAG": "v0.5.10rc1",
                "TARGET_SHA": SHA_B,
            }
        )
    assert calls == []


def test_plan_next_rc_refuses_rewind_behind_latest_rc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # D (pending) -> C (v0.6.0rc2, pending) -> B (success) -> A (v0.5.9, success)
    tags = {"v0.5.9": SHA_A, "v0.6.0rc2": SHA_C}
    ancestors = {
        (SHA_A, SHA_D),
        (SHA_A, SHA_C),
        (SHA_A, SHA_B),
        (SHA_B, SHA_C),
        (SHA_B, SHA_D),
        (SHA_C, SHA_D),
    }
    monkeypatch.setattr(
        rel,
        "run_git",
        lambda args: (
            SHA_D
            if args == ["rev-parse", "origin/dev"]
            else f"{SHA_D}\n{SHA_C}\n{SHA_B}\n{SHA_A}"
        ),
    )
    monkeypatch.setattr(
        rel, "is_ancestor", lambda ancestor, desc: (ancestor, desc) in ancestors
    )
    monkeypatch.setattr(rel, "list_merged_prs_in_range", lambda repo, base, head: [])
    passing = {
        **{name: "success" for name in rel.DEFAULT_REQUIRED_RC_CHECKS},
        "Run tests / test: 3.12 on ubuntu-24.04": "success",
    }
    pending = {name: "pending" for name in rel.DEFAULT_REQUIRED_RC_CHECKS}
    ci_map = {SHA_D: pending, SHA_C: pending, SHA_B: passing, SHA_A: passing}
    monkeypatch.setattr(rel, "collect_dev_ci_results", lambda repo, sha: ci_map[sha])

    plan = rel._plan_next_rc(
        "LMCache/LMCache",
        "run_rc",
        "v0.5.9",
        tags,
        list(rel.DEFAULT_REQUIRED_RC_CHECKS),
    )
    assert plan.should_cut_rc is False
    assert plan.reason == "No passing commit strictly newer than v0.6.0rc2"
    assert plan.dev_head == SHA_D


def test_cmd_publish_rc_aborts_when_stable_promoted_before_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(rel, "require_maintainer_role", lambda repo, actor: None)
    monkeypatch.setattr(
        rel, "list_tags", lambda: {"v0.5.9": SHA_A, "v0.6.0rc2": SHA_B, "v0.6.0": SHA_B}
    )
    monkeypatch.setattr(
        rel,
        "run_gh_json",
        lambda args, input_payload=None: calls.append(
            {"args": args, "payload": input_payload}
        ),
    )
    with pytest.raises(RuntimeError, match="latest stable is already v0.6.0"):
        rel.cmd_publish_rc(
            {
                "GITHUB_REPOSITORY": "LMCache/LMCache",
                "EVENT_NAME": "schedule",
                "NEXT_RC_TAG": "v0.6.0rc3",
                "TARGET_SHA": SHA_C,
            }
        )
    assert calls == []


def test_cmd_publish_rc_aborts_on_ordinal_or_ancestor_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(rel, "require_maintainer_role", lambda repo, actor: None)
    monkeypatch.setattr(rel, "list_tags", lambda: {"v0.5.9": SHA_A, "v0.6.0rc2": SHA_C})
    monkeypatch.setattr(rel, "is_ancestor", lambda ancestor, desc: False)
    monkeypatch.setattr(
        rel,
        "run_gh_json",
        lambda args, input_payload=None: calls.append(
            {"args": args, "payload": input_payload}
        ),
    )
    with pytest.raises(RuntimeError, match="ordinal mismatch"):
        rel.cmd_publish_rc(
            {
                "GITHUB_REPOSITORY": "LMCache/LMCache",
                "EVENT_NAME": "schedule",
                "NEXT_RC_TAG": "v0.6.0rc4",
                "TARGET_SHA": SHA_D,
            }
        )
    with pytest.raises(RuntimeError, match="not strictly newer than v0.6.0rc2"):
        rel.cmd_publish_rc(
            {
                "GITHUB_REPOSITORY": "LMCache/LMCache",
                "EVENT_NAME": "schedule",
                "NEXT_RC_TAG": "v0.6.0rc3",
                "TARGET_SHA": SHA_B,
            }
        )
    assert calls == []


def test_cmd_publish_rc_aborts_when_higher_active_rc_base_exists_in_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(rel, "require_maintainer_role", lambda repo, actor: None)
    monkeypatch.setattr(rel, "list_tags", lambda: {"v0.5.9": SHA_A, "v0.6.0rc1": SHA_C})
    monkeypatch.setattr(
        rel,
        "run_gh_json",
        lambda args, input_payload=None: calls.append(
            {"args": args, "payload": input_payload}
        ),
    )
    with pytest.raises(RuntimeError, match="higher active RC base v0.6.0"):
        rel.cmd_publish_rc(
            {
                "GITHUB_REPOSITORY": "LMCache/LMCache",
                "EVENT_NAME": "schedule",
                "NEXT_RC_TAG": "v0.5.10rc1",
                "TARGET_SHA": SHA_B,
            }
        )
    assert calls == []


def test_run_tests_job_failure_disqualifies_commit() -> None:
    base = {name: "success" for name in rel.DEFAULT_REQUIRED_RC_CHECKS}
    # Must have at least one passing Run tests / test: ... job
    assert not rel.all_required_checks_passed(
        base,
        list(rel.DEFAULT_REQUIRED_RC_CHECKS),
    )
    assert not rel.all_required_checks_passed(
        {**base, "Run tests": "cancelled"},
        list(rel.DEFAULT_REQUIRED_RC_CHECKS),
    )
    assert not rel.all_required_checks_passed(
        {
            **base,
            "Run tests / Detect changes": "success",
            "Run tests / test: 3.12 on ubuntu-24.04": "skipped",
        },
        list(rel.DEFAULT_REQUIRED_RC_CHECKS),
    )
    assert rel.all_required_checks_passed(
        {
            **base,
            "Run tests / Detect changes": "success",
            "Run tests / test: 3.12 on ubuntu-24.04": "success",
            "Run tests / test: 3.13 on ubuntu-24.04": "skipped",
        },
        list(rel.DEFAULT_REQUIRED_RC_CHECKS),
    )
    for bad_status in ("failure", "cancelled", "pending", "in_progress"):
        assert not rel.all_required_checks_passed(
            {
                **base,
                "Run tests / test: 3.11 on ubuntu-24.04": "success",
                "Run tests / test: 3.12 on ubuntu-24.04": bad_status,
            },
            list(rel.DEFAULT_REQUIRED_RC_CHECKS),
        )


def test_verify_rc_on_pypi_200_and_404(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_urls: list[str] = []

    class _FakeResp:
        status = 200

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen_ok(req: Any, timeout: float = 15.0) -> _FakeResp:
        seen_urls.append(req.full_url)
        return _FakeResp()

    monkeypatch.setattr(rel.urllib.request, "urlopen", fake_urlopen_ok)
    rel.verify_rc_on_pypi("v0.6.0rc2")
    assert seen_urls == ["https://pypi.org/pypi/lmcache/0.6.0rc2/json"]

    def fake_urlopen_404(req: Any, timeout: float = 15.0) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            404,
            "Not Found",
            email.message.Message(),
            io.BytesIO(b""),
        )

    monkeypatch.setattr(rel.urllib.request, "urlopen", fake_urlopen_404)
    with pytest.raises(RuntimeError, match="HTTP 404"):
        rel.verify_rc_on_pypi("v0.6.0rc2")


def test_cmd_promote_stable_aborts_when_pypi_rc_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(rel, "require_maintainer_role", lambda repo, actor: None)
    monkeypatch.setattr(rel, "list_tags", lambda: {"v0.5.9": SHA_A, "v0.6.0rc1": SHA_B})
    monkeypatch.setattr(rel, "is_ancestor", lambda ancestor, ref: True)

    def fail_pypi(tag: str) -> None:
        raise RuntimeError(f"PyPI check failed for {tag}: HTTP 404")

    monkeypatch.setattr(rel, "verify_rc_on_pypi", fail_pypi)
    monkeypatch.setattr(
        rel,
        "run_gh_json",
        lambda args, input_payload=None: calls.append(
            {"args": args, "payload": input_payload}
        ),
    )
    with pytest.raises(RuntimeError, match="HTTP 404"):
        rel.cmd_promote_stable(
            {
                "GITHUB_REPOSITORY": "LMCache/LMCache",
                "ACTOR": "maintainer",
                "CANDIDATE_RC_TAG": "v0.6.0rc1",
                "CANDIDATE_SHA": SHA_B,
            }
        )
    assert calls == []


def test_cmd_plan_warns_when_selected_sha_behind_dev_head(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    summary_file = tmp_path / "summary.md"
    output_file = tmp_path / "output.txt"
    monkeypatch.setattr(rel, "list_tags", lambda: {"v0.5.9": SHA_A})
    env = {
        "GITHUB_REPOSITORY": "LMCache/LMCache",
        "EVENT_NAME": "workflow_dispatch",
        "INPUT_ACTION": "dry_run",
        "GITHUB_STEP_SUMMARY": str(summary_file),
        "GITHUB_OUTPUT": str(output_file),
    }

    monkeypatch.setattr(
        rel,
        "_plan_next_rc",
        lambda *args: rel.ReleasePlan(
            "dry_run",
            False,
            True,
            "v0.5.10rc1",
            "0.5.10",
            SHA_B,
            "v0.5.9",
            "Dry run",
            SHA_C,
        ),
    )
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_file))
    assert rel.cmd_plan(env) == 0
    out = capsys.readouterr().out
    assert f"dev HEAD: {SHA_C}" in out
    assert f"selected SHA: {SHA_B}" in out
    assert (
        f"::warning::Selected RC commit {SHA_B[:12]} is behind dev HEAD {SHA_C[:12]}"
        in out
    )
    assert "Warning:" in summary_file.read_text("utf-8")

    summary_file.write_text("", "utf-8")
    monkeypatch.setattr(
        rel,
        "_plan_next_rc",
        lambda *args: rel.ReleasePlan(
            "dry_run",
            False,
            True,
            "v0.5.10rc1",
            "0.5.10",
            SHA_C,
            "v0.5.9",
            "Dry run",
            SHA_C,
        ),
    )
    assert rel.cmd_plan(env) == 0
    out_match = capsys.readouterr().out
    assert "::warning::" not in out_match
    assert "Warning:" not in summary_file.read_text("utf-8")


def test_workflow_invariants_publish_and_auto_release() -> None:
    publish = yaml.safe_load(
        repo_path(".github", "workflows", "publish.yml").read_text("utf-8")
    )
    on_block = publish[True]
    assert "tags" not in on_block["push"]
    assert "published" in on_block["release"]["types"]

    auto_text = repo_path(".github", "workflows", "auto_release.yml").read_text("utf-8")
    auto = yaml.safe_load(auto_text)
    assert "github.actor" not in auto_text
    assert "|| github.token" not in auto_text
    assert "issues" not in auto[True]
    assert set(auto["jobs"]) == {
        "plan",
        "rc-publish",
        "stable-approve",
        "stable-promote",
    }
    plan_perms = auto["jobs"]["plan"]["permissions"]
    assert plan_perms["actions"] == "read"
    assert plan_perms["statuses"] == "read"
    assert "concurrency" not in auto["jobs"]["stable-approve"]
    for job_name in ("rc-publish", "stable-promote"):
        conc = auto["jobs"][job_name]["concurrency"]
        assert conc["group"] == "release-${{ github.repository }}"
        assert conc["cancel-in-progress"] is False
        assert conc["queue"] == "max"

    test_wf = yaml.safe_load(
        repo_path(".github", "workflows", "test.yml").read_text("utf-8")
    )
    filter_step = next(
        s for s in test_wf["jobs"]["changes"]["steps"] if s.get("id") == "filter"
    )
    filters = yaml.safe_load(filter_step["with"]["filters"])
    assert set(filters["auto_release"]) == {
        ".github/scripts/release.py",
        ".github/workflows/auto_release.yml",
        ".github/workflows/publish.yml",
        "tests/ci/test_auto_release.py",
        ".github/workflows/test.yml",
    }
