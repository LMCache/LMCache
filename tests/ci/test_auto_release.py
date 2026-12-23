# SPDX-License-Identifier: Apache-2.0
"""Unit and plan-to-act gap tests for the automated release workflow scripts."""

# Standard
from pathlib import Path
from types import ModuleType
from typing import Any
import importlib.util
import json
import sys

# Third Party
import pytest
import yaml

# First Party
from tests.import_utils import repo_path

_RELEASE_PKG_DIR = repo_path(".github", "scripts", "release")


def _load_release_package() -> dict[str, ModuleType]:
    """Load ``.github/scripts/release`` as a package without mutating sys.path."""
    pkg_name = "_lmcache_release_pkg"
    if pkg_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            _RELEASE_PKG_DIR / "__init__.py",
            submodule_search_locations=[str(_RELEASE_PKG_DIR)],
        )
        assert spec is not None and spec.loader is not None
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = pkg
        spec.loader.exec_module(pkg)

    loaded: dict[str, ModuleType] = {}
    for mod_name in (
        "state_and_version",
        "gates",
        "registry",
        "github_api",
        "notes_and_draft",
        "cli",
    ):
        full_name = f"{pkg_name}.{mod_name}"
        if full_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                full_name, _RELEASE_PKG_DIR / f"{mod_name}.py"
            )
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full_name] = mod
            spec.loader.exec_module(mod)
        loaded[mod_name] = sys.modules[full_name]
    return loaded


_MODS = _load_release_package()
sv = _MODS["state_and_version"]
gates = _MODS["gates"]
reg = _MODS["registry"]
gh = _MODS["github_api"]
notes = _MODS["notes_and_draft"]
cli = _MODS["cli"]

SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40


def _make_draft_body(
    *,
    version: str = "0.6.0",
    rc_tag: str = "v0.6.0rc1",
    source_sha: str = SHA_B,
    state: str = "RC_ACTIVE",
    release_id: str = "101",
    approved_sha: str = "",
    publication: dict[str, Any] | None = None,
) -> str:
    """Build a valid Draft Dashboard body with embedded manifest."""
    manifest = {
        "schema_version": 1,
        "release_id": release_id,
        "state": state,
        "version": version,
        "previous_stable": "0.5.9",
        "candidate": {
            "tag": rc_tag,
            "source_sha": source_sha,
            "approved_sha": approved_sha,
            "frozen": False,
        },
        "artifacts": {},
        "publication": publication or {},
    }
    return notes.merge_draft_dashboard(
        existing_body=None,
        target_version=version,
        auto_notes="### Notes\n- Change (#1)",
        auto_status="## Release Status\n- State: RC_ACTIVE",
        manifest_block=sv.render_manifest(manifest),
    )


# ---------------------------------------------------------------------------
# 1. Version resolution
# ---------------------------------------------------------------------------


def test_resolve_target_version_patch_and_minor_bumps() -> None:
    """Default bumps patch; breaking label/title/footer bumps minor (never 1.0.0)."""
    patch_res = sv.resolve_target_version(
        latest_stable="v0.5.9",
        active_rc_tag=None,
        cumulative_prs=[{"number": 10, "title": "fix: typo", "labels": []}],
    )
    assert patch_res.resolved == "0.5.10"
    assert patch_res.next_rc_tag == "v0.5.10rc1"
    assert not patch_res.target_changed

    minor_res = sv.resolve_target_version(
        latest_stable="v0.5.9",
        active_rc_tag=None,
        cumulative_prs=[
            {"number": 11, "title": "feat!: drop v0 API", "labels": []},
        ],
    )
    assert minor_res.resolved == "0.6.0"
    assert minor_res.next_rc_tag == "v0.6.0rc1"
    assert minor_res.minor_reasons

    # Monotonic non-downgrade when breaking label is removed mid-cycle
    keep_res = sv.resolve_target_version(
        latest_stable="v0.5.9",
        active_rc_tag="v0.6.0rc1",
        cumulative_prs=[{"number": 12, "title": "chore: docs", "labels": []}],
        existing_rc_tags=["v0.6.0rc1"],
    )
    assert keep_res.resolved == "0.6.0"
    assert keep_res.next_rc_tag == "v0.6.0rc2"
    assert not keep_res.target_changed


def test_resolve_target_version_override_and_downgrade_guard() -> None:
    """Downgrading below active RC base requires explicit confirm_downgrade."""
    with pytest.raises(ValueError, match="confirm_downgrade"):
        sv.resolve_target_version(
            latest_stable="v0.5.9",
            active_rc_tag="v0.6.0rc1",
            cumulative_prs=[],
            draft_override="0.5.10",
            confirm_downgrade=False,
        )

    confirmed = sv.resolve_target_version(
        latest_stable="v0.5.9",
        active_rc_tag="v0.6.0rc1",
        cumulative_prs=[],
        draft_override="0.5.10",
        confirm_downgrade=True,
    )
    assert confirmed.resolved == "0.5.10"
    assert confirmed.next_rc_tag == "v0.5.10rc1"
    assert confirmed.target_changed is True


# ---------------------------------------------------------------------------
# 2. Cycle planning & manifest parsing
# ---------------------------------------------------------------------------


def test_plan_rc_cycle_decisions() -> None:
    """plan_rc_cycle handles skip, cut, frozen, and unfinished stable hold."""
    tags = {"v0.5.9": SHA_A, "v0.5.10rc1": SHA_B}

    skipped = sv.plan_rc_cycle(
        latest_stable="v0.5.9",
        dev_head_sha=SHA_B,
        active_rc_tag="v0.5.10rc1",
        active_rc_sha=SHA_B,
        cumulative_prs=[],
        tags=tags,
    )
    assert skipped.decision == "SKIP_NO_CHANGES"
    assert skipped.should_cut_rc is False

    cut = sv.plan_rc_cycle(
        latest_stable="v0.5.9",
        dev_head_sha=SHA_C,
        active_rc_tag="v0.5.10rc1",
        active_rc_sha=SHA_B,
        cumulative_prs=[],
        tags=tags,
    )
    assert cut.decision == "CUT_RC"
    assert cut.should_cut_rc is True
    assert cut.next_rc_tag == "v0.5.10rc2"

    frozen = sv.plan_rc_cycle(
        latest_stable="v0.5.9",
        dev_head_sha=SHA_C,
        active_rc_tag="v0.5.10rc1",
        active_rc_sha=SHA_B,
        cumulative_prs=[],
        tags=tags,
        frozen=True,
    )
    assert frozen.decision == "FROZEN"
    assert frozen.should_cut_rc is False

    partial_draft = {
        "id": 99,
        "draft": True,
        "tag_name": "v0.5.10",
        "body": _make_draft_body(
            version="0.5.10", rc_tag="v0.5.10rc1", state="STABLE_PARTIAL"
        ),
    }
    held = sv.plan_rc_cycle(
        latest_stable="v0.5.9",
        dev_head_sha=SHA_C,
        active_rc_tag="v0.5.10rc1",
        active_rc_sha=SHA_B,
        cumulative_prs=[],
        tags=tags,
        draft_release=partial_draft,
    )
    assert held.decision == "HOLD_STABLE_RECOVERY"
    assert held.should_cut_rc is False


def test_parse_manifest_roundtrip_and_rejects_removed_states() -> None:
    """parse_manifest validates schema v1 and rejects unwired/corrupted states."""
    body = _make_draft_body(version="0.6.0", rc_tag="v0.6.0rc1", state="RC_ACTIVE")
    parsed = sv.parse_manifest(body)
    assert parsed is not None
    assert parsed["version"] == "0.6.0"
    assert parsed["state"] == "RC_ACTIVE"

    assert sv.parse_manifest("plain text without manifest") is None

    bad_state_body = body.replace('"RC_ACTIVE"', '"STABLE_VALIDATING"')
    with pytest.raises(ValueError, match="Unknown release manifest state"):
        sv.parse_manifest(bad_state_body)

    bad_frozen_body = body.replace('"RC_ACTIVE"', '"FROZEN"')
    with pytest.raises(ValueError, match="Unknown release manifest state"):
        sv.parse_manifest(bad_frozen_body)


# ---------------------------------------------------------------------------
# 3. RC gate: missing -> WAIT, skipped -> PASS, timeout=9000s
# ---------------------------------------------------------------------------


def test_evaluate_rc_gate_missing_waits_skipped_passes_and_timeout() -> None:
    """Missing checks WAIT until 9000s timeout; skipped checks pass with warning."""
    assert gates.DEFAULT_RC_WAIT_TIMEOUT_SEC == 9000
    assert cli.STABLE_PUBLISH_WAIT_SEC == 18000
    assert gates.DEFAULT_REQUIRED_RC_CHECKS == (
        "Build main / Build artifacts (amd64)",
        "Run code quality checks / Check code quality",
    )
    checks = list(gates.DEFAULT_REQUIRED_RC_CHECKS)

    # Missing check immediately after merge -> WAIT, not BLOCK
    waiting = gates.evaluate_rc_gate(
        ci_results={},
        required_checks=checks,
        expected_sha=SHA_B,
        wait_elapsed_sec=0,
    )
    assert waiting.verdict == "WAIT"
    assert waiting.passed is False
    assert waiting.blockers == []

    # Missing check after timeout -> BLOCK
    timed_out = gates.evaluate_rc_gate(
        ci_results={},
        required_checks=checks,
        expected_sha=SHA_B,
        wait_elapsed_sec=9000,
    )
    assert timed_out.verdict == "BLOCK"
    assert timed_out.passed is False
    assert len(timed_out.blockers) == len(checks)

    # Skipped check (e.g. docs-only commit) -> PASS with warning
    skipped = gates.evaluate_rc_gate(
        ci_results={
            checks[0]: {"status": "skipped", "sha": SHA_B},
            checks[1]: {"status": "success", "sha": SHA_B},
        },
        required_checks=checks,
        expected_sha=SHA_B,
    )
    assert skipped.verdict == "PASS"
    assert skipped.passed is True
    assert skipped.details["checks"][checks[0]] == "SKIPPED"
    assert skipped.warnings

    # Failure -> immediate BLOCK
    failed = gates.evaluate_rc_gate(
        ci_results={
            checks[0]: {"status": "failure", "sha": SHA_B},
            checks[1]: {"status": "success", "sha": SHA_B},
        },
        required_checks=checks,
        expected_sha=SHA_B,
    )
    assert failed.verdict == "BLOCK"
    assert failed.passed is False


# ---------------------------------------------------------------------------
# 4. Promotion validation & newest RC consistency
# ---------------------------------------------------------------------------


def test_validate_promotion_candidate_requires_newest_rc() -> None:
    """promote_stable rejects candidates that are not the newest RC tag."""
    manifest = {
        "schema_version": 1,
        "state": "RC_ACTIVE",
        "version": "0.6.0",
        "candidate": {"tag": "v0.6.0rc1", "source_sha": SHA_B},
    }
    res = sv.validate_promotion_candidate(
        action="promote_stable",
        candidate_rc_tag="v0.6.0rc1",
        approved_sha=SHA_B,
        rc_tag_sha=SHA_B,
        draft_target_version="0.6.0",
        latest_stable="v0.5.9",
        trusted_branch_contains_sha=True,
        manifest=manifest,
        newest_rc_tag="v0.6.0rc2",
    )
    assert res.valid is False
    assert any("not the newest RC tag" in e for e in res.errors)

    ok = sv.validate_promotion_candidate(
        action="promote_stable",
        candidate_rc_tag="v0.6.0rc1",
        approved_sha=SHA_B,
        rc_tag_sha=SHA_B,
        draft_target_version="0.6.0",
        latest_stable="v0.5.9",
        trusted_branch_contains_sha=True,
        manifest=manifest,
        newest_rc_tag="v0.6.0rc1",
    )
    assert ok.valid is True


# ---------------------------------------------------------------------------
# 5. Core targets vs optional vendor failure warning
# ---------------------------------------------------------------------------


def test_core_publish_success_allows_optional_vendor_failure_as_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optional vendor job failures warn instead of failing publish_ok."""
    core_jobs = [
        {
            "name": name,
            "status": "completed",
            "conclusion": "success",
            "html_url": f"https://github.com/LMCache/LMCache/actions/runs/1/jobs/{i}",
        }
        for i, name in enumerate(sorted(cli.CORE_PUBLISH_JOB_NAMES), start=1)
    ]
    vendor_failure = {
        "name": "Build ROCm",
        "status": "completed",
        "conclusion": "failure",
        "html_url": "https://github.com/LMCache/LMCache/actions/runs/1/jobs/99",
    }
    monkeypatch.setattr(
        gh, "list_run_jobs", lambda repo, run_id: core_jobs + [vendor_failure]
    )

    run_obj = {
        "id": 1,
        "status": "completed",
        "conclusion": "failure",
        "head_branch": "v0.6.0",
        "run_attempt": 1,
    }
    publish_ok, warnings, fail_note = cli.evaluate_core_publish_success(
        repo="LMCache/LMCache",
        run_obj=run_obj,
        stable_tag="v0.6.0",
        min_attempt=1,
        sha_gate_passed=True,
    )
    assert publish_ok is True
    assert fail_note == ""
    assert any("Build ROCm" in w for w in warnings)

    # Now fail a core job -> publish_ok must be False
    broken_jobs = [dict(j) for j in core_jobs]
    broken_jobs[0]["conclusion"] = "failure"
    monkeypatch.setattr(gh, "list_run_jobs", lambda repo, run_id: broken_jobs)
    publish_ok_bad, _, fail_note_bad = cli.evaluate_core_publish_success(
        repo="LMCache/LMCache",
        run_obj=run_obj,
        stable_tag="v0.6.0",
        min_attempt=1,
        sha_gate_passed=True,
    )
    assert publish_ok_bad is False
    assert "Core publish job(s) failed" in fail_note_bad


# ---------------------------------------------------------------------------
# 6. AI summary URL & @mention sanitization + paged PR listing (no N+1)
# ---------------------------------------------------------------------------


def test_sanitize_ai_summary_strips_urls_and_mentions() -> None:
    """AI summary strips markdown links, bare URLs, and @mentions."""
    raw = (
        "Highlights by @attacker and @org/team: see [click](https://evil.example/x) "
        "and https://phish.example/y or www.bad.example/z (#42)."
    )
    cleaned = notes.sanitize_ai_summary(raw)
    assert "@attacker" not in cleaned
    assert "@org/team" not in cleaned
    assert "https://" not in cleaned
    assert "www.bad.example" not in cleaned
    assert "click" in cleaned
    assert "#42" in cleaned


def test_list_merged_prs_in_range_uses_paged_pulls_not_per_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """list_merged_prs_in_range uses paged pulls endpoint instead of N+1."""
    called_endpoints: list[str] = []

    monkeypatch.setattr(gh, "list_commit_shas_in_range", lambda b, h: [SHA_C, SHA_B])
    monkeypatch.setattr(gh, "_commit_timestamp_utc", lambda sha: None)

    def _fake_gh_json(args: list[str], **kwargs: Any) -> Any:
        called_endpoints.append(args[-1])
        return [
            {
                "number": 50,
                "title": "feat: add X",
                "labels": [{"name": "enhancement"}],
                "user": {"login": "alice"},
                "body": "",
                "merged_at": "2026-04-10T00:00:00Z",
                "updated_at": "2026-04-10T00:00:00Z",
                "merge_commit_sha": SHA_C,
            },
            {
                "number": 49,
                "title": "closed unmerged",
                "labels": [],
                "user": {"login": "bob"},
                "body": "",
                "merged_at": None,
                "updated_at": "2026-04-09T00:00:00Z",
                "merge_commit_sha": SHA_B,
            },
        ]

    monkeypatch.setattr(gh, "run_gh_json", _fake_gh_json)
    prs = gh.list_merged_prs_in_range("LMCache/LMCache", "v0.5.9", SHA_C)
    assert len(prs) == 1
    assert prs[0]["number"] == 50
    assert len(called_endpoints) == 1
    assert (
        "pulls?state=closed&base=dev&sort=updated&direction=desc"
        in (called_endpoints[0])
    )
    assert "commits/" not in called_endpoints[0]


# ---------------------------------------------------------------------------
# 7. Plan-to-Act Gap Tests (Major #5)
# ---------------------------------------------------------------------------


def test_plan_to_act_gap_promotion_refuses_changed_draft_or_release_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Promotion refuses when Draft candidate or release_id changes after plan."""
    monkeypatch.setattr(gh, "is_ancestor", lambda sha, ref: True)
    tags = {"v0.5.9": SHA_A, "v0.6.0rc1": SHA_B, "v0.6.0rc2": SHA_C}

    # Case A: release_id changed between plan (101) and stable-promote (202)
    releases_new_id = [
        {"id": 1, "draft": False, "prerelease": False, "tag_name": "v0.5.9"},
        {
            "id": 202,
            "draft": True,
            "prerelease": False,
            "tag_name": "v0.6.0",
            "body": _make_draft_body(
                version="0.6.0", rc_tag="v0.6.0rc1", source_sha=SHA_B, release_id="202"
            ),
        },
    ]
    with pytest.raises(ValueError, match="Target release changed or disappeared"):
        cli.resolve_and_validate_promotion(
            repo="LMCache/LMCache",
            mode="promote_stable",
            candidate_rc_tag="v0.6.0rc1",
            approved_sha=SHA_B,
            tags=tags,
            releases=releases_new_id,
            latest_stable="v0.5.9",
            expected_release_id="101",
            newest_rc_tag="v0.6.0rc1",
        )

    # Case B: Draft candidate updated to v0.6.0rc2 after v0.6.0rc1 was planned
    releases_new_cand = [
        {"id": 1, "draft": False, "prerelease": False, "tag_name": "v0.5.9"},
        {
            "id": 101,
            "draft": True,
            "prerelease": False,
            "tag_name": "v0.6.0",
            "body": _make_draft_body(
                version="0.6.0", rc_tag="v0.6.0rc2", source_sha=SHA_C, release_id="101"
            ),
        },
    ]
    _, _, _, _, val = cli.resolve_and_validate_promotion(
        repo="LMCache/LMCache",
        mode="promote_stable",
        candidate_rc_tag="v0.6.0rc1",
        approved_sha=SHA_B,
        tags=tags,
        releases=releases_new_cand,
        latest_stable="v0.5.9",
        expected_release_id="101",
        newest_rc_tag="v0.6.0rc2",
    )
    assert val.valid is False
    assert any("Stale candidate" in e for e in val.errors)


def test_plan_to_act_gap_rc_publish_refuses_when_check_fails_under_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """rc-publish re-evaluates CI under lock and refuses if a check failed."""
    notes_file = tmp_path / "release_notes.json"
    notes_file.write_text(
        json.dumps({"target_sha": SHA_B, "rc_notes": "rc", "stable_notes": "stable"}),
        encoding="utf-8",
    )
    summary_file = tmp_path / "summary.md"

    monkeypatch.setenv("GH_TOKEN", "bot-token")
    monkeypatch.setenv("GITHUB_REPOSITORY", "LMCache/LMCache")
    monkeypatch.setenv("EVENT_NAME", "schedule")
    monkeypatch.setenv("NEXT_RC_TAG", "v0.5.10rc1")
    monkeypatch.setenv("TARGET_VERSION", "0.5.10")
    monkeypatch.setenv("TARGET_SHA", SHA_B)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    monkeypatch.delenv("RC_REQUIRED_CHECKS", raising=False)

    monkeypatch.setattr(gh, "is_ancestor", lambda sha, ref: True)
    monkeypatch.setattr(gh, "list_tags", lambda: {"v0.5.9": SHA_A})
    monkeypatch.setattr(
        gh,
        "list_releases",
        lambda repo: [
            {"id": 1, "draft": False, "prerelease": False, "tag_name": "v0.5.9"}
        ],
    )
    monkeypatch.setattr(
        reg,
        "probe_pypi_versions",
        lambda pkg: reg.PyPIVersionsProbe(
            status=reg.RegistryStatus.PRESENT, versions=["0.5.9"]
        ),
    )
    monkeypatch.setattr(gh, "list_open_release_trackers", lambda repo, lbl: [])
    # Required check started failing after plan completed
    checks = list(gates.DEFAULT_REQUIRED_RC_CHECKS)
    monkeypatch.setattr(
        gh,
        "collect_ci_results",
        lambda repo, sha, *, strict_rc: {
            checks[0]: {"status": "failure", "sha": SHA_B},
            checks[1]: {"status": "success", "sha": SHA_B},
        },
    )

    create_called = False

    def _forbid_create(*args: Any, **kwargs: Any) -> Any:
        nonlocal create_called
        create_called = True
        raise AssertionError("create_release must not be called when gate fails")

    monkeypatch.setattr(gh, "create_release", _forbid_create)

    rc = cli.cmd_publish_rc(notes_in=notes_file)
    assert rc == 1
    assert create_called is False
    assert "RC Blocked" in summary_file.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 8. Registry UNKNOWN in plan warns instead of failing; tracker closed on bump
# ---------------------------------------------------------------------------


def test_plan_warns_on_registry_unknown_instead_of_failing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Unreachable PyPI/Docker during plan logs a warning and exits 0."""
    plan_file = tmp_path / "plan.json"
    prs_file = tmp_path / "prs.json"
    summary_file = tmp_path / "summary.md"

    monkeypatch.setenv("GITHUB_REPOSITORY", "LMCache/LMCache")
    monkeypatch.setenv("EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("INPUT_ACTION", "dry_run")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    monkeypatch.delenv("RC_REQUIRED_CHECKS", raising=False)

    monkeypatch.setattr(gh, "run_git", lambda args: SHA_B)
    monkeypatch.setattr(gh, "is_ancestor", lambda sha, ref: True)
    monkeypatch.setattr(gh, "list_tags", lambda: {"v0.5.9": SHA_A})
    monkeypatch.setattr(
        gh,
        "list_releases",
        lambda repo: [
            {"id": 1, "draft": False, "prerelease": False, "tag_name": "v0.5.9"}
        ],
    )
    monkeypatch.setattr(gh, "list_open_release_trackers", lambda repo, lbl: [])
    monkeypatch.setattr(
        reg,
        "probe_pypi_versions",
        lambda pkg: reg.PyPIVersionsProbe(
            status=reg.RegistryStatus.UNKNOWN, error="timeout"
        ),
    )
    monkeypatch.setattr(gh, "list_merged_prs_in_range", lambda *a, **kw: [])
    checks = list(gates.DEFAULT_REQUIRED_RC_CHECKS)
    monkeypatch.setattr(
        gh,
        "collect_ci_results",
        lambda repo, sha, *, strict_rc: {
            c: {"status": "success", "sha": SHA_B} for c in checks
        },
    )

    rc = cli.cmd_plan(plan_out=plan_file, prs_out=prs_file)
    assert rc == 0
    assert "Registry Probe Warnings" in summary_file.read_text(encoding="utf-8")


def test_publish_rc_closes_superseded_tracker_and_avoids_git_tag_push(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """rc-publish closes old tracker on version bump and creates tag via API."""
    notes_file = tmp_path / "release_notes.json"
    notes_file.write_text(
        json.dumps(
            {"target_sha": SHA_B, "rc_notes": "rc notes", "stable_notes": "stable"}
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("GH_TOKEN", "bot-token")
    monkeypatch.setenv("GITHUB_REPOSITORY", "LMCache/LMCache")
    monkeypatch.setenv("EVENT_NAME", "schedule")
    monkeypatch.setenv("NEXT_RC_TAG", "v0.6.0rc1")
    monkeypatch.setenv("TARGET_VERSION", "0.6.0")
    monkeypatch.setenv("TARGET_SHA", SHA_B)
    monkeypatch.delenv("RC_REQUIRED_CHECKS", raising=False)

    monkeypatch.setattr(gh, "is_ancestor", lambda sha, ref: True)
    monkeypatch.setattr(gh, "list_tags", lambda: {"v0.5.9": SHA_A})
    monkeypatch.setattr(
        gh,
        "list_releases",
        lambda repo: [
            {"id": 1, "draft": False, "prerelease": False, "tag_name": "v0.5.9"}
        ],
    )
    monkeypatch.setattr(
        reg,
        "probe_pypi_versions",
        lambda pkg: reg.PyPIVersionsProbe(
            status=reg.RegistryStatus.PRESENT, versions=["0.5.9"]
        ),
    )
    checks = list(gates.DEFAULT_REQUIRED_RC_CHECKS)
    monkeypatch.setattr(
        gh,
        "collect_ci_results",
        lambda repo, sha, *, strict_rc: {
            c: {"status": "success", "sha": SHA_B} for c in checks
        },
    )
    monkeypatch.setattr(gh, "tag_sha", lambda tag: None)
    monkeypatch.setattr(
        gh,
        "run_git",
        lambda args: (_ for _ in ()).throw(
            AssertionError(f"git command should not run during publish-rc: {args}")
        ),
    )

    created_releases: list[dict[str, Any]] = []

    def _fake_create(repo: str, payload: dict[str, Any]) -> dict[str, Any]:
        created_releases.append(payload)
        return {"id": 500 + len(created_releases), "body": payload.get("body", "")}

    monkeypatch.setattr(gh, "create_release", _fake_create)
    monkeypatch.setattr(gh, "patch_release", lambda repo, rid, payload: {"id": rid})
    monkeypatch.setattr(
        gh,
        "list_open_release_trackers",
        lambda repo, lbl: [
            {"number": 77, "title": "[Release] v0.5.10", "state": "open", "labels": []}
        ],
    )
    closed_issues: list[tuple[int | str, bool]] = []
    monkeypatch.setattr(
        gh,
        "comment_release_tracker",
        lambda repo, num, body, close=False: closed_issues.append((num, close)),
    )
    monkeypatch.setattr(gh, "upsert_release_tracker", lambda *a, **kw: {"number": 88})

    rc = cli.cmd_publish_rc(notes_in=notes_file)
    assert rc == 0
    # First create_release is the RC pre-release (creates tag atomically)
    assert created_releases[0]["tag_name"] == "v0.6.0rc1"
    assert created_releases[0]["target_commitish"] == SHA_B
    assert created_releases[0]["prerelease"] is True
    assert closed_issues == [(77, True)]


def test_release_target_base_version_ignores_untagged_draft_placeholder() -> None:
    """Draft releases use GitHub's 'untagged-<hex>' tag_name; read name/manifest."""
    draft_with_name = {
        "tag_name": "untagged-631bf4e3e630f9222e20",
        "name": "v0.5.10",
        "draft": True,
        "body": "",
    }
    assert cli._release_target_base_version(draft_with_name) == "0.5.10"

    draft_manifest_only = {
        "tag_name": "untagged-deadbeef",
        "name": "",
        "draft": True,
        "body": sv.render_manifest(
            {
                "schema_version": 1,
                "version": "0.6.0",
                "state": "RC_ACTIVE",
            }
        ),
    }
    assert cli._release_target_base_version(draft_manifest_only) == "0.6.0"


# ---------------------------------------------------------------------------
# 9. Round 2/3 contract and regression tests
# ---------------------------------------------------------------------------


def test_evaluate_rc_gate_skipped_reusable_workflow_parent_jobs() -> None:
    """Skipped parent passes only when Detect changes succeeded on the same SHA."""
    checks = list(gates.DEFAULT_REQUIRED_RC_CHECKS)
    build_child, quality_child = checks

    # Both parent skipped + Detect changes success on same SHA -> PASS with warning
    passed = gates.evaluate_rc_gate(
        ci_results={
            "Detect changes": {"status": "success", "sha": SHA_B},
            "Build main": {"status": "skipped", "sha": SHA_B},
            quality_child: {"status": "success", "sha": SHA_B},
        },
        required_checks=checks,
        expected_sha=SHA_B,
    )
    assert passed.verdict == "PASS"
    assert passed.passed is True
    assert passed.details["checks"][build_child] == "SKIPPED"
    assert passed.details["checks"][quality_child] == "PASS"
    assert any("Build main" in w for w in passed.warnings)

    # Detect changes cancelled/failure/pending/missing or wrong SHA -> NOT PASS
    for bad_detect in (
        {"status": "cancelled", "sha": SHA_B},
        {"status": "failure", "sha": SHA_B},
        {"status": "pending", "sha": SHA_B},
        {"status": "success", "sha": SHA_C},
        None,
    ):
        ci_results: dict[str, Any] = {
            "Build main": {"status": "skipped", "sha": SHA_B},
            quality_child: {"status": "success", "sha": SHA_B},
        }
        if bad_detect is not None:
            ci_results["Detect changes"] = bad_detect
        res = gates.evaluate_rc_gate(
            ci_results=ci_results,
            required_checks=checks,
            expected_sha=SHA_B,
        )
        assert res.verdict != "PASS", f"Expected non-PASS for {bad_detect}"
        assert res.passed is False
        assert res.details["checks"][build_child] == "WAIT"


def test_resume_stable_clean_body_without_draft_control_markers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """resume_stable on a published release without Draft markers uses clean body."""
    manifest = {
        "schema_version": 1,
        "release_id": "404",
        "state": "STABLE_PARTIAL",
        "version": "0.6.0",
        "previous_stable": "0.5.9",
        "publish_run_id": "999",
        "candidate": {
            "tag": "v0.6.0rc1",
            "source_sha": SHA_B,
            "approved_sha": SHA_B,
            "frozen": False,
        },
        "artifacts": {},
        "publication": {},
    }
    clean_published_body = cli._render_stable_release_body(
        "## Generated Release Notes\n- Change (#1)",
        manifest,
    )
    assert "<!-- RELEASE_CONTROL_START -->" not in clean_published_body

    published_rel = {
        "id": 404,
        "draft": False,
        "prerelease": False,
        "tag_name": "v0.6.0",
        "name": "v0.6.0",
        "body": clean_published_body,
    }
    patched_payloads: list[dict[str, Any]] = []

    monkeypatch.setenv("GH_TOKEN", "bot-token")
    monkeypatch.setenv("GITHUB_REPOSITORY", "LMCache/LMCache")
    monkeypatch.setenv("MODE", "resume_stable")
    monkeypatch.setenv("ACTOR", "maintainer")
    monkeypatch.setenv("CANDIDATE_RC_TAG", "v0.6.0rc1")
    monkeypatch.setenv("APPROVED_SHA", SHA_B)
    monkeypatch.setenv("EXPECTED_RELEASE_ID", "404")

    monkeypatch.setattr(cli, "_require_maintainer_actor", lambda *a: None)
    monkeypatch.setattr(
        gh,
        "list_tags",
        lambda: {"v0.5.9": SHA_A, "v0.6.0rc1": SHA_B, "v0.6.0": SHA_B},
    )
    monkeypatch.setattr(gh, "list_releases", lambda repo: [published_rel])
    monkeypatch.setattr(gh, "is_ancestor", lambda sha, ref: True)
    monkeypatch.setattr(gh, "tag_sha", lambda tag: SHA_B)
    monkeypatch.setattr(gh, "get_remote_commit_sha", lambda repo, ref: SHA_B)
    monkeypatch.setattr(
        cli,
        "_resume_preflight",
        lambda **kw: (True, 1, "999"),
    )

    def _fake_patch(repo: str, rid: str, payload: dict[str, Any]) -> dict[str, Any]:
        patched_payloads.append(payload)
        return {"id": rid, **payload}

    monkeypatch.setattr(gh, "patch_release", _fake_patch)
    monkeypatch.setattr(
        cli,
        "_publish_stable_release_atomically",
        lambda **kw: ("404", False),
    )
    monkeypatch.setattr(
        cli,
        "_verify_and_finalize_stable_publish",
        lambda **kw: 0,
    )

    rc = cli.cmd_promote_stable(notes_in=tmp_path / "unused_notes.json")
    assert rc == 0
    assert len(patched_payloads) == 1
    assert "<!-- RELEASE_CONTROL_START -->" not in patched_payloads[0]["body"]
    assert '"STABLE_PUBLISHING"' in patched_payloads[0]["body"]


def test_confirmed_downgrade_vs_stale_draft_in_promotion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale v0.5.10rc1 is rejected without confirmed_downgrade, allowed with it."""
    monkeypatch.setattr(gh, "is_ancestor", lambda sha, ref: True)
    tags = {"v0.5.9": SHA_A, "v0.5.10rc1": SHA_B, "v0.6.0rc1": SHA_C}

    def _draft_release(
        *, confirmed_downgrade: bool, downgraded_from_rc_tag: str = ""
    ) -> dict[str, Any]:
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "release_id": "101",
            "state": "RC_ACTIVE",
            "version": "0.5.10",
            "previous_stable": "0.5.9",
            "confirmed_downgrade": confirmed_downgrade,
            "downgraded_from_rc_tag": downgraded_from_rc_tag,
            "candidate": {
                "tag": "v0.5.10rc1",
                "source_sha": SHA_B,
                "approved_sha": "",
                "frozen": False,
            },
            "artifacts": {},
            "publication": {},
        }
        return {
            "id": 101,
            "draft": True,
            "prerelease": False,
            "tag_name": "untagged-1234",
            "name": "v0.5.10",
            "body": notes.merge_draft_dashboard(
                existing_body=None,
                target_version="0.5.10",
                auto_notes="### Notes\n- Fix (#1)",
                auto_status="## Release Status\n- State: RC_ACTIVE",
                manifest_block=sv.render_manifest(manifest),
            ),
        }

    base_rel = {"id": 1, "draft": False, "prerelease": False, "tag_name": "v0.5.9"}

    _, _, _, _, stale_val = cli.resolve_and_validate_promotion(
        repo="LMCache/LMCache",
        mode="promote_stable",
        candidate_rc_tag="v0.5.10rc1",
        approved_sha=SHA_B,
        tags=tags,
        releases=[base_rel, _draft_release(confirmed_downgrade=False)],
        latest_stable="v0.5.9",
        expected_release_id="101",
        newest_rc_tag="v0.6.0rc1",
    )
    assert stale_val.valid is False
    assert any("not the newest RC tag" in e for e in stale_val.errors)

    _, _, _, _, confirmed_val = cli.resolve_and_validate_promotion(
        repo="LMCache/LMCache",
        mode="promote_stable",
        candidate_rc_tag="v0.5.10rc1",
        approved_sha=SHA_B,
        tags=tags,
        releases=[
            base_rel,
            _draft_release(
                confirmed_downgrade=True, downgraded_from_rc_tag="v0.6.0rc1"
            ),
        ],
        latest_stable="v0.5.9",
        expected_release_id="101",
        newest_rc_tag="v0.6.0rc1",
    )
    assert confirmed_val.valid is True

    for newer_rc in ("v0.6.0rc2", "v0.7.0rc1"):
        advanced_tags = {**tags, newer_rc: SHA_A}
        _, _, _, _, advanced_val = cli.resolve_and_validate_promotion(
            repo="LMCache/LMCache",
            mode="promote_stable",
            candidate_rc_tag="v0.5.10rc1",
            approved_sha=SHA_B,
            tags=advanced_tags,
            releases=[
                base_rel,
                _draft_release(
                    confirmed_downgrade=True, downgraded_from_rc_tag="v0.6.0rc1"
                ),
            ],
            latest_stable="v0.5.9",
            expected_release_id="101",
            newest_rc_tag=newer_rc,
        )
        assert advanced_val.valid is False
        assert any("not the newest RC tag" in e for e in advanced_val.errors)


def test_plan_context_and_removed_manifest_fields() -> None:
    """PlanContext exists and removed retry/revoked manifest fields are rejected."""
    assert hasattr(cli, "PlanContext")
    manifest = {
        "schema_version": 1,
        "release_id": "101",
        "state": "RC_ACTIVE",
        "version": "0.6.0",
        "previous_stable": "0.5.9",
        "candidate": {"tag": "v0.6.0rc1", "source_sha": SHA_B},
        "artifacts": {},
        "publication": {},
    }
    rendered = sv.render_manifest(manifest)
    for removed_key in ("retry_count", "max_retries", "revoked_candidates"):
        assert removed_key not in rendered


def test_publish_workflow_triggers_only_on_published_release() -> None:
    """publish.yml must trigger on release:published and not on push tags."""
    publish_yml = repo_path(".github", "workflows", "publish.yml")
    doc = yaml.safe_load(publish_yml.read_text(encoding="utf-8"))
    triggers = doc.get("on") if "on" in doc else doc.get(True)
    assert isinstance(triggers, dict)
    push_cfg = triggers.get("push", {})
    assert "tags" not in push_cfg
    assert "tags-ignore" not in push_cfg
    release_cfg = triggers.get("release", {})
    assert "published" in release_cfg.get("types", [])


def test_auto_release_workflow_concurrency_config() -> None:
    """rc-publish and stable-promote share the queued release concurrency lock."""
    auto_release_yml = repo_path(".github", "workflows", "auto_release.yml")
    doc = yaml.safe_load(auto_release_yml.read_text(encoding="utf-8"))
    jobs = doc["jobs"]
    expected = {
        "group": "release-${{ github.repository }}",
        "cancel-in-progress": False,
        "queue": "max",
    }
    assert jobs["rc-publish"]["concurrency"] == expected
    assert jobs["stable-promote"]["concurrency"] == expected


def test_resume_preflight_allows_finalize_on_optional_vendor_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real _resume_preflight allows finalizing when only optional vendor failed."""
    rerun_called = False
    monkeypatch.setattr(
        cli,
        "_probe_all_pypi_packages",
        lambda ver: (
            reg.RegistryStatus.PRESENT,
            {pkg: reg.RegistryStatus.PRESENT for pkg in cli.PYPI_RELEASE_PACKAGES},
        ),
    )
    monkeypatch.setattr(
        reg,
        "verify_docker_latest_parity",
        lambda repo, tag: (reg.RegistryStatus.PRESENT, "ok"),
    )
    monkeypatch.setattr(
        gh,
        "get_workflow_run_by_id",
        lambda repo, rid: {
            "id": 46877665948,
            "event": "release",
            "head_branch": "v0.5.9",
            "head_sha": SHA_B,
            "path": ".github/workflows/publish.yml",
            "status": "completed",
            "conclusion": "failure",
            "run_attempt": 1,
        },
    )
    core_jobs = [
        {"name": name, "conclusion": "success", "html_url": ""}
        for name in sorted(cli.CORE_PUBLISH_JOB_NAMES)
    ]
    core_jobs.append(
        {
            "name": "Build MUSA",
            "conclusion": "failure",
            "html_url": "https://example.invalid/musa",
        }
    )
    monkeypatch.setattr(gh, "list_run_jobs", lambda repo, rid: core_jobs)

    def _fail_rerun(repo: str, rid: int | str) -> None:
        nonlocal rerun_called
        rerun_called = True

    monkeypatch.setattr(gh, "rerun_failed_jobs", _fail_rerun)
    pub_manifest: dict[str, Any] = {"publication": {}}
    ok, min_attempt, saved_run_id = cli._resume_preflight(
        repo="LMCache/LMCache",
        stable_tag="v0.5.9",
        target_version="0.5.9",
        approved_sha=SHA_B,
        existing_stable_sha=SHA_B,
        manifest={"state": "STABLE_PARTIAL"},
        pub_manifest=pub_manifest,
        saved_run_id="46877665948",
    )
    assert ok is True
    assert min_attempt == 1
    assert saved_run_id == "46877665948"
    assert rerun_called is False
    assert pub_manifest["warnings"]
    assert "Build MUSA" in pub_manifest["warnings"][0]


def test_collect_ci_results_isolates_workflow_and_latest_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC gate isolates publish.yml suite and lets newer cancelled beat success."""

    def _fake_gh_json(args: list[str]) -> Any:
        endpoint = args[-1]
        if "actions/runs?" in endpoint:
            return [
                {
                    "workflow_runs": [
                        {
                            "id": 1001,
                            "run_attempt": 1,
                            "check_suite_id": 5001,
                            "path": ".github/workflows/publish.yml",
                            "event": "push",
                            "head_branch": "dev",
                        },
                        {
                            "id": 2002,
                            "run_attempt": 1,
                            "check_suite_id": 6002,
                            "path": ".github/workflows/operator_ci.yml",
                            "event": "push",
                            "head_branch": "dev",
                        },
                    ]
                }
            ]
        if "check-runs?" in endpoint:
            return [
                {
                    "check_runs": [
                        {
                            "id": 1,
                            "name": "Detect changes",
                            "conclusion": "success",
                            "head_sha": SHA_B,
                            "started_at": "2026-01-01T00:00:00Z",
                            "completed_at": "2026-01-01T00:01:00Z",
                            "check_suite": {"id": 5001},
                        },
                        {
                            "id": 2,
                            "name": "Detect changes",
                            "conclusion": "cancelled",
                            "head_sha": SHA_B,
                            "started_at": "2026-01-01T00:02:00Z",
                            "completed_at": "2026-01-01T00:03:00Z",
                            "check_suite": {"id": 5001},
                        },
                        {
                            "id": 3,
                            "name": "Detect changes",
                            "conclusion": "success",
                            "head_sha": SHA_B,
                            "started_at": "2026-01-01T00:04:00Z",
                            "completed_at": "2026-01-01T00:05:00Z",
                            "check_suite": {"id": 6002},
                        },
                        {
                            "id": 4,
                            "name": "Build main",
                            "conclusion": "skipped",
                            "head_sha": SHA_B,
                            "started_at": "2026-01-01T00:02:00Z",
                            "completed_at": "2026-01-01T00:03:00Z",
                            "check_suite": {"id": 5001},
                        },
                    ]
                }
            ]
        return {"statuses": []}

    monkeypatch.setattr(gh, "run_gh_json", _fake_gh_json)
    ci_map = gh.collect_ci_results("LMCache/LMCache", SHA_B)
    assert ci_map["Detect changes"]["status"] == "cancelled"
    assert ci_map["Detect changes"]["run_id"] == "1001"
    assert ci_map["Detect changes"]["run_attempt"] == "1"
    res_cancelled = gates.evaluate_rc_gate(
        ci_results=ci_map,
        required_checks=["Build main / Build artifacts (amd64)"],
        expected_sha=SHA_B,
    )
    assert res_cancelled.verdict != "PASS"

    res_diff_suite = gates.evaluate_rc_gate(
        ci_results={
            "Detect changes": {
                "status": "success",
                "sha": SHA_B,
                "check_suite_id": "6002",
                "run_id": "2002",
            },
            "Build main": {
                "status": "skipped",
                "sha": SHA_B,
                "check_suite_id": "5001",
                "run_id": "1001",
            },
        },
        required_checks=["Build main / Build artifacts (amd64)"],
        expected_sha=SHA_B,
    )
    assert res_diff_suite.verdict != "PASS"

    res_same_suite = gates.evaluate_rc_gate(
        ci_results={
            "Detect changes": {
                "status": "success",
                "sha": SHA_B,
                "check_suite_id": "5001",
                "run_id": "1001",
            },
            "Build main": {
                "status": "skipped",
                "sha": SHA_B,
                "check_suite_id": "5001",
                "run_id": "1001",
            },
        },
        required_checks=["Build main / Build artifacts (amd64)"],
        expected_sha=SHA_B,
    )
    assert res_same_suite.verdict == "PASS"
    assert res_same_suite.warnings


@pytest.mark.parametrize("newer_status", ["queued", "in_progress"])
def test_collect_ci_results_newer_incomplete_overrides_older_success(
    monkeypatch: pytest.MonkeyPatch, newer_status: str
) -> None:
    """Newer queued/in_progress check run overrides older completed success."""

    def _fake_gh_json(args: list[str]) -> Any:
        endpoint = args[-1]
        if "actions/runs?" in endpoint:
            return [
                {
                    "workflow_runs": [
                        {
                            "id": 3001,
                            "run_attempt": 2,
                            "check_suite_id": 7001,
                            "path": ".github/workflows/publish.yml",
                            "event": "push",
                            "head_branch": "dev",
                        }
                    ]
                }
            ]
        if "check-runs?" in endpoint:
            return [
                {
                    "check_runs": [
                        {
                            "id": 10,
                            "name": "Build main / Build artifacts (amd64)",
                            "status": "completed",
                            "conclusion": "success",
                            "head_sha": SHA_B,
                            "started_at": "2026-01-01T00:00:00Z",
                            "completed_at": "2026-01-01T00:05:00Z",
                            "check_suite": {"id": 7001},
                        },
                        {
                            "id": 20,
                            "name": "Build main / Build artifacts (amd64)",
                            "status": newer_status,
                            "conclusion": None,
                            "head_sha": SHA_B,
                            "started_at": "2026-01-01T00:10:00Z",
                            "completed_at": None,
                            "check_suite": {"id": 7001},
                        },
                    ]
                }
            ]
        return {"statuses": []}

    monkeypatch.setattr(gh, "run_gh_json", _fake_gh_json)
    ci_map = gh.collect_ci_results("LMCache/LMCache", SHA_B)
    entry = ci_map["Build main / Build artifacts (amd64)"]
    assert entry["status"] == newer_status
    assert entry["run_id"] == "3001"
    assert entry["run_attempt"] == "2"


def test_collect_ci_results_scopes_dev_push_and_protects_from_legacy_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selects dev push publish.yml run over release run; legacy status no-overwrite."""

    def _fake_gh_json(args: list[str]) -> Any:
        endpoint = args[-1]
        if "actions/runs?" in endpoint:
            return [
                {
                    "workflow_runs": [
                        {
                            "id": 4001,
                            "run_attempt": 1,
                            "check_suite_id": 8001,
                            "path": ".github/workflows/publish.yml",
                            "event": "push",
                            "head_branch": "dev",
                        },
                        {
                            "id": 4002,
                            "run_attempt": 1,
                            "check_suite_id": 8002,
                            "path": ".github/workflows/publish.yml",
                            "event": "release",
                            "head_branch": "v0.5.9",
                        },
                    ]
                }
            ]
        if "check-runs?" in endpoint:
            return [
                {
                    "check_runs": [
                        {
                            "id": 100,
                            "name": "Build main / Build artifacts (amd64)",
                            "status": "completed",
                            "conclusion": "failure",
                            "head_sha": SHA_B,
                            "check_suite": {"id": 8001},
                        },
                        {
                            "id": 101,
                            "name": "Run code quality checks / Check code quality",
                            "status": "in_progress",
                            "conclusion": None,
                            "head_sha": SHA_B,
                            "check_suite": {"id": 8001},
                        },
                        {
                            "id": 200,
                            "name": "Build main / Build artifacts (amd64)",
                            "status": "completed",
                            "conclusion": "success",
                            "head_sha": SHA_B,
                            "check_suite": {"id": 8002},
                        },
                    ]
                }
            ]
        return {
            "statuses": [
                {
                    "context": "Build main / Build artifacts (amd64)",
                    "state": "success",
                },
                {
                    "context": "Run code quality checks / Check code quality",
                    "state": "success",
                },
                {
                    "context": "legacy/extra-check",
                    "state": "success",
                },
            ]
        }

    monkeypatch.setattr(gh, "run_gh_json", _fake_gh_json)
    ci_map = gh.collect_ci_results("LMCache/LMCache", SHA_B)
    build = ci_map["Build main / Build artifacts (amd64)"]
    assert build["status"] == "failure"
    assert build["run_id"] == "4001"
    assert build["check_suite_id"] == "8001"
    quality = ci_map["Run code quality checks / Check code quality"]
    assert quality["status"] == "in_progress"
    assert quality["run_id"] == "4001"
    assert ci_map["legacy/extra-check"]["status"] == "success"


def test_collect_ci_results_blocks_legacy_status_for_missing_scoped_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy statuses cannot satisfy absent default required/parent/detect checks."""

    def _fake_gh_json(args: list[str], *, input_payload: Any | None = None) -> Any:
        url = args[-1]
        if "/actions/runs?" in url:
            return [
                {
                    "workflow_runs": [
                        {
                            "id": 5001,
                            "run_attempt": 1,
                            "path": ".github/workflows/publish.yml",
                            "event": "push",
                            "head_branch": "dev",
                            "check_suite_id": 9001,
                        }
                    ]
                }
            ]
        if "/check-runs?" in url:
            return [{"check_runs": []}]
        return {
            "statuses": [
                {
                    "context": "Build main / Build artifacts (amd64)",
                    "state": "success",
                },
                {
                    "context": "Run code quality checks / Check code quality",
                    "state": "success",
                },
                {"context": "Build main", "state": "success"},
                {"context": "Run code quality checks", "state": "success"},
                {"context": "Detect changes", "state": "success"},
                {"context": "legacy/extra-check", "state": "success"},
            ]
        }

    monkeypatch.setattr(gh, "run_gh_json", _fake_gh_json)
    ci_map = gh.collect_ci_results("LMCache/LMCache", SHA_B)
    assert "Build main / Build artifacts (amd64)" not in ci_map
    assert "Run code quality checks / Check code quality" not in ci_map
    assert "Build main" not in ci_map
    assert "Run code quality checks" not in ci_map
    assert "Detect changes" not in ci_map
    assert ci_map["legacy/extra-check"]["status"] == "success"

    gate = gates.evaluate_rc_gate(
        ci_results=ci_map,
        required_checks=list(gates.DEFAULT_REQUIRED_RC_CHECKS),
        expected_sha=SHA_B,
        wait_elapsed_sec=0,
    )
    assert gate.verdict == "WAIT"


def test_orphan_stable_tag_recovery_with_rc_active_manifest() -> None:
    """resume_stable allows RC_ACTIVE manifest with empty approved_sha on orphan tag."""
    manifest = {
        "schema_version": 1,
        "release_id": "101",
        "state": sv.ReleaseState.RC_ACTIVE.value,
        "version": "0.6.0",
        "previous_stable": "0.5.9",
        "candidate": {
            "tag": "v0.6.0rc1",
            "source_sha": SHA_B,
            "approved_sha": "",
            "frozen": False,
        },
        "artifacts": {},
        "publication": {},
    }
    ok = sv.validate_promotion_candidate(
        action="resume_stable",
        candidate_rc_tag="v0.6.0rc1",
        approved_sha=SHA_B,
        rc_tag_sha=SHA_B,
        draft_target_version="0.6.0",
        latest_stable="v0.5.9",
        trusted_branch_contains_sha=True,
        existing_stable_tag_sha=SHA_B,
        manifest=manifest,
    )
    assert ok.valid is True

    no_tag = sv.validate_promotion_candidate(
        action="resume_stable",
        candidate_rc_tag="v0.6.0rc1",
        approved_sha=SHA_B,
        rc_tag_sha=SHA_B,
        draft_target_version="0.6.0",
        latest_stable="v0.5.9",
        trusted_branch_contains_sha=True,
        existing_stable_tag_sha=None,
        manifest=manifest,
    )
    assert no_tag.valid is False

    mismatch = sv.validate_promotion_candidate(
        action="resume_stable",
        candidate_rc_tag="v0.6.0rc1",
        approved_sha=SHA_B,
        rc_tag_sha=SHA_B,
        draft_target_version="0.6.0",
        latest_stable="v0.5.9",
        trusted_branch_contains_sha=True,
        existing_stable_tag_sha=SHA_C,
        manifest=manifest,
    )
    assert mismatch.valid is False

    source_mismatch_manifest = {
        **manifest,
        "candidate": {**manifest["candidate"], "source_sha": SHA_C},
    }
    source_mismatch = sv.validate_promotion_candidate(
        action="resume_stable",
        candidate_rc_tag="v0.6.0rc1",
        approved_sha=SHA_B,
        rc_tag_sha=SHA_B,
        draft_target_version="0.6.0",
        latest_stable="v0.5.9",
        trusted_branch_contains_sha=True,
        existing_stable_tag_sha=SHA_B,
        manifest=source_mismatch_manifest,
    )
    assert source_mismatch.valid is False

    for strict_state in (
        sv.ReleaseState.STABLE_PUBLISHING.value,
        sv.ReleaseState.STABLE_PARTIAL.value,
        sv.ReleaseState.STABLE_RELEASED.value,
    ):
        strict_manifest = {**manifest, "state": strict_state}
        strict_res = sv.validate_promotion_candidate(
            action="resume_stable",
            candidate_rc_tag="v0.6.0rc1",
            approved_sha=SHA_B,
            rc_tag_sha=SHA_B,
            draft_target_version="0.6.0",
            latest_stable="v0.5.9",
            trusted_branch_contains_sha=True,
            existing_stable_tag_sha=SHA_B,
            manifest=strict_manifest,
        )
        assert strict_res.valid is False
        assert any("approved_sha" in e for e in strict_res.errors)


def test_stable_publish_and_finalize_preserve_maintainer_notes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Manual Maintainer Notes survive initial publish and post-poll finalize."""
    draft_body = notes.merge_draft_dashboard(
        existing_body=None,
        target_version="0.6.0",
        auto_notes="### Notes\n- Auto change (#1)",
        auto_status="## Release Status\n- State: RC_ACTIVE",
        manifest_block=sv.render_manifest(
            {
                "schema_version": 1,
                "release_id": "500",
                "state": "STABLE_PUBLISHING",
                "version": "0.6.0",
                "previous_stable": "0.5.9",
                "candidate": {
                    "tag": "v0.6.0rc1",
                    "source_sha": SHA_B,
                    "approved_sha": SHA_B,
                },
                "artifacts": {},
                "publication": {},
            }
        ),
    ).replace(
        "<!-- Edit manual release notes below; "
        "automation will not overwrite this section. -->",
        "<!-- Edit manual release notes below; "
        "automation will not overwrite this section. -->\n"
        "Important upgrade caveat from maintainer.",
    )
    manual = cli._extract_maintainer_notes(draft_body)
    assert manual == "Important upgrade caveat from maintainer."

    patched_bodies: list[str] = []
    pub_manifest = {
        "schema_version": 1,
        "release_id": "500",
        "state": "STABLE_PUBLISHING",
        "version": "0.6.0",
        "previous_stable": "0.5.9",
        "candidate": {
            "tag": "v0.6.0rc1",
            "source_sha": SHA_B,
            "approved_sha": SHA_B,
        },
        "artifacts": {},
        "publication": {"pypi": True, "docker_latest": True},
    }
    monkeypatch.setattr(
        gh,
        "patch_release",
        lambda repo, rid, payload: patched_bodies.append(payload["body"]),
    )
    cli._publish_stable_release_atomically(
        repo="LMCache/LMCache",
        target_rel={"id": 500, "draft": True},
        rel_id="500",
        stable_tag="v0.6.0",
        target_version="0.6.0",
        approved_sha=SHA_B,
        notes_data={"stable_notes": "### Notes\n- Auto change (#1)"},
        pub_manifest=pub_manifest,
        maintainer_notes=manual,
    )
    assert "## Maintainer Notes" in patched_bodies[0]
    assert "Important upgrade caveat from maintainer." in patched_bodies[0]

    edited_during_poll = patched_bodies[0].replace(
        "Important upgrade caveat from maintainer.",
        "Updated manual note during polling.",
    )
    monkeypatch.setattr(
        gh,
        "get_release_by_id",
        lambda repo, rid: {"id": 500, "body": edited_during_poll},
    )
    monkeypatch.setattr(cli, "resolve_active_tracker", lambda *a, **kw: None)
    final_manifest = {**pub_manifest, "state": "STABLE_RELEASED"}
    cli._finalize_stable_release(
        repo="LMCache/LMCache",
        rel_id="500",
        stable_tag="v0.6.0",
        target_version="0.6.0",
        final_stable_sha=SHA_B,
        actual_build_sha=SHA_B,
        final_state="STABLE_RELEASED",
        publish_ok=True,
        pypi_status=reg.RegistryStatus.PRESENT,
        docker_status=reg.RegistryStatus.PRESENT,
        note="",
        vendor_warnings=[],
        notes_data={"stable_notes": "### Notes\n- Auto change (#1)"},
        pub_manifest=final_manifest,
    )
    assert "Updated manual note during polling." in patched_bodies[-1]
    assert '"STABLE_RELEASED"' in patched_bodies[-1]


def test_merge_draft_dashboard_updates_heading_on_version_change() -> None:
    """Upgrading target version updates the dashboard heading and keeps manual notes."""
    initial = notes.merge_draft_dashboard(
        existing_body=None,
        target_version="0.5.10",
        auto_notes="### Notes\n- Old",
        auto_status="## Release Status\n- State: RC_ACTIVE",
        manifest_block=sv.render_manifest(
            {
                "schema_version": 1,
                "release_id": "101",
                "state": "RC_ACTIVE",
                "version": "0.5.10",
                "previous_stable": "0.5.9",
                "candidate": {"tag": "v0.5.10rc1", "source_sha": SHA_B},
                "artifacts": {},
                "publication": {},
            }
        ),
    ).replace(
        "<!-- Edit manual release notes below; "
        "automation will not overwrite this section. -->",
        "Keep this maintainer note.",
    )
    updated = notes.merge_draft_dashboard(
        existing_body=initial,
        target_version="0.6.0",
        auto_notes="### Notes\n- New",
        auto_status="## Release Status\n- State: RC_ACTIVE",
        manifest_block=sv.render_manifest(
            {
                "schema_version": 1,
                "release_id": "101",
                "state": "RC_ACTIVE",
                "version": "0.6.0",
                "previous_stable": "0.5.9",
                "candidate": {"tag": "v0.6.0rc1", "source_sha": SHA_C},
                "artifacts": {},
                "publication": {},
            }
        ),
    )
    assert "# v0.6.0 — Release Candidate Dashboard" in updated
    assert "# v0.5.10 — Release Candidate Dashboard" not in updated
    assert "Keep this maintainer note." in updated


@pytest.mark.parametrize(
    "docs_only_head", [False, True], ids=["cancelled", "docs-skip"]
)
def test_rc_plan_pins_newest_passed_dev_and_notes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, docs_only_head: bool
) -> None:
    """Newer cancelled/skipped candidates cannot replace the newest checked SHA."""
    sha_d = "d" * 40
    head = sha_d if docs_only_head else SHA_C
    history = [sha_d, SHA_C, SHA_B, SHA_A] if docs_only_head else [SHA_C, SHA_B, SHA_A]
    monkeypatch.setenv("GITHUB_REPOSITORY", "LMCache/LMCache")
    monkeypatch.setenv("EVENT_NAME", "schedule")
    for name in ("INPUT_OVERRIDE", "INPUT_CONFIRM_DOWNGRADE", "RC_REQUIRED_CHECKS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        gh,
        "run_git",
        lambda args: "\n".join(history) if args[0] == "rev-list" else head,
    )
    monkeypatch.setattr(
        gh, "is_ancestor", lambda sha, ref: history.index(sha) >= history.index(ref)
    )
    monkeypatch.setattr(gh, "list_tags", lambda: {"v0.5.9": SHA_A})
    monkeypatch.setattr(
        gh,
        "list_releases",
        lambda repo: [
            {"id": 1, "draft": False, "prerelease": False, "tag_name": "v0.5.9"}
        ],
    )
    monkeypatch.setattr(gh, "list_open_release_trackers", lambda repo, label: [])
    monkeypatch.setattr(
        reg,
        "probe_pypi_versions",
        lambda pkg: reg.PyPIVersionsProbe(
            status=reg.RegistryStatus.PRESENT, versions=["0.5.9"]
        ),
    )
    observed: list[str] = []
    checks = list(gates.DEFAULT_REQUIRED_RC_CHECKS)

    def _checks(repo: str, sha: str, *, strict_rc: bool) -> dict[str, dict[str, str]]:
        assert strict_rc
        observed.append(sha)
        status = {sha_d: "skipped", SHA_C: "cancelled"}.get(sha, "success")
        return {
            checks[0]: {"status": status, "sha": sha},
            checks[1]: {"status": "success", "sha": sha},
        }

    ranges: list[tuple[str, str]] = []

    def _prs(
        repo: str, base: str, sha: str, *, pr_cache: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        ranges.append((base, sha))
        return [{"number": 42, "title": "Fix checked build", "labels": []}]

    monkeypatch.setattr(gh, "collect_ci_results", _checks)
    monkeypatch.setattr(gh, "list_merged_prs_in_range", _prs)
    plan_file, prs_file = tmp_path / "plan.json", tmp_path / "prs.json"

    assert cli.cmd_plan(plan_out=plan_file, prs_out=prs_file) == 0
    payload = json.loads(plan_file.read_text(encoding="utf-8"))
    assert payload["target_sha"] == SHA_B
    assert payload["next_rc_tag"] == "v0.5.10rc1"
    assert payload["should_cut_rc"] and payload["rc_gate_verdict"] == "PASS"
    assert ranges == [("v0.5.9", SHA_B), ("v0.5.9", SHA_B)]
    assert observed == history[:-1] + [SHA_B]


def test_rc_no_green_does_not_rewind_or_emit_a_candidate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The last passing SHA below the active release baseline is never a fallback."""
    collected: list[str] = []
    checks = list(gates.DEFAULT_REQUIRED_RC_CHECKS)
    monkeypatch.setattr(gh, "run_git", lambda args: "\n".join([SHA_C, SHA_B, SHA_A]))
    monkeypatch.setattr(gh, "is_ancestor", lambda base, sha: sha != SHA_A)
    monkeypatch.setattr(
        gh,
        "list_merged_prs_in_range",
        lambda *args, **kwargs: pytest.fail("no PR ranges without a qualifying source"),
    )
    monkeypatch.delenv("INPUT_OVERRIDE", raising=False)
    monkeypatch.delenv("INPUT_CONFIRM_DOWNGRADE", raising=False)

    def _ci(repo: str, sha: str, *, strict_rc: bool) -> dict[str, dict[str, str]]:
        assert strict_rc
        collected.append(sha)
        status = "success" if sha == SHA_A else "cancelled"
        return {c: {"status": status, "sha": sha} for c in checks}

    monkeypatch.setattr(gh, "collect_ci_results", _ci)
    ctx = cli._collect_rc_plan_and_prs(
        repo="LMCache/LMCache",
        dev_sha=SHA_C,
        latest_stable="v0.5.9",
        active_rc="v0.5.10rc1",
        active_rc_sha=SHA_B,
        tags={"v0.5.9": SHA_A, "v0.5.10rc1": SHA_B},
        draft_rel=None,
        published_stable=None,
        registries=None,
        effective_frozen=False,
        explicit_regeneration=False,
        pre_ok=True,
        pypi_ok=True,
        docker_ok=True,
        prs_out=tmp_path / "prs.json",
        req_checks=checks,
        draft_override=None,
        confirm_downgrade=False,
    )
    assert ctx.decision == "BLOCK_NO_GREEN_DEV"
    assert ctx.selection_gate.verdict == "BLOCK"
    assert not ctx.should_cut_rc
    assert ctx.next_rc_tag == ctx.target_sha == ""
    assert collected == [SHA_C, SHA_B]


@pytest.mark.parametrize(
    "bad_evidence", ["lookup-error", "foreign-sha", "ci-api-error"]
)
def test_rc_selection_keeps_uncertainty_fail_closed(
    monkeypatch: pytest.MonkeyPatch, bad_evidence: str
) -> None:
    """Malformed traversal, stale check SHA and API errors cannot supply a candidate."""
    checks = list(gates.DEFAULT_REQUIRED_RC_CHECKS)
    monkeypatch.setattr(
        gh, "run_git", lambda args: SHA_A if bad_evidence == "lookup-error" else SHA_C
    )

    def _ci(repo: str, sha: str, *, strict_rc: bool) -> dict[str, dict[str, str]]:
        if bad_evidence == "ci-api-error":
            raise ValueError("CI lookup failed")
        return {check: {"status": "success", "sha": SHA_B} for check in checks}

    monkeypatch.setattr(gh, "collect_ci_results", _ci)
    if bad_evidence == "foreign-sha":
        result, gate = cli._select_rc_source("LMCache/LMCache", SHA_C, None, checks)
        assert result is None and gate.verdict == "BLOCK"
    else:
        with pytest.raises(ValueError):
            cli._select_rc_source("LMCache/LMCache", SHA_C, None, checks)


def test_strict_rc_publisher_provenance_and_extra_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read exact dev-push run attempt; legacy checks cannot fill default names."""
    build, quality = gates.DEFAULT_REQUIRED_RC_CHECKS
    paths: list[str] = []
    base_run = {
        "head_sha": SHA_B,
        "head_branch": "dev",
        "event": "push",
        "path": ".github/workflows/publish.yml",
        "check_suite_id": 17,
    }

    def _api(args: list[str], **kwargs: Any) -> Any:
        path = args[-1]
        paths.append(path)
        if "/actions/runs?" in path:
            return [
                {
                    "workflow_runs": [
                        {**base_run, "id": 20, "run_attempt": 2},
                        {**base_run, "id": 21, "head_sha": SHA_C, "run_attempt": 1},
                        {**base_run, "id": 22, "event": "release", "run_attempt": 1},
                    ]
                }
            ]
        if "/actions/runs/20/attempts/2/jobs?" in path:
            return [
                {
                    "jobs": [
                        {
                            "id": 1,
                            "name": build,
                            "head_sha": SHA_B,
                            "status": "completed",
                            "conclusion": "success",
                        },
                        {
                            "id": 2,
                            "name": quality,
                            "head_sha": SHA_C,
                            "status": "completed",
                            "conclusion": "success",
                        },
                    ]
                }
            ]
        if path.endswith("/status"):
            return {
                "statuses": [
                    {"context": quality, "state": "success"},
                    {"context": "extra-context", "state": "success"},
                ]
            }
        pytest.fail(f"unexpected request: {path}")

    monkeypatch.setattr(gh, "run_gh_json", _api)
    evidence = gh.collect_ci_results("LMCache/LMCache", SHA_B, strict_rc=True)
    assert evidence[build]["run_attempt"] == "2"
    assert quality not in evidence
    assert evidence["extra-context"]["status"] == "success"
    assert len(paths) == 3


@pytest.mark.parametrize("confirmed", [False, True])
def test_scheduled_rc_keeps_confirmed_target_through_locked_writer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, confirmed: bool
) -> None:
    """Round-trip the real manifest through planner and mocked locked RC publication."""
    stable = {"id": 1, "draft": False, "prerelease": False, "tag_name": "v0.5.9"}
    old_low = {"id": 2, "draft": False, "prerelease": True, "tag_name": "v0.5.10rc1"}
    old_high = {"id": 3, "draft": False, "prerelease": True, "tag_name": "v0.6.0rc1"}
    tags = {"v0.5.9": SHA_A, "v0.5.10rc1": SHA_B, "v0.6.0rc1": SHA_A}
    manifest = sv.parse_manifest(
        _make_draft_body(version="0.5.10", rc_tag="v0.5.10rc1")
    )
    assert manifest["version"] == "0.5.10" and "target_version" not in manifest
    manifest["confirmed_downgrade"] = confirmed
    manifest["downgraded_from_rc_tag"] = "v0.6.0rc1"
    draft = {
        "id": 101,
        "draft": True,
        "tag_name": "untagged-test",
        "name": "",
        "body": notes.merge_draft_dashboard(
            existing_body=None,
            target_version="0.5.10",
            auto_notes="",
            auto_status="",
            manifest_block=sv.render_manifest(manifest),
        ),
    }
    monkeypatch.setenv("GH_TOKEN", "fixture-token")
    monkeypatch.setenv("GITHUB_REPOSITORY", "LMCache/LMCache")
    monkeypatch.setenv("EVENT_NAME", "schedule")
    for name in ("INPUT_OVERRIDE", "INPUT_CONFIRM_DOWNGRADE", "RC_REQUIRED_CHECKS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gh, "run_git", lambda args: SHA_C)
    monkeypatch.setattr(gh, "is_ancestor", lambda sha, ref: True)
    monkeypatch.setattr(gh, "list_tags", lambda: tags)
    monkeypatch.setattr(
        gh, "list_releases", lambda repo: [stable, old_low, old_high, draft]
    )
    monkeypatch.setattr(gh, "list_merged_prs_in_range", lambda *a, **kw: [])
    monkeypatch.setattr(gh, "list_open_release_trackers", lambda *a, **kw: [])
    monkeypatch.setattr(
        reg,
        "probe_pypi_versions",
        lambda pkg: reg.PyPIVersionsProbe(
            status=reg.RegistryStatus.PRESENT, versions=["0.5.9"]
        ),
    )
    monkeypatch.setattr(
        cli, "_probe_active_rc_targets", lambda *a: (True, True, True, [])
    )
    checks_seen: list[str] = []

    def _green(repo: str, sha: str, *, strict_rc: bool) -> dict[str, dict[str, str]]:
        assert strict_rc
        checks_seen.append(sha)
        return {
            c: {"status": "success", "sha": sha}
            for c in gates.DEFAULT_REQUIRED_RC_CHECKS
        }

    monkeypatch.setattr(gh, "collect_ci_results", _green)
    plan_file, prs_file = tmp_path / "plan.json", tmp_path / "prs.json"
    assert cli.cmd_plan(plan_out=plan_file, prs_out=prs_file) == 0
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    expected_tag = "v0.5.10rc2" if confirmed else "v0.6.0rc2"
    assert plan["next_rc_tag"] == expected_tag
    assert plan["target_sha"] == SHA_C
    monkeypatch.setenv("NEXT_RC_TAG", plan["next_rc_tag"])
    monkeypatch.setenv("TARGET_VERSION", plan["target_version"])
    monkeypatch.setenv("TARGET_SHA", plan["target_sha"])
    notes_file = tmp_path / "notes.json"
    notes_file.write_text(
        json.dumps({"target_sha": SHA_C, "rc_notes": "RC", "stable_notes": "stable"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(gh, "tag_sha", lambda tag: None)
    created: list[dict[str, Any]] = []

    def _create(repo: str, payload: dict[str, Any]) -> dict[str, Any]:
        created.append(payload)
        return {"id": 102}

    saved: dict[str, Any] = {}

    def _save(**kw: Any) -> None:
        saved.update(kw["draft_manifest"])

    monkeypatch.setattr(gh, "create_release", _create)
    monkeypatch.setattr(cli, "_sync_rc_draft_and_tracker", _save)
    assert cli.cmd_publish_rc(notes_in=notes_file) == 0
    assert len(created) == 1 and created[0]["target_commitish"] == SHA_C
    assert created[0]["tag_name"] == expected_tag
    assert saved["confirmed_downgrade"] is confirmed
    assert saved["downgraded_from_rc_tag"] == ("v0.6.0rc1" if confirmed else "")
    assert checks_seen == [SHA_C, SHA_C, SHA_C]


def test_strict_rc_missing_attempt_provenance_is_not_an_empty_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unidentifiable exact-SHA publisher is an evidence failure, not no run."""
    monkeypatch.setattr(
        gh,
        "run_gh_json",
        lambda args: [
            {
                "workflow_runs": [
                    {
                        "id": 42,
                        "head_sha": SHA_B,
                        "check_suite_id": 5,
                        "path": ".github/workflows/publish.yml",
                        "event": "push",
                        "head_branch": "dev",
                    }
                ]
            }
        ],
    )
    with pytest.raises(ValueError, match="omitted attempt provenance"):
        gh.collect_ci_results("LMCache/LMCache", SHA_B, strict_rc=True)
