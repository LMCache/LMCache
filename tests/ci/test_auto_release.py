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

_RELEASE_PKG_DIR = Path(__file__).resolve().parents[2] / ".github/scripts/release"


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
# 3. RC gate: missing -> WAIT, skipped -> PASS, timeout=2400s
# ---------------------------------------------------------------------------


def test_evaluate_rc_gate_missing_waits_skipped_passes_and_timeout() -> None:
    """Missing checks WAIT until 2400s timeout; skipped checks pass with warning."""
    assert gates.DEFAULT_RC_WAIT_TIMEOUT_SEC == 2400
    assert gates.DEFAULT_REQUIRED_RC_CHECKS == ("Build main", "Check code quality")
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
        wait_elapsed_sec=2400,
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
        lambda repo, sha: {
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
        lambda repo, sha: {c: {"status": "success", "sha": SHA_B} for c in checks},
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
        lambda repo, sha: {c: {"status": "success", "sha": SHA_B} for c in checks},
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
                "target_version": "0.6.0",
                "state": "RC_ACTIVE",
            }
        ),
    }
    assert cli._release_target_base_version(draft_manifest_only) == "0.6.0"
