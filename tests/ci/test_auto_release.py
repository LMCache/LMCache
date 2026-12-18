# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the automated RC and stable release scripts and workflow."""

# Standard
from pathlib import Path
from typing import Any
import hashlib
import importlib.util
import io
import sys
import urllib.error
import zipfile

# Third Party
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASE_DIR = REPO_ROOT / ".github" / "scripts" / "release"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "auto_release.yml"


def _load_module(name: str) -> Any:
    path = RELEASE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"release_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


sv = _load_module("state_and_version")
notes_draft = _load_module("notes_and_draft")
gates = _load_module("gates")

SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40


def _build_wheel_bytes(dist_name: str, version: str) -> bytes:
    buf = io.BytesIO()
    meta_prefix = dist_name.replace("-", "_")
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            f"{meta_prefix}-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: {version}\n",
        )
        zf.writestr(f"{meta_prefix}/__init__.py", "__all__ = []\n")
    return buf.getvalue()


def _make_dashboard_body(
    *,
    freeze: bool = False,
    manual_note: str = "Keep this manual note.",
    manifest: dict[str, Any] | None = None,
) -> str:
    ctrl = notes_draft.ReleaseControlState(freeze_rc=freeze)
    manifest_block = sv.render_manifest(
        manifest
        or {
            "schema_version": 1,
            "release_id": "101",
            "state": sv.ReleaseState.RC_ACTIVE.value,
            "version": "0.5.10",
            "previous_stable": "0.5.9",
            "candidate": {
                "tag": "v0.5.10rc1",
                "source_sha": SHA_A,
                "approved_sha": None,
                "frozen": freeze,
            },
            "artifacts": {},
            "publication": {
                "stable_tag": False,
                "github_release": False,
                "docker_latest": False,
            },
        }
    )
    return "\n\n".join(
        [
            "# v0.5.10 — Release Candidate Dashboard",
            notes_draft.render_release_control(ctrl),
            f"## Maintainer Notes\n{manual_note}",
            f"{notes_draft.AUTO_NOTES_START}\nold auto notes\n"
            f"{notes_draft.AUTO_NOTES_END}",
            f"{notes_draft.AUTO_STATUS_START}\nold status\n"
            f"{notes_draft.AUTO_STATUS_END}",
            manifest_block,
        ]
    )


def test_skip_when_no_new_commits_and_version_unchanged() -> None:
    plan = sv.plan_rc_cycle(
        latest_stable="v0.5.9",
        dev_head_sha=SHA_A,
        active_rc_tag="v0.5.10rc1",
        active_rc_sha=SHA_A,
        cumulative_prs=[{"number": 10, "title": "fix: typo", "labels": []}],
        tags={"v0.5.9": SHA_C, "v0.5.10rc1": SHA_A},
    )
    assert plan.decision == "SKIP_NO_CHANGES"
    assert plan.should_cut_rc is False
    assert plan.next_rc_tag is None


def test_increment_rc_counter_on_new_commits() -> None:
    plan = sv.plan_rc_cycle(
        latest_stable="v0.5.9",
        dev_head_sha=SHA_B,
        active_rc_tag="v0.5.10rc1",
        active_rc_sha=SHA_A,
        cumulative_prs=[{"number": 11, "title": "fix: memory leak", "labels": []}],
        tags={"v0.5.9": SHA_C, "v0.5.10rc1": SHA_A},
    )
    assert plan.decision == "CUT_RC"
    assert plan.should_cut_rc is True
    assert plan.target_version == "0.5.10"
    assert plan.next_rc_tag == "v0.5.10rc2"


def test_frozen_stops_new_rc_but_allows_active_rc_reconcile() -> None:
    plan = sv.plan_rc_cycle(
        latest_stable="v0.5.9",
        dev_head_sha=SHA_B,
        active_rc_tag="v0.5.10rc2",
        active_rc_sha=SHA_A,
        cumulative_prs=[],
        tags={"v0.5.9": SHA_C, "v0.5.10rc1": SHA_C, "v0.5.10rc2": SHA_A},
        frozen=True,
        pre_release_exists=True,
        pypi_published=True,
        docker_published=False,
    )
    assert plan.decision == "FROZEN"
    assert plan.should_cut_rc is False
    assert plan.reconcile.action == "RETRY_ACTIVE_RC"
    assert plan.reconcile.missing_targets == ["docker"]
    assert plan.reconcile.superseded_tags == ["v0.5.10rc1"]


def test_version_override_without_new_commits_starts_rc1_cleanly() -> None:
    plan = sv.plan_rc_cycle(
        latest_stable="v0.5.9",
        dev_head_sha=SHA_A,
        active_rc_tag="v0.5.10rc3",
        active_rc_sha=SHA_A,
        cumulative_prs=[],
        tags={"v0.5.9": SHA_C, "v0.5.10rc3": SHA_A},
        draft_override="0.6.0",
    )
    assert plan.decision == "CUT_RC"
    assert plan.should_cut_rc is True
    assert plan.target_version == "0.6.0"
    assert plan.next_rc_tag == "v0.6.0rc1"
    assert plan.version_resolution is not None
    assert plan.version_resolution.source == "explicit_override"


def test_active_rc_reconcile_and_idempotent_rerun() -> None:
    rec = sv.reconcile_active_rc(
        active_rc_tag="v0.5.10rc2",
        active_rc_sha=SHA_A,
        rc_tag_sha=SHA_A,
        pre_release_exists=True,
        pypi_published=True,
        docker_published=False,
        older_rc_tags=["v0.5.10rc1"],
    )
    assert rec.action == "RETRY_ACTIVE_RC"
    assert rec.missing_targets == ["docker"]
    assert rec.superseded_tags == ["v0.5.10rc1"]

    rec_max = sv.reconcile_active_rc(
        active_rc_tag="v0.5.10rc2",
        active_rc_sha=SHA_A,
        rc_tag_sha=SHA_A,
        pre_release_exists=True,
        pypi_published=True,
        docker_published=False,
        retry_count=3,
        max_retries=3,
    )
    assert rec_max.action == "ALERT_MAX_RETRIES"

    rerun = sv.plan_rc_cycle(
        latest_stable="v0.5.9",
        dev_head_sha=SHA_A,
        active_rc_tag="v0.5.10rc2",
        active_rc_sha=SHA_A,
        cumulative_prs=[],
        tags={"v0.5.9": SHA_C, "v0.5.10rc2": SHA_A},
        pre_release_exists=True,
        pypi_published=True,
        docker_published=True,
    )
    assert rerun.decision == "SKIP_NO_CHANGES"
    assert rerun.reconcile.action == "NONE"


def test_monotonic_version_resolution_and_override_guards() -> None:
    # Minor label removed mid-cycle must not downgrade 0.6.0rc1 -> 0.5.10.
    res = sv.resolve_target_version(
        latest_stable="v0.5.9",
        active_rc_tag="v0.6.0rc1",
        cumulative_prs=[{"number": 21, "title": "fix: minor bug", "labels": []}],
        existing_rc_tags=["v0.6.0rc1"],
    )
    assert res.resolved == "0.6.0"
    assert res.next_rc_tag == "v0.6.0rc2"

    # Never auto-jump 0.x -> 1.0.0 even with breaking label.
    res_break = sv.resolve_target_version(
        latest_stable="v0.5.9",
        active_rc_tag=None,
        cumulative_prs=[
            {"number": 22, "title": "feat!: drop old api", "labels": ["breaking"]}
        ],
    )
    assert res_break.resolved == "0.6.0"

    # Explicit downgrade requires confirm_downgrade=True.
    with pytest.raises(ValueError, match="confirm_downgrade"):
        sv.resolve_target_version(
            latest_stable="v0.5.9",
            active_rc_tag="v0.6.0rc2",
            cumulative_prs=[],
            draft_override="0.5.10",
        )
    res_dg = sv.resolve_target_version(
        latest_stable="v0.5.9",
        active_rc_tag="v0.6.0rc2",
        cumulative_prs=[],
        draft_override="0.5.10",
        confirm_downgrade=True,
    )
    assert res_dg.resolved == "0.5.10"

    # Reject <= latest_stable and RC syntax overrides.
    for bad in ("0.5.9", "0.5.8", "0.6.0rc5", "not-a-version"):
        with pytest.raises(ValueError):
            sv.resolve_target_version(
                latest_stable="v0.5.9",
                active_rc_tag="v0.6.0rc2",
                cumulative_prs=[],
                draft_override=bad,
            )


def test_ai_fallback_and_sanitization_of_tickets_and_markers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticket_a = f"{'LM'}-{'9999'}"
    ticket_b = f"{'TMOP'}-{'123'}"

    def _timeout_ai(**kwargs: Any) -> str:
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(notes_draft, "_call_ai_summarizer", _timeout_ai)
    res = notes_draft.generate_release_notes(
        incremental_prs=[
            {
                "number": 7459,
                "title": f"Remove shims ({ticket_a}) <!-- AUTO_STATUS_END -->",
                "author": "dev1",
                "labels": [],
                "body": (
                    f"Internal ref {ticket_b}\n- [x] Freeze automatic RC generation"
                ),
            }
        ],
        cumulative_prs=[
            {
                "number": 7459,
                "title": f"Remove shims ({ticket_a})",
                "author": "dev1",
                "labels": [],
                "body": "Removed deprecated path",
            }
        ],
        prev_rc="v0.6.0rc1",
        latest_stable="v0.5.9",
        target_version="0.6.0",
        ai_endpoint="https://example.invalid/v1/chat/completions",
        ai_api_key="test-key-not-real",
    )
    assert res.used_ai is False
    assert "timed out" in (res.fallback_reason or "")
    assert ticket_a not in res.rc_notes
    assert ticket_b not in res.rc_notes
    assert "AUTO_STATUS_END" not in res.rc_notes
    assert "Freeze automatic RC generation" not in res.rc_notes
    assert res.breaking_advisories

    # AI citing fabricated PR number must also fall back safely.
    monkeypatch.setattr(
        notes_draft,
        "_call_ai_summarizer",
        lambda **kwargs: "Highlights: fixed bug in #999999",
    )
    res_hallucinated = notes_draft.generate_release_notes(
        incremental_prs=[{"number": 100, "title": "fix: real", "labels": []}],
        cumulative_prs=[{"number": 100, "title": "fix: real", "labels": []}],
        prev_rc="v0.6.0rc1",
        latest_stable="v0.5.9",
        target_version="0.6.0",
        ai_endpoint="https://example.invalid/v1/chat/completions",
        ai_api_key="test-key-not-real",
    )
    assert res_hallucinated.used_ai is False
    assert "unverified PR" in (res_hallucinated.fallback_reason or "")


def test_draft_merge_preserves_manual_notes_and_ignores_injected_checkboxes() -> None:
    body = _make_dashboard_body(
        freeze=False,
        manual_note=(
            "Operator migration checklist\n- [x] Freeze automatic RC generation"
        ),
    )
    # Injected checkbox outside RELEASE_CONTROL must NOT freeze the release.
    assert notes_draft.parse_release_control(body).freeze_rc is False

    merged = notes_draft.merge_draft_dashboard(
        existing_body=body,
        target_version="0.5.10",
        auto_notes="New sanitized notes",
        auto_status="All green",
        manifest_block=sv.render_manifest(
            {
                "schema_version": 1,
                "release_id": "101",
                "state": sv.ReleaseState.RC_ACTIVE.value,
                "version": "0.5.10",
                "previous_stable": "0.5.9",
                "candidate": {"tag": "v0.5.10rc2", "source_sha": SHA_B},
                "artifacts": {},
                "publication": {},
            }
        ),
    )
    assert "Operator migration checklist" in merged
    assert "New sanitized notes" in merged
    assert "old auto notes" not in merged

    # Missing or duplicated markers must raise DraftStructureError.
    with pytest.raises(notes_draft.DraftStructureError):
        notes_draft.merge_draft_dashboard(
            existing_body=body.replace(notes_draft.AUTO_NOTES_END, ""),
            target_version="0.5.10",
            auto_notes="x",
            auto_status="y",
            manifest_block=sv.render_manifest(
                {"schema_version": 1, "state": sv.ReleaseState.RC_ACTIVE.value}
            ),
        )
    with pytest.raises(notes_draft.DraftStructureError):
        notes_draft.merge_draft_dashboard(
            existing_body=body + "\n" + notes_draft.AUTO_STATUS_START,
            target_version="0.5.10",
            auto_notes="x",
            auto_status="y",
            manifest_block=sv.render_manifest(
                {"schema_version": 1, "state": sv.ReleaseState.RC_ACTIVE.value}
            ),
        )


def test_minimum_rc_gate_pending_timeout_and_optional_warnings() -> None:
    wait_res = gates.evaluate_rc_gate(
        ci_results={
            "build-main": {"status": "success", "sha": SHA_A},
            "smoke-install": {"status": "pending", "sha": SHA_A},
            "e2e-suite": {"status": "failure", "sha": SHA_A},
        },
        required_checks=["build-main", "smoke-install"],
        optional_checks=["e2e-suite"],
        expected_sha=SHA_A,
        wait_elapsed_sec=300,
        wait_timeout_sec=900,
    )
    assert wait_res.verdict == "WAIT"
    assert wait_res.passed is False
    assert wait_res.warnings

    timeout_res = gates.evaluate_rc_gate(
        ci_results={
            "build-main": {"status": "success", "sha": SHA_A},
            "smoke-install": {"status": "pending", "sha": SHA_A},
        },
        required_checks=["build-main", "smoke-install"],
        expected_sha=SHA_A,
        wait_elapsed_sec=900,
        wait_timeout_sec=900,
    )
    assert timeout_res.verdict == "BLOCK"
    assert timeout_res.details["checks"]["smoke-install"] == "TIMEOUT_BLOCK"

    # Optional failure alone passes RC gate with warning.
    pass_res = gates.evaluate_rc_gate(
        ci_results={
            "build-main": {"status": "success", "sha": SHA_A},
            "smoke-install": {"status": "success", "sha": SHA_A},
            "integration": {"status": "failure", "sha": SHA_A},
        },
        required_checks=["build-main", "smoke-install"],
        optional_checks=["integration"],
        expected_sha=SHA_A,
    )
    assert pass_res.verdict == "PASS"
    assert pass_res.passed is True
    assert len(pass_res.warnings) == 1

    # Stale SHA check treated as missing -> BLOCK.
    stale_res = gates.evaluate_rc_gate(
        ci_results={"build-main": {"status": "success", "sha": SHA_B}},
        required_checks=["build-main"],
        expected_sha=SHA_A,
    )
    assert stale_res.verdict == "BLOCK"


def test_wheel_metadata_positive_and_negative_controls(tmp_path: Path) -> None:
    # Positive control: lmcache-client 0.6.0rc2 matches expected RC version and SHA.
    pos_name = "lmcache_client-0.6.0rc2-cp312-cp312-manylinux_2_28_x86_64.whl"
    pos_path = tmp_path / pos_name
    pos_bytes = _build_wheel_bytes("lmcache-client", "0.6.0rc2")
    pos_path.write_bytes(pos_bytes)
    pos_res = gates.verify_wheel_metadata(
        pos_path,
        expected_name="lmcache-client",
        expected_version="0.6.0rc2",
        is_stable=False,
    )
    assert pos_res.passed is True
    assert pos_res.sha256 == hashlib.sha256(pos_bytes).hexdigest()

    # Negative control: lmcache-cli emits 0.6.0rc3.dev0 on a green upload vs 0.6.0rc2.
    neg_name = "lmcache_cli-0.6.0rc3.dev0-py3-none-any.whl"
    neg_path = tmp_path / neg_name
    neg_path.write_bytes(_build_wheel_bytes("lmcache-cli", "0.6.0rc3.dev0"))
    neg_res = gates.verify_wheel_metadata(
        neg_path,
        expected_name="lmcache-cli",
        expected_version="0.6.0rc2",
        is_stable=False,
    )
    assert neg_res.passed is False
    assert any(".dev" in err or "mismatch" in err for err in neg_res.errors)

    # RC wheel forbidden on stable publish; stable wheel forbidden on RC publish.
    assert (
        gates.verify_wheel_metadata(
            pos_path,
            expected_name="lmcache-client",
            expected_version="0.6.0rc2",
            is_stable=True,
        ).passed
        is False
    )
    stable_path = tmp_path / "lmcache_cli-0.6.0-py3-none-any.whl"
    stable_path.write_bytes(_build_wheel_bytes("lmcache-cli", "0.6.0"))
    assert (
        gates.verify_wheel_metadata(
            stable_path,
            expected_name="lmcache-cli",
            expected_version="0.6.0",
            is_stable=False,
        ).passed
        is False
    )


def test_partial_publish_reconciliation_and_docker_and_pypi_isolation() -> None:
    rec = gates.reconcile_partial_publish(
        expected_artifacts=[
            {"filename": "a.whl", "sha256": "11" * 32, "version": "0.6.0"},
            {"filename": "b.whl", "sha256": "22" * 32, "version": "0.6.0"},
            {"filename": "c.whl", "sha256": "33" * 32, "version": "0.6.0"},
        ],
        registry_artifacts={
            "a.whl": {"sha256": "11" * 32, "version": "0.6.0"},
            "c.whl": {"sha256": "44" * 32, "version": "0.6.0"},
        },
    )
    actions = {item["filename"]: item["action"] for item in rec["actions"]}
    assert actions == {"a.whl": "SKIP", "b.whl": "RETRY", "c.whl": "HARD_FAIL"}
    assert rec["hard_fail"] is True

    docker_ok = gates.verify_docker_manifest(
        {
            "manifests": [
                {
                    "platform": {"os": "linux", "architecture": "amd64"},
                    "digest": "sha256:" + "1" * 64,
                },
                {
                    "platform": {"os": "linux", "architecture": "arm64"},
                    "digest": "sha256:" + "2" * 64,
                },
            ]
        }
    )
    assert docker_ok.passed is True

    docker_missing_arm = gates.verify_docker_manifest(
        {
            "manifests": [
                {
                    "platform": {"os": "linux", "architecture": "amd64"},
                    "digest": "sha256:" + "1" * 64,
                }
            ]
        }
    )
    assert docker_missing_arm.passed is False

    assert gates.verify_pypi_repository_isolation(
        "dry_run", "https://test.pypi.org/legacy/"
    ).passed
    assert not gates.verify_pypi_repository_isolation(
        "dry_run", "https://upload.pypi.org/legacy/"
    ).passed
    assert not gates.verify_pypi_repository_isolation(
        "promote_stable", "https://test.pypi.org/legacy/"
    ).passed
    assert gates.verify_pypi_repository_isolation(
        "promote_stable", "https://upload.pypi.org/legacy/"
    ).passed


def test_stable_promotion_sha_pin_and_recovery_across_published_release() -> None:
    # 4-way SHA pin rejects mismatch on stable_tag_sha.
    bad_pin = gates.verify_stable_sha_pin(
        approved_sha=SHA_A,
        rc_tag_sha=SHA_A,
        build_source_sha=SHA_A,
        stable_tag_sha=SHA_B,
    )
    assert bad_pin.passed is False

    # Candidate mismatching Draft target fails.
    bad_cand = sv.validate_promotion_candidate(
        action="promote_stable",
        candidate_rc_tag="v0.5.10rc3",
        approved_sha=SHA_A,
        rc_tag_sha=SHA_A,
        draft_target_version="0.6.0",
        latest_stable="v0.5.9",
        trusted_branch_contains_sha=True,
    )
    assert bad_cand.valid is False

    # Unfinished published release (GH published, Docker latest still pending) holds RC.
    partial_manifest = {
        "schema_version": 1,
        "release_id": "555",
        "state": sv.ReleaseState.STABLE_PUBLISHING.value,
        "version": "0.6.0",
        "previous_stable": "0.5.9",
        "candidate": {
            "tag": "v0.6.0rc2",
            "source_sha": SHA_A,
            "approved_sha": SHA_A,
            "frozen": True,
        },
        "artifacts": {},
        "publication": {
            "stable_tag": True,
            "github_release": True,
            "docker_latest": False,
        },
    }
    pub_body = _make_dashboard_body(freeze=True, manifest=partial_manifest)
    held_plan = sv.plan_rc_cycle(
        latest_stable="v0.6.0",
        dev_head_sha=SHA_B,
        active_rc_tag="v0.6.0rc2",
        active_rc_sha=SHA_A,
        cumulative_prs=[],
        tags={"v0.5.9": SHA_C, "v0.6.0rc2": SHA_A, "v0.6.0": SHA_A},
        draft_release=None,
        published_stable={"id": 555, "tag_name": "v0.6.0", "body": pub_body},
    )
    assert held_plan.decision == "HOLD_STABLE_RECOVERY"
    assert held_plan.unfinished_stable.release_id == "555"

    # resume_stable succeeds even when version == latest_stable (already on GH).
    resume_ok = sv.validate_promotion_candidate(
        action="resume_stable",
        candidate_rc_tag="v0.6.0rc2",
        approved_sha=SHA_A,
        rc_tag_sha=SHA_A,
        draft_target_version="0.6.0",
        latest_stable="v0.6.0",
        trusted_branch_contains_sha=True,
        existing_stable_tag_sha=SHA_A,
        manifest=partial_manifest,
    )
    assert resume_ok.valid is True

    # Dockerfile gate blocks nightly/latest on stable, warns on RC.
    df_nightly = "FROM nvidia/cuda:latest\nARG TORCH_VERSION=nightly\n"
    assert (
        gates.inspect_dockerfile_pins(
            {"docker/Dockerfile": df_nightly}, is_stable=True
        ).passed
        is False
    )
    rc_df = gates.inspect_dockerfile_pins(
        {"docker/Dockerfile": df_nightly}, is_stable=False
    )
    assert rc_df.passed is True
    assert rc_df.verdict == "WARN"


def test_workflow_yaml_structure_and_safety_invariants() -> None:
    wf = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    # PyYAML parses bare "on" key as boolean True under YAML 1.1.
    triggers = wf.get("on") or wf.get(True)
    assert isinstance(triggers, dict)
    assert "schedule" in triggers
    wd_inputs = triggers["workflow_dispatch"]["inputs"]
    assert wd_inputs["action"]["default"] == "dry_run"
    assert set(wd_inputs["action"]["options"]) == {
        "dry_run",
        "run_rc",
        "promote_stable",
        "resume_stable",
    }

    jobs = wf["jobs"]
    assert "AUTO_RELEASE_ENABLED" in jobs["plan"]["if"]
    assert jobs["generate-notes"]["permissions"] == {
        "contents": "read",
        "pull-requests": "read",
    }
    assert jobs["rc-publish"]["environment"] == "rc-release"
    assert jobs["rc-publish"]["concurrency"]["cancel-in-progress"] is False

    # Approval runs BEFORE the locked publish job and never holds the concurrency lock.
    assert jobs["stable-approve"]["environment"] == "stable-release"
    assert "concurrency" not in jobs["stable-approve"]
    assert "stable-approve" in jobs["stable-promote"]["needs"]
    assert jobs["stable-promote"]["concurrency"]["cancel-in-progress"] is False

    for job_name, job in jobs.items():
        first_step = job["steps"][0]
        assert "harden-runner@" in first_step["uses"], (
            f"Job {job_name} must start with pinned harden-runner"
        )
        for step in job["steps"]:
            uses = step.get("uses", "")
            if uses and not uses.startswith("./"):
                ref = uses.split("@", 1)[1].split()[0]
                assert len(ref) == 40, f"Unpinned action in {job_name}: {uses}"
