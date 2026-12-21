# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the automated RC and stable release scripts and workflow."""

# Standard
from pathlib import Path
from typing import Any
import hashlib
import importlib.util
import io
import json
import re
import sys
import urllib.error
import urllib.request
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


class _FakeHTTPResponse:
    def __init__(self, body: dict[str, Any]) -> None:
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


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


def test_ai_happy_path_fallback_and_sanitization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticket_a = f"{'LM'}-{'9999'}"
    ticket_b = f"{'TMOP'}-{'123'}"

    # Sanitization must preserve func() and lmcache[nixl] while stripping tickets.
    sanitized = notes_draft.sanitize_notes(
        f"Fix foo() in lmcache[nixl] ({ticket_a}) and {ticket_b}"
    )
    assert "foo()" in sanitized
    assert "lmcache[nixl]" in sanitized
    assert ticket_a not in sanitized
    assert ticket_b not in sanitized

    # Happy path via HTTPS endpoint.
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=30: _FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": f"- Improved startup via #7459 ({ticket_a})"
                        }
                    }
                ]
            }
        ),
    )
    res_ok = notes_draft.generate_release_notes(
        incremental_prs=[{"number": 7459, "title": "Remove CUDA shims", "labels": []}],
        cumulative_prs=[{"number": 7459, "title": "Remove CUDA shims", "labels": []}],
        prev_rc="v0.6.0rc1",
        latest_stable="v0.5.9",
        target_version="0.6.0",
        ai_endpoint="https://api.example.com/v1/chat/completions",
        ai_api_key="test-key-not-real",
    )
    assert res_ok.used_ai is True
    assert "#7459" in res_ok.rc_notes
    assert ticket_a not in res_ok.rc_notes

    # Non-HTTPS AI endpoint must be rejected and fall back cleanly.
    res_http = notes_draft.generate_release_notes(
        incremental_prs=[],
        cumulative_prs=[],
        prev_rc="v0.6.0rc1",
        latest_stable="v0.5.9",
        target_version="0.6.0",
        ai_endpoint="http://insecure.example.com/v1/chat/completions",
        ai_api_key="test-key-not-real",
    )
    assert res_http.used_ai is False
    assert "https" in (res_http.fallback_reason or "").lower()

    # Hallucinated PR citation must fall back even when PR list is empty.
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=30: _FakeHTTPResponse(
            {"choices": [{"message": {"content": "Fixed #999999"}}]}
        ),
    )
    res_empty_halluc = notes_draft.generate_release_notes(
        incremental_prs=[],
        cumulative_prs=[],
        prev_rc="v0.6.0rc1",
        latest_stable="v0.5.9",
        target_version="0.6.0",
        ai_endpoint="https://api.example.com/v1/chat/completions",
        ai_api_key="test-key-not-real",
    )
    assert res_empty_halluc.used_ai is False
    assert "unverified PR" in (res_empty_halluc.fallback_reason or "")

    # Network timeout falls back and sanitizes both tickets and markers.
    def _timeout_urlopen(req: Any, timeout: int = 30) -> Any:
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", _timeout_urlopen)
    res_to = notes_draft.generate_release_notes(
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
        ai_endpoint="https://api.example.com/v1/chat/completions",
        ai_api_key="test-key-not-real",
    )
    assert res_to.used_ai is False
    assert ticket_a not in res_to.rc_notes
    assert ticket_b not in res_to.rc_notes
    assert "AUTO_STATUS_END" not in res_to.rc_notes
    assert "Freeze automatic RC generation" not in res_to.rc_notes
    assert res_to.breaking_advisories


def test_draft_merge_preserves_manual_notes_and_ignores_injected_checkboxes() -> None:
    body = _make_dashboard_body(
        freeze=False,
        manual_note=(
            "Operator migration checklist\n- [x] Freeze automatic RC generation"
        ),
    )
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

    stale_res = gates.evaluate_rc_gate(
        ci_results={"build-main": {"status": "success", "sha": SHA_B}},
        required_checks=["build-main"],
        expected_sha=SHA_A,
    )
    assert stale_res.verdict == "BLOCK"


def test_wheel_metadata_positive_and_negative_controls(tmp_path: Path) -> None:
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
    actions = {item.filename: item.action for item in rec.actions}
    assert actions == {"a.whl": "SKIP", "b.whl": "RETRY", "c.whl": "HARD_FAIL"}
    assert rec.hard_fail is True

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

    # URL hostname & HTTPS checks (reject substring spoofing).
    assert gates.verify_pypi_repository_isolation(
        "dry_run", "https://test.pypi.org/legacy/"
    ).passed
    assert not gates.verify_pypi_repository_isolation(
        "dry_run", "https://upload.pypi.org/legacy/"
    ).passed
    assert not gates.verify_pypi_repository_isolation(
        "dry_run", "http://test.pypi.org/legacy/"
    ).passed
    assert not gates.verify_pypi_repository_isolation(
        "promote_stable", "https://test.pypi.org/legacy/"
    ).passed
    assert not gates.verify_pypi_repository_isolation(
        "promote_stable", "https://pypi.org.evil.com/legacy/"
    ).passed
    assert not gates.verify_pypi_repository_isolation(
        "promote_stable", "https://evil.example/pypi.org"
    ).passed
    assert gates.verify_pypi_repository_isolation(
        "promote_stable", "https://upload.pypi.org/legacy/"
    ).passed


def test_real_dockerfile_pins_and_stable_promotion_recovery() -> None:
    # Real repository docker/Dockerfile must pass stable image-release check.
    real_df = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    real_res = gates.inspect_dockerfile_pins(
        {"docker/Dockerfile": real_df}, is_stable=True, target_stage="image-release"
    )
    assert real_res.passed is True, real_res.blockers

    # Unset FROM ${MISSING_BASE} must fail closed on stable.
    unset_from = (
        "ARG CUDA_VERSION=13.2\n"
        "FROM ${MISSING_BASE} AS image-release\n"
        "ARG CUDA_VERSION\n"
    )
    assert (
        gates.inspect_dockerfile_pins(
            {"docker/Dockerfile": unset_from},
            is_stable=True,
            target_stage="image-release",
        ).passed
        is False
    )

    # Tagless digest-pinned FROM ubuntu@sha256:... must pass stable check.
    digest_df = (
        "ARG CUDA_VERSION=13.2\n"
        "FROM ubuntu@sha256:" + "a" * 64 + " AS image-release\n"
        "ARG CUDA_VERSION\n"
    )
    assert (
        gates.inspect_dockerfile_pins(
            {"docker/Dockerfile": digest_df},
            is_stable=True,
            target_stage="image-release",
        ).passed
        is True
    )

    # Partially unset FROM nvcr.io/...:${MISSING_TAG} and suffixed tags must fail.
    partial_unset_df = (
        "ARG CUDA_VERSION=13.2\n"
        "FROM nvcr.io/nvidia/cuda-dl-base:${MISSING_TAG} AS image-release\n"
        "ARG CUDA_VERSION\n"
    )
    assert (
        gates.inspect_dockerfile_pins(
            {"docker/Dockerfile": partial_unset_df},
            is_stable=True,
            target_stage="image-release",
        ).passed
        is False
    )
    suffixed_df = (
        "ARG CUDA_VERSION=13.2\n"
        "FROM nvcr.io/nvidia/cuda:nightly-20260101 AS image-release\n"
        "ARG CUDA_VERSION\n"
    )
    assert (
        gates.inspect_dockerfile_pins(
            {"docker/Dockerfile": suffixed_df},
            is_stable=True,
            target_stage="image-release",
        ).passed
        is False
    )

    # find_lmcache_draft ignores unrelated drafts (e.g. operator-v*).
    op_draft = {
        "id": 1,
        "draft": True,
        "tag_name": "operator-v0.6.0",
        "name": "operator-v0.6.0",
        "body": "Operator notes",
    }
    lm_draft = {
        "id": 2,
        "draft": True,
        "tag_name": "v0.6.0",
        "name": "v0.6.0",
        "body": "Draft",
    }
    assert sv.find_lmcache_draft([op_draft, lm_draft]) == lm_draft
    assert sv.find_lmcache_draft([op_draft]) is None

    # select_release_anchors ignores variant tags and historical RCs <= latest_stable.
    anchors = sv.select_release_anchors(
        releases=[
            {"tag_name": "v0.6.0-rocm", "draft": False, "prerelease": False},
            {"tag_name": "v0.6.0rc2", "draft": False, "prerelease": True},
            {"tag_name": "v0.6.0", "draft": False, "prerelease": False},
        ],
        tags={
            "v0.5.9": SHA_C,
            "v0.6.0rc2": SHA_A,
            "v0.6.0": SHA_A,
        },
    )
    assert anchors.latest_stable == "v0.6.0"
    assert anchors.active_rc_tag is None
    assert anchors.baseline_sha == SHA_A

    # Immediately after v0.6.0 release at SHA_A, zero new commits on dev must skip.
    post_stable_plan = sv.plan_rc_cycle(
        latest_stable=anchors.latest_stable,
        dev_head_sha=SHA_A,
        active_rc_tag=anchors.active_rc_tag,
        active_rc_sha=None,
        cumulative_prs=[],
        tags={"v0.5.9": SHA_C, "v0.6.0rc2": SHA_A, "v0.6.0": SHA_A},
    )
    assert post_stable_plan.decision == "SKIP_NO_CHANGES"
    assert post_stable_plan.should_cut_rc is False

    # Orphan stable tag v0.6.0 (while published is v0.5.9) triggers HOLD + resume.
    orphan_anchors = sv.select_release_anchors(
        releases=[{"tag_name": "v0.5.9", "draft": False, "prerelease": False}],
        tags={"v0.5.9": SHA_C, "v0.6.0rc2": SHA_A, "v0.6.0": SHA_A},
    )
    assert orphan_anchors.latest_stable == "v0.5.9"
    assert orphan_anchors.active_rc_tag == "v0.6.0rc2"
    orphan_plan = sv.plan_rc_cycle(
        latest_stable=orphan_anchors.latest_stable,
        dev_head_sha=SHA_B,
        active_rc_tag=orphan_anchors.active_rc_tag,
        active_rc_sha=SHA_A,
        cumulative_prs=[],
        tags={"v0.5.9": SHA_C, "v0.6.0rc2": SHA_A, "v0.6.0": SHA_A},
    )
    assert orphan_plan.decision == "HOLD_STABLE_RECOVERY"
    assert (
        sv.validate_promotion_candidate(
            action="resume_stable",
            candidate_rc_tag="v0.6.0rc2",
            approved_sha=SHA_A,
            rc_tag_sha=SHA_A,
            draft_target_version="0.6.0",
            latest_stable="v0.5.9",
            trusted_branch_contains_sha=True,
            existing_stable_tag_sha=SHA_A,
            manifest=None,
        ).valid
        is True
    )

    bad_pin = gates.verify_stable_sha_pin(
        approved_sha=SHA_A,
        rc_tag_sha=SHA_A,
        build_source_sha=SHA_A,
        stable_tag_sha=SHA_B,
    )
    assert bad_pin.passed is False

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

    partial_manifest = {
        "schema_version": 1,
        "release_id": "555",
        "state": sv.ReleaseState.STABLE_PARTIAL.value,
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
            "pypi": True,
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

    # Even if an incomplete manifest recorded STABLE_RELEASED, resume_stable works.
    stale_released = dict(partial_manifest)
    stale_released["state"] = sv.ReleaseState.STABLE_RELEASED.value
    assert sv.validate_promotion_candidate(
        action="resume_stable",
        candidate_rc_tag="v0.6.0rc2",
        approved_sha=SHA_A,
        rc_tag_sha=SHA_A,
        draft_target_version="0.6.0",
        latest_stable="v0.6.0",
        trusted_branch_contains_sha=True,
        existing_stable_tag_sha=SHA_A,
        manifest=stale_released,
    ).valid
    assert (
        sv.verify_stable_completion(partial_manifest["publication"])
        == sv.ReleaseState.STABLE_PARTIAL.value
    )
    assert (
        sv.verify_stable_completion(
            {
                "stable_tag": True,
                "github_release": True,
                "pypi": True,
                "docker_latest": True,
            }
        )
        == sv.ReleaseState.STABLE_RELEASED.value
    )
    assert (
        sv.verify_stable_completion(
            {
                "stable_tag": True,
                "github_release": True,
                "pypi": False,
                "docker_latest": True,
            }
        )
        == sv.ReleaseState.STABLE_PARTIAL.value
    )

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


def test_cli_entrypoints_smoke(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan_in = tmp_path / "plan.json"
    plan_in.write_text(
        json.dumps(
            {
                "latest_stable": "v0.5.9",
                "dev_head_sha": SHA_A,
                "active_rc_tag": "v0.5.10rc1",
                "active_rc_sha": SHA_A,
                "cumulative_prs": [],
                "tags": {"v0.5.9": SHA_C, "v0.5.10rc1": SHA_A},
            }
        ),
        encoding="utf-8",
    )
    assert sv.main(["plan", "--input", str(plan_in)]) == 0
    assert "SKIP_NO_CHANGES" in capsys.readouterr().out

    notes_in = tmp_path / "notes.json"
    notes_in.write_text(
        json.dumps(
            {
                "incremental_prs": [],
                "cumulative_prs": [],
                "prev_rc": "v0.5.10rc1",
                "latest_stable": "v0.5.9",
                "target_version": "0.5.10",
            }
        ),
        encoding="utf-8",
    )
    assert notes_draft.main(["render-notes", "--input", str(notes_in)]) == 0
    assert "v0.5.10" in capsys.readouterr().out

    assert (
        gates.main(
            [
                "verify-pypi-target",
                "--mode",
                "dry_run",
                "--repository-url",
                "https://test.pypi.org/legacy/",
            ]
        )
        == 0
    )
    assert (
        gates.main(
            [
                "verify-pypi-target",
                "--mode",
                "dry_run",
                "--repository-url",
                "https://upload.pypi.org/legacy/",
            ]
        )
        == 1
    )


def test_workflow_yaml_structure_and_safety_invariants() -> None:
    wf = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    raw_yaml = WORKFLOW_PATH.read_text(encoding="utf-8")
    triggers = wf.get("on") or wf.get(True)
    assert isinstance(triggers, dict)
    assert triggers["schedule"] == [{"cron": "0 2 */3 * *"}]
    assert triggers["issues"] == {"types": ["labeled"]}
    wd_inputs = triggers["workflow_dispatch"]["inputs"]
    assert wd_inputs["action"]["default"] == "dry_run"
    assert set(wd_inputs["action"]["options"]) == {
        "dry_run",
        "run_rc",
        "promote_stable",
        "resume_stable",
    }
    assert wf["env"]["PYTHONPATH"] == ".github/scripts"
    assert "RELEASE_AI_ENABLED" not in raw_yaml
    assert "RELEASE_AI_ENDPOINT" not in raw_yaml
    assert "RELEASE_AI_MODEL" not in raw_yaml
    assert "RC_WAIT_TIMEOUT_SEC" not in raw_yaml
    assert "STABLE_PUBLISH_WAIT_SEC" not in raw_yaml

    jobs = wf["jobs"]
    assert list(jobs.keys()) == [
        "plan",
        "generate-notes",
        "rc-publish",
        "stable-approve",
        "stable-promote",
    ]
    assert "AUTO_RELEASE_ENABLED" in jobs["plan"]["if"]
    assert "cut-rc" in jobs["plan"]["if"]
    assert jobs["plan"]["permissions"]["contents"] == "write"
    assert "actions" not in jobs["plan"]["permissions"]
    assert any(
        "python3 -m release.cli plan" in s.get("run", "") for s in jobs["plan"]["steps"]
    )
    assert "resume_stable" not in jobs["generate-notes"]["if"]
    assert jobs["generate-notes"]["permissions"] == {
        "contents": "read",
        "pull-requests": "read",
    }
    notes_env = str(jobs["generate-notes"]["steps"][-2].get("env", {}))
    assert "RELEASE_AI_API_KEY" in notes_env
    assert jobs["rc-publish"]["environment"] == "rc-release"
    assert "rc_gate_verdict == 'PASS'" in jobs["rc-publish"]["if"]
    assert "github.event_name == 'workflow_dispatch'" in jobs["rc-publish"]["if"]
    assert "issues" not in jobs["rc-publish"]["permissions"]
    assert "issues" not in jobs["stable-promote"]["permissions"]
    assert jobs["rc-publish"]["concurrency"]["cancel-in-progress"] is False
    assert any(
        "Configure git committer" == s.get("name") for s in jobs["rc-publish"]["steps"]
    )
    assert any(
        "python3 -m release.cli publish-rc" in s.get("run", "")
        for s in jobs["rc-publish"]["steps"]
    )

    assert jobs["stable-approve"]["environment"] == "stable-release"
    assert "github.repository == 'LMCache/LMCache'" in jobs["stable-approve"]["if"]
    assert "needs.generate-notes.result == 'skipped'" in jobs["stable-approve"]["if"]
    assert "concurrency" not in jobs["stable-approve"]
    assert "stable-approve" in jobs["stable-promote"]["needs"]
    assert "environment" not in jobs["stable-promote"]
    assert "github.repository == 'LMCache/LMCache'" in jobs["stable-promote"]["if"]
    assert "needs.generate-notes.result == 'skipped'" in jobs["stable-promote"]["if"]
    assert jobs["stable-promote"]["permissions"]["actions"] == "write"
    assert jobs["stable-promote"]["concurrency"]["cancel-in-progress"] is False
    assert any(
        "python3 -m release.cli promote-stable" in s.get("run", "")
        for s in jobs["stable-promote"]["steps"]
    )
    promote_env = str(jobs["stable-promote"]["steps"][-1].get("env", {}))
    assert "needs.plan.outputs.next_rc_tag" in promote_env
    assert "needs.plan.outputs.target_sha" in promote_env
    assert "EXPECTED_RELEASE_ID" in promote_env
    rc_env = str(jobs["rc-publish"]["steps"][-1].get("env", {}))
    assert "RELEASE_BOT_TOKEN" in promote_env
    assert "RELEASE_BOT_TOKEN" in rc_env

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


def test_required_rc_checks_and_stale_candidate_and_registry_port_guards() -> None:
    assert gates.parse_required_rc_checks(None) == list(
        gates.DEFAULT_REQUIRED_RC_CHECKS
    )
    assert gates.parse_required_rc_checks("") == list(gates.DEFAULT_REQUIRED_RC_CHECKS)
    with pytest.raises(ValueError):
        gates.parse_required_rc_checks("[]")
    with pytest.raises(ValueError):
        gates.parse_required_rc_checks(" , , ")

    empty_gate = gates.evaluate_rc_gate(
        ci_results={}, required_checks=[], expected_sha=SHA_A
    )
    assert empty_gate.verdict == "BLOCK"
    assert empty_gate.passed is False

    # Port-qualified tagless Docker image without digest must be flagged unpinned.
    assert gates._has_unpinned_tag("localhost:5000/lmcache", digest="") is True
    assert (
        gates._has_unpinned_tag("localhost:5000/lmcache", digest="@sha256:abc") is False
    )

    # Missing manifest on promote_stable must fail closed.
    missing_manifest = sv.validate_promotion_candidate(
        action="promote_stable",
        candidate_rc_tag="v0.6.0rc2",
        approved_sha=SHA_A,
        latest_stable="v0.5.9",
        rc_tag_sha=SHA_A,
        trusted_branch_contains_sha=True,
        draft_target_version="0.6.0",
        existing_stable_tag_sha=None,
        manifest=None,
    )
    assert missing_manifest.valid is False

    # Stale candidate promoted after Draft moved from rc1 -> rc2 must be rejected.
    stale = sv.validate_promotion_candidate(
        action="promote_stable",
        candidate_rc_tag="v0.6.0rc1",
        approved_sha=SHA_A,
        latest_stable="v0.5.9",
        rc_tag_sha=SHA_A,
        trusted_branch_contains_sha=True,
        draft_target_version="0.6.0",
        existing_stable_tag_sha=None,
        manifest={
            "version": "0.6.0",
            "candidate": {"tag": "v0.6.0rc2", "source_sha": SHA_B},
        },
    )
    assert stale.valid is False
    assert any("Stale candidate" in err for err in stale.errors)


def test_cli_integration_promote_resume_retry_and_maintainer_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts_root = str(REPO_ROOT / ".github" / "scripts")
    if scripts_root not in sys.path:
        sys.path.insert(0, scripts_root)
    # Third Party / Dynamic
    # Third Party
    from release import cli, github_api, registry

    summary_file = tmp_path / "summary.md"
    notes_file = tmp_path / "notes.json"
    notes_file.write_text(
        json.dumps(
            {
                "target_sha": SHA_A,
                "rc_notes": "rc",
                "stable_notes": "stable",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("GH_TOKEN", "bot-token-test")
    monkeypatch.setenv("GITHUB_REPOSITORY", "LMCache/LMCache")
    monkeypatch.setenv("ACTOR", "maintainer-user")
    monkeypatch.setenv("MODE", "promote_stable")
    monkeypatch.setenv("CANDIDATE_RC_TAG", "v0.6.0rc2")
    monkeypatch.setenv("APPROVED_SHA", SHA_A)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)

    manifest_rc2 = {
        "schema_version": 1,
        "release_id": "42",
        "state": sv.ReleaseState.FROZEN.value,
        "version": "0.6.0",
        "previous_stable": "0.5.9",
        "candidate": {"tag": "v0.6.0rc2", "source_sha": SHA_A, "approved_sha": ""},
        "artifacts": {},
        "publication": {},
    }
    initial_body = _make_dashboard_body(freeze=True, manual_note="initial note")
    initial_body = notes_draft.merge_draft_dashboard(
        existing_body=initial_body,
        target_version="0.6.0",
        auto_notes="old",
        auto_status="frozen",
        manifest_block=sv.render_manifest(manifest_rc2),
    )
    edited_during_poll = notes_draft.merge_draft_dashboard(
        existing_body=_make_dashboard_body(
            freeze=True, manual_note="maintainer edit during polling"
        ),
        target_version="0.6.0",
        auto_notes="old",
        auto_status="publishing",
        manifest_block=sv.render_manifest(
            {**manifest_rc2, "state": sv.ReleaseState.STABLE_PUBLISHING.value}
        ),
    )
    patched_bodies: list[str] = []

    monkeypatch.setattr(github_api, "check_actor_role", lambda r, a: "maintain")
    monkeypatch.setattr(
        github_api,
        "list_open_release_trackers",
        lambda r, tracker_label="release-tracker": [],
    )
    monkeypatch.setattr(
        github_api, "list_tags", lambda: {"v0.5.9": SHA_B, "v0.6.0rc2": SHA_A}
    )
    monkeypatch.setattr(
        github_api,
        "list_releases",
        lambda r: [
            {"id": 1, "tag_name": "v0.5.9", "draft": False, "prerelease": False},
            {
                "id": 42,
                "tag_name": "v0.6.0",
                "draft": True,
                "prerelease": False,
                "body": initial_body,
            },
        ],
    )
    monkeypatch.setattr(
        github_api,
        "tag_sha",
        lambda t: SHA_A if t in ("v0.6.0rc2", "v0.6.0") else None,
    )
    monkeypatch.setattr(github_api, "is_ancestor", lambda a, b: True)
    monkeypatch.setattr(github_api, "run_git", lambda args: "")
    monkeypatch.setattr(
        github_api,
        "get_release_by_id",
        lambda r, rid: {"id": 42, "body": edited_during_poll},
    )

    def _mock_patch(r: str, rid: Any, payload: dict[str, Any]) -> dict[str, Any]:
        if "body" in payload:
            patched_bodies.append(str(payload["body"]))
        return {"id": 42}

    monkeypatch.setattr(github_api, "patch_release", _mock_patch)
    # 1) publish.yml concluded failure -> MUST NOT mark STABLE_RELEASED even when
    #    PyPI and Docker report PRESENT.
    monkeypatch.setattr(
        github_api,
        "get_latest_publish_run",
        lambda r, tag: {
            "id": 99,
            "event": "release",
            "path": ".github/workflows/publish.yml",
            "head_branch": tag,
            "head_sha": SHA_A,
            "status": "completed",
            "conclusion": "failure",
            "run_attempt": 1,
        },
    )
    monkeypatch.setattr(
        registry,
        "probe_pypi_version",
        lambda v: registry.PyPIVersionProbe(
            status=registry.RegistryStatus.PRESENT, files=[{"filename": "a.whl"}]
        ),
    )
    monkeypatch.setattr(
        registry,
        "verify_docker_latest_parity",
        lambda r, t: (registry.RegistryStatus.PRESENT, "ok"),
    )
    real_df = REPO_ROOT / "docker" / "Dockerfile"
    real_df_text = real_df.read_text(encoding="utf-8")
    git_show_calls: list[list[str]] = []

    def _mock_run_git(args: list[str]) -> str:
        git_show_calls.append(args)
        if args[:1] == ["show"] and args[1].endswith("docker/Dockerfile"):
            return real_df_text
        return ""

    monkeypatch.setattr(github_api, "run_git", _mock_run_git)
    rc = cli.cmd_promote_stable(notes_in=notes_file)
    assert rc == 1
    assert ["show", f"{SHA_A}:docker/Dockerfile"] in git_show_calls
    assert "STABLE_PARTIAL" in patched_bodies[-1]
    assert "maintainer edit during polling" in patched_bodies[-1]

    # 2) Build source SHA mismatch -> MUST NOT mark STABLE_RELEASED.
    monkeypatch.setattr(
        github_api,
        "get_latest_publish_run",
        lambda r, tag: {
            "id": 99,
            "event": "release",
            "path": ".github/workflows/publish.yml",
            "head_branch": tag,
            "head_sha": SHA_B,
            "status": "completed",
            "conclusion": "success",
            "run_attempt": 1,
        },
    )
    rc_sha = cli.cmd_promote_stable(notes_in=notes_file)
    assert rc_sha == 1
    assert "Build source SHA verification failed" in summary_file.read_text(
        encoding="utf-8"
    )

    # 3) resume_stable auto-fills from single unfinished manifest, preserves
    #    previous_stable/notes, and refuses blind rerun when a secondary PyPI
    #    package (e.g. lmcache-cli) is already PRESENT.
    partial_manifest = {
        **manifest_rc2,
        "state": sv.ReleaseState.STABLE_PARTIAL.value,
        "candidate": {"tag": "v0.6.0rc2", "source_sha": SHA_A, "approved_sha": SHA_A},
        "publication": {
            "stable_tag": True,
            "github_release": True,
            "pypi": False,
            "docker_latest": False,
        },
    }
    partial_body = notes_draft.merge_draft_dashboard(
        existing_body=initial_body,
        target_version="0.6.0",
        auto_notes="preserved stable notes",
        auto_status="partial",
        manifest_block=sv.render_manifest(partial_manifest),
    )
    monkeypatch.setenv("MODE", "resume_stable")
    monkeypatch.setenv("CANDIDATE_RC_TAG", "")
    monkeypatch.setenv("APPROVED_SHA", "")
    monkeypatch.setattr(
        github_api,
        "list_releases",
        lambda r: [
            {"id": 1, "tag_name": "v0.5.9", "draft": False, "prerelease": False},
            {
                "id": 42,
                "tag_name": "v0.6.0",
                "draft": False,
                "prerelease": False,
                "body": partial_body,
            },
        ],
    )
    monkeypatch.setattr(
        registry,
        "probe_pypi_version",
        lambda v, package="lmcache": registry.PyPIVersionProbe(
            status=(
                registry.RegistryStatus.PRESENT
                if package == "lmcache-cli"
                else registry.RegistryStatus.MISSING
            ),
            files=[{"filename": "cli.whl"}] if package == "lmcache-cli" else [],
        ),
    )
    rerun_called = False

    def _fail_rerun(r: str, rid: Any) -> None:
        nonlocal rerun_called
        rerun_called = True

    monkeypatch.setattr(github_api, "rerun_failed_jobs", _fail_rerun)
    monkeypatch.setattr(
        github_api,
        "get_latest_publish_run",
        lambda r, tag: {
            "id": 99,
            "event": "release",
            "path": ".github/workflows/publish.yml",
            "head_branch": tag,
            "head_sha": SHA_A,
            "status": "completed",
            "conclusion": "failure",
            "run_attempt": 1,
        },
    )
    monkeypatch.setattr(
        github_api,
        "list_failed_run_jobs",
        lambda r, rid: [
            {"name": "Build MUSA wheel", "html_url": "https://example.com/job/1"}
        ],
    )
    patches_before_resume = len(patched_bodies)
    rc_resume = cli.cmd_promote_stable(notes_in=tmp_path / "missing_notes.json")
    assert rc_resume == 1
    assert rerun_called is False
    # P1 #1: Manifest must stay STABLE_PARTIAL (never reset/overwritten on refuse).
    assert len(patched_bodies) == patches_before_resume
    summary_text = summary_file.read_text(encoding="utf-8")
    assert "lmcache-cli=PRESENT" in summary_text
    assert "Build MUSA wheel" in summary_text

    # 4) Registry UNKNOWN in cmd_plan must fail closed rather than assume present.
    plan_out = tmp_path / "plan.json"
    prs_out = tmp_path / "prs.json"
    monkeypatch.setenv("EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("INPUT_ACTION", "dry_run")
    monkeypatch.setattr(
        github_api,
        "list_open_release_trackers",
        lambda r, tracker_label="release-tracker": [],
    )
    monkeypatch.setattr(github_api, "run_git", lambda args: SHA_A)
    monkeypatch.setattr(
        registry,
        "probe_pypi_versions",
        lambda pkg="lmcache": registry.PyPIVersionsProbe(
            status=registry.RegistryStatus.UNKNOWN, error="timeout"
        ),
    )
    assert cli.cmd_plan(plan_out=plan_out, prs_out=prs_out) == 1

    # 5) RETRY_ACTIVE_RC writes actionable summary even with no new commits.
    monkeypatch.setattr(
        registry,
        "probe_pypi_versions",
        lambda pkg="lmcache": registry.PyPIVersionsProbe(
            status=registry.RegistryStatus.PRESENT, versions=["0.5.9", "0.6.0rc2"]
        ),
    )
    monkeypatch.setattr(
        registry,
        "probe_docker_manifest",
        lambda repo, tag: registry.DockerManifestProbe(
            status=registry.RegistryStatus.MISSING
        ),
    )
    monkeypatch.setattr(
        github_api,
        "list_releases",
        lambda r: [
            {"id": 1, "tag_name": "v0.5.9", "draft": False, "prerelease": False},
            {"id": 2, "tag_name": "v0.6.0rc2", "draft": False, "prerelease": True},
        ],
    )
    monkeypatch.setattr(
        github_api,
        "list_merged_prs_in_range",
        lambda r, b, h, **kw: [],
    )
    monkeypatch.setattr(
        github_api,
        "collect_ci_results",
        lambda r, s: {
            name: {"status": "success", "sha": s}
            for name in gates.DEFAULT_REQUIRED_RC_CHECKS
        },
    )
    assert cli.cmd_plan(plan_out=plan_out, prs_out=prs_out) == 0
    assert "Active RC Missing Artifacts" in summary_file.read_text(encoding="utf-8")


def test_round2_regressions_rc_rollback_git_error_and_resume_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts_root = str(REPO_ROOT / ".github" / "scripts")
    if scripts_root not in sys.path:
        sys.path.insert(0, scripts_root)
    # Third Party / Dynamic
    # Third Party
    from release import cli, github_api

    # 1) git rev-list failure must raise RuntimeError (never return empty PR list).
    monkeypatch.setattr(
        github_api.subprocess,
        "run",
        lambda *a, **kw: type(
            "P", (), {"returncode": 128, "stdout": "", "stderr": "bad revision"}
        )(),
    )
    with pytest.raises(RuntimeError, match="git rev-list"):
        github_api.list_commit_shas_in_range("v0.5.9", "HEAD")

    # 2) Stale RC2 cannot roll back Draft when RC3 already exists.
    monkeypatch.setenv("GH_TOKEN", "bot-token-test")
    monkeypatch.setenv("GITHUB_REPOSITORY", "LMCache/LMCache")
    monkeypatch.setenv("NEXT_RC_TAG", "v0.6.0rc2")
    monkeypatch.setenv("TARGET_VERSION", "0.6.0")
    monkeypatch.setenv("TARGET_SHA", SHA_A)
    monkeypatch.setenv("INPUT_CONFIRM_DOWNGRADE", "false")
    monkeypatch.setattr(
        github_api,
        "list_tags",
        lambda: {"v0.5.9": SHA_B, "v0.6.0rc2": SHA_A, "v0.6.0rc3": SHA_A},
    )
    monkeypatch.setattr(
        github_api,
        "list_releases",
        lambda r: [
            {"id": 1, "tag_name": "v0.5.9", "draft": False, "prerelease": False}
        ],
    )
    assert cli.cmd_publish_rc(notes_in=tmp_path / "unused.json") == 1

    # 3) cmd_plan(resume_stable) must keep manifest.previous_stable as
    #    notes_base_ref and skip querying PRs.
    manifest_pub = {
        "schema_version": 1,
        "release_id": "42",
        "state": sv.ReleaseState.STABLE_PARTIAL.value,
        "version": "0.6.0",
        "previous_stable": "0.5.9",
        "candidate": {"tag": "v0.6.0rc2", "source_sha": SHA_A, "approved_sha": SHA_A},
        "artifacts": {},
        "publication": {"stable_tag": True, "github_release": True},
    }
    pub_body = notes_draft.merge_draft_dashboard(
        existing_body=_make_dashboard_body(freeze=True, manual_note="keep me"),
        target_version="0.6.0",
        auto_notes="keep notes",
        auto_status="partial",
        manifest_block=sv.render_manifest(manifest_pub),
    )
    monkeypatch.setenv("EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("INPUT_ACTION", "resume_stable")
    monkeypatch.setenv("INPUT_CANDIDATE_RC_TAG", "")
    monkeypatch.setenv("INPUT_APPROVED_SHA", "")
    monkeypatch.setattr(
        github_api,
        "list_open_release_trackers",
        lambda r, tracker_label="release-tracker": [],
    )
    monkeypatch.setattr(github_api, "run_git", lambda args: SHA_A)
    monkeypatch.setattr(github_api, "is_ancestor", lambda a, b: True)
    monkeypatch.setattr(
        github_api,
        "list_tags",
        lambda: {"v0.5.9": SHA_B, "v0.6.0rc2": SHA_A, "v0.6.0": SHA_A},
    )
    monkeypatch.setattr(
        github_api,
        "list_releases",
        lambda r: [
            {"id": 1, "tag_name": "v0.5.9", "draft": False, "prerelease": False},
            {
                "id": 42,
                "tag_name": "v0.6.0",
                "draft": False,
                "prerelease": False,
                "body": pub_body,
            },
        ],
    )
    monkeypatch.setattr(
        github_api,
        "list_merged_prs_in_range",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not fetch PRs")),
    )
    plan_out = tmp_path / "resume_plan.json"
    prs_out = tmp_path / "resume_prs.json"
    assert cli.cmd_plan(plan_out=plan_out, prs_out=prs_out) == 0
    saved = json.loads(plan_out.read_text(encoding="utf-8"))
    assert saved["notes_base_ref"] == "v0.5.9"
    assert saved["next_rc_tag"] == "v0.6.0rc2"
    assert saved["target_sha"] == SHA_A


def test_round3_recovery_and_validation_invariants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts_root = str(REPO_ROOT / ".github" / "scripts")
    if scripts_root not in sys.path:
        sys.path.insert(0, scripts_root)
    # Third Party
    from release import cli, github_api, registry

    # 1) Resume with different candidate tag (same SHA) must be blocked.
    mismatched_resume = sv.validate_promotion_candidate(
        action="resume_stable",
        candidate_rc_tag="v0.6.0rc1",
        approved_sha=SHA_A,
        latest_stable="v0.5.9",
        rc_tag_sha=SHA_A,
        trusted_branch_contains_sha=True,
        draft_target_version="0.6.0",
        existing_stable_tag_sha=SHA_A,
        manifest={
            "state": sv.ReleaseState.STABLE_PARTIAL.value,
            "version": "0.6.0",
            "candidate": {
                "tag": "v0.6.0rc2",
                "source_sha": SHA_A,
                "approved_sha": SHA_A,
            },
            "publication": {},
        },
    )
    assert mismatched_resume.valid is False
    assert any("candidate.tag" in err for err in mismatched_resume.errors)

    # 2) Deleted release after approval must raise ValueError (no orphan bypass).
    monkeypatch.setattr(github_api, "is_ancestor", lambda a, b: True)
    with pytest.raises(ValueError, match="disappeared"):
        cli.resolve_and_validate_promotion(
            repo="LMCache/LMCache",
            mode="resume_stable",
            candidate_rc_tag="v0.6.0rc2",
            approved_sha=SHA_A,
            tags={"v0.5.9": SHA_B, "v0.6.0rc2": SHA_A, "v0.6.0": SHA_A},
            releases=[],
            latest_stable="v0.5.9",
            expected_release_id="42",
        )

    # 3) confirm_downgrade=true must STILL block RC ordinal rollback on same base.
    monkeypatch.setenv("GH_TOKEN", "bot-token-test")
    monkeypatch.setenv("GITHUB_REPOSITORY", "LMCache/LMCache")
    monkeypatch.setenv("NEXT_RC_TAG", "v0.6.0rc2")
    monkeypatch.setenv("TARGET_VERSION", "0.6.0")
    monkeypatch.setenv("TARGET_SHA", SHA_A)
    monkeypatch.setenv("INPUT_CONFIRM_DOWNGRADE", "true")
    monkeypatch.setattr(
        github_api,
        "list_tags",
        lambda: {"v0.5.9": SHA_B, "v0.6.0rc2": SHA_A, "v0.6.0rc3": SHA_A},
    )
    monkeypatch.setattr(
        github_api,
        "list_releases",
        lambda r: [
            {"id": 1, "tag_name": "v0.5.9", "draft": False, "prerelease": False}
        ],
    )
    assert cli.cmd_publish_rc(notes_in=tmp_path / "unused.json") == 1

    # 4) RC tag exists in git but GitHub Pre-release is missing -> recover it.
    plan_out = tmp_path / "recover_plan.json"
    prs_out = tmp_path / "recover_prs.json"
    monkeypatch.setenv("EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("INPUT_ACTION", "run_rc")
    monkeypatch.setenv("ACTOR", "maintainer-user")
    monkeypatch.setattr(github_api, "check_actor_role", lambda r, a: "maintain")
    monkeypatch.setenv("INPUT_CONFIRM_DOWNGRADE", "false")
    monkeypatch.setattr(
        github_api,
        "list_open_release_trackers",
        lambda r, tracker_label="release-tracker": [],
    )
    monkeypatch.setattr(github_api, "run_git", lambda args: SHA_A)
    monkeypatch.setattr(
        github_api,
        "list_tags",
        lambda: {"v0.5.9": SHA_B, "v0.6.0rc2": SHA_A},
    )
    monkeypatch.setattr(
        github_api,
        "list_releases",
        lambda r: [
            {"id": 1, "tag_name": "v0.5.9", "draft": False, "prerelease": False}
        ],
    )
    monkeypatch.setattr(
        registry,
        "probe_pypi_versions",
        lambda pkg="lmcache": registry.PyPIVersionsProbe(
            status=registry.RegistryStatus.PRESENT, versions=["0.5.9"]
        ),
    )
    monkeypatch.setattr(
        registry,
        "probe_pypi_version",
        lambda v, package="lmcache": registry.PyPIVersionProbe(
            status=registry.RegistryStatus.MISSING
        ),
    )
    monkeypatch.setattr(
        registry,
        "probe_docker_manifest",
        lambda repo, tag: registry.DockerManifestProbe(
            status=registry.RegistryStatus.MISSING
        ),
    )
    monkeypatch.setattr(
        github_api, "list_merged_prs_in_range", lambda r, b, h, **kw: []
    )
    monkeypatch.setattr(
        github_api,
        "collect_ci_results",
        lambda r, s: {
            name: {"status": "success", "sha": s}
            for name in gates.DEFAULT_REQUIRED_RC_CHECKS
        },
    )
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    assert cli.cmd_plan(plan_out=plan_out, prs_out=prs_out) == 0
    rec = json.loads(plan_out.read_text(encoding="utf-8"))
    assert rec["decision"] == "RECOVER_RC_PRERELEASE"
    assert rec["should_cut_rc"] is True
    assert rec["next_rc_tag"] == "v0.6.0rc2"

    # 5) get_workflow_run_by_id finds runs outside the latest 20 window.
    monkeypatch.setattr(
        github_api.subprocess,
        "run",
        lambda *a, **kw: type(
            "P",
            (),
            {
                "returncode": 0,
                "stdout": json.dumps(
                    {
                        "id": 46877665948,
                        "head_branch": "v0.5.9",
                        "head_sha": SHA_B,
                        "status": "completed",
                        "conclusion": "failure",
                    }
                ),
            },
        )(),
    )
    found = github_api.get_workflow_run_by_id("LMCache/LMCache", 46877665948)
    assert found is not None and found["id"] == 46877665948

    # 6) Resume encountering registry UNKNOWN leaves manifest untouched.
    unknown_manifest = {
        "schema_version": 1,
        "release_id": "42",
        "state": sv.ReleaseState.STABLE_PARTIAL.value,
        "version": "0.6.0",
        "previous_stable": "0.5.9",
        "candidate": {"tag": "v0.6.0rc2", "source_sha": SHA_A, "approved_sha": SHA_A},
        "artifacts": {},
        "publication": {
            "stable_tag": True,
            "github_release": True,
            "pypi": True,
            "docker_latest": False,
        },
    }
    unknown_body = notes_draft.merge_draft_dashboard(
        existing_body=_make_dashboard_body(freeze=True, manual_note="keep me"),
        target_version="0.6.0",
        auto_notes="keep notes",
        auto_status="partial",
        manifest_block=sv.render_manifest(unknown_manifest),
    )
    monkeypatch.setenv("ACTOR", "maintainer-user")
    monkeypatch.setenv("MODE", "resume_stable")
    monkeypatch.setenv("CANDIDATE_RC_TAG", "v0.6.0rc2")
    monkeypatch.setenv("APPROVED_SHA", SHA_A)
    monkeypatch.setenv("EXPECTED_RELEASE_ID", "42")
    monkeypatch.setattr(github_api, "check_actor_role", lambda r, a: "maintain")
    monkeypatch.setattr(
        github_api,
        "list_open_release_trackers",
        lambda r, tracker_label="release-tracker": [],
    )
    monkeypatch.setattr(
        github_api,
        "list_tags",
        lambda: {"v0.5.9": SHA_B, "v0.6.0rc2": SHA_A, "v0.6.0": SHA_A},
    )
    monkeypatch.setattr(
        github_api,
        "tag_sha",
        lambda t: SHA_A if t in ("v0.6.0rc2", "v0.6.0") else None,
    )
    monkeypatch.setattr(
        github_api,
        "list_releases",
        lambda r: [
            {"id": 1, "tag_name": "v0.5.9", "draft": False, "prerelease": False},
            {
                "id": 42,
                "tag_name": "v0.6.0",
                "draft": False,
                "prerelease": False,
                "body": unknown_body,
            },
        ],
    )
    real_df_text = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    monkeypatch.setattr(github_api, "run_git", lambda args: real_df_text)
    patch_calls: list[Any] = []

    def _mock_patch_unknown(r: str, rid: Any, p: dict[str, Any]) -> dict[str, Any]:
        patch_calls.append(p)
        return {}

    monkeypatch.setattr(github_api, "patch_release", _mock_patch_unknown)
    monkeypatch.setattr(
        registry,
        "probe_pypi_version",
        lambda v, package="lmcache": registry.PyPIVersionProbe(
            status=registry.RegistryStatus.UNKNOWN, error="network timeout"
        ),
    )
    monkeypatch.setattr(
        registry,
        "verify_docker_latest_parity",
        lambda r, t: (registry.RegistryStatus.UNKNOWN, "timeout"),
    )
    assert cli.cmd_promote_stable(notes_in=tmp_path / "unused.json") == 1
    assert patch_calls == []


def test_final_review_recovery_sha_run_identity_and_pagination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts_root = str(REPO_ROOT / ".github" / "scripts")
    if scripts_root not in sys.path:
        sys.path.insert(0, scripts_root)
    # Third Party
    from release import cli, github_api, registry

    # 1) RECOVER_RC_PRERELEASE uses RC SHA (SHA_A), NOT newer dev SHA (SHA_B),
    #    for BOTH PR collection and CI gate evaluation.
    checked_ci_shas: list[str] = []
    pr_ranges: list[tuple[str | None, str]] = []
    monkeypatch.setenv("GITHUB_REPOSITORY", "LMCache/LMCache")
    monkeypatch.setenv("EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("INPUT_ACTION", "run_rc")
    monkeypatch.setenv("ACTOR", "maintainer-user")
    monkeypatch.setattr(github_api, "check_actor_role", lambda r, a: "maintain")
    monkeypatch.setenv("INPUT_CONFIRM_DOWNGRADE", "false")
    monkeypatch.setattr(
        github_api,
        "list_open_release_trackers",
        lambda r, tracker_label="release-tracker": [],
    )
    monkeypatch.setattr(github_api, "run_git", lambda args: SHA_B)
    monkeypatch.setattr(
        github_api,
        "list_tags",
        lambda: {"v0.5.9": SHA_B, "v0.6.0rc1": SHA_B, "v0.6.0rc2": SHA_A},
    )
    monkeypatch.setattr(
        github_api,
        "list_releases",
        lambda r: [
            {"id": 1, "tag_name": "v0.5.9", "draft": False, "prerelease": False}
        ],
    )
    monkeypatch.setattr(
        registry,
        "probe_pypi_versions",
        lambda pkg="lmcache": registry.PyPIVersionsProbe(
            status=registry.RegistryStatus.PRESENT, versions=["0.5.9"]
        ),
    )
    monkeypatch.setattr(
        registry,
        "probe_pypi_version",
        lambda v, package="lmcache": registry.PyPIVersionProbe(
            status=registry.RegistryStatus.MISSING
        ),
    )
    monkeypatch.setattr(
        registry,
        "probe_docker_manifest",
        lambda repo, tag: registry.DockerManifestProbe(
            status=registry.RegistryStatus.MISSING
        ),
    )

    def _record_pr_range(
        repo: str, base_ref: str | None, head_ref: str, **kw: Any
    ) -> list[dict[str, Any]]:
        pr_ranges.append((base_ref, head_ref))
        return []

    def _record_ci(repo: str, sha: str) -> dict[str, dict[str, str]]:
        checked_ci_shas.append(sha)
        return {
            name: {"status": "success", "sha": sha}
            for name in gates.DEFAULT_REQUIRED_RC_CHECKS
        }

    monkeypatch.setattr(github_api, "list_merged_prs_in_range", _record_pr_range)
    monkeypatch.setattr(github_api, "collect_ci_results", _record_ci)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    plan_out = tmp_path / "rec_plan.json"
    prs_out = tmp_path / "rec_prs.json"
    assert cli.cmd_plan(plan_out=plan_out, prs_out=prs_out) == 0
    rec = json.loads(plan_out.read_text(encoding="utf-8"))
    assert rec["decision"] == "RECOVER_RC_PRERELEASE"
    assert rec["target_sha"] == SHA_A
    assert rec["prev_rc_tag"] == "v0.6.0rc1"
    assert checked_ci_shas == [SHA_A]
    assert pr_ranges == [("v0.5.9", SHA_A), ("v0.6.0rc1", SHA_A)]

    # 2) Saved publish_run_id pointing to a non-release push run must NOT be
    #    rerun on resume_stable.
    saved_manifest = {
        "schema_version": 1,
        "release_id": "42",
        "publish_run_id": "555",
        "state": sv.ReleaseState.STABLE_PARTIAL.value,
        "version": "0.6.0",
        "previous_stable": "0.5.9",
        "candidate": {"tag": "v0.6.0rc2", "source_sha": SHA_A, "approved_sha": SHA_A},
        "artifacts": {},
        "publication": {
            "stable_tag": True,
            "github_release": True,
            "pypi": False,
            "docker_latest": False,
        },
    }
    saved_body = notes_draft.merge_draft_dashboard(
        existing_body=_make_dashboard_body(freeze=True, manual_note="keep me"),
        target_version="0.6.0",
        auto_notes="keep notes",
        auto_status="partial",
        manifest_block=sv.render_manifest(saved_manifest),
    )
    monkeypatch.setenv("GH_TOKEN", "bot-token-test")
    monkeypatch.setenv("ACTOR", "maintainer-user")
    monkeypatch.setenv("MODE", "resume_stable")
    monkeypatch.setenv("CANDIDATE_RC_TAG", "v0.6.0rc2")
    monkeypatch.setenv("APPROVED_SHA", SHA_A)
    monkeypatch.setenv("EXPECTED_RELEASE_ID", "42")
    monkeypatch.setattr(github_api, "check_actor_role", lambda r, a: "maintain")
    monkeypatch.setattr(
        github_api,
        "list_open_release_trackers",
        lambda r, tracker_label="release-tracker": [],
    )
    monkeypatch.setattr(github_api, "is_ancestor", lambda a, b: True)
    monkeypatch.setattr(
        github_api,
        "list_tags",
        lambda: {"v0.5.9": SHA_B, "v0.6.0rc2": SHA_A, "v0.6.0": SHA_A},
    )
    monkeypatch.setattr(
        github_api,
        "tag_sha",
        lambda t: SHA_A if t in ("v0.6.0rc2", "v0.6.0") else None,
    )
    monkeypatch.setattr(
        github_api,
        "list_releases",
        lambda r: [
            {"id": 1, "tag_name": "v0.5.9", "draft": False, "prerelease": False},
            {
                "id": 42,
                "tag_name": "v0.6.0",
                "draft": False,
                "prerelease": False,
                "body": saved_body,
            },
        ],
    )
    real_df_text = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    monkeypatch.setattr(github_api, "run_git", lambda args: real_df_text)
    monkeypatch.setattr(
        registry,
        "probe_pypi_version",
        lambda v, package="lmcache": registry.PyPIVersionProbe(
            status=registry.RegistryStatus.MISSING
        ),
    )
    monkeypatch.setattr(
        registry,
        "verify_docker_latest_parity",
        lambda r, t: (registry.RegistryStatus.MISSING, "missing"),
    )
    monkeypatch.setattr(
        github_api,
        "get_workflow_run_by_id",
        lambda r, rid: {
            "id": 555,
            "event": "release",
            "path": ".github/workflows/other_publish.yml",
            "head_branch": "v0.6.0",
            "head_sha": SHA_A,
            "status": "completed",
            "conclusion": "failure",
        },
    )
    rerun_called = False

    def _never_rerun(r: str, rid: Any) -> None:
        nonlocal rerun_called
        rerun_called = True

    monkeypatch.setattr(github_api, "rerun_failed_jobs", _never_rerun)
    monkeypatch.setattr(
        github_api, "get_release_by_id", lambda r, rid: {"body": saved_body}
    )
    monkeypatch.setattr(github_api, "patch_release", lambda r, rid, p: {})
    assert cli.cmd_promote_stable(notes_in=tmp_path / "unused.json") == 1
    assert rerun_called is False

    # 3) Paginated get_latest_publish_run finds runs on page 2+.
    monkeypatch.setattr(
        github_api,
        "run_gh_json",
        lambda args, **kw: [
            {
                "workflow_runs": [
                    {
                        "id": 1,
                        "event": "release",
                        "head_branch": "v0.6.1",
                    }
                ]
            },
            {
                "workflow_runs": [
                    {
                        "id": 2,
                        "event": "release",
                        "head_branch": "v0.5.9",
                    }
                ]
            },
        ],
    )
    paged_run = github_api.get_latest_publish_run("LMCache/LMCache", "v0.5.9")
    assert paged_run is not None and paged_run["id"] == 2


def test_tracker_issue_skip_and_lgtm_label_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts_root = str(REPO_ROOT / ".github" / "scripts")
    if scripts_root not in sys.path:
        sys.path.insert(0, scripts_root)
    # Third Party
    from release import cli, github_api, registry

    draft_manifest = {
        "schema_version": 1,
        "release_id": "42",
        "state": sv.ReleaseState.RC_ACTIVE.value,
        "version": "0.6.0",
        "previous_stable": "0.5.9",
        "candidate": {"tag": "v0.6.0rc2", "source_sha": SHA_A, "approved_sha": ""},
        "artifacts": {},
        "publication": {},
    }
    draft_body = notes_draft.merge_draft_dashboard(
        existing_body=_make_dashboard_body(freeze=False, manual_note="notes"),
        target_version="0.6.0",
        auto_notes="notes",
        auto_status="active",
        manifest_block=sv.render_manifest(draft_manifest),
    )
    releases = [
        {"id": 1, "tag_name": "v0.5.9", "draft": False, "prerelease": False},
        {"id": 2, "tag_name": "v0.6.0rc2", "draft": False, "prerelease": True},
        {
            "id": 42,
            "tag_name": "v0.6.0",
            "draft": True,
            "prerelease": False,
            "body": draft_body,
        },
    ]
    tags = {"v0.5.9": SHA_B, "v0.6.0rc2": SHA_A}

    monkeypatch.setenv("GITHUB_REPOSITORY", "LMCache/LMCache")
    monkeypatch.setenv("EVENT_NAME", "schedule")
    monkeypatch.setenv("INPUT_ACTION", "")
    monkeypatch.setattr(github_api, "run_git", lambda args: SHA_B)
    monkeypatch.setattr(github_api, "list_tags", lambda: tags)
    monkeypatch.setattr(github_api, "list_releases", lambda r: releases)
    monkeypatch.setattr(github_api, "is_ancestor", lambda a, b: True)
    monkeypatch.setattr(
        github_api, "list_merged_prs_in_range", lambda r, b, h, **kw: []
    )
    monkeypatch.setattr(
        github_api,
        "collect_ci_results",
        lambda r, s: {
            name: {"status": "success", "sha": s}
            for name in gates.DEFAULT_REQUIRED_RC_CHECKS
        },
    )
    monkeypatch.setattr(
        registry,
        "probe_pypi_versions",
        lambda pkg="lmcache": registry.PyPIVersionsProbe(
            status=registry.RegistryStatus.PRESENT, versions=["0.5.9", "0.6.0rc2"]
        ),
    )
    monkeypatch.setattr(
        registry,
        "probe_pypi_version",
        lambda v, package="lmcache": registry.PyPIVersionProbe(
            status=registry.RegistryStatus.PRESENT, files=[{"filename": "a.whl"}]
        ),
    )
    monkeypatch.setattr(
        registry,
        "probe_docker_manifest",
        lambda repo, tag: registry.DockerManifestProbe(
            status=registry.RegistryStatus.PRESENT,
            digest="sha256:1",
            manifest_valid=True,
        ),
    )
    # 1) skip label on open Release Tracking Issue freezes automatic RC cuts.
    monkeypatch.setattr(
        github_api,
        "list_open_release_trackers",
        lambda r, tracker_label="release-tracker": [
            {
                "number": 777,
                "title": "[Release] v0.6.0",
                "labels": [{"name": "release-tracker"}, {"name": "skip"}],
            }
        ],
    )
    plan_out = tmp_path / "skip_plan.json"
    prs_out = tmp_path / "skip_prs.json"
    assert cli.cmd_plan(plan_out=plan_out, prs_out=prs_out) == 0
    skip_res = json.loads(plan_out.read_text(encoding="utf-8"))
    assert skip_res["decision"] == "FROZEN"
    assert skip_res["should_cut_rc"] is False

    # 2) lgtm label by non-maintainer ("write") is rejected.
    monkeypatch.setenv("EVENT_NAME", "issues")
    monkeypatch.setenv("ACTOR", "outsider")
    monkeypatch.setenv("ISSUE_LABEL", "lgtm")
    monkeypatch.setenv("ISSUE_NUMBER", "777")
    monkeypatch.setenv("ISSUE_TITLE", "[Release] v0.6.0")
    monkeypatch.setattr(github_api, "check_actor_role", lambda r, a: "write")
    assert cli.cmd_plan(plan_out=plan_out, prs_out=prs_out) == 1

    # 3) lgtm label on wrong tracker issue (#500) is rejected even for admin.
    monkeypatch.setenv("ACTOR", "admin-user")
    monkeypatch.setenv("ISSUE_NUMBER", "500")
    monkeypatch.setenv("ISSUE_TITLE", "[Release] v0.5.10")
    monkeypatch.setattr(github_api, "check_actor_role", lambda r, a: "admin")
    assert cli.cmd_plan(plan_out=plan_out, prs_out=prs_out) == 1

    # 4) lgtm label by maintain on matching tracker resolves active RC cleanly.
    monkeypatch.setenv("ISSUE_NUMBER", "777")
    monkeypatch.setenv("ISSUE_TITLE", "[Release] v0.6.0")
    monkeypatch.setattr(github_api, "check_actor_role", lambda r, a: "maintain")
    assert cli.cmd_plan(plan_out=plan_out, prs_out=prs_out) == 0
    lgtm_res = json.loads(plan_out.read_text(encoding="utf-8"))
    assert lgtm_res["mode"] == "promote_stable"
    assert lgtm_res["next_rc_tag"] == "v0.6.0rc2"
    assert lgtm_res["target_sha"] == SHA_A
    assert lgtm_res["tracker_issue_number"] == "777"

    # 5) cut-rc label by non-maintainer is rejected; by maintain triggers run_rc.
    monkeypatch.setenv("EVENT_NAME", "issues")
    monkeypatch.setenv("ISSUE_LABEL", "cut-rc")
    monkeypatch.setenv("ISSUE_NUMBER", "777")
    monkeypatch.setenv("ACTOR", "outsider")
    monkeypatch.setattr(github_api, "check_actor_role", lambda r, a: "write")
    assert cli.cmd_plan(plan_out=plan_out, prs_out=prs_out) == 1

    monkeypatch.setenv("ACTOR", "maintainer-user")
    monkeypatch.setattr(github_api, "check_actor_role", lambda r, a: "maintain")
    monkeypatch.setattr(
        github_api,
        "list_open_release_trackers",
        lambda r, tracker_label="release-tracker": [
            {
                "number": 777,
                "title": "[Release] v0.6.0",
                "labels": [{"name": "release-tracker"}, {"name": "cut-rc"}],
            }
        ],
    )
    assert cli.cmd_plan(plan_out=plan_out, prs_out=prs_out) == 0
    cut_res = json.loads(plan_out.read_text(encoding="utf-8"))
    assert cut_res["mode"] == "run_rc"
    assert cut_res["should_cut_rc"] is True
    assert cut_res["next_rc_tag"] == "v0.6.0rc3"

    # 6) Manual workflow_dispatch run_rc by write user is rejected.
    monkeypatch.setenv("EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("INPUT_ACTION", "run_rc")
    monkeypatch.setenv("ACTOR", "write-user")
    monkeypatch.setattr(github_api, "check_actor_role", lambda r, a: "write")
    assert cli.cmd_plan(plan_out=plan_out, prs_out=prs_out) == 1

    # 7) cut-rc on stale tracker issue (#500, wrong version) is rejected.
    monkeypatch.setenv("EVENT_NAME", "issues")
    monkeypatch.setenv("ISSUE_LABEL", "cut-rc")
    monkeypatch.setenv("ISSUE_NUMBER", "500")
    monkeypatch.setenv("ACTOR", "maintainer-user")
    monkeypatch.setattr(github_api, "check_actor_role", lambda r, a: "maintain")
    assert cli.cmd_plan(plan_out=plan_out, prs_out=prs_out) == 1

    # 8) Duplicate trackers for same version fail closed regardless of order.
    monkeypatch.setenv("EVENT_NAME", "schedule")
    monkeypatch.setenv("INPUT_ACTION", "")
    monkeypatch.setattr(
        github_api,
        "list_open_release_trackers",
        lambda r, tracker_label="release-tracker": [
            {
                "number": 777,
                "title": "[Release] v0.6.0",
                "labels": [{"name": "release-tracker"}],
            },
            {
                "number": 778,
                "title": "[Release] v0.6.0",
                "labels": [{"name": "release-tracker"}, {"name": "skip"}],
            },
        ],
    )
    assert cli.cmd_plan(plan_out=plan_out, prs_out=prs_out) == 1

    # 9) remove_issue_label treats 404 as idempotent but warns on 403.
    monkeypatch.setattr(
        github_api.subprocess,
        "run",
        lambda *a, **kw: type(
            "P", (), {"returncode": 1, "stdout": "", "stderr": "HTTP 404 Not Found"}
        )(),
    )
    ok_404, warn_404 = github_api.remove_issue_label("LMCache/LMCache", 777, "cut-rc")
    assert ok_404 is True and warn_404 is None
    monkeypatch.setattr(
        github_api.subprocess,
        "run",
        lambda *a, **kw: type(
            "P", (), {"returncode": 1, "stdout": "", "stderr": "HTTP 403 Forbidden"}
        )(),
    )
    ok_403, warn_403 = github_api.remove_issue_label("LMCache/LMCache", 777, "cut-rc")
    assert ok_403 is False and warn_403 is not None and "#777" in warn_403


def test_release_skills_present_and_sanitized() -> None:
    expected_skills = ("release-note-formalizer", "release-message-formalizer")
    ticket_re = re.compile(r"\b" + "LM" + r"-\d+\b", re.IGNORECASE)
    for skill_name in expected_skills:
        skill_path = REPO_ROOT / ".claude" / "skills" / skill_name / "SKILL.md"
        assert skill_path.is_file(), f"Missing skill file: {skill_path}"
        content = skill_path.read_text(encoding="utf-8")
        assert content.startswith("---\n"), f"Missing frontmatter in {skill_name}"
        assert f"name: {skill_name}" in content
        assert "cacheblend" not in content.lower()
        assert not ticket_re.search(content)
