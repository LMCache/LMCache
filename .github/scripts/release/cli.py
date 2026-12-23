# SPDX-License-Identifier: Apache-2.0
"""CLI entry points for automated RC and manual stable release jobs."""

# Standard
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time

# Local
from . import github_api, registry
from .gates import (
    DEFAULT_RC_WAIT_TIMEOUT_SEC,
    GateResult,
    evaluate_rc_gate,
    parse_required_rc_checks,
    verify_stable_sha_pin,
)
from .notes_and_draft import (
    AUTO_NOTES_END,
    AUTO_NOTES_START,
    DEFAULT_AI_ENDPOINT,
    DEFAULT_AI_MODEL,
    generate_release_notes,
    merge_draft_dashboard,
    parse_release_control,
)
from .registry import RegistryStatus
from .state_and_version import (
    MANIFEST_END,
    MANIFEST_START,
    CandidateValidationResult,
    CyclePlan,
    ReleaseState,
    ReleaseTag,
    detect_unfinished_stable,
    find_lmcache_draft,
    is_publication_complete,
    parse_manifest,
    plan_rc_cycle,
    render_manifest,
    select_release_anchors,
    validate_promotion_candidate,
    verify_stable_completion,
)

logger = logging.getLogger(__name__)

RC_WAIT_TIMEOUT_SEC = DEFAULT_RC_WAIT_TIMEOUT_SEC
RC_CANDIDATE_HISTORY_LIMIT = 32
STABLE_PUBLISH_WAIT_SEC = 18000
VALID_MODES = frozenset({"dry_run", "run_rc", "promote_stable", "resume_stable"})
DOCKER_MAIN_REPO = "lmcache/vllm-openai"
PYPI_RELEASE_PACKAGES = (
    "lmcache",
    "lmcache-cli",
    "lmcache-client",
    "lmcache-nixl",
    "lmcache-rust-raw-block-io",
)
CORE_PUBLISH_JOB_NAMES = frozenset(
    {
        "Publish release to pypi.org",
        "Publish lmcache-cli release to pypi.org",
        "Publish lmcache-client release to pypi.org",
        "Publish lmcache-rust-raw-block-io release to pypi.org",
        "Publish lmcache-nixl release to pypi.org",
        "Publish multi-arch image manifests",
    }
)
TRACKER_LABEL = "release-tracker"
SKIP_LABELS = frozenset({"skip", "release:skip"})
LGTM_LABELS = frozenset({"lgtm", "release:lgtm"})
CUT_RC_LABELS = frozenset({"cut-rc", "release:rc"})
_TRACKER_ERRORS = (
    subprocess.CalledProcessError,
    OSError,
    ValueError,
    json.JSONDecodeError,
)


def _resolve_rc_wait_timeout_sec() -> int:
    """Return bounded RC wait timeout from env or ``RC_WAIT_TIMEOUT_SEC``."""
    raw = os.environ.get("RC_WAIT_TIMEOUT_SEC", "").strip()
    if not raw:
        return RC_WAIT_TIMEOUT_SEC
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid RC_WAIT_TIMEOUT_SEC={raw!r}") from exc
    if val <= 0:
        raise ValueError(f"RC_WAIT_TIMEOUT_SEC must be > 0, got {val}")
    return val


def resolve_active_tracker(
    repo: str,
    *,
    expected_version: str | None,
    expected_issue_number: str | None = None,
) -> dict[str, Any] | None:
    """Resolve the unique open Release Tracking Issue for ``expected_version``.

    Fails closed (raises ``ValueError``) if multiple open trackers exist for the
    same version, or if ``expected_issue_number`` does not match the unique open
    tracker. Returns ``None`` when ``expected_version`` is unknown.
    """
    if not expected_version or not expected_version.strip():
        if expected_issue_number:
            raise ValueError(
                "Cannot validate Release Tracking Issue without an active "
                "Draft target version"
            )
        return None
    expected_title = f"[Release] v{expected_version.strip().lstrip('v')}"
    trackers = github_api.list_open_release_trackers(repo, TRACKER_LABEL)
    matches = [
        iss
        for iss in trackers
        if str(iss.get("title") or "").strip() == expected_title
        and str(iss.get("state") or "open").lower() == "open"
    ]
    if len(matches) > 1:
        nums = [f"#{iss.get('number')}" for iss in matches]
        raise ValueError(
            f"Duplicate open Release Tracking Issues for {expected_title!r}: "
            f"{', '.join(nums)}; close duplicates before continuing"
        )
    if expected_issue_number:
        if not matches:
            raise ValueError(
                f"No open {TRACKER_LABEL!r} issue matching {expected_title!r} "
                f"(triggered by #{expected_issue_number})"
            )
        actual_num = str(matches[0].get("number") or "")
        if actual_num != str(expected_issue_number).strip():
            raise ValueError(
                f"Triggered issue #{expected_issue_number} does not match "
                f"active tracker #{actual_num} for {expected_title!r}"
            )
    return matches[0] if matches else None


def _tracker_has_skip_label(repo: str, target_version: str | None = None) -> bool:
    """Return True if the unique open tracker for ``target_version`` has ``skip``."""
    tracker = resolve_active_tracker(repo, expected_version=target_version)
    if not tracker:
        return False
    labels = {
        str(lbl.get("name") or "").strip().lower()
        for lbl in (tracker.get("labels") or [])
    }
    return bool(labels & SKIP_LABELS)


def _require_maintainer_actor(repo: str, actor: str, context: str) -> str | None:
    """Verify ``actor`` holds ``admin`` or ``maintain`` role; return error or None."""
    role = github_api.check_actor_role(repo, actor)
    if role not in {"admin", "maintain"}:
        return (
            f"Actor {actor!r} role_name {role!r} lacks admin/maintain "
            f"permission for {context}"
        )
    return None


def _extract_auto_notes(body: str | None) -> str:
    """Extract existing release notes verbatim for ``resume_stable``."""
    if not body:
        return ""
    if AUTO_NOTES_START in body and AUTO_NOTES_END in body:
        start = body.index(AUTO_NOTES_START) + len(AUTO_NOTES_START)
        end = body.index(AUTO_NOTES_END)
        return body[start:end].strip() if end >= start else ""
    if MANIFEST_START in body:
        return body[: body.index(MANIFEST_START)].strip()
    return body.strip()


def _extract_maintainer_notes(body: str | None) -> str:
    """Extract non-empty manual ``## Maintainer Notes`` text from a release body."""
    if not body:
        return ""
    heading = re.search(r"(?im)^##\s+Maintainer Notes\s*$", body)
    if not heading:
        return ""
    tail = body[heading.end() :]
    end_match = re.search(
        r"(?im)^(?:##\s+|<!--\s*(?:RELEASE_CONTROL|AUTO_NOTES|AUTO_STATUS|"
        r"RELEASE_MANIFEST)_START\s*-->)",
        tail,
    )
    section = tail[: end_match.start()] if end_match else tail
    cleaned = re.sub(r"<!--.*?-->", "", section, flags=re.DOTALL).strip()
    return cleaned


def _replace_manifest_block(body: str, pub_manifest: dict[str, Any]) -> str | None:
    """Replace only the embedded manifest comment block in ``body``."""
    if MANIFEST_START not in body or MANIFEST_END not in body:
        return None
    start = body.index(MANIFEST_START)
    end = body.index(MANIFEST_END) + len(MANIFEST_END)
    if end <= start:
        return None
    return f"{body[:start]}{render_manifest(pub_manifest)}{body[end:]}"


def _release_target_base_version(rel: dict[str, Any] | None) -> str | None:
    """Read the actual target base version from a GitHub release object."""
    if not rel:
        return None
    raw_tag = str(rel.get("tag_name") or "").strip()
    if raw_tag.startswith("untagged-"):
        raw_tag = ""
    raw = raw_tag or str(rel.get("name") or "").strip()
    if not raw:
        manifest = _safe_parse_manifest(rel.get("body"))
        raw = str((manifest or {}).get("version") or "").strip()
    if not raw:
        return None
    try:
        return ReleaseTag.parse_base_version(raw).base_str()
    except ValueError as exc:
        logger.warning("Could not parse release base version %r: %s", raw, exc)
        return raw


def _confirmed_rc_downgrade(
    draft_rel: dict[str, Any] | None, active_rc: str | None
) -> str | None:
    """Return a persisted lower target only when bound to the current RC anchor."""
    if not draft_rel or not active_rc:
        return None
    manifest = _safe_parse_manifest(draft_rel.get("body")) or {}
    if (
        manifest.get("state") != ReleaseState.RC_ACTIVE.value
        or manifest.get("confirmed_downgrade") is not True
        or manifest.get("downgraded_from_rc_tag") != active_rc
    ):
        return None
    raw_version = str(manifest.get("version") or "")
    try:
        version = ReleaseTag.parse_base_version(raw_version)
    except ValueError:
        return None
    if (
        version.base_str() != _release_target_base_version(draft_rel)
        or version >= ReleaseTag.parse(active_rc).to_stable()
    ):
        return None
    return version.base_str()


def _effective_rc_anchor(
    active_rc: str | None, target: str | None, tags: dict[str, str]
) -> str | None:
    """Use the newest RC for the confirmed target, not a superseded higher RC."""
    if not target:
        return active_rc
    matching = [
        parsed
        for tag in tags
        for parsed in (_parse_rc_or_none(tag),)
        if parsed and parsed.base_str() == target
    ]
    if not matching or not active_rc:
        return active_rc
    newest = max(matching).tag_name()
    if not github_api.is_ancestor(tags[active_rc], tags[newest]):
        # Fail closed rather than allowing the selected lower version to rewind
        # the source relative to the previously active RC.
        raise ValueError("Confirmed downgrade candidate rewinds the active RC source")
    return newest


def _published_stable_release(
    releases: list[dict[str, Any]], latest_stable: str
) -> dict[str, Any] | None:
    """Return the GitHub release dict matching ``latest_stable``, if present."""
    for rel in releases:
        if rel.get("draft") or rel.get("prerelease"):
            continue
        if str(rel.get("tag_name") or "").strip() == latest_stable:
            return rel
    return None


def _safe_parse_manifest(body: str | None) -> dict[str, Any] | None:
    """Parse an embedded release manifest, logging a warning if malformed."""
    try:
        return parse_manifest(body)
    except (ValueError, json.JSONDecodeError) as exc:
        logger.warning("Failed to parse embedded release manifest: %s", exc)
        return None


def _write_step_summary(lines: list[str]) -> None:
    """Append Markdown lines to ``GITHUB_STEP_SUMMARY`` when configured."""
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_path:
        return
    with Path(summary_path).open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines).rstrip() + "\n\n")


def _write_github_output(values: dict[str, str]) -> None:
    """Write ``key=value`` pairs to ``GITHUB_OUTPUT`` when configured."""
    out_path = os.environ.get("GITHUB_OUTPUT", "").strip()
    if not out_path:
        return
    with Path(out_path).open("a", encoding="utf-8") as fh:
        for key, val in values.items():
            fh.write(f"{key}={val}\n")


def _resolve_mode(event_name: str, input_action: str | None) -> str:
    """Resolve workflow action mode and fail closed on unknown actions."""
    if event_name == "issues":
        label = os.environ.get("ISSUE_LABEL", "").strip().lower()
        if label in LGTM_LABELS:
            return "promote_stable"
        if label in CUT_RC_LABELS:
            return "run_rc"
        raise ValueError(
            f"Unsupported issue label {label!r}; expected one of "
            f"{sorted(LGTM_LABELS | CUT_RC_LABELS)}"
        )
    mode = "run_rc"
    if event_name == "workflow_dispatch":
        mode = (input_action or "dry_run").strip() or "dry_run"
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported action {mode!r}")
    return mode


def _find_single_unfinished_manifest(
    releases: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """Locate a unique unfinished stable release manifest for auto-resume."""
    candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for rel in releases:
        manifest = _safe_parse_manifest(rel.get("body"))
        if not manifest:
            continue
        state = manifest.get("state")
        pub = dict(manifest.get("publication") or {})
        pub.setdefault("pypi", True)
        incomplete_released = (
            state == ReleaseState.STABLE_RELEASED.value
            and not is_publication_complete(pub)
        )
        if (
            state
            in {
                ReleaseState.STABLE_PUBLISHING.value,
                ReleaseState.STABLE_PARTIAL.value,
            }
            or incomplete_released
        ):
            candidates.append((rel, manifest))
    if not candidates:
        return None, None, "No unfinished stable manifest found"
    if len(candidates) > 1:
        ids = [str(r.get("id")) for r, _ in candidates]
        return (
            None,
            None,
            f"Multiple unfinished stable releases found ({ids}); "
            "specify candidate_rc_tag and approved_sha explicitly",
        )
    rel, manifest = candidates[0]
    return rel, manifest, None


def _resolve_promotion_inputs(
    *,
    mode: str,
    candidate_rc_tag: str,
    approved_sha: str,
    releases: list[dict[str, Any]],
) -> tuple[str, str, dict[str, Any] | None]:
    """Resolve promotion/resume candidate inputs, auto-filling single resume."""
    cand_tag = candidate_rc_tag.strip()
    app_sha = approved_sha.strip().lower()
    if mode == "resume_stable" and (not cand_tag or not app_sha):
        rel, manifest, err = _find_single_unfinished_manifest(releases)
        if err or manifest is None:
            raise ValueError(
                err or "candidate_rc_tag and approved_sha are required for resume"
            )
        cand_info = manifest.get("candidate") or {}
        cand_tag = cand_tag or str(cand_info.get("tag") or "").strip()
        app_sha = app_sha or str(cand_info.get("approved_sha") or "").strip().lower()
        if not cand_tag or not app_sha:
            raise ValueError(
                "Unfinished manifest is missing candidate.tag or approved_sha; "
                "provide them manually"
            )
        return cand_tag, app_sha, rel
    return cand_tag, app_sha, None


def resolve_and_validate_promotion(
    *,
    repo: str,
    mode: str,
    candidate_rc_tag: str,
    approved_sha: str,
    tags: dict[str, str],
    releases: list[dict[str, Any]],
    latest_stable: str,
    expected_release_id: str = "",
    newest_rc_tag: str | None = None,
) -> tuple[
    str,
    str,
    dict[str, Any] | None,
    dict[str, Any] | None,
    CandidateValidationResult,
]:
    """Shared candidate resolution & validation for plan and stable-promote."""
    draft_rel = find_lmcache_draft(releases)
    cand_tag, app_sha, auto_rel = _resolve_promotion_inputs(
        mode=mode,
        candidate_rc_tag=candidate_rc_tag,
        approved_sha=approved_sha,
        releases=releases,
    )
    if not cand_tag or not app_sha:
        raise ValueError(f"{mode} requires candidate_rc_tag and approved_sha inputs")
    cand_base = ReleaseTag.parse(cand_tag).base_str()
    stable_tag = f"v{cand_base}"
    target_rel = auto_rel or next(
        (r for r in releases if r.get("tag_name") == stable_tag),
        draft_rel,
    )
    if expected_release_id and (
        target_rel is None or str(target_rel.get("id") or "") != expected_release_id
    ):
        raise ValueError(
            "Target release changed or disappeared since approval "
            f"(expected id={expected_release_id})"
        )
    manifest = _safe_parse_manifest((target_rel or {}).get("body"))
    draft_ver = _release_target_base_version(target_rel)
    effective_newest_rc = newest_rc_tag
    if (
        mode == "promote_stable"
        and draft_ver
        and draft_ver == cand_base
        and bool((manifest or {}).get("confirmed_downgrade"))
        and bool(newest_rc_tag)
        and str((manifest or {}).get("downgraded_from_rc_tag") or "").strip()
        == str(newest_rc_tag).strip()
    ):
        same_base_rcs = [
            parsed
            for tname in tags
            for parsed in (_parse_rc_or_none(tname),)
            if parsed and parsed.base_str() == draft_ver
        ]
        if same_base_rcs:
            effective_newest_rc = max(same_base_rcs).tag_name()
    val = validate_promotion_candidate(
        action=mode,
        candidate_rc_tag=cand_tag,
        approved_sha=app_sha,
        latest_stable=latest_stable,
        rc_tag_sha=tags.get(cand_tag),
        trusted_branch_contains_sha=github_api.is_ancestor(app_sha, "origin/dev"),
        draft_target_version=draft_ver,
        existing_stable_tag_sha=tags.get(stable_tag),
        manifest=manifest,
        newest_rc_tag=effective_newest_rc,
    )
    return cand_tag, app_sha, target_rel, manifest, val


def _render_rc_blocked_summary(
    *,
    candidate_tag: str,
    target_sha: str,
    verdict: str,
    checks: dict[str, str],
    blockers: list[str],
) -> list[str]:
    """Format an actionable Markdown summary when an RC gate blocks."""
    lines = [
        "### RC Blocked",
        "",
        f"- **Candidate:** `{candidate_tag}`",
        f"- **Source:** `{target_sha[:12]}`",
        f"- **Verdict:** `{verdict}`",
        "",
        "| Required check | Status |",
        "| --- | --- |",
    ]
    for name, status in checks.items():
        lines.append(f"| {name} | `{status}` |")
    if blockers:
        lines.append("")
        lines.extend(f"- {item}" for item in blockers)
    lines.extend(
        [
            "",
            "**Next action:** Fix or rerun the failing/pending check, "
            "then dispatch `run_rc`.",
        ]
    )
    return lines


def _render_stable_status_summary(
    *,
    stable_tag: str,
    final_state: str,
    stable_tag_ok: bool,
    gh_release_ok: bool,
    pypi_status: RegistryStatus,
    docker_status: RegistryStatus,
    publish_ok: bool,
    note: str = "",
    warnings: list[str] | None = None,
) -> list[str]:
    """Format a clear Markdown table summarizing stable promotion status."""
    pub_label = "SUCCESS" if publish_ok else "INCOMPLETE_OR_FAILED"
    lines = [
        f"### Stable Release Status — `{stable_tag}` (`{final_state}`)",
        "",
        "| Target | Status |",
        "| --- | --- |",
        f"| Stable tag | `{'VERIFIED' if stable_tag_ok else 'MISSING'}` |",
        f"| GitHub Release | `{'PUBLISHED' if gh_release_ok else 'MISSING'}` |",
        f"| Core publish targets | `{pub_label}` |",
        f"| PyPI (5 packages) | `{pypi_status.value}` |",
        f"| Docker `latest` | `{docker_status.value}` |",
    ]
    if note:
        lines.extend(["", note])
    if warnings:
        lines.extend(["", "#### Optional Vendor / Non-Blocking Warnings"])
        lines.extend(f"- {warn}" for warn in warnings)
    if final_state != ReleaseState.STABLE_RELEASED.value:
        lines.extend(
            [
                "",
                "**Next action:** Dispatch `resume_stable` after resolving "
                "the failed target.",
            ]
        )
    return lines


def _probe_active_rc_targets(
    releases: list[dict[str, Any]], active_rc: str | None
) -> tuple[bool, bool, bool, list[str]]:
    """Probe Pre-release, PyPI, and Docker status for the active RC tag."""
    if not active_rc:
        return True, True, True, []
    unknowns: list[str] = []
    pre_release_ok = any(
        not r.get("draft") and r.get("tag_name") == active_rc for r in releases
    )
    active_ver = ReleaseTag.parse(active_rc).version_str()
    pypi_probe = registry.probe_pypi_version(active_ver)
    if pypi_probe.status == RegistryStatus.UNKNOWN:
        unknowns.append(f"PyPI {active_ver}: {pypi_probe.error}")
        pypi_ok = False
    else:
        pypi_ok = pypi_probe.status == RegistryStatus.PRESENT

    docker_probe = registry.probe_docker_manifest(DOCKER_MAIN_REPO, active_rc)
    if docker_probe.status == RegistryStatus.UNKNOWN:
        unknowns.append(f"Docker {active_rc}: {docker_probe.error}")
        docker_ok = False
    else:
        docker_ok = (
            docker_probe.status == RegistryStatus.PRESENT
            and docker_probe.manifest_valid
        )
    return pre_release_ok, pypi_ok, docker_ok, unknowns


def _probe_all_pypi_packages(
    version: str,
) -> tuple[RegistryStatus, dict[str, RegistryStatus]]:
    """Probe all core PyPI packages for ``version`` and aggregate tri-state."""
    statuses: dict[str, RegistryStatus] = {}
    for pkg in PYPI_RELEASE_PACKAGES:
        statuses[pkg] = registry.probe_pypi_version(version, package=pkg).status
    if all(st == RegistryStatus.PRESENT for st in statuses.values()):
        return RegistryStatus.PRESENT, statuses
    if any(st == RegistryStatus.UNKNOWN for st in statuses.values()):
        return RegistryStatus.UNKNOWN, statuses
    return RegistryStatus.MISSING, statuses


def evaluate_core_publish_success(
    *,
    repo: str,
    run_obj: dict[str, Any] | None,
    stable_tag: str,
    min_attempt: int,
    sha_gate_passed: bool,
) -> tuple[bool, list[str], str]:
    """Evaluate core publish targets, treating optional vendor failures as warnings.

    Args:
        repo: Repository slug ``owner/name``.
        run_obj: Completed or polled ``publish.yml`` workflow run dict.
        stable_tag: Target stable tag name (for example ``v0.6.0``).
        min_attempt: Minimum required workflow ``run_attempt``.
        sha_gate_passed: Result of 4-way SHA parity verification.

    Returns:
        Tuple of ``(publish_ok, vendor_warnings, failure_note)``.
    """
    if not (
        run_obj
        and run_obj.get("status") == "completed"
        and run_obj.get("head_branch") == stable_tag
        and int(run_obj.get("run_attempt") or 1) >= min_attempt
        and sha_gate_passed
    ):
        return (
            False,
            [],
            f"publish.yml did not complete cleanly "
            f"(status={(run_obj or {}).get('status')!r}, "
            f"conclusion={(run_obj or {}).get('conclusion')!r}).",
        )

    if run_obj.get("conclusion") == "success":
        return True, [], ""

    jobs = github_api.list_run_jobs(repo, run_obj["id"])
    if not jobs:
        return (
            False,
            [],
            "publish.yml finished with non-success conclusion and job list "
            "could not be verified.",
        )

    by_name = {job["name"]: job for job in jobs}
    failed_core: list[str] = []
    for core_name in sorted(CORE_PUBLISH_JOB_NAMES):
        job = by_name.get(core_name)
        if not job or job.get("conclusion") != "success":
            state = job.get("conclusion") if job else "missing"
            failed_core.append(f"{core_name} ({state})")

    vendor_warnings = [
        f"Optional build/publish job failed: `{job['name']}`"
        + (f" ({job['html_url']})" if job.get("html_url") else "")
        for job in jobs
        if job.get("conclusion") == "failure"
        and job["name"] not in CORE_PUBLISH_JOB_NAMES
    ]
    if failed_core:
        return (
            False,
            vendor_warnings,
            "Core publish job(s) failed: " + ", ".join(failed_core),
        )
    return True, vendor_warnings, ""


def _plan_stable_promotion(
    *,
    repo: str,
    mode: str,
    tags: dict[str, str],
    releases: list[dict[str, Any]],
    draft_rel: dict[str, Any] | None,
    latest_stable: str,
    active_rc: str | None,
    plan_out: Path,
    prs_out: Path,
) -> int:
    """Handle ``plan`` job for ``promote_stable`` and ``resume_stable``."""
    cand_in = os.environ.get("INPUT_CANDIDATE_RC_TAG", "")
    sha_in = os.environ.get("INPUT_APPROVED_SHA", "")
    tracker_num = os.environ.get("ISSUE_NUMBER", "").strip()
    if os.environ.get("EVENT_NAME") == "issues":
        actor = os.environ.get("ACTOR", "").strip()
        actor_err = _require_maintainer_actor(
            repo, actor, "Stable promotion via lgtm label"
        )
        if actor_err:
            _write_step_summary(["### LGTM Promotion Rejected", "", f"- {actor_err}"])
            print(actor_err, file=sys.stderr)
            return 1
        draft_manifest = _safe_parse_manifest((draft_rel or {}).get("body"))
        if not draft_manifest:
            msg = (
                "LGTM promotion requires an active Draft Release with a valid manifest"
            )
            _write_step_summary(["### LGTM Promotion Rejected", "", f"- {msg}"])
            print(msg, file=sys.stderr)
            return 1
        draft_ver = str(draft_manifest.get("version") or "").strip()
        try:
            tracker = resolve_active_tracker(
                repo, expected_version=draft_ver, expected_issue_number=tracker_num
            )
        except ValueError as exc:
            _write_step_summary(["### LGTM Promotion Rejected", "", f"- {exc}"])
            print(str(exc), file=sys.stderr)
            return 1
        if tracker is None:
            msg = f"No open Release Tracking Issue found for v{draft_ver}"
            _write_step_summary(["### LGTM Promotion Rejected", "", f"- {msg}"])
            print(msg, file=sys.stderr)
            return 1
        tracker_num = str(tracker.get("number") or tracker_num)
        cand_info = draft_manifest.get("candidate") or {}
        cand_in = str(cand_info.get("tag") or "").strip()
        sha_in = str(cand_info.get("source_sha") or "").strip().lower()

    cand_tag, app_sha, target_rel, manifest, val = resolve_and_validate_promotion(
        repo=repo,
        mode=mode,
        candidate_rc_tag=cand_in,
        approved_sha=sha_in,
        tags=tags,
        releases=releases,
        latest_stable=latest_stable,
        newest_rc_tag=active_rc,
    )
    if not val.valid:
        _write_step_summary(
            [f"### {mode} Pre-Validation Failed", ""] + [f"- {e}" for e in val.errors]
        )
        print("\n".join(val.errors), file=sys.stderr)
        return 1

    notes_base = latest_stable
    if mode == "promote_stable":
        cum_prs = github_api.list_merged_prs_in_range(repo, latest_stable, app_sha)
        prs_out.write_text(
            json.dumps({"incremental_prs": cum_prs, "cumulative_prs": cum_prs}),
            encoding="utf-8",
        )
    else:
        prev_stable = str((manifest or {}).get("previous_stable") or "").strip()
        if prev_stable:
            notes_base = (
                prev_stable if prev_stable.startswith("v") else f"v{prev_stable}"
            )
        prs_out.write_text(
            json.dumps({"incremental_prs": [], "cumulative_prs": []}),
            encoding="utf-8",
        )
    outputs = {
        "mode": mode,
        "decision": f"READY_{mode.upper()}",
        "should_cut_rc": "false",
        "rc_gate_verdict": "PASS",
        "latest_stable": latest_stable,
        "notes_base_ref": notes_base,
        "target_version": val.target_version,
        "next_rc_tag": cand_tag,
        "target_sha": app_sha,
        "prev_rc_tag": "",
        "is_dry_run": "false",
        "draft_release_id": str((target_rel or {}).get("id") or ""),
        "tracker_issue_number": tracker_num,
    }
    plan_out.write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    _write_github_output(outputs)
    return 0


def _strict_rc_gate(
    repo: str,
    sha: str,
    req_checks: list[str],
    *,
    elapsed: int = 0,
    timeout: int = DEFAULT_RC_WAIT_TIMEOUT_SEC,
) -> GateResult:
    """Evaluate real successes from the exact publisher attempt on the given SHA."""
    return evaluate_rc_gate(
        ci_results=github_api.collect_ci_results(repo, sha, strict_rc=True),
        required_checks=req_checks,
        expected_sha=sha,
        wait_elapsed_sec=elapsed,
        wait_timeout_sec=timeout,
        require_success=True,
    )


def _select_rc_source(
    repo: str, dev_sha: str, baseline_sha: str | None, req_checks: list[str]
) -> tuple[str | None, GateResult]:
    """Find the newest proven-green first-parent dev commit at/after the baseline.

    A missing, pending, skipped or failed run cannot qualify. An API/history
    error propagates rather than pretending a newer candidate was evaluated.
    """
    history = github_api.run_git(
        [
            "rev-list",
            "--first-parent",
            f"--max-count={RC_CANDIDATE_HISTORY_LIMIT}",
            dev_sha,
        ]
    ).splitlines()
    if not history or history[0] != dev_sha:
        raise ValueError(
            "Could not establish first-parent dev history for RC selection"
        )
    head_gate: GateResult | None = None
    for sha in history:
        if baseline_sha and not github_api.is_ancestor(baseline_sha, sha):
            break
        gate = _strict_rc_gate(repo, sha, req_checks)
        if head_gate is None:
            head_gate = gate
        if gate.passed:
            return sha, gate
        if sha == baseline_sha:
            break
    return None, GateResult(
        verdict="BLOCK",
        passed=False,
        blockers=[
            f"No first-parent dev commit at or after the release baseline has all "
            f"required checks passing (scanned at most {RC_CANDIDATE_HISTORY_LIMIT}).",
            *(head_gate.blockers if head_gate else []),
        ],
        details=head_gate.details if head_gate else {},
    )


def _poll_rc_gate(
    *,
    repo: str,
    gate_sha: str,
    req_checks: list[str],
    should_wait: bool,
    wait_timeout_sec: int,
) -> GateResult:
    """Evaluate the RC gate and optionally poll until completion or timeout."""
    start_ts = time.monotonic()
    rc_gate = _strict_rc_gate(repo, gate_sha, req_checks, timeout=wait_timeout_sec)
    while should_wait and rc_gate.verdict == "WAIT":
        elapsed = int(time.monotonic() - start_ts)
        if elapsed < wait_timeout_sec:
            time.sleep(min(30, wait_timeout_sec - elapsed))
        elapsed = int(time.monotonic() - start_ts)
        rc_gate = _strict_rc_gate(
            repo, gate_sha, req_checks, elapsed=elapsed, timeout=wait_timeout_sec
        )
    return rc_gate


def _warn_draft_rc_drift(
    draft_rel: dict[str, Any] | None, active_rc: str | None
) -> None:
    """Emit a Step Summary warning if Draft candidate lags behind newest RC."""
    if not draft_rel or not active_rc:
        return
    manifest = _safe_parse_manifest(draft_rel.get("body"))
    draft_cand = str(((manifest or {}).get("candidate") or {}).get("tag") or "").strip()
    if draft_cand and draft_cand != active_rc:
        _write_step_summary(
            [
                "### Draft Candidate Drift Warning",
                "",
                f"- Draft manifest candidate is `{draft_cand}`, while newest RC "
                f"tag is `{active_rc}`.",
                "- Cutting a new RC will reconcile the Draft Dashboard.",
            ]
        )


def _authorize_manual_rc_plan(
    *,
    repo: str,
    mode: str,
    event_name: str,
    draft_ver_hint: str | None,
) -> int | None:
    """Validate actor role and tracker issue on manual RC plan triggers."""
    if mode != "run_rc" or event_name not in {"issues", "workflow_dispatch"}:
        return None
    actor = os.environ.get("ACTOR", "").strip()
    actor_err = _require_maintainer_actor(repo, actor, f"manual RC cut ({event_name})")
    if actor_err:
        _write_step_summary(["### Manual RC Trigger Rejected", "", f"- {actor_err}"])
        print(actor_err, file=sys.stderr)
        return 1
    if event_name == "issues":
        issue_num = os.environ.get("ISSUE_NUMBER", "").strip()
        try:
            resolve_active_tracker(
                repo, expected_version=draft_ver_hint, expected_issue_number=issue_num
            )
        except ValueError as exc:
            _write_step_summary(["### RC Label Trigger Rejected", "", f"- {exc}"])
            print(str(exc), file=sys.stderr)
            return 1
    return None


@dataclass(frozen=True)
class PlanContext:
    """Typed context passed from RC plan collection to output emission."""

    plan: CyclePlan
    recover_missing: bool
    gate_sha: str
    should_cut_rc: bool
    decision: str
    next_rc_tag: str
    target_sha: str
    target_version: str
    prev_rc_tag: str
    selection_gate: GateResult | None = None


def _collect_rc_plan_and_prs(
    *,
    repo: str,
    dev_sha: str,
    latest_stable: str,
    active_rc: str | None,
    active_rc_sha: str | None,
    tags: dict[str, str],
    draft_rel: dict[str, Any] | None,
    published_stable: dict[str, Any] | None,
    registries: dict[str, list[str]] | None,
    effective_frozen: bool,
    explicit_regeneration: bool,
    pre_ok: bool,
    pypi_ok: bool,
    docker_ok: bool,
    prs_out: Path,
    req_checks: list[str],
    draft_override: str | None,
    confirm_downgrade: bool,
) -> PlanContext:
    """Collect PR metadata and compute the RC cycle plan (including recovery)."""
    unfinished_early = detect_unfinished_stable(
        latest_stable=latest_stable,
        tags=tags,
        draft_release=draft_rel,
        published_stable=published_stable,
        registries=registries,
    )
    recover_missing = bool(
        active_rc
        and active_rc_sha
        and not pre_ok
        and not effective_frozen
        and not unfinished_early.unfinished
    )

    pr_cache: list[dict[str, Any]] = []
    selected_sha: str | None = None
    selection_gate: GateResult | None = None
    if not (recover_missing or effective_frozen or unfinished_early.unfinished):
        selected_sha, selection_gate = _select_rc_source(
            repo, dev_sha, active_rc_sha or tags.get(latest_stable), req_checks
        )
    if recover_missing and active_rc and active_rc_sha:
        active_parsed = ReleaseTag.parse(active_rc)
        prev_rcs = [
            parsed
            for tname in tags
            for parsed in (_parse_rc_or_none(tname),)
            if parsed
            and parsed.to_stable() == active_parsed.to_stable()
            and parsed < active_parsed
        ]
        prev_rc_ref = max(prev_rcs).tag_name() if prev_rcs else latest_stable
        cum_prs = github_api.list_merged_prs_in_range(
            repo, latest_stable, active_rc_sha, pr_cache=pr_cache
        )
        inc_prs = github_api.list_merged_prs_in_range(
            repo, prev_rc_ref, active_rc_sha, pr_cache=pr_cache
        )
        head_sha = active_rc_sha
    else:
        head_sha = selected_sha or active_rc_sha or tags.get(latest_stable) or dev_sha
        cum_prs, inc_prs = [], []
        if selected_sha:
            cum_prs = github_api.list_merged_prs_in_range(
                repo, latest_stable, head_sha, pr_cache=pr_cache
            )
            inc_prs = github_api.list_merged_prs_in_range(
                repo, active_rc or latest_stable, head_sha, pr_cache=pr_cache
            )
        prev_rcs = []
        prev_rc_ref = ""

    prs_out.write_text(
        json.dumps({"incremental_prs": inc_prs, "cumulative_prs": cum_prs}),
        encoding="utf-8",
    )
    plan = plan_rc_cycle(
        latest_stable=latest_stable,
        dev_head_sha=head_sha,
        active_rc_tag=active_rc,
        active_rc_sha=active_rc_sha,
        cumulative_prs=cum_prs,
        tags=tags,
        draft_release=draft_rel,
        published_stable=published_stable,
        registries=registries,
        draft_override=draft_override,
        confirm_downgrade=confirm_downgrade,
        frozen=effective_frozen,
        pre_release_exists=pre_ok,
        pypi_published=pypi_ok,
        docker_published=docker_ok,
        explicit_regeneration=explicit_regeneration,
    )
    if recover_missing and active_rc and active_rc_sha:
        return PlanContext(
            plan=plan,
            recover_missing=True,
            gate_sha=active_rc_sha,
            should_cut_rc=True,
            decision="RECOVER_RC_PRERELEASE",
            next_rc_tag=str(active_rc),
            target_sha=str(active_rc_sha),
            target_version=ReleaseTag.parse(active_rc).base_str(),
            prev_rc_tag=prev_rc_ref if prev_rcs else "",
        )
    if selection_gate is not None and selected_sha is None:
        return PlanContext(
            plan=plan,
            recover_missing=False,
            gate_sha="",
            should_cut_rc=False,
            decision="BLOCK_NO_GREEN_DEV",
            next_rc_tag="",
            target_sha="",
            target_version=plan.target_version,
            prev_rc_tag=active_rc or "",
            selection_gate=selection_gate,
        )
    return PlanContext(
        plan=plan,
        recover_missing=False,
        gate_sha=plan.target_sha,
        should_cut_rc=plan.should_cut_rc,
        decision=plan.decision,
        next_rc_tag=plan.next_rc_tag or "",
        target_sha=plan.target_sha,
        target_version=plan.target_version,
        prev_rc_tag=plan.prev_rc_tag or "",
    )


def _parse_rc_or_none(tag_name: str) -> ReleaseTag | None:
    """Return parsed ``ReleaseTag`` when ``tag_name`` is a valid RC tag."""
    try:
        parsed = ReleaseTag.parse(tag_name)
    except ValueError:
        return None
    return parsed if parsed.is_rc else None


def _emit_rc_plan_outputs(
    *,
    mode: str,
    event_name: str,
    active_rc: str | None,
    draft_rel: dict[str, Any] | None,
    ctx: PlanContext,
    rc_gate: GateResult,
    plan_warnings: list[str],
    plan_out: Path,
) -> None:
    """Write RC plan summaries, artifact JSON, and GitHub Actions outputs."""
    plan = ctx.plan
    if plan.reconcile.action == "RETRY_ACTIVE_RC" and not ctx.recover_missing:
        _write_step_summary(
            [
                f"### Active RC Missing Artifacts — `{active_rc}`",
                "",
                f"- Missing targets: {', '.join(plan.reconcile.missing_targets)}",
                "- **Next action:** Inspect or rerun the existing `publish.yml` "
                f"run for `{active_rc}` before cutting a new RC.",
            ]
        )
    if (
        ctx.should_cut_rc or ctx.decision == "BLOCK_NO_GREEN_DEV"
    ) and not rc_gate.passed:
        _write_step_summary(
            _render_rc_blocked_summary(
                candidate_tag=ctx.next_rc_tag or f"v{ctx.target_version}",
                target_sha=ctx.target_sha,
                verdict=rc_gate.verdict,
                checks=rc_gate.details.get("checks", {}),
                blockers=rc_gate.blockers,
            )
        )
    if event_name == "issues" and (not ctx.should_cut_rc or rc_gate.verdict != "PASS"):
        _write_step_summary(
            [
                "### `cut-rc` Did Not Publish",
                "",
                f"- Decision: `{ctx.decision}` (RC gate: `{rc_gate.verdict}`)",
                "- **Next action:** Remove and re-add the `cut-rc` label on "
                "the Release Tracking Issue once ready to retry.",
            ]
        )

    plan_payload = {
        "mode": mode,
        "decision": ctx.decision,
        "should_cut_rc": ctx.should_cut_rc,
        "rc_gate_verdict": rc_gate.verdict,
        "rc_gate_blockers": rc_gate.blockers,
        "latest_stable": plan.latest_stable,
        "notes_base_ref": plan.latest_stable,
        "target_version": ctx.target_version,
        "next_rc_tag": ctx.next_rc_tag,
        "target_sha": ctx.target_sha,
        "prev_rc_tag": ctx.prev_rc_tag,
        "warnings": plan_warnings + rc_gate.warnings,
        "reconcile": {
            "action": plan.reconcile.action,
            "missing_targets": plan.reconcile.missing_targets,
            "superseded_tags": plan.reconcile.superseded_tags,
        },
        "draft_release_id": str((draft_rel or {}).get("id") or ""),
        "reason": plan.reason,
    }
    plan_out.write_text(json.dumps(plan_payload, indent=2), encoding="utf-8")
    _write_github_output(
        {
            "mode": mode,
            "decision": ctx.decision,
            "should_cut_rc": "true" if ctx.should_cut_rc else "false",
            "rc_gate_verdict": rc_gate.verdict,
            "latest_stable": plan.latest_stable,
            "notes_base_ref": plan.latest_stable,
            "target_version": ctx.target_version,
            "next_rc_tag": ctx.next_rc_tag,
            "target_sha": ctx.target_sha,
            "prev_rc_tag": ctx.prev_rc_tag,
            "is_dry_run": "true" if mode == "dry_run" else "false",
            "draft_release_id": str((draft_rel or {}).get("id") or ""),
            "tracker_issue_number": os.environ.get("ISSUE_NUMBER", "").strip(),
        }
    )


def cmd_plan(
    *,
    plan_out: Path = Path("/tmp/release_plan.json"),
    prs_out: Path = Path("/tmp/release_prs.json"),
) -> int:
    """Execute the ``plan`` job: scan state, pre-validate, evaluate RC gate."""
    repo = os.environ["GITHUB_REPOSITORY"]
    event_name = os.environ["EVENT_NAME"]
    mode = _resolve_mode(event_name, os.environ.get("INPUT_ACTION", ""))

    dev_sha = github_api.run_git(["rev-parse", "origin/dev"]).lower()
    tags = github_api.list_tags()
    releases = github_api.list_releases(repo)
    draft_rel = find_lmcache_draft(releases)
    anchors = select_release_anchors(releases=releases, tags=tags)
    latest_stable = anchors.latest_stable
    active_rc = anchors.active_rc_tag
    published_stable = _published_stable_release(releases, latest_stable)

    if mode in ("promote_stable", "resume_stable"):
        return _plan_stable_promotion(
            repo=repo,
            mode=mode,
            tags=tags,
            releases=releases,
            draft_rel=draft_rel,
            latest_stable=latest_stable,
            active_rc=active_rc,
            plan_out=plan_out,
            prs_out=prs_out,
        )

    draft_ver_hint = _release_target_base_version(draft_rel)
    auth_rc = _authorize_manual_rc_plan(
        repo=repo, mode=mode, event_name=event_name, draft_ver_hint=draft_ver_hint
    )
    if auth_rc is not None:
        return auth_rc

    draft_override = os.environ.get("INPUT_OVERRIDE", "").strip() or None
    confirm_dg = os.environ.get("INPUT_CONFIRM_DOWNGRADE", "").lower() == "true"
    if not draft_override:
        draft_override = _confirmed_rc_downgrade(draft_rel, active_rc)
        confirm_dg = draft_override is not None
        active_rc = _effective_rc_anchor(active_rc, draft_override, tags)
    _warn_draft_rc_drift(draft_rel, active_rc)
    is_manual_rc = mode == "run_rc" and event_name in {"issues", "workflow_dispatch"}
    ctrl = parse_release_control((draft_rel or {}).get("body"))
    tracker_skipped = False
    if not is_manual_rc:
        try:
            tracker_skipped = _tracker_has_skip_label(
                repo, target_version=draft_ver_hint
            )
        except ValueError as exc:
            _write_step_summary(["### Release Tracker Conflict", "", f"- {exc}"])
            print(str(exc), file=sys.stderr)
            return 1

    plan_warnings: list[str] = []
    pypi_all = registry.probe_pypi_versions("lmcache")
    if pypi_all.status == RegistryStatus.UNKNOWN:
        plan_warnings.append(f"PyPI probe returned UNKNOWN: {pypi_all.error}")
    pre_ok, pypi_ok, docker_ok, unknown_errs = _probe_active_rc_targets(
        releases, active_rc
    )
    plan_warnings.extend(unknown_errs)
    if plan_warnings:
        _write_step_summary(
            ["### Registry Probe Warnings (`UNKNOWN`)", ""]
            + [f"- {w}" for w in plan_warnings]
        )

    req_checks = parse_required_rc_checks(os.environ.get("RC_REQUIRED_CHECKS"))
    ctx = _collect_rc_plan_and_prs(
        repo=repo,
        dev_sha=dev_sha,
        latest_stable=latest_stable,
        active_rc=active_rc,
        active_rc_sha=tags.get(active_rc) if active_rc else None,
        tags=tags,
        draft_rel=draft_rel,
        published_stable=published_stable,
        registries={"pypi": pypi_all.versions}
        if pypi_all.status == RegistryStatus.PRESENT
        else None,
        effective_frozen=False if is_manual_rc else (ctrl.freeze_rc or tracker_skipped),
        explicit_regeneration=is_manual_rc,
        pre_ok=pre_ok,
        pypi_ok=pypi_ok,
        docker_ok=docker_ok,
        prs_out=prs_out,
        req_checks=req_checks,
        draft_override=draft_override,
        confirm_downgrade=confirm_dg,
    )
    rc_gate = ctx.selection_gate or _poll_rc_gate(
        repo=repo,
        gate_sha=ctx.gate_sha,
        req_checks=req_checks,
        should_wait=(mode != "dry_run") and ctx.should_cut_rc,
        wait_timeout_sec=_resolve_rc_wait_timeout_sec(),
    )
    _emit_rc_plan_outputs(
        mode=mode,
        event_name=event_name,
        active_rc=active_rc,
        draft_rel=draft_rel,
        ctx=ctx,
        rc_gate=rc_gate,
        plan_warnings=plan_warnings,
        plan_out=plan_out,
    )
    return 0


def cmd_generate_notes(
    *,
    prs_in: Path = Path("/tmp/prs/release_prs.json"),
    notes_out: Path = Path("/tmp/release_notes.json"),
) -> int:
    """Execute the read-only ``generate-notes`` job with single AI secret."""
    repo = os.environ["GITHUB_REPOSITORY"]
    mode = os.environ["MODE"]
    notes_base = os.environ["NOTES_BASE_REF"]
    prev_rc = os.environ.get("PREV_RC_TAG", "").strip() or None
    target_version = os.environ["TARGET_VERSION"]
    target_sha = os.environ["PLAN_TARGET_SHA"]
    if mode in ("promote_stable", "resume_stable"):
        approved = os.environ.get("INPUT_APPROVED_SHA", "").strip()
        if approved:
            target_sha = approved

    if prs_in.is_file():
        cached = json.loads(prs_in.read_text(encoding="utf-8"))
        inc_prs = cached.get("incremental_prs", [])
        cum_prs = cached.get("cumulative_prs", [])
    else:
        pr_cache: list[dict[str, Any]] = []
        cum_prs = github_api.list_merged_prs_in_range(
            repo, notes_base, target_sha, pr_cache=pr_cache
        )
        inc_prs = github_api.list_merged_prs_in_range(
            repo, prev_rc or notes_base, target_sha, pr_cache=pr_cache
        )

    api_key = os.environ.get("RELEASE_AI_API_KEY", "").strip()
    ai_endpoint = (
        os.environ.get("RELEASE_AI_ENDPOINT", "").strip() or DEFAULT_AI_ENDPOINT
    )
    ai_model = os.environ.get("RELEASE_AI_MODEL", "").strip() or DEFAULT_AI_MODEL
    res = generate_release_notes(
        incremental_prs=inc_prs,
        cumulative_prs=cum_prs,
        prev_rc=prev_rc,
        latest_stable=notes_base,
        target_version=target_version,
        ai_endpoint=ai_endpoint if api_key else None,
        ai_api_key=api_key or None,
        ai_model=ai_model,
    )
    notes_out.write_text(
        json.dumps(
            {
                "target_sha": target_sha,
                "rc_notes": res.rc_notes,
                "stable_notes": res.stable_notes,
                "breaking_advisories": res.breaking_advisories,
                "used_ai": res.used_ai,
                "fallback_reason": res.fallback_reason,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


def _validate_rc_monotonicity(
    *,
    next_rc_tag: str,
    latest_stable: str,
    active_rc: str | None,
    confirm_dg: bool,
) -> str | None:
    """Validate that ``next_rc_tag`` does not roll back stable or RC ordinals."""
    next_rc_parsed = ReleaseTag.parse(next_rc_tag)
    if next_rc_parsed.to_stable() <= ReleaseTag.parse(latest_stable):
        return (
            f"Target RC {next_rc_tag} is not newer than latest stable {latest_stable}"
        )
    if active_rc:
        active_rc_parsed = ReleaseTag.parse(active_rc)
        if (
            next_rc_parsed.to_stable() == active_rc_parsed.to_stable()
            and next_rc_parsed < active_rc_parsed
        ):
            return (
                f"Refusing RC ordinal rollback from {active_rc} to {next_rc_tag} "
                "(not allowed even when confirm_downgrade=true)"
            )
        if not confirm_dg and next_rc_parsed.to_stable() < active_rc_parsed.to_stable():
            return (
                f"Refusing downgrade from active RC {active_rc} to {next_rc_tag} "
                "without confirm_downgrade=true"
            )
    return None


def _close_superseded_trackers(
    repo: str, *, target_version: str, next_rc_tag: str
) -> None:
    """Comment on and close open release trackers superseded by a version bump."""
    expected_title = f"[Release] v{target_version.strip().lstrip('v')}"
    for iss in github_api.list_open_release_trackers(repo, TRACKER_LABEL):
        title = str(iss.get("title") or "").strip()
        if title == expected_title or not title.startswith("[Release] v"):
            continue
        github_api.comment_release_tracker(
            repo,
            iss["number"],
            (
                f"Superseded by target version bump to `v{target_version}` "
                f"(active RC `{next_rc_tag}`). Closing this tracker."
            ),
            close=True,
        )


def _sync_rc_draft_and_tracker(
    *,
    repo: str,
    draft_rel: dict[str, Any] | None,
    target_version: str,
    next_rc_tag: str,
    target_sha: str,
    notes_data: dict[str, Any],
    draft_manifest: dict[str, Any],
    updated_body: str,
) -> None:
    """Update or create the Draft Dashboard and sync the Release Tracking Issue."""
    if draft_rel:
        github_api.patch_release(
            repo,
            draft_rel["id"],
            {
                "tag_name": f"v{target_version}",
                "name": f"v{target_version}",
                "target_commitish": target_sha,
                "body": updated_body,
            },
        )
    else:
        created = github_api.create_release(
            repo,
            {
                "tag_name": f"v{target_version}",
                "name": f"v{target_version}",
                "target_commitish": target_sha,
                "body": updated_body,
                "draft": True,
                "prerelease": False,
            },
        )
        draft_manifest["release_id"] = str(created["id"])
        final_body = merge_draft_dashboard(
            existing_body=created.get("body"),
            target_version=target_version,
            auto_notes=notes_data["stable_notes"],
            auto_status=(
                f"## Release Status\n- **State:** `{ReleaseState.RC_ACTIVE.value}`\n"
                f"- **Active RC:** `{next_rc_tag}` (`{target_sha[:12]}`)"
            ),
            manifest_block=render_manifest(draft_manifest),
        )
        github_api.patch_release(repo, created["id"], {"body": final_body})

    try:
        _close_superseded_trackers(
            repo, target_version=target_version, next_rc_tag=next_rc_tag
        )
        github_api.upsert_release_tracker(
            repo,
            target_version=target_version,
            rc_tag=next_rc_tag,
            target_sha=target_sha,
        )
        tracker_num = os.environ.get("TRACKER_ISSUE_NUMBER", "").strip()
        trigger_label = os.environ.get("TRIGGER_LABEL", "").strip()
        if tracker_num and trigger_label.lower() in CUT_RC_LABELS:
            ok, warn = github_api.remove_issue_label(repo, tracker_num, trigger_label)
            if not ok and warn:
                _write_step_summary(
                    ["### Tracking Issue Label Warning", "", f"- {warn}"]
                )
                print(warn, file=sys.stderr)
    except _TRACKER_ERRORS as exc:
        logger.warning("Failed to update Release Tracking Issue: %s", exc)
        warn_msg = (
            f"RC `{next_rc_tag}` published successfully, but updating the "
            f"Release Tracking Issue failed: {exc}"
        )
        _write_step_summary(["### Tracking Issue Update WARNING", "", f"- {warn_msg}"])
        print(warn_msg, file=sys.stderr)


def _check_rc_publish_preconditions(
    *,
    repo: str,
    next_rc_tag: str,
    target_version: str,
    target_sha: str,
    confirm_dg: bool,
    tags: dict[str, str],
    releases: list[dict[str, Any]],
    draft_rel: dict[str, Any] | None,
    latest_stable: str,
    active_rc: str | None,
) -> int | None:
    """Re-verify monotonicity, freeze/skip, unfinished stable, and CI under lock."""
    mono_err = _validate_rc_monotonicity(
        next_rc_tag=next_rc_tag,
        latest_stable=latest_stable,
        active_rc=active_rc,
        confirm_dg=confirm_dg,
    )
    if mono_err:
        print(mono_err, file=sys.stderr)
        return 1

    pypi_all = registry.probe_pypi_versions("lmcache")
    if pypi_all.status == RegistryStatus.UNKNOWN:
        print(f"PyPI state UNKNOWN under lock: {pypi_all.error}", file=sys.stderr)
        return 1

    unfinished = detect_unfinished_stable(
        latest_stable=latest_stable,
        tags=tags,
        draft_release=draft_rel,
        published_stable=_published_stable_release(releases, latest_stable),
        registries={"pypi": pypi_all.versions}
        if pypi_all.status == RegistryStatus.PRESENT
        else None,
    )
    if unfinished.unfinished:
        print(f"Holding RC generation: {unfinished.reason}", file=sys.stderr)
        return 1

    event_name = os.environ.get("EVENT_NAME", "")
    is_manual_rc = event_name in {"issues", "workflow_dispatch"}
    if is_manual_rc:
        actor = os.environ.get("ACTOR", "").strip()
        actor_err = _require_maintainer_actor(
            repo, actor, f"manual RC publish ({event_name})"
        )
        if actor_err:
            print(actor_err, file=sys.stderr)
            return 1
    else:
        if parse_release_control((draft_rel or {}).get("body")).freeze_rc:
            print("Draft is frozen; aborting RC creation under lock.")
            return 0
        draft_ver_hint = _release_target_base_version(draft_rel)
        for ver_check in sorted({v for v in (draft_ver_hint, target_version) if v}):
            if _tracker_has_skip_label(repo, target_version=ver_check):
                print(
                    f"Release Tracking Issue for v{ver_check} has skip label; "
                    "aborting RC creation under lock."
                )
                return 0

    baseline_sha = tags.get(active_rc or latest_stable)
    if not github_api.is_ancestor(target_sha, "origin/dev") or (
        baseline_sha and not github_api.is_ancestor(baseline_sha, target_sha)
    ):
        print(
            "Pinned RC SHA is outside the current dev release history", file=sys.stderr
        )
        return 1

    rc_gate = _strict_rc_gate(
        repo, target_sha, parse_required_rc_checks(os.environ.get("RC_REQUIRED_CHECKS"))
    )
    if rc_gate.verdict != "PASS":
        _write_step_summary(
            _render_rc_blocked_summary(
                candidate_tag=next_rc_tag,
                target_sha=target_sha,
                verdict=rc_gate.verdict,
                checks=rc_gate.details.get("checks", {}),
                blockers=rc_gate.blockers,
            )
        )
        print(f"RC gate failed under lock: {rc_gate.blockers}", file=sys.stderr)
        return 1
    return None


def cmd_publish_rc(*, notes_in: Path = Path("/tmp/notes/release_notes.json")) -> int:
    """Execute locked ``rc-publish`` job with full revalidation before publishing."""
    if not os.environ.get("GH_TOKEN", "").strip():
        print("RELEASE_BOT_TOKEN is required for rc-publish", file=sys.stderr)
        return 1

    repo = os.environ["GITHUB_REPOSITORY"]
    next_rc_tag = os.environ["NEXT_RC_TAG"]
    target_version = os.environ["TARGET_VERSION"]
    target_sha = os.environ["TARGET_SHA"].strip().lower()
    confirm_dg = os.environ.get("INPUT_CONFIRM_DOWNGRADE", "").lower() == "true"

    tags = github_api.list_tags()
    releases = github_api.list_releases(repo)
    draft_rel = find_lmcache_draft(releases)
    anchors = select_release_anchors(releases=releases, tags=tags)
    latest_stable = anchors.latest_stable
    effective_rc = anchors.active_rc_tag
    if not os.environ.get("INPUT_OVERRIDE", "").strip():
        confirm_dg = (
            _confirmed_rc_downgrade(draft_rel, anchors.active_rc_tag) == target_version
        )
        if confirm_dg:
            effective_rc = _effective_rc_anchor(effective_rc, target_version, tags)

    pre_rc = _check_rc_publish_preconditions(
        repo=repo,
        next_rc_tag=next_rc_tag,
        target_version=target_version,
        target_sha=target_sha,
        confirm_dg=confirm_dg,
        tags=tags,
        releases=releases,
        draft_rel=draft_rel,
        latest_stable=latest_stable,
        active_rc=effective_rc,
    )
    if pre_rc is not None:
        return pre_rc

    notes_data = json.loads(notes_in.read_text(encoding="utf-8"))
    if notes_data.get("target_sha", "").lower() != target_sha:
        print("Notes target_sha does not match RC target_sha", file=sys.stderr)
        return 1

    existing_rc_sha = github_api.tag_sha(next_rc_tag)
    if existing_rc_sha and existing_rc_sha != target_sha:
        print(
            f"RC tag {next_rc_tag} already exists at {existing_rc_sha}, "
            f"expected {target_sha}",
            file=sys.stderr,
        )
        return 1

    active_rc_tag = anchors.active_rc_tag
    is_actual_downgrade = False
    downgraded_from_rc_tag = ""
    if confirm_dg and active_rc_tag:
        next_parsed = ReleaseTag.parse(next_rc_tag)
        active_parsed = ReleaseTag.parse(active_rc_tag)
        if next_parsed.to_stable() < active_parsed.to_stable():
            is_actual_downgrade = True
            downgraded_from_rc_tag = active_rc_tag

    draft_manifest = {
        "schema_version": 1,
        "release_id": str((draft_rel or {}).get("id") or "pending"),
        "state": ReleaseState.RC_ACTIVE.value,
        "version": target_version,
        "previous_stable": latest_stable.lstrip("v"),
        "confirmed_downgrade": is_actual_downgrade,
        "downgraded_from_rc_tag": downgraded_from_rc_tag,
        "candidate": {
            "tag": next_rc_tag,
            "source_sha": target_sha,
            "approved_sha": "",
            "frozen": False,
        },
        "artifacts": {},
        "publication": {},
    }
    updated_body = merge_draft_dashboard(
        existing_body=(draft_rel or {}).get("body"),
        target_version=target_version,
        auto_notes=notes_data["stable_notes"],
        auto_status=(
            f"## Release Status\n- **State:** `{ReleaseState.RC_ACTIVE.value}`\n"
            f"- **Active RC:** `{next_rc_tag}` (`{target_sha[:12]}`)"
        ),
        manifest_block=render_manifest(draft_manifest),
    )

    rc_exists = any(
        not r.get("draft") and r.get("tag_name") == next_rc_tag for r in releases
    )
    if not rc_exists:
        github_api.create_release(
            repo,
            {
                "tag_name": next_rc_tag,
                "target_commitish": target_sha,
                "name": next_rc_tag,
                "body": notes_data["rc_notes"],
                "draft": False,
                "prerelease": True,
            },
        )

    _sync_rc_draft_and_tracker(
        repo=repo,
        draft_rel=draft_rel,
        target_version=target_version,
        next_rc_tag=next_rc_tag,
        target_sha=target_sha,
        notes_data=notes_data,
        draft_manifest=draft_manifest,
        updated_body=updated_body,
    )
    return 0


def _is_valid_publish_run(
    run: dict[str, Any] | None, tag: str, approved_sha: str
) -> bool:
    """Return True if ``run`` is a ``publish.yml`` release run for ``tag``."""
    if not run:
        return False
    return (
        run.get("event") == "release"
        and run.get("head_branch") == tag
        and str(run.get("head_sha") or "").strip().lower() == approved_sha
        and str(run.get("path") or "").strip() == ".github/workflows/publish.yml"
    )


def _lookup_publish_run(
    repo: str, tag: str, saved_run_id: str
) -> dict[str, Any] | None:
    """Look up the pinned publish run by ID or fall back to latest for ``tag``."""
    if saved_run_id:
        return github_api.get_workflow_run_by_id(repo, saved_run_id)
    return github_api.get_latest_publish_run(repo, tag)


def _resume_preflight(
    *,
    repo: str,
    stable_tag: str,
    target_version: str,
    approved_sha: str,
    existing_stable_sha: str | None,
    manifest: dict[str, Any] | None,
    pub_manifest: dict[str, Any],
    saved_run_id: str,
) -> tuple[bool, int, str]:
    """Run fail-closed registry and workflow preflight for ``resume_stable``."""
    pypi_status, pkg_statuses = _probe_all_pypi_packages(target_version)
    docker_pre, docker_pre_msg = registry.verify_docker_latest_parity(
        DOCKER_MAIN_REPO, stable_tag
    )
    fallback_state = str(
        (manifest or {}).get("state") or ReleaseState.STABLE_PARTIAL.value
    )
    if pypi_status == RegistryStatus.UNKNOWN or docker_pre == RegistryStatus.UNKNOWN:
        _write_step_summary(
            _render_stable_status_summary(
                stable_tag=stable_tag,
                final_state=fallback_state,
                stable_tag_ok=bool(existing_stable_sha),
                gh_release_ok=True,
                pypi_status=pypi_status,
                docker_status=docker_pre,
                publish_ok=False,
                note="Registry state UNKNOWN; leaving manifest unchanged.",
            )
        )
        return False, 1, saved_run_id

    existing_run = _lookup_publish_run(repo, stable_tag, saved_run_id)
    if existing_run and not _is_valid_publish_run(
        existing_run, stable_tag, approved_sha
    ):
        _write_step_summary(
            _render_stable_status_summary(
                stable_tag=stable_tag,
                final_state=fallback_state,
                stable_tag_ok=bool(existing_stable_sha),
                gh_release_ok=True,
                pypi_status=pypi_status,
                docker_status=docker_pre,
                publish_ok=False,
                note=(
                    f"Refusing to reuse run {existing_run.get('id')}: "
                    "event/branch/head_sha/workflow path does not match "
                    f"publish.yml release run for {stable_tag} @ {approved_sha}."
                ),
            )
        )
        return False, 1, saved_run_id

    if existing_run and existing_run.get("id"):
        saved_run_id = str(existing_run["id"])
        pub_manifest["publish_run_id"] = saved_run_id

    min_attempt = 1
    if (
        existing_run
        and existing_run.get("status") == "completed"
        and existing_run.get("conclusion") != "success"
    ):
        sha_matches = bool(
            existing_stable_sha
            and existing_stable_sha.strip().lower() == approved_sha.strip().lower()
        )
        core_ok, vendor_warnings, _ = evaluate_core_publish_success(
            repo=repo,
            run_obj=existing_run,
            stable_tag=stable_tag,
            min_attempt=1,
            sha_gate_passed=sha_matches,
        )
        if (
            core_ok
            and pypi_status == RegistryStatus.PRESENT
            and docker_pre == RegistryStatus.PRESENT
        ):
            if vendor_warnings:
                pub_manifest["warnings"] = vendor_warnings
            return True, int(existing_run.get("run_attempt") or 1), saved_run_id
        present_or_unknown = [
            f"{pkg}={st.value}"
            for pkg, st in pkg_statuses.items()
            if st in (RegistryStatus.PRESENT, RegistryStatus.UNKNOWN)
        ]
        if present_or_unknown:
            failed_jobs = github_api.list_failed_run_jobs(repo, existing_run["id"])
            job_lines = [
                f"  - [{j['name']}]({j['html_url']})"
                if j["html_url"]
                else f"  - {j['name']}"
                for j in failed_jobs
            ]
            note_text = (
                "Refusing blind `gh run rerun --failed` because one or "
                "more PyPI packages are already PRESENT or UNKNOWN: "
                f"{', '.join(present_or_unknown)}. Docker detail: {docker_pre_msg}"
            )
            if job_lines:
                note_text += "\n\nFailed jobs:\n" + "\n".join(job_lines)
            _write_step_summary(
                _render_stable_status_summary(
                    stable_tag=stable_tag,
                    final_state=fallback_state,
                    stable_tag_ok=bool(existing_stable_sha),
                    gh_release_ok=True,
                    pypi_status=pypi_status,
                    docker_status=docker_pre,
                    publish_ok=False,
                    note=note_text,
                )
            )
            return False, 1, saved_run_id
        min_attempt = int(existing_run.get("run_attempt") or 1) + 1
        github_api.rerun_failed_jobs(repo, existing_run["id"])

    return True, min_attempt, saved_run_id


def _poll_publish_run(
    *,
    repo: str,
    stable_tag: str,
    mode: str,
    min_attempt: int,
    saved_run_id: str,
    pub_manifest: dict[str, Any],
    stop_early_on_missing: bool,
) -> tuple[dict[str, Any] | None, bool]:
    """Poll ``publish.yml`` completion up to ``STABLE_PUBLISH_WAIT_SEC``."""
    poll_start = time.monotonic()
    missing_run_polls = 0
    while True:
        run_obj = _lookup_publish_run(repo, stable_tag, saved_run_id)
        if run_obj and run_obj.get("id"):
            saved_run_id = str(run_obj["id"])
            pub_manifest["publish_run_id"] = saved_run_id
        if (
            run_obj
            and run_obj.get("status") == "completed"
            and int(run_obj.get("run_attempt") or 1) >= min_attempt
        ):
            return run_obj, False
        if run_obj is None:
            missing_run_polls += 1
            if (
                mode == "resume_stable"
                and stop_early_on_missing
                and missing_run_polls >= 2
            ):
                return None, False
        if int(time.monotonic() - poll_start) >= STABLE_PUBLISH_WAIT_SEC:
            return run_obj, True
        time.sleep(30)


def _finalize_stable_release(
    *,
    repo: str,
    rel_id: str,
    stable_tag: str,
    target_version: str,
    final_stable_sha: str,
    actual_build_sha: str,
    final_state: str,
    publish_ok: bool,
    pypi_status: RegistryStatus,
    docker_status: RegistryStatus,
    note: str,
    vendor_warnings: list[str],
    notes_data: dict[str, Any],
    pub_manifest: dict[str, Any],
) -> int:
    """Persist final stable manifest, write summary, and comment/close tracker."""
    if rel_id:
        fresh_rel = github_api.get_release_by_id(repo, rel_id)
        fresh_manifest = _safe_parse_manifest(fresh_rel.get("body"))
        if fresh_manifest and str(fresh_manifest.get("version")) != target_version:
            print(
                f"Release {rel_id} manifest drifted during publish wait; "
                "refusing to overwrite body",
                file=sys.stderr,
            )
            return 1
        fresh_body = fresh_rel.get("body") or ""
        patched_body = _replace_manifest_block(fresh_body, pub_manifest)
        final_body = (
            patched_body
            if patched_body is not None
            else _render_stable_release_body(
                notes_data["stable_notes"],
                pub_manifest,
                maintainer_notes=_extract_maintainer_notes(fresh_body),
            )
        )
        github_api.patch_release(repo, rel_id, {"body": final_body})

    _write_step_summary(
        _render_stable_status_summary(
            stable_tag=stable_tag,
            final_state=final_state,
            stable_tag_ok=True,
            gh_release_ok=True,
            pypi_status=pypi_status,
            docker_status=docker_status,
            publish_ok=publish_ok,
            note=note,
            warnings=vendor_warnings,
        )
    )

    tracker_num = os.environ.get("TRACKER_ISSUE_NUMBER", "").strip()
    try:
        if not tracker_num:
            tracker_obj = resolve_active_tracker(repo, expected_version=target_version)
            if tracker_obj:
                tracker_num = str(tracker_obj.get("number") or "")
        if tracker_num:
            comment_body = (
                f"Stable release `{stable_tag}` (`{final_stable_sha[:12]}`) "
                f"finished with state **`{final_state}`**.\n"
                f"- PyPI: `{pypi_status.value}`\n"
                f"- Docker `latest`: `{docker_status.value}`"
            )
            if note:
                comment_body += f"\n- Note: {note}"
            if vendor_warnings:
                comment_body += "\n- Optional vendor warnings:\n" + "\n".join(
                    f"  - {w}" for w in vendor_warnings
                )
            github_api.comment_release_tracker(
                repo,
                tracker_num,
                comment_body,
                close=(final_state == ReleaseState.STABLE_RELEASED.value),
            )
    except _TRACKER_ERRORS as exc:
        logger.warning("Failed to update Release Tracking Issue: %s", exc)
        warn_msg = (
            f"Release `{stable_tag}` reached `{final_state}`, but updating "
            f"Tracking Issue failed: {exc}"
        )
        _write_step_summary(["### Tracking Issue Update WARNING", "", f"- {warn_msg}"])
        print(warn_msg, file=sys.stderr)

    print(f"Release {stable_tag} at {final_stable_sha} state={final_state}")
    return 0 if final_state == ReleaseState.STABLE_RELEASED.value else 1


def _render_stable_release_body(
    stable_notes: str,
    pub_manifest: dict[str, Any],
    *,
    maintainer_notes: str = "",
) -> str:
    """Render clean public stable notes with optional manual notes and manifest."""
    sections: list[str] = []
    clean_notes = stable_notes.strip()
    clean_manual = maintainer_notes.strip()
    if clean_manual and not re.search(r"(?im)^##\s+Maintainer Notes\s*$", clean_notes):
        sections.append(f"## Maintainer Notes\n{clean_manual}")
    if clean_notes:
        sections.append(clean_notes)
    sections.append(render_manifest(pub_manifest))
    return "\n\n".join(sections)


def _publish_stable_release_atomically(
    *,
    repo: str,
    target_rel: dict[str, Any] | None,
    rel_id: str,
    stable_tag: str,
    target_version: str,
    approved_sha: str,
    notes_data: dict[str, Any],
    pub_manifest: dict[str, Any],
    maintainer_notes: str = "",
) -> tuple[str, bool]:
    """Publish the stable GitHub Release so the Release API creates the tag once."""
    clean_body = _render_stable_release_body(
        notes_data["stable_notes"],
        pub_manifest,
        maintainer_notes=maintainer_notes,
    )
    if target_rel and target_rel.get("draft"):
        github_api.patch_release(
            repo,
            rel_id,
            {
                "tag_name": stable_tag,
                "target_commitish": approved_sha,
                "name": stable_tag,
                "body": clean_body,
                "draft": False,
                "prerelease": False,
                "make_latest": "true",
            },
        )
        return rel_id, True
    if target_rel is None:
        created = github_api.create_release(
            repo,
            {
                "tag_name": stable_tag,
                "target_commitish": approved_sha,
                "name": stable_tag,
                "body": clean_body,
                "draft": False,
                "prerelease": False,
                "make_latest": "true",
            },
        )
        new_id = str(created["id"])
        pub_manifest["release_id"] = new_id
        return new_id, True
    return rel_id, False


def _load_stable_notes(
    *,
    mode: str,
    stable_tag: str,
    approved_sha: str,
    target_rel: dict[str, Any] | None,
    notes_in: Path,
) -> dict[str, Any] | None:
    """Load or preserve stable release notes, validating ``target_sha``."""
    if mode == "resume_stable":
        preserved = _extract_auto_notes((target_rel or {}).get("body"))
        return {
            "target_sha": approved_sha,
            "stable_notes": preserved
            or f"## Release Notes (`{stable_tag}`)\nPreserved from release.",
        }
    notes_data = json.loads(notes_in.read_text(encoding="utf-8"))
    if notes_data.get("target_sha", "").lower() != approved_sha:
        print("Notes target_sha does not match approved_sha", file=sys.stderr)
        return None
    return notes_data


def _build_publishing_manifest(
    *,
    rel_id: str,
    target_version: str,
    latest_stable: str,
    cand_tag: str,
    rc_sha: str | None,
    approved_sha: str,
    existing_stable_sha: str | None,
    target_rel: dict[str, Any] | None,
    manifest: dict[str, Any] | None,
) -> dict[str, Any]:
    """Construct the initial ``STABLE_PUBLISHING`` manifest dictionary."""
    prev_stable_ver = str(
        (manifest or {}).get("previous_stable") or latest_stable.lstrip("v")
    )
    saved_run_id = str((manifest or {}).get("publish_run_id") or "").strip()
    existing_pub = (manifest or {}).get("publication") or {}
    return {
        "schema_version": 1,
        "release_id": rel_id or "pending",
        "publish_run_id": saved_run_id,
        "state": ReleaseState.STABLE_PUBLISHING.value,
        "version": target_version,
        "previous_stable": prev_stable_ver,
        "candidate": {
            "tag": cand_tag,
            "source_sha": rc_sha or "",
            "approved_sha": approved_sha,
            "frozen": True,
        },
        "artifacts": (manifest or {}).get("artifacts", {}),
        "publication": {
            "stable_tag": bool(existing_stable_sha),
            "github_release": bool(target_rel and not target_rel.get("draft")),
            "pypi": bool(existing_pub.get("pypi", False)),
            "docker_latest": bool(existing_pub.get("docker_latest", False)),
        },
    }


def _verify_and_finalize_stable_publish(
    *,
    repo: str,
    rel_id: str,
    mode: str,
    stable_tag: str,
    target_version: str,
    approved_sha: str,
    rc_sha: str,
    final_stable_sha: str,
    min_attempt: int,
    saved_run_id: str,
    stop_early_on_missing: bool,
    notes_data: dict[str, Any],
    pub_manifest: dict[str, Any],
) -> int:
    """Poll publish.yml, verify SHA + core targets, and finalize the release."""
    run_obj, publish_still_running = _poll_publish_run(
        repo=repo,
        stable_tag=stable_tag,
        mode=mode,
        min_attempt=min_attempt,
        saved_run_id=saved_run_id,
        pub_manifest=pub_manifest,
        stop_early_on_missing=stop_early_on_missing,
    )
    actual_build_sha = str((run_obj or {}).get("head_sha") or "").strip().lower()
    sha_gate = verify_stable_sha_pin(
        approved_sha=approved_sha,
        rc_tag_sha=rc_sha,
        build_source_sha=actual_build_sha,
        stable_tag_sha=final_stable_sha,
    )
    publish_ok, vendor_warnings, fail_note = evaluate_core_publish_success(
        repo=repo,
        run_obj=run_obj,
        stable_tag=stable_tag,
        min_attempt=min_attempt,
        sha_gate_passed=sha_gate.passed,
    )
    pypi_status, _ = _probe_all_pypi_packages(target_version)
    docker_status, docker_msg = registry.verify_docker_latest_parity(
        DOCKER_MAIN_REPO, stable_tag
    )
    pub_manifest["publication"]["pypi"] = pypi_status == RegistryStatus.PRESENT
    pub_manifest["publication"]["docker_latest"] = (
        docker_status == RegistryStatus.PRESENT
    )
    if vendor_warnings:
        pub_manifest["warnings"] = vendor_warnings

    final_state = (
        verify_stable_completion(pub_manifest["publication"])
        if publish_ok
        else (
            ReleaseState.STABLE_PUBLISHING.value
            if publish_still_running
            else ReleaseState.STABLE_PARTIAL.value
        )
    )
    pub_manifest["state"] = final_state
    note = (
        f"Build source SHA verification failed: {sha_gate.blockers}"
        if not sha_gate.passed
        else (
            fail_note
            if (not publish_ok and not publish_still_running)
            else (docker_msg if docker_status != RegistryStatus.PRESENT else "")
        )
    )
    return _finalize_stable_release(
        repo=repo,
        rel_id=rel_id,
        stable_tag=stable_tag,
        target_version=target_version,
        final_stable_sha=final_stable_sha,
        actual_build_sha=actual_build_sha,
        final_state=final_state,
        publish_ok=publish_ok,
        pypi_status=pypi_status,
        docker_status=docker_status,
        note=note,
        vendor_warnings=vendor_warnings,
        notes_data=notes_data,
        pub_manifest=pub_manifest,
    )


def cmd_promote_stable(
    *,
    notes_in: Path = Path("/tmp/notes/release_notes.json"),
) -> int:
    """Execute locked ``stable-promote`` with independent SHA & core target checks."""
    if not os.environ.get("GH_TOKEN", "").strip():
        print("RELEASE_BOT_TOKEN is required for stable-promote", file=sys.stderr)
        return 1

    repo = os.environ["GITHUB_REPOSITORY"]
    mode = os.environ["MODE"]
    actor_err = _require_maintainer_actor(repo, os.environ["ACTOR"], "stable promotion")
    if actor_err:
        print(actor_err, file=sys.stderr)
        return 1

    tags = github_api.list_tags()
    releases = github_api.list_releases(repo)
    anchors = select_release_anchors(releases=releases, tags=tags)
    cand_tag, approved_sha, target_rel, manifest, val = resolve_and_validate_promotion(
        repo=repo,
        mode=mode,
        candidate_rc_tag=os.environ.get("CANDIDATE_RC_TAG", ""),
        approved_sha=os.environ.get("APPROVED_SHA", ""),
        tags=tags,
        releases=releases,
        latest_stable=anchors.latest_stable,
        expected_release_id=os.environ.get("EXPECTED_RELEASE_ID", "").strip(),
        newest_rc_tag=anchors.active_rc_tag,
    )
    if not val.valid:
        print("\n".join(val.errors), file=sys.stderr)
        return 1

    stable_tag = f"v{val.target_version}"
    rc_sha = github_api.tag_sha(cand_tag)
    existing_stable_sha = github_api.tag_sha(stable_tag)
    notes_data = _load_stable_notes(
        mode=mode,
        stable_tag=stable_tag,
        approved_sha=approved_sha,
        target_rel=target_rel,
        notes_in=notes_in,
    )
    if notes_data is None:
        return 1

    rel_id = str((target_rel or {}).get("id") or "")
    pub_manifest = _build_publishing_manifest(
        rel_id=rel_id,
        target_version=val.target_version,
        latest_stable=anchors.latest_stable,
        cand_tag=cand_tag,
        rc_sha=rc_sha,
        approved_sha=approved_sha,
        existing_stable_sha=existing_stable_sha,
        target_rel=target_rel,
        manifest=manifest,
    )
    saved_run_id = str(pub_manifest["publish_run_id"])
    resume_preflight_done = False
    min_attempt = 1
    if mode == "resume_stable" and bool(target_rel and not target_rel.get("draft")):
        ok, min_attempt, saved_run_id = _resume_preflight(
            repo=repo,
            stable_tag=stable_tag,
            target_version=val.target_version,
            approved_sha=approved_sha,
            existing_stable_sha=existing_stable_sha,
            manifest=manifest,
            pub_manifest=pub_manifest,
            saved_run_id=saved_run_id,
        )
        if not ok:
            return 1
        resume_preflight_done = True

    maintainer_notes = _extract_maintainer_notes((target_rel or {}).get("body"))
    if target_rel:
        if target_rel.get("draft"):
            publishing_body = merge_draft_dashboard(
                existing_body=target_rel.get("body"),
                target_version=val.target_version,
                auto_notes=notes_data["stable_notes"],
                auto_status=(
                    f"## Release Status\n- **State:** "
                    f"`{ReleaseState.STABLE_PUBLISHING.value}`\n"
                    f"- **Candidate:** `{cand_tag}` (`{approved_sha[:12]}`)"
                ),
                manifest_block=render_manifest(pub_manifest),
            )
        else:
            publishing_body = _render_stable_release_body(
                notes_data["stable_notes"],
                pub_manifest,
                maintainer_notes=maintainer_notes,
            )
        github_api.patch_release(repo, rel_id, {"body": publishing_body})

    rel_id, published_in_this_run = _publish_stable_release_atomically(
        repo=repo,
        target_rel=target_rel,
        rel_id=rel_id,
        stable_tag=stable_tag,
        target_version=val.target_version,
        approved_sha=approved_sha,
        notes_data=notes_data,
        pub_manifest=pub_manifest,
        maintainer_notes=maintainer_notes,
    )
    final_stable_sha = (
        github_api.get_remote_commit_sha(repo, stable_tag)
        or github_api.tag_sha(stable_tag)
        or ""
    )
    if final_stable_sha != approved_sha or (rc_sha or "") != approved_sha:
        print(
            f"Tag SHA mismatch: stable={final_stable_sha} rc={rc_sha} "
            f"approved={approved_sha}",
            file=sys.stderr,
        )
        return 1
    pub_manifest["publication"]["stable_tag"] = True
    pub_manifest["publication"]["github_release"] = True

    return _verify_and_finalize_stable_publish(
        repo=repo,
        rel_id=rel_id,
        mode=mode,
        stable_tag=stable_tag,
        target_version=val.target_version,
        approved_sha=approved_sha,
        rc_sha=rc_sha or "",
        final_stable_sha=final_stable_sha,
        min_attempt=min_attempt,
        saved_run_id=saved_run_id,
        stop_early_on_missing=resume_preflight_done or not published_in_this_run,
        notes_data=notes_data,
        pub_manifest=pub_manifest,
    )


def main(argv: list[str] | None = None) -> int:
    """Dispatch the requested release workflow subcommand."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sub.add_parser("generate-notes")
    sub.add_parser("publish-rc")
    sub.add_parser("promote-stable")
    args = parser.parse_args(argv)
    if args.cmd == "plan":
        return cmd_plan()
    if args.cmd == "generate-notes":
        return cmd_generate_notes()
    if args.cmd == "publish-rc":
        return cmd_publish_rc()
    return cmd_promote_stable()


if __name__ == "__main__":
    sys.exit(main())
