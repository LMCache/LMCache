# SPDX-License-Identifier: Apache-2.0
"""CLI entry points for automated RC and manual stable release jobs."""

# Standard
from pathlib import Path
from typing import Any
import argparse
import json
import os
import sys
import time

# Local
# First Party (relative within release package)
from . import github_api, registry
from .gates import (
    evaluate_rc_gate,
    inspect_dockerfile_pins,
    parse_required_rc_checks,
    verify_pypi_repository_isolation,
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
    ReleaseState,
    ReleaseTag,
    detect_unfinished_stable,
    find_lmcache_draft,
    parse_manifest,
    plan_rc_cycle,
    render_manifest,
    select_release_anchors,
    validate_promotion_candidate,
    verify_stable_completion,
)

RC_WAIT_TIMEOUT_SEC = 900
STABLE_PUBLISH_WAIT_SEC = 3600
VALID_MODES = frozenset({"dry_run", "run_rc", "promote_stable", "resume_stable"})
DOCKER_MAIN_REPO = "lmcache/vllm-openai"
PYPI_PROD_URL = "https://upload.pypi.org/legacy/"
PYPI_RELEASE_PACKAGES = (
    "lmcache",
    "lmcache-cli",
    "lmcache-client",
    "lmcache-nixl",
    "lmcache-rust-raw-block-io",
)
TRACKER_LABEL = "release-tracker"
SKIP_LABELS = frozenset({"skip", "release:skip"})
LGTM_LABELS = frozenset({"lgtm", "release:lgtm"})
CUT_RC_LABELS = frozenset({"cut-rc", "release:rc"})


def resolve_active_tracker(
    repo: str,
    *,
    expected_version: str | None,
    expected_issue_number: str | None = None,
) -> dict[str, Any] | None:
    """Resolve the unique open Release Tracking Issue for ``expected_version``.

    Fails closed (raises ``ValueError``) if multiple open trackers exist for the
    same version, or if ``expected_issue_number`` does not match the unique open
    tracker. Returns ``None`` when ``expected_version`` is unknown (never picks
    an arbitrary tracker).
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
    """Extract existing AUTO_NOTES content verbatim for resume_stable."""
    if not body:
        return ""
    if AUTO_NOTES_START not in body or AUTO_NOTES_END not in body:
        return ""
    start = body.index(AUTO_NOTES_START) + len(AUTO_NOTES_START)
    end = body.index(AUTO_NOTES_END)
    return body[start:end].strip() if end >= start else ""


def _release_target_base_version(rel: dict[str, Any] | None) -> str | None:
    """Read the actual target base version from a GitHub release object."""
    if not rel:
        return None
    raw = str(rel.get("tag_name") or rel.get("name") or "").strip()
    if not raw:
        return None
    try:
        return ReleaseTag.parse_base_version(raw).base_str()
    except ValueError:
        return raw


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
) -> tuple[str, str, dict[str, Any] | None, dict[str, Any] | None, Any]:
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
            f"Target release changed or disappeared since approval "
            f"(expected id={expected_release_id})"
        )
    manifest = _safe_parse_manifest((target_rel or {}).get("body"))
    draft_ver = _release_target_base_version(target_rel)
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
    )
    return cand_tag, app_sha, target_rel, manifest, val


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
    """Parse an embedded release manifest, returning None if absent/invalid."""
    try:
        return parse_manifest(body)
    except (ValueError, json.JSONDecodeError):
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
    """Locate a unique unfinished stable release manifest for auto-resume.

    Returns:
        Tuple of ``(release_obj, manifest, error_message)``.
    """
    candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for rel in releases:
        manifest = _safe_parse_manifest(rel.get("body"))
        if not manifest:
            continue
        state = manifest.get("state")
        pub = manifest.get("publication", {})
        incomplete_released = state == ReleaseState.STABLE_RELEASED.value and not (
            pub.get("stable_tag")
            and pub.get("github_release")
            and pub.get("pypi", True)
            and pub.get("docker_latest")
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
        for item in blockers:
            lines.append(f"- {item}")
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
        f"| publish.yml run | `{pub_label}` |",
        f"| PyPI | `{pypi_status.value}` |",
        f"| Docker `latest` | `{docker_status.value}` |",
    ]
    if note:
        lines.extend(["", note])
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
    """Probe Pre-release, PyPI, and Docker status for the active RC tag.

    Returns:
        Tuple of ``(pre_release_ok, pypi_ok, docker_ok, unknown_errors)``.
    """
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


def cmd_plan(
    *,
    plan_out: Path = Path("/tmp/release_plan.json"),
    prs_out: Path = Path("/tmp/release_prs.json"),
) -> int:
    """Execute the ``plan`` job: scan state, pre-validate, evaluate RC gate."""
    repo = os.environ["GITHUB_REPOSITORY"]
    mode = _resolve_mode(os.environ["EVENT_NAME"], os.environ.get("INPUT_ACTION", ""))
    is_dry_run = mode == "dry_run"

    dev_sha = github_api.run_git(["rev-parse", "origin/dev"]).lower()
    tags = github_api.list_tags()
    releases = github_api.list_releases(repo)
    draft_rel = find_lmcache_draft(releases)
    anchors = select_release_anchors(releases=releases, tags=tags)
    latest_stable = anchors.latest_stable
    active_rc = anchors.active_rc_tag
    published_stable = _published_stable_release(releases, latest_stable)
    active_rc_sha = tags.get(active_rc) if active_rc else None

    if mode in ("promote_stable", "resume_stable"):
        cand_in = os.environ.get("INPUT_CANDIDATE_RC_TAG", "")
        sha_in = os.environ.get("INPUT_APPROVED_SHA", "")
        tracker_num = os.environ.get("ISSUE_NUMBER", "").strip()
        if os.environ.get("EVENT_NAME") == "issues":
            actor = os.environ.get("ACTOR", "").strip()
            actor_err = _require_maintainer_actor(
                repo, actor, "Stable promotion via lgtm label"
            )
            if actor_err:
                _write_step_summary(
                    ["### LGTM Promotion Rejected", "", f"- {actor_err}"]
                )
                print(actor_err, file=sys.stderr)
                return 1
            draft_manifest = _safe_parse_manifest((draft_rel or {}).get("body"))
            if not draft_manifest:
                msg = (
                    "LGTM promotion requires an active Draft Release with "
                    "a valid manifest"
                )
                _write_step_summary(["### LGTM Promotion Rejected", "", f"- {msg}"])
                print(msg, file=sys.stderr)
                return 1
            draft_ver = str(draft_manifest.get("version") or "").strip()
            try:
                tracker = resolve_active_tracker(
                    repo,
                    expected_version=draft_ver,
                    expected_issue_number=tracker_num,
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
        )
        if not val.valid:
            _write_step_summary(
                [f"### {mode} Pre-Validation Failed", ""]
                + [f"- {e}" for e in val.errors]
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

    event_name = os.environ.get("EVENT_NAME", "")
    draft_ver_hint = _release_target_base_version(draft_rel)
    if mode == "run_rc" and event_name in {"issues", "workflow_dispatch"}:
        actor = os.environ.get("ACTOR", "").strip()
        actor_err = _require_maintainer_actor(
            repo, actor, f"manual RC cut ({event_name})"
        )
        if actor_err:
            _write_step_summary(
                ["### Manual RC Trigger Rejected", "", f"- {actor_err}"]
            )
            print(actor_err, file=sys.stderr)
            return 1
        if event_name == "issues":
            issue_num = os.environ.get("ISSUE_NUMBER", "").strip()
            try:
                resolve_active_tracker(
                    repo,
                    expected_version=draft_ver_hint,
                    expected_issue_number=issue_num,
                )
            except ValueError as exc:
                _write_step_summary(["### RC Label Trigger Rejected", "", f"- {exc}"])
                print(str(exc), file=sys.stderr)
                return 1

    ctrl = parse_release_control((draft_rel or {}).get("body"))
    try:
        tracker_skipped = _tracker_has_skip_label(repo, target_version=draft_ver_hint)
    except ValueError as exc:
        _write_step_summary(["### Release Tracker Conflict", "", f"- {exc}"])
        print(str(exc), file=sys.stderr)
        return 1
    effective_frozen = ctrl.freeze_rc or tracker_skipped
    override = os.environ.get("INPUT_OVERRIDE", "").strip() or None
    confirm_dg = os.environ.get("INPUT_CONFIRM_DOWNGRADE", "").lower() == "true"

    pypi_all = registry.probe_pypi_versions("lmcache")
    if pypi_all.status == RegistryStatus.UNKNOWN:
        _write_step_summary(
            [
                "### Registry Unreachable (`UNKNOWN`)",
                "",
                f"- PyPI probe failed: `{pypi_all.error}`",
                "- Refusing to plan a new RC until PyPI state can be verified.",
            ]
        )
        print(f"PyPI state UNKNOWN: {pypi_all.error}", file=sys.stderr)
        return 1

    pre_ok, pypi_ok, docker_ok, unknown_errs = _probe_active_rc_targets(
        releases, active_rc
    )
    if unknown_errs:
        _write_step_summary(
            ["### Active RC Registry Unreachable (`UNKNOWN`)", ""]
            + [f"- {err}" for err in unknown_errs]
        )
        print(
            "Active RC registry state UNKNOWN: " + "; ".join(unknown_errs),
            file=sys.stderr,
        )
        return 1

    # Resolve RECOVER_RC_PRERELEASE BEFORE collecting PRs or evaluating CI so
    # both notes and gate checks target the exact RC SHA, never a newer dev SHA.
    unfinished_early = detect_unfinished_stable(
        latest_stable=latest_stable,
        tags=tags,
        draft_release=draft_rel,
        published_stable=published_stable,
        registries={"pypi": pypi_all.versions}
        if pypi_all.status == RegistryStatus.PRESENT
        else None,
    )
    recover_missing_prerelease = bool(
        active_rc
        and active_rc_sha
        and not pre_ok
        and not effective_frozen
        and not unfinished_early.unfinished
    )

    if recover_missing_prerelease and active_rc and active_rc_sha:
        active_parsed = ReleaseTag.parse(active_rc)
        prev_rcs: list[ReleaseTag] = []
        for tname in tags:
            try:
                parsed = ReleaseTag.parse(tname)
            except ValueError:
                continue
            if (
                parsed.is_rc
                and parsed.to_stable() == active_parsed.to_stable()
                and parsed < active_parsed
            ):
                prev_rcs.append(parsed)
        prev_rc_ref = max(prev_rcs).tag_name() if prev_rcs else latest_stable
        pr_cache: dict[str, list[dict[str, Any]]] = {}
        cum_prs = github_api.list_merged_prs_in_range(
            repo, latest_stable, active_rc_sha, commit_pr_cache=pr_cache
        )
        inc_prs = github_api.list_merged_prs_in_range(
            repo, prev_rc_ref, active_rc_sha, commit_pr_cache=pr_cache
        )
        prs_out.write_text(
            json.dumps({"incremental_prs": inc_prs, "cumulative_prs": cum_prs}),
            encoding="utf-8",
        )
        plan = plan_rc_cycle(
            latest_stable=latest_stable,
            dev_head_sha=active_rc_sha,
            active_rc_tag=active_rc,
            active_rc_sha=active_rc_sha,
            cumulative_prs=cum_prs,
            tags=tags,
            draft_release=draft_rel,
            published_stable=published_stable,
            registries={"pypi": pypi_all.versions}
            if pypi_all.status == RegistryStatus.PRESENT
            else None,
            draft_override=override,
            confirm_downgrade=confirm_dg,
            frozen=effective_frozen,
            pre_release_exists=pre_ok,
            pypi_published=pypi_ok,
            docker_published=docker_ok,
        )
        gate_sha = active_rc_sha
        should_cut_rc = True
        decision = "RECOVER_RC_PRERELEASE"
        next_rc_tag = str(active_rc)
        out_target_sha = str(active_rc_sha)
        out_target_ver = active_parsed.base_str()
        out_prev_rc_tag = prev_rc_ref if prev_rcs else ""
    else:
        pr_cache = {}
        cum_prs = github_api.list_merged_prs_in_range(
            repo, latest_stable, dev_sha, commit_pr_cache=pr_cache
        )
        inc_prs = github_api.list_merged_prs_in_range(
            repo, active_rc or latest_stable, dev_sha, commit_pr_cache=pr_cache
        )
        prs_out.write_text(
            json.dumps({"incremental_prs": inc_prs, "cumulative_prs": cum_prs}),
            encoding="utf-8",
        )
        plan = plan_rc_cycle(
            latest_stable=latest_stable,
            dev_head_sha=dev_sha,
            active_rc_tag=active_rc,
            active_rc_sha=active_rc_sha,
            cumulative_prs=cum_prs,
            tags=tags,
            draft_release=draft_rel,
            published_stable=published_stable,
            registries={"pypi": pypi_all.versions}
            if pypi_all.status == RegistryStatus.PRESENT
            else None,
            draft_override=override,
            confirm_downgrade=confirm_dg,
            frozen=effective_frozen,
            pre_release_exists=pre_ok,
            pypi_published=pypi_ok,
            docker_published=docker_ok,
        )
        gate_sha = plan.target_sha
        should_cut_rc = plan.should_cut_rc
        decision = plan.decision
        next_rc_tag = plan.next_rc_tag or ""
        out_target_sha = gate_sha
        out_target_ver = plan.target_version
        out_prev_rc_tag = plan.prev_rc_tag or ""

    req_checks = parse_required_rc_checks(os.environ.get("RC_REQUIRED_CHECKS"))
    start_ts = time.monotonic()
    rc_gate = evaluate_rc_gate(
        ci_results=github_api.collect_ci_results(repo, gate_sha),
        required_checks=req_checks,
        expected_sha=gate_sha,
        wait_elapsed_sec=0,
        wait_timeout_sec=RC_WAIT_TIMEOUT_SEC,
    )
    while not is_dry_run and should_cut_rc and rc_gate.verdict == "WAIT":
        elapsed = int(time.monotonic() - start_ts)
        if elapsed >= RC_WAIT_TIMEOUT_SEC:
            rc_gate = evaluate_rc_gate(
                ci_results=github_api.collect_ci_results(repo, gate_sha),
                required_checks=req_checks,
                expected_sha=gate_sha,
                wait_elapsed_sec=elapsed,
                wait_timeout_sec=RC_WAIT_TIMEOUT_SEC,
            )
            break
        time.sleep(30)
        elapsed = int(time.monotonic() - start_ts)
        rc_gate = evaluate_rc_gate(
            ci_results=github_api.collect_ci_results(repo, gate_sha),
            required_checks=req_checks,
            expected_sha=gate_sha,
            wait_elapsed_sec=elapsed,
            wait_timeout_sec=RC_WAIT_TIMEOUT_SEC,
        )

    if plan.reconcile.action == "RETRY_ACTIVE_RC" and not recover_missing_prerelease:
        _write_step_summary(
            [
                f"### Active RC Missing Artifacts — `{active_rc}`",
                "",
                f"- Missing targets: {', '.join(plan.reconcile.missing_targets)}",
                "- **Next action:** Inspect or rerun the existing `publish.yml` "
                f"run for `{active_rc}` before cutting a new RC.",
            ]
        )
    if should_cut_rc and rc_gate.verdict != "PASS":
        _write_step_summary(
            _render_rc_blocked_summary(
                candidate_tag=next_rc_tag or f"v{out_target_ver}",
                target_sha=out_target_sha,
                verdict=rc_gate.verdict,
                checks=rc_gate.details.get("checks", {}),
                blockers=rc_gate.blockers,
            )
        )

    if event_name == "issues" and (not should_cut_rc or rc_gate.verdict != "PASS"):
        _write_step_summary(
            [
                "### `cut-rc` Did Not Publish",
                "",
                f"- Decision: `{decision}` (RC gate: `{rc_gate.verdict}`)",
                "- **Next action:** Remove and re-add the `cut-rc` label on "
                "the Release Tracking Issue once ready to retry.",
            ]
        )

    plan_payload = {
        "mode": mode,
        "decision": decision,
        "should_cut_rc": should_cut_rc,
        "rc_gate_verdict": rc_gate.verdict,
        "rc_gate_blockers": rc_gate.blockers,
        "latest_stable": plan.latest_stable,
        "notes_base_ref": plan.latest_stable,
        "target_version": out_target_ver,
        "next_rc_tag": next_rc_tag,
        "target_sha": out_target_sha,
        "prev_rc_tag": out_prev_rc_tag,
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
            "decision": decision,
            "should_cut_rc": "true" if should_cut_rc else "false",
            "rc_gate_verdict": rc_gate.verdict,
            "latest_stable": plan.latest_stable,
            "notes_base_ref": plan.latest_stable,
            "target_version": out_target_ver,
            "next_rc_tag": next_rc_tag,
            "target_sha": out_target_sha,
            "prev_rc_tag": out_prev_rc_tag,
            "is_dry_run": "true" if is_dry_run else "false",
            "draft_release_id": str((draft_rel or {}).get("id") or ""),
            "tracker_issue_number": os.environ.get("ISSUE_NUMBER", "").strip(),
        }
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
        inc_prs = github_api.list_merged_prs_in_range(
            repo, prev_rc or notes_base, target_sha
        )
        cum_prs = github_api.list_merged_prs_in_range(repo, notes_base, target_sha)

    api_key = os.environ.get("RELEASE_AI_API_KEY", "").strip()
    res = generate_release_notes(
        incremental_prs=inc_prs,
        cumulative_prs=cum_prs,
        prev_rc=prev_rc,
        latest_stable=notes_base,
        target_version=target_version,
        ai_endpoint=DEFAULT_AI_ENDPOINT if api_key else None,
        ai_api_key=api_key or None,
        ai_model=DEFAULT_AI_MODEL,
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


def cmd_publish_rc(*, notes_in: Path = Path("/tmp/notes/release_notes.json")) -> int:
    """Execute locked ``rc-publish`` job with full revalidation before tagging."""
    if not os.environ.get("GH_TOKEN", "").strip():
        print("RELEASE_BOT_TOKEN is required for rc-publish", file=sys.stderr)
        return 1
    pypi_gate = verify_pypi_repository_isolation(
        mode="rc", repository_url=PYPI_PROD_URL
    )
    if not pypi_gate.passed:
        print("\n".join(pypi_gate.blockers), file=sys.stderr)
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
    active_rc = anchors.active_rc_tag
    published_stable = _published_stable_release(releases, latest_stable)
    next_rc_parsed = ReleaseTag.parse(next_rc_tag)
    if next_rc_parsed.to_stable() <= ReleaseTag.parse(latest_stable):
        print(
            f"Target RC {next_rc_tag} is not newer than latest stable {latest_stable}",
            file=sys.stderr,
        )
        return 1
    if active_rc:
        active_rc_parsed = ReleaseTag.parse(active_rc)
        if (
            next_rc_parsed.to_stable() == active_rc_parsed.to_stable()
            and next_rc_parsed < active_rc_parsed
        ):
            print(
                f"Refusing RC ordinal rollback from {active_rc} to {next_rc_tag} "
                "(not allowed even when confirm_downgrade=true)",
                file=sys.stderr,
            )
            return 1
        if not confirm_dg and next_rc_parsed.to_stable() < active_rc_parsed.to_stable():
            print(
                f"Refusing downgrade from active RC {active_rc} to {next_rc_tag} "
                "without confirm_downgrade=true",
                file=sys.stderr,
            )
            return 1

    pypi_all = registry.probe_pypi_versions("lmcache")
    if pypi_all.status == RegistryStatus.UNKNOWN:
        print(f"PyPI state UNKNOWN under lock: {pypi_all.error}", file=sys.stderr)
        return 1

    unfinished = detect_unfinished_stable(
        latest_stable=latest_stable,
        tags=tags,
        draft_release=draft_rel,
        published_stable=published_stable,
        registries={"pypi": pypi_all.versions}
        if pypi_all.status == RegistryStatus.PRESENT
        else None,
    )
    if unfinished.unfinished:
        print(f"Holding RC generation: {unfinished.reason}", file=sys.stderr)
        return 1

    event_name = os.environ.get("EVENT_NAME", "")
    if event_name in {"issues", "workflow_dispatch"}:
        actor = os.environ.get("ACTOR", "").strip()
        actor_err = _require_maintainer_actor(
            repo, actor, f"manual RC publish ({event_name})"
        )
        if actor_err:
            print(actor_err, file=sys.stderr)
            return 1

    if parse_release_control((draft_rel or {}).get("body")).freeze_rc:
        print("Draft is frozen; aborting RC creation under lock.")
        return 0
    draft_ver_hint = _release_target_base_version(draft_rel)
    versions_to_check = {v for v in (draft_ver_hint, target_version) if v}
    for ver_check in sorted(versions_to_check):
        if _tracker_has_skip_label(repo, target_version=ver_check):
            print(
                f"Release Tracking Issue for v{ver_check} has skip label; "
                "aborting RC creation under lock."
            )
            return 0

    req_checks = parse_required_rc_checks(os.environ.get("RC_REQUIRED_CHECKS"))
    rc_gate = evaluate_rc_gate(
        ci_results=github_api.collect_ci_results(repo, target_sha),
        required_checks=req_checks,
        expected_sha=target_sha,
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

    draft_manifest = {
        "schema_version": 1,
        "release_id": str((draft_rel or {}).get("id") or "pending"),
        "state": ReleaseState.RC_ACTIVE.value,
        "version": target_version,
        "previous_stable": latest_stable.lstrip("v"),
        "candidate": {
            "tag": next_rc_tag,
            "source_sha": target_sha,
            "approved_sha": "",
            "frozen": False,
        },
        "artifacts": {},
        "publication": {},
    }
    # Pre-validate Draft structure before creating any immutable git tag.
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

    if existing_rc_sha is None:
        github_api.run_git(["tag", "-a", next_rc_tag, target_sha, "-m", next_rc_tag])
        github_api.run_git(["push", "origin", f"refs/tags/{next_rc_tag}"])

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
    except Exception as exc:  # noqa: BLE001
        warn_msg = (
            f"RC `{next_rc_tag}` published successfully, but updating the "
            f"Release Tracking Issue failed: {exc}"
        )
        _write_step_summary(["### Tracking Issue Update WARNING", "", f"- {warn_msg}"])
        print(warn_msg, file=sys.stderr)
    return 0


def cmd_promote_stable(
    *,
    notes_in: Path = Path("/tmp/notes/release_notes.json"),
    dockerfile_path: Path = Path("docker/Dockerfile"),
) -> int:
    """Execute locked ``stable-promote`` with independent SHA & run checks."""
    if not os.environ.get("GH_TOKEN", "").strip():
        print("RELEASE_BOT_TOKEN is required for stable-promote", file=sys.stderr)
        return 1

    repo = os.environ["GITHUB_REPOSITORY"]
    actor = os.environ["ACTOR"]
    mode = os.environ["MODE"]
    role = github_api.check_actor_role(repo, actor)
    print(f"Actor {actor} role_name: {role}")
    if role not in {"admin", "maintain"}:
        print(
            f"Actor {actor} role_name {role!r} lacks admin/maintain permission",
            file=sys.stderr,
        )
        return 1

    pypi_gate = verify_pypi_repository_isolation(
        mode=mode, repository_url=PYPI_PROD_URL
    )
    if not pypi_gate.passed:
        print("\n".join(pypi_gate.blockers), file=sys.stderr)
        return 1

    tags = github_api.list_tags()
    releases = github_api.list_releases(repo)
    anchors = select_release_anchors(releases=releases, tags=tags)
    latest_stable = anchors.latest_stable

    cand_tag, approved_sha, target_rel, manifest, val = resolve_and_validate_promotion(
        repo=repo,
        mode=mode,
        candidate_rc_tag=os.environ.get("CANDIDATE_RC_TAG", ""),
        approved_sha=os.environ.get("APPROVED_SHA", ""),
        tags=tags,
        releases=releases,
        latest_stable=latest_stable,
        expected_release_id=os.environ.get("EXPECTED_RELEASE_ID", "").strip(),
    )
    if not val.valid:
        print("\n".join(val.errors), file=sys.stderr)
        return 1

    stable_tag = f"v{val.target_version}"
    rc_sha = github_api.tag_sha(cand_tag)
    existing_stable_sha = github_api.tag_sha(stable_tag)

    dockerfile_text = github_api.run_git(
        ["show", f"{approved_sha}:{dockerfile_path.as_posix()}"]
    )
    df_gate = inspect_dockerfile_pins(
        {dockerfile_path.as_posix(): dockerfile_text},
        is_stable=True,
        target_stage="image-release",
    )
    if not df_gate.passed:
        print(f"Dockerfile pin gate failed: {df_gate.blockers}", file=sys.stderr)
        return 1

    if mode == "resume_stable":
        preserved_notes = _extract_auto_notes((target_rel or {}).get("body"))
        notes_data = {
            "target_sha": approved_sha,
            "stable_notes": preserved_notes
            or f"## Release Notes (`{stable_tag}`)\nPreserved from release.",
        }
    else:
        notes_data = json.loads(notes_in.read_text(encoding="utf-8"))
        if notes_data.get("target_sha", "").lower() != approved_sha:
            print("Notes target_sha does not match approved_sha", file=sys.stderr)
            return 1

    prev_stable_ver = str(
        (manifest or {}).get("previous_stable") or latest_stable.lstrip("v")
    )
    saved_run_id = str((manifest or {}).get("publish_run_id") or "").strip()
    existing_pub = (manifest or {}).get("publication") or {}
    rel_id = str((target_rel or {}).get("id") or "")
    pub_manifest: dict[str, Any] = {
        "schema_version": 1,
        "release_id": rel_id or "pending",
        "publish_run_id": saved_run_id,
        "state": ReleaseState.STABLE_PUBLISHING.value,
        "version": val.target_version,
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

    def _is_valid_publish_run(run: dict[str, Any] | None, tag: str) -> bool:
        if not run:
            return False
        if run.get("event") != "release":
            return False
        if run.get("head_branch") != tag:
            return False
        if str(run.get("head_sha") or "").strip().lower() != approved_sha:
            return False
        path = str(run.get("path") or "").strip()
        if path != ".github/workflows/publish.yml":
            return False
        return True

    def _lookup_publish_run(tag: str) -> dict[str, Any] | None:
        if saved_run_id:
            return github_api.get_workflow_run_by_id(repo, saved_run_id)
        return github_api.get_latest_publish_run(repo, tag)

    # For resume_stable on an already-published release, run registry and
    # failed-job preflight BEFORE mutating STABLE_PARTIAL -> STABLE_PUBLISHING.
    resume_preflight_done = False
    min_attempt = 1
    already_published = bool(target_rel and not target_rel.get("draft"))
    if mode == "resume_stable" and already_published:
        pypi_pre = registry.probe_pypi_version(val.target_version)
        docker_pre, docker_pre_msg = registry.verify_docker_latest_parity(
            DOCKER_MAIN_REPO, stable_tag
        )
        if (
            pypi_pre.status == RegistryStatus.UNKNOWN
            or docker_pre == RegistryStatus.UNKNOWN
        ):
            _write_step_summary(
                _render_stable_status_summary(
                    stable_tag=stable_tag,
                    final_state=str(
                        (manifest or {}).get("state")
                        or ReleaseState.STABLE_PARTIAL.value
                    ),
                    stable_tag_ok=bool(existing_stable_sha),
                    gh_release_ok=True,
                    pypi_status=pypi_pre.status,
                    docker_status=docker_pre,
                    publish_ok=False,
                    note="Registry state UNKNOWN; leaving manifest unchanged.",
                )
            )
            return 1
        existing_run = _lookup_publish_run(stable_tag)
        if existing_run and not _is_valid_publish_run(existing_run, stable_tag):
            _write_step_summary(
                _render_stable_status_summary(
                    stable_tag=stable_tag,
                    final_state=str(
                        (manifest or {}).get("state")
                        or ReleaseState.STABLE_PARTIAL.value
                    ),
                    stable_tag_ok=bool(existing_stable_sha),
                    gh_release_ok=True,
                    pypi_status=pypi_pre.status,
                    docker_status=docker_pre,
                    publish_ok=False,
                    note=(
                        f"Refusing to reuse run {existing_run.get('id')}: "
                        "event/branch/head_sha/workflow path does not match "
                        f"publish.yml release run for {stable_tag} @ {approved_sha}."
                    ),
                )
            )
            return 1
        if existing_run and existing_run.get("id"):
            saved_run_id = str(existing_run["id"])
            pub_manifest["publish_run_id"] = saved_run_id
        if (
            existing_run
            and existing_run.get("status") == "completed"
            and existing_run.get("conclusion") != "success"
        ):
            present_or_unknown: list[str] = []
            for pkg in PYPI_RELEASE_PACKAGES:
                pkg_probe = (
                    pypi_pre
                    if pkg == "lmcache"
                    else registry.probe_pypi_version(val.target_version, package=pkg)
                )
                if pkg_probe.status in (RegistryStatus.PRESENT, RegistryStatus.UNKNOWN):
                    present_or_unknown.append(f"{pkg}={pkg_probe.status.value}")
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
                    f"{', '.join(present_or_unknown)}. "
                    f"Docker detail: {docker_pre_msg}"
                )
                if job_lines:
                    note_text += "\n\nFailed jobs:\n" + "\n".join(job_lines)
                _write_step_summary(
                    _render_stable_status_summary(
                        stable_tag=stable_tag,
                        final_state=str(
                            (manifest or {}).get("state")
                            or ReleaseState.STABLE_PARTIAL.value
                        ),
                        stable_tag_ok=bool(existing_stable_sha),
                        gh_release_ok=True,
                        pypi_status=pypi_pre.status,
                        docker_status=docker_pre,
                        publish_ok=False,
                        note=note_text,
                    )
                )
                return 1
            min_attempt = int(existing_run.get("run_attempt") or 1) + 1
            github_api.rerun_failed_jobs(repo, existing_run["id"])
        resume_preflight_done = True

    # Persist STABLE_PUBLISHING manifest BEFORE creating the immutable tag.
    if target_rel:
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
        github_api.patch_release(repo, rel_id, {"body": publishing_body})

    if existing_stable_sha is None:
        github_api.run_git(["tag", "-a", stable_tag, approved_sha, "-m", stable_tag])
        github_api.run_git(["push", "origin", f"refs/tags/{stable_tag}"])
    final_stable_sha = github_api.tag_sha(stable_tag) or ""
    if final_stable_sha != approved_sha or (rc_sha or "") != approved_sha:
        print(
            f"Tag SHA mismatch: stable={final_stable_sha} rc={rc_sha} "
            f"approved={approved_sha}",
            file=sys.stderr,
        )
        return 1

    pub_manifest["publication"]["stable_tag"] = True
    published_in_this_run = False
    if target_rel and target_rel.get("draft"):
        github_api.patch_release(
            repo,
            rel_id,
            {
                "tag_name": stable_tag,
                "name": stable_tag,
                "draft": False,
                "prerelease": False,
            },
        )
        published_in_this_run = True
    elif target_rel is None:
        orphan_body = merge_draft_dashboard(
            existing_body=None,
            target_version=val.target_version,
            auto_notes=notes_data["stable_notes"],
            auto_status=(
                f"## Release Status\n- **State:** "
                f"`{ReleaseState.STABLE_PUBLISHING.value}`"
            ),
            manifest_block=render_manifest(pub_manifest),
        )
        created = github_api.create_release(
            repo,
            {
                "tag_name": stable_tag,
                "target_commitish": approved_sha,
                "name": stable_tag,
                "body": orphan_body,
                "draft": False,
                "prerelease": False,
                "make_latest": "true",
            },
        )
        target_rel = created
        rel_id = str(created["id"])
        pub_manifest["release_id"] = rel_id
        published_in_this_run = True
    pub_manifest["publication"]["github_release"] = True

    poll_start = time.monotonic()
    publish_still_running = False
    missing_run_polls = 0
    run_obj: dict[str, Any] | None = None
    while True:
        run_obj = _lookup_publish_run(stable_tag)
        if run_obj and run_obj.get("id"):
            saved_run_id = str(run_obj["id"])
            pub_manifest["publish_run_id"] = saved_run_id
        if (
            run_obj
            and run_obj.get("status") == "completed"
            and int(run_obj.get("run_attempt") or 1) >= min_attempt
        ):
            break
        if run_obj is None:
            missing_run_polls += 1
            if (
                mode == "resume_stable"
                and (resume_preflight_done or not published_in_this_run)
                and missing_run_polls >= 2
            ):
                break
        if int(time.monotonic() - poll_start) >= STABLE_PUBLISH_WAIT_SEC:
            publish_still_running = True
            break
        time.sleep(30)

    actual_build_sha = str((run_obj or {}).get("head_sha") or "").strip().lower()
    sha_gate = verify_stable_sha_pin(
        approved_sha=approved_sha,
        rc_tag_sha=rc_sha or "",
        build_source_sha=actual_build_sha,
        stable_tag_sha=final_stable_sha,
    )
    publish_ok = bool(
        run_obj
        and run_obj.get("status") == "completed"
        and run_obj.get("conclusion") == "success"
        and run_obj.get("head_branch") == stable_tag
        and int(run_obj.get("run_attempt") or 1) >= min_attempt
        and sha_gate.passed
    )

    pypi_probe = registry.probe_pypi_version(val.target_version)
    docker_status, docker_msg = registry.verify_docker_latest_parity(
        DOCKER_MAIN_REPO, stable_tag
    )
    pub_manifest["publication"]["pypi"] = pypi_probe.status == RegistryStatus.PRESENT
    pub_manifest["publication"]["docker_latest"] = (
        docker_status == RegistryStatus.PRESENT
    )

    if publish_ok:
        final_state = verify_stable_completion(pub_manifest["publication"])
    elif publish_still_running:
        final_state = ReleaseState.STABLE_PUBLISHING.value
    else:
        final_state = ReleaseState.STABLE_PARTIAL.value
    pub_manifest["state"] = final_state

    note = ""
    if not sha_gate.passed:
        note = f"Build source SHA verification failed: {sha_gate.blockers}"
    elif not publish_ok and not publish_still_running:
        note = (
            f"publish.yml did not succeed (conclusion="
            f"{(run_obj or {}).get('conclusion')!r})."
        )
    elif docker_status != RegistryStatus.PRESENT:
        note = docker_msg

    # Re-read the latest release body right before final PATCH so manual edits
    # made by Maintainers during polling are preserved.
    if rel_id:
        fresh_rel = github_api.get_release_by_id(repo, rel_id)
        fresh_manifest = _safe_parse_manifest(fresh_rel.get("body"))
        if fresh_manifest and str(fresh_manifest.get("version")) != val.target_version:
            print(
                f"Release {rel_id} manifest drifted during publish wait; "
                "refusing to overwrite body",
                file=sys.stderr,
            )
            return 1
        final_body = merge_draft_dashboard(
            existing_body=fresh_rel.get("body"),
            target_version=val.target_version,
            auto_notes=notes_data["stable_notes"],
            auto_status=(
                f"## Release Status\n- **State:** `{final_state}`\n"
                f"- **Stable Tag:** `{stable_tag}` (`{final_stable_sha[:12]}`)\n"
                f"- **Build SHA:** `{actual_build_sha[:12] or 'missing'}`\n"
                f"- **publish.yml:** `{'success' if publish_ok else 'failed'}`\n"
                f"- **PyPI:** `{pypi_probe.status.value}`\n"
                f"- **Docker Latest:** `{docker_status.value}`"
            ),
            manifest_block=render_manifest(pub_manifest),
        )
        github_api.patch_release(repo, rel_id, {"body": final_body})

    _write_step_summary(
        _render_stable_status_summary(
            stable_tag=stable_tag,
            final_state=final_state,
            stable_tag_ok=True,
            gh_release_ok=True,
            pypi_status=pypi_probe.status,
            docker_status=docker_status,
            publish_ok=publish_ok,
            note=note,
        )
    )
    tracker_num = os.environ.get("TRACKER_ISSUE_NUMBER", "").strip()
    try:
        if not tracker_num:
            tracker_obj = resolve_active_tracker(
                repo, expected_version=val.target_version
            )
            if tracker_obj:
                tracker_num = str(tracker_obj.get("number") or "")
        if tracker_num:
            comment_body = (
                f"Stable release `{stable_tag}` (`{final_stable_sha[:12]}`) "
                f"finished with state **`{final_state}`**.\n"
                f"- PyPI: `{pypi_probe.status.value}`\n"
                f"- Docker `latest`: `{docker_status.value}`"
            )
            if note:
                comment_body += f"\n- Note: {note}"
            github_api.comment_release_tracker(
                repo,
                tracker_num,
                comment_body,
                close=(final_state == ReleaseState.STABLE_RELEASED.value),
            )
    except Exception as exc:  # noqa: BLE001
        warn_msg = (
            f"Release `{stable_tag}` reached `{final_state}`, but updating "
            f"Tracking Issue failed: {exc}"
        )
        _write_step_summary(["### Tracking Issue Update WARNING", "", f"- {warn_msg}"])
        print(warn_msg, file=sys.stderr)
    print(f"Release {stable_tag} at {final_stable_sha} state={final_state}")
    return 0 if final_state == ReleaseState.STABLE_RELEASED.value else 1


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
