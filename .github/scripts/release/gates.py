# SPDX-License-Identifier: Apache-2.0
"""Quality gates for RC checks, stable SHA parity, and Docker manifests."""

# Standard
from dataclasses import dataclass, field
from typing import Any
import json
import re

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
DEFAULT_RC_WAIT_TIMEOUT_SEC = 9000
DEFAULT_REQUIRED_RC_CHECKS = (
    "Build main / Build artifacts (amd64)",
    "Run code quality checks / Check code quality",
)
REQUIRED_RC_PARENT_JOBS = {
    "Build main / Build artifacts (amd64)": "Build main",
    "Run code quality checks / Check code quality": "Run code quality checks",
}


def parse_required_rc_checks(raw: str | None) -> list[str]:
    """Parse ``RC_REQUIRED_CHECKS`` variable into a non-empty list of checks.

    Uses ``DEFAULT_REQUIRED_RC_CHECKS`` only when ``raw`` is ``None`` or unset
    empty whitespace. Explicit empty lists (e.g. ``"[]"``, ``","``) or invalid
    schemas raise ``ValueError`` so an empty override cannot disable the gate.

    Args:
        raw: Raw environment variable value, or None if unset.

    Returns:
        Non-empty list of required check names.

    Raises:
        ValueError: If an explicit value is empty, malformed JSON, or invalid.
    """
    if raw is None:
        return list(DEFAULT_REQUIRED_RC_CHECKS)
    stripped = raw.strip()
    if not stripped:
        return list(DEFAULT_REQUIRED_RC_CHECKS)
    if stripped.startswith("["):
        parsed = json.loads(stripped)
        if not isinstance(parsed, list):
            raise ValueError("RC_REQUIRED_CHECKS JSON must be a list of strings")
        checks = [str(item).strip() for item in parsed if str(item).strip()]
        if not checks:
            raise ValueError("RC_REQUIRED_CHECKS cannot be an empty list")
        return checks
    checks = [item.strip() for item in stripped.split(",") if item.strip()]
    if not checks:
        raise ValueError("RC_REQUIRED_CHECKS cannot be empty")
    return checks


@dataclass(frozen=True)
class GateResult:
    """Result returned by RC, stable SHA parity, or Docker manifest gates."""

    verdict: str
    passed: bool
    blockers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


def _extract_check_status(
    ci_results: dict[str, Any],
    name: str,
    expected_sha: str | None,
) -> str:
    """Extract normalized status for ``name``, returning ``missing`` on SHA mismatch.

    Args:
        ci_results: Mapping of check name to status string or ``{"status", "sha"}``.
        name: Required check name.
        expected_sha: Lowercase expected commit SHA, or None.

    Returns:
        Lowercase status string (or ``"missing"`` when absent or SHA-mismatched).
    """
    entry = ci_results.get(name)
    if entry is None:
        return "missing"
    if isinstance(entry, dict):
        sha = str(entry.get("sha", "")).strip().lower()
        if expected_sha and sha != expected_sha:
            return "missing"
        return str(entry.get("status", "missing")).strip().lower()
    return str(entry).strip().lower()


def _check_same_suite(parent_entry: Any, detect_entry: Any) -> bool:
    """Return True when two check entries share a suite/run ID or carry neither."""
    parent_dict = parent_entry if isinstance(parent_entry, dict) else {}
    detect_dict = detect_entry if isinstance(detect_entry, dict) else {}
    parent_run = str(parent_dict.get("run_id") or "").strip()
    detect_run = str(detect_dict.get("run_id") or "").strip()
    if parent_run or detect_run:
        return bool(parent_run and detect_run and parent_run == detect_run)
    parent_suite = str(parent_dict.get("check_suite_id") or "").strip()
    detect_suite = str(detect_dict.get("check_suite_id") or "").strip()
    if parent_suite or detect_suite:
        return bool(parent_suite and detect_suite and parent_suite == detect_suite)
    return True


def evaluate_rc_gate(
    *,
    ci_results: dict[str, Any],
    required_checks: list[str],
    expected_sha: str | None = None,
    wait_elapsed_sec: int = 0,
    wait_timeout_sec: int = DEFAULT_RC_WAIT_TIMEOUT_SEC,
    parent_jobs: dict[str, str] | None = None,
    detect_changes_check: str = "Detect changes",
    require_success: bool = False,
) -> GateResult:
    """Evaluate Minimum RC Gate with bounded PENDING/missing wait and skipped handling.

    Missing required checks are treated as pending so a healthy ``dev`` commit
    immediately after merge waits for CI registration rather than blocking.
    Skipped required checks (for example path-filtered docs-only commits) pass
    with a warning so RC cuts are not permanently blocked. When a reusable
    workflow child check is missing, it is treated as ``SKIPPED`` only if both
    its mapped parent job check is ``skipped`` and ``detect_changes_check`` is
    ``success`` on the same SHA. RC selection and publication use
    ``require_success`` to reject skipped checks and require pinned evidence.

    Args:
        ci_results: Mapping of check name to status string or ``{"status", "sha"}``.
        required_checks: Checks that must succeed (or be skipped) before RC cut.
        expected_sha: Commit SHA required on check entries when provided.
        wait_elapsed_sec: Seconds elapsed while waiting for pending/missing checks.
        wait_timeout_sec: Maximum seconds to wait before blocking on timeout.
        parent_jobs: Optional mapping from child check name to parent reusable
            workflow job check name. Defaults to ``REQUIRED_RC_PARENT_JOBS``.
        detect_changes_check: Check name that must be ``success`` before a
            skipped parent job justifies a missing child check.
        require_success: Require a real success on the expected SHA; skipped
            checks cannot qualify the source commit for a release.

    Returns:
        A ``GateResult`` with verdict ``PASS``, ``WAIT``, or ``BLOCK``.
    """
    blockers: list[str] = []
    warnings: list[str] = []
    pending_required: list[str] = []
    per_check: dict[str, str] = {}
    exp_sha_norm = expected_sha.strip().lower() if expected_sha else None
    effective_parent_jobs = (
        REQUIRED_RC_PARENT_JOBS if parent_jobs is None else parent_jobs
    )
    detect_status = _extract_check_status(
        ci_results, detect_changes_check, exp_sha_norm
    )

    if not required_checks or not any(str(c).strip() for c in required_checks):
        return GateResult(
            verdict="BLOCK",
            passed=False,
            blockers=["Required RC check list is empty; refusing to pass gate"],
            warnings=warnings,
            details={"checks": per_check},
        )

    for check in required_checks:
        status = _extract_check_status(ci_results, check, exp_sha_norm)
        if require_success and not isinstance(ci_results.get(check), dict):
            status = "missing"
        if not require_success and status == "missing":
            parent_name = effective_parent_jobs.get(check)
            parent_status = (
                _extract_check_status(ci_results, parent_name, exp_sha_norm)
                if parent_name
                else "missing"
            )
            if (
                parent_status == "skipped"
                and detect_status == "success"
                and parent_name
                and _check_same_suite(
                    ci_results.get(parent_name), ci_results.get(detect_changes_check)
                )
            ):
                per_check[check] = "SKIPPED"
                warnings.append(
                    f"Required RC check {check!r} was not created because parent "
                    f"job {parent_name!r} was skipped after "
                    f"{detect_changes_check!r} succeeded"
                )
                continue
        if status == "success":
            per_check[check] = "PASS"
        elif status == "skipped" and not require_success:
            per_check[check] = "SKIPPED"
            warnings.append(f"Required RC check {check!r} was skipped on this commit")
        elif status in {"missing", "pending", "in_progress", "queued"}:
            if wait_elapsed_sec >= wait_timeout_sec:
                per_check[check] = "TIMEOUT_BLOCK"
                blockers.append(
                    f"Required RC check {check!r} still {status} after "
                    f"{wait_elapsed_sec}s (timeout {wait_timeout_sec}s)"
                )
            else:
                per_check[check] = "WAIT"
                pending_required.append(check)
        else:
            per_check[check] = "BLOCK"
            blockers.append(f"Required RC check {check!r} has status {status!r}")

    if blockers:
        verdict = "BLOCK"
        passed = False
    elif pending_required:
        verdict = "WAIT"
        passed = False
    else:
        verdict = "PASS"
        passed = True

    return GateResult(
        verdict=verdict,
        passed=passed,
        blockers=blockers,
        warnings=warnings,
        details={"checks": per_check, "pending_required": pending_required},
    )


def verify_stable_sha_pin(
    *,
    approved_sha: str,
    rc_tag_sha: str,
    build_source_sha: str,
    stable_tag_sha: str,
) -> GateResult:
    """Enforce exact 4-way SHA parity before marking a stable release complete.

    Args:
        approved_sha: SHA explicitly approved by the release maintainer.
        rc_tag_sha: Commit SHA resolved from the candidate RC tag.
        build_source_sha: Commit SHA used to build stable artifacts.
        stable_tag_sha: Commit SHA resolved from the immutable stable tag.

    Returns:
        ``GateResult`` passing only when all four are valid identical 40-char SHAs.
    """
    shas = {
        "approved_sha": approved_sha.strip().lower(),
        "rc_tag_sha": rc_tag_sha.strip().lower(),
        "build_source_sha": build_source_sha.strip().lower(),
        "stable_tag_sha": stable_tag_sha.strip().lower(),
    }
    blockers: list[str] = []
    for label, val in shas.items():
        if not HEX40_RE.fullmatch(val):
            blockers.append(f"{label} is not a valid 40-char SHA: {val!r}")
    unique = set(shas.values())
    if len(unique) != 1:
        blockers.append(f"4-way SHA mismatch: {shas}")
    return GateResult(
        verdict="PASS" if not blockers else "BLOCK",
        passed=not blockers,
        blockers=blockers,
        details=shas,
    )


def verify_docker_manifest(
    manifest_payload: dict[str, Any],
    *,
    required_platforms: tuple[str, ...] = ("linux/amd64", "linux/arm64"),
) -> GateResult:
    """Validate that a Docker manifest list or OCI index covers all platforms.

    Args:
        manifest_payload: Parsed OCI index / Docker manifest list JSON object.
        required_platforms: Required ``os/architecture`` strings.

    Returns:
        ``GateResult`` passing when all required platforms have sha256 digests.
    """
    manifests = manifest_payload.get("manifests", [])
    found: dict[str, str] = {}
    for item in manifests:
        plat = item.get("platform", {})
        os_name = str(plat.get("os", "")).strip()
        arch = str(plat.get("architecture", "")).strip()
        digest = str(item.get("digest", "")).strip()
        if not os_name or not arch or arch == "unknown":
            continue
        if digest.startswith("sha256:") and len(digest) > 15:
            found[f"{os_name}/{arch}"] = digest

    missing = [p for p in required_platforms if p not in found]
    blockers = (
        [f"Missing required Docker manifest platforms: {missing}"] if missing else []
    )
    return GateResult(
        verdict="PASS" if not blockers else "BLOCK",
        passed=not blockers,
        blockers=blockers,
        details={"platforms": found},
    )
