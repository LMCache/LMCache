# SPDX-License-Identifier: Apache-2.0
"""Quality gates, wheel metadata/hash verification, and registry isolation."""

# Standard
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import argparse
import hashlib
import io
import json
import re
import sys
import zipfile

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
RC_VER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)rc([1-9]\d*)$")
STABLE_VER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
PIN_ARG_RE = re.compile(
    r"^\s*ARG\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?:\s*=\s*(?P<val>[^\s#]+))?",
    re.IGNORECASE,
)
FROM_RE = re.compile(
    r"^\s*FROM\s+(?:--platform=\S+\s+)?(?P<image>[^\s@]+)"
    r"(?P<digest>@\S+)?(?:\s+AS\s+(?P<alias>\S+))?",
    re.IGNORECASE,
)
TRACKED_PIN_ARGS = frozenset({"VLLM_VERSION", "TORCH_VERSION", "CUDA_VERSION"})
DEFAULT_REQUIRED_RC_CHECKS = (
    "Build main / Build artifacts (amd64)",
    "Run code quality checks / Check code quality",
)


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


def _expand_base_image(
    raw_val: str, global_args: dict[str, str | None]
) -> tuple[str, list[str]]:
    """Expand ``$VAR`` / ``${VAR}`` references using global Dockerfile ARGs.

    Args:
        raw_val: Raw ``FROM`` image string containing variable references.
        global_args: Mapping of uppercase global ``ARG`` names to values.

    Returns:
        Tuple of ``(expanded_string, missing_var_names)``.
    """
    missing: list[str] = []

    def _sub(match: re.Match[str]) -> str:
        key = match.group(1).upper()
        val = global_args.get(key)
        if not val:
            missing.append(key)
            return ""
        return val

    resolved = raw_val
    for _ in range(5):
        prev = resolved
        resolved = re.sub(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", _sub, resolved)
        if resolved == prev:
            break
    return resolved, missing


def _has_unpinned_tag(image_ref: str, *, digest: str) -> bool:
    """Return True if a Docker image reference lacks a pinned version tag.

    Args:
        image_ref: Image reference without any trailing ``@sha256:...`` digest.
        digest: Optional pinned digest suffix extracted from ``FROM``.

    Returns:
        True when the reference has no explicit pinned tag or digest.
    """
    if ":" not in image_ref:
        return not digest
    _, tag_part = image_ref.rsplit(":", 1)
    if "/" in tag_part:
        # Colon belonged to a registry port (e.g. localhost:5000/lmcache).
        return not digest
    if not tag_part:
        return True
    return "nightly" in tag_part or "latest" in tag_part


def _select_target_stages(
    stages: list[dict[str, Any]],
    stage_by_alias: dict[str, dict[str, Any]],
    target_stage: str | None,
) -> list[dict[str, Any]]:
    """Return the ancestor stage chain for ``target_stage``, or all stages.

    Args:
        stages: Ordered stage dictionaries parsed from a Dockerfile.
        stage_by_alias: Mapping of lowercase stage alias to stage dictionary.
        target_stage: Desired release stage name, or None to inspect all stages.

    Returns:
        Ordered list of stages contributing to ``target_stage``.
    """
    if not target_stage or target_stage.lower() not in stage_by_alias:
        return stages
    selected: list[dict[str, Any]] = []
    seen: set[int] = set()
    cur: dict[str, Any] | None = stage_by_alias[target_stage.lower()]
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        selected.append(cur)
        base_alias = str(cur["base"]).lower()
        cur = stage_by_alias.get(base_alias)
    selected.reverse()
    return selected


@dataclass(frozen=True)
class GateResult:
    """Result returned by RC, Stable, Dockerfile, Docker manifest, or PyPI gates."""

    verdict: str
    passed: bool
    blockers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WheelVerificationResult:
    """Byte-level hash and wheel METADATA Name/Version verification output."""

    filename: str
    size_bytes: int
    sha256: str
    metadata_name: str | None
    metadata_version: str | None
    expected_name: str
    expected_version: str
    passed: bool
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ArtifactReconcileAction:
    """Per-artifact decision returned by partial-publish reconciliation."""

    filename: str
    action: str
    reason: str


@dataclass(frozen=True)
class PartialPublishReconciliation:
    """Typed result summarizing SKIP, RETRY, and HARD_FAIL artifact checks."""

    hard_fail: bool
    actions: list[ArtifactReconcileAction] = field(default_factory=list)


def normalize_package_name(name: str) -> str:
    """Normalize a Python distribution name according to PEP 503.

    Args:
        name: Raw package distribution name.

    Returns:
        Canonicalized lowercase hyphen-separated distribution name.
    """
    return re.sub(r"[-_.]+", "-", name).strip().lower()


def evaluate_rc_gate(
    *,
    ci_results: dict[str, Any],
    required_checks: list[str],
    optional_checks: list[str] | None = None,
    expected_sha: str | None = None,
    wait_elapsed_sec: int = 0,
    wait_timeout_sec: int = 900,
) -> GateResult:
    """Evaluate Minimum RC Gate with bounded PENDING wait and SHA matching.

    Args:
        ci_results: Mapping of check name to status string or ``{"status", "sha"}``.
        required_checks: Checks that must reach ``success`` before RC cut.
        optional_checks: Checks that emit warnings rather than blocking RC cuts.
        expected_sha: Commit SHA required on check entries when provided.
        wait_elapsed_sec: Seconds elapsed while waiting for pending checks.
        wait_timeout_sec: Maximum seconds to wait before blocking on timeout.

    Returns:
        A ``GateResult`` with verdict ``PASS``, ``WAIT``, or ``BLOCK``.
    """
    blockers: list[str] = []
    warnings: list[str] = []
    pending_required: list[str] = []
    per_check: dict[str, str] = {}
    exp_sha_norm = expected_sha.strip().lower() if expected_sha else None

    if not required_checks or not any(str(c).strip() for c in required_checks):
        return GateResult(
            verdict="BLOCK",
            passed=False,
            blockers=["Required RC check list is empty; refusing to pass gate"],
            warnings=warnings,
            details={"checks": per_check},
        )

    def _check_status(name: str) -> str:
        entry = ci_results.get(name)
        if entry is None:
            return "missing"
        if isinstance(entry, dict):
            sha = str(entry.get("sha", "")).strip().lower()
            if exp_sha_norm and sha != exp_sha_norm:
                return "missing"
            return str(entry.get("status", "missing")).strip().lower()
        return str(entry).strip().lower()

    for check in required_checks:
        status = _check_status(check)
        if status == "success":
            per_check[check] = "PASS"
        elif status in {"pending", "in_progress", "queued"}:
            if wait_elapsed_sec >= wait_timeout_sec:
                per_check[check] = "TIMEOUT_BLOCK"
                blockers.append(
                    f"Required RC check {check!r} still pending after "
                    f"{wait_elapsed_sec}s (timeout {wait_timeout_sec}s)"
                )
            else:
                per_check[check] = "WAIT"
                pending_required.append(check)
        else:
            per_check[check] = "BLOCK"
            blockers.append(f"Required RC check {check!r} has status {status!r}")

    for check in optional_checks or []:
        status = _check_status(check)
        if status == "success":
            per_check[check] = "PASS"
        else:
            per_check[check] = "WARNING"
            warnings.append(f"Optional RC check {check!r} is {status!r}")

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
    """Enforce exact 4-way SHA parity before publishing stable artifacts.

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


def inspect_dockerfile_pins(
    dockerfiles_map: dict[str, str],
    *,
    is_stable: bool,
    target_stage: str | None = "image-release",
) -> GateResult:
    """Check Dockerfile stages for unpinned nightly/latest base images or ARGs.

    Resolves global ``ARG`` defaults inherited by stage re-declarations and
    follows ``FROM <stage> AS <alias>`` chains so dev-only stages (such as
    ``image-build``) do not trigger false positives when ``target_stage`` is
    present.

    Args:
        dockerfiles_map: Mapping of relative Dockerfile path to file contents.
        is_stable: Whether strict stable fail-closed enforcement applies.
        target_stage: Release stage name to trace when present in a Dockerfile.

    Returns:
        ``GateResult`` reporting ``PASS``, ``WARN`` (RC), or ``BLOCK`` (stable).
    """
    if not dockerfiles_map:
        return GateResult(
            verdict="BLOCK",
            passed=False,
            blockers=["No Dockerfiles found in release tree"],
        )

    culprits: list[str] = []
    checked_args = 0
    for rel_path, raw in sorted(dockerfiles_map.items()):
        content = re.sub(r"\\\r?\n", " ", raw)
        global_args: dict[str, str | None] = {}
        stages: list[dict[str, Any]] = []
        stage_by_alias: dict[str, dict[str, Any]] = {}
        current_stage: dict[str, Any] | None = None

        for line in content.splitlines():
            from_match = FROM_RE.match(line)
            if from_match:
                base_img = from_match.group("image").strip()
                alias = from_match.group("alias")
                current_stage = {
                    "base": base_img,
                    "digest": (from_match.group("digest") or "").strip(),
                    "alias": alias,
                    "args": {},
                }
                stages.append(current_stage)
                if alias:
                    stage_by_alias[alias.lower()] = current_stage
                continue

            arg_match = PIN_ARG_RE.match(line)
            if arg_match:
                arg_name = arg_match.group("name").upper()
                raw_val = arg_match.group("val")
                clean_val = raw_val.strip("\"'") if raw_val else None
                if current_stage is None:
                    global_args[arg_name] = clean_val
                else:
                    resolved = (
                        clean_val
                        if clean_val is not None
                        else global_args.get(arg_name)
                    )
                    current_stage["args"][arg_name] = resolved

        inspected = _select_target_stages(stages, stage_by_alias, target_stage)
        for stage in inspected:
            for arg_name, arg_val in stage["args"].items():
                if arg_name not in TRACKED_PIN_ARGS:
                    continue
                checked_args += 1
                if arg_val is None:
                    culprits.append(f"{rel_path} (ARG {arg_name}=<unset>)")
                elif "nightly" in arg_val.lower() or "latest" in arg_val.lower():
                    culprits.append(f"{rel_path} (ARG {arg_name}={arg_val})")

            base_img = str(stage["base"])
            base_lower = base_img.lower()
            digest = str(stage.get("digest") or "")
            if base_lower == "scratch" or base_lower in stage_by_alias:
                continue
            if "$" in base_img:
                resolved, missing_vars = _expand_base_image(base_img, global_args)
                resolved_lower = resolved.strip().lower()
                if missing_vars or not resolved_lower:
                    culprits.append(f"{rel_path} (FROM {base_img}=<unset>)")
                elif _has_unpinned_tag(resolved_lower, digest=digest):
                    culprits.append(f"{rel_path} (FROM {resolved_lower})")
                continue
            if _has_unpinned_tag(base_lower, digest=digest):
                culprits.append(f"{rel_path} (FROM {base_lower})")

    if checked_args == 0:
        msg = "Checked 0 pinned ARG version declarations across Dockerfiles"
        if is_stable:
            return GateResult(verdict="BLOCK", passed=False, blockers=[msg])
        return GateResult(verdict="WARN", passed=True, warnings=[msg])

    if culprits:
        msg = f"Unpinned or nightly/latest references: {'; '.join(culprits)}"
        if is_stable:
            return GateResult(verdict="BLOCK", passed=False, blockers=[msg])
        return GateResult(verdict="WARN", passed=True, warnings=[msg])

    return GateResult(
        verdict="PASS",
        passed=True,
        details={"checked_args": checked_args},
    )


def verify_wheel_bytes(
    *,
    filename: str,
    wheel_bytes: bytes,
    expected_name: str,
    expected_version: str,
    is_stable: bool,
) -> WheelVerificationResult:
    """Verify wheel byte digest and ``*.dist-info/METADATA`` Name/Version policy.

    Args:
        filename: Wheel archive filename.
        wheel_bytes: Raw bytes of the wheel archive.
        expected_name: Expected PEP 503 distribution name.
        expected_version: Expected PEP 440 version string.
        is_stable: True for stable releases (forbids ``rc``), False for RC jobs.

    Returns:
        ``WheelVerificationResult`` containing computed SHA-256 and errors.
    """
    sha256 = hashlib.sha256(wheel_bytes).hexdigest()
    meta_name: str | None = None
    meta_ver: str | None = None
    errors: list[str] = []

    try:
        with zipfile.ZipFile(io.BytesIO(wheel_bytes)) as zf:
            meta_files = [n for n in zf.namelist() if n.endswith(".dist-info/METADATA")]
            if not meta_files:
                errors.append(f"{filename} missing *.dist-info/METADATA")
            else:
                meta_text = zf.read(meta_files[0]).decode("utf-8", errors="replace")
                for line in meta_text.splitlines():
                    if line.startswith("Name: ") and meta_name is None:
                        meta_name = line.split(": ", 1)[1].strip()
                    elif line.startswith("Version: ") and meta_ver is None:
                        meta_ver = line.split(": ", 1)[1].strip()
    except zipfile.BadZipFile as exc:
        errors.append(f"{filename} is not a valid wheel zip: {exc}")

    if not meta_name:
        errors.append("Missing Name in wheel METADATA")
    elif normalize_package_name(meta_name) != normalize_package_name(expected_name):
        errors.append(
            f"Package name mismatch: METADATA Name={meta_name!r}, "
            f"expected {expected_name!r}"
        )

    if not meta_ver:
        errors.append("Missing Version in wheel METADATA")
    else:
        if ".dev" in meta_ver or "+" in meta_ver:
            errors.append(
                f"Release wheel version {meta_ver!r} contains forbidden .dev or +local"
            )
        if is_stable and not STABLE_VER_RE.fullmatch(meta_ver):
            errors.append(f"Stable publish forbids non-stable version {meta_ver!r}")
        if not is_stable and not RC_VER_RE.fullmatch(meta_ver):
            errors.append(f"RC publish requires X.Y.ZrcN version, got {meta_ver!r}")
        if meta_ver != expected_version:
            errors.append(
                f"Version mismatch: METADATA Version={meta_ver!r}, "
                f"expected {expected_version!r}"
            )

    return WheelVerificationResult(
        filename=filename,
        size_bytes=len(wheel_bytes),
        sha256=sha256,
        metadata_name=meta_name,
        metadata_version=meta_ver,
        expected_name=expected_name,
        expected_version=expected_version,
        passed=len(errors) == 0,
        errors=errors,
    )


def verify_wheel_metadata(
    wheel_path: Path,
    *,
    expected_name: str,
    expected_version: str,
    is_stable: bool,
) -> WheelVerificationResult:
    """Read wheel bytes from disk and validate hash and METADATA equality.

    Args:
        wheel_path: Path to the ``.whl`` file on disk.
        expected_name: Expected PEP 503 distribution name.
        expected_version: Expected PEP 440 version string.
        is_stable: True for stable releases, False for RC jobs.

    Returns:
        ``WheelVerificationResult`` for the inspected wheel archive.

    Raises:
        OSError: If ``wheel_path`` cannot be read.
    """
    data = wheel_path.read_bytes()
    return verify_wheel_bytes(
        filename=wheel_path.name,
        wheel_bytes=data,
        expected_name=expected_name,
        expected_version=expected_version,
        is_stable=is_stable,
    )


def reconcile_partial_publish(
    expected_artifacts: list[dict[str, str]],
    registry_artifacts: dict[str, dict[str, str]],
) -> PartialPublishReconciliation:
    """Classify each artifact as SKIP, RETRY, or HARD_FAIL using SHA-256.

    Args:
        expected_artifacts: List of dicts with ``filename``, ``sha256``, ``version``.
        registry_artifacts: Live registry mapping ``filename -> {sha256, version}``.

    Returns:
        ``PartialPublishReconciliation`` with ``hard_fail`` and typed actions.

    Raises:
        KeyError: If an entry in ``expected_artifacts`` lacks required keys.
    """
    actions: list[ArtifactReconcileAction] = []
    has_hard_fail = False
    for art in expected_artifacts:
        fn = art["filename"]
        exp_sha = art["sha256"].lower()
        exp_ver = art["version"]
        remote = registry_artifacts.get(fn)
        if remote is None:
            actions.append(
                ArtifactReconcileAction(
                    filename=fn,
                    action="RETRY",
                    reason="Missing from target registry",
                )
            )
            continue
        rem_sha = str(remote.get("sha256", "")).lower()
        rem_ver = str(remote.get("version", ""))
        if rem_ver != exp_ver or rem_sha != exp_sha:
            has_hard_fail = True
            actions.append(
                ArtifactReconcileAction(
                    filename=fn,
                    action="HARD_FAIL",
                    reason=(
                        f"Registry mismatch for {fn}: remote=(ver={rem_ver}, "
                        f"sha256={rem_sha[:12]}), expected=(ver={exp_ver}, "
                        f"sha256={exp_sha[:12]})"
                    ),
                )
            )
        else:
            actions.append(
                ArtifactReconcileAction(
                    filename=fn,
                    action="SKIP",
                    reason="SHA256 and version match remote registry",
                )
            )
    return PartialPublishReconciliation(hard_fail=has_hard_fail, actions=actions)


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


def verify_pypi_repository_isolation(mode: str, repository_url: str) -> GateResult:
    """Prevent dry_run/dev traffic from hitting production PyPI and vice versa.

    Validates HTTPS scheme and exact hostname via ``urllib.parse.urlparse`` so
    substring spoofing (e.g. ``pypi.org.evil.com``) is rejected.

    Args:
        mode: Publish mode (``dry_run``, ``dev``, ``rc``, ``promote_stable``,
            or ``resume_stable``).
        repository_url: Target PyPI upload endpoint URL.

    Returns:
        ``GateResult`` indicating whether the endpoint is allowed for ``mode``.
    """
    norm_mode = mode.strip().lower()
    raw_url = repository_url.strip()
    parsed = urlparse(raw_url)
    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()

    if scheme != "https" or not hostname:
        return GateResult(
            verdict="BLOCK",
            passed=False,
            blockers=[
                f"PyPI repository URL must use https with a valid host: {raw_url!r}"
            ],
        )

    is_test_pypi = hostname == "test.pypi.org"
    is_prod_pypi = hostname in {"upload.pypi.org", "pypi.org"}

    if norm_mode in {"dry_run", "dev"}:
        if not is_test_pypi:
            return GateResult(
                verdict="BLOCK",
                passed=False,
                blockers=[
                    f"Mode {mode!r} is restricted to test.pypi.org, got {raw_url!r}"
                ],
            )
        return GateResult(verdict="PASS", passed=True, details={"target": raw_url})

    if norm_mode in {"rc", "stable", "promote_stable", "resume_stable"}:
        if not is_prod_pypi:
            return GateResult(
                verdict="BLOCK",
                passed=False,
                blockers=[
                    f"Release mode {mode!r} must target production PyPI, "
                    f"got {raw_url!r}"
                ],
            )
        return GateResult(verdict="PASS", passed=True, details={"target": raw_url})

    return GateResult(
        verdict="BLOCK",
        passed=False,
        blockers=[f"Unknown publish mode {mode!r}"],
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for release gate subcommands.

    Args:
        argv: Optional argument list overriding ``sys.argv[1:]``.

    Returns:
        Zero on pass, non-zero on gate failure.

    Raises:
        OSError: If a JSON input or wheel file cannot be read.
        json.JSONDecodeError: If a JSON input file is malformed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rc = sub.add_parser("rc-gate", help="Evaluate Minimum RC Gate.")
    p_rc.add_argument("--input", type=Path, required=True)

    p_whl = sub.add_parser("verify-wheels", help="Verify wheel METADATA & SHA256.")
    p_whl.add_argument("--wheel", type=Path, required=True)
    p_whl.add_argument("--expected-name", required=True)
    p_whl.add_argument("--expected-version", required=True)
    p_whl.add_argument("--stable", action="store_true")

    p_rec = sub.add_parser("reconcile-hashes", help="Compare artifact hashes.")
    p_rec.add_argument("--input", type=Path, required=True)

    p_doc = sub.add_parser("verify-docker-manifest", help="Check multi-arch index.")
    p_doc.add_argument("--input", type=Path, required=True)

    p_pypi = sub.add_parser("verify-pypi-target", help="Check TestPyPI isolation.")
    p_pypi.add_argument("--mode", required=True)
    p_pypi.add_argument("--repository-url", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "rc-gate":
        res = evaluate_rc_gate(**json.loads(args.input.read_text(encoding="utf-8")))
        print(json.dumps(asdict(res), indent=2))
        return 0 if res.passed else 1

    if args.cmd == "verify-wheels":
        w_res = verify_wheel_metadata(
            args.wheel,
            expected_name=args.expected_name,
            expected_version=args.expected_version,
            is_stable=args.stable,
        )
        print(json.dumps(asdict(w_res), indent=2))
        return 0 if w_res.passed else 1

    if args.cmd == "reconcile-hashes":
        data = json.loads(args.input.read_text(encoding="utf-8"))
        out = reconcile_partial_publish(
            data["expected_artifacts"], data["registry_artifacts"]
        )
        print(json.dumps(asdict(out), indent=2))
        return 1 if out.hard_fail else 0

    if args.cmd == "verify-docker-manifest":
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        d_res = verify_docker_manifest(payload)
        print(json.dumps(asdict(d_res), indent=2))
        return 0 if d_res.passed else 1

    p_res = verify_pypi_repository_isolation(args.mode, args.repository_url)
    print(json.dumps(asdict(p_res), indent=2))
    return 0 if p_res.passed else 1


if __name__ == "__main__":
    sys.exit(main())
