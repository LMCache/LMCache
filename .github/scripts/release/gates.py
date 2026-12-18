# SPDX-License-Identifier: Apache-2.0
"""Quality gates, wheel metadata/hash verification, and registry isolation."""

# Standard
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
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
    r"^\s*ARG\s+(VLLM_VERSION|TORCH_VERSION|CUDA_VERSION)(?:\s*=\s*([^\s\n]+))?",
    re.MULTILINE | re.IGNORECASE,
)
FROM_RE = re.compile(
    r"^\s*FROM\s+(?:--platform=\S+\s+)?([^\s@]+)",
    re.MULTILINE | re.IGNORECASE,
)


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


def normalize_package_name(name: str) -> str:
    """Normalize a Python distribution name according to PEP 503."""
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
    """Evaluate Minimum RC Gate with explicit PENDING timeout and SHA matching."""
    blockers: list[str] = []
    warnings: list[str] = []
    pending_required: list[str] = []
    per_check: dict[str, str] = {}
    exp_sha_norm = expected_sha.strip().lower() if expected_sha else None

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
    """Enforce exact 4-way SHA parity before publishing stable artifacts."""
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
) -> GateResult:
    """Check Dockerfiles for unpinned nightly/latest base images or build ARGs."""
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
        for match in PIN_ARG_RE.finditer(content):
            checked_args += 1
            arg_name = match.group(1).upper()
            raw_val = match.group(2)
            if not raw_val:
                culprits.append(f"{rel_path} (ARG {arg_name}=<unset>)")
                continue
            val = raw_val.strip("\"'").lower()
            if "nightly" in val or "latest" in val:
                culprits.append(f"{rel_path} (ARG {arg_name}={val})")
        for match in FROM_RE.finditer(content):
            base_img = match.group(1).lower()
            if base_img == "scratch" or base_img.startswith("$"):
                continue
            if base_img.endswith((":nightly", ":latest")) or ":" not in base_img:
                culprits.append(f"{rel_path} (FROM {base_img})")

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
    """Verify wheel byte digest and *.dist-info/METADATA Name/Version policy."""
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
    """Read wheel bytes from disk and validate hash + METADATA equality."""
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
) -> dict[str, Any]:
    """Classify each artifact as SKIP, RETRY, or HARD_FAIL using SHA256."""
    actions: list[dict[str, str]] = []
    has_hard_fail = False
    for art in expected_artifacts:
        fn = art["filename"]
        exp_sha = art["sha256"].lower()
        exp_ver = art["version"]
        remote = registry_artifacts.get(fn)
        if remote is None:
            actions.append(
                {
                    "filename": fn,
                    "action": "RETRY",
                    "reason": "Missing from target registry",
                }
            )
            continue
        rem_sha = str(remote.get("sha256", "")).lower()
        rem_ver = str(remote.get("version", ""))
        if rem_ver != exp_ver or rem_sha != exp_sha:
            has_hard_fail = True
            actions.append(
                {
                    "filename": fn,
                    "action": "HARD_FAIL",
                    "reason": (
                        f"Registry mismatch for {fn}: remote=(ver={rem_ver}, "
                        f"sha256={rem_sha[:12]}), expected=(ver={exp_ver}, "
                        f"sha256={exp_sha[:12]})"
                    ),
                }
            )
        else:
            actions.append(
                {
                    "filename": fn,
                    "action": "SKIP",
                    "reason": "SHA256 and version match remote registry",
                }
            )
    return {"hard_fail": has_hard_fail, "actions": actions}


def verify_docker_manifest(
    manifest_payload: dict[str, Any],
    *,
    required_platforms: tuple[str, ...] = ("linux/amd64", "linux/arm64"),
) -> GateResult:
    """Validate that a Docker manifest list / OCI index contains all platforms."""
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
    """Prevent dry_run/dev traffic from hitting production PyPI and vice versa."""
    norm_mode = mode.strip().lower()
    url = repository_url.strip().lower()
    is_test_pypi = "test.pypi.org" in url
    is_prod_pypi = ("pypi.org" in url) and not is_test_pypi

    if norm_mode in {"dry_run", "dev"}:
        if is_prod_pypi:
            return GateResult(
                verdict="BLOCK",
                passed=False,
                blockers=[
                    f"Mode {mode!r} is forbidden from targeting production PyPI ({url})"
                ],
            )
        return GateResult(verdict="PASS", passed=True, details={"target": url})

    if norm_mode in {"rc", "stable", "promote_stable", "resume_stable"}:
        if is_test_pypi:
            return GateResult(
                verdict="BLOCK",
                passed=False,
                blockers=[
                    f"Release mode {mode!r} must target production PyPI, not {url}"
                ],
            )
        if not is_prod_pypi:
            return GateResult(
                verdict="BLOCK",
                passed=False,
                blockers=[f"Unrecognized PyPI repository URL {url!r}"],
            )
        return GateResult(verdict="PASS", passed=True, details={"target": url})

    return GateResult(
        verdict="BLOCK",
        passed=False,
        blockers=[f"Unknown publish mode {mode!r}"],
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for release gate subcommands."""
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
        print(json.dumps(out, indent=2))
        return 1 if out["hard_fail"] else 0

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
