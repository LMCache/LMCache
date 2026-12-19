# SPDX-License-Identifier: Apache-2.0
"""Read a trusted, offline PIA report at connector startup."""

# Standard
from dataclasses import dataclass
from pathlib import Path
import argparse
import hashlib
import json
import re
import sys

_RULE_FIELDS = {
    "algorithm",
    "adapter_version",
    "registration_sha256",
    "config_sha256",
    "budget_k",
    "run_id",
    "result_sha256",
    "evidence_kind",
    "classification",
    "status",
    "repeatable",
}
_VERDICTS = {
    "SAFE_FOR_PREFIX_OFFLOAD",
    "SAFE_ONLY_WITH_EXTENDED_CACHE_KEY",
    "SAFE_ONLY_WITH_CUSTOM_CONNECTOR",
    "ROUTING_ONLY_NOT_PREFIX_CACHE_SAFE",
    "DANGEROUS_FOR_PREFIX_SHARING",
}
_MAX_BYTES = 1 << 20


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Decode JSON pairs into a mapping, raising ValueError on duplicate keys."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate PIA field")
    return result


def _validate_rule(rule: object) -> tuple[str, str, bool]:
    """Return a validated algorithm, config digest and repeatability flag.

    Args:
        rule: One JSON value from the report's rules array.

    Raises:
        ValueError: Missing, extra or ill-typed field.
    """
    if not isinstance(rule, dict) or set(rule) != _RULE_FIELDS:
        raise ValueError("Invalid PIA rule fields")
    for name in _RULE_FIELDS - {"budget_k", "repeatable"}:
        value = rule[name]
        if not isinstance(value, str) or not value:
            raise ValueError(f"Invalid PIA field {name}")
        if name.endswith("_sha256") and not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError(f"Invalid PIA digest {name}")
    if (
        type(rule["budget_k"]) is not int
        or rule["budget_k"] < 1
        or type(rule["repeatable"]) is not bool
        or rule["status"] not in {"PASS", "FAIL", "WARN"}
        or rule["classification"] not in _VERDICTS
        or rule["evidence_kind"]
        not in {"synthetic_control", "design_emulation", "implementation"}
        or not re.fullmatch("run-[0-9a-f]{32}", rule["run_id"])
    ):
        raise ValueError("Invalid PIA rule value")
    return rule["algorithm"], rule["config_sha256"], rule["repeatable"]


@dataclass(frozen=True)
class PIAReport:
    """Immutable report identity and approved read candidates, never write grants."""

    digest: str
    candidates: frozenset[tuple[str, str, int]]

    @classmethod
    def load(
        cls, path: Path, model: str, restore_sha256: str | None = None
    ) -> "PIAReport":
        """Check the report and optionally approve repeatable dense-input trials.

        Args:
            path: Local JSON manifest controlled by the operator.
            model: Exact vLLM model identifier.
            restore_sha256: Optional operator pin over the whole file.

        Returns:
            File digest and eligible algorithm, config digest and budget tuples.

        Raises:
            OSError: The file cannot be read.
            ValueError: Invalid report, ambiguous rules or model/pin mismatch.
        """
        with path.open("rb") as source:
            data = source.read(_MAX_BYTES + 1)
        if len(data) > _MAX_BYTES:
            raise ValueError("PIA policy exceeds 1 MiB")
        digest = hashlib.sha256(data).hexdigest()
        if restore_sha256 is not None and digest != restore_sha256:
            raise ValueError("PIA restore pin does not match file digest")
        report = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_fields)
        if (
            not isinstance(report, dict)
            or set(report) != {"schema", "model", "rules"}
            or report["schema"] != "lmcache.pia.v1"
            or not model
            or report["model"] != model
            or not isinstance(report["rules"], list)
        ):
            raise ValueError("Invalid PIA schema or model mismatch")
        seen: set[tuple[str, str]] = set()
        candidates: set[tuple[str, str, int]] = set()
        for rule in report["rules"]:
            algorithm, config, repeatable = _validate_rule(rule)
            key = (algorithm, config)
            if key in seen:
                raise ValueError("Duplicate PIA algorithm/config")
            seen.add(key)
            if restore_sha256 is not None and repeatable:
                candidates.add((algorithm, config, rule["budget_k"]))
        return cls(digest, frozenset(candidates))


def main() -> None:
    """Validate the scheduler report and print a local vLLM transfer config.

    Exit 2 on invalid arguments or policy. Never enable a read-only match
    without a separate operator pin. This file can run under python -I -S.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--model", required=True, help="Exact vLLM model identifier")
    parser.add_argument("--restore-sha256", help="Operator-reviewed dense read pin")
    parser.add_argument("--port", type=int, default=5555, help="Local gRPC MP port")
    parser.add_argument("--cpu", action="store_true", help="Disable CUDA VMM export")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    try:
        path = args.manifest.resolve(strict=True)
        report = PIAReport.load(path, args.model, args.restore_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))
    extra: dict[str, object] = {
        "lmcache.mp.pia_manifest": str(path),
        "lmcache.mp.host": "grpc://127.0.0.1",
        "lmcache.mp.port": args.port,
        "lmcache.mp.lazy_offload": False,
    }
    if args.cpu:
        extra["lmcache.mp.use_vmm_api"] = False
    if args.restore_sha256 is not None:
        extra["lmcache.mp.pia_restore_sha256"] = args.restore_sha256
    config = {
        "kv_connector": "LMCacheMPConnector",
        "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector",
        "kv_role": "kv_both",
        "kv_load_failure_policy": "recompute",
        "kv_connector_extra_config": extra,
    }
    print(
        f"PIA sha256={report.digest} read_only={len(report.candidates)}",
        file=sys.stderr,
    )
    print(json.dumps(config, sort_keys=True))


if __name__ == "__main__":
    main()
