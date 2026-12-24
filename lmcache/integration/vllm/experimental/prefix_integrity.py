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


def _validate_rule(rule: object, hybrid: bool) -> tuple[str, str, bool]:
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
        or (
            rule["classification"] not in _VERDICTS
            and not (hybrid and rule["classification"] == "UNVERIFIED_CONTINUATION")
        )
        or rule["evidence_kind"]
        not in {"synthetic_control", "design_emulation", "implementation"}
        or not re.fullmatch("run-[0-9a-f]{32}", rule["run_id"])
    ):
        raise ValueError("Invalid PIA rule value")
    return rule["algorithm"], rule["config_sha256"], rule["repeatable"]


def _validate_continuation(value: object) -> None:
    """Validate diagnostic evidence without treating it as a restore grant."""
    if not isinstance(value, dict) or set(value) != {
        "action",
        "components",
        "observations",
    }:
        raise ValueError("Invalid continuation fields")
    components = value["components"]
    rows = value["observations"]
    if (
        value["action"] != "recompute"
        or not isinstance(components, list)
        or not 1 <= len(components) <= 64
        or any(
            not isinstance(c, str) or not re.fullmatch("[a-z][a-z0-9_]{0,63}", c)
            for c in components
        )
        or components != sorted(set(components))
        or not isinstance(rows, list)
        or len(rows) > 32
    ):
        raise ValueError("Invalid continuation policy")
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != {"sha256", "replay", "checkpoint", "serving"}
            or not isinstance(row["sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
            or row["replay"] not in ("drift", "no_drift_observed", "inconclusive")
            or row["checkpoint"]
            not in ("unverified", "exact_on_sample", "mismatch", "inconclusive")
            or row["serving"]
            not in (
                "untested",
                "inconclusive",
                "inspect_continuation",
                "shortened",
                "recomputed",
            )
        ):
            raise ValueError("Invalid continuation observation")


@dataclass(frozen=True)
class RestoreCost:
    """Worst verified restore and fastest recomputation at one boundary."""

    execution: str
    layout: str
    tokens: int
    fetch_bytes: int
    prefill: tuple[tuple[int, int], ...]
    restore_us: int
    recompute_us: int


def _calibration(rows: object, *, history: bool) -> tuple[RestoreCost, ...]:
    """Accept only bounded integer pairs and unambiguous bucket identities."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= 128:
        raise ValueError("Invalid PIA calibration size")
    seen = set()
    costs = []
    fields = {"execution", "layout", "tokens", "fetch_bytes", "pairs_us"}
    if history:
        fields.update(("prefill", "warm_match"))
    for row in rows:
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError("Invalid PIA calibration fields")
        for key in ("execution", "layout"):
            if not isinstance(row[key], str) or not re.fullmatch(
                "[0-9a-f]{64}", row[key]
            ):
                raise ValueError("Invalid PIA calibration digest")
        pairs = row["pairs_us"]
        if (
            not isinstance(pairs, list)
            or not 3 <= len(pairs) <= 64
            or any(not isinstance(pair, list) or len(pair) != 2 for pair in pairs)
        ):
            raise ValueError("Expected paired PIA measurements")
        sizes = [row["tokens"], row["fetch_bytes"]]
        timings = [n for pair in pairs for n in pair]
        if any(type(n) is not int or not 0 < n < 2**63 for n in sizes + timings):
            raise ValueError("Invalid PIA calibration measurement")
        prefill: tuple[tuple[int, int], ...] = ()
        if history:
            steps = row["prefill"]
            if (
                not isinstance(steps, list)
                or not steps
                or any(
                    not isinstance(step, list)
                    or len(step) != 2
                    or any(type(n) is not int for n in step)
                    or not 0 < step[0] <= step[1] < 2**63
                    for step in steps
                )
            ):
                raise ValueError("Invalid PIA prefill history")
            prefill = tuple((count, batch) for count, batch in steps)
            end = sum(count for count, _ in prefill)
            if not end - prefill[-1][0] < row["tokens"] <= end:
                raise ValueError("Last prefill step must contain the hit")
            if type(row["warm_match"]) is not bool:
                raise ValueError("Invalid PIA warm comparison")
        identity = (
            row["execution"],
            row["layout"],
            row["tokens"],
            row["fetch_bytes"],
            prefill,
        )
        if identity in seen:
            raise ValueError("Duplicate PIA calibration")
        seen.add(identity)
        if history and row["warm_match"]:
            costs.append(RestoreCost(*identity, max(timings[::2]), min(timings[1::2])))
    return tuple(costs)


@dataclass(frozen=True)
class PIAReport:
    """Immutable report identity and approved read candidates, never write grants."""

    digest: str
    candidates: frozenset[tuple[str, str, int]]
    requires_continuation: bool = False
    diagnostics: str = ""
    calibration: tuple[RestoreCost, ...] = ()

    @classmethod
    def load(
        cls,
        path: Path,
        model: str,
        restore_sha256: str | None = None,
        *,
        requires_continuation: bool = False,
    ) -> "PIAReport":
        """Check the report and optionally approve repeatable dense-input trials.

        Args:
            path: Local JSON manifest controlled by the operator.
            model: Exact vLLM model identifier.
            restore_sha256: Optional operator pin over the whole file.
            requires_continuation: Runtime evidence of additional cache state.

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
        schema = report.get("schema") if isinstance(report, dict) else None
        calibrated = schema in ("lmcache.pia.v3", "lmcache.pia.v4")
        hybrid = calibrated or schema == "lmcache.pia.v2"
        fields = {"schema", "model", "rules"}
        costs: tuple[RestoreCost, ...] = ()
        if calibrated:
            fields.add("calibration")
            costs = _calibration(
                report.get("calibration"), history=schema == "lmcache.pia.v4"
            )
        if hybrid:
            _validate_continuation(report.get("continuation"))
            fields.add("continuation")
        if (
            not isinstance(report, dict)
            or set(report) != fields
            or (not hybrid and report["schema"] != "lmcache.pia.v1")
            or not model
            or report["model"] != model
            or not isinstance(report["rules"], list)
        ):
            raise ValueError("Invalid PIA schema or model mismatch")
        seen: set[tuple[str, str]] = set()
        candidates: set[tuple[str, str, int]] = set()
        for rule in report["rules"]:
            algorithm, config, repeatable = _validate_rule(rule, hybrid)
            key = (algorithm, config)
            if key in seen:
                raise ValueError("Duplicate PIA algorithm/config")
            seen.add(key)
            if (
                restore_sha256 is not None
                and repeatable
                and not (hybrid or requires_continuation)
            ):
                candidates.add((algorithm, config, rule["budget_k"]))
        diagnostics = ""
        if hybrid:
            rows = report["continuation"]["observations"]
            drift = sum(row["replay"] == "drift" for row in rows)
            mismatch = sum(row["checkpoint"] == "mismatch" for row in rows)
            exact = sum(row["checkpoint"] == "exact_on_sample" for row in rows)
            diagnostics = (
                f"replay_drift={drift}/{len(rows)} "
                f"checkpoint_mismatch={mismatch}/{len(rows)}"
                f" exact_on_sample={exact}/{len(rows)}"
                if rows
                else "probes=0"
            )
        if calibrated and (
            restore_sha256 is None or not rows or exact != len(rows) or report["rules"]
        ):
            costs = ()
        return cls(
            digest,
            frozenset(candidates),
            hybrid or requires_continuation,
            diagnostics,
            costs,
        )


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
        f"PIA sha256={report.digest} read_only={len(report.candidates)}"
        + (
            f" continuation=recompute {report.diagnostics}"
            if report.requires_continuation
            else ""
        ),
        file=sys.stderr,
    )
    print(json.dumps(config, sort_keys=True))


if __name__ == "__main__":
    main()
