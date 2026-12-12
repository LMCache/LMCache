# SPDX-License-Identifier: Apache-2.0
"""Exercise admission, file identity and fail-closed selection."""

# Standard
from pathlib import Path
import hashlib
import json

# Third Party
import pytest

# First Party
from lmcache.integration.vllm.experimental.prefix_integrity import PIAReport
from lmcache.integration.vllm.experimental.prefix_policy import (
    PrefixRoute,
    prefix_route,
)
from tests.integration.vllm.experimental.pia_fixture import pia_example


def test_policy_exact_match_and_operator_pin(tmp_path: Path) -> None:
    path = tmp_path / "report"
    raw = json.dumps(pia_example()).encode()
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    unapproved = PIAReport.load(path, "test-model")
    approved = PIAReport.load(path, "test-model", digest)
    req = {"lmcache.token_drop": {"algorithm": "selector", "config": {"budget_k": 2}}}
    assert prefix_route(unapproved, req) is PrefixRoute.PRIVATE
    assert prefix_route(approved, req) is PrefixRoute.RESTORE_ONLY
    assert prefix_route(approved, None) is PrefixRoute.DENSE
    assert prefix_route(approved, {"lmcache.tag.project": "A"}) is PrefixRoute.DENSE
    for bad in (
        {"lmcache.mp.rkv_budget": 2},
        {"lmcache.token_drop": None},
        {"lmcache.token_drop": {"algorithm": "selector", "config": {"budget_k": 3}}},
        {"lmcache.token_drop": {"algorithm": "selector", "config": {"x": 1}}},
        {
            "lmcache.token_drop": {
                "algorithm": "selector",
                "config": {"x": float("nan")},
            }
        },
        {**req, "lmcache.mp.rkv_budget": 2},
    ):
        assert prefix_route(approved, bad) is PrefixRoute.PRIVATE
    with pytest.raises(ValueError):
        PIAReport.load(path, "other-model")
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError):
        PIAReport.load(path, "test-model", digest)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("repeatable", 1),
        ("status", "ERROR"),
        ("config_sha256", "bad"),
        ("classification", "UNKNOWN"),
        ("budget_k", True),
        ("unrecognized", "allow_shared"),
    ],
)
def test_invalid_rule(tmp_path: Path, key: str, value: object) -> None:
    report = pia_example()
    report["rules"][0][key] = value
    path = tmp_path / "report"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        PIAReport.load(path, "test-model")


def test_unstable_and_ambiguous_rules(tmp_path: Path) -> None:
    report = pia_example()
    report["rules"][0]["repeatable"] = False
    path = tmp_path / "report"
    path.write_text(json.dumps(report))
    approved = PIAReport.load(
        path, "test-model", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert not approved.candidates
    report["rules"] *= 2
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        PIAReport.load(path, "test-model")
    path.write_text(
        '{"schema":"a","schema":"lmcache.pia.v1","model":"test-model","rules":[]}'
    )
    with pytest.raises(ValueError):
        PIAReport.load(path, "test-model")
