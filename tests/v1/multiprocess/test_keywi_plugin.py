# SPDX-License-Identifier: Apache-2.0
"""Exercise the opt-in KeyWi plugin through the MP loader and tensor API."""

# Future
from __future__ import annotations

# Standard
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock
import argparse
import json

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_device_type
from lmcache.v1.multiprocess.config import (
    CoordinatorConfig,
    add_mp_server_args,
    parse_args_to_mp_server_config,
)
from lmcache.v1.multiprocess.engine_module import ModuleBuildContext, discover_modules
from lmcache.v1.multiprocess.ext_server_module import (
    build_server_module_router,
    load_server_module_classes,
)
from lmcache.v1.multiprocess.server import MPCacheServer
from lmcache.v1.transport.server_module import ServerModuleCallRequest
from tests.import_utils import lmcache_path

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.multiprocess.plugin_modules.keywi import _KeyWiModule


_PATH = "lmcache.v1.multiprocess.plugin_modules.keywi"


def _load(**config: object) -> _KeyWiModule | None:
    """Build the explicitly configured class using the server's argument parser."""
    parser = add_mp_server_args(argparse.ArgumentParser())
    spec: dict[str, object] = {"module_path": _PATH}
    if config:
        spec["config"] = config
    args = parser.parse_args(["--server-module", json.dumps(spec)])
    mp = parse_args_to_mp_server_config(args)
    ((cls, settings),) = load_server_module_classes(mp.server_modules)
    assert cls.module_name == "keywi"
    ctx = ModuleBuildContext(MagicMock(), mp, CoordinatorConfig(), {cls: settings})
    return cast("_KeyWiModule | None", cls.create(ctx))


def test_opt_in_server_module() -> None:
    """Run the real extension RPC and check MP status and terminal cleanup."""
    assert all(cls.module_name != "keywi" for cls in discover_modules())
    assert _load(enabled=False) is None
    module = _load(epsilon=0.5)
    assert module is not None
    router = build_server_module_router(module.context, [module])
    assert router is not None
    server = MPCacheServer(module.context, [module, router])
    assert server.report_status()["keywi"]["certified_block_ratio"] == 0.0
    request = ServerModuleCallRequest(
        method="keywi.certify",
        payload=json.dumps(
            {
                "keys": [[[[[0.5, 1]]], [[[-2, 0]]]]],
                "reconstructed": torch.zeros(1, 2, 1, 1, 2).tolist(),
                "queries": [[[[1, 0]]]],
            }
        ).encode(),
    )
    result = router.server_module_call(request)
    assert result.success, result.error
    assert json.loads(result.payload) == {
        "decisions": [["CERTIFIED_COMPRESSED", "FALLBACK_FULL_PRECISION"]],
        "signed_min": [[[0.5], [-2.0]]],
        "signed_max": [[[0.5], [-2.0]]],
        "max_abs": [[[0.5], [2.0]]],
    }
    stats = server.report_status()["keywi"]
    assert stats["certified_block_ratio"] == 0.5
    assert stats["fallback_count"] == 1
    assert stats["max_observed_directional_residual"] == 2.0
    stats.clear()
    assert module.report_status()["keywi"]["total_blocks"] == 2
    server.close()
    module.close()
    assert not module.report_status()["keywi"]["is_healthy"]
    assert not router.server_module_call(request).success
    assert all(cls.module_name != "keywi" for cls in discover_modules())


@pytest.mark.parametrize(
    "config",
    [
        {"epsilon": -1},
        {"epsilon": float("nan")},
        {"epsilon": float("inf")},
        {"enabled": "false"},
        {"rank": 0},
        {"calibration_window": 0},
        {"calibration_window": True},
        {"fallback_policy": "ignore"},
        {"epslion": 1},
    ],
)
def test_invalid_config(config: dict[str, object]) -> None:
    """Reject ambiguous or unsafe server settings at construction."""
    with pytest.raises(ValueError):
        _load(**config)


def test_exact_reconstruction() -> None:
    """An exact reconstruction passes even at zero tolerance."""
    module = _load(epsilon=0)
    assert module is not None
    keys = torch.ones(2, 3, 2, 4, 8)
    queries = torch.ones(2, 4, 3, 8)
    for prefill in (None, queries):
        result = module.certify(module.prepare(keys, keys, prefill), queries)
        assert result.certified.all()
        assert not result.max_abs.any()
    stats = module.report_status()["keywi"]
    assert stats["total_blocks"] == 12
    assert stats["certified_block_ratio"] == 1.0
    assert stats["max_observed_directional_residual"] == 0


@pytest.mark.parametrize("policy", ["block", "request"])
def test_directional_fallback(policy: str) -> None:
    """Check signs, orthogonality, the inclusive boundary and GQA veto."""
    module = _load(epsilon=0.5, fallback_policy=policy, calibration_window=1)
    assert module is not None
    keys = torch.zeros(1, 3, 1, 2, 3)
    keys[0, 0, 0, :, 2] = 100  # Orthogonal to both heads.
    keys[0, 1, 0, :, 0] = torch.tensor([-0.5, 0.25])
    keys[0, 2, 0, :, 1] = torch.tensor([-0.75, 0.125])
    queries = torch.tensor([[[[1.0, 0, 0], [0, 0, 0]], [[0, 1, 0], [0, 0, 0]]]])
    result = module.certify(module.prepare(keys, torch.zeros_like(keys)), queries)
    assert result.signed_min.tolist() == [[[0, 0], [-0.5, 0], [0, -0.75]]]
    assert result.signed_max.tolist() == [[[0, 0], [0.25, 0], [0, 0.125]]]
    assert result.certified.tolist() == [[policy == "block", policy == "block", False]]
    assert module.report_status()["keywi"]["fallback_count"] == (
        1 if policy == "block" else 3
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                torch_device_type != "cuda", reason="CUDA required"
            ),
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("groups", [1, 3])
def test_batched_certificates(device: str, dtype: torch.dtype, groups: int) -> None:
    """Check MHA and GQA against an independent dense CPU dot-product oracle."""
    module = _load(epsilon=1, rank=3)
    assert module is not None
    rng = torch.Generator().manual_seed(42)
    keys = torch.randn(2, 3, 2, 5, 8, generator=rng).to(dtype)
    decoded = keys.round()
    queries = (
        torch.randn(2, 2 * groups, 8, 4, generator=rng).to(dtype).transpose(-1, -2)
    )
    residual = (keys.double() - decoded.double()).repeat_interleave(groups, dim=2)
    errors = torch.einsum("bnhtd,bhqd->bnhqt", residual, queries.double())
    lo, hi = errors.amin((-1, -2)), errors.amax((-1, -2))
    k, kh, q = keys.to(device), decoded.to(device), queries.to(device)
    direct = module.certify(module.prepare(k, kh), q)
    assert direct.max_abs.device == q.device
    torch.testing.assert_close(direct.signed_min.cpu(), lo)
    torch.testing.assert_close(direct.signed_max.cpu(), hi)
    assert torch.equal(direct.certified.cpu(), errors.abs().amax((2, 3, 4)) <= 1)
    # Compress once and reuse for subsequent reads, including different queries.
    witness = module.prepare(k, kh, q.flip(-1))
    reference = module.certify(module.prepare(keys, decoded, queries.flip(-1)), queries)
    replay = module.certify(witness, q)
    torch.testing.assert_close(replay.signed_min.cpu(), reference.signed_min)
    torch.testing.assert_close(replay.signed_max.cpu(), reference.signed_max)
    assert torch.equal(replay.certified.cpu(), reference.certified)
    for current in (q, -q):
        result = module.certify(witness, current)
        oracle = errors if current is q else -errors
        assert (result.signed_min.cpu() <= oracle.amin((-1, -2)) + 1e-12).all()
        assert (result.signed_max.cpu() >= oracle.amax((-1, -2)) - 1e-12).all()
        assert torch.equal(result.certified, result.max_abs.amax(-1) <= 1)


def test_compact_witness_rounding_and_query_drift() -> None:
    """A rounded coefficient and an omitted direction must both stay covered."""
    module = _load(epsilon=1, rank=1, calibration_window=1)
    assert module is not None
    keys = torch.tensor([[[[[1.0001, -4.0, 3.0]]]]])
    prefill = torch.tensor([[[[0.0, 100, 0], [1, 0, 0]], [[0, 100, 0], [2, 0, 0]]]])
    witness = module.prepare(keys, torch.zeros_like(keys), prefill)
    keys.zero_()
    in_span = module.certify(witness, torch.tensor([[[[1.0, 0, 0]]]]))
    assert in_span.signed_min.item() == pytest.approx(0.9999)
    assert in_span.signed_max.item() == pytest.approx(1.0001)
    assert not in_span.certified.item()
    drift = module.certify(witness, torch.tensor([[[[0.0, 1, 0]]]]))
    assert drift.signed_min.item() == -5
    assert drift.signed_max.item() == 5
    assert not drift.certified.item()


def test_invalid_inputs_do_not_publish_statistics() -> None:
    """Reject empty, ragged, non-finite or mismatched inputs before counting."""
    module = _load()
    assert module is not None
    k = torch.ones(1, 1, 2, 3, 4)
    with pytest.raises(ValueError):
        module.prepare(k, k[..., :1])
    with pytest.raises(ValueError):
        module.prepare(k.int(), k)
    witness = module.prepare(k, k)
    for q in (
        torch.empty(1, 2, 0, 4),
        torch.ones(1, 3, 1, 4),
        torch.ones(2, 2, 1, 4),
        torch.ones(1, 2, 1, 3),
        torch.full((1, 2, 1, 4), float("nan")),
    ):
        with pytest.raises(ValueError):
            module.certify(witness, q)
    with pytest.raises(ValueError):
        module.certify(module.prepare(k, k * float("inf")), torch.ones(1, 2, 1, 4))
    router = build_server_module_router(module.context, [module])
    assert router is not None
    # The payload fits, but the Cartesian product would exceed the probe limit.
    large = json.dumps(
        {
            "keys": torch.zeros(1, 1, 1, 1025, 1).tolist(),
            "reconstructed": torch.zeros(1, 1, 1, 1025, 1).tolist(),
            "queries": torch.zeros(1, 1, 1024, 1).tolist(),
        }
    ).encode()
    ragged = b'{"keys":[[[[[1],[1,2]]]]],"reconstructed":[],"queries":[]}'
    for payload in (b'{"keys":[]}', ragged, large, b" " * (2**20 + 1)):
        reply = router.server_module_call(
            ServerModuleCallRequest(method="keywi.certify", payload=payload)
        )
        assert not reply.success
    assert module.report_status()["keywi"]["total_blocks"] == 0


def test_parallel_probe_statistics() -> None:
    """Parallel reads count each block once and keep the largest bound."""
    module = _load(epsilon=0.5, rank=1)
    assert module is not None
    router = build_server_module_router(module.context, [module])
    assert router is not None
    requests = [
        ServerModuleCallRequest(
            method="keywi.certify",
            payload=json.dumps(
                {
                    "keys": [[[[[value, 10]]]]],
                    "reconstructed": [[[[[0, 0]]]]],
                    "queries": [[[[1, 0]]]],
                    "prefill": [[[[1, 1]]]],
                }
            ).encode(),
        )
        for value in [0, 0.5, -2, 4] * 4
    ]
    # Equal energy retains axis zero, so the omitted component contributes zero.
    with ThreadPoolExecutor(max_workers=4) as pool:
        replies = list(pool.map(router.server_module_call, requests))
    assert all(reply.success for reply in replies)
    stats = module.report_status()["keywi"]
    assert stats["total_blocks"] == 16
    assert stats["certified_block_ratio"] == 0.5
    assert stats["fallback_count"] == 8
    assert stats["max_observed_directional_residual"] == 4


def test_plugin_dependencies() -> None:
    """Keep the optional plugin independent of legacy code and serialization."""
    path = lmcache_path("v1", "multiprocess", "plugin_modules", "keywi.py")
    source = path.read_text(encoding="utf-8")
    for forbidden in ("pickle", "inprocess", "in_process", "qstore"):
        assert forbidden not in source
