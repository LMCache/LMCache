# SPDX-License-Identifier: Apache-2.0
"""The same saved prefix must answer B consistently after A mutates its view."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock
import hashlib
import json

# Third Party
import pytest
import torch

# First Party
from lmcache.integration.vllm.experimental.prefix_cow import (
    DenseSnapshot,
    copy_selected_pages,
    retrieve_private_kv,
    select_private_kv,
)
from lmcache.integration.vllm.experimental.prefix_integrity import PIAReport
from lmcache.sdk.context import LMCacheSDKContext
from lmcache.v1.common.cache_kind import LMCacheSDKCacheKind
from lmcache.v1.platform import torch_device_type
from tests.integration.vllm.experimental.pia_fixture import pia_example


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_two_private_branches_and_reopen(tmp_path: Path, dtype: torch.dtype) -> None:
    dense = torch.arange(96, dtype=dtype).reshape(2, 2, 6, 4)
    path = tmp_path / "base"
    snapshot = DenseSnapshot.publish(path, dense)
    with pytest.raises(FileExistsError):
        DenseSnapshot.publish(path, dense + 1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(lambda _: snapshot.fork(), range(2))
    a.fill_(-1)
    assert torch.equal(dense, b)
    b[1, 0, 1, 0] = -2
    assert torch.equal(snapshot.fork(), dense)
    data = path.read_bytes()
    path.write_bytes(b"x" + data[1:])
    with pytest.raises(ValueError, match="digest"):
        snapshot.fork()
    path.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="size"):
        snapshot.fork()


def test_per_layer_per_head_selection() -> None:
    dense = torch.arange(96).reshape(2, 2, 6, 4)
    positions = torch.tensor([[[0, 1], [2, 3]], [[1, 2], [4, 5]]])
    result = select_private_kv(dense, positions)
    positions.zero_()
    assert result.logical_length == 6
    assert result.kv.shape == (2, 2, 2, 4)
    assert result.positions[1, 1].tolist() == [4, 5]
    assert torch.equal(result.kv[:, 1, 1, 2:], dense[:, 1, 5, 2:])
    assert torch.equal(result.kv[:, 0, 1, :2], dense[:, 0, 2, :2])
    result.kv.zero_()
    assert dense.sum() == 4560


@pytest.mark.parametrize("bad", [[-1, 1], [1, 6], [0, 0], [2, 1], []])
def test_invalid_positions_leave_base_intact(bad: list[int]) -> None:
    dense = torch.ones(2, 1, 6, 4)
    with pytest.raises(ValueError):
        select_private_kv(dense, torch.tensor(bad, dtype=torch.long).view(1, -1, 1))
    assert dense.sum() == 48


def test_sdk_selection_uses_only_a_complete_approved_dense_read(tmp_path: Path) -> None:
    """A partial lookup cannot be promoted to the full input of a selector."""
    path = tmp_path / "policy"
    path.write_text(json.dumps(pia_example()))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    reader = MagicMock(spec=LMCacheSDKContext)
    reader.kind = LMCacheSDKCacheKind.KV
    reader.chunk_size = 4
    report = PIAReport.load(path, "test-model", digest)
    configs = {
        "lmcache.token_drop": {"algorithm": "selector", "config": {"budget_k": 2}},
        "lmcache.tag.pia_base": "ignore",
        "lmcache.tag.lora": "revision",
    }
    tokens = list(range(16))
    kept = torch.tensor([[[1], [3], [6], [8], [9], [12], [13], [14]]])
    inputs = (reader, tokens, "salt", configs, kept)
    assert retrieve_private_kv(PIAReport.load(path, "test-model"), *inputs) is None
    reader.retrieve.assert_not_called()
    dense = torch.arange(32).view(2, 1, 16, 1)
    reader.retrieve.return_value = (dense[:, :, :12], None)
    assert retrieve_private_kv(report, *inputs) is None
    reader.retrieve.return_value = (dense, object())
    with pytest.raises(ValueError, match="recurrent"):
        retrieve_private_kv(report, *inputs)
    reader.retrieve.return_value = (dense, None)
    branch = retrieve_private_kv(report, *inputs)
    assert branch is not None and branch.logical_length == 16
    assert branch.kv[1, 0, -1, 0] == 30
    reader.retrieve.assert_called_with(
        tokens,
        "salt",
        request_configs={
            "lmcache.tag.pia_base": digest,
            "lmcache.tag.lora": "revision",
        },
    )
    branch.kv.zero_()
    assert dense[1, 0, 14, 0] == 30
    reader.store.assert_not_called()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                torch_device_type != "cuda", reason="CUDA required"
            ),
        ),
    ],
)
def test_disjoint_paged_destination(device: str) -> None:
    """Retain different slots per head without touching other pages."""
    cache = torch.arange(120, device=device).view(5, 2, 3, 2, 2)
    original = cache.clone()
    source = torch.tensor([12, 13, 14, 3, 4], device=device)
    destination = torch.tensor([6, 7], device=device)
    kept = torch.tensor([[0, 1], [3, 4]], device=device)
    copy_selected_pages(cache, source, destination, kept)
    assert torch.equal(cache[2, :, 0, 0], original[4, :, 0, 0])
    assert torch.equal(cache[2, :, 1, 1], original[1, :, 1, 1])
    assert torch.equal(cache[[0, 1, 3, 4]], original[[0, 1, 3, 4]])
    assert torch.equal(cache[2, :, 2], original[2, :, 2])


@pytest.mark.parametrize("slots", [[5, 6], [0, 0], [0, 15], [-1, 2]])
def test_invalid_destination_rejected_before_write(slots: list[int]) -> None:
    cache = torch.arange(120).view(5, 2, 3, 2, 2)
    original = cache.clone()
    with pytest.raises(ValueError):
        copy_selected_pages(
            cache,
            torch.tensor([3, 4]),
            torch.tensor(slots),
            torch.tensor([[0, 0], [1, 1]]),
        )
    assert torch.equal(cache, original)
