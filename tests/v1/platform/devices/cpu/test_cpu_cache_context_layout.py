# SPDX-License-Identifier: Apache-2.0
# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.custom_types import EngineType
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.platform.devices.cpu.cache_context import CPUCacheContext
from lmcache.v1.platform.devices.cpu.shm import migrate_to_shm_and_wrap
from lmcache.v1.platform.posix_shm import shm_unlink
import lmcache.lmcache_native as lmcache_native

F = lmcache_native.EngineKVFormat


@pytest.mark.parametrize(
    ("hints", "expected"),
    [
        (None, F.NL_X_TWO_NB_NH_BS_HS),
        ({}, F.NL_X_TWO_NB_NH_BS_HS),
        ({"kv_layout": "NHD"}, F.NL_X_TWO_NB_BS_NH_HS),
    ],
    ids=["none", "empty", "nhd"],
)
def test_vllm_layout_defaults_to_hnd_without_a_hint(hints, expected):
    tensors = [torch.zeros((2, 4, 16, 2, 8), dtype=torch.float16) for _ in range(2)]
    wrappers = [migrate_to_shm_and_wrap(t) for t in tensors]
    try:
        ctx = CPUCacheContext(
            wrappers,
            lmcache_tokens_per_chunk=16,
            layout_hints=hints,
            engine_type=EngineType.VLLM,
        )
        try:
            assert ctx.engine_kv_format_per_layer() == [expected, expected]
        finally:
            ctx.close()
    finally:
        for wrapper in wrappers:
            shm_unlink(wrapper.shm_name)


def test_object_group_staging_buffer_excludes_other_groups() -> None:
    """Each object group stages only its own kernel groups' bytes.

    Interleaving a sliding-window kernel group between two full-attention
    kernel groups that share an object group must not leak the sliding group's
    bytes (or size) into the full group's flat staging buffer.
    """
    chunk_tokens = 32
    layers = [
        torch.zeros((2, 2, 16, 8, 64), dtype=torch.float16),
        torch.zeros((2, 2, 16, 4, 64), dtype=torch.float16),
        torch.zeros((2, 2, 16, 16, 64), dtype=torch.float16),
    ]
    engine_group_infos = [
        EngineGroupInfo(0, (0,), tokens_per_block=16, sw_size_tokens=-1),
        EngineGroupInfo(0, (1,), tokens_per_block=16, sw_size_tokens=16),
        EngineGroupInfo(0, (2,), tokens_per_block=16, sw_size_tokens=-1),
    ]
    wrappers = [migrate_to_shm_and_wrap(tensor) for tensor in layers]
    ctx = None
    try:
        ctx = CPUCacheContext(
            wrappers,
            lmcache_tokens_per_chunk=chunk_tokens,
            layout_hints={"kv_layout": "NHD"},
            engine_group_infos=engine_group_infos,
            engine_type=EngineType.VLLM,
        )
        manager = ctx.kv_layer_groups_manager
        assert [og.kernel_group_indices for og in manager.object_groups] == [
            [0, 2],
            [1],
        ]
        for kernel_group_idx in range(manager.num_kernel_groups):
            ctx.get_temp_kernel_group_buffer(0, kernel_group_idx).view(
                torch.uint8
            ).fill_(kernel_group_idx + 1)
        for object_group_idx, object_group in enumerate(manager.object_groups):
            expected = b"".join(
                bytes([kernel_group_idx + 1])
                * (
                    ctx.get_kernel_group_shape_dtype(chunk_tokens, kernel_group_idx)[
                        0
                    ].numel()
                    * ctx.get_kernel_group_shape_dtype(chunk_tokens, kernel_group_idx)[
                        1
                    ].itemsize
                )
                for kernel_group_idx in object_group.kernel_group_indices
            )
            actual = bytes(
                ctx.get_temp_object_group_buffer(0, object_group_idx).tolist()
            )
            assert len(actual) == len(expected)
            assert actual == expected
    finally:
        if ctx is not None:
            ctx.close()
        for wrapper in wrappers:
            shm_unlink(wrapper.shm_name)
