# SPDX-License-Identifier: Apache-2.0
"""Validation checks must raise the same explicit errors with Python optimizations."""

# Standard
import subprocess
import sys

_SCRIPT = r"""
import torch

from lmcache.v1.common.kv_format.contiguity import attempt_permute_to_contiguous_view
from lmcache.v1.common.system_detection import NUMAMapping
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.common.utils import (
    assert_is_vllm_flash_attn_or_flash_infer,
    assert_is_vllm_mla_or_flash_attn_or_flash_infer,
    get_size_bytes,
)
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from lmcache.v1.mp_observability.subscribers.metrics.l0_lifecycle import (
    L0LifecycleSubscriber,
)
from lmcache.v1.mp_observability.subscribers.metrics.l1_lifecycle import (
    L1LifecycleSubscriber,
)
from lmcache.v1.multiprocess.object_group_transfer.planning import (
    downsample_and_stage_block_ids,
)
from lmcache.v1.multiprocess.session import Session
from lmcache.v1.server_common.memory.allocators.gpu_memory_allocator import (
    GPUMemoryAllocator,
)
from lmcache.v1.server_common.memory.allocators.mixed_memory_allocator import (
    MixedMemoryAllocator,
)
from lmcache.v1.server_common.memory.allocators.paged_tensor_memory_allocator import (
    PagedTensorMemoryAllocator,
)
from lmcache.v1.server_common.memory.allocators.pin_memory_allocator import (
    PinMemoryAllocator,
)
from lmcache.v1.server_common.memory.allocators.tensor_memory_allocator import (
    TensorMemoryAllocator,
)
from types import SimpleNamespace

import lmcache.lmcache_native as lmcache_native


def expect_value_error(name, fn):
    try:
        fn()
    except ValueError:
        return
    raise SystemExit(f"{name} did not raise ValueError")


hasher = TokenHasher(chunk_size=4, hash_algorithm="blake3")
session = Session(request_id="req-1", hasher=hasher)
session.set_tokens(pack_token_ids(list(range(8))))
expect_value_error("session start", lambda: session.get_hashes(1, 8))
expect_value_error("session end", lambda: session.get_hashes(0, 6))
expect_value_error("l0 sample rate", lambda: L0LifecycleSubscriber(sample_rate=0))
expect_value_error("l1 sample rate", lambda: L1LifecycleSubscriber(sample_rate=1.1))
expect_value_error(
    "get_size_bytes",
    lambda: get_size_bytes([torch.Size([4])], [torch.float32, torch.float32]),
)
expect_value_error(
    "contiguity", lambda: attempt_permute_to_contiguous_view(torch.tensor(1.0))
)
unsupported = lmcache_native.EngineKVFormat.NB_NL_TWO_BS_NH_HS
expect_value_error(
    "format helper 1",
    lambda: assert_is_vllm_flash_attn_or_flash_infer(unsupported),
)
expect_value_error(
    "format helper 2",
    lambda: assert_is_vllm_mla_or_flash_attn_or_flash_infer(unsupported),
)
metadata = MemoryObjMetadata(
    shape=torch.Size([16]), dtype=None, address=0, phy_size=16, ref_count=0
)
expect_value_error(
    "memory dtype",
    lambda: TensorMemoryObj(torch.zeros(16, dtype=torch.uint8), metadata, None),
)
alloc = TensorMemoryAllocator(torch.zeros(4096, dtype=torch.uint8))
try:
    expect_value_error(
        "shape/dtype lengths",
        lambda: alloc.allocate([torch.Size([16]), torch.Size([16])], torch.uint8),
    )
finally:
    alloc.close()
expect_value_error(
    "numa mapping",
    lambda: MixedMemoryAllocator(
        4096, numa_mapping=NUMAMapping(gpu_to_numa_mapping={})
    ),
)
expect_value_error(
    "paged buffer",
    lambda: PagedTensorMemoryAllocator(
        torch.zeros(12, dtype=torch.uint8),
        [torch.Size([8])],
        [torch.uint8],
        MemoryFormat.KV_2LTD,
    ),
)
for alloc_cls in (PinMemoryAllocator, GPUMemoryAllocator, MixedMemoryAllocator):
    for missing in ("shapes", "dtypes", "fmt"):
        kwargs = {
            "shapes": [torch.Size([32])],
            "dtypes": [torch.uint8],
            "fmt": MemoryFormat.KV_2LTD,
        }
        kwargs.pop(missing)
        expect_value_error(
            f"{alloc_cls.__name__} missing {missing}",
            lambda cls=alloc_cls, kw=kwargs: cls(1 << 20, use_paging=True, **kw),
        )


def calculate_num_blocks(num_tokens, kernel_group_idx):
    return num_tokens // 32


ctx = SimpleNamespace(
    kv_layer_groups_manager=SimpleNamespace(
        num_kernel_groups=1, get_subchunk_sw_size_tokens=lambda kg: 4096
    ),
    lmcache_tokens_per_chunk=4096,
    calculate_num_blocks=calculate_num_blocks,
    stage_block_ids=lambda ids: ids,
)
expect_value_error(
    "planning block ids",
    lambda: downsample_and_stage_block_ids(ctx, [list(range(127))]),
)
"""


def test_validation_checks_survive_python_optimization() -> None:
    result = subprocess.run(
        [sys.executable, "-O", "-c", _SCRIPT],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
