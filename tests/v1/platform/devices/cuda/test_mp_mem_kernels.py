# SPDX-License-Identifier: Apache-2.0

# Standard
import random

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type

pytest.importorskip(
    "lmcache.cuda_ops",
    reason="Requires CUDA extension lmcache.cuda_ops",
)

# First Party
import lmcache.cuda_ops as cuda_ops
import lmcache.lmcache_native as lmcache_native

# Skip all tests if cuda is unavailable
pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not (torch_dev.is_available() and torch_device_type == "cuda"),
        reason="Requires CUDA backend",
    ),
]
# ---------------------------------------------------------------------------
# Tensor factories (ported from kernel harness)
# ---------------------------------------------------------------------------


def _create_random_tensor(
    shape: list, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    if dtype == torch.float8_e4m3fn:
        return torch.rand(shape, dtype=torch.bfloat16, device=device).to(dtype)
    if not dtype.is_floating_point:
        return torch.randint(0, 256, shape, dtype=dtype, device=device)
    return torch.rand(shape, dtype=dtype, device=device)


def _create_zero_tensor(
    shape: list, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    if dtype == torch.float8_e4m3fn:
        return torch.zeros(shape, dtype=torch.bfloat16, device=device).to(dtype)
    return torch.zeros(shape, dtype=dtype, device=device)


# Format enum values used by the DeviceOps compatibility shim
FMT_NORMAL = lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS
FMT_CROSS_LAYER = lmcache_native.EngineKVFormat.NB_NL_TWO_BS_NH_HS
FMT_FLASH_INFER = lmcache_native.EngineKVFormat.NL_X_NB_TWO_BS_NH_HS
FMT_MLA = lmcache_native.EngineKVFormat.NL_X_NB_BS_HS
FMT_NORMAL_HND = lmcache_native.EngineKVFormat.NL_X_TWO_NB_NH_BS_HS
FMT_FLASH_INFER_HND = lmcache_native.EngineKVFormat.NL_X_NB_TWO_NH_BS_HS
FMT_CROSS_LAYER_HND = lmcache_native.EngineKVFormat.NB_NL_TWO_NH_BS_HS
FMT_VLLM_FUSED_HND = lmcache_native.EngineKVFormat.NL_X_NB_NH_BS_TWO_HS
FMT_VLLM_FUSED_NHD = lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_TWO_HS
FMT_VLLM_CS_HND = lmcache_native.EngineKVFormat.NL_X_NB_NH_BS_CS
FMT_VLLM_CS_NHD = lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_CS
FMT_SGLANG_COMPONENT = lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_HS
FMT_BLOCKED_SCALE = lmcache_native.EngineKVFormat.NL_X_NB_BSV_BSS

# Format parameters: (engine_kv_format, num_layers, num_heads, head_size, is_mla)
# The is_mla column really means "kv_size == 1": the fused-K/V and content-size
# formats are not MLA but transfer with kv_size == 1 and hs already doubled
# (kv-packed D).
# Use small layer counts to keep GPU memory usage low in CI
FORMAT_PARAMS = [
    (FMT_NORMAL, 4, 8, 128, False),
    (FMT_CROSS_LAYER, 4, 8, 128, False),
    (FMT_FLASH_INFER, 4, 8, 128, False),
    (FMT_MLA, 4, 1, 576, True),
    (FMT_NORMAL_HND, 4, 8, 128, False),
    (FMT_FLASH_INFER_HND, 4, 8, 128, False),
    (FMT_CROSS_LAYER_HND, 4, 8, 128, False),
    (FMT_VLLM_FUSED_HND, 4, 8, 256, True),
    (FMT_VLLM_FUSED_NHD, 4, 8, 256, True),
    (FMT_VLLM_CS_HND, 4, 8, 256, True),
    (FMT_VLLM_CS_NHD, 4, 8, 256, True),
    (FMT_SGLANG_COMPONENT, 8, 8, 128, True),
]


def create_vllm_tensors(
    engine_kv_format,
    nl: int,
    nb: int,
    bs: int,
    nh: int,
    hs: int,
    dtype: torch.dtype,
    device: torch.device,
) -> list[torch.Tensor]:
    if engine_kv_format == FMT_NORMAL:
        shape = [2, nb, bs, nh, hs]
        return [_create_random_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_NORMAL_HND:
        shape = [2, nb, nh, bs, hs]
        return [_create_random_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_CROSS_LAYER:
        shape = [nb, nl, 2, bs, nh, hs]
        return [_create_random_tensor(shape, dtype, device)]
    elif engine_kv_format == FMT_CROSS_LAYER_HND:
        shape = [nb, nl, 2, nh, bs, hs]
        return [_create_random_tensor(shape, dtype, device)]
    elif engine_kv_format == FMT_FLASH_INFER:
        shape = [nb, 2, bs, nh, hs]
        return [_create_random_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_FLASH_INFER_HND:
        shape = [nb, 2, nh, bs, hs]
        return [_create_random_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format in (FMT_VLLM_FUSED_HND, FMT_VLLM_CS_HND):
        shape = [nb, nh, bs, hs]  # hs is the fused 2 * head_size
        return [_create_random_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format in (
        FMT_VLLM_FUSED_NHD,
        FMT_VLLM_CS_NHD,
        FMT_SGLANG_COMPONENT,
    ):
        shape = [nb, bs, nh, hs]  # hs is the fused 2 * head_size
        return [_create_random_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_MLA:
        shape = [nb, bs, hs]
        return [_create_random_tensor(shape, dtype, device) for _ in range(nl)]
    raise ValueError(f"Unknown format: {engine_kv_format}")


def create_zero_vllm_tensors(
    engine_kv_format,
    nl: int,
    nb: int,
    bs: int,
    nh: int,
    hs: int,
    dtype: torch.dtype,
    device: torch.device,
) -> list[torch.Tensor]:
    if engine_kv_format == FMT_NORMAL:
        shape = [2, nb, bs, nh, hs]
        return [_create_zero_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_NORMAL_HND:
        shape = [2, nb, nh, bs, hs]
        return [_create_zero_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_CROSS_LAYER:
        shape = [nb, nl, 2, bs, nh, hs]
        return [_create_zero_tensor(shape, dtype, device)]
    elif engine_kv_format == FMT_CROSS_LAYER_HND:
        shape = [nb, nl, 2, nh, bs, hs]
        return [_create_zero_tensor(shape, dtype, device)]
    elif engine_kv_format == FMT_FLASH_INFER:
        shape = [nb, 2, bs, nh, hs]
        return [_create_zero_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_FLASH_INFER_HND:
        shape = [nb, 2, nh, bs, hs]
        return [_create_zero_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format in (FMT_VLLM_FUSED_HND, FMT_VLLM_CS_HND):
        shape = [nb, nh, bs, hs]  # hs is the fused 2 * head_size
        return [_create_zero_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format in (
        FMT_VLLM_FUSED_NHD,
        FMT_VLLM_CS_NHD,
        FMT_SGLANG_COMPONENT,
    ):
        shape = [nb, bs, nh, hs]  # hs is the fused 2 * head_size
        return [_create_zero_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_MLA:
        shape = [nb, bs, hs]
        return [_create_zero_tensor(shape, dtype, device) for _ in range(nl)]
    raise ValueError(f"Unknown format: {engine_kv_format}")


def create_memory_objects(
    kv_dim: int,
    nl: int,
    tokens_per_object: int,
    hidden_dim: int,
    num_objects: int,
    dtype: torch.dtype,
    device: torch.device,
) -> list[torch.Tensor]:
    shape = [kv_dim, nl, tokens_per_object, hidden_dim]
    objects = []
    for _ in range(num_objects):
        if dtype == torch.float8_e4m3fn:
            t = torch.zeros(shape, dtype=torch.bfloat16, device=device)
            t = t.to(dtype)
        else:
            t = torch.zeros(shape, dtype=dtype, device=device)
        if device.type == "cpu":
            t = t.pin_memory()
        objects.append(t)
    return objects


def get_block_data(
    vllm_tensors: list[torch.Tensor],
    engine_kv_format,
    nl: int,
    bs: int,
    nh: int,
    block_idx: int,
) -> list[torch.Tensor]:
    """Extract all layer data for a given block."""
    results = []
    for layer_idx in range(nl):
        if engine_kv_format == FMT_NORMAL:
            results.append(vllm_tensors[layer_idx][:, block_idx, :, :, :].clone())
        elif engine_kv_format == FMT_NORMAL_HND:
            results.append(vllm_tensors[layer_idx][:, block_idx, :, :, :].clone())
        elif engine_kv_format in (FMT_CROSS_LAYER, FMT_CROSS_LAYER_HND):
            results.append(vllm_tensors[0][block_idx, layer_idx, :, :, :, :].clone())
        elif engine_kv_format == FMT_FLASH_INFER:
            results.append(vllm_tensors[layer_idx][block_idx, :, :, :, :].clone())
        elif engine_kv_format == FMT_FLASH_INFER_HND:
            results.append(vllm_tensors[layer_idx][block_idx, :, :, :, :].clone())
        elif engine_kv_format in (FMT_VLLM_FUSED_HND, FMT_VLLM_CS_HND):
            results.append(vllm_tensors[layer_idx][block_idx, :, :, :].clone())
        elif engine_kv_format in (
            FMT_VLLM_FUSED_NHD,
            FMT_VLLM_CS_NHD,
            FMT_SGLANG_COMPONENT,
        ):
            results.append(vllm_tensors[layer_idx][block_idx, :, :, :].clone())
        elif engine_kv_format == FMT_MLA:
            results.append(vllm_tensors[layer_idx][block_idx, :, :].clone())
    return results


# ---------------------------------------------------------------------------
# Kernel call helper
# ---------------------------------------------------------------------------


def call_block_kernel(
    vllm_tensors: list[torch.Tensor],
    mem_objects: list[torch.Tensor],
    block_ids: list[int],
    engine_kv_format,
    direction,
    nl: int,
    nb: int,
    bs: int,
    nh: int,
    hs: int,
    is_mla: bool,
    tokens_per_object: int,
    skip_prefix_n_blocks: int = 0,
    block_stride_elems: int = 0,
) -> None:
    device = vllm_tensors[0].device

    shape_desc = lmcache_native.PageBufferShapeDesc()
    shape_desc.kv_size = 1 if is_mla else 2
    shape_desc.nl = nl
    shape_desc.nb = nb
    shape_desc.bs = bs
    shape_desc.nh = nh
    shape_desc.hs = hs
    shape_desc.element_size = vllm_tensors[0].element_size()
    shape_desc.block_stride_elems = block_stride_elems

    ptrs = [t.data_ptr() for t in vllm_tensors]
    paged_buffer_ptrs_tensor = torch.tensor(ptrs, dtype=torch.int64, device=device)
    lmcache_objects_ptrs = [m.data_ptr() for m in mem_objects]

    block_ids_gpu = torch.tensor(block_ids, dtype=torch.int64, device=device)
    cuda_ops.multi_layer_block_kv_transfer(
        paged_buffer_ptrs_tensor,
        lmcache_objects_ptrs,
        block_ids_gpu,
        device,
        direction,
        shape_desc,
        tokens_per_object,
        engine_kv_format,
        skip_prefix_n_blocks,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

NB = 1000
BS = 16
NUM_MEMORY_OBJECTS = 4
TOKENS_PER_OBJECT = 256
BLOCKS_PER_OBJECT = TOKENS_PER_OBJECT // BS  # 16
TOTAL_BLOCKS = NUM_MEMORY_OBJECTS * BLOCKS_PER_OBJECT  # 64


@pytest.mark.parametrize(
    "engine_kv_format,nl,nh,hs,is_mla",
    FORMAT_PARAMS,
    ids=[
        "normal",
        "cross_layer",
        "flash_infer",
        "mla",
        "normal_hnd",
        "flash_infer_hnd",
        "cross_layer_hnd",
        "vllm_fused_hnd",
        "vllm_fused_nhd",
        "vllm_cs_hnd",
        "vllm_cs_nhd",
        "sglang_component",
    ],
)
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"]
)
@pytest.mark.parametrize(
    "mem_device", [torch_device_type, "cpu"], ids=["mem_gpu", "mem_cpu"]
)
def test_block_transfer_roundtrip(
    engine_kv_format, nl, nh, hs, is_mla, dtype, mem_device
):
    """
    D2H -> H2D roundtrip with different block IDs proves data flows through
    memory objects.
    """
    device = torch.device(torch_device_type)
    mem_dev = torch.device(mem_device)
    kv_dim = 1 if is_mla else 2
    hidden_dim = nh * hs

    # Create tensors
    source_vllm = create_vllm_tensors(
        engine_kv_format, nl, NB, BS, nh, hs, dtype, device
    )
    target_vllm = create_zero_vllm_tensors(
        engine_kv_format, nl, NB, BS, nh, hs, dtype, device
    )
    mem_objects = create_memory_objects(
        kv_dim,
        nl,
        TOKENS_PER_OBJECT,
        hidden_dim,
        NUM_MEMORY_OBJECTS,
        dtype,
        mem_dev,
    )

    # Disjoint block IDs for D2H and H2D
    rng_d2h = random.Random(42)
    block_ids_d2h = rng_d2h.sample(range(NB), TOTAL_BLOCKS)
    excluded = set(block_ids_d2h)
    available = [i for i in range(NB) if i not in excluded]
    rng_h2d = random.Random(123)
    block_ids_h2d = rng_h2d.sample(available, TOTAL_BLOCKS)

    # D2H: source -> mem_objects
    call_block_kernel(
        source_vllm,
        mem_objects,
        block_ids_d2h,
        engine_kv_format,
        lmcache_native.TransferDirection.D2H,
        nl,
        NB,
        BS,
        nh,
        hs,
        is_mla,
        TOKENS_PER_OBJECT,
    )
    torch_dev.synchronize()

    # H2D: mem_objects -> target
    call_block_kernel(
        target_vllm,
        mem_objects,
        block_ids_h2d,
        engine_kv_format,
        lmcache_native.TransferDirection.H2D,
        nl,
        NB,
        BS,
        nh,
        hs,
        is_mla,
        TOKENS_PER_OBJECT,
    )
    torch_dev.synchronize()

    # Verify: target[h2d_block] == source[d2h_block]
    for i in range(TOTAL_BLOCKS):
        src_data = get_block_data(
            source_vllm, engine_kv_format, nl, BS, nh, block_ids_d2h[i]
        )
        tgt_data = get_block_data(
            target_vllm, engine_kv_format, nl, BS, nh, block_ids_h2d[i]
        )
        for layer_idx in range(nl):
            assert torch.equal(src_data[layer_idx], tgt_data[layer_idx]), (
                f"Mismatch at block index {i}, layer {layer_idx}"
            )


@pytest.mark.parametrize(
    "engine_kv_format,nl,nh,hs,is_mla",
    FORMAT_PARAMS,
    ids=[
        "normal",
        "cross_layer",
        "flash_infer",
        "mla",
        "normal_hnd",
        "flash_infer_hnd",
        "cross_layer_hnd",
        "vllm_fused_hnd",
        "vllm_fused_nhd",
        "vllm_cs_hnd",
        "vllm_cs_nhd",
        "sglang_component",
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=["bf16"])
def test_block_transfer_skip_prefix(engine_kv_format, nl, nh, hs, is_mla, dtype):
    """Verify skip_prefix_n_blocks=4 skips the first 4 blocks globally."""
    device = torch.device(torch_device_type)
    kv_dim = 1 if is_mla else 2
    hidden_dim = nh * hs
    skip = 4

    source_vllm = create_vllm_tensors(
        engine_kv_format, nl, NB, BS, nh, hs, dtype, device
    )
    target_vllm = create_zero_vllm_tensors(
        engine_kv_format, nl, NB, BS, nh, hs, dtype, device
    )
    mem_objects = create_memory_objects(
        kv_dim,
        nl,
        TOKENS_PER_OBJECT,
        hidden_dim,
        NUM_MEMORY_OBJECTS,
        dtype,
        device,
    )

    rng_d2h = random.Random(42)
    block_ids_d2h = rng_d2h.sample(range(NB), TOTAL_BLOCKS)
    excluded = set(block_ids_d2h)
    available = [i for i in range(NB) if i not in excluded]
    rng_h2d = random.Random(123)
    block_ids_h2d = rng_h2d.sample(available, TOTAL_BLOCKS)

    # D2H with skip
    call_block_kernel(
        source_vllm,
        mem_objects,
        block_ids_d2h,
        engine_kv_format,
        lmcache_native.TransferDirection.D2H,
        nl,
        NB,
        BS,
        nh,
        hs,
        is_mla,
        TOKENS_PER_OBJECT,
        skip_prefix_n_blocks=skip,
    )
    torch_dev.synchronize()

    # H2D with skip
    call_block_kernel(
        target_vllm,
        mem_objects,
        block_ids_h2d,
        engine_kv_format,
        lmcache_native.TransferDirection.H2D,
        nl,
        NB,
        BS,
        nh,
        hs,
        is_mla,
        TOKENS_PER_OBJECT,
        skip_prefix_n_blocks=skip,
    )
    torch_dev.synchronize()

    # Non-skipped blocks should match
    for i in range(skip, TOTAL_BLOCKS):
        src_data = get_block_data(
            source_vllm, engine_kv_format, nl, BS, nh, block_ids_d2h[i]
        )
        tgt_data = get_block_data(
            target_vllm, engine_kv_format, nl, BS, nh, block_ids_h2d[i]
        )
        for layer_idx in range(nl):
            assert torch.equal(src_data[layer_idx], tgt_data[layer_idx]), (
                f"Mismatch at block index {i}, layer {layer_idx}"
            )

    # Skipped blocks in target should remain zero
    for i in range(skip):
        tgt_data = get_block_data(
            target_vllm, engine_kv_format, nl, BS, nh, block_ids_h2d[i]
        )
        for layer_idx in range(nl):
            block = tgt_data[layer_idx]
            if block.dtype == torch.float8_e4m3fn:
                block = block.to(torch.float32)
            assert block.abs().sum().item() == 0, (
                f"Skipped block {i}, layer {layer_idx} is not zero"
            )


# ---------------------------------------------------------------------------
# Large-block content-size case (e.g., DeepSeek indexer k-cache): NH == 1 and
# BS much larger than one thread block can cover with a single token slice,
# exercising the blockDim.z token partitioning in the transfer kernel. This
# geometry cannot reuse FORMAT_PARAMS because the tests above hard-code
# BS = 16 and TOKENS_PER_OBJECT = 256, while the kernel requires
# blocks_per_object * bs == lmcache_chunk_size (so here one engine block
# fills a whole memory object).
# ---------------------------------------------------------------------------

LARGE_BLOCK_NL = 20
LARGE_BLOCK_NH = 1
LARGE_BLOCK_BS = 1536
LARGE_BLOCK_CS = 576
# Keep NB small: each layer tensor is [NB, 1, 1536, 576] and there are
# source + target copies of LARGE_BLOCK_NL layers on the GPU.
LARGE_BLOCK_NB = 8
LARGE_BLOCK_TOKENS_PER_OBJECT = LARGE_BLOCK_BS  # one engine block per object
LARGE_BLOCK_TOTAL_BLOCKS = NUM_MEMORY_OBJECTS


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"]
)
@pytest.mark.parametrize(
    "mem_device", [torch_device_type, "cpu"], ids=["mem_gpu", "mem_cpu"]
)
def test_block_transfer_roundtrip_large_block(dtype, mem_device):
    """
    D2H -> H2D roundtrip for the content-size HND format (NL_X_NB_NH_BS_CS)
    with a single head and a large block size (NH=1, BS=1536, CS=576).

    Unlike the BS=16 cases above, this launches the kernel with multiple
    z-slices per thread block, so it verifies the strided token loop copies
    every token exactly once.
    """
    device = torch.device(torch_device_type)
    mem_dev = torch.device(mem_device)
    kv_dim = 1  # content-size formats transfer with kv_size == 1
    hidden_dim = LARGE_BLOCK_NH * LARGE_BLOCK_CS

    source_vllm = create_vllm_tensors(
        FMT_VLLM_CS_HND,
        LARGE_BLOCK_NL,
        LARGE_BLOCK_NB,
        LARGE_BLOCK_BS,
        LARGE_BLOCK_NH,
        LARGE_BLOCK_CS,
        dtype,
        device,
    )
    target_vllm = create_zero_vllm_tensors(
        FMT_VLLM_CS_HND,
        LARGE_BLOCK_NL,
        LARGE_BLOCK_NB,
        LARGE_BLOCK_BS,
        LARGE_BLOCK_NH,
        LARGE_BLOCK_CS,
        dtype,
        device,
    )
    mem_objects = create_memory_objects(
        kv_dim,
        LARGE_BLOCK_NL,
        LARGE_BLOCK_TOKENS_PER_OBJECT,
        hidden_dim,
        NUM_MEMORY_OBJECTS,
        dtype,
        mem_dev,
    )

    # Disjoint block IDs for D2H and H2D
    rng_d2h = random.Random(42)
    block_ids_d2h = rng_d2h.sample(range(LARGE_BLOCK_NB), LARGE_BLOCK_TOTAL_BLOCKS)
    excluded = set(block_ids_d2h)
    available = [i for i in range(LARGE_BLOCK_NB) if i not in excluded]
    rng_h2d = random.Random(123)
    block_ids_h2d = rng_h2d.sample(available, LARGE_BLOCK_TOTAL_BLOCKS)

    # D2H: source -> mem_objects
    call_block_kernel(
        source_vllm,
        mem_objects,
        block_ids_d2h,
        FMT_VLLM_CS_HND,
        lmcache_native.TransferDirection.D2H,
        LARGE_BLOCK_NL,
        LARGE_BLOCK_NB,
        LARGE_BLOCK_BS,
        LARGE_BLOCK_NH,
        LARGE_BLOCK_CS,
        True,
        LARGE_BLOCK_TOKENS_PER_OBJECT,
    )
    torch_dev.synchronize()

    # H2D: mem_objects -> target
    call_block_kernel(
        target_vllm,
        mem_objects,
        block_ids_h2d,
        FMT_VLLM_CS_HND,
        lmcache_native.TransferDirection.H2D,
        LARGE_BLOCK_NL,
        LARGE_BLOCK_NB,
        LARGE_BLOCK_BS,
        LARGE_BLOCK_NH,
        LARGE_BLOCK_CS,
        True,
        LARGE_BLOCK_TOKENS_PER_OBJECT,
    )
    torch_dev.synchronize()

    # Verify: target[h2d_block] == source[d2h_block]
    for i in range(LARGE_BLOCK_TOTAL_BLOCKS):
        src_data = get_block_data(
            source_vllm,
            FMT_VLLM_CS_HND,
            LARGE_BLOCK_NL,
            LARGE_BLOCK_BS,
            LARGE_BLOCK_NH,
            block_ids_d2h[i],
        )
        tgt_data = get_block_data(
            target_vllm,
            FMT_VLLM_CS_HND,
            LARGE_BLOCK_NL,
            LARGE_BLOCK_BS,
            LARGE_BLOCK_NH,
            block_ids_h2d[i],
        )
        for layer_idx in range(LARGE_BLOCK_NL):
            assert torch.equal(src_data[layer_idx], tgt_data[layer_idx]), (
                f"Mismatch at block index {i}, layer {layer_idx}"
            )


def _assert_roundtrip(
    fmt, nl, nb, bs, nh, hs, mla, dtype, tok, n_obj, mem_dev=torch_device_type, skip=0
):
    dev, mdev = torch.device(torch_device_type), torch.device(mem_dev)
    n_blk = n_obj * (tok // bs)
    src = create_vllm_tensors(fmt, nl, nb, bs, nh, hs, dtype, dev)
    dst = create_zero_vllm_tensors(fmt, nl, nb, bs, nh, hs, dtype, dev)
    mem = create_memory_objects(1 if mla else 2, nl, tok, nh * hs, n_obj, dtype, mdev)
    d2h_ids, h2d_ids = list(range(n_blk)), list(range(n_blk, 2 * n_blk))
    for ts, ids, dr in (
        (src, d2h_ids, lmcache_native.TransferDirection.D2H),
        (dst, h2d_ids, lmcache_native.TransferDirection.H2D),
    ):
        call_block_kernel(ts, mem, ids, fmt, dr, nl, nb, bs, nh, hs, mla, tok, skip)
    torch_dev.synchronize()
    for i in range(skip):
        for blk in get_block_data(dst, fmt, nl, bs, nh, h2d_ids[i]):
            assert blk.view(torch.uint8).sum().item() == 0
    for i in range(skip, n_blk):
        s_b = get_block_data(src, fmt, nl, bs, nh, d2h_ids[i])
        t_b = get_block_data(dst, fmt, nl, bs, nh, h2d_ids[i])
        for l_idx in range(nl):
            assert torch.equal(s_b[l_idx], t_b[l_idx])


_BF16, _FP8, _U8, _DEV = (
    torch.bfloat16,
    torch.float8_e4m3fn,
    torch.uint8,
    torch_device_type,
)


@pytest.mark.parametrize(
    "cfg",
    [
        (FMT_NORMAL_HND, 2, 32, 16, 40, 64, False, _BF16, 64, 2, _DEV, 0),
        (FMT_MLA, 2, 300, 1, 1, 576, True, _FP8, 32, 4, _DEV, 19),
        (FMT_SGLANG_COMPONENT, 2, 300, 1, 2, 128, True, _FP8, 32, 4, _DEV, 19),
        (FMT_NORMAL_HND, 2, 300, 1, 2, 128, False, _FP8, 32, 4, _DEV, 19),
        (FMT_SGLANG_COMPONENT, 2, 8, 1, 1, 262144, True, _U8, 1, 4, _DEV, 0),
        (FMT_SGLANG_COMPONENT, 2, 8, 1, 1, 262144, True, _U8, 1, 4, "cpu", 0),
        (FMT_NORMAL_HND, 2, 8, 1, 2, 4096, False, _BF16, 1, 4, _DEV, 0),
        (FMT_NORMAL_HND, 2, 8, 1, 2, 4096, False, _BF16, 1, 4, "cpu", 0),
    ],
    ids=[
        "hnd_nh40",
        "bs1_mla_fp8_skip19",
        "bs1_nhd_fp8_skip19",
        "bs1_hnd_fp8_skip19",
        "mamba_256k_gpu",
        "mamba_256k_cpu",
        "large_hs_hnd_gpu",
        "large_hs_hnd_cpu",
    ],
)
def test_block_transfer_geometry_and_tile_edges(cfg):
    """Cover nh>32 HND, bs=1 cross-obj packing + mid-CTA skip, and 32KiB tiles."""
    _assert_roundtrip(*cfg)


@pytest.mark.parametrize(
    "fmt,bs,hs,stride",
    [
        (FMT_VLLM_CS_HND, 32, 584, 116928),  # SWA uint2
        (FMT_VLLM_CS_NHD, 16, 128, 2056),  # 8B -> uint2
        (FMT_VLLM_CS_NHD, 16, 128, 2052),  # 4B -> uint32_t
        (FMT_VLLM_CS_NHD, 16, 128, 2050),  # 2B -> uint16_t
    ],
    ids=["swa_hs584_uint2", "stride_8b_uint2", "stride_4b_u32", "stride_2b_u16"],
)
def test_block_transfer_uint2_and_padded_stride_sentinel(fmt, bs, hs, stride):
    """Verify uint2 streaming, stride-alignment guard, and 0x5A gap sentinel."""
    dev = torch.device(torch_device_type)
    nl, nb, nh, tok, n_obj = 2, 16, 1, bs * 2, 2
    n_blk, tight, sent = n_obj * 2, bs * nh * hs, 0x5A
    src, dst = [
        [torch.full((nb, stride), sent, dtype=_U8, device=dev) for _ in range(nl)]
        for _ in range(2)
    ]
    for s, d in zip(src, dst, strict=True):
        s[:, :tight] = torch.randint(0, 256, (nb, tight), dtype=_U8, device=dev)
        d[:, :tight] = 0
    mem = [torch.zeros((1, nl, tok, nh * hs), dtype=_U8, device=dev) for _ in range(2)]
    d2h_ids, h2d_ids = list(range(n_blk)), list(range(n_blk, 2 * n_blk))
    for ts, ids, dr in (
        (src, d2h_ids, lmcache_native.TransferDirection.D2H),
        (dst, h2d_ids, lmcache_native.TransferDirection.H2D),
    ):
        call_block_kernel(
            ts, mem, ids, fmt, dr, nl, nb, bs, nh, hs, True, tok, 0, stride
        )
    torch_dev.synchronize()
    for l_idx in range(nl):
        assert torch.all(dst[l_idx][:, tight:] == sent)
        for i in range(n_blk):
            assert torch.equal(
                src[l_idx][d2h_ids[i], :tight], dst[l_idx][h2d_ids[i], :tight]
            )


def test_block_transfer_blocked_scale_roundtrip():
    """Verify NL_X_NB_BSV_BSS blocked-scale D2H/H2D roundtrip via block kernel."""
    dev = torch.device(torch_device_type)
    nl, nb, bs, nh, hs, tok, n_obj = 2, 16, 64, 1, 132, 128, 2
    vbytes, n_blk = hs - 4, n_obj * 2
    src = [
        torch.randint(0, 256, (nb, bs * hs), dtype=_U8, device=dev) for _ in range(nl)
    ]
    dst = [torch.zeros((nb, bs * hs), dtype=_U8, device=dev) for _ in range(nl)]
    mem = [torch.zeros((1, nl, tok, hs), dtype=_U8, device=dev) for _ in range(n_obj)]
    d2h_ids, h2d_ids = list(range(n_blk)), list(range(n_blk, 2 * n_blk))
    for ts, ids, dr in (
        (src, d2h_ids, lmcache_native.TransferDirection.D2H),
        (dst, h2d_ids, lmcache_native.TransferDirection.H2D),
    ):
        call_block_kernel(
            ts, mem, ids, FMT_BLOCKED_SCALE, dr, nl, nb, bs, nh, hs, True, tok
        )
        torch_dev.synchronize()
    for i, blk_id in enumerate(d2h_ids):
        obj_idx, loc_b = i // 2, i % 2
        for l_idx in range(nl):
            fb = src[l_idx][blk_id]
            exp = torch.cat(
                [fb[: bs * vbytes].view(bs, vbytes), fb[bs * vbytes :].view(bs, 4)],
                dim=1,
            )
            assert torch.equal(
                mem[obj_idx][0, l_idx, loc_b * bs : (loc_b + 1) * bs], exp
            )
            assert torch.equal(fb, dst[l_idx][h2d_ids[i]])
