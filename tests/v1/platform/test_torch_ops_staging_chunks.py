# SPDX-License-Identifier: Apache-2.0
"""The torch block kernel on a cache context's staging tensors.

The LMCache-driven transfer hands the kernel the paged KV as an address
table and each chunk as a typed view of the staging buffer, shaped
``[kv_size, NL, tokens, hidden]`` on the KV's own device. The CUDA cases
are the ones a host read of device memory would crash.
"""

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.common.ops_types import PageBufferShapeDesc
from lmcache.v1.common.utils import make_page_buffer_shape_desc
from lmcache.v1.platform import torch_ops
import lmcache.lmcache_native as lmcache_native

D2H = lmcache_native.TransferDirection.D2H
H2D = lmcache_native.TransferDirection.H2D
FUSED = lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_TWO_HS
MLA = lmcache_native.EngineKVFormat.NL_X_NB_BS_HS
SPLIT = lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS

NUM_LAYERS = 3
NUM_BLOCKS = 10
BLOCK_SIZE = 4
BLOCKS_PER_CHUNK = 4
CHUNK_TOKENS = BLOCK_SIZE * BLOCKS_PER_CHUNK
DTYPE = torch.bfloat16
SENTINEL = 7.0
# Two chunks' worth of blocks, out of order; blocks 8 and 9 are never named.
BLOCK_IDS = [5, 1, 6, 2, 0, 7, 3, 4]

# Per format: one paged layer's shape and the axis its blocks are on.
LAYER_SHAPES: dict[lmcache_native.EngineKVFormat, tuple[tuple[int, ...], int]] = {
    # Registered with the K/V pair split out: [NB, BS, NH, 2, HS].
    FUSED: ((NUM_BLOCKS, BLOCK_SIZE, 2, 2, 8), 0),
    MLA: ((NUM_BLOCKS, BLOCK_SIZE, 24), 0),
    SPLIT: ((2, NUM_BLOCKS, BLOCK_SIZE, 2, 8), 1),
}

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.cuda,
            pytest.mark.skipif(
                not (torch_dev.is_available() and torch_device_type == "cuda"),
                reason="Requires CUDA backend",
            ),
        ],
    ),
]
FORMATS = [
    pytest.param(FUSED, id="fused"),
    pytest.param(MLA, id="mla"),
    pytest.param(SPLIT, id="split"),
]


def _layers(
    engine_kv_format: lmcache_native.EngineKVFormat, device: str, random: bool
) -> list[torch.Tensor]:
    """Paged layers of ``engine_kv_format``: random, or all ``SENTINEL``."""
    shape, _ = LAYER_SHAPES[engine_kv_format]
    return [
        (torch.randn(shape) if random else torch.full(shape, SENTINEL)).to(
            device=device, dtype=DTYPE
        )
        for _ in range(NUM_LAYERS)
    ]


def _shape_desc(
    layers: list[torch.Tensor], engine_kv_format: lmcache_native.EngineKVFormat
) -> PageBufferShapeDesc:
    return make_page_buffer_shape_desc(
        layers,
        engine_kv_format,
        layer_idx=0,
        num_layers_in_group=NUM_LAYERS,
        num_blocks=NUM_BLOCKS,
        block_size=BLOCK_SIZE,
    )


def _address_table(layers: list[torch.Tensor]) -> torch.Tensor:
    """Per-layer base addresses, as a cache context precomputes them."""
    return torch.tensor(
        [layer.data_ptr() for layer in layers],
        dtype=torch.int64,
        device=layers[0].device,
    )


def _staging(
    shape_desc: PageBufferShapeDesc, device: str, num_chunks: int
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """A flat staging buffer and its per-chunk kernel views.

    Returns:
        The uint8 buffer and one ``[kv_size, NL, tokens, hidden]`` view per
        chunk, laid out back to back like a cache context's staging slots.
    """
    chunk_shape = (
        shape_desc.kv_size,
        NUM_LAYERS,
        CHUNK_TOKENS,
        shape_desc.nh * shape_desc.hs,
    )
    chunk_bytes = torch.Size(chunk_shape).numel() * DTYPE.itemsize
    buffer = torch.zeros(num_chunks * chunk_bytes, dtype=torch.uint8, device=device)
    chunks = [
        buffer[index * chunk_bytes : (index + 1) * chunk_bytes]
        .view(DTYPE)
        .view(chunk_shape)
        for index in range(num_chunks)
    ]
    return buffer, chunks


def _block(
    layer: torch.Tensor, block_id: int, engine_kv_format: lmcache_native.EngineKVFormat
) -> torch.Tensor:
    """One block of ``layer`` as chunk rows ``[kv_size, block tokens, hidden]``."""
    _, block_axis = LAYER_SHAPES[engine_kv_format]
    block = layer.select(block_axis, block_id)
    planes = 2 if engine_kv_format == SPLIT else 1
    return block.reshape(planes, BLOCK_SIZE, -1).cpu()


def _chunk_rows(chunk: torch.Tensor, layer_idx: int, position: int) -> torch.Tensor:
    """The rows of ``chunk`` that block ``position`` of the chunk maps to."""
    start = position * BLOCK_SIZE
    return chunk[:, layer_idx, start : start + BLOCK_SIZE].cpu()


def _transfer(
    layers: list[torch.Tensor],
    chunks: list[torch.Tensor],
    direction: lmcache_native.TransferDirection,
    engine_kv_format: lmcache_native.EngineKVFormat,
    shape_desc: PageBufferShapeDesc,
    skip_prefix_n_blocks: int,
) -> None:
    device = layers[0].device
    torch_ops.multi_layer_block_kv_transfer(
        _address_table(layers),
        chunks,
        torch.tensor(BLOCK_IDS, device=device),
        device,
        direction,
        shape_desc,
        CHUNK_TOKENS,
        engine_kv_format,
        skip_prefix_n_blocks,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("engine_kv_format", FORMATS)
# 3 skips into the first chunk (a partial token slice), 4 skips it whole,
# 5 skips into the second.
@pytest.mark.parametrize("skip_prefix_n_blocks", [0, 3, 4, 5])
def test_retrieve_writes_only_the_blocks_that_are_not_skipped(
    device: str,
    engine_kv_format: lmcache_native.EngineKVFormat,
    skip_prefix_n_blocks: int,
) -> None:
    layers = _layers(engine_kv_format, device, random=False)
    shape_desc = _shape_desc(layers, engine_kv_format)
    _, chunks = _staging(shape_desc, device, num_chunks=2)
    for chunk in chunks:
        chunk.copy_(torch.randn(chunk.shape).to(DTYPE))

    _transfer(layers, chunks, H2D, engine_kv_format, shape_desc, skip_prefix_n_blocks)

    sentinel_block = torch.full_like(_block(layers[0], 0, engine_kv_format), SENTINEL)
    for layer_idx, layer in enumerate(layers):
        for index, block_id in enumerate(BLOCK_IDS):
            written = _block(layer, block_id, engine_kv_format)
            if index < skip_prefix_n_blocks:
                assert torch.equal(written, sentinel_block)
            else:
                staged = _chunk_rows(
                    chunks[index // BLOCKS_PER_CHUNK],
                    layer_idx,
                    index % BLOCKS_PER_CHUNK,
                )
                assert torch.equal(written, staged)
        for block_id in set(range(NUM_BLOCKS)) - set(BLOCK_IDS):
            assert torch.equal(
                _block(layer, block_id, engine_kv_format), sentinel_block
            )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("engine_kv_format", FORMATS)
def test_store_fills_the_staging_buffer_in_place(
    device: str, engine_kv_format: lmcache_native.EngineKVFormat
) -> None:
    layers = _layers(engine_kv_format, device, random=True)
    shape_desc = _shape_desc(layers, engine_kv_format)
    buffer, chunks = _staging(shape_desc, device, num_chunks=2)

    _transfer(layers, chunks, D2H, engine_kv_format, shape_desc, 0)

    # Read back through the buffer, not the views the kernel was handed.
    staged = buffer.view(DTYPE).view(2, *chunks[0].shape)
    for layer_idx, layer in enumerate(layers):
        for index, block_id in enumerate(BLOCK_IDS):
            assert torch.equal(
                _chunk_rows(
                    staged[index // BLOCKS_PER_CHUNK],
                    layer_idx,
                    index % BLOCKS_PER_CHUNK,
                ),
                _block(layer, block_id, engine_kv_format),
            )
