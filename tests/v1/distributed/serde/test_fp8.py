# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for Fp8QuantizationSerializer / Fp8QuantizationDeserializer.

These tests use BytesBufferMemoryObj and TensorMemoryObj directly so they
do not need an BaseL1Manager or GPU; they verify the pure transform logic.
"""

# Standard
from dataclasses import dataclass
from typing import Optional
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.attn_window import GroupKind
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.serde.base import ObjectGroupKindResolver, SerdeConfig
from lmcache.v1.distributed.serde.factory import create_serde_processor
from lmcache.v1.distributed.serde.fp8 import (
    Fp8QuantizationDeserializer,
    Fp8QuantizationSerializer,
)
from lmcache.v1.distributed.serde.hybrid_utils import (
    RECURRENT_STATE_FRAME_HEADER_NBYTES,
    RECURRENT_STATE_FRAME_MAGIC,
    RECURRENT_STATE_FRAME_VERSION,
)
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)

_TEST_KEY = ObjectKey(chunk_hash=b"\x00" * 32, model_name="test", kv_rank=0)

# Every byte value, so the NaN and signed-zero codes are covered too.
_ALL_BYTES = torch.arange(256, dtype=torch.uint8)
_ONE_BYTE_KV_DTYPES = ("uint8", "float8_e4m3fn", "float8_e5m2")
_FP8_FORMATS = ("float8_e4m3fn", "float8_e5m2")
_WIDE_KV_DTYPES = ("float16", "bfloat16", "float32")

# Exact in every dtype above; bytes hand-checked against the fp8 bit layouts.
_QUANT_VALUES = [0.0, -0.0, 0.5, 1.0, -2.0, 448.0]
_QUANT_BYTES = {
    "float8_e4m3fn": [0x00, 0x80, 0x30, 0x38, 0xC0, 0x7E],
    "float8_e5m2": [0x00, 0x80, 0x38, 0x3C, 0xC0, 0x5F],
}


def _torch_dtype(name: str) -> torch.dtype:
    """Return ``torch.<name>``, skipping the test if this torch lacks it."""
    dtype = getattr(torch, name, None)
    if dtype is None:
        pytest.skip(f"torch {torch.__version__} has no {name}")
    return dtype


@dataclass
class _FakeMemoryObj:
    """Minimal stand-in exposing the ``.tensor`` attribute used by fp8 serde."""

    tensor: Optional[torch.Tensor]


# =============================================================================
# estimate_serialized_size
# =============================================================================


def test_estimate_serialized_size_single_group() -> None:
    """Estimate is exactly num_elements bytes (1 byte/elem, no margin)."""
    serializer = Fp8QuantizationSerializer()
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([2, 4, 256, 128])],
        dtypes=[torch.bfloat16],
    )
    numel = 2 * 4 * 256 * 128
    assert serializer.estimate_serialized_size(layout) == numel


def test_estimate_serialized_size_multi_group() -> None:
    """Multi-group layouts sum element counts across groups."""
    serializer = Fp8QuantizationSerializer()
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([4, 8]), torch.Size([16])],
        dtypes=[torch.bfloat16, torch.float16],
    )
    numel = 32 + 16
    assert serializer.estimate_serialized_size(layout) == numel


# =============================================================================
# serialize / deserialize round-trip
# =============================================================================


def test_roundtrip_bfloat16_preserves_structure() -> None:
    """Values survive fp8 round-trip with high correlation."""
    shape = torch.Size([2, 4, 64, 128])
    original = torch.randn(
        shape, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(0)
    )
    src = _FakeMemoryObj(tensor=original.clone())

    # fp8 = 1 byte/elem; temp buffer is plain uint8.
    temp = _FakeMemoryObj(tensor=torch.zeros(original.numel(), dtype=torch.uint8))

    serializer = Fp8QuantizationSerializer()
    n = serializer.serialize(src, temp, _TEST_KEY)  # type: ignore[arg-type]
    assert n == original.numel()

    # Round-trip: deserialize into a fresh buffer with the original shape.
    recovered = _FakeMemoryObj(tensor=torch.zeros(shape, dtype=torch.bfloat16))
    Fp8QuantizationDeserializer().deserialize(temp, recovered, _TEST_KEY)  # type: ignore[arg-type]

    assert recovered.tensor is not None
    corr = torch.corrcoef(
        torch.stack([recovered.tensor.float().flatten(), original.float().flatten()])
    )[0, 1].item()
    assert corr > 0.99, f"fp8 round-trip correlation too low: {corr:.4f}"


def test_roundtrip_fp8_kv_cache_is_byte_exact() -> None:
    """An fp8 KV cache (uint8 codes, as vLLM stores it) round-trips unchanged."""
    shape = torch.Size([2, 4, 64, 128])
    original = torch.randint(
        0, 256, shape, dtype=torch.uint8, generator=torch.Generator().manual_seed(0)
    )
    src = _FakeMemoryObj(tensor=original.clone())
    temp = _FakeMemoryObj(tensor=torch.zeros(original.numel(), dtype=torch.uint8))

    n = Fp8QuantizationSerializer().serialize(src, temp, _TEST_KEY)  # type: ignore[arg-type]
    assert n == original.numel()

    recovered = _FakeMemoryObj(tensor=torch.zeros(shape, dtype=torch.uint8))
    Fp8QuantizationDeserializer().deserialize(temp, recovered, _TEST_KEY)  # type: ignore[arg-type]

    assert recovered.tensor is not None
    assert torch.equal(recovered.tensor, original)


@pytest.mark.parametrize("fp8_format", _FP8_FORMATS)
@pytest.mark.parametrize("kv_dtype", _ONE_BYTE_KV_DTYPES)
def test_serialize_one_byte_kv_copies_every_byte(
    kv_dtype: str, fp8_format: str
) -> None:
    """A 1-byte KV cache is stored verbatim whatever fp8 format is configured."""
    src = _FakeMemoryObj(tensor=_ALL_BYTES.reshape(16, 16).view(_torch_dtype(kv_dtype)))
    dst = _FakeMemoryObj(tensor=torch.zeros(256, dtype=torch.uint8))

    serializer = Fp8QuantizationSerializer(_torch_dtype(fp8_format))
    n = serializer.serialize(src, dst, _TEST_KEY)  # type: ignore[arg-type]

    assert n == 256
    assert dst.tensor is not None
    assert torch.equal(dst.tensor, _ALL_BYTES)


@pytest.mark.parametrize("fp8_format", _FP8_FORMATS)
@pytest.mark.parametrize("kv_dtype", _ONE_BYTE_KV_DTYPES)
def test_deserialize_one_byte_kv_restores_every_byte(
    kv_dtype: str, fp8_format: str
) -> None:
    """Stored bytes land in a 1-byte KV cache unchanged, bit for bit."""
    src = _FakeMemoryObj(tensor=_ALL_BYTES.clone())
    dst = _FakeMemoryObj(
        tensor=torch.zeros(16, 16, dtype=torch.uint8).view(_torch_dtype(kv_dtype))
    )

    deserializer = Fp8QuantizationDeserializer(_torch_dtype(fp8_format))
    deserializer.deserialize(src, dst, _TEST_KEY)  # type: ignore[arg-type]

    assert dst.tensor is not None
    assert torch.equal(dst.tensor.view(torch.uint8).flatten(), _ALL_BYTES)


@pytest.mark.parametrize("fp8_format", _FP8_FORMATS)
@pytest.mark.parametrize("kv_dtype", _WIDE_KV_DTYPES)
def test_serialize_wide_kv_quantizes_to_fp8(kv_dtype: str, fp8_format: str) -> None:
    """fp16/bf16/fp32 KV caches are still cast to the configured fp8 format."""
    src = _FakeMemoryObj(
        tensor=torch.tensor(_QUANT_VALUES, dtype=_torch_dtype(kv_dtype))
    )
    dst = _FakeMemoryObj(tensor=torch.zeros(len(_QUANT_VALUES), dtype=torch.uint8))

    serializer = Fp8QuantizationSerializer(_torch_dtype(fp8_format))
    n = serializer.serialize(src, dst, _TEST_KEY)  # type: ignore[arg-type]

    assert n == len(_QUANT_VALUES)
    assert dst.tensor is not None
    assert dst.tensor.tolist() == _QUANT_BYTES[fp8_format]


@pytest.mark.parametrize("fp8_format", _FP8_FORMATS)
@pytest.mark.parametrize("kv_dtype", _WIDE_KV_DTYPES)
def test_deserialize_wide_kv_dequantizes_from_fp8(
    kv_dtype: str, fp8_format: str
) -> None:
    """fp8 bytes are cast back to the fp16/bf16/fp32 destination's values."""
    src = _FakeMemoryObj(
        tensor=torch.tensor(_QUANT_BYTES[fp8_format], dtype=torch.uint8)
    )
    dst = _FakeMemoryObj(
        tensor=torch.zeros(len(_QUANT_VALUES), dtype=_torch_dtype(kv_dtype))
    )

    deserializer = Fp8QuantizationDeserializer(_torch_dtype(fp8_format))
    deserializer.deserialize(src, dst, _TEST_KEY)  # type: ignore[arg-type]

    # Compare bits so -0.0 must come back as -0.0.
    expected = torch.tensor(_QUANT_VALUES, dtype=_torch_dtype(kv_dtype))
    assert dst.tensor is not None
    assert torch.equal(dst.tensor.view(torch.uint8), expected.view(torch.uint8))


def test_serialize_raises_on_missing_tensor() -> None:
    """A MemoryObj without ``.tensor`` is rejected rather than silently no-op'd."""
    serializer = Fp8QuantizationSerializer()
    src = _FakeMemoryObj(tensor=None)
    dst = _FakeMemoryObj(tensor=torch.zeros(4, dtype=torch.uint8))
    with pytest.raises(ValueError):
        serializer.serialize(src, dst, _TEST_KEY)  # type: ignore[arg-type]


def test_deserialize_raises_on_missing_tensor() -> None:
    deserializer = Fp8QuantizationDeserializer()
    src = _FakeMemoryObj(tensor=torch.zeros(4, dtype=torch.uint8))
    dst = _FakeMemoryObj(tensor=None)
    with pytest.raises(ValueError):
        deserializer.deserialize(src, dst, _TEST_KEY)  # type: ignore[arg-type]


# =============================================================================
# Hybrid recurrent-state (Mamba / GDN) routing by object group kind
# =============================================================================

_ATTN_GROUP = 0
_RECURRENT_GROUP = 1


def _group_kind(key: ObjectKey) -> GroupKind | None:
    """Resolver for a model whose group 0 is attention and group 1 recurrent."""
    kinds: dict[int, GroupKind] = {
        _ATTN_GROUP: "attention",
        _RECURRENT_GROUP: "recurrent",
    }
    return kinds.get(key.object_group_id)


def _key(object_group_id: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=b"\x01" * 32,
        model_name="hybrid",
        kv_rank=0,
        object_group_id=object_group_id,
    )


def _codec_pair(
    resolver: ObjectGroupKindResolver | None = _group_kind,
) -> tuple[Fp8QuantizationSerializer, Fp8QuantizationDeserializer]:
    serializer = Fp8QuantizationSerializer()
    deserializer = Fp8QuantizationDeserializer()
    if resolver is not None:
        serializer.set_object_group_kind_resolver(resolver)
        deserializer.set_object_group_kind_resolver(resolver)
    return serializer, deserializer


class _MultiTensorRecurrentObj:
    """Stand-in mimicking a multi-tensor ``TensorMemoryObj`` for SGLang Mamba
    state where ``.tensor`` would raise ``RuntimeError`` on reshape."""

    def __init__(
        self,
        raw_data: torch.Tensor,
        shapes: list[torch.Size],
        dtypes: list[torch.dtype],
    ) -> None:
        self.raw_data = raw_data
        self._shapes = shapes
        self._dtypes = dtypes
        self._size = sum(
            s.numel() * d.itemsize for s, d in zip(shapes, dtypes, strict=False)
        )

    def get_shapes(self) -> list[torch.Size]:
        return self._shapes

    def get_dtypes(self) -> list[torch.dtype]:
        return self._dtypes

    def get_size(self) -> int:
        return self._size

    @property
    def tensor(self) -> torch.Tensor:
        raise RuntimeError(
            f"shape '{list(self._shapes[0])}' is invalid for multi-tensor buffer"
        )


def _recurrent_roundtrip(
    shapes: list[torch.Size], dtypes: list[torch.dtype]
) -> tuple[torch.Tensor, _MultiTensorRecurrentObj, int]:
    """Serialize random recurrent state of a recurrent group, then restore it.

    Returns:
        The source raw bytes, the restored object and the bytes written.
    """
    layout = MemoryLayoutDesc(shapes=shapes, dtypes=dtypes)
    raw = torch.cat(
        [
            (torch.randn(shape, dtype=dtype) * 1e-4).view(torch.uint8).flatten()
            for shape, dtype in zip(shapes, dtypes, strict=True)
        ]
    )
    serializer, deserializer = _codec_pair()
    buf_bytes = serializer.estimate_serialized_size_for_key(
        layout, _key(_RECURRENT_GROUP)
    )
    temp = _FakeMemoryObj(tensor=torch.zeros(buf_bytes, dtype=torch.uint8))
    src = _MultiTensorRecurrentObj(raw.clone(), shapes, dtypes)
    written = serializer.serialize(src, temp, _key(_RECURRENT_GROUP))  # type: ignore[arg-type]
    dst = _MultiTensorRecurrentObj(torch.zeros_like(raw), shapes, dtypes)
    deserializer.deserialize(temp, dst, _key(_RECURRENT_GROUP))  # type: ignore[arg-type]
    return raw, dst, written


@pytest.mark.parametrize(
    "shapes,dtypes",
    [
        # Multi-tensor conv (BF16) + SSM (FP32) state.
        (
            [torch.Size([1, 4, 1, 64]), torch.Size([1, 4, 1, 256])],
            [torch.bfloat16, torch.float32],
        ),
        # Single-tensor FP32 SSM state.
        ([torch.Size([1, 4, 1, 256])], [torch.float32]),
    ],
)
def test_fp8_recurrent_group_is_framed_and_bit_exact(
    shapes: list[torch.Size], dtypes: list[torch.dtype]
) -> None:
    """A recurrent object group is stored verbatim (no unscaled FP8 cast)
    behind the frame header, without touching the multi-tensor ``.tensor``."""
    raw, dst, written = _recurrent_roundtrip(shapes, dtypes)

    assert written == RECURRENT_STATE_FRAME_HEADER_NBYTES + raw.numel()
    assert torch.equal(dst.raw_data, raw)


@pytest.mark.parametrize(
    "shape",
    [
        torch.Size([2, 4, 1, 256]),  # LMCache [2, L, T=1, D]
        torch.Size([1, 8, 1, 256]),  # SGLang separate-K/V [1, 2*L, T=1, D]
    ],
)
@pytest.mark.parametrize("with_resolver", [True, False])
def test_fp8_single_token_attention_kv_is_fp8_quantized(
    shape: torch.Size, with_resolver: bool
) -> None:
    """Single-token attention KV shares the recurrent ``T == 1`` geometry but
    belongs to an attention group, so it stays on the 1-byte FP8 path."""
    layout = MemoryLayoutDesc(shapes=[shape], dtypes=[torch.float32])
    serializer, deserializer = _codec_pair(_group_kind if with_resolver else None)
    key = _key(_ATTN_GROUP)

    assert serializer.estimate_serialized_size_for_key(layout, key) == shape.numel()

    kv = torch.randn(shape, dtype=torch.float32)
    temp = _FakeMemoryObj(tensor=torch.zeros(shape.numel(), dtype=torch.uint8))
    written = serializer.serialize(_FakeMemoryObj(tensor=kv), temp, key)  # type: ignore[arg-type]
    expected = kv.to(torch.float8_e4m3fn).view(torch.uint8).flatten()
    assert written == shape.numel()
    assert torch.equal(temp.tensor, expected)

    dst = _FakeMemoryObj(tensor=torch.zeros(shape, dtype=torch.float32))
    deserializer.deserialize(temp, dst, key)  # type: ignore[arg-type]
    assert torch.equal(dst.tensor, kv.to(torch.float8_e4m3fn).to(torch.float32))


def test_fp8_routes_identical_layouts_by_group_kind() -> None:
    """The same ``[1, L, 1, E]`` FP32 layout is sized as framed raw bytes for a
    recurrent group and as one FP8 byte per element for an attention group."""
    shape = torch.Size([1, 4, 1, 256])
    layout = MemoryLayoutDesc(shapes=[shape], dtypes=[torch.float32])
    serializer, _ = _codec_pair()

    assert serializer.estimate_serialized_size_for_key(
        layout, _key(_RECURRENT_GROUP)
    ) == (RECURRENT_STATE_FRAME_HEADER_NBYTES + shape.numel() * 4)
    assert (
        serializer.estimate_serialized_size_for_key(layout, _key(_ATTN_GROUP))
        == shape.numel()
    )


def _legacy_fp8_entry(ssm: torch.Tensor, buf_bytes: int) -> _FakeMemoryObj:
    """An L2 entry as the pre-frame codec wrote it: one unscaled FP8 byte per
    element, loaded into a temp buffer of ``buf_bytes``."""
    legacy = ssm.to(torch.float8_e4m3fn).view(torch.uint8).flatten()
    buf = torch.zeros(buf_bytes, dtype=torch.uint8)
    buf[: legacy.numel()] = legacy
    return _FakeMemoryObj(tensor=buf)


def test_fp8_legacy_one_byte_recurrent_entry_is_rejected() -> None:
    """A legacy FP8-cast FP32 recurrent entry is rejected (a load miss), never
    restored as four-byte state, and leaves the destination untouched."""
    shape = torch.Size([1, 4, 1, 256])
    layout = MemoryLayoutDesc(shapes=[shape], dtypes=[torch.float32])
    serializer, deserializer = _codec_pair()
    buf_bytes = serializer.estimate_serialized_size_for_key(
        layout, _key(_RECURRENT_GROUP)
    )
    ssm = torch.randn(shape, dtype=torch.float32)
    sentinel = torch.full((shape.numel() * 4,), 0xAB, dtype=torch.uint8)
    dst = _MultiTensorRecurrentObj(sentinel.clone(), [shape], [torch.float32])

    with pytest.raises(ValueError, match="legacy"):
        deserializer.deserialize(
            _legacy_fp8_entry(ssm, buf_bytes),  # type: ignore[arg-type]
            dst,  # type: ignore[arg-type]
            _key(_RECURRENT_GROUP),
        )
    assert torch.equal(dst.raw_data, sentinel)


def test_fp8_recurrent_frame_of_other_version_is_rejected() -> None:
    """A frame from a different format version is rejected, not decoded."""
    shape = torch.Size([1, 4, 1, 256])
    layout = MemoryLayoutDesc(shapes=[shape], dtypes=[torch.float32])
    serializer, deserializer = _codec_pair()
    key = _key(_RECURRENT_GROUP)
    raw = torch.randn(shape, dtype=torch.float32).view(torch.uint8).flatten()
    temp = _FakeMemoryObj(
        tensor=torch.zeros(
            serializer.estimate_serialized_size_for_key(layout, key),
            dtype=torch.uint8,
        )
    )
    src = _MultiTensorRecurrentObj(raw.clone(), [shape], [torch.float32])
    serializer.serialize(src, temp, key)  # type: ignore[arg-type]
    assert temp.tensor is not None
    temp.tensor[len(RECURRENT_STATE_FRAME_MAGIC)] = RECURRENT_STATE_FRAME_VERSION + 1

    dst = _MultiTensorRecurrentObj(torch.zeros_like(raw), [shape], [torch.float32])
    with pytest.raises(ValueError):
        deserializer.deserialize(temp, dst, key)  # type: ignore[arg-type]


def test_fp8_truncated_recurrent_frame_in_padded_buffer_is_rejected() -> None:
    """A load temp whose logical size ends mid-payload is rejected (a load
    miss) even though its allocation continues with stale bytes that would
    fill the frame: only the logical bytes are read, and the destination is
    left untouched."""
    shape = torch.Size([1, 4, 1, 256])
    layout = MemoryLayoutDesc(shapes=[shape], dtypes=[torch.float32])
    key = _key(_RECURRENT_GROUP)
    serializer, deserializer = _codec_pair()
    frame_nbytes = serializer.estimate_serialized_size_for_key(layout, key)
    raw = torch.randn(shape, dtype=torch.float32).view(torch.uint8).flatten()
    allocation = torch.zeros(frame_nbytes, dtype=torch.uint8)
    serializer.serialize(
        _MultiTensorRecurrentObj(raw.clone(), [shape], [torch.float32]),  # type: ignore[arg-type]
        _FakeMemoryObj(tensor=allocation),  # type: ignore[arg-type]
        key,
    )
    # The entry ends halfway through the payload; the rest of the allocation
    # holds stale, non-zero bytes from an earlier use.
    logical_nbytes = RECURRENT_STATE_FRAME_HEADER_NBYTES + raw.numel() // 2
    allocation[logical_nbytes:] = 0xCD
    src = TensorMemoryObj(
        allocation,
        MemoryObjMetadata(
            shape=torch.Size([logical_nbytes]),
            dtype=torch.uint8,
            address=0,
            phy_size=frame_nbytes,
            ref_count=1,
            fmt=MemoryFormat.BINARY_BUFFER,
        ),
        parent_allocator=None,
    )
    assert src.get_size() == logical_nbytes
    sentinel = torch.full((raw.numel(),), 0xAB, dtype=torch.uint8)
    dst = _MultiTensorRecurrentObj(sentinel.clone(), [shape], [torch.float32])

    with pytest.raises(ValueError, match="too small"):
        deserializer.deserialize(src, dst, key)  # type: ignore[arg-type]
    assert torch.equal(dst.raw_data, sentinel)


def test_fp8_recurrent_frame_is_rejected_when_group_kind_is_lost() -> None:
    """If the resolver loses a group's kind between store and decode (its last
    worker unregistered), the frame is rejected rather than decoded as FP8
    values, and the destination is left untouched."""
    shape = torch.Size([1, 4, 1, 256])
    layout = MemoryLayoutDesc(shapes=[shape], dtypes=[torch.float32])
    key = _key(_RECURRENT_GROUP)
    serializer, _ = _codec_pair()
    _, deserializer = _codec_pair(lambda _key: None)
    raw = torch.randn(shape, dtype=torch.float32).view(torch.uint8).flatten()
    temp = _FakeMemoryObj(
        tensor=torch.zeros(
            serializer.estimate_serialized_size_for_key(layout, key),
            dtype=torch.uint8,
        )
    )
    serializer.serialize(
        _MultiTensorRecurrentObj(raw.clone(), [shape], [torch.float32]),  # type: ignore[arg-type]
        temp,  # type: ignore[arg-type]
        key,
    )
    # Single-tensor state: the FP8 attention path could decode it "successfully".
    sentinel = torch.full(shape, 7.0, dtype=torch.float32)
    dst = _FakeMemoryObj(tensor=sentinel.clone())

    with pytest.raises(ValueError, match="no registered kind"):
        deserializer.deserialize(temp, dst, key)  # type: ignore[arg-type]
    assert torch.equal(dst.tensor, sentinel)


def test_async_fp8_sizes_mixed_batch_and_fails_legacy_load() -> None:
    """Through ``AsyncSerdeProcessor``: a batch mixing groups gets a buffer that
    fits its largest member, and a legacy recurrent entry fails the
    deserialize task (reported to the L2 wrapper as a load miss)."""
    shape = torch.Size([1, 4, 1, 256])
    layout = MemoryLayoutDesc(shapes=[shape], dtypes=[torch.float32])
    processor = create_serde_processor(SerdeConfig(type="fp8"))
    processor.set_object_group_kind_resolver(_group_kind)
    try:
        framed = RECURRENT_STATE_FRAME_HEADER_NBYTES + shape.numel() * 4
        assert (
            processor.estimate_serialized_size_for_keys(layout, [_key(_ATTN_GROUP)])
            == shape.numel()
        )
        assert (
            processor.estimate_serialized_size_for_keys(
                layout, [_key(_ATTN_GROUP), _key(_RECURRENT_GROUP)]
            )
            == framed
        )

        ssm = torch.randn(shape, dtype=torch.float32)
        dst = _MultiTensorRecurrentObj(
            torch.zeros(shape.numel() * 4, dtype=torch.uint8), [shape], [torch.float32]
        )
        task = processor.submit_deserialize(
            [_legacy_fp8_entry(ssm, framed)],  # type: ignore[list-item]
            [dst],  # type: ignore[list-item]
            [_key(_RECURRENT_GROUP)],
        )
        result = None
        for _ in range(500):
            result = processor.query_deserialize_result(task)
            if result is not None:
                break
            time.sleep(0.01)
        assert result is False
    finally:
        processor.close()
