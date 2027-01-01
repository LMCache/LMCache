# SPDX-License-Identifier: Apache-2.0
"""Tests for the blocked, group-addressable accelerated-compression format.

Uses a zlib-based mock backend, so no accelerator is required.
"""

# Standard
import os
import time
import zlib

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.compress_adapters.backend import (
    AccelCompressBackend,
    create_compress_backend,
    get_registered_compress_backends,
    register_compress_backend,
)
from lmcache.v1.distributed.compress_adapters.blocked import (
    _HEADER,
    CodecInfo,
    compressed_offsets,
    pack_header,
    plan_blocks,
    read_codec_info,
    unpack_header,
)
from lmcache.v1.distributed.compress_adapters.serde import (
    AccelCompressDeserializer,
    AccelCompressSerdeProcessor,
    AccelCompressSerializer,
)
from lmcache.v1.memory_management import (
    BytesBufferMemoryObj,
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)

_KEY = ObjectKey(chunk_hash=b"blocked", model_name="m", kv_rank=0)


class ZlibBackend(AccelCompressBackend):
    """zlib-based mock satisfying AccelCompressBackend."""

    codec = "zlib"

    def compress(self, src: memoryview, dst: memoryview) -> int:
        out = zlib.compress(bytes(src), level=1)
        dst_cast = dst.cast("B") if dst.format != "B" else dst
        dst_cast[: len(out)] = out
        return len(out)

    def decompress(self, src: memoryview, dst: memoryview) -> int:
        out = zlib.decompress(bytes(src))
        dst_cast = dst.cast("B") if dst.format != "B" else dst
        dst_cast[: len(out)] = out
        return len(out)

    def max_compressed_length(self, src_size: int) -> int:
        return src_size + (src_size // 100) + 64

    def close(self) -> None:
        pass


class BoundedZlibBackend(ZlibBackend):
    """Mimics a codec that can only encode one bounded block per call.

    The blocked container must then split each group into bounded blocks and
    record every block's compressed size to decode it again.
    """

    def __init__(self, max_block: int) -> None:
        self._max_block = max_block

    @property
    def max_block_size(self) -> int | None:
        return self._max_block

    def compress(self, src: memoryview, dst: memoryview) -> int:
        if len(src) > self._max_block:
            raise AssertionError(
                f"serde submitted a {len(src)}-byte block, "
                f"over the {self._max_block}-byte limit"
            )
        return super().compress(src, dst)


def _obj(data: bytes) -> TensorMemoryObj:
    tensor = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    return _wrap(tensor)


def _empty(size: int) -> TensorMemoryObj:
    return _wrap(torch.zeros(size, dtype=torch.uint8))


def _wrap(tensor: torch.Tensor) -> TensorMemoryObj:
    metadata = MemoryObjMetadata(
        shape=torch.Size([tensor.numel()]),
        dtype=torch.uint8,
        address=0,
        phy_size=tensor.numel(),
        fmt=MemoryFormat.KV_2LTD,
        ref_count=1,
    )
    return TensorMemoryObj(tensor, metadata, parent_allocator=None)


def _roundtrip(data: bytes, num_groups: int, backend: AccelCompressBackend):
    serializer = AccelCompressSerializer(backend=backend, num_groups=num_groups)
    des = AccelCompressDeserializer(backend=backend)
    src = _obj(data)
    dst = _empty(len(data) * 2 + 8192)
    written = serializer.serialize(src, dst, _KEY)
    out = _empty(len(data))
    des.deserialize(_obj(bytes(dst.byte_array[:written])), out, _KEY)
    return bytes(out.byte_array), written


class TestBlockPlan:
    def test_groups_partition_the_buffer_exactly(self):
        plan = plan_blocks(1000, num_groups=4)
        assert plan.num_groups == 4
        covered = [plan.group_range(g) for g in range(plan.num_groups)]
        assert covered[0][0] == 0
        assert sum(length for _, length in covered) == 1000
        for (off, length), (next_off, _) in zip(covered, covered[1:], strict=False):
            assert off + length == next_off

    def test_blocks_never_straddle_a_group_boundary(self):
        plan = plan_blocks(1000, num_groups=4, max_block_size=99)
        for g in range(plan.num_groups):
            g_off, g_len = plan.group_range(g)
            for b in plan.group_blocks(g):
                b_off = plan.block_offsets[b]
                b_end = b_off + plan.block_lengths[b]
                assert g_off <= b_off < b_end <= g_off + g_len

    def test_block_size_respects_backend_limit(self):
        plan = plan_blocks(10_000, num_groups=2, max_block_size=1024)
        assert max(plan.block_lengths) <= 1024
        assert sum(plan.block_lengths) == 10_000

    def test_header_roundtrip(self):
        plan = plan_blocks(5000, num_groups=3, max_block_size=700)
        sizes = [10 + i for i in range(plan.num_blocks)]
        buf = memoryview(bytearray(plan.header_size))
        assert pack_header(buf, plan, sizes, "zlib", 3) == plan.header_size

        parsed, parsed_sizes = unpack_header(buf, "zlib")
        assert parsed == plan
        assert list(parsed_sizes) == sizes
        assert read_codec_info(buf) == CodecInfo("zlib", 3)

    def test_rejects_another_codec(self):
        plan = plan_blocks(100, num_groups=1)
        buf = memoryview(bytearray(plan.header_size))
        pack_header(buf, plan, [42], "zlib")
        assert unpack_header(buf)[0] == plan
        with pytest.raises(ValueError, match="codec 'zlib', not 'kv_zip'"):
            unpack_header(buf, "kv_zip")

    def test_rejects_an_unrecordable_codec(self):
        plan = plan_blocks(100, num_groups=1)
        buf = memoryview(bytearray(plan.header_size))
        for codec in ("", "ninechars"):
            with pytest.raises(ValueError, match="codec must be"):
                pack_header(buf, plan, [42], codec)

    def test_rejects_version_1(self):
        plan = plan_blocks(100, num_groups=1)
        buf = bytearray(plan.header_size)
        pack_header(memoryview(buf), plan, [42], "zlib")
        buf[4:6] = (1).to_bytes(2, "little")
        with pytest.raises(ValueError, match="unsupported format version 1"):
            unpack_header(memoryview(buf))

    def test_compressed_offsets_are_cumulative(self):
        plan = plan_blocks(300, num_groups=3)
        sizes = [7, 11, 13]
        offsets = compressed_offsets(plan, sizes)
        assert offsets[0] == plan.header_size
        assert offsets[1] == plan.header_size + 7
        assert offsets[2] == plan.header_size + 18

    def test_rejects_bad_magic(self):
        plan = plan_blocks(100, num_groups=1)
        buf = bytearray(plan.header_size)
        pack_header(memoryview(buf), plan, [42], "zlib")
        buf[0:4] = b"XXXX"
        with pytest.raises(ValueError, match="bad magic"):
            unpack_header(memoryview(buf))

    def test_rejects_truncated_buffer(self):
        with pytest.raises(ValueError, match="too small"):
            unpack_header(memoryview(bytearray(_HEADER.size - 1)))

    def test_rejects_invalid_group_index(self):
        plan = plan_blocks(100, num_groups=2)
        with pytest.raises(IndexError):
            plan.group_range(2)


class TestRoundtrip:
    @pytest.mark.parametrize("num_groups", [1, 2, 4, 7, 32])
    def test_roundtrip_preserves_data(self, num_groups):
        data = os.urandom(64 * 1024)
        out, _ = _roundtrip(data, num_groups, ZlibBackend())
        assert out == data

    def test_roundtrip_compressible_data_shrinks(self):
        data = b"\x00" * (256 * 1024)
        out, written = _roundtrip(data, 8, ZlibBackend())
        assert out == data
        assert written < len(data)

    def test_multi_block_roundtrip_over_the_backend_limit(self):
        """The case the old single-buffer split path could not decode."""
        backend = BoundedZlibBackend(max_block=1 << 20)
        data = os.urandom(3 * (1 << 20) + 12345)
        out, _ = _roundtrip(data, num_groups=4, backend=backend)
        assert out == data

    def test_single_group_still_splits_into_bounded_blocks(self):
        backend = BoundedZlibBackend(max_block=4096)
        data = os.urandom(50_000)
        out, _ = _roundtrip(data, num_groups=1, backend=backend)
        assert out == data

    def test_estimate_is_an_upper_bound(self):
        backend = ZlibBackend()
        serializer = AccelCompressSerializer(backend=backend, num_groups=4)
        data = os.urandom(48 * 1024)
        # Layout mirroring the real buffer: one uint8 tensor of len(data).
        layout = type(
            "L", (), {"shapes": [torch.Size([len(data)])], "dtypes": [torch.uint8]}
        )()
        estimate = serializer.estimate_serialized_size(layout)
        src = _obj(data)
        dst = _empty(estimate)
        assert serializer.serialize(src, dst, _KEY) <= estimate

    def test_rejects_num_groups_below_one(self):
        with pytest.raises(ValueError, match="num_groups"):
            AccelCompressSerializer(backend=ZlibBackend(), num_groups=0)


class TestGroupAddressing:
    def _prepare(self, data: bytes, num_groups: int):
        backend = ZlibBackend()
        serializer = AccelCompressSerializer(backend=backend, num_groups=num_groups)
        des = AccelCompressDeserializer(backend=backend)
        dst = _empty(len(data) * 2 + 8192)
        written = serializer.serialize(_obj(data), dst, _KEY)
        return des, _obj(bytes(dst.byte_array[:written]))

    def test_single_group_decodes_without_touching_others(self):
        data = os.urandom(40 * 1024)
        des, blob = self._prepare(data, num_groups=8)

        out = _empty(len(data))
        group = des.deserialize_group(blob, out, _KEY, 3)

        written = bytes(out.tensor.numpy().tobytes())
        assert (
            written[group.offset : group.offset + group.length]
            == (data[group.offset : group.offset + group.length])
        )
        # Everything outside the group is untouched.
        assert written[: group.offset] == b"\x00" * group.offset
        assert written[group.offset + group.length :] == b"\x00" * (
            len(data) - group.offset - group.length
        )

    def test_all_groups_in_any_order_reconstruct_the_object(self):
        data = os.urandom(40 * 1024)
        des, blob = self._prepare(data, num_groups=8)
        out = _empty(len(data))
        for g in reversed(range(des.group_count(blob))):
            des.deserialize_group(blob, out, _KEY, g)
        assert bytes(out.tensor.numpy().tobytes()) == data

    def test_group_count_matches_request(self):
        data = os.urandom(8192)
        des, blob = self._prepare(data, num_groups=8)
        assert des.group_count(blob) == 8


def _blobs(payloads: list[bytes], num_groups: int, backend: AccelCompressBackend):
    serializer = AccelCompressSerializer(backend=backend, num_groups=num_groups)
    blobs = []
    for data in payloads:
        dst = _empty(len(data) * 2 + 8192)
        written = serializer.serialize(_obj(data), dst, _KEY)
        blobs.append(_obj(bytes(dst.byte_array[:written])))
    return blobs


class TestSerializeToBytes:
    @pytest.mark.parametrize("num_groups", [1, 4])
    def test_matches_serialize(self, num_groups):
        serializer = AccelCompressSerializer(
            backend=BoundedZlibBackend(max_block=8192), num_groups=num_groups
        )
        data = os.urandom(50_000)
        dst = _empty(len(data) * 2 + 8192)
        written = serializer.serialize(_obj(data), dst, _KEY)

        payload = serializer.serialize_to_bytes(_obj(data))

        assert type(payload) is bytes
        assert payload == bytes(dst.byte_array[:written])

    def test_round_trips_from_bytes_sources(self):
        backend = ZlibBackend()
        serializer = AccelCompressSerializer(backend=backend, num_groups=4)
        des = AccelCompressDeserializer(backend)
        # Shrinking and then growing the input reuses, then regrows, the
        # scratch buffer.
        for size in (64 * 1024, 4096, 128 * 1024):
            data = os.urandom(size)
            payload = serializer.serialize_to_bytes(_obj(data))
            out = _empty(size)
            des.deserialize(BytesBufferMemoryObj(payload), out, _KEY)
            assert bytes(out.byte_array) == data


def _wait_serialize_result(processor, task_id) -> bool:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = processor.query_serialize_result(task_id)
        if result is not None:
            return result
        time.sleep(0.01)
    raise AssertionError("serialize task never completed")


def _wait_deserialize_result(processor, task_id) -> bool:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = processor.query_deserialize_result(task_id)
        if result is not None:
            return result
        time.sleep(0.01)
    raise AssertionError("deserialize task never completed")


class _FailingZlibBackend(ZlibBackend):
    def compress(self, src: memoryview, dst: memoryview) -> int:
        raise RuntimeError("compress failed")


class TestBytesProcessor:
    def _processor(self, backend: AccelCompressBackend):
        return AccelCompressSerdeProcessor(
            AccelCompressSerializer(backend=backend, num_groups=4),
            AccelCompressDeserializer(backend),
        )

    def test_serialized_bytes_decode(self):
        processor = self._processor(ZlibBackend())
        try:
            assert processor.supports_bytes_io
            payloads = [os.urandom(40 * 1024) for _ in range(2)]
            task_id, blobs = processor.submit_serialize_to_bytes(
                [_obj(d) for d in payloads], [_KEY, _KEY]
            )
            assert _wait_serialize_result(processor, task_id) is True
            assert len(blobs) == 2

            outs = [_empty(len(d)) for d in payloads]
            task_id = processor.submit_deserialize(
                [BytesBufferMemoryObj(b) for b in blobs], outs, [_KEY, _KEY]
            )
            assert _wait_deserialize_result(processor, task_id) is True
            assert [bytes(o.byte_array) for o in outs] == payloads
        finally:
            processor.close()

    def test_failed_serialize_leaves_no_payloads(self):
        processor = self._processor(_FailingZlibBackend())
        try:
            task_id, blobs = processor.submit_serialize_to_bytes(
                [_obj(os.urandom(8192))], [_KEY]
            )
            assert _wait_serialize_result(processor, task_id) is False
            assert blobs == []
        finally:
            processor.close()


class _OtherCodecBackend(ZlibBackend):
    codec = "other"


class _LossyZlibBackend(ZlibBackend):
    lossy_bits = 4


class TestCodecIdentity:
    def test_serialized_header_records_codec_and_truncation(self):
        serializer = AccelCompressSerializer(_LossyZlibBackend(), num_groups=2)
        payload = serializer.serialize_to_bytes(_obj(os.urandom(4096)))
        assert read_codec_info(memoryview(payload)) == CodecInfo("zlib", 4)

    def test_deserializer_refuses_another_codec(self):
        serializer = AccelCompressSerializer(ZlibBackend(), num_groups=2)
        payload = serializer.serialize_to_bytes(_obj(os.urandom(4096)))
        des = AccelCompressDeserializer(_OtherCodecBackend())
        with pytest.raises(ValueError, match="codec 'zlib', not 'other'"):
            des.deserialize(BytesBufferMemoryObj(payload), _empty(4096), _KEY)


class TestBackendRegistry:
    def test_registered_backend_gets_its_own_kwargs(self, monkeypatch):
        # First Party
        from lmcache.v1.distributed.compress_adapters import (
            _create_accel_kv_compress,
            backend,
        )

        monkeypatch.setattr(backend, "_BACKEND_FACTORIES", {})
        seen: list[dict[str, object]] = []

        def factory(kwargs: dict[str, object]) -> AccelCompressBackend:
            seen.append(kwargs)
            return ZlibBackend()

        register_compress_backend("zlib", factory)
        assert get_registered_compress_backends() == ["zlib"]
        with pytest.raises(ValueError, match="already registered"):
            register_compress_backend("zlib", factory)

        processor = _create_accel_kv_compress(
            {"backend": "zlib", "num_groups": 2, "max_workers": 1, "level": 1}
        )
        processor.close()
        assert seen == [{"level": 1}]

    def test_unknown_backend_lists_the_registered_ones(self):
        with pytest.raises(ValueError, match="Registered: .*'iaxl'"):
            create_compress_backend("nope", {})
