# SPDX-License-Identifier: Apache-2.0
"""Unit tests for BigtablePayloadSharder."""

# Standard
from typing import Dict

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.bigtable_sharder import BigtablePayloadSharder


class TestBigtablePayloadSharderValidation:
    """Validate constructor, qualifier bounds, and shard size contracts."""

    @pytest.mark.parametrize(
        ("num_layers", "layer_group_size", "kv_size"),
        [
            (0, 2, 2),
            (-1, 2, 2),
            (4, -1, 2),
            (4, -2, 2),
            (4, 2, 0),
            (4, 2, -1),
            (True, 2, 2),
            (4, True, 2),
            (4, False, 2),
            (4, 2, True),
            (4.0, 2, 2),
            (4, 2.0, 2),
            (4, 2, 2.0),
        ],
    )
    def test_init_rejects_invalid_dimensions(
        self, num_layers: object, layer_group_size: object, kv_size: object
    ) -> None:
        with pytest.raises(ValueError):
            BigtablePayloadSharder(num_layers, layer_group_size, kv_size)  # type: ignore[arg-type]

    def test_zero_layer_group_size_allowed_at_init_rejected_on_operations(self) -> None:
        # layer_group_size=0 is the adapter's unsharded sentinel; operations reject it
        sharder = BigtablePayloadSharder(num_layers=4, layer_group_size=0, kv_size=2)
        with pytest.raises(ValueError, match="layer_group_size must be positive"):
            sharder.get_group_qualifier(0)
        with pytest.raises(ValueError, match="layer_group_size must be positive"):
            sharder.shard(bytes(32))
        with pytest.raises(ValueError, match="layer_group_size must be positive"):
            sharder.reassemble({"layers_0_3": bytes(32)})

    @pytest.mark.parametrize("group_idx", [-1, 2, 10])
    def test_get_group_qualifier_rejects_out_of_range(self, group_idx: int) -> None:
        sharder = BigtablePayloadSharder(num_layers=4, layer_group_size=2, kv_size=2)
        with pytest.raises(IndexError):
            sharder.get_group_qualifier(group_idx)

    @pytest.mark.parametrize("group_idx", [True, False, 0.0, "0"])
    def test_get_group_qualifier_rejects_invalid_type(self, group_idx: object) -> None:
        sharder = BigtablePayloadSharder(num_layers=4, layer_group_size=2, kv_size=2)
        with pytest.raises(ValueError):
            sharder.get_group_qualifier(group_idx)  # type: ignore[arg-type]

    def test_get_group_qualifier_non_divisible_layers(self) -> None:
        sharder = BigtablePayloadSharder(num_layers=5, layer_group_size=2, kv_size=2)
        assert sharder.get_group_qualifier(0) == "layers_0_1"
        assert sharder.get_group_qualifier(1) == "layers_2_3"
        assert sharder.get_group_qualifier(2) == "layers_4_4"
        with pytest.raises(IndexError):
            sharder.get_group_qualifier(3)

    def test_shard_rejects_indivisible_payload(self) -> None:
        sharder = BigtablePayloadSharder(num_layers=4, layer_group_size=2, kv_size=2)
        with pytest.raises(ValueError, match="not a multiple"):
            sharder.shard(b"\x00" * 7)

    def test_reassemble_rejects_empty_missing_mismatched_and_indivisible(self) -> None:
        sharder = BigtablePayloadSharder(num_layers=4, layer_group_size=2, kv_size=2)
        with pytest.raises(ValueError, match="No matching shards"):
            sharder.reassemble({"unknown": b"abcd"})

        valid = sharder.shard(bytes(range(32)))
        with pytest.raises(ValueError, match="Missing shard"):
            sharder.reassemble({"layers_0_1": valid["layers_0_1"]})

        with pytest.raises(ValueError, match="not a multiple"):
            sharder.reassemble({"layers_0_1": b"\x00" * 5, "layers_2_3": b"\x00" * 8})

        with pytest.raises(ValueError, match="size mismatch"):
            sharder.reassemble({"layers_0_1": b"\x00" * 8, "layers_2_3": b"\x00" * 4})


class TestBigtablePayloadSharderRoundTrip:
    """Verify exact sharding layout and round-trip reassembly."""

    @pytest.mark.parametrize(
        ("num_layers", "layer_group_size", "kv_size"),
        [
            (1, 1, 1),
            (4, 2, 1),
            (4, 2, 2),
            (5, 2, 2),
            (7, 3, 2),
            (8, 1, 4),
            (6, 2, 3),
            (8, 4, 8),
        ],
    )
    @pytest.mark.parametrize("layer_bytes", [0, 4, 17])
    def test_shard_and_reassemble_exact_layout(
        self,
        num_layers: int,
        layer_group_size: int,
        kv_size: int,
        layer_bytes: int,
    ) -> None:
        sharder = BigtablePayloadSharder(num_layers, layer_group_size, kv_size)
        total_bytes = kv_size * num_layers * layer_bytes
        payload = bytes((i * 31 + 7) % 256 for i in range(total_bytes))

        shards = sharder.shard(payload)
        num_groups = (num_layers + layer_group_size - 1) // layer_group_size
        assert len(shards) == num_groups

        # Verify exact byte layout against naive reference
        for g in range(num_groups):
            start_layer = g * layer_group_size
            end_layer = min((g + 1) * layer_group_size, num_layers)
            expected = b"".join(
                payload[
                    kv * num_layers * layer_bytes + start_layer * layer_bytes : kv
                    * num_layers
                    * layer_bytes
                    + end_layer * layer_bytes
                ]
                for kv in range(kv_size)
            )
            assert shards[sharder.get_group_qualifier(g)] == expected

        assert sharder.reassemble(shards) == payload

    def test_accepts_bytearray_and_memoryview_and_releases_buffer(self) -> None:
        sharder = BigtablePayloadSharder(num_layers=4, layer_group_size=2, kv_size=2)
        buf = bytearray(bytes(range(32)))
        shards = sharder.shard(buf)
        # Buffer export must be released so caller can resize bytearray immediately.
        buf.extend(b"\xff" * 8)
        assert sharder.reassemble(shards) == bytes(range(32))

        shard_bufs: Dict[str, bytearray] = {k: bytearray(v) for k, v in shards.items()}
        reassembled = sharder.reassemble(shard_bufs)  # type: ignore[arg-type]
        for v in shard_bufs.values():
            v.append(0)
        assert reassembled == bytes(range(32))
