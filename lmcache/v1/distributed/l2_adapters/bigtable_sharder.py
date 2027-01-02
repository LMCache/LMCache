# SPDX-License-Identifier: Apache-2.0
"""Bigtable payload sharder for layer-group sharding."""

# Standard
from typing import Dict


def _validate_int(name: str, value: int, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (got {value!r})")


class BigtablePayloadSharder:
    """Slices contiguous tensor bytes into layer groups and reassembles them."""

    def __init__(self, num_layers: int, layer_group_size: int, kv_size: int = 2):
        """Initializes the BigtablePayloadSharder.

        Args:
            num_layers: Total number of layers (must be a positive integer).
            layer_group_size: Number of layers per group (must be a
                non-negative integer; ``0`` disables sharding).
            kv_size: Size of KV dimensions, typically 2 for K and V (must be a
                positive integer).

        Raises:
            ValueError: If ``num_layers`` or ``kv_size`` is not a positive
                integer, or ``layer_group_size`` is negative or not an integer.
        """
        _validate_int("num_layers", num_layers, minimum=1)
        _validate_int("layer_group_size", layer_group_size, minimum=0)
        _validate_int("kv_size", kv_size, minimum=1)
        self.num_layers = num_layers
        self.layer_group_size = layer_group_size
        self.kv_size = kv_size

    def get_group_qualifier(self, group_idx: int) -> str:
        """Generate the column qualifier name for a given group index.

        Args:
            group_idx: The 0-based index of the layer group.

        Returns:
            A string representing the column qualifier (e.g., 'layers_0_9').

        Raises:
            ValueError: If ``layer_group_size`` is not positive or ``group_idx``
                is not an integer (or is a bool).
            IndexError: If ``group_idx`` is outside
                ``[0, ceil(num_layers / layer_group_size))``.
        """
        if self.layer_group_size <= 0:
            raise ValueError(
                f"layer_group_size must be positive (got {self.layer_group_size})"
            )
        if isinstance(group_idx, bool) or not isinstance(group_idx, int):
            raise ValueError(f"group_idx must be an integer (got {group_idx!r})")
        num_groups = (
            self.num_layers + self.layer_group_size - 1
        ) // self.layer_group_size
        if group_idx < 0 or group_idx >= num_groups:
            raise IndexError(
                f"group_idx {group_idx} out of range for {num_groups} layer groups"
            )
        start = group_idx * self.layer_group_size
        end = min((group_idx + 1) * self.layer_group_size, self.num_layers) - 1
        return f"layers_{start}_{end}"

    def shard(self, payload: bytes) -> Dict[str, bytes]:
        """Shard contiguous payload bytes into column qualifier to bytes map.

        Args:
            payload: Contiguous payload bytes.

        Returns:
            A dictionary mapping column qualifiers to their sharded bytes.

        Raises:
            ValueError: If ``layer_group_size`` is not positive or
                ``len(payload)`` is not divisible by ``kv_size * num_layers``.
        """
        if self.layer_group_size <= 0:
            raise ValueError(
                f"layer_group_size must be positive (got {self.layer_group_size})"
            )
        total_bytes = len(payload)
        denom = self.kv_size * self.num_layers
        if total_bytes % denom != 0:
            raise ValueError(
                f"Payload size {total_bytes} is not a multiple of "
                f"kv_size * num_layers ({denom})"
            )

        layer_size = total_bytes // denom
        kv_span = self.num_layers * layer_size
        num_groups = (
            self.num_layers + self.layer_group_size - 1
        ) // self.layer_group_size
        shards: Dict[str, bytes] = {}
        kv_size = self.kv_size
        group_size = self.layer_group_size
        num_layers = self.num_layers
        is_bytes = isinstance(payload, bytes)

        with memoryview(payload) as mv:
            if kv_size == 1:
                for g in range(num_groups):
                    start_layer = g * group_size
                    end_layer = min((g + 1) * group_size, num_layers)
                    start_off = start_layer * layer_size
                    end_off = end_layer * layer_size
                    shards[f"layers_{start_layer}_{end_layer - 1}"] = (
                        payload[start_off:end_off]
                        if is_bytes
                        else bytes(mv[start_off:end_off])
                    )
            elif kv_size == 2:
                for g in range(num_groups):
                    start_layer = g * group_size
                    end_layer = min((g + 1) * group_size, num_layers)
                    start_off = start_layer * layer_size
                    end_off = end_layer * layer_size
                    shards[f"layers_{start_layer}_{end_layer - 1}"] = b"".join(
                        (
                            mv[start_off:end_off],
                            mv[kv_span + start_off : kv_span + end_off],
                        )
                    )
            else:
                for g in range(num_groups):
                    start_layer = g * group_size
                    end_layer = min((g + 1) * group_size, num_layers)
                    start_off = start_layer * layer_size
                    end_off = end_layer * layer_size
                    shards[f"layers_{start_layer}_{end_layer - 1}"] = b"".join(
                        [
                            mv[
                                kv_idx * kv_span + start_off : kv_idx * kv_span
                                + end_off
                            ]
                            for kv_idx in range(kv_size)
                        ]
                    )

        return shards

    def reassemble(self, shards: Dict[str, bytes]) -> bytes:
        """Reassemble shards map back into contiguous payload bytes.

        Args:
            shards: A dictionary mapping column qualifiers to sharded bytes.

        Returns:
            The reassembled contiguous payload bytes.

        Raises:
            ValueError: If ``layer_group_size`` is not positive, no matching
                shards are found, a required shard is missing, a shard size is
                not divisible by ``kv_size * group_layers``, or shard sizes are
                inconsistent.
        """
        if self.layer_group_size <= 0:
            raise ValueError(
                f"layer_group_size must be positive (got {self.layer_group_size})"
            )
        if not shards:
            return b""

        num_groups = (
            self.num_layers + self.layer_group_size - 1
        ) // self.layer_group_size
        kv_size = self.kv_size
        group_size = self.layer_group_size
        num_layers = self.num_layers

        layer_size: int | None = None
        ordered_mvs: list[memoryview] = []
        group_parts: list[int] = []
        try:
            for g in range(num_groups):
                start_layer = g * group_size
                end_layer = min((g + 1) * group_size, num_layers)
                qualifier = f"layers_{start_layer}_{end_layer - 1}"
                shard_data = shards.get(qualifier)
                if shard_data is None:
                    if layer_size is None:
                        continue
                    raise ValueError(f"Missing shard for column {qualifier}")

                shard_len = len(shard_data)
                group_layers = end_layer - start_layer
                if layer_size is None:
                    denom = kv_size * group_layers
                    if shard_len % denom != 0:
                        raise ValueError(
                            f"Shard {qualifier} size {shard_len} is not a multiple of "
                            f"kv_size * group_layers ({denom})"
                        )
                    layer_size = shard_len // denom

                expected_size = kv_size * group_layers * layer_size
                if shard_len != expected_size:
                    raise ValueError(
                        f"Shard {qualifier} size mismatch: "
                        f"expected {expected_size}, got {shard_len}"
                    )

                ordered_mvs.append(memoryview(shard_data))
                group_parts.append(group_layers * layer_size)

            if layer_size is None:
                raise ValueError("No matching shards found to reassemble")

            if kv_size == 1:
                return b"".join(ordered_mvs)
            if kv_size == 2:
                k_part = b"".join(
                    [
                        mv[:part]
                        for mv, part in zip(ordered_mvs, group_parts, strict=True)
                    ]
                )
                v_part = b"".join(
                    [
                        mv[part:]
                        for mv, part in zip(ordered_mvs, group_parts, strict=True)
                    ]
                )
                return b"".join((k_part, v_part))
            return b"".join(
                [
                    b"".join(
                        [
                            mv[kv_idx * part : (kv_idx + 1) * part]
                            for mv, part in zip(ordered_mvs, group_parts, strict=True)
                        ]
                    )
                    for kv_idx in range(kv_size)
                ]
            )
        finally:
            for mv in ordered_mvs:
                mv.release()
