# SPDX-License-Identifier: Apache-2.0
"""Msgpack encoding for opaque metadata fields carried by protobuf messages."""

# Standard
from collections.abc import Mapping
from typing import Any

# Third Party
import msgspec


def encode_mapping(value: Mapping[str, object]) -> bytes:
    """Encode metadata for an opaque protobuf bytes field."""
    return msgspec.msgpack.encode(dict(value)) if value else b""


def decode_mapping(value: bytes) -> dict[str, Any]:
    """Decode opaque msgpack metadata, accepting an empty field as an empty map."""
    if not value:
        return {}
    decoded = msgspec.msgpack.decode(value)
    if not isinstance(decoded, dict):
        raise TypeError(f"expected a msgpack dict, got {type(decoded)!r}")
    return decoded
