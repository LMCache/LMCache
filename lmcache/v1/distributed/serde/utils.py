# SPDX-License-Identifier: Apache-2.0
"""
Serde helper utilities for the distributed storage controllers.
"""

# Standard
from collections.abc import Sequence
from dataclasses import replace
import os

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.serde.base import SerdeProcessor


def serialized_layout_desc(
    layout_desc: MemoryLayoutDesc,
    serde: SerdeProcessor,
    keys: Sequence[ObjectKey] = (),
) -> MemoryLayoutDesc:
    """Compute a flat byte-buffer MemoryLayoutDesc for the serialized output.

    Returns a single-group uint8 layout whose size is determined by the
    serde processor's ``estimate_serialized_size_for_keys`` (which already
    includes any safety margin).

    Args:
        layout_desc: Memory layout of the KV objects.
        serde: The serde processor that sizes the output.
        keys: Keys of the objects the buffers are for, so codecs that size
            by object group kind (e.g. recurrent state) can size per group.
    """
    buffer_size = serde.estimate_serialized_size_for_keys(layout_desc, keys)
    return MemoryLayoutDesc(
        shapes=[torch.Size([buffer_size])],
        dtypes=[torch.uint8],
    )


def make_temp_key(original_key: ObjectKey) -> ObjectKey:
    """Create a unique temporary key derived from the original.

    Appends 16 random bytes (128 bits of entropy) to the original
    chunk hash. Birthday-collision risk is ~1 in 2**64 keys, which is
    effectively zero at any realistic scale, so the same original key
    can be serde'd repeatedly without practical concern.

    ``cache_salt`` are propagated so per-tenant L1 byte accounting and
    quota / eviction logic continue to attribute temp buffers to the
    same bucket as the originals.

    Args:
        original_key: The original ObjectKey to derive from.
    """
    return replace(
        original_key,
        identity=replace(
            original_key.identity, chunk_hash=original_key.chunk_hash + os.urandom(16)
        ),
    )
