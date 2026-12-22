# SPDX-License-Identifier: Apache-2.0
"""The actions that cannot be built: the engine owns its KV cache."""

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import (
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.cache_policy.actions import L0, Delete, Move

L1 = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL, id="_default")
L2 = MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE, id="s3")
# Same segment and residency as L0, so it compares equal to L0; only the id
# tells the two apart.
VRAM_L1 = MemoryTags(MemorySegment.VRAM, MemoryResidency.LOCAL, id="gpu")


def test_move_out_of_l0_must_keep_its_source() -> None:
    keys = _keys()

    with pytest.raises(ValueError):
        Move(keys, L0, L1, keep_src=False)

    engine_write = Move(keys, L0, L1, keep_src=True)
    assert (engine_write.src, engine_write.dst) == (L0, L1)


def test_delete_cannot_target_l0() -> None:
    with pytest.raises(ValueError):
        Delete(_keys(), L0)

    assert Delete(_keys(), L1).location == L1


def test_l0_is_named_by_its_id_not_by_its_kind() -> None:
    keys = _keys()

    evict_to_l2 = Move(keys, VRAM_L1, L2, keep_src=False)
    evict = Delete(keys, VRAM_L1)

    assert evict_to_l2.src.id == "gpu"
    assert evict.location.id == "gpu"


def _keys() -> list[ObjectKey]:
    return [ObjectKey(ObjectKey.IntHash2Bytes(i), "policy-test", 0) for i in range(2)]
