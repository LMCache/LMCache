# SPDX-License-Identifier: Apache-2.0
"""Tests for the coordinator key directory (I1): the state it builds
from gate-admitted cache events, lookup, listing, and fencing cleanup.
Stream admission itself (seq dedup, gap detection, incarnation
comparison) is the gate's job -- see ``test_event_gate.py``."""

# Standard
from collections.abc import Callable
from dataclasses import FrozenInstanceError
import threading

# Third Party
import numpy as np
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey, Tier
from lmcache.v1.mp_coordinator.api import (
    UNKNOWN_TOKEN_OFFSET,
    BlendNamespace,
    CacheEventBatch,
    CacheEventEntry,
    CacheEventType,
)
from lmcache.v1.mp_coordinator.persistence.durable_component import (
    CaptureConflictError,
)
from lmcache.v1.mp_coordinator.utils.encoding import EncodedKey, encode_key
from lmcache.v1.mp_coordinator.utils.handoff_lock import HandoffLock
from lmcache.v1.mp_coordinator.views.key_directory import KeyDirectory


def _key(hash_byte: int) -> ObjectKey:
    return ObjectKey(chunk_hash=bytes([hash_byte]) * 4, model_name="m", kv_rank=0)


# The namespace ``_key`` stores in, and therefore the one fragment queries
# over these fixtures must ask from.
NS = BlendNamespace.from_object_key(_key(0))


def _batch(
    instance_id: str = "node-a",
    incarnation: int = 1,
    seq: int = 1,
    event_type: CacheEventType = CacheEventType.STORE,
    tier: Tier = Tier.L1,
    backend: str = "dram",
    keys: list[ObjectKey] | None = None,
    size_bytes: int = 1024,
    shared: bool = False,
    ts: float = 0.0,
    token_ids: list[int] | None = None,
    token_offset: int = 0,
) -> CacheEventBatch:
    entries = [
        CacheEventEntry(
            key=k.to_encoded_object_key(),
            size_bytes=size_bytes,
            token_ids=token_ids or [],
            token_offset=token_offset,
        )
        for k in (keys or [_key(0xAA)])
    ]
    return CacheEventBatch(
        instance_id=instance_id,
        incarnation=incarnation,
        seq=seq,
        event_type=event_type,
        tier=tier,
        backend=backend,
        entries=entries,
        shared=shared,
        ts=ts,
    )


# -- Store / lookup ----------------------------------------------------------


def test_store_then_lookup():
    directory = KeyDirectory()
    directory.consume(_batch(keys=[_key(1)]))

    [placements] = directory.lookup([_key(1)])
    assert len(placements) == 1
    p = placements[0]
    assert p.instance_id == "node-a"
    assert p.incarnation == 1
    assert p.tier == Tier.L1
    assert p.backend == "dram"
    assert p.size_bytes == 1024


def test_lookup_unknown_key_is_empty():
    directory = KeyDirectory()
    assert directory.lookup([_key(9)]) == [[]]


def test_lookup_preserves_request_order():
    directory = KeyDirectory()
    directory.consume(_batch(keys=[_key(2)]))
    results = directory.lookup([_key(1), _key(2)])
    assert results[0] == []
    assert len(results[1]) == 1


def test_restore_updates_size_without_duplicating_placement():
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1)], size_bytes=100))
    directory.consume(_batch(seq=2, keys=[_key(1)], size_bytes=200))

    [placements] = directory.lookup([_key(1)])
    assert len(placements) == 1
    assert placements[0].size_bytes == 200


def test_same_key_on_two_instances():
    directory = KeyDirectory()
    directory.consume(_batch(instance_id="node-b", keys=[_key(1)]))
    directory.consume(_batch(instance_id="node-a", keys=[_key(1)]))

    [placements] = directory.lookup([_key(1)])
    assert [p.instance_id for p in placements] == ["node-a", "node-b"]


def test_same_key_on_two_tiers_of_one_instance():
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, tier=Tier.L1, backend="dram", keys=[_key(1)]))
    directory.consume(_batch(seq=2, tier=Tier.L2, backend="fs", keys=[_key(1)]))

    [placements] = directory.lookup([_key(1)])
    assert [(p.tier, p.backend) for p in placements] == [
        (Tier.L1, "dram"),
        (Tier.L2, "fs"),
    ]


# -- Delete ------------------------------------------------------------------


def test_delete_drops_placement_and_empty_record():
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1)]))
    directory.consume(_batch(seq=2, event_type=CacheEventType.DELETE, keys=[_key(1)]))

    assert directory.lookup([_key(1)]) == [[]]
    stats = directory.stats()
    assert stats.num_keys == 0
    assert stats.num_placements == 0
    assert stats.l1_keys_by_instance["node-a"] == 0


def test_removal_of_one_tier_keeps_the_other():
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, tier=Tier.L1, keys=[_key(1)]))
    directory.consume(_batch(seq=2, tier=Tier.L2, backend="fs", keys=[_key(1)]))
    directory.consume(
        _batch(seq=3, event_type=CacheEventType.DELETE, tier=Tier.L1, keys=[_key(1)])
    )

    [placements] = directory.lookup([_key(1)])
    assert [(p.tier, p.backend) for p in placements] == [(Tier.L2, "fs")]
    # ``l1_keys_by_instance`` counts the fencing index; the L1 delete
    # removed the key from it even though L2 still holds it (the
    # placement itself stays visible via lookup / the keys listing).
    assert directory.stats().l1_keys_by_instance["node-a"] == 0


def test_removal_of_unknown_key_is_noop():
    directory = KeyDirectory()
    directory.consume(_batch(event_type=CacheEventType.DELETE, keys=[_key(7)]))
    assert directory.stats().num_keys == 0


# -- Access ------------------------------------------------------------------


def test_access_does_not_create_records():
    directory = KeyDirectory()
    directory.consume(_batch(event_type=CacheEventType.ACCESS, keys=[_key(1)]))
    assert directory.stats().num_keys == 0


def test_access_batch_allows_empty_backend():
    """ACCESS carries no placement identity, so ``backend`` may be empty;
    applying it refreshes recency without touching placements."""
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1)], size_bytes=100))
    directory.consume(
        _batch(seq=2, event_type=CacheEventType.ACCESS, keys=[_key(1)], backend="")
    )
    [placements] = directory.lookup([_key(1)])
    assert len(placements) == 1  # placement identity untouched


def _access(directory: KeyDirectory, seq: int, *keys: ObjectKey) -> None:
    directory.consume(
        _batch(seq=seq, event_type=CacheEventType.ACCESS, keys=list(keys), backend="")
    )


def test_access_counts_every_admitted_entry():
    """Each ACCESS entry counts once whatever tier reported it. STORE
    never counts, and neither does a re-store."""
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1), _key(2)]))
    assert directory.get_access_counts([_key(1), _key(2)]) == [0, 0]

    _access(directory, 2, _key(1))
    directory.consume(
        _batch(seq=3, event_type=CacheEventType.ACCESS, keys=[_key(1)], tier=Tier.L2)
    )
    directory.consume(_batch(seq=4, keys=[_key(1)], size_bytes=2048))  # re-store

    assert directory.get_access_counts([_key(1), _key(2), _key(3)]) == [2, 0, 0]


def test_access_count_of_unknown_key_is_zero_and_creates_nothing():
    directory = KeyDirectory()
    _access(directory, 1, _key(1))
    assert directory.get_access_counts([_key(1)]) == [0]
    assert directory.stats().num_keys == 0


def test_access_count_dies_with_the_record():
    """A re-stored key starts over. The count belongs to the record, not
    the content."""
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1)]))
    _access(directory, 2, _key(1))
    directory.consume(_batch(seq=3, event_type=CacheEventType.DELETE, keys=[_key(1)]))
    assert directory.get_access_counts([_key(1)]) == [0]

    directory.consume(_batch(seq=4, keys=[_key(1)]))
    assert directory.get_access_counts([_key(1)]) == [0]


def test_fencing_drops_access_counts_with_the_l1_record():
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1)]))
    _access(directory, 2, _key(1))
    directory.fence_instance("node-a")
    assert directory.get_access_counts([_key(1)]) == [0]


def test_access_count_survives_capture_and_restore():
    live = KeyDirectory()
    live.consume(_batch(seq=1, keys=[_key(1)]))
    _access(live, 2, _key(1))
    _access(live, 3, _key(1))

    restored = KeyDirectory()
    restored.restore(live.capture())
    assert restored.get_access_counts([_key(1)]) == [2]


def test_placement_bearing_batches_require_backend():
    with pytest.raises(ValueError):
        _batch(event_type=CacheEventType.STORE, keys=[_key(1)], backend="")
    with pytest.raises(ValueError):
        _batch(event_type=CacheEventType.DELETE, keys=[_key(1)], backend="")


# -- Fencing -----------------------------------------------------------------


def test_fence_instance_removes_all_its_placements():
    directory = KeyDirectory()
    directory.consume(_batch(instance_id="node-a", keys=[_key(1), _key(2)]))
    directory.consume(_batch(instance_id="node-b", keys=[_key(1)]))

    directory.fence_instance("node-a")

    [placements] = directory.lookup([_key(1)])
    assert [p.instance_id for p in placements] == ["node-b"]
    assert directory.lookup([_key(2)]) == [[]]
    assert "node-a" not in directory.stats().l1_keys_by_instance


def test_fence_unknown_instance_is_noop():
    directory = KeyDirectory()
    directory.fence_instance("ghost")
    assert directory.stats().num_keys == 0


# -- Token bindings ----------------------------------------------------------


def _chash(hash_byte: int) -> bytes:
    return bytes([hash_byte]) * 4


def _rank_key(hash_byte: int, kv_rank: int) -> ObjectKey:
    return ObjectKey(chunk_hash=_chash(hash_byte), model_name="m", kv_rank=kv_rank)


def _tokens(directory: KeyDirectory, *hash_bytes: int) -> list[list[int]]:
    """The known token ids of each chunk, as plain lists."""
    return [list(t) for t in directory.get_token_ids([_chash(b) for b in hash_bytes])]


def test_binding_links_on_store_and_drops_on_delete():
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1)], token_ids=[1, 2]))
    assert _tokens(directory, 1) == [[1, 2]]

    directory.consume(_batch(seq=2, event_type=CacheEventType.DELETE, keys=[_key(1)]))
    assert _tokens(directory, 1) == [[]]


def test_binding_survives_until_last_record_of_the_chunk():
    """Records sharing a chunk hash (ranks/groups) hold one binding."""
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1), _rank_key(1, 1)], token_ids=[1, 2]))

    directory.consume(_batch(seq=2, event_type=CacheEventType.DELETE, keys=[_key(1)]))
    assert _tokens(directory, 1) == [[1, 2]]

    directory.consume(
        _batch(seq=3, event_type=CacheEventType.DELETE, keys=[_rank_key(1, 1)])
    )
    assert _tokens(directory, 1) == [[]]


def test_chunks_bind_independently():
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1)], token_ids=[1, 2]))
    directory.consume(_batch(seq=2, keys=[_key(2)], token_ids=[3, 4]))

    directory.consume(_batch(seq=3, event_type=CacheEventType.DELETE, keys=[_key(1)]))
    assert _tokens(directory, 1, 2) == [[], [3, 4]]


def test_token_less_entry_links_empty_binding():
    """An entry the emitter could not stamp still links its key; the
    chunk's next stamped entry fills the tokens in."""
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_rank_key(1, 1)]))
    assert _tokens(directory, 1) == [[]]

    directory.consume(_batch(seq=2, keys=[_key(1)], token_ids=[1, 2]))
    assert _tokens(directory, 1) == [[1, 2]]

    # The unstamped record still holds its reference.
    directory.consume(_batch(seq=3, event_type=CacheEventType.DELETE, keys=[_key(1)]))
    assert _tokens(directory, 1) == [[1, 2]]


def test_untagged_record_heals_on_restore():
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1)]))
    assert _tokens(directory, 1) == [[]]

    directory.consume(_batch(seq=2, keys=[_key(1)], token_ids=[1, 2]))
    assert _tokens(directory, 1) == [[1, 2]]

    directory.consume(_batch(seq=3, event_type=CacheEventType.DELETE, keys=[_key(1)]))
    assert _tokens(directory, 1) == [[]]


# -- Token offsets and storage representation --------------------------------


def test_binding_records_the_chunks_token_offset():
    """Chunk hashes are prefix-chained, so the offset cannot be derived —
    it rides the entry and reaches the match as ``old_st``."""
    directory = KeyDirectory()
    directory.enable_blend_lookup(chunk_size=2, probe_stride=1)
    directory.consume(_batch(seq=1, keys=[_key(1)], token_ids=[7, 8], token_offset=512))

    assert directory.get_token_ids([_chash(1)]) == [(7, 8)]
    (match,) = directory.blend_match(np.asarray([7, 8], dtype=np.uint64), NS)
    assert match.old_st == 512


def test_unknown_chunk_yields_empty_tokens():
    directory = KeyDirectory()

    assert directory.get_token_ids([_chash(9)]) == [()]


def test_bindings_are_returned_in_request_order():
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1)], token_ids=[1], token_offset=0))
    directory.consume(_batch(seq=2, keys=[_key(2)], token_ids=[2], token_offset=256))

    assert directory.get_token_ids([_chash(2), _chash(9), _chash(1)]) == [
        (2,),
        (),
        (1,),
    ]


def test_restore_replaces_tokens_and_offset():
    directory = KeyDirectory()
    directory.enable_blend_lookup(chunk_size=2, probe_stride=1)
    directory.consume(_batch(seq=1, keys=[_key(1)], token_ids=[1, 2], token_offset=0))
    directory.consume(_batch(seq=2, keys=[_key(1)], token_ids=[3, 4], token_offset=256))

    assert directory.get_token_ids([_chash(1)]) == [(3, 4)]
    (match,) = directory.blend_match(np.asarray([3, 4], dtype=np.uint64), NS)
    assert match.old_st == 256
    # The superseded content is no longer discoverable.
    assert directory.blend_match(np.asarray([1, 2], dtype=np.uint64), NS) == []


def test_token_ids_outside_uint32_leave_the_binding_unfilled():
    """A malformed entry must not fail the batch: the placement still
    applies and the binding stays a lookup miss."""
    directory = KeyDirectory()

    directory.consume(_batch(seq=1, keys=[_key(1)], token_ids=[1, 2**32]))

    assert directory.lookup([_key(1)])[0]  # placement applied
    assert _tokens(directory, 1) == [[]]

    # Repaired by the chunk's next well-formed entry.
    directory.consume(_batch(seq=2, keys=[_key(1)], token_ids=[1, 2]))
    assert _tokens(directory, 1) == [[1, 2]]


def test_negative_token_offset_is_rejected():
    with pytest.raises(ValueError, match="token_offset must be >= 0"):
        CacheEventEntry(
            key=_key(1).to_encoded_object_key(), token_ids=[1], token_offset=-2
        )


def test_unreported_offset_defaults_to_unknown_not_zero():
    """An emitter predating token offsets must not be read as claiming
    position 0 — that would re-RoPE reused KV from the wrong source."""
    entry = CacheEventEntry(key=_key(1).to_encoded_object_key(), token_ids=[1, 2])

    assert entry.token_offset == UNKNOWN_TOKEN_OFFSET


def test_restore_with_new_tokens_rebinds():
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1)], token_ids=[1, 2]))
    directory.consume(_batch(seq=2, keys=[_key(1)], token_ids=[3, 4]))

    assert _tokens(directory, 1) == [[3, 4]]


def test_fencing_releases_bindings():
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1)], token_ids=[1, 2]))

    directory.fence_instance("node-a")
    assert _tokens(directory, 1) == [[]]


# -- Listing -------------------------------------------------------------------


def test_list_keys_returns_pages_of_matching_keys():
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1)], token_ids=[1, 2]))
    directory.consume(_batch(seq=2, keys=[_key(2)]))

    total, page = directory.list_keys()
    assert total == 2
    assert set(page) == {_key(1), _key(2)}
    assert len(page[_key(1)]) == 1


def test_list_keys_filters_keep_matching_placements_only():
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, tier=Tier.L1, backend="dram", keys=[_key(1)]))
    directory.consume(_batch(seq=2, tier=Tier.L2, backend="fs", keys=[_key(1)]))
    directory.consume(
        _batch(instance_id="node-b", tier=Tier.L1, backend="dram", keys=[_key(2)])
    )

    total, page = directory.list_keys(tier=Tier.L2)
    assert total == 1
    assert [(p.tier, p.backend) for p in page[_key(1)]] == [(Tier.L2, "fs")]

    _, node_b = directory.list_keys(instance_id="node-b")
    assert set(node_b) == {_key(2)}

    assert directory.list_keys(backend="fs")[0] == 1
    assert directory.list_keys(backend="valkey")[0] == 0


def test_list_keys_paginates_with_stable_total():
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1), _key(2), _key(3)]))

    first_total, first = directory.list_keys(offset=0, limit=2)
    rest_total, rest = directory.list_keys(offset=2, limit=2)
    assert first_total == rest_total == 3
    assert len(first) == 2
    assert len(rest) == 1
    assert set(first) | set(rest) == {_key(1), _key(2), _key(3)}


def test_list_keys_rejects_negative_paging():
    directory = KeyDirectory()
    with pytest.raises(ValueError, match="offset"):
        directory.list_keys(offset=-1)
    with pytest.raises(ValueError, match="limit"):
        directory.list_keys(limit=-1)


# -- Intrinsic invariants ------------------------------------------------------


def test_tier_all_is_unconstructible():
    with pytest.raises(ValueError, match="concrete tier"):
        _batch(tier=Tier.ALL)


def test_seq_below_one_is_unconstructible():
    with pytest.raises(ValueError, match="seq"):
        _batch(seq=0)


def test_reserve_batch_is_unconstructible():
    with pytest.raises(ValueError, match="reserve"):
        _batch(event_type=CacheEventType.RESERVE)


def test_negative_size_is_unconstructible():
    with pytest.raises(ValueError, match="size_bytes"):
        CacheEventEntry(key=_key(1).to_encoded_object_key(), size_bytes=-1)


# -- Stats -------------------------------------------------------------------


def test_stats_counts_keys_and_placements():
    directory = KeyDirectory()
    directory.consume(_batch(instance_id="node-a", seq=1, keys=[_key(1), _key(2)]))
    directory.consume(
        _batch(instance_id="node-b", seq=1, tier=Tier.L2, backend="fs", keys=[_key(1)])
    )

    stats = directory.stats()
    assert stats.num_keys == 2
    assert stats.num_placements == 3
    assert stats.l1_keys_by_instance["node-a"] == 2
    # node-b reported only an L2 placement: absent from the L1 fencing
    # index (its placement stays visible via lookup / the keys listing).
    assert stats.l1_keys_by_instance["node-b"] == 0


def test_stats_placement_count_follows_deletes_and_fencing():
    directory = KeyDirectory()
    directory.consume(_batch(instance_id="node-a", seq=1, keys=[_key(1), _key(2)]))
    directory.consume(_batch(instance_id="node-b", seq=1, keys=[_key(1)]))
    directory.consume(
        _batch(instance_id="node-b", seq=2, tier=Tier.L2, backend="fs", keys=[_key(2)])
    )
    directory.consume(
        _batch(
            instance_id="node-b",
            seq=3,
            event_type=CacheEventType.DELETE,
            keys=[_key(1)],
        )
    )
    directory.fence_instance("node-a")

    stats = directory.stats()
    placements = directory.lookup([_key(1), _key(2)])
    assert stats.num_placements == sum(len(p) for p in placements) == 1
    assert stats.num_keys == 1


# -- Placement stats ---------------------------------------------------------


def test_empty_directory_stats_have_zero_placement_aggregates() -> None:
    stats = KeyDirectory().stats()

    assert stats.l1_count == 0
    assert stats.l1_size_bytes == 0
    assert stats.l2_count == 0
    assert stats.l2_size_bytes == 0
    with pytest.raises(FrozenInstanceError):
        stats.l1_count = 1  # type: ignore[misc]


def test_placement_aggregates_count_every_current_placement() -> None:
    directory = KeyDirectory()
    directory.consume(_batch(instance_id="node-a", keys=[_key(1)], size_bytes=100))
    directory.consume(_batch(instance_id="node-b", keys=[_key(1)], size_bytes=200))
    directory.consume(
        _batch(
            instance_id="node-a",
            seq=2,
            keys=[_key(1)],
            backend="cxl",
            size_bytes=300,
        )
    )
    directory.consume(
        _batch(
            instance_id="node-a",
            seq=3,
            keys=[_key(1)],
            tier=Tier.L2,
            backend="fs",
            size_bytes=400,
        )
    )

    stats = directory.stats()
    assert stats.l1_count == 3
    assert stats.l1_size_bytes == 600
    assert stats.l2_count == 1
    assert stats.l2_size_bytes == 400


def test_placement_aggregates_follow_upsert_and_delete() -> None:
    directory = KeyDirectory()
    directory.consume(_batch(seq=1, keys=[_key(1)], size_bytes=100))
    directory.consume(_batch(seq=2, keys=[_key(1)], size_bytes=100))
    directory.consume(_batch(seq=3, keys=[_key(1)], size_bytes=250))

    stats = directory.stats()
    assert stats.l1_count == 1
    assert stats.l1_size_bytes == 250

    directory.consume(
        _batch(
            seq=4,
            event_type=CacheEventType.DELETE,
            keys=[_key(1)],
            backend="missing",
        )
    )
    directory.consume(_batch(seq=5, event_type=CacheEventType.DELETE, keys=[_key(9)]))
    assert directory.stats().l1_size_bytes == 250

    directory.consume(
        _batch(
            seq=6,
            event_type=CacheEventType.DELETE,
            keys=[_key(1)],
            size_bytes=999,
        )
    )
    stats = directory.stats()
    assert stats.l1_count == 0
    assert stats.l1_size_bytes == 0
    assert stats.l2_count == 0
    assert stats.l2_size_bytes == 0


def test_placement_aggregates_follow_instance_fencing() -> None:
    directory = KeyDirectory()
    directory.consume(
        _batch(instance_id="node-a", seq=1, keys=[_key(1)], size_bytes=100)
    )
    directory.consume(
        _batch(instance_id="node-b", seq=1, keys=[_key(1)], size_bytes=200)
    )
    directory.consume(
        _batch(
            instance_id="node-a",
            seq=2,
            keys=[_key(1)],
            tier=Tier.L2,
            backend="fs",
            size_bytes=300,
        )
    )

    directory.fence_instance("node-a")

    stats = directory.stats()
    assert stats.l1_count == 1
    assert stats.l1_size_bytes == 200
    assert stats.l2_count == 1
    assert stats.l2_size_bytes == 300


def test_shared_l1_stats_follow_reporter_replacement_and_fencing() -> None:
    directory = KeyDirectory()
    directory.consume(
        _batch(
            instance_id="node-a",
            seq=1,
            keys=[_key(1)],
            backend="cxl",
            size_bytes=100,
            shared=True,
        )
    )
    directory.consume(
        _batch(
            instance_id="node-b",
            seq=1,
            keys=[_key(1)],
            backend="cxl",
            size_bytes=160,
            shared=True,
        )
    )
    stats = directory.stats()
    assert stats.l1_count == 1
    assert stats.l1_size_bytes == 160
    assert stats.l2_count == 0
    assert stats.l2_size_bytes == 0

    directory.fence_instance("node-a")
    stats = directory.stats()
    assert stats.l1_count == 1
    assert stats.l1_size_bytes == 160
    assert stats.l2_count == 0
    assert stats.l2_size_bytes == 0

    directory.fence_instance("node-b")
    stats = directory.stats()
    assert stats.l1_count == 0
    assert stats.l1_size_bytes == 0
    assert stats.l2_count == 0
    assert stats.l2_size_bytes == 0


def test_placement_aggregates_are_rebuilt_from_a_capture() -> None:
    live = KeyDirectory()
    live.consume(_batch(seq=1, keys=[_key(1), _key(2)], size_bytes=100))
    live.consume(
        _batch(
            seq=2,
            keys=[_key(1)],
            tier=Tier.L2,
            backend="fs",
            size_bytes=250,
        )
    )

    restarted = KeyDirectory()
    restarted.restore(live.capture())

    restarted_stats = restarted.stats()
    live_stats = live.stats()
    assert restarted_stats.l1_count == live_stats.l1_count
    assert restarted_stats.l1_size_bytes == live_stats.l1_size_bytes
    assert restarted_stats.l2_count == live_stats.l2_count
    assert restarted_stats.l2_size_bytes == live_stats.l2_size_bytes


def test_failed_restore_keeps_existing_placement_aggregates() -> None:
    source = KeyDirectory()
    source.consume(_batch(keys=[_key(1)], size_bytes=100))
    target = KeyDirectory()
    target.consume(_batch(keys=[_key(2)], size_bytes=300))
    before = target.stats()

    with pytest.raises(ValueError, match="requires an empty directory"):
        target.restore(source.capture())

    after = target.stats()
    assert after.l1_count == before.l1_count
    assert after.l1_size_bytes == before.l1_size_bytes
    assert after.l2_count == before.l2_count
    assert after.l2_size_bytes == before.l2_size_bytes


# -- Capture in parts -----------------------------------------------------------
#
# ``capture`` reads the directory a part at a time and encodes each part
# with the directory lock released, so these tests reach "between two
# parts" by wrapping the key encoder: it runs once per captured key, always
# outside the lock.


def _fill(directory: KeyDirectory) -> None:
    """Store seven keys over two instances and both tiers, with token
    content, an access, and a delete that leaves a gap."""
    keys = [_key(i) for i in range(1, 8)]
    directory.consume(_batch(seq=1, keys=keys, token_ids=[5, 6, 7], token_offset=4))
    directory.consume(
        _batch(instance_id="node-b", seq=1, keys=keys[:4], tier=Tier.L2, backend="fs")
    )
    directory.consume(
        _batch(seq=2, event_type=CacheEventType.ACCESS, keys=[_key(1)], ts=9.0)
    )
    directory.consume(_batch(seq=3, event_type=CacheEventType.DELETE, keys=[_key(7)]))


def _on_each_captured_key(
    monkeypatch: pytest.MonkeyPatch, action: Callable[[], None]
) -> None:
    """Run ``action`` each time a capture encodes a key."""

    def encode(key: ObjectKey) -> EncodedKey:
        action()
        return encode_key(key)

    monkeypatch.setattr(
        "lmcache.v1.mp_coordinator.views.key_directory.encode_key", encode
    )


def _run_on_another_thread(action: Callable[[], object]) -> None:
    """Run ``action`` as a request or a batch would arrive: on a thread
    that is not the capture's. Fails instead of hanging when the capture
    keeps that thread waiting."""
    thread = threading.Thread(target=action, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), "blocked on the directory during a capture"


def test_capture_rejects_a_part_size_below_one():
    with pytest.raises(ValueError, match="capture_part_size"):
        KeyDirectory(capture_part_size=0)


def test_capture_in_parts_equals_capture_in_one_part():
    in_parts = KeyDirectory(capture_part_size=3)
    in_one_part = KeyDirectory()
    _fill(in_parts)
    _fill(in_one_part)

    captured = in_parts.capture()

    assert len(captured["keys"]) == 6, "more keys than one part holds"
    assert captured == in_one_part.capture()


def test_capture_serves_lookups_between_parts(monkeypatch: pytest.MonkeyPatch):
    """A lookup that arrives during a capture waits for one part, not for
    the copy; neither it nor its statistics restart the copy."""
    directory = KeyDirectory(capture_part_size=2)
    _fill(directory)
    expected = directory.capture()
    served: list[int] = []

    def look_up() -> None:
        [placements] = directory.lookup([_key(1)])
        directory.get_keys_across_object_groups([_key(1)])
        directory.get_token_ids([_key(1).chunk_hash])
        directory.record_lookup("prefix", chunks_requested=1, chunks_found=1)
        served.append(len(placements))

    _on_each_captured_key(monkeypatch, lambda: _run_on_another_thread(look_up))

    assert directory.capture() == expected
    assert served == [2] * 6, "one lookup served per captured key"


def test_capture_starts_again_after_a_write_between_parts(
    monkeypatch: pytest.MonkeyPatch,
):
    """One write during the copy costs one more copy; the capture is the
    directory after that write, never a mix of before and after."""
    late_store = _batch(
        instance_id="node-b", seq=2, keys=[_key(0x20)], tier=Tier.L2, backend="fs"
    )
    directory = KeyDirectory(capture_part_size=2)
    _fill(directory)
    after_the_write = KeyDirectory()
    _fill(after_the_write)
    after_the_write.consume(late_store)
    pending = [late_store]

    def write_once() -> None:
        if pending:
            batch = pending.pop()
            _run_on_another_thread(lambda: directory.consume(batch))

    _on_each_captured_key(monkeypatch, write_once)

    assert directory.capture() == after_the_write.capture()
    assert not pending, "the write happened during the capture"


@pytest.mark.parametrize(
    "write",
    [
        lambda directory: directory.consume(
            _batch(instance_id="node-c", keys=[_key(0x30)])
        ),
        lambda directory: directory.consume(
            _batch(seq=4, event_type=CacheEventType.ACCESS, keys=[_key(1)])
        ),
        lambda directory: directory.fence_instance("node-a"),
    ],
    ids=["store", "access", "fence"],
)
def test_capture_fails_when_the_directory_keeps_changing(
    monkeypatch: pytest.MonkeyPatch, write: Callable[[KeyDirectory], None]
):
    """A write during the second copy too means ingest is not held still;
    the capture says so instead of returning a state that never existed."""
    directory = KeyDirectory(capture_part_size=2)
    _fill(directory)
    _on_each_captured_key(
        monkeypatch, lambda: _run_on_another_thread(lambda: write(directory))
    )

    with pytest.raises(CaptureConflictError, match="key directory"):
        directory.capture()

    monkeypatch.undo()
    restored = KeyDirectory()
    restored.restore(directory.capture())
    assert restored.list_keys() == directory.list_keys(), "the next capture works"


def test_capture_in_parts_restores_every_key_placement_and_token():
    live = KeyDirectory(capture_part_size=2)
    _fill(live)
    keys = [_key(i) for i in range(1, 8)]

    restored = KeyDirectory(capture_part_size=2)
    restored.restore(live.capture())

    assert restored.list_keys() == live.list_keys()
    assert restored.lookup(keys) == live.lookup(keys)
    chunk_hashes = [key.chunk_hash for key in keys]
    assert restored.get_token_ids(chunk_hashes) == live.get_token_ids(chunk_hashes)
    assert restored.get_access_counts(keys) == live.get_access_counts(keys)
    restored.fence_instance("node-a")
    live.fence_instance("node-a")
    assert restored.list_keys() == live.list_keys(), "the L1 reverse index came back"


# -- Fence in parts --------------------------------------------------------------
#
# ``fence_instance`` removes the placements a part at a time and, between
# two parts, lets the threads that wait for the directory lock go first.
# These tests reach "between two parts" by wrapping that step: it runs once
# after each part, always outside the lock.


def _fill_for_a_fence(directory: KeyDirectory) -> list[ObjectKey]:
    """Store six keys: ``node-a`` holds each in L1, alone on two of them,
    beside ``node-b`` in L1 on two, and beside its own L2 copy on two."""
    keys = [_key(i) for i in range(1, 7)]
    directory.consume(_batch(seq=1, keys=keys, token_ids=[5, 6, 7], token_offset=4))
    directory.consume(_batch(instance_id="node-b", seq=1, keys=keys[2:4]))
    directory.consume(_batch(seq=2, keys=keys[4:], tier=Tier.L2, backend="fs"))
    return keys


def _between_fence_parts(
    monkeypatch: pytest.MonkeyPatch, action: Callable[[], None]
) -> None:
    """Run ``action`` each time a fence has released the directory lock
    after a part."""
    yield_to_waiters = HandoffLock.yield_to_waiters

    def run_then_yield(lock: HandoffLock) -> None:
        action()
        yield_to_waiters(lock)

    monkeypatch.setattr(HandoffLock, "yield_to_waiters", run_then_yield)


def _l1_placements_of(
    directory: KeyDirectory, instance_id: str, keys: list[ObjectKey]
) -> int:
    """Count the L1 placements of ``instance_id`` that readers are given,
    by ``lookup`` and by ``list_keys``."""
    _, listed = directory.list_keys(tier=Tier.L1, instance_id=instance_id)
    looked_up = [
        placement
        for placements in directory.lookup(keys)
        for placement in placements
        if placement.tier == Tier.L1 and placement.instance_id == instance_id
    ]
    return len(looked_up) + len(listed)


def test_fence_rejects_a_part_size_below_one():
    with pytest.raises(ValueError, match="fence_part_size"):
        KeyDirectory(fence_part_size=0)


def test_fence_hides_the_l1_placements_before_it_removes_them(
    monkeypatch: pytest.MonkeyPatch,
):
    """From the first part on, no reader is given an L1 placement of the
    fenced instance, also not one the fence has still to remove; a reader
    waits for one part, not for the fence."""
    directory = KeyDirectory(fence_part_size=1)
    keys = _fill_for_a_fence(directory)
    assert _l1_placements_of(directory, "node-a", keys) == 12
    seen_between_parts: list[tuple[int, int]] = []

    def read() -> None:
        seen_between_parts.append(
            (
                _l1_placements_of(directory, "node-a", keys),
                # Still to remove: node-b holds 2 of the L1 placements.
                directory.stats().l1_count - 2,
            )
        )

    _between_fence_parts(monkeypatch, lambda: _run_on_another_thread(read))

    directory.fence_instance("node-a")

    assert len(seen_between_parts) >= 3, "the fence took more than one part"
    assert [visible for visible, _ in seen_between_parts] == [0] * len(
        seen_between_parts
    )
    still_to_remove = [remaining for _, remaining in seen_between_parts]
    assert min(still_to_remove) > 0, "each read came before the last removal"
    assert still_to_remove == sorted(still_to_remove, reverse=True)
    assert directory.stats().l1_count == 2
    [beside_node_b] = directory.lookup([keys[2]])
    assert [p.instance_id for p in beside_node_b] == ["node-b"]
    [beside_l2] = directory.lookup([keys[4]])
    assert [(p.instance_id, p.tier) for p in beside_l2] == [("node-a", Tier.L2)]


def test_fence_in_parts_equals_fence_in_one_part():
    in_parts = KeyDirectory(fence_part_size=1)
    in_one_part = KeyDirectory(fence_part_size=1_000_000)
    in_parts.enable_blend_lookup(chunk_size=3, probe_stride=1)
    in_one_part.enable_blend_lookup(chunk_size=3, probe_stride=1)
    keys = _fill_for_a_fence(in_parts)
    _fill_for_a_fence(in_one_part)

    in_parts.fence_instance("node-a")
    in_one_part.fence_instance("node-a")

    # Keys, placements, token bindings and the L1 reverse index.
    assert in_parts.capture() == in_one_part.capture()
    assert in_parts.lookup(keys) == in_one_part.lookup(keys)
    assert in_parts.list_keys() == in_one_part.list_keys()
    stats = in_parts.stats()
    expected = in_one_part.stats()
    assert (stats.num_keys, stats.num_placements) == (4, 4)
    assert (stats.l1_count, stats.l1_size_bytes) == (2, 2048)
    assert (stats.l2_count, stats.l2_size_bytes) == (2, 2048)
    assert stats.l1_keys_by_instance == {"node-b": 2}
    assert (
        stats.num_keys,
        stats.num_placements,
        stats.l1_keys_by_instance,
        stats.l1_count,
        stats.l1_size_bytes,
        stats.l2_count,
        stats.l2_size_bytes,
        stats.blend,
    ) == (
        expected.num_keys,
        expected.num_placements,
        expected.l1_keys_by_instance,
        expected.l1_count,
        expected.l1_size_bytes,
        expected.l2_count,
        expected.l2_size_bytes,
        expected.blend,
    )


def test_fence_keeps_what_other_instances_store_between_parts(
    monkeypatch: pytest.MonkeyPatch,
):
    """Batches of other instances are applied while a fence is in
    progress, also on keys the fence has still to visit."""
    directory = KeyDirectory(fence_part_size=1)
    keys = _fill_for_a_fence(directory)
    late_stores = [
        _batch(instance_id="node-c", seq=seq, keys=[key])
        for seq, key in enumerate(keys, start=1)
    ]

    def store_once() -> None:
        if late_stores:
            batch = late_stores.pop()
            _run_on_another_thread(lambda: directory.consume(batch))

    _between_fence_parts(monkeypatch, store_once)

    directory.fence_instance("node-a")

    assert len(late_stores) < 4, "stores happened during the fence"
    for batch in late_stores:
        directory.consume(batch)
    assert _l1_placements_of(directory, "node-a", keys) == 0
    assert _l1_placements_of(directory, "node-c", keys) == 12
    assert directory.stats().l1_keys_by_instance == {"node-b": 2, "node-c": 6}


def test_capture_fails_while_a_fence_is_in_progress(monkeypatch: pytest.MonkeyPatch):
    """A half-fenced directory is never captured: restored, it would
    bring back L1 placements that no later fence can find."""
    directory = KeyDirectory(fence_part_size=1)
    _fill_for_a_fence(directory)
    captures: list[str] = []

    def capture() -> None:
        try:
            directory.capture()
        except CaptureConflictError:
            captures.append("conflict")
        else:
            captures.append("captured")

    _between_fence_parts(monkeypatch, lambda: _run_on_another_thread(capture))

    directory.fence_instance("node-a")

    assert captures, "a capture ran during the fence"
    assert set(captures) == {"conflict"}
    monkeypatch.undo()
    restored = KeyDirectory()
    restored.restore(directory.capture())
    assert restored.list_keys() == directory.list_keys(), "the next capture works"


# -- Shared locations ----------------------------------------------------------


def test_shared_pool_dedups_across_reporters():
    """Stores of one key into the same shared pool by different
    instances upsert a single placement."""
    directory = KeyDirectory()
    directory.consume(
        _batch(
            instance_id="node-a",
            seq=1,
            keys=[_key(1)],
            tier=Tier.L2,
            backend="s3",
            shared=True,
            size_bytes=100,
        )
    )
    directory.consume(
        _batch(
            instance_id="node-b",
            seq=1,
            keys=[_key(1)],
            tier=Tier.L2,
            backend="s3",
            shared=True,
            size_bytes=100,
        )
    )
    [placements] = directory.lookup([_key(1)])
    assert len(placements) == 1
    assert placements[0].shared is True
    assert placements[0].instance_id == "node-b"  # last reporter


def test_shared_pool_delete_from_any_reporter():
    directory = KeyDirectory()
    directory.consume(
        _batch(
            instance_id="node-a",
            seq=1,
            keys=[_key(1)],
            tier=Tier.L2,
            backend="s3",
            shared=True,
        )
    )
    directory.consume(
        _batch(
            instance_id="node-b",
            seq=1,
            keys=[_key(1)],
            event_type=CacheEventType.DELETE,
            tier=Tier.L2,
            backend="s3",
            shared=True,
        )
    )
    [placements] = directory.lookup([_key(1)])
    assert placements == []


def test_fencing_drops_l1_and_keeps_l2():
    """Fencing is scoped to L1: memory dies with the reporting stream (a
    shared-L1 pool controller clears its pool by restarting), while L2
    bytes persist across restarts and their placements survive — private
    and shared alike."""
    directory = KeyDirectory()
    # Shared L1 pool (e.g. CXL) reported by its controller stream.
    directory.consume(
        _batch(
            instance_id="pool-controller",
            incarnation=1,
            seq=1,
            keys=[_key(1)],
            tier=Tier.L1,
            backend="cxl",
            shared=True,
        )
    )
    # Private L2 and shared L2 from an ordinary instance.
    directory.consume(
        _batch(
            instance_id="node-b",
            incarnation=1,
            seq=1,
            keys=[_key(2)],
            tier=Tier.L2,
            backend="fs",
        )
    )
    directory.consume(
        _batch(
            instance_id="node-b",
            incarnation=1,
            seq=2,
            keys=[_key(2)],
            tier=Tier.L2,
            backend="s3",
            shared=True,
        )
    )
    # Controller restart: its L1 pool placements are fenced.
    directory.fence_instance("pool-controller")
    # Instance restart: its L2 placements (private and shared) survive.
    directory.fence_instance("node-b")
    p1, p2 = directory.lookup([_key(1), _key(2)])
    assert p1 == []  # L1 pool contents fenced with their reporting stream
    assert sorted((p.tier, p.backend) for p in p2) == [
        (Tier.L2, "fs"),
        (Tier.L2, "s3"),
    ]


def test_fencing_keeps_shared_placement_re_reported_elsewhere():
    """A shared placement upserted by a later reporter survives the
    original reporter's restart: the fence matches each placement's
    recorded reporter, not the stale reverse-index entry."""
    directory = KeyDirectory()
    directory.consume(
        _batch(
            instance_id="node-a",
            incarnation=1,
            seq=1,
            keys=[_key(1)],
            tier=Tier.L2,
            backend="s3",
            shared=True,
        )
    )
    directory.consume(
        _batch(
            instance_id="node-b",
            seq=1,
            keys=[_key(1)],
            tier=Tier.L2,
            backend="s3",
            shared=True,
        )
    )
    # node-a restarts; the placement's reporter of record is now node-b.
    directory.fence_instance("node-a")
    [p1] = directory.lookup([_key(1)])
    assert [p.instance_id for p in p1] == ["node-b"]


def test_fence_instance_drops_l1_and_keeps_l2():
    directory = KeyDirectory()
    directory.consume(_batch(instance_id="node-a", seq=1, keys=[_key(1)]))
    directory.consume(
        _batch(
            instance_id="node-a",
            seq=2,
            keys=[_key(1)],
            tier=Tier.L2,
            backend="s3",
            shared=True,
        )
    )
    directory.fence_instance("node-a")  # L2 bytes persist in the pool
    [placements] = directory.lookup([_key(1)])
    assert [(p.tier, p.shared) for p in placements] == [(Tier.L2, True)]


def test_controller_stream_reports_shared_events():
    """A shared medium's controller is just another emitter: it reports
    under its own stream id, and its deletes match instance-reported
    shared placements."""
    directory = KeyDirectory()
    directory.consume(
        _batch(
            instance_id="node-a",
            seq=1,
            keys=[_key(1)],
            tier=Tier.L2,
            backend="s3",
            shared=True,
        )
    )
    # Controller-driven eviction removes the instance-reported placement.
    directory.consume(
        _batch(
            instance_id="pool-controller",
            seq=1,
            keys=[_key(1)],
            event_type=CacheEventType.DELETE,
            tier=Tier.L2,
            backend="s3",
            shared=True,
        )
    )
    assert directory.lookup([_key(1)]) == [[]]


def test_empty_instance_id_is_unconstructible():
    with pytest.raises(ValueError, match="instance_id"):
        _batch(instance_id="")


def test_same_backend_private_and_shared_are_distinct_placements():
    """The same (tier, backend) can hold both a private and a shared
    placement of one key — sharedness is part of the identity."""
    directory = KeyDirectory()
    directory.consume(
        _batch(instance_id="node-a", seq=1, keys=[_key(1)], tier=Tier.L2, backend="fs")
    )
    directory.consume(
        _batch(
            instance_id="node-a",
            seq=2,
            keys=[_key(1)],
            tier=Tier.L2,
            backend="fs",
            shared=True,
        )
    )
    [placements] = directory.lookup([_key(1)])
    assert sorted(p.shared for p in placements) == [False, True]


# -- Object groups ------------------------------------------------------------


def _grouped_key(hash_byte: int, group: int, rank: int = 0) -> ObjectKey:
    return ObjectKey(
        chunk_hash=bytes([hash_byte]) * 4,
        model_name="m",
        kv_rank=rank,
        object_group_id=group,
    )


def test_a_key_expands_to_its_stored_copies_in_other_groups():
    directory = KeyDirectory()
    directory.consume(
        _batch(keys=[_grouped_key(1, 0), _grouped_key(1, 2), _grouped_key(1, 1)])
    )

    assert directory.get_keys_across_object_groups([_grouped_key(1, 0)]) == [
        _grouped_key(1, 0),
        _grouped_key(1, 1),
        _grouped_key(1, 2),
    ]


def test_expansion_reaches_only_groups_this_chunk_is_stored_in():
    """Exact, not inferred: another chunk's groups say nothing about this one."""
    directory = KeyDirectory()
    directory.consume(_batch(keys=[_grouped_key(1, 0), _grouped_key(1, 1)]))
    directory.consume(_batch(seq=2, keys=[_grouped_key(2, 0)]))

    assert directory.get_keys_across_object_groups([_grouped_key(2, 0)]) == [
        _grouped_key(2, 0)
    ]


def test_expansion_keeps_rank_and_namespace_apart():
    """Only the object group may differ: another rank of the same chunk is a
    different key, not another group of this one."""
    directory = KeyDirectory()
    directory.consume(_batch(keys=[_grouped_key(1, 1, rank=1)]))

    assert directory.get_keys_across_object_groups([_grouped_key(1, 0)]) == [
        _grouped_key(1, 0)
    ]


def _tp_key(hash_byte: int, group: int, world_size: int, rank: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=bytes([hash_byte]) * 4,
        model_name="m",
        kv_rank=ObjectKey.ComputeKVRank(world_size, rank, world_size, rank),
        object_group_id=group,
    )


def test_a_chunk_copies_lookup_reaches_every_group_and_rank_of_its_setup():
    """A key names its chunk for a delete: every stored group and rank of the
    same parallel setup, each once, but not another world size's copy."""
    directory = KeyDirectory()
    stored = [
        _tp_key(1, 0, 2, 0),
        _tp_key(1, 0, 2, 1),
        _tp_key(1, 1, 2, 1),
        _tp_key(1, 0, 1, 0),
    ]
    directory.consume(_batch(keys=stored))

    copies = directory.get_stored_keys_of_chunks(
        [_tp_key(1, 0, 2, 0), _tp_key(1, 1, 2, 1)]
    )

    assert sorted(copies, key=lambda k: (k.object_group_id, k.kv_rank)) == [
        _tp_key(1, 0, 2, 0),
        _tp_key(1, 0, 2, 1),
        _tp_key(1, 1, 2, 1),
    ]
    assert len(copies) == len(set(copies))


def test_an_unstored_key_expands_to_itself():
    """A lookup of content nobody holds still answers for the key it asked
    about, with no placements, as it did before."""
    assert KeyDirectory().get_keys_across_object_groups([_grouped_key(9, 0)]) == [
        _grouped_key(9, 0)
    ]


def test_expansion_drops_groups_once_their_copies_are_deleted():
    directory = KeyDirectory()
    directory.consume(_batch(keys=[_grouped_key(1, 0), _grouped_key(1, 1)]))
    directory.consume(
        _batch(seq=2, event_type=CacheEventType.DELETE, keys=[_grouped_key(1, 1)])
    )

    assert directory.get_keys_across_object_groups([_grouped_key(1, 0)]) == [
        _grouped_key(1, 0)
    ]
