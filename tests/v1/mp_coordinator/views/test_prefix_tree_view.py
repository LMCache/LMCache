# SPDX-License-Identifier: Apache-2.0
"""PrefixTreeView: the fleet's prefix tree, compressed into branches."""

# Standard
from collections.abc import Sequence
import itertools

# First Party
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import ObjectKey, Tier
from lmcache.v1.mp_coordinator.api import (
    CacheEventBatch,
    CacheEventEntry,
    CacheEventType,
)
from lmcache.v1.mp_coordinator.views.key_directory import KeyDirectory
from lmcache.v1.mp_coordinator.views.prefix_tree_view import PrefixTreeView, chunk_id

CHUNK = 4
BACKENDS = {Tier.L1: "dram", Tier.L2: "fs"}
A = list(range(100, 112))  # three chunks
A_LONGER = A + list(range(200, 208))  # A plus two chunks
A_BRANCH = A[:4] + list(range(300, 308))  # A's first chunk, then two others


class _Server:
    """One MP server's cache events, fed to the key directory and then the
    view, in the order the coordinator registers them (by class name)."""

    def __init__(self) -> None:
        self.hasher = TokenHasher(chunk_size=CHUNK, hash_algorithm="blake3")
        self.keys = KeyDirectory()
        self.tree = PrefixTreeView(self.keys, self.hasher)
        self._seq = itertools.count(1)

    def store_prompt(
        self,
        tier: Tier,
        tokens: Sequence[int],
        groups: Sequence[int] = (0,),
        start_chunk: int = 0,
    ) -> list[ObjectKey]:
        """Store every chunk of ``tokens`` from ``start_chunk`` on, one key per
        group; return the keys in chunk order."""
        hashes = self.hasher.compute_chunk_hashes(list(tokens))
        keys = []
        entries = []
        for i in range(start_chunk, len(hashes)):
            for group in groups:
                key = ObjectKey(
                    chunk_hash=hashes[i],
                    model_name="m",
                    kv_rank=0,
                    object_group_id=group,
                )
                keys.append(key)
                entries.append(
                    CacheEventEntry(
                        key=key.to_encoded_object_key(),
                        size_bytes=100,
                        token_ids=list(tokens[i * CHUNK : (i + 1) * CHUNK]),
                        token_offset=i * CHUNK,
                    )
                )
        self._feed(tier, CacheEventType.STORE, entries)
        return keys

    def store_keys(self, tier: Tier, keys: Sequence[ObjectKey]) -> None:
        """Store keys without token content (e.g. a copy)."""
        entries = [
            CacheEventEntry(key=k.to_encoded_object_key(), size_bytes=100) for k in keys
        ]
        self._feed(tier, CacheEventType.STORE, entries)

    def delete_keys(self, tier: Tier, keys: Sequence[ObjectKey]) -> None:
        entries = [CacheEventEntry(key=k.to_encoded_object_key()) for k in keys]
        self._feed(tier, CacheEventType.DELETE, entries)

    def _feed(
        self, tier: Tier, event_type: CacheEventType, entries: list[CacheEventEntry]
    ) -> None:
        batch = CacheEventBatch(
            instance_id="mp-0",
            incarnation=1,
            seq=next(self._seq),
            event_type=event_type,
            tier=tier,
            backend=BACKENDS[tier],
            entries=entries,
        )
        self.keys.consume(batch)
        self.tree.consume(batch)


def test_a_prompt_is_one_branch_with_its_keys_in_chunk_order():
    server = _Server()
    keys = server.store_prompt(Tier.L1, A, groups=(1, 0))

    (branch,) = server.tree.branches()
    assert branch.prev is None and branch.num_chunks == 3
    assert [k.chunk_hash for k in branch.keys] == [k.chunk_hash for k in keys]
    assert [k.object_group_id for k in branch.keys] == [0, 1] * 3
    assert all(server.tree.branch_of(k) == branch.id for k in keys)
    assert server.tree.chunk_parent(keys[0]) is None
    assert server.tree.chunk_parent(keys[2]) == chunk_id(keys[0])


def test_continuing_a_prompt_extends_its_branch():
    server = _Server()
    server.store_prompt(Tier.L1, A)
    (before,) = server.tree.branches()

    server.store_prompt(Tier.L1, A_LONGER, start_chunk=3)

    (after,) = server.tree.branches()
    assert after.id == before.id and after.num_chunks == 5


def test_diverging_inside_a_branch_splits_it_and_the_head_keeps_its_id():
    server = _Server()
    server.store_prompt(Tier.L1, A)
    (old,) = server.tree.branches()

    server.store_prompt(Tier.L1, A_BRANCH, start_chunk=1)

    head, *tails = server.tree.branches()
    assert head.id == old.id and head.prev is None and head.num_chunks == 1
    assert [(t.prev, t.num_chunks) for t in tails] == [(head.id, 2), (head.id, 2)]


def test_a_fork_that_loses_a_side_joins_into_one_branch():
    server = _Server()
    keys = server.store_prompt(Tier.L1, A)
    tail = server.store_prompt(Tier.L1, A_BRANCH, start_chunk=1)
    assert len(server.tree.branches()) == 3

    server.delete_keys(Tier.L1, tail)

    (branch,) = server.tree.branches()
    assert branch.keys == tuple(keys)


def test_the_last_copy_leaving_trims_the_branch_end():
    server = _Server()
    keys = server.store_prompt(Tier.L1, A)
    server.store_keys(Tier.L2, keys[-1:])
    (branch,) = server.tree.branches()

    server.delete_keys(Tier.L1, keys[-1:])  # a copy is left on L2
    assert server.tree.branches() == [branch]

    server.delete_keys(Tier.L2, keys[-1:])  # the last copy
    (after,) = server.tree.branches()
    assert after.id == branch.id and after.keys == tuple(keys[:-1])

    server.delete_keys(Tier.L1, keys[:-1])
    assert server.tree.branches() == []


def test_one_batch_emptying_a_chunk_and_its_parent_trims_both():
    # Child first, as LRU evicts a prompt's later chunks first: collecting
    # the child also collects the parent, before the loop reaches it.
    server = _Server()
    keys = server.store_prompt(Tier.L1, A)
    (branch,) = server.tree.branches()

    server.delete_keys(Tier.L1, [keys[2], keys[1]])

    (after,) = server.tree.branches()
    assert after.id == branch.id and after.keys == (keys[0],)


def test_dropping_one_object_group_keeps_the_chunk_in_its_branch():
    server = _Server()
    # Per chunk: KV, then state.
    keys = server.store_prompt(Tier.L1, A, groups=(0, 1))
    (branch,) = server.tree.branches()
    assert branch.chunks == ((keys[0], keys[1]), (keys[2], keys[3]), (keys[4], keys[5]))

    server.delete_keys(Tier.L1, [keys[1], keys[3]])  # the states of chunks 0 and 1

    (after,) = server.tree.branches()
    assert after.id == branch.id and after.num_chunks == 3
    assert after.chunks == ((keys[0],), (keys[2],), (keys[4], keys[5]))
    assert after.keys == (keys[0], keys[2], keys[4], keys[5])
