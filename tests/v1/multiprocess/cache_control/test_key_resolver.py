# SPDX-License-Identifier: Apache-2.0
"""The coordinator's key resolver: tokens to chunk hashes, chunk hashes to
the keys of object group ``0`` on every rank."""

# First Party
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.multiprocess.cache_control.key_resolver import (
    hash_token_ids,
    resolve_chunk_object_keys,
)

CHUNK_SIZE = 4
CHUNKS = 2
TOKENS = list(range(CHUNKS * CHUNK_SIZE))


def _hasher() -> TokenHasher:
    return TokenHasher(chunk_size=CHUNK_SIZE, hash_algorithm="blake3")


def test_each_chunk_resolves_to_every_rank_of_group_0_with_its_tags():
    """A repeated hash names its chunk once, and every key carries the
    setup it was stored under, so it matches the stored key."""
    first, second = hash_token_ids(_hasher(), TOKENS)
    tags = {"adapter": "A", "version": "2"}

    keys, chunks = resolve_chunk_object_keys(
        [second, first, second], "m", 2, "alice", tags=tags
    )

    assert chunks == CHUNKS
    assert [key.chunk_hash for key in keys] == [second, second, first, first]
    assert [ObjectKey.WorldSizeFromKVRank(key.kv_rank) for key in keys] == [2] * 4
    assert len({key.kv_rank for key in keys}) == 2
    assert {key.object_group_id for key in keys} == {0}
    assert all(dict(key.identity.tags) == tags for key in keys)
    assert {key.cache_salt for key in keys} == {"alice"}


def test_a_sub_chunk_sequence_hashes_to_no_chunks():
    assert hash_token_ids(_hasher(), TOKENS[:2]) == []
