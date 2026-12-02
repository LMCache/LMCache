# SPDX-License-Identifier: Apache-2.0
"""Resolve a token sequence or chunk hashes to the cache object keys they map to.

Cache-control operations describe content by ``token_ids`` or chunk hashes
rather than internal :class:`ObjectKey` values, which callers cannot
construct. Tokens become chunk hashes once, in :func:`hash_token_ids`; every
resolver then expands chunk hashes:

- :func:`resolve_chunk_object_keys` gives one key per rank in object group
  ``0``, all a coordinator can name without the model's registration;
  coordinator callers reach the other groups through what the directory
  holds and how pins match. :func:`resolve_object_keys` is the same for a
  token sequence.
- :func:`resolve_grouped_chunk_keys` is the node's prefetch resolver: rows
  for every object group the model registered, each with its own layout and
  attention window.

:func:`named_chunks_of_keys` splits keys naming chunks into the parallel
setup they share and their hashes.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

# First Party
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    ObjectKeyIdentity,
    ShardReplicationDesc,
    ipc_key_to_grouped_object_keys,
    ipc_key_to_object_keys,
)

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.common.token_hasher import TokenHasher

# Hard cap on how many token ids a single token-addressed request may carry.
# Keeps the request body bounded and the synchronous hashing / key-construction
# work proportionate.
MAX_TOKEN_IDS = 1_000_000

# Hard cap on how many keys a single key-addressed request may carry, bounding
# the work one request can ask for. A delete expands each key to every stored
# copy of its chunk and sends the result to the node in batches, so this does
# not need to match the node's delete batch.
MAX_KEYS_PER_REQUEST = 10_000


def hash_token_ids(token_hasher: TokenHasher, token_ids: list[int]) -> list[bytes]:
    """Hash a token sequence's complete chunks.

    Args:
        token_hasher: Hasher configured to match the fleet's chunk size and
            hash algorithm, or the hashes will not match what the servers
            stored.
        token_ids: The token sequence, from position 0.

    Returns:
        One prefix-chained hash per complete chunk; none for a sequence
        shorter than one chunk.

    Raises:
        ValueError: ``token_ids`` exceeds the per-request cap.
    """
    if len(token_ids) > MAX_TOKEN_IDS:
        raise ValueError(
            f"too many token_ids in a single request "
            f"(limit={MAX_TOKEN_IDS}, got={len(token_ids)})"
        )
    return token_hasher.compute_chunk_hashes(list(token_ids))


def resolve_object_keys(
    token_hasher: TokenHasher,
    model_name: str,
    world_size: int,
    token_ids: list[int],
    cache_salt: str,
    *,
    tags: Mapping[str, str] | None = None,
) -> tuple[list[ObjectKey], int]:
    """Resolve a token sequence to the object keys of its complete chunks:
    :func:`resolve_chunk_object_keys` of :func:`hash_token_ids`.

    Args:
        token_hasher: Hasher configured to match the fleet's chunk size and
            hash algorithm.
        model_name: Model whose rank fan-out to use.
        world_size: Tensor-parallel world size selecting the per-rank fan-out.
        token_ids: The token sequence to resolve.
        cache_salt: Per-tenant isolation salt.
        tags: Matching tags supplied when the content was stored.

    Returns:
        ``(obj_keys, chunk_count)``; ``([], 0)`` when the sequence is shorter
        than one chunk.

    Raises:
        ValueError: ``token_ids`` exceeds the per-request cap, or a key field
            (e.g. ``cache_salt``) is invalid.
    """
    return resolve_chunk_object_keys(
        hash_token_ids(token_hasher, token_ids),
        model_name,
        world_size,
        cache_salt,
        tags=tags,
    )


def resolve_chunk_object_keys(
    chunk_hashes: list[bytes],
    model_name: str,
    world_size: int,
    cache_salt: str,
    *,
    tags: Mapping[str, str] | None = None,
) -> tuple[list[ObjectKey], int]:
    """Resolve chunks named by hash to their object keys in object group ``0``.

    Each distinct hash expands into one key per rank, in first-named order.
    The coordinator holds no KV registration, so it cannot know the model's
    other object groups.

    Args:
        chunk_hashes: The chunks' hashes; a repeated hash counts once.
        model_name: Model whose rank fan-out to use.
        world_size: Tensor-parallel world size selecting the per-rank fan-out.
        cache_salt: Per-tenant isolation salt.
        tags: Matching tags supplied when the content was stored.

    Returns:
        ``(obj_keys, chunk_count)``: one key per (distinct chunk, rank), and
        the number of distinct chunks.

    Raises:
        ValueError: A key field (e.g. ``cache_salt``) is invalid.
    """
    unique_chunk_hashes = list(dict.fromkeys(chunk_hashes))
    ipc_key = _lookup_ipc_key(model_name, world_size, cache_salt, tags=tags)
    if not unique_chunk_hashes:
        return [], 0
    obj_keys = ipc_key_to_object_keys(
        ipc_key, unique_chunk_hashes, [0], DEFAULT_SHARD_REPLICATION_DESC
    )[0]
    return obj_keys, len(unique_chunk_hashes)


def resolve_grouped_chunk_keys(
    chunk_hashes: list[bytes],
    model_name: str,
    world_size: int,
    cache_salt: str,
    group_layout_descs: dict[int, MemoryLayoutDesc],
    attn_desc: AttnWindowDesc,
    shard_replication_desc: ShardReplicationDesc,
    *,
    tags: Mapping[str, str] | None = None,
) -> list[GroupedObjectKeys]:
    """Expand chunks named by hash into prefetch key rows for every object
    group the model registered.

    One :class:`GroupedObjectKeys` row per ``(object group, kv rank)``,
    group-major, each chunk-ordered and carrying its group's layout and
    attention window -- the rows the lookup path submits.

    Args:
        chunk_hashes: The chunks to load, one row column each, in order.
        model_name: Model whose rank fan-out to use.
        world_size: Tensor-parallel world size selecting the per-rank fan-out.
        cache_salt: Per-tenant isolation salt.
        group_layout_descs: Each object group's memory layout.
        attn_desc: The model's per-group attention windows.
        shard_replication_desc: How each object group is spread over the kv
            ranks.
        tags: Matching tags supplied when the content was stored.

    Returns:
        One row per ``(object group, kv rank)``, each holding
        ``len(chunk_hashes)`` keys.

    Raises:
        ValueError: A key field (e.g. ``cache_salt``) is invalid, or a group
            has no layout.
    """
    return ipc_key_to_grouped_object_keys(
        _lookup_ipc_key(model_name, world_size, cache_salt, tags=tags),
        chunk_hashes,
        list(range(attn_desc.num_object_groups)),
        group_layout_descs,
        attn_desc,
        shard_replication_desc,
    )


@dataclass(frozen=True)
class NamedChunks:
    """Chunks named by key, split into the parallel setup that stores them
    and their chunk hashes.

    Attributes:
        model_name: Model the keys belong to.
        world_size: World size packed in the keys' ``kv_rank``.
        cache_salt: Per-tenant isolation salt.
        tags: Matching tags supplied when the content was stored.
        chunk_hashes: The distinct chunk hashes, in first-named order.
    """

    model_name: str
    world_size: int
    cache_salt: str
    tags: dict[str, str]
    chunk_hashes: list[bytes]


def named_chunks_of_keys(keys: list[ObjectKey]) -> NamedChunks:
    """Split keys naming chunks of one parallel setup into that setup and the
    chunks' hashes, ignoring each key's object group and rank.

    A key-addressed prefetch warms one model's layout, so its keys must share
    one setup.

    Args:
        keys: Keys naming the chunks.

    Returns:
        The setup the keys share and their distinct chunk hashes.

    Raises:
        ValueError: The keys disagree on model, world size, cache salt or
            tags, or their ``kv_rank`` packs no world size.
    """
    setups = {
        (
            key.identity.model_name,
            ObjectKey.WorldSizeFromKVRank(key.identity.kv_rank),
            key.identity.cache_salt,
            tuple(key.identity.tags.items()),
        )
        for key in keys
    }
    if len(setups) != 1:
        raise ValueError(
            "keys must name the same model, world size, cache_salt and tags"
        )
    [(model_name, world_size, cache_salt, tags)] = setups
    if world_size < 1:
        raise ValueError(
            "the keys' kv_rank packs no world size; pass keys as the "
            "directory lists them"
        )
    return NamedChunks(
        model_name=model_name,
        world_size=world_size,
        cache_salt=cache_salt,
        tags=dict(tags),
        chunk_hashes=list(dict.fromkeys(key.chunk_hash for key in keys)),
    )


def _lookup_ipc_key(
    model_name: str,
    world_size: int,
    cache_salt: str,
    *,
    tags: Mapping[str, str] | None = None,
) -> IPCCacheServerKey:
    """Build the lookup-side IPC key (no ``worker_id``, so every rank).

    Object keys take only the model, world size, salt and tags from it, so it
    carries no tokens.

    Raises:
        ValueError: A key field (e.g. ``cache_salt``) is invalid.
    """
    matching_tags = ObjectKeyIdentity(
        chunk_hash=b"",
        kv_rank=0,
        model_name=model_name,
        cache_salt=cache_salt,
        tags=tags or {},
    ).tags
    return IPCCacheServerKey.from_token_ids(
        model_name=model_name,
        world_size=world_size,
        worker_id=None,
        token_ids=[],
        request_id="",
        cache_salt=cache_salt,
        request_configs={
            f"lmcache.tag.{name}": value for name, value in matching_tags.items()
        },
    )
