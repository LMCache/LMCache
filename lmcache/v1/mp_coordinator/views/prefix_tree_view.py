# SPDX-License-Identifier: Apache-2.0
"""Build the fleet's compressed prefix tree from cache events."""

# Future
from __future__ import annotations

# Standard
from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, NewType
import threading

# First Party
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.mp_coordinator.api import (
    UNKNOWN_TOKEN_OFFSET,
    CacheEventBatch,
    CacheEventType,
)
from lmcache.v1.mp_coordinator.views.base import View
from lmcache.v1.mp_coordinator.views.key_directory import KeyDirectory

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.mp_coordinator.config import MPCoordinatorConfig
    from lmcache.v1.mp_coordinator.discovery import Registry

BranchId = NewType("BranchId", ObjectKey)
"""The chunk id of a branch's first chunk. It stays valid until a store or
delete moves where the branch starts."""

# Recently added chunks per (namespace, position) to search parent
_RECENT_PER_POSITION = 4096


@dataclass(frozen=True)
class Branch:
    """A run of chunks in which every chunk but the last has exactly one child;
    its keys are ordered by position, group and rank."""

    id: BranchId
    prev: BranchId | None
    keys: tuple[ObjectKey, ...]
    num_chunks: int
    chunks: tuple[tuple[ObjectKey, ...], ...] = ()


def chunk_id(key: ObjectKey) -> ObjectKey:
    """Return the id of ``key``'s chunk: the key with rank and group zeroed."""
    if key.kv_rank == 0 and key.object_group_id == 0:
        return key
    return replace(key, identity=replace(key.identity, kv_rank=0, object_group_id=0))


def _namespace(cid: ObjectKey) -> tuple[Any, ...]:
    """Return what a chunk's parent must share with it: model, salt and tags.

    Chunk hashes depend on the tokens only, so the same prompt under two
    models or salts hashes alike; the parent search must not cross them.
    """
    return (cid.model_name, cid.cache_salt, tuple(cid.identity.tags.items()))


@dataclass(eq=False)
class _Chunk:
    id: ObjectKey
    position: int
    keys: set[ObjectKey] = field(default_factory=set)
    parent: _Chunk | None = None
    children: list[_Chunk] = field(default_factory=list)


class PrefixTreeView(View):
    """A thread-safe prefix tree whose event consumer runs after the key directory.

    It stores chunks only; each read cuts the tree into branches.
    """

    def __init__(self, keys: KeyDirectory, hasher: TokenHasher) -> None:
        self._keys = keys
        self._hasher = hasher
        self._lock = threading.RLock()
        self._chunks: dict[ObjectKey, _Chunk] = {}
        self._recent: dict[tuple[Any, ...], OrderedDict[ObjectKey, None]] = {}

    @classmethod
    def from_config(
        cls, config: MPCoordinatorConfig, views: Registry[View]
    ) -> PrefixTreeView:
        """Build the view over the fleet's key directory and hash settings."""
        hasher = TokenHasher(
            chunk_size=config.chunk_size, hash_algorithm=config.hash_algorithm
        )
        return cls(views.get(KeyDirectory), hasher)

    # -- cache-event consumer ----------------------------------------------------

    def consume(self, batch: CacheEventBatch) -> None:
        """Apply one admitted batch: ``store`` grows the tree, ``delete`` trims chunks
        no copy is left of.
        """
        if batch.event_type is CacheEventType.STORE:
            with self._lock:
                self._apply_store(batch)
        elif batch.event_type is CacheEventType.DELETE:
            with self._lock:
                self._forget([entry.key.to_object_key() for entry in batch.entries])

    def fence_instance(self, instance_id: str) -> None:
        """An instance's L1 copies are gone: drop keys no copy is left of."""
        with self._lock:
            self._forget([key for chunk in self._chunks.values() for key in chunk.keys])

    # -- reads to prefix tree ----------------------------------------------------

    def branches(self) -> list[Branch]:
        """Return every branch, each after the branch it continues."""
        with self._lock:
            result: list[Branch] = []
            heads: deque[tuple[_Chunk, BranchId | None]] = deque(
                (chunk, None) for chunk in self._chunks.values() if chunk.parent is None
            )
            while heads:
                head, prev = heads.popleft()
                run = [head]
                while len(run[-1].children) == 1:
                    run.append(run[-1].children[0])
                chunks = tuple(
                    tuple(sorted(c.keys, key=lambda k: (k.object_group_id, k.kv_rank)))
                    for c in run
                )
                branch = Branch(
                    id=BranchId(head.id),
                    prev=prev,
                    keys=tuple(key for keys in chunks for key in keys),
                    num_chunks=len(run),
                    chunks=chunks,
                )
                result.append(branch)
                heads.extend((child, branch.id) for child in run[-1].children)
            return result

    def branch_of(self, key: ObjectKey) -> BranchId | None:
        """Return the branch holding ``key``'s chunk, or ``None`` if unknown."""
        with self._lock:
            chunk = self._chunks.get(chunk_id(key))
            if chunk is None:
                return None
            # Up to the branch's first chunk: a root, or a child of a fork.
            while chunk.parent is not None and len(chunk.parent.children) == 1:
                chunk = chunk.parent
            return BranchId(chunk.id)

    def chunk_parent(self, key: ObjectKey) -> ObjectKey | None:
        """Return the chunk id of the chunk ``key``'s chunk continues."""
        with self._lock:
            chunk = self._chunks.get(chunk_id(key))
            if chunk is None or chunk.parent is None:
                return None
            return chunk.parent.id

    # -- internals -----------------------------------------------------------------

    def _apply_store(self, batch: CacheEventBatch) -> None:
        # The chunks to link, with their tokens.
        linking: dict[ObjectKey, list[int]] = {}
        for entry in batch.entries:
            key = entry.key.to_object_key()
            cid = chunk_id(key)
            position = (
                entry.token_offset // len(entry.token_ids)
                if entry.token_ids and entry.token_offset != UNKNOWN_TOKEN_OFFSET
                else -1
            )
            chunk = self._chunks.get(cid)
            if chunk is None:
                chunk = _Chunk(cid, position)
                self._chunks[cid] = chunk
                linking[cid] = list(entry.token_ids)
            elif chunk.position < 0 <= position:
                # Stored earlier without its tokens, so a root with no children:
                # link it now.
                chunk.position = position
                linking[cid] = list(entry.token_ids)
            chunk.keys.add(key)
        # In position order, so a parent stored in the same batch is linked and
        # searchable first.
        for cid in sorted(linking, key=lambda c: self._chunks[c].position):
            chunk = self._chunks[cid]
            parent = self._find_parent(chunk, linking[cid])
            if parent is not None:
                chunk.parent = parent
                parent.children.append(chunk)
            if chunk.position >= 0:
                slot = (_namespace(chunk.id), chunk.position)
                recent = self._recent.setdefault(slot, OrderedDict())
                recent[chunk.id] = None
                while len(recent) > _RECENT_PER_POSITION:
                    recent.popitem(last=False)

    def _find_parent(self, chunk: _Chunk, tokens: list[int]) -> _Chunk | None:
        """Return the recent chunk one position earlier whose hash, extended by
        ``tokens``, gives ``chunk``'s hash; try the newest first."""
        if chunk.position <= 0 or not tokens:
            return None
        hasher = self._hasher
        child = chunk.id.chunk_hash
        slot = (_namespace(chunk.id), chunk.position - 1)
        for cid in reversed(self._recent.get(slot, OrderedDict())):
            prefix: Any = cid.chunk_hash
            if len(prefix) == 8:  # an int hash, stored as 8 bytes
                prefix = int.from_bytes(prefix, byteorder="big", signed=True)
            if hasher.hash_to_bytes(hasher.hash_tokens(tokens, prefix)) == child:
                return self._chunks[cid]
        return None

    def _forget(self, keys: list[ObjectKey]) -> None:
        """Drop the keys the key directory holds no copy of, then the chunks that
        leaves empty."""
        emptied = []
        for key, where in zip(keys, self._keys.lookup(keys), strict=True):
            chunk = self._chunks.get(chunk_id(key))
            if chunk is None or where:
                continue
            chunk.keys.discard(key)
            if not chunk.keys:
                emptied.append(chunk)
        for chunk in emptied:
            self._collect(chunk)

    def _collect(self, chunk: _Chunk | None) -> None:
        """Remove ``chunk`` and its emptied ancestors while they hold no key and
        continue into nothing cached.
        """
        while (
            chunk is not None
            and self._chunks.get(chunk.id) is chunk
            and not chunk.keys
            and not chunk.children
        ):
            parent = chunk.parent
            if parent is not None:
                parent.children.remove(chunk)
            del self._chunks[chunk.id]
            if chunk.position >= 0:
                slot = (_namespace(chunk.id), chunk.position)
                recent = self._recent.get(slot)
                if recent is not None:
                    recent.pop(chunk.id, None)
                    if not recent:
                        del self._recent[slot]
            chunk = parent
