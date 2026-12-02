# SPDX-License-Identifier: Apache-2.0
"""Admission of native KV-event bindings carried by an LMCache-driven STORE."""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from typing import TYPE_CHECKING

# First Party
from lmcache.v1.common.token_codec import TOKEN_STRIDE
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import ObjectKey, ipc_key_to_object_keys
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.transport.errors import InvalidRequestError

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.common.custom_types import IPCCacheServerKey, KVEventProfile
    from lmcache.v1.mp_observability.event_bus import EventBus
    from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
    from lmcache.v1.multiprocess.session import Session, SessionManager


def _check_hasher(session: Session, expected: TokenHasher) -> None:
    """Only reuse a request's checkpoints under the same rolling hash."""
    actual = session.hasher
    if actual is not expected and (
        actual.chunk_size,
        actual.hash_algorithm_name,
        actual.none_hash,
    ) != (expected.chunk_size, expected.hash_algorithm_name, expected.none_hash):
        raise InvalidRequestError(
            "native STORE hashing context differs from its active request"
        )


def release_store_bindings(bus: EventBus, transfer: str | None) -> None:
    """Queue release of a retained STORE behind its L1 ownership notifications."""
    if transfer is not None:
        bus.publish(
            Event(
                event_type=EventType.MP_STORE_BINDINGS_RELEASED,
                metadata={"transfer_key": transfer},
            )
        )


@dataclass(eq=False)
class StoreBindingRegistration:
    """The identity and lifetime shared by workers registered for one model/world."""

    profile: KVEventProfile
    model_name: str
    world_size: int
    active: bool = True


@dataclass
class PreparedStoreBindings:
    """Verified request hashes and storage keys for one native STORE admission."""

    object_keys: list[list[ObjectKey]]
    hasher: TokenHasher
    _first_chunk: int
    _hashes: list[bytes | int]
    _sessions: SessionManager
    _key: IPCCacheServerKey
    pending_transfer: str | None = None

    @classmethod
    def from_key(
        cls,
        ctx: MPCacheServerContext,
        key: IPCCacheServerKey,
        object_group_ids: list[int],
    ) -> PreparedStoreBindings:
        """Resolve full chunks without creating or mutating the request session.

        Args:
            ctx: Engine context with the registered layout and request sessions.
            key: Worker STORE carrying packed tokens and native bindings.
            object_group_ids: Registered groups in transfer order.

        Returns:
            The copy path's object keys and hashes to install after admission.

        Raises:
            InvalidRequestError: Tokens, range or hashing context are invalid.
        """
        layouts = ctx.layout_desc_registry
        hasher = layouts.get_token_hasher(key.model_name, key.world_size)
        if key.chunk_hashes:
            raise InvalidRequestError("native STORE bindings require packed token ids")
        if (
            key.start % hasher.chunk_size
            or not 0 <= key.start < key.end <= key.num_tokens
        ):
            raise InvalidRequestError("native STORE binding chunk range mismatch")

        start = key.start // hasher.chunk_size
        stop = key.end // hasher.chunk_size
        session = ctx.session_manager.get(key.request_id)
        hashes: list[bytes | int]
        if session is None:
            first, hashes, parent = 0, [], hasher.none_hash
        else:
            _check_hasher(session, hasher)
            first, hashes, parent = session.cached_hash_prefix(
                key.token_bytes, start, stop
            )
        stride = hasher.chunk_size * TOKEN_STRIDE
        packed = memoryview(key.token_bytes)
        for i in range(first + len(hashes), stop):
            parent = hasher.hash_packed_chunk(
                packed[i * stride : (i + 1) * stride], parent
            )
            hashes.append(parent)
        objects = ipc_key_to_object_keys(
            key,
            [TokenHasher.hash_to_bytes(h) for h in hashes[start - first :]],
            object_group_ids,
            layouts.find_shard_replication_desc(key.model_name, key.world_size),
        )
        return cls(objects, hasher, first, hashes, ctx.session_manager, key)

    def accept(self) -> None:
        """Install the verified suffix after the worker has been revalidated."""
        session = self._sessions.get_or_create(self._key.request_id, self.hasher)
        _check_hasher(session, self.hasher)
        session.update_from_packed_hashes(self._key, self._first_chunk, self._hashes)
