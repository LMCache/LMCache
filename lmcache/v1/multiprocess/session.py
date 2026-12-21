# SPDX-License-Identifier: Apache-2.0
"""
Session and SessionManager for tracking per-request state
in the multiprocess cache server.
"""

# Standard
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, overload
import threading
import time

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.periodic_thread import (
    PeriodicThread,
    PeriodicThreadRegistry,
    ThreadLevel,
    ThreadRunSummary,
    create_periodic_thread,
)
from lmcache.v1.common.token_codec import TOKEN_STRIDE, num_packed_tokens
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import L1ManagerId, ObjectKey

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.multiprocess.engine_context import LayoutDescEntry

logger = init_logger(__name__)


@dataclass
class _StreamingLookup:
    start: int
    end: int
    owners: dict[ObjectKey, L1ManagerId]
    finished: bool = False

    def contains(self, start: int, end: int) -> bool:
        return self.start <= start and end <= self.end


@dataclass
class Session:
    """Tracks accumulated token IDs and computed chunk hashes for a request.

    Tokens are held in the packed form of
    :mod:`lmcache.v1.common.token_codec`, the layout that arrives on
    the wire and that blake3 hashes; only callers needing ints unpack.

    Thread-safe: all public methods are protected by an internal lock
    to allow concurrent access from multiple TP worker threads.
    """

    request_id: str
    hasher: TokenHasher
    tokens: bytes = b""
    chunk_hashes: list = field(default_factory=list)
    last_prefix_hash: Any = None
    num_chunks_processed: int = 0
    #: Tokens covered by client-computed chunk hashes (see ``update_from_key``);
    #: hashes for them are available without the tokens.
    client_hashed_tokens: int = 0
    created_at: float = field(default_factory=time.time)
    lookup_ipc_key: Optional[IPCCacheServerKey] = None
    prefetch_hit_chunks: int = -1
    prefetch_locked_gids: tuple = ()
    _prefetch_owners: dict[ObjectKey, L1ManagerId] = field(
        default_factory=dict, repr=False
    )
    _streaming_lookup: _StreamingLookup | None = field(default=None, repr=False)
    _abandoned_streaming: list[_StreamingLookup] = field(
        default_factory=list, repr=False
    )
    _released_abandoned_ranges: set[tuple[int, int]] = field(
        default_factory=set, repr=False
    )
    extras: dict[str, Any] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    lookup_layout: "LayoutDescEntry | None" = None

    def set_tokens(self, packed_token_ids: bytes) -> None:
        """Update the token sequence without rolling back to an older prefix.

        Args:
            packed_token_ids: Complete packed token sequence, starting at
                position 0.
        """
        with self._lock:
            # TP stores can arrive out of order. A late prefix must not
            # shrink the session while another rank reads its parent hash.
            if len(packed_token_ids) < len(self.tokens) and self.tokens.startswith(
                packed_token_ids
            ):
                return
            self.tokens = packed_token_ids

    def update_from_key(self, key: IPCCacheServerKey) -> None:
        """Take the request's prompt from ``key``: its tokens or its hashes.

        For a key carrying client-computed chunk hashes of ``[0, key.end)``,
        the hashes of chunks not hashed yet are appended, as hashing the
        tokens would have; chunks already hashed keep their hashes, matching
        the token path, where :meth:`set_tokens` never rehashes them.

        Args:
            key: Key carrying ``token_bytes`` or ``chunk_hashes``.

        Raises:
            ValueError: If the key's hashes cannot be used (see
                :meth:`TokenHasher.client_chunk_hashes`).
        """
        if not key.chunk_hashes:
            self.set_tokens(key.token_bytes)
            return
        hashes = self.hasher.client_chunk_hashes(key)
        with self._lock:
            if len(hashes) > self.num_chunks_processed:
                self.chunk_hashes.extend(hashes[self.num_chunks_processed :])
                self.num_chunks_processed = len(hashes)
                self.last_prefix_hash = hashes[-1]
            self.client_hashed_tokens = max(
                self.client_hashed_tokens, len(hashes) * self.hasher.chunk_size
            )

    @overload
    def get_hashes(self, start: int, end: int) -> list: ...

    @overload
    def get_hashes(self, start: int) -> list: ...

    def get_hashes(self, start: int, end: int | None = None) -> list:
        """Compute and return chunk hashes for the [start, end) token range.

        Internally computes rolling hashes up to end_chunk, skipping
        already-computed chunks.

        Two calling conventions are supported (declared via ``@overload``)::

            get_hashes(start, end)  # explicit end
            get_hashes(start)       # end = last full-chunk boundary

        Args:
            start: Start token index (must be aligned to chunk_size).
            end: End token index (must be aligned to chunk_size).
                When omitted (``None``), automatically set to the last
                full-chunk boundary of the current token sequence.

        Returns:
            List of hash values for chunks in [start_chunk, end_chunk).

        Raises:
            ValueError: If an explicit ``end`` exceeds the current tokens
                (hashing past them yields valid-looking garbage).
        """
        chunk_size = self.hasher.chunk_size
        assert start % chunk_size == 0, (
            f"start ({start}) must be a multiple of chunk_size ({chunk_size})"
        )
        start_chunk = start // chunk_size

        with self._lock:
            held = max(num_packed_tokens(self.tokens), self.client_hashed_tokens)
            if end is not None and end > held:
                raise ValueError(
                    f"get_hashes end ({end}) exceeds the session's "
                    f"{held} token(s); the session may have "
                    "been recreated after request cleanup"
                )
            if end is None:
                # No explicit end: use the last full-chunk boundary.
                # Lock must be held here because `self.tokens` may be
                # concurrently replaced by `set_tokens` from another thread.
                end = held - (held % chunk_size)
            assert end % chunk_size == 0, (
                f"end ({end}) must be a multiple of chunk_size ({chunk_size})"
            )
            end_chunk = end // chunk_size
            self._compute_hash(end_chunk)
            return self.chunk_hashes[start_chunk:end_chunk]

    def get_unfull_chunk_hash(self, boundary: int) -> Any:
        """Return the hash of the unfull chunk with boundary ``boundary``.

        A boundary is a token count: the unfull chunk covers the tokens from
        the last chunk boundary at or below it up to it,
        ``[floor(boundary / chunk_size) * chunk_size, boundary)``. It is
        hashed like a full chunk, chaining from the rolling hash of the full
        chunks before it. It has fewer than chunk_size tokens, so its hash
        differs from every full chunk's.

        Args:
            boundary: Token count the unfull chunk reaches; must not be a
                multiple of chunk_size.

        Returns:
            The unfull chunk's hash value.

        Raises:
            ValueError: If ``boundary`` is chunk-aligned or exceeds the current
                tokens.
        """
        chunk_size = self.hasher.chunk_size
        if boundary % chunk_size == 0:
            raise ValueError(
                f"unfull chunk boundary ({boundary}) must not be a multiple of "
                f"chunk_size ({chunk_size})"
            )
        with self._lock:
            num_tokens = num_packed_tokens(self.tokens)
            if boundary > num_tokens:
                raise ValueError(
                    f"unfull chunk boundary ({boundary}) exceeds the session's "
                    f"{num_tokens} token(s)"
                )
            num_full_chunks = boundary // chunk_size
            self._compute_hash(num_full_chunks)
            prefix = (
                self.chunk_hashes[num_full_chunks - 1]
                if num_full_chunks > 0
                else self.hasher.none_hash
            )
            return self.hasher.hash_packed_chunk(
                memoryview(self.tokens)[
                    num_full_chunks * chunk_size * TOKEN_STRIDE : boundary
                    * TOKEN_STRIDE
                ],
                prefix,
            )

    def _compute_hash(self, end_chunk: int) -> None:
        """Compute rolling hashes up to end_chunk.

        Uses cached state to skip already-computed chunks.

        Args:
            end_chunk: Compute hashes up to (but not including) this chunk.
        """
        stride = self.hasher.chunk_size * TOKEN_STRIDE
        # Slicing a memoryview does not copy; slicing the bytes would.
        view = memoryview(self.tokens)

        while self.num_chunks_processed < end_chunk:
            cs = self.num_chunks_processed * stride
            chunk = view[cs : cs + stride]

            prefix = (
                self.last_prefix_hash
                if self.last_prefix_hash is not None
                else self.hasher.none_hash
            )
            h = self.hasher.hash_packed_chunk(chunk, prefix)
            self.last_prefix_hash = h
            self.chunk_hashes.append(h)
            self.num_chunks_processed += 1

    def begin_lookup(
        self, key: IPCCacheServerKey, layout: "LayoutDescEntry | None" = None
    ) -> None:
        """Record a new lookup and reset the previous lookup's result."""
        with self._lock:
            current = self._streaming_lookup
            if current is not None and not current.finished:
                self._abandoned_streaming.append(current)
            self._streaming_lookup = None
            self._released_abandoned_ranges.clear()
            self.lookup_ipc_key = key
            self.lookup_layout = layout
            self.prefetch_hit_chunks = -1
            self.prefetch_locked_gids = ()
            self._prefetch_owners.clear()

    def record_prefetch_result(
        self,
        hit_chunks: int,
        locked_gids: tuple[int, ...],
        l1_owners: dict[ObjectKey, L1ManagerId] | None = None,
    ) -> None:
        """Record the lock set acquired by the current lookup."""
        with self._lock:
            self.prefetch_hit_chunks = hit_chunks
            self.prefetch_locked_gids = locked_gids
            self._prefetch_owners = dict(l1_owners) if l1_owners is not None else {}

    def get_prefetch_owners(self) -> dict[ObjectKey, L1ManagerId]:
        """Snapshot the L1 owners whose read locks this session's lookup retained."""
        with self._lock:
            return self._prefetch_owners.copy()

    def add_streaming_range(
        self,
        start: int,
        end: int,
        l1_owners: dict[ObjectKey, L1ManagerId] | None = None,
    ) -> None:
        """Record a mixed range and its L1 read-lock owners."""
        with self._lock:
            self._streaming_lookup = _StreamingLookup(start, end, dict(l1_owners or {}))

    def take_current_streaming_owners(
        self, start: int, end: int, keys: list[ObjectKey]
    ) -> dict[ObjectKey, L1ManagerId] | None:
        """Transfer ownership of the current range's still-held L1 read locks.

        Args:
            start: First token in the released range.
            end: Exclusive end of the released range.
            keys: Objects the caller resolved in that range.

        Returns:
            The taken key-to-L1-owner map, or None for a non-streaming range.
        """
        with self._lock:
            current = self._streaming_lookup
            if current is None or not current.start <= start <= current.end:
                return None
            owners = {
                key: current.owners.pop(key) for key in keys if key in current.owners
            }
            if start == current.start and end >= current.end:
                current.finished = True
            return owners

    def finish_current_streaming_retrieve(self) -> None:
        """Mark the current lookup scheduled for retrieval and lock release."""
        with self._lock:
            if self._streaming_lookup is not None:
                self._streaming_lookup.finished = True

    def take_abandoned_streaming_owners(
        self, start: int, end: int
    ) -> dict[ObjectKey, L1ManagerId] | None:
        """Take the remaining L1 read locks of one abandoned streaming lookup.

        Prefer an exact match. A multi-server caller may pass the shorter
        common prefix ending before this server's original lookup hit.

        Args:
            start: First token in the abandoned range.
            end: Exclusive end of the abandoned range.

        Returns:
            The owned key-to-L1-owner map, empty for an already released
            range of this replacement lookup, or None if no range matches.
        """
        with self._lock:
            bounds = (start, end)
            match = None
            for index, lookup in enumerate(self._abandoned_streaming):
                if (lookup.start, lookup.end) == bounds:
                    match = index
                    break
                if match is None and lookup.start == start and end < lookup.end:
                    match = index
            if match is not None:
                self._released_abandoned_ranges.add(bounds)
                return self._abandoned_streaming.pop(match).owners
            if bounds in self._released_abandoned_ranges:
                return {}
            return None

    def current_streaming_range_owners(
        self, start: int, end: int
    ) -> dict[ObjectKey, L1ManagerId] | None:
        """Snapshot the L1 owners if the current streaming lookup covers this range.

        Args:
            start: First token in the requested range.
            end: Exclusive end of the requested range.

        Returns:
            The current lookup's owners, including an empty map for an FS-only
            hit, or None if the range is outside the current streaming lookup.
        """
        with self._lock:
            current = self._streaming_lookup
            if current is None or not current.contains(start, end):
                return None
            return current.owners.copy()

    def extend_current_streaming_range(
        self, end: int, l1_owners: dict[ObjectKey, L1ManagerId]
    ) -> None:
        """Include a read-locked partial L1 chunk in the current mixed range."""
        with self._lock:
            current = self._streaming_lookup
            if current is None or end <= current.end:
                raise ValueError(
                    "partial chunk must extend the current streaming range"
                )
            current.end = end
            current.owners.update(l1_owners)


class SessionManager:
    """Thread-safe manager for per-request sessions."""

    DEFAULT_SESSION_TTL = 600  # 10 minutes
    DEFAULT_CLEANUP_INTERVAL = 60.0

    def __init__(
        self,
        hasher: TokenHasher,
        ttl: float = DEFAULT_SESSION_TTL,
        cleanup_interval: float | None = DEFAULT_CLEANUP_INTERVAL,
    ) -> None:
        self._default_hasher = hasher
        self._ttl = ttl
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()
        #: Callbacks invoked for every destroyed session, so owners of
        #: per-request state (e.g. entries in ``Session.extras``) can release
        #: it however the request ended. See :meth:`_notify_destroyed`.
        self.destroy_listeners: list[Callable[[Session], None]] = []
        self._cleanup_interval = cleanup_interval
        self._cleanup_thread: PeriodicThread | None = None
        if cleanup_interval is not None and cleanup_interval > 0:
            self._cleanup_thread = self._create_cleanup_thread(cleanup_interval)
            self._cleanup_thread.start()

    def get_or_create(
        self, request_id: str, hasher: TokenHasher | None = None
    ) -> Session:
        """Get existing session or create a new one.

        Args:
            request_id: Unique request identifier.
            hasher: Token hasher for a newly created session. Defaults to the
                manager's default hasher.

        Returns:
            The Session for this request_id.
        """
        with self._lock:
            if request_id not in self._sessions:
                self._sessions[request_id] = Session(
                    request_id=request_id, hasher=hasher or self._default_hasher
                )
                logger.debug("Created session for request_id=%s", request_id)
            return self._sessions[request_id]

    def get(self, request_id: str) -> Optional[Session]:
        """Return an existing session without creating ownership state."""
        with self._lock:
            return self._sessions.get(request_id)

    def remove(self, request_id: str) -> Optional[Session]:
        """Remove a session by request_id.

        Args:
            request_id: Unique request identifier.

        Returns:
            The removed session, or None if no session was found.
        """
        with self._lock:
            if request_id not in self._sessions:
                return None
            session = self._sessions[request_id]
            del self._sessions[request_id]
            logger.debug("Removed session for request_id=%s", request_id)
        self._notify_destroyed(session)
        return session

    def cleanup_expired(self) -> int:
        """Remove sessions that have exceeded their TTL.

        Returns:
            Number of sessions removed.
        """
        now = time.time()
        expired: list[Session] = []
        with self._lock:
            for session in self._sessions.values():
                if now - session.created_at > self._ttl:
                    expired.append(session)
            for session in expired:
                del self._sessions[session.request_id]

        for session in expired:
            self._notify_destroyed(session)
        if expired:
            logger.info("Cleaned up %d expired sessions", len(expired))
        return len(expired)

    def _notify_destroyed(self, session: Session) -> None:
        """Run every destroy listener for one removed session.

        Called without the manager lock held: a listener may take other locks
        (e.g. the storage manager's). A listener that raises is logged and
        skipped so destruction always completes.

        Args:
            session: The session that was just removed.
        """
        for listener in list(self.destroy_listeners):
            try:
                listener(session)
            except Exception:
                logger.exception(
                    "Session destroy listener failed for request_id=%s",
                    session.request_id,
                )

    def active_count(self) -> int:
        """Return the number of active sessions.

        Returns:
            Number of currently tracked sessions.
        """
        with self._lock:
            return len(self._sessions)

    def close(self) -> None:
        """Stop the background cleanup thread and unregister it."""
        if self._cleanup_thread is None:
            return

        PeriodicThreadRegistry.get_instance().unregister(self._cleanup_thread.name)
        self._cleanup_thread.stop()
        self._cleanup_thread = None

    def _create_cleanup_thread(self, cleanup_interval: float) -> PeriodicThread:
        def execute_cleanup() -> ThreadRunSummary:
            removed = self.cleanup_expired()
            return ThreadRunSummary(
                success=True,
                message=f"Removed {removed} expired sessions",
                extra_info={"removed_sessions": str(removed)},
            )

        return create_periodic_thread(
            name=f"SessionManager-cleanup-thread-{id(self):x}",
            interval=cleanup_interval,
            execute_fn=execute_cleanup,
            level=ThreadLevel.MEDIUM,
        )
