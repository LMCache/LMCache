# SPDX-License-Identifier: Apache-2.0
"""LookupModule: lookup, prefetch polling, and session lifecycle."""

# Standard
from dataclasses import dataclass, field, replace
from functools import partial
import threading
import time

# First Party
from lmcache.v1.common.attn_window import DEFAULT_ATTN_WINDOW_DESC, AttnWindowDesc
from lmcache.v1.common.custom_types import IPCCacheServerKey, PrefetchStatus
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.token_codec import TOKEN_STRIDE, unpack_token_ids
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    L1ManagerId,
    ObjectKey,
    PrefetchHandle,
    PrefetchTaskSpec,
    ipc_key_to_grouped_object_keys,
    ipc_key_to_object_keys,
)
from lmcache.v1.distributed.bitmap_ops.fold import fold_unfold_grouped
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.otel_init import register_gauge
from lmcache.v1.multiprocess.engine_context import (
    LayoutDescEntry,
    MPCacheServerContext,
    check_chunk_hash_key,
    finish_lookup_read,
)
from lmcache.v1.multiprocess.engine_module import (
    DiscoverableModule,
    EngineModule,
    ModuleBuildContext,
)
from lmcache.v1.multiprocess.kv_load_policy import (
    DefaultKVLoadPolicy,
    KVLoadContext,
    KVLoadPolicy,
    create_kv_load_policy,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.session import Session

logger = init_logger(__name__)

# Stateless, so one instance can serve every LookupModule.
_DEFAULT_LOAD_POLICY = DefaultKVLoadPolicy({})


def _key_chunk_hashes(
    hasher: TokenHasher,
    key: IPCCacheServerKey,
    start: int = 0,
    end: int | None = None,
) -> list[bytes]:
    """Chunk hashes of ``key`` for ``[start, end)``.

    Hashes the key's tokens, or takes the hashes a client computed instead
    (see ``IPCCacheServerKey.chunk_hashes``); both give the same result.

    Args:
        hasher: The server's token hasher.
        key: Key carrying ``token_bytes`` or ``chunk_hashes``.
        start: Token-level start index (must be chunk-aligned).
        end: Token-level end index (must be chunk-aligned).

    Returns:
        List of ``bytes`` hash values for chunks in ``[start, end)``.
    """
    if not key.chunk_hashes:
        return hasher.compute_packed_chunk_hashes(key.token_bytes, start=start, end=end)
    hashes = hasher.client_chunk_hashes(key)
    num_complete = len(hashes)
    # An arriving key holds exactly end // chunk_size hashes
    # (check_chunk_hash_key); copies narrowed to a lock range keep them all.
    if end is not None:
        num_complete = min(num_complete, end // hasher.chunk_size)
    return hashes[start // hasher.chunk_size : num_complete]


def _key_unfull_chunk_hashes(
    hasher: TokenHasher,
    key: IPCCacheServerKey,
    num_full_chunks: int,
    boundaries: list[int],
) -> list[bytes]:
    """Hashes of the unfull chunks of ``key``'s own tokens ending at ``boundaries``.

    Each unfull chunk is hashed like a full chunk, chaining from the rolling
    hash of the ``num_full_chunks`` full chunks before it, which are hashed
    once for all boundaries.

    Args:
        hasher: The server's token hasher.
        key: Key carrying ``token_bytes`` up to every boundary.
        num_full_chunks: Full chunks below every boundary.
        boundaries: Token counts the unfull chunks reach, each inside chunk
            ``num_full_chunks`` (above its start, below its end).

    Returns:
        One hash per boundary, in order.
    """
    stride = hasher.chunk_size * TOKEN_STRIDE
    view = memoryview(key.token_bytes)
    # Chain from the raw hash values: compute_packed_chunk_hashes returns
    # them as bytes, which only the blake3 hasher can chain from.
    prefix_hash = None
    for offset in range(0, num_full_chunks * stride, stride):
        prefix_hash = hasher.hash_packed_chunk(
            view[offset : offset + stride], prefix_hash
        )
    unfull_start = num_full_chunks * stride
    return [
        TokenHasher.hash_to_bytes(
            hasher.hash_packed_chunk(
                view[unfull_start : boundary * TOKEN_STRIDE], prefix_hash
            )
        )
        for boundary in boundaries
    ]


def _chunk_major_object_keys(
    per_group: list[list[ObjectKey]],
    num_chunks: int,
) -> list[ObjectKey]:
    """Flatten per-object-group key rows chunk-major.

    ``ipc_key_to_object_keys`` returns one chunk-ordered row per object group,
    each holding every object of a chunk before the next chunk. LRU recency
    follows the touch list's order (its first key ends up most recently used),
    so a group-major flatten makes eviction drop one whole object group before
    the next and leaves no complete prefix chunk of a hybrid model. Listing
    chunk 0 of every group first keeps whole prefix chunks together, the same
    order the prefetch-completion touch uses.

    Groups can hold different object counts per chunk (a replicated or DCP
    sharded group stores fewer objects than a per-rank one), so each row is
    sliced with its own stride rather than an element-wise ``zip``.

    Args:
        per_group: Key rows, one per object group, as returned by
            :func:`ipc_key_to_object_keys` for the same chunk hashes.
        num_chunks: Number of chunks every row was expanded from; must be
            positive.

    Returns:
        The keys of chunk 0 of every group, then chunk 1, and so on, keeping
        the row order within each chunk.

    Raises:
        ValueError: If ``num_chunks`` is not positive or a row does not hold a
            whole number of chunks.
    """
    if num_chunks <= 0:
        raise ValueError(
            f"_chunk_major_object_keys: num_chunks must be positive, got {num_chunks}"
        )
    strides: list[int] = []
    for row in per_group:
        stride, remainder = divmod(len(row), num_chunks)
        if remainder:
            raise ValueError(
                f"_chunk_major_object_keys: a row of {len(row)} objects does "
                f"not split into {num_chunks} chunks"
            )
        strides.append(stride)
    return [
        obj_key
        for chunk_index in range(num_chunks)
        for row, stride in zip(per_group, strides, strict=True)
        for obj_key in row[chunk_index * stride : (chunk_index + 1) * stride]
    ]


def resolve_prefetched_obj_keys(
    ctx: MPCacheServerContext,
    key: IPCCacheServerKey,
    hit_chunks: int,
    locked_gids: tuple,
    token_hasher: TokenHasher,
    lookup_layout: LayoutDescEntry | None = None,
) -> list[ObjectKey]:
    """Resolve the subset of a request range that lookup actually locked.

    ``key.worker_id=None`` resolves every KV rank for scheduler-owned cleanup.

    Args:
        ctx: The server context holding the registered layouts.
        key: The IPC key for the token range to resolve.
        hit_chunks: The absolute hit boundary in chunks.
        locked_gids: The locked groups, or an empty tuple for all groups.
        token_hasher: The registered hasher for the key's model and world size.
        lookup_layout: Original attention windows and shard counts, if available.

    Returns:
        The object keys in the range actually locked by lookup.
    """
    registry = ctx.layout_desc_registry
    chunk_size = token_hasher.chunk_size
    chunk_hashes = _key_chunk_hashes(token_hasher, key, start=key.start, end=key.end)
    if not chunk_hashes:
        return []

    start_chunk = key.start // chunk_size
    end_chunk = start_chunk + len(chunk_hashes)
    layout = lookup_layout or registry.require_registration(
        key.model_name, key.world_size
    )
    group_windows = layout.attn_desc.num_chunks_in_sw
    shard_replication_desc = layout.shard_replication_desc

    obj_keys: list[ObjectKey] = []
    for group_idx, window in enumerate(group_windows):
        if locked_gids and group_idx not in locked_gids:
            continue
        if hit_chunks < 0:
            if window >= 0:
                continue
            lo, hi = start_chunk, end_chunk
        else:
            # Locked range per ``unfold``: the whole hit prefix for full
            # attention, its trailing ``window`` chunks otherwise.
            lo = 0 if window < 0 else max(0, hit_chunks - window)
            lo = max(lo, start_chunk)
            hi = min(hit_chunks, end_chunk)
        if lo >= hi:
            continue
        group_hashes = chunk_hashes[lo - start_chunk : hi - start_chunk]
        obj_keys.extend(
            ipc_key_to_object_keys(
                key, group_hashes, [group_idx], shard_replication_desc
            )[0]
        )
    return obj_keys


@dataclass
class _PrefetchJob:
    handle: PrefetchHandle
    # Sliding window of each submitted key row, in row order; empty when no
    # prefetch was submitted.
    row_windows: tuple[int, ...]
    request_id: str
    # Tokens LMCache was asked to look up, past the engine-covered prefix
    # (hit-rate denominator): the full chunks, plus the sub-chunk tail when the
    # lookup probes the unfull chunk; 0 on early exits.
    requested_tokens: int
    token_hasher: TokenHasher
    num_object_groups: int = 1
    attn_desc: AttnWindowDesc = DEFAULT_ATTN_WINDOW_DESC
    # First chunk of the looked-up range (``key.start``); chunks below it are
    # engine-covered and skipped, so the status offsets hits back to absolute.
    start_chunk: int = 0
    # Engine-held chunks below ``key.start``, reported as ``apc_covered_tokens``;
    # equals ``start_chunk`` except on a declined lookup, which offsets no hits.
    engine_covered_chunks: int = 0
    # Request-level view on every path: the whole prompt and the engine's own
    # prefix-cache hit from the ``engine_computed_tokens`` hint (0 without it).
    prompt_tokens: int = 0
    engine_hit_tokens: int = 0
    # Captured at lookup time so the ``MP_LOOKUP_PREFETCH_END`` event can
    # carry them as labels.  ``model_name`` lets dashboards slice hit rate
    # per model in multi-model deployments; ``cache_salt`` slices per
    # tenant / isolation domain (an empty string means no salt set).
    model_name: str = ""
    cache_salt: str = ""
    # Names the ``lookup()`` branch that returned before submitting a prefetch
    # task; empty on the normal path.
    early_exit_reason: str = ""
    # The lookup key, for the unfull-chunk stage that runs once the hit is
    # known; None on early exits, which never probe an unfull chunk.
    unfull_chunk_lookup_key: IPCCacheServerKey | None = None
    # Set once the prefetch result can be queried. ``wait_prefetch_status``
    # waits on it.
    finished: threading.Event = field(default_factory=threading.Event)
    lookup_key: IPCCacheServerKey | None = None
    registration: LayoutDescEntry | None = None
    generation: int = 0
    abandoned: bool = False

    @property
    def chunk_size(self) -> int:
        """Return the effective logical tokens per LMCache chunk."""
        return self.token_hasher.chunk_size


def _claim_abandon_locked(job: _PrefetchJob | None) -> PrefetchHandle | None:
    if job is None:
        return None
    was_abandoned, job.abandoned = job.abandoned, True
    req_id = getattr(job.handle, "prefetch_request_id", -1)
    has_handle = req_id != -1 and (not isinstance(req_id, int) or req_id >= 0)
    return job.handle if not was_abandoned and has_handle else None


class LookupModule(DiscoverableModule, EngineModule):
    """Handles lookup, prefetch polling, lock release, and session lifecycle.

    Owns the prefetch-job bookkeeping (``_prefetch_jobs``) and exposes
    handlers for the LOOKUP, QUERY_PREFETCH_STATUS, FREE_LOOKUP_LOCKS, and
    END_SESSION request types.

    Args:
        ctx: Shared engine context providing storage manager, token hasher,
            session manager, event bus, layout descriptor registry, and
            chunk size.
        load_policy: Decides per lookup whether to serve the request or let
            the engine recompute it. Defaults to ``DefaultKVLoadPolicy``.
    """

    module_name = "lookup"

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> EngineModule | None:
        """Build the lookup module; it applies to every configuration."""
        return cls(
            build_ctx.engine_context,
            create_kv_load_policy(
                build_ctx.mp_config.kv_load_policy,
                build_ctx.mp_config.runtime_plugin_config.extra_config,
            ),
        )

    def __init__(
        self,
        ctx: MPCacheServerContext,
        load_policy: KVLoadPolicy = _DEFAULT_LOAD_POLICY,
    ) -> None:
        self._ctx = ctx
        self._load_policy = load_policy
        self._prefetch_jobs: dict[str, _PrefetchJob] = {}
        self._gen_seq: int = 0
        self._active_gen: dict[str, int] = {}
        self._in_flight_lookups: dict[str, tuple[int, threading.Event]] = {}
        self._inline_status_replay: dict[str, tuple[int, PrefetchStatus]] = {}
        self._lookup_unfull_boundaries: dict[str, int] = {}
        self._prefetch_job_lock = threading.Lock()
        ctx.session_manager.destroy_listeners.append(self._release_unconsumed_lookup)
        self._setup_metrics()

    @property
    def context(self) -> MPCacheServerContext:
        """Return the shared engine context. Exposed for testing only."""
        return self._ctx

    def report_status(self) -> dict[str, int]:
        """Return module-specific status information.

        Returns:
            Dictionary with the count of active prefetch jobs.
        """
        return {
            "active_prefetch_jobs": self._active_prefetch_count(),
        }

    def close(self) -> None:
        """Stop releasing the unconsumed lookups of destroyed sessions."""
        listeners = self._ctx.session_manager.destroy_listeners
        if self._release_unconsumed_lookup in listeners:
            listeners.remove(self._release_unconsumed_lookup)

    # -----------------------------------------------------------------
    # Handlers
    # -----------------------------------------------------------------

    @request_handler(HandlerType.BLOCKING)
    def lookup(
        self,
        key: IPCCacheServerKey,
        tp_size: int,
        engine_id: str | None = None,
        return_status: bool = False,
    ) -> PrefetchStatus | None:
        """Submit a prefix lookup.

        Hashes the key, submits a prefetch task to the storage manager,
        and registers the job under ``key.request_id`` for later polling
        via query_prefetch_status. When the KV load policy declines the
        request, no prefetch is submitted and the job reports zero hits.

        Before a prefetch that could load from an L2 adapter, publishes the
        token bindings of the looked-up chunks for cache-event subscribers.

        Args:
            key: Cache key with request_id embedded.
            tp_size: Legacy wire field; ignored (kept for payload arity).
            engine_id: Optional ID shared with the registering workers.
            return_status: Return an already-finished status inline if ready.

        Raises:
            ValueError: If ``key`` carries chunk hashes while cache events
                need token ids, or not one per complete chunk of
                ``[0, end)`` (see ``check_chunk_hash_key``).
        """
        check_chunk_hash_key(self._ctx, key)
        generation = self._begin_request_generation(key.request_id)
        try:
            return self._execute_lookup(key, engine_id, return_status, generation)
        finally:
            self._finish_request_generation(key.request_id, generation)

    def _execute_lookup(
        self,
        key: IPCCacheServerKey,
        engine_id: str | None,
        return_status: bool,
        generation: int,
    ) -> PrefetchStatus | None:
        model_name, world_size = key.model_name, key.world_size
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_REQUEST_START,
                session_id=key.request_id,
            )
        )
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_LOOKUP_PREFETCH_START,
                session_id=key.request_id,
            )
        )

        registration = self._ctx.layout_desc_registry.get_registration(
            model_name, world_size, engine_id
        )
        if registration is None:
            logger.error(
                "No GPU context found for model %s with world size %d during lookup!",
                model_name,
                world_size,
            )
            return self._register_empty_prefetch_job(
                key,
                token_hasher=self._ctx.default_token_hasher,
                early_exit_reason="no_gpu_context",
                return_status=return_status,
                generation=generation,
            )

        token_hasher = registration.token_hasher
        chunk_size = token_hasher.chunk_size
        chunk_hashes = _key_chunk_hashes(token_hasher, key, end=key.end)
        # A prompt shorter than one chunk has no full-chunk hash. A connector
        # that loads unfull chunks still sends its unaligned length, so carry
        # on: the empty job below probes the tail stored inside chunk 0. An
        # aligned end (0 here) asks for no tail, so it returns now.
        if not chunk_hashes and key.end % chunk_size == 0:
            return self._register_empty_prefetch_job(
                key,
                token_hasher=token_hasher,
                early_exit_reason="empty_chunk_hashes",
                return_status=return_status,
                generation=generation,
            )

        # Chunk-aligned tokens submitted for lookup; the full-chunk prefetch
        # and the load policy work on these.
        requested_tokens = len(chunk_hashes) * chunk_size
        # Sub-chunk trailing tokens past the last full chunk. A lookup that
        # probes the unfull chunk can hit them (a tail saved by
        # ``save_unfull_chunk``), so they join its hit-rate denominator; a
        # connector that does not load unfull chunks sends an aligned end,
        # which leaves none.
        unfull_tail_tokens = max(0, min(key.end, key.num_tokens) - requested_tokens)

        # Guard with has_subscribers() to avoid allocating the metadata dict
        # (including dtype/shape list comprehensions) when no subscriber is
        # listening (e.g. lookup hash logger is disabled).
        if self._ctx.event_bus.has_subscribers(EventType.MP_LOOKUP):
            layout_desc = registration.layout_desc
            self._ctx.event_bus.publish(
                Event(
                    event_type=EventType.MP_LOOKUP,
                    session_id=key.request_id,
                    metadata={
                        "request_id": key.request_id,
                        "chunk_hashes": chunk_hashes,
                        "model_name": model_name,
                        "chunk_size": chunk_size,
                        "seq_len": key.num_tokens,
                        "dtypes": [str(d) for d in layout_desc.dtypes],
                        "shapes": [list(s) for s in layout_desc.shapes],
                        # Empty for a key carrying client-computed hashes.
                        "token_ids": unpack_token_ids(key.token_bytes),
                    },
                )
            )

        # Submit one key row per (object group, kv rank), each with its own
        # attention window.
        attn_desc = registration.attn_desc
        shard_replication_desc = registration.shard_replication_desc
        session = self._ctx.session_manager.get_or_create(key.request_id, token_hasher)
        start_chunk = min(max(0, key.start // chunk_size), len(chunk_hashes))
        # The engine-covered prefix is never looked up, so it is excluded from
        # the hit-rate denominator and reported separately.
        looked_up_tokens = requested_tokens - start_chunk * chunk_size
        # The paths below that probe the unfull chunk also count its tokens,
        # so a tail hit can never push the hit rate above 1.
        probed_tokens = looked_up_tokens + unfull_tail_tokens
        with self._prefetch_job_lock:
            if self._active_gen.get(key.request_id) == generation:
                session.update_from_key(key)
                session.begin_lookup(key, registration)

        group_layout_descs = registration.group_layout_descs
        if not group_layout_descs:
            logger.error(
                "No group layout descs found for model %s with world size %d "
                "during lookup!",
                model_name,
                world_size,
            )
            return self._register_empty_prefetch_job(
                key,
                token_hasher=token_hasher,
                early_exit_reason="no_group_layout_descs",
                return_status=return_status,
                registration=registration,
                generation=generation,
            )

        if not self._load_policy.should_load(
            KVLoadContext(
                request_id=key.request_id,
                model_name=model_name,
                chunk_size=chunk_size,
                num_lookup_tokens=requested_tokens,
                request_configs=key.request_configs,
            )
        ):
            # Report a miss without prefetching: nothing is fetched from L2
            # and no read lock is taken, so the engine has nothing to release.
            # requested_tokens stays non-zero so hit-rate metrics count the
            # declined tokens as unserved.
            return self._register_empty_prefetch_job(
                key,
                requested_tokens=looked_up_tokens,
                token_hasher=token_hasher,
                num_object_groups=attn_desc.num_object_groups,
                attn_desc=attn_desc,
                engine_covered_chunks=start_chunk,
                early_exit_reason="load_policy_recompute",
                return_status=return_status,
                registration=registration,
                generation=generation,
            )

        # Keep the covered prefix's recency without locking or prefetching
        # it. After the load policy, so a declined lookup leaves no trace.
        # Chunk-major, so LRU eviction drops trailing chunks of every group
        # rather than a whole object group (see _chunk_major_object_keys).
        if start_chunk:
            self._ctx.storage_manager.touch_cached_keys(
                _chunk_major_object_keys(
                    ipc_key_to_object_keys(
                        key,
                        chunk_hashes[:start_chunk],
                        list(range(attn_desc.num_object_groups)),
                        shard_replication_desc,
                    ),
                    start_chunk,
                )
            )

        # Prefetch only [start, end); status offsets hits back to absolute.
        suffix_hashes = chunk_hashes[start_chunk:]
        if not suffix_hashes:
            # Every full chunk is engine-covered, or there is none: nothing to
            # lock or prefetch. The empty job still reports the covered prefix
            # as the hit and probes the unfull chunk after it.
            return self._register_empty_prefetch_job(
                key,
                requested_tokens=probed_tokens,
                token_hasher=token_hasher,
                num_object_groups=attn_desc.num_object_groups,
                attn_desc=attn_desc,
                start_chunk=start_chunk,
                engine_covered_chunks=start_chunk,
                probe_unfull_chunk=True,
                return_status=return_status,
                registration=registration,
                generation=generation,
            )

        # The prefetch can commit chunks to L1 that this server's engine never
        # stored: copies loaded from a shared L2 or a P2P peer. Bind their
        # tokens first, as STORE does, so the cache events can announce them.
        # Without an L2 adapter nothing can be loaded.
        if (
            self._ctx.event_bus.has_subscribers(EventType.MP_TOKENS)
            and self._ctx.storage_manager.l2_adapters()
        ):
            token_ids = unpack_token_ids(key.token_bytes)
            token_offsets = [
                (start_chunk + index) * chunk_size
                for index in range(len(suffix_hashes))
            ]
            self._ctx.event_bus.publish(
                Event(
                    event_type=EventType.MP_TOKENS,
                    session_id=key.request_id,
                    metadata={
                        "chunk_hashes": suffix_hashes,
                        "token_chunks": [
                            token_ids[offset : offset + chunk_size]
                            for offset in token_offsets
                        ],
                        "token_offsets": token_offsets,
                        "parent_hashes": [
                            chunk_hashes[start_chunk - 1] if start_chunk else None,
                            *suffix_hashes[:-1],
                        ],
                    },
                )
            )

        # Only sets an event: the callback runs on the prefetch controller's
        # thread, or on this one when the request is served from L1 alone.
        finished = threading.Event()
        spec = PrefetchTaskSpec(
            key_groups=ipc_key_to_grouped_object_keys(
                key,
                suffix_hashes,
                list(range(attn_desc.num_object_groups)),
                group_layout_descs,
                attn_desc,
                shard_replication_desc,
            ),
            on_prefetch_finished=lambda _hits, _l1_owners: finished.set(),
        )
        handle = self._ctx.storage_manager.submit_prefetch_task(
            spec,
            external_request_id=key.request_id,
        )
        return self._finalize_prefetch_job(
            _PrefetchJob(
                handle=handle,
                row_windows=tuple(row.sliding_window_size for row in spec.key_groups),
                request_id=key.request_id,
                requested_tokens=probed_tokens,
                token_hasher=token_hasher,
                num_object_groups=attn_desc.num_object_groups,
                attn_desc=attn_desc,
                start_chunk=start_chunk,
                engine_covered_chunks=start_chunk,
                prompt_tokens=key.num_tokens,
                engine_hit_tokens=int(
                    (key.request_configs or {}).get(
                        "lmcache.hint.engine_computed_tokens", 0
                    )
                ),
                model_name=model_name,
                cache_salt=key.cache_salt,
                unfull_chunk_lookup_key=key,
                finished=finished,
                lookup_key=key,
                registration=registration,
                generation=generation,
            ),
            return_status=return_status,
        )

    @request_handler(HandlerType.BLOCKING)
    def query_prefetch_status(self, request_id: str) -> PrefetchStatus:
        """Poll restorable tokens and advisory FULL coverage for a prefetch job.

        Args:
            request_id: The external request ID passed in the lookup key.

        Returns:
            Status with the restorable token count when complete, None in
            that field while pending, or zero for a miss or unknown request.
            FULL coverage is advisory and available for recurrent groups.
            Polling a completed job consumes it.
        """
        with self._prefetch_job_lock:
            job = self._prefetch_jobs.get(request_id)
            replayed = self._pop_replay_locked(request_id) if job is None else None
            in_flight = (
                self._active_in_flight_locked(request_id)
                if job is None and replayed is None
                else None
            )
        if replayed is not None:
            return replayed
        if in_flight is not None:
            return PrefetchStatus()
        if job is None:
            logger.warning(
                "Prefetch job for request %s not found (already completed or invalid)",
                request_id,
            )
            return PrefetchStatus(restorable_hit_tokens=0)

        result = self._consume_prefetch_result(job)
        return result if result is not None else PrefetchStatus()

    @request_handler(HandlerType.BLOCKING)
    def wait_prefetch_status(
        self,
        request_id: str,
        timeout: float,
    ) -> int | None:
        """Block until a prefetch job completes, then return its hit tokens.

        Waits for the daemon to publish the result without busy-polling.
        A completed result is consumed before the hit tokens are returned.

        Args:
            request_id: The external request ID passed in the lookup key.
            timeout: Maximum number of seconds to wait for the prefetch.

        Returns:
            Hit tokens (int) when done, None if the wait timed out, 0 if the
            request_id is unknown (already completed and consumed, or invalid).
        """
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            with self._prefetch_job_lock:
                job = self._prefetch_jobs.get(request_id)
                replayed = self._pop_replay_locked(request_id) if job is None else None
                in_flight = (
                    self._active_in_flight_locked(request_id)
                    if job is None and replayed is None
                    else None
                )
            if replayed is not None:
                return replayed.restorable_hit_tokens
            if in_flight is not None:
                remaining = max(0.0, deadline - time.monotonic())
                if not in_flight.wait(remaining):
                    return None
                continue
            break
        if job is None:
            logger.warning(
                "Prefetch job for request %s not found (already completed or invalid)",
                request_id,
            )
            return 0

        if not job.finished.wait(max(0.0, deadline - time.monotonic())):
            return None
        return self.query_prefetch_status(request_id).restorable_hit_tokens

    @request_handler(HandlerType.BLOCKING)
    def free_lookup_locks(
        self,
        key: IPCCacheServerKey,
        tp_size: int,
        extra_ranges: tuple[tuple[int, int], ...] = (),
    ) -> None:
        """Release read locks acquired during lookup.

        Hashes are computed only for chunks in ``[start, end)`` to avoid
        unnecessary work on tokens outside that range.
        ``start`` and ``end`` must be aligned to ``chunk_size``; it is the
        caller's responsibility to align the boundaries as desired. ``end``
        may be unaligned only at a lookup's hit boundary, where the lookup
        locked the unfull chunk ending at ``end``.

        Only the keys the prefetch actually read-locked are released: the
        key's range is floored to the current lookup's ``start``, and each
        extra range resolves against its own boundaries.

        Releases the same per-object count the lookup reserved (each
        group's :meth:`ShardReplicationDesc.num_kv_readers`).

        The release is derived from the lookup result recorded on the
        session (hit length, lock model, L1 owners). If that result has not
        been consumed yet it is handed over here first. While the prefetch
        is still running nothing is released: its locks still belong to the
        prefetch controller and expire with the read-lock TTL.

        Args:
            key: Cache key whose read locks should be released.
            tp_size: Legacy wire field; ignored (kept for payload arity).
            extra_ranges: Lock ranges left over from this request's earlier,
                abandoned lookups, or from the current lookup's hit beyond
                what the engine loads, as ``(start, end)`` token pairs. Each
                end must be that lookup's hit boundary, so the range resolves
                to exactly the keys it locked (sliding-window groups translate
                from the hit). An unaligned end releases the unfull chunk
                ending there too.

        Raises:
            ValueError: If ``key`` carries chunk hashes the server cannot use
                (see ``check_chunk_hash_key``).
        """
        if key.start >= key.end and not extra_ranges:
            return

        check_chunk_hash_key(self._ctx, key)
        with self._prefetch_job_lock:
            getattr(self, "_inline_status_replay", {}).pop(key.request_id, None)
        session = self._ctx.session_manager.get(key.request_id)
        if session is None:
            return
        lookup_layout = (
            session.lookup_layout
            or self._ctx.layout_desc_registry.require_registration(
                key.model_name, key.world_size
            )
        )
        token_hasher = lookup_layout.token_hasher
        chunk_size = token_hasher.chunk_size
        if session.prefetch_hit_chunks < 0:
            # The lookup result has not reached the session yet (no
            # QUERY/WAIT_PREFETCH_STATUS consumed it). Hand it over now so
            # the release below sees the real hit length, lock model and L1
            # owners. While the prefetch is still running its locks belong
            # to the prefetch controller, which settles them itself in
            # _finish_request; releasing them here would double-decrement,
            # so leave them to the controller and the read-lock TTL.
            with self._prefetch_job_lock:
                job = self._prefetch_jobs.get(key.request_id)
            if job is not None and self._consume_prefetch_result(job) is None:
                logger.warning(
                    "free_lookup_locks for request %s while its prefetch is "
                    "still running; leaving its locks to the prefetch controller",
                    key.request_id,
                )
                return

        hit_chunks = session.prefetch_hit_chunks
        if hit_chunks < 0:
            # No lookup result exists (never looked up, or the session was
            # recreated after END_SESSION). L1 locks are anonymous refcounts:
            # guessing a range could strip a concurrent reader's lock.
            logger.warning(
                "free_lookup_locks for request %s without a lookup result; "
                "nothing to release",
                key.request_id,
            )
            return
        # Release exactly the groups the prefetch locked (std lookup: all;
        # CB prefix leg: its prefix set) -- releasing an unlocked group
        # would drop another request's lock on the shared object key.
        lookup_key = session.lookup_ipc_key
        lock_floor = lookup_key.start if lookup_key is not None else 0
        effective_start = max(key.start, lock_floor)
        obj_keys: list[ObjectKey] = []
        if key.start < key.end:
            # The lookup never locked below its own ``start``.
            obj_keys.extend(
                resolve_prefetched_obj_keys(
                    self._ctx,
                    replace(key, start=effective_start),
                    hit_chunks,
                    session.prefetch_locked_gids,
                    token_hasher,
                    lookup_layout,
                )
            )
        for range_start, range_end in extra_ranges:
            if range_start >= range_end:
                continue
            # An abandoned lookup's range ends at its hit boundary, so the
            # range is its own lock model: resolve with that hit, not the
            # current lookup's.
            obj_keys.extend(
                resolve_prefetched_obj_keys(
                    self._ctx,
                    replace(key, start=range_start, end=range_end),
                    range_end // chunk_size,
                    session.prefetch_locked_gids,
                    token_hasher,
                    lookup_layout,
                )
            )
        # A range ending inside a chunk ends at a lookup's hit boundary, so
        # that lookup locked the unfull chunk ending there: release it too.
        bounds = getattr(self, "_lookup_unfull_boundaries", None)
        with self._prefetch_job_lock:
            rec = bounds.get(key.request_id) if bounds is not None else None
            primary_end = key.end if rec is None else (rec or 0)
            if rec is not None and not (effective_start < primary_end <= key.end):
                primary_end = 0
            elif rec and bounds is not None:
                bounds[key.request_id] = 0
        ranges = [(effective_start, primary_end), *extra_ranges]
        for boundary in [
            end
            for start, end in ranges
            if start < end and replace(key, end=end).has_unfull_chunk(chunk_size)
        ]:
            obj_keys.extend(
                self._all_object_keys(
                    key,
                    _key_unfull_chunk_hashes(
                        token_hasher, key, boundary // chunk_size, [boundary]
                    ),
                    chunk_size,
                    lookup_layout,
                )
            )
        if not obj_keys:
            return

        owners = self._ctx.get_read_owners(key.request_id)
        desc = lookup_layout.shard_replication_desc
        if owners is None:
            finish_lookup_read(self._ctx, key, obj_keys, None, desc)
            return
        # The session records the L1 of every key its current lookup locked.
        # Only an abandoned lookup's keys that the re-lookup did not lock
        # again are missing from it: the storage manager finds the L1 that
        # holds each of them read-locked.
        recorded = [obj_key for obj_key in obj_keys if obj_key in owners]
        unrecorded = [obj_key for obj_key in obj_keys if obj_key not in owners]
        if recorded:
            finish_lookup_read(self._ctx, key, recorded, owners, desc)
        if unrecorded:
            logger.warning(
                "free_lookup_locks for request %s: %d of %d keys are not in "
                "the current lookup's lock record; releasing them on the L1 "
                "that holds them read-locked",
                key.request_id,
                len(unrecorded),
                len(obj_keys),
            )
            finish_lookup_read(self._ctx, key, unrecorded, None, desc)

    @request_handler(HandlerType.BLOCKING)
    def end_session(self, request_id: str) -> None:
        """Remove the session for a finished request.

        Args:
            request_id: The request ID whose session should be removed.
        """
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_VLLM_END_SESSION,
                metadata={"request_id": request_id},
            )
        )
        session = self._ctx.session_manager.remove(request_id)
        if session is None:
            self._release_unconsumed_request_id(request_id)
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_REQUEST_END,
                session_id=request_id,
            )
        )
        if session is None:
            logger.warning("Session %s not found, skipping touch", request_id)
            return
        if session.lookup_ipc_key is None:
            logger.warning(
                "Session %s has no lookup ipc key, skipping touch",
                request_id,
            )
            return

        chunk_hashes = [TokenHasher.hash_to_bytes(h) for h in session.get_hashes(0)]
        obj_keys = self._all_object_keys(
            session.lookup_ipc_key, chunk_hashes, lookup_layout=session.lookup_layout
        )
        # unified touch of all keys, which include retrieved and stored keys
        # TODO(chunxiaozheng): when l2 is enabled, the prefetched keys from l2 are temp
        #  and will be deleted after finish_read, when we touch all keys,
        #  these keys has been deleted and will not be touched.
        self._ctx.storage_manager.touch_cached_keys(obj_keys)

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _begin_request_generation(self, request_id: str) -> int:
        with self._prefetch_job_lock:
            self._gen_seq += 1
            gen = self._gen_seq
            self._active_gen[request_id] = gen
            prev_in_flight = self._in_flight_lookups.get(request_id)
            if prev_in_flight is not None:
                prev_in_flight[1].set()
            self._in_flight_lookups[request_id] = (gen, threading.Event())
            self._inline_status_replay.pop(request_id, None)
            self._lookup_unfull_boundaries.pop(request_id, None)
            abandon = _claim_abandon_locked(self._prefetch_jobs.pop(request_id, None))
        if abandon is not None:
            self._ctx.storage_manager.abandon_prefetch_task(abandon)
        return gen

    def _clear_in_flight_locked(self, request_id: str, generation: int) -> None:
        in_flight = getattr(self, "_in_flight_lookups", None)
        if in_flight is None:
            return
        entry = in_flight.get(request_id)
        if entry is not None and entry[0] == generation:
            in_flight.pop(request_id, None)
            entry[1].set()

    def _finish_request_generation(self, request_id: str, generation: int) -> None:
        with self._prefetch_job_lock:
            self._clear_in_flight_locked(request_id, generation)

    def _active_in_flight_locked(self, request_id: str) -> threading.Event | None:
        in_flight = getattr(self, "_in_flight_lookups", None)
        if in_flight is None:
            return None
        entry = in_flight.get(request_id)
        if entry is not None and entry[0] == self._active_gen.get(request_id):
            return entry[1]
        return None

    def _pop_replay_locked(self, request_id: str) -> PrefetchStatus | None:
        replay = getattr(self, "_inline_status_replay", {}).pop(request_id, None)
        if replay is not None and replay[0] == self._active_gen.get(request_id):
            return replay[1]
        return None

    def _is_job_current_locked(self, job: _PrefetchJob) -> bool:
        active = getattr(self, "_active_gen", {}).get(job.request_id)
        return not job.abandoned and job.generation in (0, active)

    def _inline_session_if_current(
        self, job: _PrefetchJob
    ) -> tuple[bool, Session | None]:
        has_sess = job.registration is not None
        sess = self._ctx.session_manager.get(job.request_id) if has_sess else None
        with self._prefetch_job_lock:
            ok = self._is_job_current_locked(job) and (not has_sess or sess is not None)
            if not ok:
                job.abandoned = True
                if self._prefetch_jobs.get(job.request_id) is job:
                    del self._prefetch_jobs[job.request_id]
        return ok, sess

    def _release_superseded_inline(
        self, job: _PrefetchJob, owners: dict[ObjectKey, L1ManagerId]
    ) -> None:
        if owners and job.lookup_key is not None:
            reg = job.registration
            desc = reg.shard_replication_desc if reg else DEFAULT_SHARD_REPLICATION_DESC
            finish_lookup_read(self._ctx, job.lookup_key, list(owners), owners, desc)

    def _all_object_keys(
        self,
        key: IPCCacheServerKey,
        chunk_hashes: list[bytes],
        chunk_size: int | None = None,
        lookup_layout: LayoutDescEntry | None = None,
    ) -> list[ObjectKey]:
        """Resolve every object key of a request across all object groups.

        Args:
            key: The IPC key (model/world/worker, salt).
            chunk_hashes: Chunk hashes to resolve keys for.
            chunk_size: Effective full chunk size when resolving an
                unfull chunk; adds it to object identity.

        Returns:
            The object keys of all groups and kv ranks for ``chunk_hashes``.
        """
        registry = self._ctx.layout_desc_registry
        layout = lookup_layout or registry.require_registration(
            key.model_name, key.world_size
        )
        attn_desc = layout.attn_desc
        shard_replication_desc = layout.shard_replication_desc
        per_group = ipc_key_to_object_keys(
            key,
            chunk_hashes,
            list(range(attn_desc.num_object_groups)),
            shard_replication_desc,
            chunk_size,
        )
        return [obj_key for group_keys in per_group for obj_key in group_keys]

    def _finalize_prefetch_job(
        self, job: _PrefetchJob, *, return_status: bool
    ) -> PrefetchStatus | None:
        if return_status and job.finished.is_set():
            status = self._consume_prefetch_result(job, inline=True)
            if status is not None or job.abandoned:
                return status
        with self._prefetch_job_lock:
            if self._is_job_current_locked(job):
                self._prefetch_jobs[job.request_id] = job
                self._clear_in_flight_locked(job.request_id, job.generation)
                return None
            abandon = _claim_abandon_locked(job)
            self._clear_in_flight_locked(job.request_id, job.generation)
        if abandon is not None:
            self._ctx.storage_manager.abandon_prefetch_task(abandon)
        return PrefetchStatus(restorable_hit_tokens=0) if return_status else None

    def _register_empty_prefetch_job(
        self,
        key: IPCCacheServerKey,
        token_hasher: TokenHasher,
        requested_tokens: int = 0,
        num_object_groups: int = 1,
        attn_desc: AttnWindowDesc = DEFAULT_ATTN_WINDOW_DESC,
        start_chunk: int = 0,
        engine_covered_chunks: int = 0,
        early_exit_reason: str = "",
        probe_unfull_chunk: bool = False,
        return_status: bool = False,
        registration: LayoutDescEntry | None = None,
        generation: int = 0,
    ) -> PrefetchStatus | None:
        """Register a job that resolves immediately without a prefetch.

        Args:
            key: The lookup's cache key.
            token_hasher: The model's registered hasher, or the server's
                default hasher for an unregistered model.
            requested_tokens: Hit-rate denominator tokens; 0 on early exits.
            num_object_groups: Object groups of the request's layout.
            attn_desc: The request's attention window descriptor.
            start_chunk: First chunk of the looked-up range; reported as the
                hit when everything below it is engine-covered.
            engine_covered_chunks: Engine-covered chunks below ``key.start``,
                reported as ``apc_covered_tokens``.
            early_exit_reason: The ``lookup()`` branch that returned before
                submitting a prefetch; empty when the lookup simply had
                nothing to fetch.
            probe_unfull_chunk: Probe the unfull chunk after the hit prefix;
                set when every full chunk is engine-covered or the prompt has
                no full chunk.
            return_status: Whether to consume and return the status inline.
        """
        finished = threading.Event()
        finished.set()
        return self._finalize_prefetch_job(
            _PrefetchJob(
                handle=PrefetchHandle(
                    prefetch_request_id=-1,
                    external_request_id=key.request_id,
                    total_requested_keys=0,
                    submit_time=time.monotonic(),
                ),
                row_windows=(),
                request_id=key.request_id,
                requested_tokens=requested_tokens,
                token_hasher=token_hasher,
                num_object_groups=num_object_groups,
                attn_desc=attn_desc,
                start_chunk=start_chunk,
                engine_covered_chunks=engine_covered_chunks,
                prompt_tokens=key.num_tokens,
                engine_hit_tokens=int(
                    (key.request_configs or {}).get(
                        "lmcache.hint.engine_computed_tokens", 0
                    )
                ),
                model_name=key.model_name,
                cache_salt=key.cache_salt,
                early_exit_reason=early_exit_reason,
                unfull_chunk_lookup_key=key if probe_unfull_chunk else None,
                finished=finished,
                lookup_key=key,
                registration=registration,
                generation=generation,
            ),
            return_status=return_status,
        )

    def _consume_prefetch_result(
        self, job: _PrefetchJob, *, inline: bool = False
    ) -> PrefetchStatus | None:
        """Hand a finished prefetch result over to the request's session.

        Takes the result from the storage manager (each result is returned
        once), records the model-wide hit length, lock model and retained L1
        owners on the session, emits ``MP_LOOKUP_PREFETCH_END`` and drops the
        job. This is the only path that moves lookup state into the session,
        so ``query_prefetch_status`` and ``free_lookup_locks`` cannot disagree
        about what a lookup locked.

        Returns:
            The restorable hit and advisory FULL coverage for recurrent groups.
            The restorable hit includes any read-locked partial chunk.
            FULL coverage uses the common contiguous prefix across FULL rows.
            None while the prefetch is still running (the job is kept so a
            later call can resolve it).
        """
        if inline:
            with self._prefetch_job_lock:
                ok = self._is_job_current_locked(job)
                abandon = None if ok else _claim_abandon_locked(job)
            if not ok:
                if abandon is not None:
                    self._ctx.storage_manager.abandon_prefetch_task(abandon)
                return PrefetchStatus(restorable_hit_tokens=0)

        result = self._ctx.storage_manager.query_prefetch_status(job.handle)
        if result is None:
            return None

        session: Session | None = None
        if inline:
            ok, session = self._inline_session_if_current(job)
            if not ok:
                self._release_superseded_inline(job, result.l1_owners)
                return PrefetchStatus(restorable_hit_tokens=0)

        if job.row_windows:
            found_count, _retain = fold_unfold_grouped(
                result.hit_cells, job.row_windows
            )
            l1_found_count, _l1_retain = fold_unfold_grouped(
                result.l1_hit_cells, job.row_windows
            )
        else:
            # Nothing was submitted (early exit), so nothing can be hit.
            found_count = 0
            l1_found_count = 0

        # The fold covers only the looked-up sub-range: the tier split is
        # attributed on it, so the covered prefix never counts as an L1 hit.
        l1_chunks = min(l1_found_count, found_count)
        l2_chunks = found_count - l1_chunks
        # The engine resolves the hit in absolute chunks; shift it back.
        found_count += job.start_chunk

        # Record the model-wide hit length on the session so a later
        # free_lookup_locks can reconstruct which keys the prefetch
        # read-locked (see ``unfold``: full-attention groups lock the whole
        # hit prefix, sliding-window groups only its in-window suffix).
        # The unfull chunk's owners join the full chunks', so a retrieve and
        # free_lookup_locks release it on the L1 that holds its locks.
        if session is None:
            session = self._ctx.session_manager.get_or_create(
                job.request_id, job.token_hasher
            )
        layout = session.lookup_layout
        unfull_chunk_boundary, unfull_chunk_probes, unfull_chunk_owners = (
            self._lock_unfull_chunk(job.unfull_chunk_lookup_key, found_count, layout)
            if job.unfull_chunk_lookup_key is not None and layout is not None
            else (0, 0, {})
        )
        all_owners = {**result.l1_owners, **unfull_chunk_owners}
        chunk_size = job.chunk_size
        covered_tokens = job.engine_covered_chunks * chunk_size
        # A locked unfull chunk extends the full-chunk hit up to its boundary.
        # Only its tokens past the hit prefix are added: the returned count
        # also holds the engine-covered prefix, which the hit counters exclude.
        # Unfull chunks are probed in L1 only, so the tail is an L1 hit.
        unfull_hit_tokens = (
            unfull_chunk_boundary - found_count * chunk_size
            if unfull_chunk_boundary
            else 0
        )
        l1_hit_tokens = l1_chunks * chunk_size + unfull_hit_tokens
        hit_tokens = (l1_chunks + l2_chunks) * chunk_size + unfull_hit_tokens
        # Prefix served by either cache: both ranges start at 0 and overlap in
        # the sub-chunk gap below the lookup start, so take the longer, not the sum.
        request_hit_tokens = max(job.engine_hit_tokens, covered_tokens + hit_tokens)
        restorable_tokens = unfull_chunk_boundary or found_count * chunk_size
        full_hit_tokens = None
        if "recurrent" in job.attn_desc.group_kinds and result.found_cells:
            # Presence before the joint lookup trims unlocked objects. This
            # boundary is advisory and never extends the retrieve or lock range.
            full_rows = [
                row
                for row, window in zip(result.found_cells, job.row_windows, strict=True)
                if window < 0
            ]
            if full_rows:
                full_chunks = min(row.count_leading_ones() for row in full_rows)
                full_hit_tokens = max(
                    restorable_tokens, (job.start_chunk + full_chunks) * chunk_size
                )
        status = PrefetchStatus(
            restorable_hit_tokens=restorable_tokens,
            full_hit_tokens=full_hit_tokens,
        )
        req_id = job.request_id
        has_sess = job.registration is not None
        live_sess = (
            self._ctx.session_manager.get(req_id) if (inline and has_sess) else session
        )
        aborted_inline = False
        with self._prefetch_job_lock:
            is_current = self._is_job_current_locked(job)
            if inline and (not is_current or (has_sess and live_sess is None)):
                job.abandoned = True
                if self._prefetch_jobs.get(req_id) is job:
                    del self._prefetch_jobs[req_id]
                self._clear_in_flight_locked(req_id, job.generation)
                aborted_inline = True
            else:
                if is_current:
                    target_session = live_sess if live_sess is not None else session
                    target_session.record_prefetch_result(
                        found_count,
                        tuple(range(job.attn_desc.num_object_groups)),
                        all_owners,
                    )
                if self._prefetch_jobs.get(req_id) is job:
                    del self._prefetch_jobs[req_id]
                bounds = getattr(self, "_lookup_unfull_boundaries", None)
                if bounds is not None and is_current:
                    bounds[req_id] = unfull_chunk_boundary
                    if inline:
                        self._inline_status_replay[req_id] = (job.generation, status)
                        self._clear_in_flight_locked(req_id, job.generation)
        if aborted_inline:
            self._release_superseded_inline(job, all_owners)
            return PrefetchStatus(restorable_hit_tokens=0)
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_LOOKUP_PREFETCH_END,
                session_id=req_id,
                metadata={
                    "found_count": found_count,
                    "requested_tokens": job.requested_tokens,
                    # Hit-rate counters cover only the looked-up range; the
                    # engine-covered prefix gets its own field.
                    "apc_covered_tokens": covered_tokens,
                    "hit_tokens": hit_tokens,
                    "l1_hit_tokens": l1_hit_tokens,
                    "l2_hit_tokens": l2_chunks * chunk_size,
                    # Request-level view: the whole prompt as denominator and
                    # what the engine plus LMCache served as numerator.
                    "prompt_tokens": job.prompt_tokens,
                    "engine_hit_tokens": job.engine_hit_tokens,
                    "request_hit_tokens": request_hit_tokens,
                    "l1_hit_keys": result.l1_hit_count,
                    "l2_hit_keys": result.l2_hit_count,
                    "early_exit_reason": job.early_exit_reason,
                    "unfull_chunk_boundary": unfull_chunk_boundary,
                    "unfull_chunk_probes": unfull_chunk_probes,
                    "model_name": job.model_name,
                    "cache_salt": job.cache_salt,
                },
            )
        )
        return status

    def _lock_unfull_chunk(
        self,
        key: IPCCacheServerKey,
        hit_chunks: int,
        registration: LayoutDescEntry,
    ) -> tuple[int, int, dict[ObjectKey, L1ManagerId]]:
        """Read-lock the longest unfull chunk L1 holds after the hit prefix.

        This is the lookup's second stage: it runs once the full-chunk hit is
        known and only looks inside the next chunk, so a tail stored after
        ``hit_chunks`` chunks is found however far ``key.end`` reaches.
        Candidate boundaries are ``key.end`` (an exact tail) and the points of
        ``lmcache.hint.unfull_chunk_grid`` below it, longest first; without
        the hint only ``key.end``.

        Args:
            key: The lookup key; the unfull chunks are hashed from its tokens.
            hit_chunks: Full chunks the lookup hit.
            registration: Snapshot retained for the tail probe.

        Returns:
            The locked unfull chunk's boundary (token count, 0 when none was
            locked), the number of boundaries checked, and the L1 owner of
            each locked key.

        Note:
            Each candidate is tried with its own L1-only prefetch, longest
            first, until one hits. Shorter candidates are never locked, so a
            read-once (temporary) tail below the hit survives; a candidate
            some object group misses is released by the prefetch itself.
        """
        token_hasher = registration.token_hasher
        attn_desc = registration.attn_desc
        chunk_size = token_hasher.chunk_size
        hit_tokens = hit_chunks * chunk_size
        last_boundary = min(key.end, hit_tokens + chunk_size - 1)
        grid = int((key.request_configs or {}).get("lmcache.hint.unfull_chunk_grid", 0))
        # An exact hit has the lookup's own length (a disaggregated decode
        # resuming where its prefill stopped).
        candidate_boundaries: list[int] = (
            [key.end] if hit_tokens < key.end == last_boundary else []
        )
        if grid:
            candidate_boundaries.extend(
                boundary
                for boundary in range(last_boundary // grid * grid, hit_tokens, -grid)
                if boundary != key.end
            )
        # A connector that does not load unfull chunks sends an aligned end
        # and no grid, so it has no candidate. A key carrying chunk hashes
        # has no tokens to hash an unfull chunk from. A server without an
        # unfull-chunk L1 holds no unfull chunks.
        group_layout_descs = registration.group_unfull_chunk_layout_descs
        if (
            not candidate_boundaries
            or key.chunk_hashes
            or not self._ctx.stores_unfull_chunks
            or not group_layout_descs
        ):
            return 0, 0, {}
        object_group_ids = list(range(attn_desc.num_object_groups))
        shard_replication_desc = registration.shard_replication_desc
        unfull_chunk_hashes = _key_unfull_chunk_hashes(
            token_hasher,
            key,
            hit_chunks,
            candidate_boundaries,
        )
        for num_checked, (boundary, unfull_chunk_hash) in enumerate(
            zip(candidate_boundaries, unfull_chunk_hashes, strict=True), start=1
        ):
            key_groups = ipc_key_to_grouped_object_keys(
                key,
                [unfull_chunk_hash],
                object_group_ids,
                group_layout_descs,
                attn_desc,
                shard_replication_desc,
                chunk_size,
            )
            handle = self._ctx.storage_manager.submit_prefetch_task(
                PrefetchTaskSpec(
                    key_groups=key_groups,
                    # No L2 adapter: served from L1, complete on submit.
                    allowed_l2_memory_tags=frozenset(),
                ),
                external_request_id=key.request_id,
            )
            result = self._ctx.storage_manager.query_prefetch_status(handle)
            assert result is not None, "an L1-only prefetch completes on submit"
            # A partial hit keeps no lock, so a miss here holds nothing.
            hit, _retain = fold_unfold_grouped(
                result.hit_cells, [row.sliding_window_size for row in key_groups]
            )
            if hit:
                return boundary, num_checked, result.l1_owners
        return 0, len(candidate_boundaries), {}

    def _release_unconsumed_request_id(self, request_id: str) -> None:
        with self._prefetch_job_lock:
            self._active_gen.pop(request_id, None)
            in_flight = self._in_flight_lookups.pop(request_id, None)
            if in_flight is not None:
                in_flight[1].set()
            self._inline_status_replay.pop(request_id, None)
            self._lookup_unfull_boundaries.pop(request_id, None)
            abandon = _claim_abandon_locked(self._prefetch_jobs.pop(request_id, None))
        if abandon is not None:
            self._ctx.storage_manager.abandon_prefetch_task(abandon)

    def _release_unconsumed_lookup(self, session: Session) -> None:
        """Abandon the destroyed session's lookup job if its result was never
        queried, which releases every lock the lookup holds.

        A queried lookup has no job left: the retrieve or FREE_LOOKUP_LOCKS
        releases its locks.
        """
        self._release_unconsumed_request_id(session.request_id)

    def _active_prefetch_count(self) -> int:
        """Return the number of active prefetch jobs (thread-safe)."""
        with self._prefetch_job_lock:
            return len(self._prefetch_jobs)

    def _setup_metrics(self) -> None:
        """Register OTel observable gauges for lookup module metrics."""
        _gauge = partial(register_gauge, "lmcache.mp_server")
        _gauge(
            "lmcache_mp.active_prefetch_jobs",
            "Number of active prefetch jobs",
            self._active_prefetch_count,
        )
