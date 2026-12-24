# SPDX-License-Identifier: Apache-2.0
"""Blend unified lookup FSM: prefix, local-match, coordinator, and sparse legs."""

# Standard
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
import threading
import time

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.mp_coordinator.api import BlendMatch
    from lmcache.v1.mp_coordinator.blend_client import BlendCoordinatorClient
    from lmcache.v1.multiprocess.engine_context import (
        LayoutDescEntry,
        MPCacheServerContext,
    )
    from lmcache.v1.multiprocess.modules.blend.matcher import (
        BlendTokenRangeMatcher,
    )

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import (
    CBMatchResult,
    CBUnifiedLookupResult,
    IPCCacheServerKey,
)
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.token_codec import unpack_token_ids
from lmcache.v1.common.utils import get_size_bytes
from lmcache.v1.distributed.api import (
    FULL_ATTENTION_WINDOW_CHUNKS,
    L1ManagerId,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchPriority,
    PrefetchTaskSpec,
    ShardReplicationDesc,
    get_kv_worker_ids,
    get_request_tags,
    ipc_key_to_grouped_object_keys,
)
from lmcache.v1.distributed.bitmap_ops.fold import fold_unfold_grouped
from lmcache.v1.distributed.storage_manager import PrefetchHandle
from lmcache.v1.mp_coordinator.api import BlendNamespace
from lmcache.v1.mp_coordinator.blend_client import PENDING
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.multiprocess.engine_context import (
    LayoutDescEntry,
    finish_lookup_read,
)
from lmcache.v1.multiprocess.modules.blend.matcher import (
    _unique_token_coverage,
    covered_chunks,
)
from lmcache.v1.multiprocess.modules.blend.read_set import (
    _BlendReadGroups,
    _classify_cb_read_groups,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.session import Session

logger = init_logger(__name__)


#: ``_submit_prefix_leg`` result: ``(handle, prefix_gids, row_windows,
#: n_chunks, no_gpu_context)``.
_PrefixLegSubmit = tuple[
    PrefetchHandle | None, tuple[int, ...], tuple[int, ...], int, bool
]


@dataclass
class _CBUnifiedJob:
    """Per-request poll state for non-blocking cb_unified_lookup.

    Stashed across polls because the underlying status/found polls are
    consume-once.
    """

    matches: list[CBMatchResult]
    num_tokens: int = 0
    # Prefix leg (blend-module-owned submit/poll). ``prefix_handle`` is None when
    # there is no GPU context / no full chunk (poll reports 0 coverage).
    prefix_handle: PrefetchHandle | None = None
    prefix_lock_gids: tuple = ()  # the gids the prefix keys cover (lock model)
    prefix_windows: tuple = ()  # per-row cross-chunk windows (fold input)
    prefix_num_chunks: int = 0  # chunks in the submitted prefix key list
    prefix_chunks: int | None = None  # stashed when the prefix poll completes
    prefix_hit_counts: tuple = ()  # per-row cells the prefix leg holds locked
    retained_chunks: list[int] | None = None  # SEGMENTED_PREFIX: full gapped set
    sparse_started: bool = False  # prefix done -> sparse leg submitted/skipped
    handle: PrefetchHandle | None = None  # sparse handle, None if no sparse leg
    non_prefix: list[CBMatchResult] | None = None
    per_hash_obj_keys: dict | None = None
    hash_to_col: dict[bytes, int] | None = None  # sparse: chunk hash -> row column
    l1_owners: dict[ObjectKey, L1ManagerId] = field(default_factory=dict)
    found_rows: list[Bitmap] | None = None  # stashed when the sparse poll completes
    avail_rows: list[Bitmap] | None = None  # cells found in L1/L2, loaded or not
    l2_keys: int = 0  # sparse keys needing an L2 load (0 => no L2 read, span skipped)
    coord_submitted: bool = False  # coordinator match query was issued
    coord_deadline: float = 0.0  # time.monotonic() wall-clock cutoff for the leg
    segmented: bool = False  # SEGMENTED_PREFIX active for THIS registration
    # Either leg found no CB KV-cache layout for (model, world_size), so the
    # request cannot blend at all. Reported on CB_LOOKUP_END.
    no_gpu_context: bool = False
    registration: "LayoutDescEntry | None" = None
    # Keep key/session/shard layout from submit time so teardown doesn't depend
    # on live registry state or recreate a dead session.
    key: IPCCacheServerKey | None = None
    session: Session | None = None
    prefix_shard_desc: ShardReplicationDesc | None = None
    prefix_consumed: bool = False
    prefix_l1_owners: dict[ObjectKey, int] = field(default_factory=dict)
    prefix_submit_time: float = 0.0
    sparse_shard_desc: ShardReplicationDesc | None = None
    sparse_submit_time: float = 0.0
    coord_done: bool = False
    request_span_closed: bool = False
    # Serializes lookup polls with session-destroy cleanup.
    # Never acquire job.lock while holding _cb_jobs_lock.
    lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )
    abandoned: bool = False


class LookupMixin:
    """The CB_UNIFIED_LOOKUP handler and its legs; state lives on the
    composed :class:`BlendModule` instance."""

    if TYPE_CHECKING:
        # State owned by BlendModule.__init__ and the sibling mixins.
        UNRETRIEVED_KEYS_EXTRA: str
        CACHED_CHUNKS_EXTRA: str
        _ctx: "MPCacheServerContext"
        _event_bus: Any
        _cb_jobs: dict[str, "_CBUnifiedJob"]
        _cb_jobs_lock: threading.Lock
        _coordinator: "BlendCoordinatorClient | None"
        _segmented_prefix: bool
        _token_range_matcher: "BlendTokenRangeMatcher"
        _pending_fp_hashes: set[bytes]
        _pending_fp_lock: threading.Lock
        _stale_strike: dict[bytes, int]
        _STALE_STRIKE_THRESHOLD: int

        def _drain_fingerprints_sync(self) -> None: ...

    def _match_fingerprints(self, key: IPCCacheServerKey) -> list[CBMatchResult]:
        """Drain pending registrations, then return raw fingerprint matches
        (any order, possibly overlapping)."""
        self._drain_fingerprints_sync()
        return self._token_range_matcher.match_sub_sequence(
            unpack_token_ids(key.token_bytes)
        )

    @staticmethod
    def _non_overlapping_after_prefix(
        matches: list[CBMatchResult], prefix_tokens: int
    ) -> list[CBMatchResult]:
        """Select the matches the sparse leg can actually use.

        Drops matches that start inside the prefix (already served by the
        prefix leg), then keeps a non-overlapping subset of the rest: two
        matches writing the same request range cannot both scatter, so on
        overlap the earlier ``cur_st`` wins. Prefix-filtering must come
        first — a prefix-covered match could otherwise win an overlap and
        shadow a usable match, then be dropped anyway, losing both.

        Returns the kept matches in ascending ``cur_st`` order.
        """
        kept: list[CBMatchResult] = []
        covered_end = -1
        for r in sorted(
            (r for r in matches if r.cur_st >= prefix_tokens),
            key=lambda r: r.cur_st,
        ):
            if r.cur_st >= covered_end:
                kept.append(r)
                covered_end = r.cur_ed
        return kept

    def _resolve_cb_read_layouts(
        self, registration: "LayoutDescEntry | None"
    ) -> "tuple[_BlendReadGroups, dict[int, MemoryLayoutDesc], AttnWindowDesc] | None":
        """Resolve blend's read set and layouts for the selected engine.

        Returns ``(read_groups, group_layout_descs, attn_desc)`` — the FULL
        registration descriptor; each leg narrows it to its own gids — or
        ``None`` when no registered CB context matches.

        Raises:
            RuntimeError: If the layout has no resolvable blend read set.
        """
        if registration is None or not registration.group_layout_descs:
            return None
        layouts = registration.group_layout_descs
        attn_desc = registration.attn_desc
        read = _classify_cb_read_groups(
            attn_desc.num_object_groups, attn_desc.group_kinds
        )
        return read, layouts, attn_desc

    def _sparse_prefetch_submit(
        self,
        key: IPCCacheServerKey,
        resolved: (
            "tuple[_BlendReadGroups, dict[int, MemoryLayoutDesc], AttnWindowDesc]"
        ),
        matches: list[CBMatchResult],
        priority: PrefetchPriority,
        held_bytes: int = 0,
        *,
        registration: "LayoutDescEntry | None" = None,
        shard_replication_desc: ShardReplicationDesc | None = None,
    ) -> "tuple[PrefetchHandle, dict[bytes, list], dict[bytes, int]]":
        """Coalesce all matches into one sparse L2->L1 prefetch (non-blocking).

        The caller polls ``query_prefetch_status(handle)`` then calls
        :meth:`_sparse_classify` with the found rows.

        ``matches`` are the non-overlapping chunks the request will reuse.
        ``priority`` is ``HIGH`` when the prefix leg already admitted this
        lookup; ``held_bytes`` is what that leg holds locked in L1.

        Returns:
            The prefetch handle, per-hash object keys (one per blend read
            group x rank, group-major / rank-minor), and each hash's column
            in the submitted key rows (maps the per-row found bitmaps back
            to every chunk).
        """
        read, layouts, attn_desc = resolved
        # Dedup hashes before submit: sparse keeps one read lock per loaded
        # key, so a duplicate would leak.
        uniq_hashes: list[bytes] = []
        hash_to_col: dict[bytes, int] = {}
        for r in matches:
            if r.hash not in hash_to_col:
                hash_to_col[r.hash] = len(uniq_hashes)
                uniq_hashes.append(r.hash)

        if shard_replication_desc is None:
            if registration is not None:
                shard_replication_desc = registration.shard_replication_desc
            else:
                shard_replication_desc = (
                    self._ctx.layout_desc_registry.find_shard_replication_desc(
                        key.model_name, key.world_size
                    )
                )
        key_groups = ipc_key_to_grouped_object_keys(
            key,
            uniq_hashes,
            list(read.blend_gids),
            layouts,
            attn_desc,
            shard_replication_desc,
        )
        # "full" fetching rejects windowed rows.
        key_groups = [
            replace(row, sliding_window_size=FULL_ATTENTION_WINDOW_CHUNKS)
            for row in key_groups
        ]
        per_hash_obj_keys: dict[bytes, list] = {
            h: [row.keys[col] for row in key_groups] for h, col in hash_to_col.items()
        }

        handle: PrefetchHandle = self._ctx.storage_manager.submit_prefetch_task(
            PrefetchTaskSpec(
                key_groups=key_groups,
                fetching_policy="whole_chunk",
                priority=priority,
                held_bytes=held_bytes,
            ),
            external_request_id=key.request_id,
        )
        return handle, per_hash_obj_keys, hash_to_col

    @staticmethod
    def _prefix_held_bytes(
        job: "_CBUnifiedJob",
        resolved: (
            "tuple[_BlendReadGroups, dict[int, MemoryLayoutDesc], AttnWindowDesc]"
        ),
    ) -> int:
        """L1 bytes the prefix leg holds read-locked for this lookup."""
        read, layouts, _attn_desc = resolved
        counts = job.prefix_hit_counts
        if not counts or not read.prefix_gids:
            return 0
        # Rows are group-major / rank-minor. Groups can have different TP
        # replication, so map each row back to its gid when we have shard_desc.
        shard_desc = getattr(job, "prefix_shard_desc", None)
        key = getattr(job, "key", None)
        if shard_desc is not None and key is not None:
            row_gids: list[int] = []
            for gid in read.prefix_gids:
                n_rows = (
                    1
                    if key.worker_id is not None
                    else len(
                        get_kv_worker_ids(
                            key.world_size,
                            shard_desc.tp_replicas(gid),
                            shard_desc.dcp_shards(gid),
                        )
                    )
                )
                row_gids.extend([gid] * n_rows)
            if len(row_gids) == len(counts):
                return sum(
                    count * get_size_bytes(layouts[gid].shapes, layouts[gid].dtypes)
                    for gid, count in zip(row_gids, counts, strict=True)
                )
        rows_per_gid = len(counts) // len(read.prefix_gids)
        return sum(
            count
            * get_size_bytes(
                layouts[read.prefix_gids[i // rows_per_gid]].shapes,
                layouts[read.prefix_gids[i // rows_per_gid]].dtypes,
            )
            for i, count in enumerate(counts)
        )

    def _sparse_classify(
        self,
        key: IPCCacheServerKey,
        matches: list[CBMatchResult],
        found_rows: list[Bitmap],
        per_hash_obj_keys: dict[bytes, list],
        hash_to_col: dict[bytes, int],
        avail_rows: list[Bitmap] | None = None,
        l1_owners: dict[ObjectKey, L1ManagerId] | None = None,
        registration: "LayoutDescEntry | None" = None,
        shard_replication_desc: ShardReplicationDesc | None = None,
        session: Session | None = None,
    ) -> list[CBMatchResult]:
        """Classify each prefetched chunk: found (every key loaded),
        skipped (exists per ``avail_rows`` but not fully staged: no strike,
        loaded keys released now), or stale (absent: eviction strike).
        Without ``avail_rows``, any-key-loaded approximates existence.

        Returns the found subset, in cur_st order."""
        found_cb_match_result: list[CBMatchResult] = []
        stale_hashes: list[bytes] = []
        partial_release_keys: list = []
        partial_seen: set[bytes] = set()
        for r in matches:
            col = hash_to_col.get(r.hash)
            if col is None:
                stale_hashes.append(r.hash)
                continue
            landed = [row.test(col) for row in found_rows]
            if all(landed):
                found_cb_match_result.append(r)
                continue
            if avail_rows is not None:
                exists = all(row.test(col) for row in avail_rows)
            else:
                exists = any(landed)
            if exists:
                if r.hash not in partial_seen:
                    partial_seen.add(r.hash)
                    keys = per_hash_obj_keys.get(r.hash, ())
                    partial_release_keys.extend(
                        k for k, hit in zip(keys, landed, strict=False) if hit
                    )
            else:
                stale_hashes.append(r.hash)
        if shard_replication_desc is None and registration is not None:
            shard_replication_desc = registration.shard_replication_desc
        if partial_release_keys:
            finish_lookup_read(
                self._ctx,
                key,
                partial_release_keys,
                l1_owners,
                shard_replication_desc,
            )
            if l1_owners is not None:
                for released_key in partial_release_keys:
                    l1_owners.pop(released_key, None)
        # Dropped chunks silently shrink coverage — log for diagnosis.
        if stale_hashes or partial_seen:
            logger.warning(
                "CB sparse classify for %s: %d found, %d stale, %d partial "
                "of %d submitted",
                key.request_id,
                len(found_cb_match_result),
                len(stale_hashes),
                len(partial_seen),
                len(matches),
            )

        if found_cb_match_result:
            with self._pending_fp_lock:
                for r in found_cb_match_result:
                    self._stale_strike.pop(r.hash, None)
        # Stale: keep while in-flight; evict at strike threshold.
        if stale_hashes:
            with self._pending_fp_lock:
                truly_evict: list[bytes] = []
                for h in dict.fromkeys(stale_hashes):
                    if h in self._pending_fp_hashes:
                        continue
                    n = self._stale_strike.get(h, 0) + 1
                    if n >= self._STALE_STRIKE_THRESHOLD:
                        truly_evict.append(h)
                        self._stale_strike.pop(h, None)
                    else:
                        self._stale_strike[h] = n
            if truly_evict:
                self._token_range_matcher.remove_chunks(truly_evict)
            self._event_bus.publish(
                Event(
                    event_type=EventType.CB_CHUNKS_EVICTED,
                    metadata={"num_chunks": len(stale_hashes)},
                )
            )

        # Stash per-hash obj_keys for the retrieve; whatever it never
        # consumes is released by _release_unretrieved_locks.
        if found_cb_match_result:
            cache_entry = {
                r.hash: per_hash_obj_keys[r.hash]
                for r in found_cb_match_result
                if r.hash in per_hash_obj_keys
            }
            stashed_keys = [k for ks in cache_entry.values() for k in ks]
            # Copy before pruning l1_owners below so we don't mutate the stash.
            stash_owners = dict(l1_owners) if l1_owners is not None else None
            if isinstance(session, Session):
                if self._ctx.session_manager.get(key.request_id) is not session:
                    # Session already ended; free sparse locks directly instead
                    # of recreating it.
                    if stashed_keys:
                        finish_lookup_read(
                            self._ctx,
                            key,
                            stashed_keys,
                            stash_owners,
                            shard_replication_desc,
                        )
                    if l1_owners is not None:
                        for k in stashed_keys:
                            l1_owners.pop(k, None)
                    return []
                target_session = session
            else:
                target_session = self._ctx.session_manager.get_or_create(key.request_id)

            # A repeat lookup replaces the stash; release the superseded
            # reservation first or its locks leak.
            prev = target_session.extras.pop(self.UNRETRIEVED_KEYS_EXTRA, None)
            if prev:
                prev_desc = prev.get("shard_replication_desc")
                if prev_desc is None and target_session.lookup_layout is not None:
                    prev_desc = target_session.lookup_layout.shard_replication_desc
                finish_lookup_read(
                    self._ctx,
                    key,
                    [k for ks in prev["per_hash"].values() for k in ks],
                    prev.get("l1_owners"),
                    prev_desc,
                )
            if registration is not None:
                # Keep the lookup layout for sparse lock cleanup, even if the
                # original session expired during prefetch. Calling begin_lookup()
                # here would clear the prefix results.
                target_session.lookup_layout = registration
            stash = {
                "key": key,
                "per_hash": cache_entry,
                "l1_owners": stash_owners,
                "shard_replication_desc": shard_replication_desc,
            }
            target_session.extras[self.UNRETRIEVED_KEYS_EXTRA] = stash
            target_session.extras["cb.sparse_l1_owners"] = stash_owners
            if l1_owners is not None:
                for k in stashed_keys:
                    l1_owners.pop(k, None)
            # Re-check after writing stash in case SessionManager.remove()
            # raced ahead of us.
            if (
                isinstance(session, Session)
                and self._ctx.session_manager.get(key.request_id) is not session
            ):
                if target_session.extras.get(self.UNRETRIEVED_KEYS_EXTRA) is stash:
                    popped = target_session.extras.pop(
                        self.UNRETRIEVED_KEYS_EXTRA, None
                    )
                    if popped is stash and stashed_keys:
                        finish_lookup_read(
                            self._ctx,
                            key,
                            stashed_keys,
                            stash_owners,
                            shard_replication_desc,
                        )
                return []

        return found_cb_match_result

    def _submit_prefix_leg(
        self,
        key: IPCCacheServerKey,
        registration: "LayoutDescEntry | None",
        *,
        shard_replication_desc: ShardReplicationDesc | None = None,
        session: Session | None = None,
    ) -> _PrefixLegSubmit:
        """Submit the CB prefix prefetch (non-blocking).

        Opens the ``cb.prefix_lookup`` span and writes the shared session so
        ``end_session``'s L1 keep-alive touch still resolves the request's keys.

        Args:
            key: Request key (token IDs, request_id, model, world_size).
            registration: Engine layout selected for this lookup.

        Returns:
            ``(handle, prefix_gids, row_windows, n_chunks, no_gpu_context)``.
            ``row_windows`` holds the sliding window of each submitted key
            row, in row order. ``handle`` is None when there is no GPU context
            or no full chunk (the poll then reports 0 coverage);
            ``no_gpu_context`` is True only for the former.
        """
        rid = key.request_id
        model_name, world_size = key.model_name, key.world_size
        self._event_bus.publish(
            Event(event_type=EventType.CB_PREFIX_LOOKUP_START, session_id=rid)
        )

        resolved = self._resolve_cb_read_layouts(registration)
        if registration is None or resolved is None:
            logger.error(
                "No CB GPU context for model %s ws %d during prefix lookup!",
                model_name,
                world_size,
            )
            return None, (), (), 0, True
        read, layouts, attn_desc = resolved
        if shard_replication_desc is None:
            shard_replication_desc = registration.shard_replication_desc
        # Group 0 may be recurrent, so use the first attention group.
        layout_desc = layouts[read.attn_gids[0]]

        chunk_hashes = self._ctx.default_token_hasher.compute_packed_chunk_hashes(
            key.token_bytes
        )
        if not chunk_hashes:
            return None, (), (), 0, False

        # Build the metadata dict only when a subscriber is listening.
        if self._event_bus.has_subscribers(EventType.MP_LOOKUP):
            self._event_bus.publish(
                Event(
                    event_type=EventType.MP_LOOKUP,
                    session_id=rid,
                    metadata={
                        "request_id": rid,
                        "chunk_hashes": chunk_hashes,
                        "model_name": model_name,
                        "chunk_size": self._ctx.default_chunk_size,
                        "seq_len": key.num_tokens,
                        "dtypes": [str(d) for d in layout_desc.dtypes],
                        "shapes": [list(s) for s in layout_desc.shapes],
                        "token_ids": unpack_token_ids(key.token_bytes),
                    },
                )
            )

        if shard_replication_desc is None:
            shard_replication_desc = (
                self._ctx.layout_desc_registry.find_shard_replication_desc(
                    key.model_name, key.world_size
                )
            )
        # PREFIX leg reads attention + recurrent, never aux: one key row per
        # (read group, kv rank), each with its own attention window.
        spec = PrefetchTaskSpec(
            key_groups=ipc_key_to_grouped_object_keys(
                key,
                chunk_hashes,
                list(read.prefix_gids),
                layouts,
                attn_desc,
                shard_replication_desc,
            ),
            fetching_policy="prefix",
        )
        row_windows = tuple(row.sliding_window_size for row in spec.key_groups)
        target_session = (
            session
            if session is not None
            else self._ctx.session_manager.get_or_create(rid)
        )
        target_session.update_from_key(key)
        target_session.begin_lookup(key, registration)
        handle = self._ctx.storage_manager.submit_prefetch_task(
            spec,
            external_request_id=rid,
        )
        return (
            handle,
            read.prefix_gids,
            row_windows,
            len(chunk_hashes),
            False,
        )

    def _poll_prefix_leg(
        self, job: "_CBUnifiedJob", rid: str, segmented: bool
    ) -> "tuple[int, list[int] | None] | None":
        """Poll the CB prefix handle; on completion close the cb.prefix_lookup
        span (consume-once: CB_PREFIX_LOOKUP_END is published exactly once).

        Returns:
            ``(leading_chunks, retained_or_None)`` when resident, ``None``
            while still loading. ``retained`` is the full gapped chunk set
            under SEGMENTED_PREFIX, else None.
        """
        owners: dict[ObjectKey, L1ManagerId] = {}
        if job.prefix_handle is not None:
            result = self._ctx.storage_manager.query_prefetch_status(job.prefix_handle)
            if result is None:
                return None  # still loading
            rows = result.hit_cells
            owners = result.l1_owners
            # Mark consumed right away so an exception below still frees
            # prefix_l1_owners.
            job.prefix_consumed = True
            job.prefix_l1_owners = dict(owners)
            job.prefix_submit_time = job.prefix_handle.submit_time
            job.prefix_hit_counts = tuple(row.popcount() for row in rows)
            # Window-aware fold: a windowed group's out-of-window keys are
            # trimmed from the load (bits legitimately unset), so a plain
            # count_leading_ones would read those bits as a miss.
            leading, _ = fold_unfold_grouped(rows, list(job.prefix_windows))
            # Retain a chunk only if EVERY key loaded (AND across the rank
            # shards of every read group); a chunk missing any is a gap.
            if segmented:
                retained = [
                    c
                    for c in range(job.prefix_num_chunks)
                    if all(row.test(c) for row in rows)
                ]
            else:
                retained = None
        else:
            # No GPU context / no full chunk: nothing loaded.
            job.prefix_consumed = True
            leading, retained = 0, ([] if segmented else None)
        self._event_bus.publish(
            Event(
                event_type=EventType.CB_PREFIX_LOOKUP_END,
                session_id=rid,
                metadata={"prefix_chunks": leading},
            )
        )
        return leading, retained

    def _filter_live_read_locks(
        self, l1_owners: dict[ObjectKey, int], submit_time: float
    ) -> dict[ObjectKey, int]:
        """Drop keys whose L1 read lock has already reached its TTL.

        Mirrors ``StorageManager.abandon_prefetch_task``: releasing a lock
        past its TTL could strip a later reader's lock.
        """
        if (
            not l1_owners
            or not isinstance(submit_time, (int, float))
            or submit_time <= 0.0
        ):
            return dict(l1_owners)
        managers_attr = getattr(self._ctx.storage_manager, "l1_managers", None)
        managers = managers_attr() if callable(managers_attr) else managers_attr
        if not isinstance(managers, (list, tuple)):
            return dict(l1_owners)
        ttl_by_id = {m.l1_manager_id: m.config.read_ttl_seconds for m in managers}
        age = time.monotonic() - submit_time
        return {
            key: owner
            for key, owner in l1_owners.items()
            if owner not in ttl_by_id or age < ttl_by_id[owner]
        }

    def _release_leg_locks(
        self,
        rid: str,
        leg_name: str,
        key: IPCCacheServerKey | None,
        handle: PrefetchHandle | None,
        consumed: bool,
        l1_owners: dict[ObjectKey, int],
        submit_time: float,
        shard_desc: ShardReplicationDesc | None,
    ) -> None:
        """Abandon an unconsumed handle or release already-consumed leg locks.

        Isolated so a failure on one leg does not block cleaning up the rest.
        """
        try:
            if handle is not None and not consumed:
                owners = self._ctx.storage_manager.abandon_prefetch_task(handle)
                if owners and key is not None:
                    finish_lookup_read(self._ctx, key, list(owners), owners, shard_desc)
            elif l1_owners:
                live = self._filter_live_read_locks(l1_owners, submit_time)
                if live and key is not None:
                    finish_lookup_read(self._ctx, key, list(live), live, shard_desc)
        except Exception:
            logger.exception(
                "Failed to release abandoned CB %s locks for request %s",
                leg_name,
                rid,
            )

    def _release_job_resources(
        self,
        rid: str,
        job: "_CBUnifiedJob",
        *,
        close_request_span: bool = True,
        drop_coordinator_match: bool | None = None,
    ) -> None:
        """Abandon unconsumed handles and release locks for an unfinished job.

        Caller must hold ``job.lock``. Idempotent via ``job.abandoned``.
        """
        if job.abandoned:
            return
        job.abandoned = True
        if drop_coordinator_match is None:
            drop_coordinator_match = close_request_span
        key = job.key

        prefix_handle = job.prefix_handle
        prefix_owners = dict(job.prefix_l1_owners)
        job.prefix_handle = None
        job.prefix_l1_owners.clear()
        self._release_leg_locks(
            rid,
            "prefix",
            key,
            prefix_handle,
            job.prefix_consumed,
            prefix_owners,
            job.prefix_submit_time,
            job.prefix_shard_desc,
        )

        if (
            drop_coordinator_match
            and job.coord_submitted
            and not job.coord_done
            and self._coordinator is not None
        ):
            job.coord_done = True
            try:
                self._coordinator.take_match(rid)
            except Exception:
                logger.exception(
                    "Failed to drop abandoned CB coordinator match for request %s",
                    rid,
                )

        sparse_handle = job.handle
        sparse_owners = dict(job.l1_owners)
        job.handle = None
        job.l1_owners = {}
        self._release_leg_locks(
            rid,
            "sparse",
            key,
            sparse_handle,
            job.found_rows is not None,
            sparse_owners,
            job.sparse_submit_time,
            job.sparse_shard_desc,
        )

        if close_request_span and not job.request_span_closed:
            job.request_span_closed = True
            try:
                self._event_bus.publish(
                    Event(event_type=EventType.CB_REQUEST_END, session_id=rid)
                )
            except Exception:
                logger.exception(
                    "Failed to publish CB_REQUEST_END for abandoned request %s",
                    rid,
                )

    def _abandon_cb_job(self, rid: str) -> None:
        """Pop and clean up an in-flight blend lookup for an ended session."""
        with self._cb_jobs_lock:
            job = self._cb_jobs.pop(rid, None)
        if job is None:
            return
        with job.lock:
            self._release_job_resources(rid, job)

    @request_handler(HandlerType.BLOCKING)
    def cb_unified_lookup(
        self, key: IPCCacheServerKey, tp_size: int, engine_id: str | None = None
    ) -> CBUnifiedLookupResult | None:
        """Non-blocking single-RPC blend lookup (submit-once, poll-on-recall).

        First call submits the prefix lookup + fingerprint match; later calls
        poll, returning ``None`` until both legs are L1-resident (so a worker
        thread never blocks on the L2->L1 loads). The prefix job's L1 read
        locks persist for the retrieve.

        Returns:
            ``None`` while either leg is still loading (the caller re-issues
            to poll); on completion, the prefix coverage in tokens plus the
            found non-prefix segments. A result with nothing to retrieve also
            ends the request here (no retrieve will follow).
        """
        rid = key.request_id
        chunk_size = self._ctx.default_chunk_size

        with self._cb_jobs_lock:
            job = self._cb_jobs.get(rid)
        if job is None:
            # Grab the session once so a later get_or_create() can't resurrect
            # it after END_SESSION.
            initial_session = self._ctx.session_manager.get_or_create(rid)
            # First invocation: start events + submit prefix + fingerprint match.
            self._event_bus.publish(
                Event(event_type=EventType.CB_REQUEST_START, session_id=rid)
            )
            self._event_bus.publish(
                Event(
                    event_type=EventType.CB_LOOKUP_START,
                    session_id=rid,
                    metadata={"num_tokens": key.num_tokens},
                )
            )
            prefix_handle: PrefetchHandle | None = None
            prefix_shard_desc: ShardReplicationDesc | None = None
            registration: LayoutDescEntry | None = None
            coord_submitted = False
            try:
                registration = self._ctx.layout_desc_registry.get_registration(
                    key.model_name, key.world_size, engine_id
                )
                resolved_layouts = self._resolve_cb_read_layouts(registration)
                if registration is not None and resolved_layouts is not None:
                    prefix_shard_desc = registration.shard_replication_desc
                # Segmented prefix is forced OFF when any prefix row is windowed:
                # only its in-window suffix is loaded, so a gap must truncate.
                use_segmented = self._segmented_prefix and not (
                    resolved_layouts is not None
                    and any(
                        resolved_layouts[2].num_chunks_in_sw[gid]
                        != FULL_ATTENTION_WINDOW_CHUNKS
                        for gid in resolved_layouts[0].prefix_gids
                    )
                )
                if registration is None or resolved_layouts is None:
                    self._event_bus.publish(
                        Event(
                            event_type=EventType.CB_PREFIX_LOOKUP_START,
                            session_id=rid,
                        )
                    )
                    logger.error(
                        "No CB GPU context for model %s ws %d during prefix lookup!",
                        key.model_name,
                        key.world_size,
                    )
                    prefix_handle, prefix_gids, prefix_windows, prefix_n_chunks = (
                        None,
                        (),
                        (),
                        0,
                    )
                    prefix_no_ctx = True
                else:
                    (
                        prefix_handle,
                        prefix_gids,
                        prefix_windows,
                        prefix_n_chunks,
                        prefix_no_ctx,
                    ) = self._submit_prefix_leg(
                        key,
                        registration,
                        shard_replication_desc=prefix_shard_desc,
                        session=initial_session,
                    )
                # With a coordinator the fleet directory is the only match source;
                # skip the local matcher.
                matches: list[CBMatchResult]
                if self._coordinator is not None:
                    matches = []
                else:
                    self._event_bus.publish(
                        Event(
                            event_type=EventType.CB_FINGERPRINT_MATCH_START,
                            session_id=rid,
                        )
                    )
                    matches = self._match_fingerprints(key)
                    self._event_bus.publish(
                        Event(
                            event_type=EventType.CB_FINGERPRINT_MATCH_END,
                            session_id=rid,
                            metadata={"matches": len(matches)},
                        )
                    )
                job = _CBUnifiedJob(
                    matches=matches,
                    num_tokens=key.num_tokens,
                    prefix_handle=prefix_handle,
                    prefix_lock_gids=prefix_gids,
                    prefix_windows=prefix_windows,
                    prefix_num_chunks=prefix_n_chunks,
                    no_gpu_context=prefix_no_ctx,
                    registration=registration,
                    key=key,
                    session=initial_session,
                    prefix_shard_desc=prefix_shard_desc,
                )
                job.segmented = use_segmented
                coord_submitted = self._submit_coordinator_match(key)
                job.coord_submitted = coord_submitted
                if coord_submitted and self._coordinator is not None:
                    job.coord_deadline = (
                        time.monotonic() + self._coordinator.match_budget_s
                    )
                    # Span ended by the resolving poll (or deadline) in
                    # _poll_coordinator_match.
                    self._event_bus.publish(
                        Event(
                            event_type=EventType.CB_COORDINATOR_MATCH_START,
                            session_id=rid,
                        )
                    )
            except Exception:
                failed = _CBUnifiedJob(
                    matches=[],
                    prefix_handle=prefix_handle,
                    coord_submitted=coord_submitted,
                    registration=registration,
                    key=key,
                    session=initial_session,
                    prefix_shard_desc=prefix_shard_desc,
                )
                self._release_job_resources(rid, failed)
                raise

            # Publish job before checking initial_session so concurrent
            # SessionManager.remove() can't miss it.
            superseded: _CBUnifiedJob | None = None
            abandoned_early = False
            with job.lock:
                with self._cb_jobs_lock:
                    superseded = self._cb_jobs.get(rid)
                    self._cb_jobs[rid] = job
                if (
                    isinstance(initial_session, Session)
                    and self._ctx.session_manager.get(rid) is not initial_session
                ):
                    with self._cb_jobs_lock:
                        if self._cb_jobs.get(rid) is job:
                            del self._cb_jobs[rid]
                    self._release_job_resources(rid, job)
                    abandoned_early = True
            if superseded is not None:
                with superseded.lock:
                    # Live replacement owns cb.request and coordinator match;
                    # if it already bailed, it cleaned those up.
                    self._release_job_resources(
                        rid, superseded, close_request_span=False
                    )
            if abandoned_early:
                return None

        assert job is not None
        with job.lock:
            if job.abandoned:
                return None
            try:
                segmented = job.segmented

                # --- Prefix leg: poll (consume-once) until L1+L2 prefix lands. ---
                if job.prefix_chunks is None:
                    res = self._poll_prefix_leg(job, rid, segmented)
                    if res is None:
                        return None  # prefix still loading -> defer
                    job.prefix_chunks, prefix_retained = res
                    if segmented:
                        job.retained_chunks = prefix_retained
                    with self._cb_jobs_lock:
                        live = self._cb_jobs.get(rid) is job
                        session_gone = (
                            isinstance(job.session, Session)
                            and self._ctx.session_manager.get(rid) is not job.session
                        )
                        if live and session_gone:
                            del self._cb_jobs[rid]
                    if not live or session_gone:
                        self._release_job_resources(
                            rid,
                            job,
                            close_request_span=(
                                not isinstance(job.session, Session) or session_gone
                            ),
                        )
                        return None
                assert job.prefix_chunks is not None
                prefix_chunks: int = job.prefix_chunks

                # Prefix done: reconcile the complement outside prefix coverage
                # and submit one sparse prefetch for it (once).
                if not job.sparse_started:
                    prefix_tokens = prefix_chunks * chunk_size
                    if self._coordinator is not None:
                        candidates = self._poll_coordinator_match(job, rid)
                        if candidates is None:
                            return None  # coordinator still in flight
                    else:
                        candidates = job.matches
                    if segmented:
                        retained = set(job.retained_chunks or [])
                        candidates = [
                            c
                            for c in candidates
                            if c.old_st != c.cur_st
                            or (c.cur_st // chunk_size) not in retained
                        ]
                    job.non_prefix = self._non_overlapping_after_prefix(
                        candidates, prefix_tokens
                    )
                    if job.non_prefix:
                        resolved_sparse = self._resolve_cb_read_layouts(
                            job.registration
                        )
                        s_shard_desc = (
                            job.registration.shard_replication_desc
                            if job.registration is not None
                            else None
                        )
                        if job.registration is not None and resolved_sparse is not None:
                            if s_shard_desc is not None:
                                job.sparse_shard_desc = s_shard_desc
                            (
                                job.handle,
                                job.per_hash_obj_keys,
                                job.hash_to_col,
                            ) = self._sparse_prefetch_submit(
                                key,
                                resolved_sparse,
                                job.non_prefix,
                                PrefetchPriority.HIGH
                                if job.prefix_handle is not None
                                else PrefetchPriority.NORMAL,
                                self._prefix_held_bytes(job, resolved_sparse),
                                registration=job.registration,
                                shard_replication_desc=s_shard_desc,
                            )
                            job.l2_keys = job.handle.total_requested_keys
                            if job.l2_keys > 0:
                                self._event_bus.publish(
                                    Event(
                                        event_type=EventType.CB_SPARSE_PREFETCH_START,
                                        session_id=rid,
                                        metadata={
                                            "n_chunks": len(job.non_prefix),
                                            "world_size": key.world_size,
                                            "n_keys": (
                                                len(job.non_prefix) * key.world_size
                                            ),
                                            "l2_keys": job.l2_keys,
                                        },
                                    )
                                )
                        else:
                            logger.error(
                                "No CB GPU context for model %s ws %d "
                                "during cb_unified_lookup",
                                key.model_name,
                                key.world_size,
                            )
                            job.no_gpu_context = True
                            job.non_prefix = []
                    job.sparse_started = True

                # --- Sparse leg: poll (consume-once) until chunks land. ---
                if job.handle is not None and job.found_rows is None:
                    result = self._ctx.storage_manager.query_prefetch_status(job.handle)
                    if result is None:
                        return None  # sparse still loading -> defer
                    job.found_rows = result.hit_cells
                    job.avail_rows = result.found_cells
                    job.l1_owners = dict(result.l1_owners)
                    job.sparse_submit_time = job.handle.submit_time
                    if job.l2_keys > 0:
                        self._event_bus.publish(
                            Event(
                                event_type=EventType.CB_SPARSE_PREFETCH_END,
                                session_id=rid,
                                metadata={
                                    "found_keys": sum(
                                        r.popcount() for r in result.hit_cells
                                    ),
                                    "l2_keys": result.l2_hit_count,
                                },
                            )
                        )

                # Claim completion before _sparse_classify so a cancelled or
                # superseded job doesn't touch session.extras.
                with self._cb_jobs_lock:
                    still_live = self._cb_jobs.get(rid) is job
                    if still_live:
                        del self._cb_jobs[rid]
                session_gone = (
                    isinstance(job.session, Session)
                    and self._ctx.session_manager.get(rid) is not job.session
                )
                if not still_live or session_gone:
                    self._release_job_resources(
                        rid, job, close_request_span=session_gone
                    )
                    return None

                # --- BOTH legs ready: classify the complement + finalize. ---
                if job.handle is not None:
                    fetched = self._sparse_classify(
                        key,
                        job.non_prefix or [],
                        job.found_rows or [],
                        job.per_hash_obj_keys or {},
                        job.hash_to_col or {},
                        job.avail_rows,
                        l1_owners=job.l1_owners,
                        registration=job.registration,
                        shard_replication_desc=job.sparse_shard_desc,
                        session=job.session,
                    )
                    # Session may have ended during _sparse_classify (which
                    # already freed sparse locks).
                    if (
                        isinstance(job.session, Session)
                        and self._ctx.session_manager.get(rid) is not job.session
                    ):
                        self._release_job_resources(rid, job)
                        return None
                    found = self._non_overlapping_after_prefix(
                        fetched, prefix_chunks * chunk_size
                    )
                    if len(found) != len(fetched):
                        logger.debug(
                            "CB kept %d of %d retrievable matches after "
                            "overlap dedup (req=%s)",
                            len(found),
                            len(fetched),
                            rid,
                        )
                else:
                    found = []

                prefix_tokens = prefix_chunks * chunk_size
                num_tokens = job.num_tokens

                segmented_tail: list[CBMatchResult] = []
                if segmented and job.retained_chunks:
                    chunk_hashes = (
                        self._ctx.default_token_hasher.compute_packed_chunk_hashes(
                            key.token_bytes
                        )
                    )
                    for i in job.retained_chunks:
                        if i < prefix_chunks or i >= len(chunk_hashes):
                            continue  # leading run (already prefix) / tail
                        st = i * chunk_size
                        segmented_tail.append(
                            CBMatchResult(
                                old_st=st,
                                old_ed=st + chunk_size,
                                cur_st=st,
                                cur_ed=st + chunk_size,
                                hash=chunk_hashes[i],
                            )
                        )

                seg_tail_tokens = _unique_token_coverage(segmented_tail)
                non_prefix_hit_tokens = _unique_token_coverage(found)
                self._event_bus.publish(
                    Event(
                        event_type=EventType.CB_LOOKUP_END,
                        session_id=rid,
                        metadata={
                            "num_tokens": num_tokens,
                            "fingerprint_hits": len(found),
                            "prefix_hits": job.prefix_chunks,
                            "prefix_chunks": job.prefix_chunks,
                            "storage_hits": len(found),
                            "stale_chunks": len(job.non_prefix or []) - len(found),
                            "no_gpu_context": job.no_gpu_context,
                            "prefix_hit_tokens": prefix_tokens,
                            "segmented_prefix_hit_tokens": seg_tail_tokens,
                            "non_prefix_hit_tokens": non_prefix_hit_tokens,
                            "hit_tokens": prefix_tokens
                            + _unique_token_coverage(found + segmented_tail),
                            "requested_tokens": (num_tokens // chunk_size) * chunk_size,
                        },
                    )
                )
                if not found and not segmented_tail:
                    job.request_span_closed = True
                    self._event_bus.publish(
                        Event(event_type=EventType.CB_REQUEST_END, session_id=rid)
                    )
                if getattr(self, "_dedup_content_kv", False) and (
                    found or segmented_tail
                ):
                    if isinstance(job.session, Session):
                        if self._ctx.session_manager.get(rid) is job.session:
                            job.session.extras[self.CACHED_CHUNKS_EXTRA] = (
                                covered_chunks(found + segmented_tail, chunk_size)
                            )
                    else:
                        session = self._ctx.session_manager.get_or_create(rid)
                        session.extras[self.CACHED_CHUNKS_EXTRA] = covered_chunks(
                            found + segmented_tail, chunk_size
                        )

                # Hand prefix locks to Session right before returning so
                # FREE_LOOKUP_LOCKS can't race with abandonment.
                if isinstance(job.session, Session):
                    if self._ctx.session_manager.get(rid) is not job.session:
                        self._release_job_resources(rid, job)
                        return None
                    job.session.record_prefetch_result(
                        prefix_chunks,
                        job.prefix_lock_gids,
                        dict(job.prefix_l1_owners),
                    )
                    # Re-check after recording in case SessionManager.remove()
                    # raced between the pre-check and record_prefetch_result.
                    if self._ctx.session_manager.get(rid) is not job.session:
                        job.session.record_prefetch_result(0, (), {})
                        self._release_job_resources(rid, job)
                        return None
                else:
                    session = self._ctx.session_manager.get_or_create(rid)
                    session.record_prefetch_result(
                        prefix_chunks,
                        job.prefix_lock_gids,
                        dict(job.prefix_l1_owners),
                    )
                job.prefix_l1_owners.clear()
                job.l1_owners = {}
                job.prefix_handle = None
                job.handle = None
                return CBUnifiedLookupResult(
                    prefix_coverage_tokens=prefix_tokens,
                    non_prefix_segments=found,
                    segmented_prefix_segments=segmented_tail,
                )
            except Exception:
                with self._cb_jobs_lock:
                    if self._cb_jobs.get(rid) is job:
                        del self._cb_jobs[rid]
                self._release_job_resources(rid, job)
                raise

    def _submit_coordinator_match(self, key: IPCCacheServerKey) -> bool:
        """Issue a fleet directory match query (best-effort).

        The query carries this server's retrieval namespace, so the
        coordinator returns only chunk hashes this server can expand.

        Returns:
            ``True`` if a query was submitted (the finalize step should poll),
            ``False`` when there is no coordinator or submission failed.
        """
        coordinator = self._coordinator
        if coordinator is None:
            return False
        try:
            tokens = unpack_token_ids(key.token_bytes)
            if len(tokens) < self._ctx.default_chunk_size:
                return False
            coordinator.submit_match(
                key.request_id,
                tokens,
                BlendNamespace(
                    model_name=key.model_name,
                    cache_salt=key.cache_salt,
                    world_size=key.world_size,
                    tags=get_request_tags(key.request_configs),
                ),
            )
            return True
        except Exception:
            logger.warning(
                "CB coordinator match submit failed for request %s", key.request_id
            )
            return False

    def _poll_coordinator_match(
        self, job: "_CBUnifiedJob", rid: str
    ) -> "list[CBMatchResult] | None":
        """Poll the coordinator match result, deferring until it resolves.

        ``job.coord_deadline`` bounds the total wait; past it the leg is
        abandoned and the lookup proceeds local-only.

        Returns:
            The global segments (possibly empty) once resolved or timed out,
            or ``None`` to defer while still in flight.
        """
        coordinator = self._coordinator
        if coordinator is None or not job.coord_submitted:
            return []
        poll = coordinator.poll_match(rid)
        if poll is PENDING:
            if time.monotonic() < job.coord_deadline:
                return None  # defer
            coordinator.take_match(rid)
            job.coord_done = True
            logger.warning(
                "CB coordinator match deadline exceeded for %s; local-only", rid
            )
            self._event_bus.publish(
                Event(
                    event_type=EventType.CB_COORDINATOR_MATCH_END,
                    session_id=rid,
                    metadata={"matches": 0, "timed_out": True},
                )
            )
            return []
        coordinator.take_match(rid)
        job.coord_done = True
        segments = self._build_global_segments(poll) if isinstance(poll, list) else []
        self._event_bus.publish(
            Event(
                event_type=EventType.CB_COORDINATOR_MATCH_END,
                session_id=rid,
                metadata={"matches": len(segments), "timed_out": False},
            )
        )
        return segments

    def _build_global_segments(
        self, matches: "list[BlendMatch]"
    ) -> list[CBMatchResult]:
        """Convert coordinator matches into chunk-granular retrievable segments.

        The coordinator ``chunk_hash`` is the same content hash a local match
        holds; the retrieve path expands it with the request's model, salt,
        world size, and tags, which the coordinator has already filtered.

        Returns:
            One :class:`CBMatchResult` per matched chunk (request order).
        """
        chunk_size = self._ctx.default_chunk_size
        return [
            CBMatchResult(
                old_st=m.old_st,
                old_ed=m.old_st + chunk_size,
                cur_st=m.cur_st,
                cur_ed=m.cur_st + chunk_size,
                hash=m.chunk_hash,
            )
            for m in matches
        ]
