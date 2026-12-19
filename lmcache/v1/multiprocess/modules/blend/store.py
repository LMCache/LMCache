# SPDX-License-Identifier: Apache-2.0
"""Blend STORE hook: async chunk-fingerprint registration + drainers."""

# Standard
from contextlib import ExitStack
from queue import Empty as QueueEmpty
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # Standard
    from queue import Queue
    import threading

    # First Party
    from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
    from lmcache.v1.multiprocess.modules.blend.matcher import (
        BlendTokenRangeMatcher,
    )
    from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
        LMCacheDrivenTransferModule,
    )

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.token_codec import TOKEN_STRIDE, unpack_token_ids
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.multiprocess.modules.blend.read_set import (
    _classify_cb_read_groups,
    _per_rank_read_groups,
)
from lmcache.v1.multiprocess.native_completion import submit_callback_to_stream
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler

logger = init_logger(__name__)

#: Dispatcher kind for stream-ordered fingerprint enqueues.
CB_FINGERPRINTS_KIND = "cb_fingerprints"

#: One fingerprint-registration job:
#: (tokens_in_range, chunk_hashes, position_offset, request_id). Also the
#: msgspec decode type for the dispatcher payload.
FpJob = tuple[list[int], list[bytes], int, str]


class StoreMixin:
    """STORE fingerprint handlers of ``BlendModule``; state lives on the
    composed instance."""

    if TYPE_CHECKING:
        # State owned by BlendModule.__init__; declared so the mixin type-checks.
        _ctx: "MPCacheServerContext"
        _event_bus: Any
        _transfer_module: "LMCacheDrivenTransferModule"
        _token_range_matcher: "BlendTokenRangeMatcher"
        _fingerprint_queue: "Queue[FpJob]"
        _fingerprint_stop: "threading.Event"
        _pending_fp_hashes: set[bytes]
        _pending_fp_lock: "threading.Lock"
        _prompt_store: Any
        _dedup_content_kv: bool
        CACHED_CHUNKS_EXTRA: str

    @request_handler(
        HandlerType.BLOCKING,
        requires_client_affinity=True,
    )
    def store(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        gpu_block_ids: list[list[int]],
        event_ipc_handle: bytes,
    ) -> tuple[bytes, bool]:
        """Paged store, then register the stored chunks as match fingerprints.

        Delegates the KV write to ``LMCacheDrivenTransfer.store``, then
        (worker 0 only) enqueues chunk hashes for async fingerprint
        registration ordered after the L1 commit. Fingerprint failures are
        logged, never raised — they do not affect store correctness.

        Returns:
            The underlying ``LMCacheDrivenTransfer.store`` result
            (event handle, success).
        """
        extra: dict[str, Any] = {}
        if getattr(self, "_dedup_content_kv", False):
            # Skip chunks the lookup found already cached under another prefix.
            session = self._ctx.session_manager.get(key.request_id)
            covered = session.extras.get(self.CACHED_CHUNKS_EXTRA) if session else None
            if covered:
                cs = self._ctx.default_chunk_size
                extra["skip_chunks"] = [
                    i in covered for i in range(key.start // cs, key.end // cs)
                ]
        # Hold running_transfer across both store_with_chunk_mask and the
        # subsequent CB_FINGERPRINTS stream callback so ContextEntry.close()
        # cannot interleave between them and force an unordered fallback while
        # D2H copies and finish_write are still draining on cupy_stream.
        entry = None
        try:
            entry = self._transfer_module.get_and_touch_context_entry(instance_id)
        except Exception:
            logger.debug(
                "CB fingerprint groups unresolved for instance %d", instance_id
            )

        with ExitStack() as stack:
            admitted = False
            if entry is not None:
                admitted = stack.enter_context(entry.running_transfer())
                if admitted:
                    # A blend reuses only the attention and aux groups, so check
                    # just those and skip the recurrent-state check. Of those,
                    # check only the groups this worker writes alone: an object
                    # shared by several TP ranks is written by whichever of them
                    # reserves it first, so this worker's mask cannot vouch for
                    # it (a lookup still checks that it exists). If the groups to
                    # check are unknown, check every group.
                    try:
                        attn_desc = (
                            entry.cache_context.kv_layer_groups_manager.get_attn_desc()
                        )
                        extra["mask_object_groups"] = _per_rank_read_groups(
                            _classify_cb_read_groups(
                                attn_desc.num_object_groups, attn_desc.group_kinds
                            ).blend_gids,
                            self._ctx.layout_desc_registry.find_shard_replication_desc(
                                key.model_name, key.world_size, entry.engine_id
                            ),
                        )
                    except Exception:
                        logger.debug(
                            "CB fingerprint groups unresolved for instance %d",
                            instance_id,
                        )

            handle, store_ok, stored_mask = self._transfer_module.store_with_chunk_mask(
                key, instance_id, gpu_block_ids, event_ipc_handle, **extra
            )
            result = (handle, store_ok)
            skip = extra.get("skip_chunks")
            if skip:
                # A skipped chunk was not stored by this request. The mask says
                # so only when it checks some group; with every read group shared
                # across ranks it checks none.
                stored_mask = [
                    m and not (i < len(skip) and skip[i])
                    for i, m in enumerate(stored_mask)
                ]

            # The matcher is engine-shared; only worker 0 registers.
            if key.worker_id not in (0, None):
                return result

            # Stream-ordered enqueue via the device host-func dispatcher: the
            # completion fires at this stream position (after the L1-commit
            # callback, else lookups drop the whole group as stale) without
            # acquiring the GIL on the driver thread.
            chunk_hashes: list[bytes] = []
            tokens_in_range: list[int] = []
            try:
                session = self._ctx.session_manager.get_or_create(key.request_id)
                # Request-end cleanup may have replaced the session; re-set
                # tokens (idempotent if it survived, corrective if not).
                session.set_tokens(key.token_bytes)
                chunk_hashes = [
                    TokenHasher.hash_to_bytes(h)
                    for h in session.get_hashes(key.start, key.end)
                ]
                if not chunk_hashes:
                    return result
                # Record prompts whose KV was stored, for the reorder planner.
                if getattr(self, "_prompt_store", None) is not None and any(
                    stored_mask
                ):
                    self._record_prompt(key, session)
                tokens_in_range = unpack_token_ids(
                    key.token_bytes[key.start * TOKEN_STRIDE : key.end * TOKEN_STRIDE]
                )

                # Register only committed chunks: a fingerprint for a skipped
                # chunk would advertise content that was never persisted.
                def _stored(i: int) -> bool:
                    return stored_mask[i] if i < len(stored_mask) else False

                jobs: list[FpJob] = []
                chunk_size = self._ctx.default_chunk_size
                run_start: int | None = None
                for i in range(len(chunk_hashes) + 1):
                    if i < len(chunk_hashes) and _stored(i):
                        if run_start is None:
                            run_start = i
                        continue
                    if run_start is None:
                        continue
                    jobs.append(
                        (
                            tokens_in_range[run_start * chunk_size : i * chunk_size],
                            chunk_hashes[run_start:i],
                            key.start + run_start * chunk_size,
                            key.request_id,
                        )
                    )
                    run_start = None
                if not jobs:
                    return result

                active_entry = entry
                active_admitted = admitted
                if active_entry is not None:
                    current_entry = self._transfer_module.get_and_touch_context_entry(
                        instance_id
                    )
                    if current_entry is not None and current_entry is not active_entry:
                        active_entry = current_entry
                        active_admitted = stack.enter_context(
                            active_entry.running_transfer()
                        )

                if active_entry is not None and not active_admitted:
                    # Context entry is already closing/closed; skip unordered
                    # fallback so fingerprints cannot race ahead of an in-flight
                    # stream drain / finish_write commit.
                    return result

                with self._pending_fp_lock:
                    for _, hashes, _, _ in jobs:
                        self._pending_fp_hashes.update(hashes)
                gpu_ctx = (
                    active_entry.cache_context if active_entry is not None else None
                )
                for job in jobs:
                    if gpu_ctx is not None and gpu_ctx.cupy_stream is not None:
                        submit_callback_to_stream(
                            gpu_ctx.cupy_stream, CB_FINGERPRINTS_KIND, job
                        )
                    else:
                        self._fingerprint_queue.put_nowait(job)
            except Exception:
                logger.exception(
                    "CB fingerprint enqueue failed for request %s "
                    "(does not affect store correctness)",
                    key.request_id,
                )

            return result

    def _record_prompt(self, key: IPCCacheServerKey, session: Any) -> None:
        """Remember a stored prompt for the reorder planner. The chain starts
        at chunk 0 because a request's first store starts at its prefix hit.
        Never raises: reorder planning is best-effort."""
        try:
            chain = [
                TokenHasher.hash_to_bytes(h) for h in session.get_hashes(0, key.end)
            ]
            self._prompt_store.record(
                (key.model_name, key.world_size, key.cache_salt),
                key.request_id,
                unpack_token_ids(key.token_bytes),
                chain,
            )
        except Exception:
            logger.exception("CB reorder: recording %s failed", key.request_id)

    def _drain_fingerprints_sync(self) -> None:
        """Sync-drain pending fingerprint registrations (the async drainer
        races at low max_tokens). Must not clear ``_pending_fp_hashes`` —
        only the async drainer owns that."""
        while True:
            try:
                job = self._fingerprint_queue.get_nowait()
            except QueueEmpty:
                break
            tokens_in_range, chunk_hashes, position_offset, rid = job
            try:
                n_new = self._token_range_matcher.on_new_token_hashes(
                    tokens_in_range, chunk_hashes, position_offset=position_offset
                )
                self._emit_fingerprints_registered(rid, n_new)
            except Exception:
                logger.exception("CB fingerprint registration failed (sync drain)")

    def _emit_fingerprints_registered(self, rid: str, num_chunks: int) -> None:
        """Publish CB_FINGERPRINTS_REGISTERED for one drained registration job.

        ``num_chunks`` counts only chunks the matcher newly indexed (skipped
        and deduplicated chunks excluded); nothing is published when it is
        zero — a re-store of known content is not a registration.
        """
        if num_chunks <= 0:
            return
        self._event_bus.publish(
            Event(
                event_type=EventType.CB_FINGERPRINTS_REGISTERED,
                session_id=rid,
                metadata={
                    "num_chunks": num_chunks,
                    # Only full chunks are hashed, so every indexed chunk
                    # covers exactly chunk_size tokens.
                    "num_tokens": num_chunks * self._token_range_matcher.chunk_size,
                },
            )
        )

    def _drain_fingerprint_queue(self) -> None:
        """Best-effort background drainer for _fingerprint_queue."""
        while not self._fingerprint_stop.is_set():
            try:
                job = self._fingerprint_queue.get(timeout=0.1)
            except QueueEmpty:
                continue
            tokens_in_range, chunk_hashes, position_offset, rid = job
            try:
                n_new = self._token_range_matcher.on_new_token_hashes(
                    tokens_in_range, chunk_hashes, position_offset=position_offset
                )
                self._emit_fingerprints_registered(rid, n_new)
            except Exception:
                logger.exception("CB fingerprint registration failed (async)")
            finally:
                with self._pending_fp_lock:
                    self._pending_fp_hashes.difference_update(chunk_hashes)
