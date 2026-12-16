# SPDX-License-Identifier: Apache-2.0
"""BlendModule: composition of the blend mixins + engine-module wiring."""

# Standard
from collections import OrderedDict
from queue import Queue
from typing import Any
import threading
import time
import weakref

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.token_codec import unpack_token_ids
from lmcache.v1.mp_coordinator.blend_client import BlendCoordinatorClient
from lmcache.v1.multiprocess.engine_context import (
    MPCacheServerContext,
    finish_lookup_read,
)
from lmcache.v1.multiprocess.engine_module import (
    DiscoverableModule,
    EngineModule,
    InstanceLivenessTarget,
    ModuleBuildContext,
)
from lmcache.v1.multiprocess.modules.blend import reorder as blend_reorder
from lmcache.v1.multiprocess.modules.blend.fingerprint_eviction import (
    FingerprintEvictionMixin,
    FingerprintEvictionTracker,
)
from lmcache.v1.multiprocess.modules.blend.lookup import (
    LookupMixin,
    _CBUnifiedJob,
)
from lmcache.v1.multiprocess.modules.blend.matcher import BlendTokenRangeMatcher
from lmcache.v1.multiprocess.modules.blend.registration import RegistrationMixin
from lmcache.v1.multiprocess.modules.blend.retrieve import (
    RetrieveMixin,
    _DeviceEvent,
)
from lmcache.v1.multiprocess.modules.blend.rope import _CBRopeState
from lmcache.v1.multiprocess.modules.blend.store import (
    CB_FINGERPRINTS_KIND,
    FpJob,
    StoreMixin,
)
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.session import Session

logger = init_logger(__name__)

_BLEND_PROTOCOL_VERSION = 1


def _handshake_response(client_version: int) -> tuple[int, bool]:
    return (
        _BLEND_PROTOCOL_VERSION,
        client_version == _BLEND_PROTOCOL_VERSION,
    )


class BlendModule(
    DiscoverableModule,
    FingerprintEvictionMixin,
    LookupMixin,
    RegistrationMixin,
    RetrieveMixin,
    StoreMixin,
    InstanceLivenessTarget,
    EngineModule,
):
    """Paged-aware blend. Wraps LMCacheDrivenTransfer STORE to register
    fingerprints; serves CB rope/lookup/retrieve RPCs; reads cross-module
    GPU state via :class:`LMCacheDrivenTransferModule.cache_contexts`."""

    module_name = "blend"
    # Must be built after LMCacheDrivenTransferModule, which it wraps and whose
    # cache_contexts it reads at construction time via build_ctx.require().
    module_dependencies = (LMCacheDrivenTransferModule,)

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> EngineModule | None:
        """Build when ``--engine-type blend`` is selected."""
        if build_ctx.mp_config.engine_type != "blend":
            return None

        mode = build_ctx.mp_config.supported_transfer_mode
        if mode == "engine_driven":
            raise ValueError(
                "blend engine requires supported_transfer_mode "
                f"'lmcache_driven' or 'auto', got '{mode}'"
            )

        coordinator_config = build_ctx.coordinator_config
        if coordinator_config.url and not coordinator_config.event_reporting:
            logger.warning(
                "Coordinator URL is set but cache-event reporting is off, so "
                "the coordinator has no cache state to match against: fleet "
                "CacheBlend matching is disabled and blend will match "
                "locally only. Pass --coordinator-event-reporting (or set "
                "LMCACHE_COORDINATOR_EVENT_REPORTING=true) to enable it."
            )
        coordinator = BlendCoordinatorClient.maybe_create(
            coordinator_config.url if coordinator_config.event_reporting else "",
            timeout=coordinator_config.blend_timeout,
            match_concurrency=coordinator_config.blend_match_concurrency,
        )
        transfer_module = build_ctx.require(LMCacheDrivenTransferModule)
        return cls(
            build_ctx.engine_context,
            transfer_module,
            coordinator=coordinator,
            enable_segmented_prefix=build_ctx.mp_config.enable_segmented_prefix,
            enable_dedup_content_fingerprint=(
                build_ctx.mp_config.enable_dedup_content_fingerprint
            ),
            enable_reorder=build_ctx.mp_config.enable_blend_reorder,
            enable_dedup_content_kv=build_ctx.mp_config.enable_dedup_content_kv,
        )

    #: ``Session.extras`` key: ``{"key": lookup key, "per_hash": {hash: keys}}``
    #: — the sparse lookup's read-lock reservation, consumed by exactly one
    #: ``extras.pop`` (the retrieve, or :meth:`_release_unretrieved_locks`).
    UNRETRIEVED_KEYS_EXTRA = "cb.unretrieved_read_locked_keys"
    #: Session extra (``--enable-dedup-content-kv``): request token ranges
    #: ``(start, end)`` whose KV the lookup found cached under another prefix.
    CACHED_CHUNKS_EXTRA = "cb.cached_chunks"

    def __init__(
        self,
        ctx: MPCacheServerContext,
        lmcache_driven_transfer: LMCacheDrivenTransferModule,
        coordinator: "BlendCoordinatorClient | None" = None,
        enable_segmented_prefix: bool = False,
        enable_dedup_content_fingerprint: bool = False,
        enable_reorder: bool = False,
        enable_dedup_content_kv: bool = False,
    ):
        self._ctx = ctx
        # Skip storing chunks whose content this request's lookup found cached.
        self._dedup_content_kv = enable_dedup_content_kv
        self._transfer_module = lmcache_driven_transfer
        # Retain the gapped prefix on a mid-prefix L2 retrieve failure
        # instead of truncating at the gap.
        self._segmented_prefix = enable_segmented_prefix
        # Fleet-wide fingerprint directory; None => purely local matching.
        self._coordinator = coordinator
        self._dedup_content = enable_dedup_content_fingerprint

        self._token_range_matcher = BlendTokenRangeMatcher(
            ctx.default_chunk_size,
            dedup_content=enable_dedup_content_fingerprint,
        )
        # Reorder planner (copy one cached prompt). Off with a coordinator: a
        # plan sees only this server's prompts.
        reorder = enable_reorder and coordinator is None
        if enable_reorder and not reorder:
            logger.warning("--enable-blend-reorder is ignored with a coordinator")
        self._prompt_store = blend_reorder.PromptStore() if reorder else None
        if reorder:  # compile the probe's numba kernels now, not in a plan
            self._token_range_matcher.match_sub_sequence([0] * ctx.default_chunk_size)
        self._event_bus = ctx.event_bus
        self._cb_rope_state: dict[int, _CBRopeState] = {}

        # Backstop for locks the retrieve never consumed.
        ctx.session_manager.destroy_listeners.append(self._release_unretrieved_locks)

        # vLLM may call retrieve twice per request; already-scattered ranges
        # are skipped. Bounded LRU keyed by (request id, WORKER id): at TP>1
        # each worker scatters into its own KV buffers, so the key must
        # include the worker or later ranks skip work they never did.
        self._cb_applied_match_ranges: "OrderedDict[tuple[str, int | None], set[tuple[bytes, int, int, tuple]]]" = OrderedDict()  # noqa: E501

        # Request-invariant retrieve-plan specs per GPU context. The cached
        # tuple holds the rope_state it was resolved against so a
        # re-registration invalidates by identity.
        self._cb_plan_invariants: "weakref.WeakKeyDictionary[Any, tuple]" = (
            weakref.WeakKeyDictionary()
        )
        # Pinned + device slot-mapping staging per GPU context, grown on demand.
        self._cb_slot_staging: "weakref.WeakKeyDictionary[Any, tuple]" = (
            weakref.WeakKeyDictionary()
        )
        # Completion event per context; the next retrieve host-syncs it before
        # reusing the shared slot/temp buffers.
        self._cb_plan_done_events: "weakref.WeakKeyDictionary[Any, _DeviceEvent]" = (
            weakref.WeakKeyDictionary()
        )
        # Retrieve-owned stream per context: keeps retrieves out of the shared
        # stream's store gather/commit traffic.
        self._cb_retrieve_streams: "weakref.WeakKeyDictionary[Any, Any]" = (
            weakref.WeakKeyDictionary()
        )
        self._cb_retrieve_cupy_streams: "weakref.WeakKeyDictionary[Any, Any]" = (
            weakref.WeakKeyDictionary()
        )

        # Non-blocking cb_unified_lookup poll state (submit-once, poll-on-recall)
        # so the handler never holds a worker thread across the L2->L1 loads.
        self._cb_jobs: dict[str, _CBUnifiedJob] = {}
        self._cb_jobs_lock = threading.Lock()

        # Async fingerprint registration: store enqueues (stream-ordered via
        # the device host-func dispatcher), worker drains. The request_id is
        # the enqueuing store's, so the registration event is attributed to
        # it rather than to the drainer.
        self._fingerprint_queue: "Queue[FpJob]" = Queue()
        lmcache_driven_transfer.register_host_func(
            CB_FINGERPRINTS_KIND, self._fingerprint_queue.put_nowait, FpJob
        )
        self._fingerprint_stop = threading.Event()
        self._fingerprint_worker = threading.Thread(
            target=self._drain_fingerprint_queue,
            name="cb-fingerprint-worker",
            daemon=True,
        )
        self._fingerprint_worker.start()

        # In-flight fingerprint hashes; storage_gate keeps these from eviction.
        self._pending_fp_hashes: set[bytes] = set()
        self._pending_fp_lock = threading.Lock()

        # Lazy eviction strikes; evict only at threshold so async re-store
        # can refresh the bucket first.
        self._stale_strike: dict[bytes, int] = {}
        self._STALE_STRIKE_THRESHOLD = 2

        # Proactive eviction: storage key events name the chunks that lost a
        # key, so their fingerprints go before a lookup has to miss on them.
        self._fingerprint_eviction = FingerprintEvictionTracker()
        self._subscribe_fingerprint_eviction()

    @property
    def context(self) -> MPCacheServerContext:
        return self._ctx

    @request_handler()
    def cb_protocol_handshake(self, client_version: int) -> tuple[int, bool]:
        return _handshake_response(client_version)

    def report_status(self) -> dict:
        cache_contexts = self._transfer_module.context_entries_snapshot()

        def _meta(iid: int) -> "tuple[str, int] | None":
            entry = cache_contexts.get(iid)
            return (entry.model_name, entry.world_size) if entry is not None else None

        with self._cb_jobs_lock:
            active_cb_lookups = len(self._cb_jobs)
        return {
            "registered_cb_rope_instances": list(self._cb_rope_state.keys()),
            "cb_rope_meta": {str(iid): _meta(iid) for iid in self._cb_rope_state},
            "active_cb_lookups": active_cb_lookups,
        }

    @request_handler(HandlerType.BLOCKING)
    def cb_reorder_plan(
        self,
        key: IPCCacheServerKey,
        keep_prefix: int,
        budget_ms: int,
    ) -> list[int]:
        """Order the key's tokens so the prompt starts with an exact copy of
        a cached prompt from the key's namespace, keeping the first
        ``keep_prefix`` tokens in place (``reorder.plan``).

        Returns:
            The reordered token ids, or an empty list to keep the prompt.
        """
        store = self._prompt_store
        if store is None:
            return []
        deadline = time.monotonic() + budget_ms / 1e3
        P = unpack_token_ids(key.token_bytes)
        try:
            ns = store.resolve(key.model_name, key.world_size, key.cache_salt)
            if ns is None:  # the salt must match; empty name / zero size = any
                return []
            hits = self._token_range_matcher.match_sub_sequence(P)
            cands, base = store.candidates(
                ns,
                [h.hash for h in hits],
                self._ctx.default_token_hasher.compute_chunk_hashes(P),
            )
            perm = blend_reorder.plan(
                P,
                cands,
                self._ctx.default_chunk_size,
                base,
                deadline,
                keep_prefix,
            )
        except Exception:
            logger.exception("CB reorder: planning %s failed", key.request_id)
            return []
        return [P[i] for i in perm] if perm else []

    def _release_unretrieved_locks(self, session: Session) -> None:
        """Abandon any in-flight blend lookup and release unretrieved read locks.

        Without this, a request that ends before ``cb_unified_lookup`` finishes
        would leak its ``_cb_jobs`` entry, prefetch handles, coordinator match
        entry, and L1 read locks; one that finishes lookup but never sends
        ``CB_RETRIEVE_PRE_COMPUTED`` would pin its sparse chunks in L1 until TTL.
        Session destruction is the safe release point: no poll or retrieve can
        legitimately rely on this session after it is removed.
        """
        try:
            self._abandon_cb_job(session.request_id)
        except Exception:
            logger.exception(
                "Failed to abandon in-flight CB lookup for ended request %s",
                session.request_id,
            )
        stash = session.extras.pop(self.UNRETRIEVED_KEYS_EXTRA, None)
        if not stash:
            return
        keys = [key for hash_keys in stash["per_hash"].values() for key in hash_keys]
        # No retrieve consumed anything, so the full reservation is still held.
        desc = stash.get("shard_replication_desc")
        if desc is None and session.lookup_layout is not None:
            desc = session.lookup_layout.shard_replication_desc
        finish_lookup_read(
            self._ctx,
            stash["key"],
            keys,
            stash.get("l1_owners"),
            desc,
        )
        logger.info(
            "Released %d unretrieved read lock(s) for ended request %s",
            len(keys),
            session.request_id,
        )

    def close(self) -> None:
        listeners = self._ctx.session_manager.destroy_listeners
        if self._release_unretrieved_locks in listeners:
            listeners.remove(self._release_unretrieved_locks)
        with self._cb_jobs_lock:
            remaining = list(self._cb_jobs.items())
            self._cb_jobs.clear()
        for rid, job in remaining:
            try:
                with job.lock:
                    self._release_job_resources(rid, job)
            except Exception:
                logger.exception(
                    "Failed to clean up in-flight CB lookup %s during close", rid
                )
        self._fingerprint_stop.set()
        if self._coordinator is not None:
            # Joins the client's daemon thread and closes its httpx.Client.
            self._coordinator.close()
        self._cb_rope_state.clear()

    def drop_instance_state(self, instance_id: int) -> None:
        """Drop CB rope state for a reaped instance (InstanceLivenessTarget
        hook); the GPU cache context is owned by LMCacheDrivenTransferModule."""
        if self._cb_rope_state.pop(instance_id, None) is not None:
            logger.info("Dropped CB rope state for reaped instance %d", instance_id)
