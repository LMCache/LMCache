# SPDX-License-Identifier: Apache-2.0
"""Thin delegation tests for lazy offload in ``LMCacheMPConnector``.

The connector forwards lifecycle events to ``LazyOffloadManager`` and applies
the returned ``LazyOffloadActions``. These tests pin that boundary with a
recording manager double; manager-internal behaviour is covered by the manager
and policy suites.
"""

# Standard
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

# Third Party
import pytest

pytest.importorskip("vllm", reason="MP connector imports vLLM at module top")

# Third Party
from vllm.v1.request import RequestStatus  # noqa: E402

# First Party
from lmcache.integration.vllm.lazy_offload_manager import (  # noqa: E402
    LazyOffloadActions,
    LazyOffloadManager,
)
from lmcache.integration.vllm.lmcache_mp_connector import (  # noqa: E402
    KVConnectorRole,
    LMCacheMPConnector,
)
from lmcache.integration.vllm.lmcache_mp_metadata import (  # noqa: E402
    LMCacheMPConnectorMetadata,
    LMCacheMPRequestMetadata,
    LMCacheMPRequestState,
    LMCacheMPRequestTracker,
    LMCacheMPWorkerMetadata,
    StorePins,
)
from lmcache.integration.vllm.lmcache_mp_metrics import (  # noqa: E402
    LMCacheMPConnectorStats,
)
from lmcache.integration.vllm.vllm_multi_process_adapter import (  # noqa: E402
    LoadStoreOp,
)
from lmcache.v1.common.token_codec import (  # noqa: E402
    pack_token_ids,
)
from tests.integration.vllm.lazy_offload.block_pool_fake import (  # noqa: E402
    TOKENS_PER_BLOCK,
)
import lmcache.integration.vllm.lmcache_mp_connector as mp_connector_module  # noqa: E402


@dataclass
class _RecordingManager:
    """Configurable test double for the connector's manager boundary."""

    scheduler_actions: LazyOffloadActions = field(default_factory=LazyOffloadActions)
    store_actions: LazyOffloadActions = field(default_factory=LazyOffloadActions)
    finished_actions: LazyOffloadActions = field(default_factory=LazyOffloadActions)
    arrival_actions: LazyOffloadActions = field(default_factory=LazyOffloadActions)
    scheduler_steps: list[object] = field(default_factory=list)
    store_results: list[tuple[set[str], dict[str, int]]] = field(default_factory=list)
    finished_requests: list[str] = field(default_factory=list)
    reset_requests: list[str] = field(default_factory=list)
    arrived_requests: list[str] = field(default_factory=list)
    candidates: list[LMCacheMPRequestMetadata] = field(default_factory=list)
    bound_pools: list[object] = field(default_factory=list)
    final_log_calls: int = 0
    inflight_store_work: bool = False
    call_log: list[str] = field(default_factory=list)

    def on_scheduler_step(self, scheduler_output: object) -> LazyOffloadActions:
        """Record one scheduler step."""
        self.scheduler_steps.append(scheduler_output)
        return self.scheduler_actions

    def on_store_results(
        self, failed_request_ids: set[str], completed_store_counts: dict[str, int]
    ) -> LazyOffloadActions:
        """Record one batch of store receipts."""
        self.store_results.append((failed_request_ids, completed_store_counts))
        return self.store_actions

    def on_request_finished(self, request_id: str) -> LazyOffloadActions:
        """Record that a request finished."""
        self.finished_requests.append(request_id)
        return self.finished_actions

    def on_request_reset(self, request_id: str) -> None:
        """Record that a request was preempted."""
        self.reset_requests.append(request_id)

    def on_request_arrived(self, request_id: str) -> LazyOffloadActions:
        """Record that a tracker was created for a request id."""
        self.arrived_requests.append(request_id)
        return self.arrival_actions

    def add_store_candidate(self, metadata: LMCacheMPRequestMetadata) -> None:
        """Record one store offered for deferral."""
        self.candidates.append(metadata)

    def bind_block_pool(self, pool: object) -> None:
        """Record the block pool the connector bound."""
        self.bound_pools.append(pool)

    def has_inflight_store_work(self) -> bool:
        """Report whether submitted stores are still holding GPU blocks."""
        return self.inflight_store_work

    def log_final_stats(self) -> None:
        """Count one shutdown-logging request."""
        self.final_log_calls += 1
        self.call_log.append("manager.log_final_stats")


class _FakeSchedulerAdapter:
    """Records the scheduler-adapter side effects the tested paths trigger."""

    def __init__(self, call_log: list[str]) -> None:
        """Record into a log shared with the manager double."""
        self.call_log = call_log
        self.ended_sessions: list[str] = []
        self.shutdown_calls = 0
        self.lookup_result: int | None = 0
        self.lmcache_tokens_per_chunk = TOKENS_PER_BLOCK
        self.lookup_requests: list[str] = []
        self.cleaned_up_lookups: list[str] = []

    def end_session(self, request_id: str) -> None:
        """Record one LMCache session teardown."""
        self.ended_sessions.append(request_id)

    def shutdown(self) -> None:
        """Count one adapter shutdown."""
        self.shutdown_calls += 1
        self.call_log.append("adapter.shutdown")

    def maybe_submit_lookup_request(
        self,
        request_id: str,
        packed_token_ids: bytes,
        cache_salt: str = "",
        request_configs: dict[str, Any] | None = None,
        reserve_last_token: bool = False,
        include_unfull_chunk: bool = False,
        start: int = 0,
    ) -> None:
        """Record one lookup submission."""
        self.lookup_requests.append(request_id)

    def check_lookup_result(self, request_id: str) -> int | None:
        """Report the canned lookup outcome."""
        return self.lookup_result

    def cleanup_lookup_result(self, request_id: str) -> None:
        """Record one lookup-state cleanup."""
        self.cleaned_up_lookups.append(request_id)


class _ConstructorFakeSchedulerAdapter:
    """Stands in for the real adapter in full-constructor tests."""

    lmcache_tokens_per_chunk = 16 * TOKENS_PER_BLOCK

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeKVTransferConfig:
    """The ``KVTransferConfig`` members the connector constructor reads."""

    def __init__(self, extra_config: dict[str, Any]) -> None:
        self.kv_connector_extra_config = extra_config
        self.is_kv_producer = True

    def get_from_extra_config(self, key: str, default: Any) -> Any:
        """Read one entry of ``kv_connector_extra_config``."""
        return self.kv_connector_extra_config.get(key, default)


def _make_vllm_config(
    lazy_offload: bool, enable_prefix_caching: bool
) -> SimpleNamespace:
    """Duck-typed single-rank ``VllmConfig`` for constructor validation."""
    return SimpleNamespace(
        kv_transfer_config=_FakeKVTransferConfig(
            {"lmcache.mp.lazy_offload": lazy_offload}
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=enable_prefix_caching,
            block_size=TOKENS_PER_BLOCK,
        ),
        parallel_config=SimpleNamespace(
            world_size=1,
            rank=0,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
        ),
        model_config=SimpleNamespace(
            model="test-model", use_mla=False, is_hybrid=False
        ),
    )


@dataclass
class _Harness:
    """A scheduler-side connector wired to doubles, plus the doubles."""

    connector: LMCacheMPConnector
    manager: _RecordingManager
    adapter: _FakeSchedulerAdapter


def _make_connector() -> _Harness:
    """Construct the smallest scheduler-side connector these tests need."""
    connector = LMCacheMPConnector.__new__(LMCacheMPConnector)
    manager = _RecordingManager()
    adapter = _FakeSchedulerAdapter(manager.call_log)
    # ``role`` is a read-only property over ``_role`` on the vLLM base.
    connector._role = KVConnectorRole.SCHEDULER
    connector.lazy_offload = True
    connector.request_trackers = {}
    connector._request_snapshot_enabled = False
    connector._observed_requests = {}
    connector._delay_free_req_ids = set()
    connector._store_pins = StorePins(num_workers=1)
    connector._group_tokens_per_block = [TOKENS_PER_BLOCK]
    connector._hit_alignment_tokens = TOKENS_PER_BLOCK
    connector._lazy_offload_manager = manager  # type: ignore[assignment]
    connector.scheduler_adapter = adapter  # type: ignore[assignment]
    connector._connector_stats = LMCacheMPConnectorStats()
    connector._can_store = True
    connector._reserve_last_token_for_lookup = False
    # Default config: store only complete prompt chunks, no decode tokens.
    connector._save_decode_cache = False
    connector._save_unfull_chunk = False
    connector._mamba_relocation_window = 0
    # To make transfer_intermediate_tensors False and turn off Q tensor capture
    connector._vllm_config = _make_vllm_config(
        lazy_offload=True, enable_prefix_caching=False
    )
    return _Harness(connector, manager, adapter)


def _store_metadata(request_id: str = "req") -> LMCacheMPRequestMetadata:
    return LMCacheMPRequestMetadata(
        request_id=request_id,
        direction="STORE",
        op=LoadStoreOp(
            token_bytes=pack_token_ids(range(32)),
            block_ids=[[1, 2]],
            start=0,
            end=32,
        ),
        cache_salt="",
    )


def _scheduler_output(total_tokens: int = 32) -> SimpleNamespace:
    return SimpleNamespace(
        total_num_scheduled_tokens=total_tokens,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[], new_block_ids=[], resumed_req_ids=[], num_computed_tokens=[]
        ),
        preempted_req_ids=[],
    )


def _stub_regular_step_processing(connector: LMCacheMPConnector) -> None:
    """Silence the non-lazy per-step passes so only the manager fork runs."""

    def _no_op(*args: Any, **kwargs: Any) -> None:
        return None

    connector._process_retrieve_requests = _no_op  # type: ignore[method-assign]
    connector._process_new_requests = _no_op  # type: ignore[method-assign]
    connector._process_cached_requests = _no_op  # type: ignore[method-assign]
    connector._report_block_allocation_deltas = _no_op  # type: ignore[method-assign]


def test_constructor_rejects_lazy_offload_without_prefix_caching() -> None:
    """Eviction detection reads vLLM block hashes, which only exist while prefix caching
    maintains them; the misconfiguration must fail fast, before the server handshake.
    """
    with pytest.raises(ValueError, match="prefix caching"):
        LMCacheMPConnector(
            _make_vllm_config(lazy_offload=True, enable_prefix_caching=False),  # type: ignore[arg-type]
            KVConnectorRole.SCHEDULER,
        )


def test_constructor_accepts_eager_without_prefix_caching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The guard is scoped to lazy mode; eager deployments keep working with prefix
    caching off.
    """
    monkeypatch.setattr(
        mp_connector_module,
        "LMCacheMPSchedulerAdapter",
        _ConstructorFakeSchedulerAdapter,
    )

    connector = LMCacheMPConnector(
        _make_vllm_config(lazy_offload=False, enable_prefix_caching=False),  # type: ignore[arg-type]
        KVConnectorRole.SCHEDULER,
    )

    assert connector.lazy_offload is False


def test_constructor_wires_the_manager_for_the_lazy_scheduler_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scheduler-role constructor must build the manager the lazy routing path
    delegates to; the harness elsewhere in this file wires a recording double by hand,
    so only this test proves the production wiring exists.
    """
    monkeypatch.setattr(
        mp_connector_module,
        "LMCacheMPSchedulerAdapter",
        _ConstructorFakeSchedulerAdapter,
    )

    connector = LMCacheMPConnector(
        _make_vllm_config(lazy_offload=True, enable_prefix_caching=True),  # type: ignore[arg-type]
        KVConnectorRole.SCHEDULER,
    )

    assert connector.lazy_offload is True
    assert isinstance(connector._lazy_offload_manager, LazyOffloadManager)


def test_build_connector_meta_forwards_step_and_applies_actions() -> None:
    harness = _make_connector()
    _stub_regular_step_processing(harness.connector)
    store = _store_metadata()
    harness.manager.scheduler_actions = LazyOffloadActions(
        stores_to_submit=[store], sessions_to_end=["finished"]
    )
    output = _scheduler_output()

    metadata = harness.connector.build_connector_meta(output)

    assert harness.manager.scheduler_steps == [output]
    assert metadata.requests == [store]
    assert harness.adapter.ended_sessions == ["finished"]


def test_build_connector_meta_forwards_zero_token_step_to_manager() -> None:
    """The manager owns no-forward gating; the connector does not duplicate it."""
    harness = _make_connector()
    _stub_regular_step_processing(harness.connector)
    output = _scheduler_output(total_tokens=0)

    metadata = harness.connector.build_connector_meta(output)

    assert harness.manager.scheduler_steps == [output]
    assert len(metadata) == 0


def test_update_connector_output_forwards_receipts_and_applies_actions() -> None:
    harness = _make_connector()
    harness.manager.store_actions = LazyOffloadActions(sessions_to_end=["req"])
    output = SimpleNamespace(
        kv_cache_events=None,
        finished_sending=None,
        kv_connector_worker_meta=LMCacheMPWorkerMetadata(
            completed_store_requests={"req": 2},
            failed_store_requests={"req"},
        ),
    )

    harness.connector.update_connector_output(output)

    assert harness.manager.store_results == [({"req"}, {"req": 2})]
    assert harness.adapter.ended_sessions == ["req"]


def test_update_connector_output_ignores_foreign_metadata() -> None:
    harness = _make_connector()

    harness.connector.update_connector_output(
        SimpleNamespace(
            kv_cache_events=None, finished_sending=None, kv_connector_worker_meta=None
        )
    )

    assert harness.manager.store_results == []


def test_request_finished_forwards_event_and_keeps_lazy_return_contract() -> None:
    harness = _make_connector()
    harness.manager.finished_actions = LazyOffloadActions(sessions_to_end=["finished"])
    request = SimpleNamespace(request_id="req", kv_transfer_params=None)

    delay_free, params = harness.connector.request_finished(request, [])

    assert (delay_free, params) == (False, None)
    assert harness.manager.finished_requests == ["req"]
    assert harness.adapter.ended_sessions == ["finished"]
    # A request aborted before its lookup was consumed leaves lookup state
    # behind; both the eager and the lazy path have to drop it here.
    assert harness.adapter.cleaned_up_lookups == ["req"]


def test_new_request_arrival_forwards_event_and_applies_release() -> None:
    harness = _make_connector()
    harness.manager.arrival_actions = LazyOffloadActions(
        sessions_to_end=["predecessor"]
    )
    request = SimpleNamespace(
        request_id="X",
        status=RequestStatus.WAITING,
        cache_salt="",
        lora_request=None,
        all_token_ids=list(range(32)),
        block_hashes=[],
        num_prompt_tokens=32,
    )

    tracker = harness.connector._get_or_create_request_tracker(request)

    assert tracker is harness.connector.request_trackers["X"]
    assert harness.manager.arrived_requests == ["X"]
    assert harness.adapter.ended_sessions == ["predecessor"]


def test_preempted_tracker_reset_forwards_reset_before_rearrival() -> None:
    harness = _make_connector()
    request = SimpleNamespace(
        request_id="X",
        status=RequestStatus.PREEMPTED,
        cache_salt="",
        lora_request=None,
        all_token_ids=list(range(32)),
        block_hashes=[],
        num_prompt_tokens=32,
    )
    stale = LMCacheMPRequestTracker(request)  # type: ignore[arg-type]
    stale.state = LMCacheMPRequestState.READY
    harness.connector.request_trackers["X"] = stale

    tracker = harness.connector._get_or_create_request_tracker(request)  # type: ignore[arg-type]

    assert tracker is not stale
    assert harness.manager.reset_requests == ["X"]
    assert harness.manager.arrived_requests == ["X"]


def test_preempted_tracker_in_prefetching_state_is_kept() -> None:
    """get_num_new_matched_tokens may be polled repeatedly; a tracker still in its fresh
    PREFETCHING state carries no post-preemption residue, so a reset must not be
    forwarded for it.
    """
    harness = _make_connector()
    request = SimpleNamespace(
        request_id="X",
        status=RequestStatus.PREEMPTED,
        cache_salt="",
        lora_request=None,
        all_token_ids=list(range(32)),
        block_hashes=[],
        num_prompt_tokens=32,
    )
    fresh = LMCacheMPRequestTracker(request)  # type: ignore[arg-type]
    harness.connector.request_trackers["X"] = fresh

    tracker = harness.connector._get_or_create_request_tracker(request)  # type: ignore[arg-type]

    assert tracker is fresh
    assert harness.manager.reset_requests == []
    assert harness.manager.arrived_requests == []


def test_lazy_new_request_store_routes_to_manager_not_metadata() -> None:
    """In lazy mode a new request's store becomes a deferred candidate; nothing may
    reach the step's connector metadata, or the worker would store it immediately and
    the policy would have decided nothing.
    """
    harness = _make_connector()
    tokens = list(range(4 * TOKENS_PER_BLOCK))
    request = SimpleNamespace(
        request_id="L-new",
        status=RequestStatus.WAITING,
        cache_salt=None,
        lora_request=None,
        all_token_ids=tokens,
        block_hashes=[],
        prompt_token_ids=tokens,
        num_prompt_tokens=len(tokens),
    )
    assert harness.connector.get_num_new_matched_tokens(
        request, num_computed_tokens=0
    ) == (0, False)
    assert harness.adapter.lookup_requests == ["L-new"]
    tracker = harness.connector.request_trackers["L-new"]
    tracker.allocated_block_ids = {0: [1, 2, 3, 4]}
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="L-new", num_computed_tokens=0)],
        num_scheduled_tokens={"L-new": 4 * TOKENS_PER_BLOCK},
    )
    connector_metadata = LMCacheMPConnectorMetadata()

    harness.connector._process_new_requests(
        scheduler_output,
        connector_metadata,  # type: ignore[arg-type]
    )

    assert connector_metadata.requests == []
    assert [c.request_id for c in harness.manager.candidates] == ["L-new"]
    store = harness.manager.candidates[0]
    assert store.direction == "STORE"
    assert (store.op.start, store.op.end) == (0, 4 * TOKENS_PER_BLOCK)


def test_lazy_cached_request_store_routes_to_manager_not_metadata() -> None:
    """The cached-request path (decode steps, APC backfill) must take the same lazy fork
    as new requests: candidates to the manager, an empty step metadata.
    """
    harness = _make_connector()
    tokens = list(range(4 * TOKENS_PER_BLOCK))
    request = SimpleNamespace(
        request_id="L-cached",
        status=RequestStatus.WAITING,
        cache_salt=None,
        lora_request=None,
        all_token_ids=tokens,
        block_hashes=[],
        prompt_token_ids=tokens,
        num_prompt_tokens=len(tokens),
    )
    assert harness.connector.get_num_new_matched_tokens(
        request, num_computed_tokens=3 * TOKENS_PER_BLOCK + 4
    ) == (0, False)
    tracker = harness.connector.request_trackers["L-cached"]
    tracker.allocated_block_ids = {0: [1, 2, 3, 4]}
    scheduler_output = SimpleNamespace(
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["L-cached"],
            new_block_ids=[[]],
            resumed_req_ids={"L-cached"},
            num_computed_tokens=[3 * TOKENS_PER_BLOCK + 4],
        ),
        num_scheduled_tokens={"L-cached": 4},
    )
    connector_metadata = LMCacheMPConnectorMetadata()

    harness.connector._process_cached_requests(
        scheduler_output,
        connector_metadata,  # type: ignore[arg-type]
    )

    assert connector_metadata.requests == []
    assert [c.request_id for c in harness.manager.candidates] == ["L-cached"]
    store = harness.manager.candidates[0]
    assert (store.op.start, store.op.end) == (0, 3 * TOKENS_PER_BLOCK)


@pytest.mark.parametrize(
    ("lazy_offload", "stored_after_prompt", "stored_after_decode"),
    [
        (
            True,
            [(0, 3 * TOKENS_PER_BLOCK)],
            [(0, 3 * TOKENS_PER_BLOCK), (3 * TOKENS_PER_BLOCK, 4 * TOKENS_PER_BLOCK)],
        ),
        (False, [(0, 4 * TOKENS_PER_BLOCK)], [(0, 4 * TOKENS_PER_BLOCK)]),
    ],
)
def test_prompt_end_chunk_waits_for_the_hash_lookahead_only_when_lazy(
    monkeypatch: pytest.MonkeyPatch,
    lazy_offload: bool,
    stored_after_prompt: list[tuple[int, int]],
    stored_after_decode: list[tuple[int, int]],
) -> None:
    """With ``num_hash_lookahead_tokens=1`` vLLM hashes a block only once the
    next token exists, and lazy offload skips unhashed blocks: the last chunk
    of a chunk-aligned prompt is offered one step later. Eager stores do not
    read the hash and store it at once.
    """
    harness = _constructed_harness(monkeypatch, lazy_offload)
    tokens = list(range(4 * TOKENS_PER_BLOCK))
    _arrive(harness, "LA", tokens, num_computed_tokens=0)
    metadata = LMCacheMPConnectorMetadata()

    harness.connector._process_new_requests(
        SimpleNamespace(  # type: ignore[arg-type]
            scheduled_new_reqs=[SimpleNamespace(req_id="LA", num_computed_tokens=0)],
            num_scheduled_tokens={"LA": len(tokens)},
        ),
        metadata,
    )
    assert _stored_ranges(harness, metadata) == stored_after_prompt

    # The first decode step adds the token after the prompt.
    tokens.append(len(tokens))
    harness.connector._process_cached_requests(
        SimpleNamespace(  # type: ignore[arg-type]
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["LA"],
                new_block_ids=[None],
                resumed_req_ids=set(),
                num_computed_tokens=[len(tokens) - 1],
            ),
            num_scheduled_tokens={"LA": 1},
        ),
        metadata,
    )
    assert _stored_ranges(harness, metadata) == stored_after_decode


@pytest.mark.parametrize(
    ("lazy_offload", "stored_end"),
    [(True, 3 * TOKENS_PER_BLOCK), (False, 4 * TOKENS_PER_BLOCK)],
)
def test_cached_request_prompt_end_waits_for_the_hash_lookahead_only_when_lazy(
    monkeypatch: pytest.MonkeyPatch, lazy_offload: bool, stored_end: int
) -> None:
    """The cached-request path applies the same hold-back when it finishes a
    prompt."""
    harness = _constructed_harness(monkeypatch, lazy_offload)
    tokens = list(range(4 * TOKENS_PER_BLOCK))
    _arrive(harness, "LA", tokens, num_computed_tokens=2 * TOKENS_PER_BLOCK)
    metadata = LMCacheMPConnectorMetadata()

    harness.connector._process_cached_requests(
        SimpleNamespace(  # type: ignore[arg-type]
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["LA"],
                new_block_ids=[[]],
                resumed_req_ids={"LA"},
                num_computed_tokens=[2 * TOKENS_PER_BLOCK],
            ),
            num_scheduled_tokens={"LA": 2 * TOKENS_PER_BLOCK},
        ),
        metadata,
    )

    assert _stored_ranges(harness, metadata) == [(0, stored_end)]


def test_consumer_role_offers_no_new_request_store_to_the_manager() -> None:
    """A kv_consumer never writes, so the lazy manager must stay empty."""
    harness = _make_connector()
    harness.connector._can_store = False
    tokens = list(range(4 * TOKENS_PER_BLOCK))
    request = SimpleNamespace(
        request_id="C-new",
        status=RequestStatus.WAITING,
        cache_salt=None,
        lora_request=None,
        all_token_ids=tokens,
        block_hashes=[],
        prompt_token_ids=tokens,
        num_prompt_tokens=len(tokens),
    )
    harness.connector.get_num_new_matched_tokens(request, num_computed_tokens=0)
    harness.connector.request_trackers["C-new"].allocated_block_ids = {0: [1, 2, 3, 4]}
    connector_metadata = LMCacheMPConnectorMetadata()

    harness.connector._process_new_requests(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="C-new", num_computed_tokens=0)],
            num_scheduled_tokens={"C-new": 4 * TOKENS_PER_BLOCK},
        ),
        connector_metadata,  # type: ignore[arg-type]
    )

    assert harness.manager.candidates == []
    assert connector_metadata.requests == []


@pytest.mark.parametrize(
    ("resume_fields", "step_blocks", "expected_blocks"),
    [
        pytest.param({}, [5], [1, 2, 3, 4, 5], id="current-incremental"),
        pytest.param(
            {"resumed_req_ids": set()}, [5], [1, 2, 3, 4, 5], id="legacy-incremental"
        ),
        pytest.param(
            {"resumed_req_ids": {"C-cached"}},
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            id="legacy-resume",
        ),
    ],
)
def test_consumer_tracks_cached_blocks_without_offering_stores(
    resume_fields: dict[str, set[str]],
    step_blocks: list[int],
    expected_blocks: list[int],
) -> None:
    harness = _make_connector()
    harness.connector._can_store = False
    tokens = list(range(4 * TOKENS_PER_BLOCK))
    request = SimpleNamespace(
        request_id="C-cached",
        status=RequestStatus.WAITING,
        cache_salt=None,
        lora_request=None,
        all_token_ids=tokens,
        block_hashes=[],
        prompt_token_ids=tokens,
        num_prompt_tokens=len(tokens),
    )
    harness.connector.get_num_new_matched_tokens(
        request, num_computed_tokens=3 * TOKENS_PER_BLOCK + 4
    )
    tracker = harness.connector.request_trackers["C-cached"]
    tracker.allocated_block_ids = {0: [1, 2, 3, 4]}
    connector_metadata = LMCacheMPConnectorMetadata()

    harness.connector._process_cached_requests(
        SimpleNamespace(
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["C-cached"],
                new_block_ids=[(step_blocks,)],
                num_computed_tokens=[3 * TOKENS_PER_BLOCK + 4],
                **resume_fields,
            ),
            num_scheduled_tokens={"C-cached": 4},
        ),
        connector_metadata,  # type: ignore[arg-type]
    )

    assert tracker.allocated_block_ids[0] == expected_blocks
    assert harness.manager.candidates == []
    assert connector_metadata.requests == []


def test_keepalive_follows_the_managers_inflight_stores() -> None:
    """vLLM keeps stepping while a submitted store still pins GPU blocks: its receipt
    arrives from the worker without any further scheduling.
    """
    harness = _make_connector()

    assert harness.connector.has_pending_push_work() is False

    harness.manager.inflight_store_work = True

    assert harness.connector.has_pending_push_work() is True


def test_eager_mode_needs_no_keepalive() -> None:
    """Without lazy offload the connector uses vLLM's normal delayed-free path, so it
    must never hold the engine awake.
    """
    harness = _make_connector()
    harness.manager.inflight_store_work = True
    harness.connector.lazy_offload = False

    assert harness.connector.has_pending_push_work() is False


def test_worker_role_needs_no_keepalive() -> None:
    """The keepalive is a scheduler-side decision; the worker half has no manager to
    ask.
    """
    harness = _make_connector()
    harness.manager.inflight_store_work = True
    harness.connector._role = KVConnectorRole.WORKER

    assert harness.connector.has_pending_push_work() is False


def test_bind_gpu_block_pool_forwards_to_the_manager() -> None:
    """The manager builds its policy at pool-bind time; the connector must forward the
    scheduler's bind call.
    """
    harness = _make_connector()
    harness.connector._role = KVConnectorRole.SCHEDULER
    pool = object()

    harness.connector.bind_gpu_block_pool(pool)  # type: ignore[arg-type]

    assert harness.manager.bound_pools == [pool]


def test_shutdown_delegates_final_log_before_adapter_shutdown() -> None:
    """The ledger is written before the adapter goes away: the counters are the only
    record of what lazy offload dropped, and logging them after the adapter is torn down
    would lose them on a clean shutdown.
    """
    harness = _make_connector()

    harness.connector.shutdown()

    assert harness.manager.call_log == [
        "manager.log_final_stats",
        "adapter.shutdown",
    ]


def _constructed_harness(
    monkeypatch: pytest.MonkeyPatch, lazy_offload: bool
) -> _Harness:
    """Build a scheduler connector through ``__init__`` on a vLLM that hashes
    a block one token late, then record its lazy store candidates."""
    manager = _RecordingManager()
    adapter = _FakeSchedulerAdapter(manager.call_log)
    monkeypatch.setattr(
        mp_connector_module, "LMCacheMPSchedulerAdapter", lambda **kwargs: adapter
    )
    vllm_config = _make_vllm_config(
        lazy_offload=lazy_offload, enable_prefix_caching=True
    )
    vllm_config.num_hash_lookahead_tokens = 1
    connector = LMCacheMPConnector(
        vllm_config,  # type: ignore[arg-type]
        KVConnectorRole.SCHEDULER,
    )
    connector._lazy_offload_manager = manager  # type: ignore[assignment]
    return _Harness(connector, manager, adapter)


def _arrive(
    harness: _Harness, request_id: str, tokens: list[int], num_computed_tokens: int
) -> None:
    """Look a waiting request up and give it blocks for every token."""
    request = SimpleNamespace(
        request_id=request_id,
        status=RequestStatus.WAITING,
        cache_salt=None,
        lora_request=None,
        all_token_ids=tokens,
        block_hashes=[],
        prompt_token_ids=list(tokens),
        num_prompt_tokens=len(tokens),
    )
    harness.connector.get_num_new_matched_tokens(
        request,  # type: ignore[arg-type]
        num_computed_tokens=num_computed_tokens,
    )
    tracker = harness.connector.request_trackers[request_id]
    tracker.allocated_block_ids = {
        0: list(range(1, len(tokens) // TOKENS_PER_BLOCK + 2))
    }


def _stored_ranges(
    harness: _Harness, metadata: LMCacheMPConnectorMetadata
) -> list[tuple[int, int]]:
    """Token ranges offered to the lazy manager, or stored at once if eager."""
    stores = (
        harness.manager.candidates
        if harness.connector.lazy_offload
        else metadata.requests
    )
    return [(store.op.start, store.op.end) for store in stores]
