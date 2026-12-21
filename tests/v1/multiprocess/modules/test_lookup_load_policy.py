# SPDX-License-Identifier: Apache-2.0
"""LookupModule consults its KV load policy before prefetching.

The storage manager is mocked; a declined lookup must report a miss without
submitting a prefetch, so nothing is fetched from L2 and nothing is locked.
"""

# Standard
from typing import Any
from unittest.mock import MagicMock
import time

# Third Party
import pytest

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    PrefetchHandle,
    PrefetchResult,
)
from lmcache.v1.distributed.prefetch_spec import DeferredL2PrefetchTaskSpec
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.multiprocess.config import (
    CoordinatorConfig,
    MPServerConfig,
    RuntimePluginConfig,
)
from lmcache.v1.multiprocess.engine_module import ModuleBuildContext
from lmcache.v1.multiprocess.kv_load_policy import KVLoadContext, KVLoadPolicy
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.streaming import FSStreamingReader

CHUNK_SIZE = 256
CHUNK_HASHES = [b"h0", b"h1", b"h2"]


class _RecordingPolicy(KVLoadPolicy):
    """Returns a fixed answer and records every context it is asked about."""

    def __init__(self, answer: bool) -> None:
        super().__init__({})
        self.answer = answer
        self.contexts: list[KVLoadContext] = []

    def should_load(self, ctx: KVLoadContext) -> bool:
        self.contexts.append(ctx)
        return self.answer


class _ConfiguredPolicy(KVLoadPolicy):
    def should_load(self, ctx: KVLoadContext) -> bool:
        return bool(self.configs["test.should_load"])


def _ctx() -> MagicMock:
    ctx = MagicMock()
    ctx.default_chunk_size = CHUNK_SIZE
    ctx.event_bus.has_subscribers.return_value = False
    registration = ctx.layout_desc_registry.get_registration.return_value
    registration.attn_desc = AttnWindowDesc(num_chunks_in_sw=[-1], world_size=1)
    registration.shard_replication_desc = DEFAULT_SHARD_REPLICATION_DESC
    registration.group_layout_descs = {0: MagicMock()}
    token_hasher = MagicMock(chunk_size=CHUNK_SIZE)
    token_hasher.compute_packed_chunk_hashes.return_value = CHUNK_HASHES
    registration.token_hasher = token_hasher
    ctx.layout_desc_registry.get_token_hasher.return_value = token_hasher
    ctx.layout_desc_registry.require_registration.return_value = registration
    session = ctx.session_manager.get_or_create.return_value
    session.lookup_layout = registration
    ctx.session_manager.get.return_value = session
    ctx.storage_manager.submit_prefetch_task.return_value = PrefetchHandle(
        prefetch_request_id=0,
        external_request_id="req-1",
        total_requested_keys=len(CHUNK_HASHES),
        submit_time=time.monotonic(),
    )
    ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[], l1_hit_cells=[], l2_hit_cells=[]
    )
    return ctx


def _key(
    request_configs: dict[str, Any] | None, start_chunks: int = 0
) -> IPCCacheServerKey:
    return IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_ids=range(len(CHUNK_HASHES) * CHUNK_SIZE),
        start=start_chunks * CHUNK_SIZE,
        end=len(CHUNK_HASHES) * CHUNK_SIZE,
        request_id="req-1",
        request_configs=request_configs,
    )


def _end_metadata(ctx: MagicMock) -> dict:
    for call in ctx.event_bus.publish.call_args_list:
        event = call.args[0]
        if event.event_type is EventType.MP_LOOKUP_PREFETCH_END:
            return event.metadata
    raise AssertionError("no MP_LOOKUP_PREFETCH_END event was published")


def test_declined_lookup_reports_miss_without_prefetch() -> None:
    """A recompute decision skips the prefetch and reports zero hit chunks."""
    ctx = _ctx()
    policy = _RecordingPolicy(answer=False)
    module = LookupModule(ctx, policy)

    module.lookup(_key({"lmcache.hint.engine_computed_tokens": 300}), tp_size=1)

    ctx.storage_manager.submit_prefetch_task.assert_not_called()
    assert module.query_prefetch_status("req-1").restorable_hit_tokens == 0
    metadata = _end_metadata(ctx)
    assert metadata["early_exit_reason"] == "load_policy_recompute"
    # Declined tokens still count as requested, so hit rate shows them unserved.
    assert metadata["requested_tokens"] == len(CHUNK_HASHES) * CHUNK_SIZE
    assert metadata["hit_tokens"] == 0


def test_declined_lookup_keeps_engine_covered_prefix_out_of_requested() -> None:
    """A declined lookup with ``start > 0`` counts only the looked-up range as
    requested and the skipped prefix as ``apc_covered_tokens``, while the hit
    the engine sees is still a plain miss."""
    ctx = _ctx()
    module = LookupModule(ctx, _RecordingPolicy(answer=False))

    module.lookup(_key(None, start_chunks=1), tp_size=1)

    assert module.query_prefetch_status("req-1").restorable_hit_tokens == 0
    metadata = _end_metadata(ctx)
    assert metadata["early_exit_reason"] == "load_policy_recompute"
    assert metadata["requested_tokens"] == (len(CHUNK_HASHES) - 1) * CHUNK_SIZE
    assert metadata["apc_covered_tokens"] == CHUNK_SIZE
    assert metadata["hit_tokens"] == 0


def test_declined_lookup_reports_request_level_fields_from_hint() -> None:
    """A declined lookup still reports the whole prompt and the engine's own
    hit, so the request-level hit rate counts the engine's share even though
    LMCache served nothing."""
    ctx = _ctx()
    module = LookupModule(ctx, _RecordingPolicy(answer=False))
    engine_hit = CHUNK_SIZE + 40

    module.lookup(
        _key({"lmcache.hint.engine_computed_tokens": engine_hit}, start_chunks=1),
        tp_size=1,
    )

    assert module.query_prefetch_status("req-1").restorable_hit_tokens == 0
    metadata = _end_metadata(ctx)
    assert metadata["prompt_tokens"] == len(CHUNK_HASHES) * CHUNK_SIZE
    assert metadata["engine_hit_tokens"] == engine_hit
    assert metadata["request_hit_tokens"] == engine_hit
    assert metadata["hit_tokens"] == 0


def test_policy_sees_lookup_and_request_configs() -> None:
    """The policy receives the lookup length and the request configs as sent,
    engine hints included."""
    ctx = _ctx()
    policy = _RecordingPolicy(answer=True)
    module = LookupModule(ctx, policy)
    configs = {"lmcache.hint.engine_computed_tokens": 300, "lmcache.skip_save": True}

    module.lookup(_key(configs), tp_size=1)

    ctx.storage_manager.submit_prefetch_task.assert_called_once()
    assert policy.contexts == [
        KVLoadContext(
            request_id="req-1",
            model_name="m",
            chunk_size=CHUNK_SIZE,
            num_lookup_tokens=len(CHUNK_HASHES) * CHUNK_SIZE,
            request_configs=configs,
        )
    ]


@pytest.mark.parametrize("should_load", [False, True])
def test_factory_uses_configured_load_policy(should_load: bool) -> None:
    """Module construction preserves both the policy path and its extra config."""
    ctx = _ctx()
    config = MPServerConfig(
        kv_load_policy=f"{__name__}:_ConfiguredPolicy",
        runtime_plugin_config=RuntimePluginConfig(
            extra_config={"test.should_load": should_load}
        ),
    )
    module = LookupModule.create(ModuleBuildContext(ctx, config, CoordinatorConfig()))
    assert isinstance(module, LookupModule)

    module.lookup(_key(None), tp_size=1)

    assert ctx.storage_manager.submit_prefetch_task.called is should_load


@pytest.mark.parametrize(
    "request_configs, prefetched",
    [
        (None, True),
        ({"lmcache.skip_load": False}, True),
        ({"lmcache.skip_load": True}, False),
    ],
)
def test_default_policy_honors_skip_load(
    request_configs: dict[str, Any] | None, prefetched: bool
) -> None:
    """Without an explicit policy, only lmcache.skip_load declines a lookup."""
    ctx = _ctx()
    module = LookupModule(ctx)

    module.lookup(_key(request_configs), tp_size=1)

    assert ctx.storage_manager.submit_prefetch_task.called is prefetched


@pytest.mark.parametrize("disk_hits", [2, 3])
def test_lookup_streams_contiguous_fs_prefix(disk_hits):
    ctx = _ctx()
    ctx.chunk_size = 2 * CHUNK_SIZE
    reader = MagicMock(spec=FSStreamingReader)
    reader.adapter = object()
    reader.can_fit.return_value = True
    ctx.streaming_reader = reader
    ctx.storage_manager.l2_adapters.return_value = [(object(), reader.adapter)]
    hits = Bitmap(len(CHUNK_HASHES))
    for i in range(disk_hits):
        hits.set(i)
    ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[hits], l1_hit_cells=[Bitmap(len(CHUNK_HASHES))], l2_hit_cells=[hits]
    )
    module = LookupModule(ctx)
    module.lookup(_key(None), tp_size=1)
    spec = ctx.storage_manager.submit_prefetch_task.call_args.args[0]
    assert isinstance(spec, DeferredL2PrefetchTaskSpec)
    assert (
        module.query_prefetch_status("req-1").restorable_hit_tokens
        == disk_hits * CHUNK_SIZE
    )
    ctx.session_manager.get_or_create.return_value.add_streaming_range.assert_called_once_with(
        0, disk_hits * CHUNK_SIZE, {}
    )


def test_streaming_lookup_miss_reports_zero_for_recompute() -> None:
    ctx = _ctx()
    reader = MagicMock(spec=FSStreamingReader)
    reader.adapter = object()
    reader.can_fit.return_value = True
    ctx.streaming_reader = reader
    ctx.storage_manager.l2_adapters.return_value = [(object(), reader.adapter)]
    empty = Bitmap(len(CHUNK_HASHES))
    ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[empty], l1_hit_cells=[empty], l2_hit_cells=[empty]
    )
    module = LookupModule(ctx)
    module.lookup(_key(None), tp_size=1)
    assert module.query_prefetch_status("req-1").restorable_hit_tokens == 0
    ctx.session_manager.get_or_create.return_value.add_streaming_range.assert_not_called()


def test_multiple_l2_adapters_use_normal_prefetch() -> None:
    ctx = _ctx()
    reader = MagicMock(spec=FSStreamingReader)
    reader.adapter = object()
    reader.can_fit.return_value = True
    ctx.streaming_reader = reader
    ctx.storage_manager.l2_adapters.return_value = [
        (object(), reader.adapter),
        (object(), object()),
    ]

    LookupModule(ctx).lookup(_key(None), tp_size=1)

    ctx.storage_manager.submit_prefetch_task.assert_called_once()
    assert not isinstance(
        ctx.storage_manager.submit_prefetch_task.call_args.args[0],
        DeferredL2PrefetchTaskSpec,
    )


def test_free_mixed_lookup_only_releases_locked_l1_after_engine_prefix(monkeypatch):
    # First Party
    from lmcache.v1.distributed.api import ipc_key_to_object_keys
    from lmcache.v1.multiprocess.modules import lookup as lookup_module
    from lmcache.v1.multiprocess.session import Session

    ctx = _ctx()
    token_hasher = ctx.layout_desc_registry.get_token_hasher.return_value
    token_hasher.compute_packed_chunk_hashes.side_effect = (
        lambda _tokens, start=0, end=None: CHUNK_HASHES[
            start // CHUNK_SIZE : (end // CHUNK_SIZE if end is not None else None)
        ]
    )
    session = Session("req-1", token_hasher)
    ctx.session_manager.get_or_create.return_value = session
    ctx.session_manager.get.return_value = session
    original = _key(None, start_chunks=1)
    session.begin_lookup(original)
    l1_key = ipc_key_to_object_keys(
        original, [CHUNK_HASHES[1]], [0], DEFAULT_SHARD_REPLICATION_DESC
    )[0][0]
    owners = {l1_key: 7}
    session.add_streaming_range(CHUNK_SIZE, 2 * CHUNK_SIZE, owners)
    session.record_prefetch_result(2, (0,), owners)
    finish = MagicMock()
    monkeypatch.setattr(lookup_module, "finish_lookup_read", finish)
    release = _key(None)
    release = lookup_module.replace(release, end=2 * CHUNK_SIZE)

    LookupModule(ctx).free_lookup_locks(release, tp_size=1)

    finish.assert_called_once_with(
        ctx, release, [l1_key], owners, DEFAULT_SHARD_REPLICATION_DESC
    )


def test_free_past_streamed_hit_does_not_release_fs_keys(monkeypatch):
    """An oversized free range must not release an FS-only chunk as L1."""
    # First Party
    from lmcache.v1.multiprocess.modules import lookup as lookup_module
    from lmcache.v1.multiprocess.session import Session

    ctx = _ctx()
    ctx.chunk_size = len(CHUNK_HASHES) * CHUNK_SIZE
    token_hasher = ctx.layout_desc_registry.get_token_hasher.return_value
    token_hasher.compute_packed_chunk_hashes.side_effect = (
        lambda _tokens, start=0, end=None: CHUNK_HASHES[
            start // CHUNK_SIZE : (end // CHUNK_SIZE if end is not None else None)
        ]
    )
    session = Session("req-1", token_hasher)
    ctx.session_manager.get_or_create.return_value = session
    ctx.session_manager.get.return_value = session
    original = _key(None, start_chunks=1)
    session.begin_lookup(original)
    session.add_streaming_range(CHUNK_SIZE, 2 * CHUNK_SIZE, {})
    session.record_prefetch_result(2, (0,), {})
    finish = MagicMock()
    monkeypatch.setattr(lookup_module, "finish_lookup_read", finish)

    LookupModule(ctx).free_lookup_locks(original, tp_size=1)

    finish.assert_not_called()
