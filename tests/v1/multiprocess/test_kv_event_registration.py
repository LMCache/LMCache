# SPDX-License-Identifier: Apache-2.0
"""Registration contracts through the real module and request transports."""

# Standard
from collections.abc import Iterator
from dataclasses import replace
from typing import Any, Literal, cast
from unittest.mock import MagicMock

# Third Party
import msgspec
import pytest
import zmq

# First Party
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.client.transport.zmq_impl.mq_client import MessageQueueClient
from lmcache.v1.common.api import MemoryLayoutDesc
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import (
    EngineType,
    EventBinding,
    IPCCacheServerKey,
    KVEventProfile,
)
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.common.kv_layer_groups import ObjectGroupInfo
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    ObjectKey,
    ShardReplicationDesc,
    ipc_key_to_object_keys,
)
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventBus, EventBusConfig
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.engine_context import (
    LayoutDescRegistry,
    MPCacheServerContext,
)
from lmcache.v1.multiprocess.kv_event_store import StoreBindingRegistration
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.modules.kv_events import KVEventModule
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.session import SessionManager
from lmcache.v1.multiprocess.transport.server_factory import create_request_server
from lmcache.v1.transport.errors import InvalidRequestError, MPRequestError
from lmcache.v1.transport.futures import MessagingFuture, MessagingStream
from lmcache.v1.transport.grpc.method_registry import (
    get_method_codec_registry,
)
from lmcache.v1.transport.zmq.codec import msgspec_encode
from lmcache.v1.transport.zmq.wire import (
    ZMQ_ERROR_OPERATION,
    decode_error_response,
    decode_operation,
    encode_operation,
)
from tests.v1.multiprocess.test_worker_liveness import (
    _event_key,
    _event_module,
    _publish_kv,
)
from tests.v1.multiprocess.transport_test_utils import requires_pygrpc_native
import lmcache.v1.transport.grpc._proto_gen.lmcache_driven_service_pb2 as transfer_pb2

PROFILE = KVEventProfile("engine:sha256:bytes:v1", 16)
GROUP = EngineGroupInfo(0, (0,), tokens_per_block=16)


class RejectingModule:
    """Exercise typed rejection on a serialized operation other than registration."""

    @request_handler(HandlerType.SERIALIZED)
    def clear(self, force: bool = False) -> None:
        """Refuse the request without changing any state."""
        raise InvalidRequestError("clear rejected without changing state")


def _payload(
    instance: int = 1,
    profile: KVEventProfile | None = PROFILE,
    chunk_size: int | None = None,
) -> tuple[Any, ...]:
    return (
        instance,
        [],
        "model",
        2,
        EngineType.VLLM,
        {},
        [GROUP],
        profile,
        chunk_size,
    )


@pytest.fixture
def registration(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]]]:
    """Stub device boundaries; retain actual registration/layout state."""
    context = MagicMock()
    context.chunk_size = 256
    context.hash_algorithm_name = "blake3"
    context.layout_desc_registry = LayoutDescRegistry()
    created: list[MagicMock] = []

    def create_context(*args: Any, **kwargs: Any) -> MagicMock:
        cache = MagicMock(num_layers=1)
        cache.kv_layer_groups_manager.num_object_groups = 1
        cache.kv_layer_groups_manager.get_attn_desc.return_value = AttnWindowDesc([-1])
        created.append(cache)
        return cache

    monkeypatch.setattr(transfer, "DeviceHostFuncDispatcher", MagicMock())
    monkeypatch.setattr(transfer, "create_cache_context", create_context)
    monkeypatch.setattr(transfer, "get_event_ipc_backend", MagicMock())
    monkeypatch.setattr(
        transfer, "get_layout_desc", lambda *a, **kw: MemoryLayoutDesc([], [])
    )
    monkeypatch.setattr(transfer, "torch_dev", MagicMock())
    module = transfer.LMCacheDrivenTransferModule(context)
    try:
        yield module, created
    finally:
        module.close()


def _stub_store_device(
    ctx: MagicMock, cache: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> MagicMock:
    """Capture device callbacks while exercising real session hashing and admission."""
    ctx.session_manager = SessionManager(
        ctx.layout_desc_registry.get_token_hasher("model", 2), cleanup_interval=None
    )
    ctx.resolve_obj_keys.side_effect = lambda k, g: (
        MPCacheServerContext.resolve_obj_keys(ctx, k, g)
    )
    ctx.storage_manager.reserve_write.return_value = {}
    ctx.event_bus.has_subscribers.return_value = False
    cache.calculate_num_blocks.side_effect = (
        lambda size, group: size // GROUP.tokens_per_block
    )
    cache.kv_layer_groups_manager.num_kernel_groups = 1
    cache.kv_layer_groups_manager.object_groups = [
        ObjectGroupInfo(kernel_group_indices=[0])
    ]
    monkeypatch.setattr(transfer, "downsample_and_stage_block_ids", lambda _, ids: ids)
    submit = MagicMock()
    monkeypatch.setattr(transfer, "submit_callback_to_stream", submit)
    return submit


def _enable_store_events(
    module: transfer.LMCacheDrivenTransferModule, bus: EventBus
) -> KVEventModule:
    """Share the engine context between admission and the stubbed copy path."""
    ctx = cast(MagicMock, module.context)
    ctx.event_bus = MagicMock(wraps=bus)
    ctx.event_bus.enabled = bus.enabled
    ctx.event_bus.publish_on_stream = MagicMock()
    events = KVEventModule(ctx)
    module.prepare_store_events = events.prepare_store
    module.retire_store_bindings = events.retire_store_bindings
    return events


def test_partial_copy_keeps_binding_until_abort_despite_duplicate_store(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A no-op retry cannot rebind a failed transfer's still-reserved chunks."""
    module, caches = registration
    module.register_kv_cache(*_payload())
    bus = EventBus()
    events = _enable_store_events(module, bus)
    ctx = cast(MagicMock, module.context)
    cache = caches[0]
    submit = _stub_store_device(ctx, cache, monkeypatch)

    key = IPCCacheServerKey.from_token_ids(
        "model", 2, 1, range(512), start=0, end=512, request_id="first"
    )
    bindings = (
        EventBinding(PROFILE, tuple(range(16)), None),
        EventBinding(PROFILE, tuple(range(16, 32)), 15),
    )
    key = replace(key, event_bindings=bindings)
    hasher = ctx.layout_desc_registry.get_token_hasher("model", 2)
    objects = ipc_key_to_object_keys(
        key,
        hasher.compute_packed_chunk_hashes(key.token_bytes),
        [0],
        DEFAULT_SHARD_REPLICATION_DESC,
    )[0]
    reserved = {obj: MagicMock() for obj in objects}
    for memory in reserved.values():
        memory.get_l1_manager.return_value = 3
        memory.get_size.return_value = 4096
    ctx.storage_manager.reserve_write.side_effect = [reserved, {}, {}]
    cache.transfer_object_group.side_effect = [RuntimeError("partial copy"), None, None]
    blocks = [list(range(1, 33))]
    assert not module.store(key, 1, blocks, b"producer")[1]
    assert module.store(replace(key, request_id="duplicate"), 1, blocks, b"producer")[1]
    bus.stop()
    conflicting = replace(
        key,
        request_id="different",
        event_bindings=(
            bindings[0],
            replace(bindings[1], block_hashes=tuple(range(32, 48))),
        ),
    )
    last_seen = module.context_entries_snapshot()[1].last_seen
    with pytest.raises(InvalidRequestError, match="conflict"):
        module.store(conflicting, 1, blocks, b"producer")
    assert module.context_entries_snapshot()[1].last_seen == last_seen
    assert ctx.session_manager.get("different") is None
    ctx.resolve_obj_keys.assert_not_called()
    assert ctx.storage_manager.reserve_write.call_count == 2
    ctx.storage_manager.abort_write.assert_not_called()

    handlers = {
        call.args[0]: call.args[1]
        for call in cast(
            MagicMock, transfer.DeviceHostFuncDispatcher
        ).return_value.register.call_args_list
    }
    for call in submit.call_args_list:
        _, kind, payload = call.args
        handlers[kind](payload)
    bus.stop()
    ctx.storage_manager.abort_write.assert_called_once_with(
        objects, dict.fromkeys(objects, 3)
    )
    assert all(events.get_store_binding(obj) is None for obj in objects)
    assert module.store(conflicting, 1, blocks, b"producer")[1]


@pytest.mark.parametrize("finish_raises", [False, True])
def test_store_completion_releases_after_l1_settlement(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    monkeypatch: pytest.MonkeyPatch,
    finish_raises: bool,
) -> None:
    """The same completion settles L1 before publishing release, including on error."""
    module, caches = registration
    module.register_kv_cache(*_payload())
    bus = EventBus()
    events = _enable_store_events(module, bus)
    ctx = cast(MagicMock, module.context)
    submit = _stub_store_device(ctx, caches[0], monkeypatch)
    key = IPCCacheServerKey.from_token_ids("model", 2, 1, range(256), 0, 256, "finish")
    binding = EventBinding(PROFILE, tuple(range(16)), None)
    bound = replace(key, event_bindings=(binding,))
    hasher = ctx.layout_desc_registry.get_token_hasher("model", 2)
    obj = ipc_key_to_object_keys(
        key,
        hasher.compute_packed_chunk_hashes(key.token_bytes),
        [0],
        DEFAULT_SHARD_REPLICATION_DESC,
    )[0][0]
    memory = MagicMock()
    memory.get_l1_manager.return_value = 3
    memory.get_size.return_value = 4096
    ctx.storage_manager.reserve_write.return_value = {obj: memory}
    blocks = [list(range(1, 17))]

    def finish(keys: list[ObjectKey], l1_owners: dict[ObjectKey, int]) -> None:
        assert keys == [obj] and l1_owners == {obj: 3}
        assert events.get_store_binding(obj) == (binding, key.token_bytes)
        if finish_raises:
            raise RuntimeError("L1 settlement failed")
        bus.publish(
            Event(EventType.L1_WRITE_FINISHED, metadata={"keys": keys, "l1_tag": "cpu"})
        )

    ctx.storage_manager.finish_write.side_effect = finish
    assert module.store(bound, 1, blocks, b"producer")[1]
    (completion,) = [
        call
        for call in submit.call_args_list
        if call.args[1] != "release_imported_event"
    ]
    dispatcher = cast(MagicMock, transfer.DeviceHostFuncDispatcher).return_value
    (handler,) = [
        call.args[1]
        for call in dispatcher.register.call_args_list
        if call.args[0] == completion.args[1]
    ]
    ctx.storage_manager.finish_write.assert_not_called()
    if finish_raises:
        with pytest.raises(RuntimeError, match="L1 settlement failed"):
            handler(completion.args[2])
    else:
        handler(completion.args[2])
    bus.stop()
    if not finish_raises:
        assert events.get_store_binding(obj) == (binding, key.token_bytes)
        _publish_kv(bus, EventType.L1_KEYS_EVICTED, keys=[obj], l1_tag="cpu")
    assert events.get_store_binding(obj) is None


@pytest.mark.parametrize("end", ["unregister", "reap"])
@pytest.mark.parametrize("new_profile", [PROFILE, KVEventProfile("another-engine", 16)])
def test_new_registration_can_rebind_a_warm_prefix(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    end: str,
    new_profile: KVEventProfile,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, _ = registration
    events, bus = _event_module(world_size=2)
    delayed: list[StoreBindingRegistration] = []
    module.retire_store_bindings = (
        delayed.append if end == "reap" else events.retire_store_bindings
    )
    for worker in (1, 2):
        module.register_kv_cache(*_payload(worker))
    old = module.context_entries_snapshot()[1].store_registration
    assert (
        old is not None
        and module.context_entries_snapshot()[2].store_registration is old
    )
    prefix, suffix = (_event_key(i, world_size=2) for i in (1, 2))
    key = IPCCacheServerKey.from_token_ids("model", 2, 0, range(32), 0, 16, "restart")
    bound = replace(key, event_bindings=(EventBinding(PROFILE, (1,), None),))
    assert events.bind_store(bound, [prefix], old, 16, "first")
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=[prefix], l1_tag="l1")
    _publish_kv(bus, EventType.MP_STORE_BINDINGS_RELEASED, transfer_key="first")
    module.unregister_kv_cache(1)
    assert events.get_store_binding(prefix) is not None
    assert events.bind_store(bound, [prefix], old, 16, "late")
    if end == "unregister":
        module.unregister_kv_cache(2)
    else:
        now = module.context_entries_snapshot()[2].last_seen + 10
        monkeypatch.setattr(transfer.time, "monotonic", lambda: now)
        assert module.reap_stale_instances(1, 1) == [2]
    assert events.get_store_binding(prefix) is None
    module.register_kv_cache(*_payload(2, new_profile))
    current = module.context_entries_snapshot()[2].store_registration
    bindings = (
        EventBinding(new_profile, (7,), None),
        EventBinding(new_profile, (8,), 7),
    )
    assert events.bind_store(
        replace(key, end=32, event_bindings=bindings),
        [prefix, suffix],
        current,
        16,
        "new",
    )
    assert not events.bind_store(bound, [prefix], old, 16, "obsolete")
    _publish_kv(bus, EventType.MP_STORE_BINDINGS_RELEASED, transfer_key="late")
    # The reaper can finish its cleanup after new registrations start serving.
    for retired in delayed:
        events.retire_store_bindings(retired)
    assert events.get_store_binding(prefix) == (bindings[0], key.token_bytes[:64])
    assert events.get_store_binding(suffix) == (bindings[1], key.token_bytes[64:])


def test_store_admission_does_not_touch_a_replacement_worker(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, caches = registration
    module.register_kv_cache(*_payload())
    _enable_store_events(module, EventBus())
    ctx = cast(MagicMock, module.context)
    _stub_store_device(ctx, caches[0], monkeypatch)
    layouts = ctx.layout_desc_registry
    resolve = layouts.find_shard_replication_desc
    replacement_seen: list[float] = []

    def replace_worker(model: str, world: int) -> ShardReplicationDesc:
        geometry = resolve(model, world)
        module.unregister_kv_cache(1)
        module.register_kv_cache(*_payload())
        replacement_seen.append(module.context_entries_snapshot()[1].last_seen)
        return geometry

    monkeypatch.setattr(layouts, "find_shard_replication_desc", replace_worker)
    key = IPCCacheServerKey.from_token_ids("model", 2, 1, range(256), 0, 256, "race")
    key = replace(key, event_bindings=(EventBinding(PROFILE, tuple(range(16)), None),))
    assert module.store(key, 1, [list(range(1, 17))], b"producer") == (b"", False)
    assert replacement_seen == [module.context_entries_snapshot()[1].last_seen]
    assert ctx.session_manager.get("race") is None
    ctx.storage_manager.reserve_write.assert_not_called()


@pytest.mark.parametrize("chunk_size", [128, 256])
@pytest.mark.parametrize("overflow", [False, True])
def test_bound_store_hashes_only_new_chunks_and_skips_metadata_during_loss(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    monkeypatch: pytest.MonkeyPatch,
    overflow: bool,
    chunk_size: int,
) -> None:
    module, caches = registration
    ctx = cast(MagicMock, module.context)
    ctx.chunk_size = chunk_size
    module.register_kv_cache(*_payload(chunk_size=chunk_size))
    blocks_per_chunk = chunk_size // PROFILE.block_size
    bus = EventBus(EventBusConfig(max_queue_size=16))
    _enable_store_events(module, bus)
    hasher = ctx.layout_desc_registry.get_token_hasher("model", 2)
    _stub_store_device(ctx, caches[0], monkeypatch)
    hashed = MagicMock(wraps=hasher.hash_packed_chunk)
    monkeypatch.setattr(hasher, "hash_packed_chunk", hashed)
    hash_only = IPCCacheServerKey.from_chunk_hashes(
        "model", 2, 1, [b"h" * 32], 0, chunk_size, "missing-tokens"
    )
    with pytest.raises(InvalidRequestError, match="require packed token ids"):
        module.store(
            replace(
                hash_only,
                event_bindings=(
                    EventBinding(PROFILE, tuple(range(blocks_per_chunk)), None),
                ),
            ),
            1,
            [list(range(1, blocks_per_chunk + 1))],
            b"producer",
        )
    assert ctx.session_manager.get("missing-tokens") is None
    for index in range(64):
        start, end = index * chunk_size, (index + 1) * chunk_size
        key = IPCCacheServerKey.from_token_ids(
            "model", 2, 1, range(end), start, end, "prefill"
        )
        binding = EventBinding(
            PROFILE,
            tuple(range(start // 16, end // 16)),
            start // 16 - 1 if start else None,
        )
        losing_events = overflow and index == 1
        if losing_events:
            for _ in range(17):
                bus.publish(Event(EventType.MP_STORE_START))
        ctx.event_bus.publish.reset_mock()
        assert module.store(
            replace(key, event_bindings=(binding,)),
            1,
            [list(range(1, blocks_per_chunk + 1))],
            b"producer",
        )[1]
        releases = [
            c
            for c in ctx.event_bus.publish.call_args_list
            if c.args[0].event_type == EventType.MP_STORE_BINDINGS_RELEASED
        ]
        assert len(releases) == (0 if losing_events else 1)
        bus.stop()
    assert ctx.storage_manager.reserve_write.call_count == 64
    assert hashed.call_count == 64


def test_disabled_channel_ignores_bindings_on_an_unprofiled_salted_store(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, caches = registration
    module.register_kv_cache(*_payload(profile=None))
    ctx = cast(MagicMock, module.context)
    _stub_store_device(ctx, caches[0], monkeypatch)
    key = IPCCacheServerKey.from_token_ids(
        "model", 2, 1, range(256), 0, 256, "plain", cache_salt="tenant"
    )
    bound = replace(
        key, event_bindings=(EventBinding(PROFILE, tuple(range(16)), None),)
    )
    assert module.prepare_store_events is None
    assert module.store(bound, 1, [list(range(1, 17))], b"producer")[1]
    ctx.storage_manager.reserve_write.assert_called_once()


@pytest.mark.parametrize("profile_id,block_size", [("", 16), ("v1", 0), ("v1", -1)])
def test_profile_rejects_empty_identity_and_nonpositive_blocks(
    profile_id: str, block_size: int
) -> None:
    with pytest.raises(ValueError, match="ID and positive block size"):
        KVEventProfile(profile_id, block_size)


@pytest.mark.parametrize("instance", [1, 2])
@pytest.mark.parametrize("profile", [None, KVEventProfile("different", 16)])
def test_profile_conflict_does_not_mutate_registration(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    instance: int,
    profile: KVEventProfile | None,
) -> None:
    module, created = registration
    module.register_kv_cache(*_payload())
    before = module.context_entries_snapshot()[1].last_seen
    layout = module.context.layout_desc_registry.find("model", 2)
    with pytest.raises(ValueError, match="conflicts with registration"):
        module.register_kv_cache(*_payload(instance, profile))
    assert module.context_entries_snapshot()[1].last_seen == before
    assert len(created) == module.tracked_instance_count() == 1
    assert module.context.layout_desc_registry.find("model", 2) is layout
    created[0].close.assert_not_called()


@pytest.mark.parametrize(
    "groups",
    [
        [],
        [msgspec.structs.replace(GROUP, engine_group_id=1)],
        [msgspec.structs.replace(GROUP, tokens_per_block=32)],
        [msgspec.structs.replace(GROUP, sw_size_tokens=128)],
        [msgspec.structs.replace(GROUP, recurrent_state=True)],
        [msgspec.structs.replace(GROUP, extra_object_group_tag=1)],
    ],
)
def test_unsupported_groups_fail_before_opening_device_context(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    groups: list[EngineGroupInfo],
) -> None:
    module, created = registration
    payload = list(_payload())
    payload[6] = groups
    with pytest.raises(ValueError, match="full-attention engine group"):
        module.register_kv_cache(*payload)
    assert created == [] and module.tracked_instance_count() == 0


def test_profile_lifetime_and_identical_reregistration(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
) -> None:
    module, created = registration
    module.register_kv_cache(*_payload())
    module.register_kv_cache(*_payload())
    module.register_kv_cache(*_payload(2))
    assert len(created) == 2
    assert all(
        e.event_profile == PROFILE for e in module.context_entries_snapshot().values()
    )
    module.unregister_kv_cache(1)
    with pytest.raises(ValueError, match="conflicts"):
        module.register_kv_cache(*_payload(3, None))
    module.unregister_kv_cache(2)
    module.register_kv_cache(*_payload(3, None))
    assert module.context_entries_snapshot()[3].event_profile is None


@pytest.mark.parametrize("world,block", [(0, 16), (2, 3)])
def test_profile_rejects_incompatible_chunk_geometry(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    world: int,
    block: int,
) -> None:
    module, created = registration
    payload = list(_payload(profile=KVEventProfile("geometry", block)))
    payload[3] = world
    with pytest.raises(ValueError, match="positive world size.*divides"):
        module.register_kv_cache(*payload)
    assert created == [] and module.tracked_instance_count() == 0


def test_profile_cannot_upgrade_an_active_unprofiled_registration(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
) -> None:
    module, created = registration
    module.register_kv_cache(*_payload(profile=None))
    with pytest.raises(ValueError, match="conflicts"):
        module.register_kv_cache(*_payload(2))
    assert len(created) == 1


def test_profile_cannot_change_instance_namespace(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
) -> None:
    module, created = registration
    module.register_kv_cache(*_payload())
    payload = list(_payload())
    payload[2] = "other-model"
    with pytest.raises(ValueError, match="instance context mismatch"):
        module.register_kv_cache(*payload)
    assert len(created) == 1


@pytest.mark.parametrize(
    ("transport", "mode"),
    [
        ("zmq", "sync"),
        ("grpc", "sync"),
        ("grpc", "aio"),
        pytest.param("grpc", "native", marks=requires_pygrpc_native),
    ],
)
def test_registration_errors_reach_client_and_leave_server_usable(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    transport: Literal["zmq", "grpc"],
    mode: Literal["sync", "aio", "native"],
) -> None:
    """Invalid registrations fail with a reason, not a timeout, on real sockets."""
    module, created = registration
    config = MPServerConfig(
        transport=transport,
        host="127.0.0.1",
        port=0,
        grpc_server_mode=mode,
        max_cpu_workers=1,
    )
    server: Any = create_request_server([module, cast(Any, RejectingModule())], config)
    url = (
        server.socket.getsockopt_string(zmq.LAST_ENDPOINT)
        if transport == "zmq"
        else f"grpc://127.0.0.1:{server.bound_port}"
    )
    server.start()
    client = RequestClientFactory.create(url, context=zmq.Context.instance())
    try:
        assert client.register_kv_cache(*_payload()).result(timeout=5) == PROFILE
        with pytest.raises(MPRequestError) as error:
            client.register_kv_cache(*_payload(2, KVEventProfile("other", 16))).result(
                timeout=5
            )
        expected_code = (
            "INVALID_ARGUMENT" if transport == "grpc" else "invalid_argument"
        )
        assert error.value.code == expected_code
        assert (
            "KV event profile conflicts with registration 1 "
            "for model 'model', world size 2"
        ) in error.value.details
        with pytest.raises(MPRequestError) as rejected:
            client.clear(False).result(timeout=5)
        assert rejected.value.code == expected_code
        assert "clear rejected without changing state" in rejected.value.details
        if transport == "zmq":
            with zmq.Context.instance().socket(zmq.DEALER) as socket:
                socket.setsockopt(zmq.RCVTIMEO, 5000)
                socket.connect(url)
                # Old seven-field registration must receive an explicit arity error.
                socket.send_multipart(
                    [
                        msgspec.msgpack.encode(7),
                        encode_operation("register_kv_cache"),
                        *[msgspec_encode(v, type(v)) for v in _payload()[:7]],
                    ]
                )
                _, operation, payload = socket.recv_multipart()
                assert decode_operation(operation) == ZMQ_ERROR_OPERATION
                decoded = decode_error_response(payload)
                assert decoded.code == "invalid_argument" and "count" in decoded.message
        assert client.register_kv_cache(*_payload(2)).result(timeout=5) == PROFILE
        assert len(created) == module.tracked_instance_count() == 2
        client.unregister_kv_cache(1).result(timeout=5)
        client.unregister_kv_cache(2).result(timeout=5)
        assert client.register_kv_cache(*_payload(3, None)).result(timeout=5) is None
        if transport == "zmq":
            with zmq.Context.instance().socket(zmq.DEALER) as socket:
                socket.setsockopt(zmq.RCVTIMEO, 5000)
                socket.connect(url)
                prefix = [
                    msgspec.msgpack.encode(8),
                    encode_operation("register_kv_cache"),
                ]
                socket.send_multipart(
                    prefix + [msgspec_encode(v, type(v)) for v in _payload(4, None)]
                )
                assert socket.recv_multipart() == prefix
    finally:
        client.close()
        server.close()


def test_none_profile_preserves_protobuf_request_and_success_bytes() -> None:
    codec = get_method_codec_registry().by_full_name[
        "lmcache.mp.LMCacheDrivenService.RegisterKvCache"
    ]
    old = transfer_pb2.RegisterKvCacheRequest(
        instance_id=1,
        model_name="model",
        world_size=2,
        engine_type="vllm",
    )
    payload: tuple[Any, ...] = (
        1,
        [],
        "model",
        2,
        EngineType.VLLM,
        {},
        [],
        None,
        None,
    )
    request = codec.request_encoder(payload, {})
    assert request.SerializeToString() == old.SerializeToString()
    assert codec.request_decoder(request) == payload
    assert codec.response_encoder(None).SerializeToString() == b""
    assert (
        codec.response_decoder(transfer_pb2.RegisterKvCacheResponse.FromString(b""))
        is None
    )
    assert codec.response_decoder(codec.response_encoder(PROFILE)) == PROFILE
    qstore = get_method_codec_registry().by_full_name[
        "lmcache.mp.QStoreService.RegisterQCache"
    ]
    qstore_payload = (*payload[:7], None)
    assert (
        qstore.request_encoder(qstore_payload, {}).SerializeToString()
        == old.SerializeToString()
    )
    assert (
        qstore.request_decoder(qstore.request_encoder(qstore_payload, {}))
        == qstore_payload
    )
    assert qstore.response_encoder(None).SerializeToString() == b""
    assert qstore.response_decoder(qstore.response_encoder(None)) is None
    native = codec.request_encoder(_payload(), {})
    decoded = codec.request_decoder(native)
    assert decoded[-2] == PROFILE
    assert decoded[-1] is None


def test_zmq_missing_profile_reports_arity_not_union_attribute_error() -> None:
    client = MessageQueueClient(
        "inproc://missing-profile-test", context=zmq.Context.instance()
    )
    try:
        future: MessagingFuture[Any] | MessagingStream[Any] = client.submit_request(
            "register_kv_cache", list(_payload()[:7])
        )
        assert isinstance(future, MessagingFuture)
        with pytest.raises(ValueError, match="Payload count mismatch"):
            future.result(timeout=5)
    finally:
        client.close()
