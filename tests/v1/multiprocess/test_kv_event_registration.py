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

# First Party
from lmcache.v1.client.transport.factory import RequestClientFactory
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
    ipc_key_to_object_keys,
)
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.transport.server_factory import create_request_server
from lmcache.v1.transport.errors import InvalidRequestError, MPRequestError
from lmcache.v1.transport.grpc.method_registry import (
    get_method_codec_registry,
)
from tests.v1.multiprocess.test_worker_liveness import _event_module
from tests.v1.multiprocess.transport_test_utils import requires_pygrpc_native
import lmcache.v1.transport.grpc._proto_gen.cache_server.client.lmcache_driven_service_pb2 as transfer_pb2  # noqa: E501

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
    engine_id: str | None = None,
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
        None,
        engine_id,
    )


@pytest.fixture
def registration(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]]]:
    """Stub device boundaries; retain actual registration/layout state."""
    context = MagicMock()
    context.default_chunk_size = 256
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


def test_partial_copy_keeps_binding_until_abort_despite_duplicate_store(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A no-op retry cannot rebind a failed transfer's still-reserved chunks."""
    module, caches = registration
    module.register_kv_cache(*_payload())
    events, bus = _event_module(world_size=2)
    module.bind_store_events = events.bind_store
    ctx = cast(MagicMock, module.context)
    ctx.event_bus.publish.side_effect = bus.publish
    ctx.event_bus.has_subscribers.return_value = False
    cache = caches[0]
    cache.calculate_num_blocks.return_value = 16
    cache.kv_layer_groups_manager.num_kernel_groups = 1
    cache.kv_layer_groups_manager.object_groups = [
        ObjectGroupInfo(kernel_group_indices=[0])
    ]
    monkeypatch.setattr(transfer, "downsample_and_stage_block_ids", lambda _, ids: ids)
    submit = MagicMock()
    monkeypatch.setattr(transfer, "submit_callback_to_stream", submit)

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
    ctx.resolve_obj_keys.return_value = [objects]
    reserved = {obj: MagicMock() for obj in objects}
    for memory in reserved.values():
        memory.get_size.return_value = 4096
    owners = dict.fromkeys(objects, 3)
    ctx.storage_manager.reserve_write.side_effect = [
        (reserved, owners),
        ({}, {}),
        ({}, {}),
    ]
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
    assert ctx.resolve_obj_keys.call_count == 2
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
    ctx.storage_manager.abort_write.assert_called_once_with(objects, owners)
    assert all(events.get_store_binding(obj) is None for obj in objects)
    assert module.store(conflicting, 1, blocks, b"producer")[1]


@pytest.mark.parametrize(
    "change",
    [{"model_name": "other"}, {"world_size": 4}, {"worker_id": None}],
    ids=["model", "world-size", "no-worker"],
)
def test_bound_store_for_another_registration_rejects_before_reserving(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    change: dict[str, Any],
) -> None:
    module, _ = registration
    module.register_kv_cache(*_payload())
    events, _ = _event_module(world_size=2)
    module.bind_store_events = events.bind_store
    key = IPCCacheServerKey.from_token_ids(
        "model", 2, 1, range(256), start=0, end=256, request_id="other"
    )
    key = replace(
        key,
        event_bindings=(EventBinding(PROFILE, tuple(range(16)), None),),
        **change,
    )
    last_seen = module.context_entries_snapshot()[1].last_seen
    with pytest.raises(InvalidRequestError, match="does not match registration"):
        module.store(key, 1, [list(range(16))], b"producer")
    assert module.context_entries_snapshot()[1].last_seen == last_seen
    cast(MagicMock, module.context).storage_manager.reserve_write.assert_not_called()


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


def test_worker_engine_layouts_and_legacy_registration(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engine-scoped layouts, and a bound STORE that reads its own engine's."""
    module, caches = registration
    registry = module.context.layout_desc_registry
    module.register_kv_cache(*_payload(1, PROFILE, 256, "a"))
    assert registry.get_chunk_size("model", 2) == 256
    module.register_kv_cache(*_payload(2, PROFILE, 512, "b"))
    assert registry.find("model", 2) is None
    module.register_kv_cache(*_payload(3, PROFILE, 128))
    assert registry.get_chunk_size("model", 2, "a") == 256
    assert registry.get_chunk_size("model", 2, "b") == 512
    assert registry.get_chunk_size("model", 2) == 128
    assert registry.find("model", 2, "unknown") is None

    events, _ = _event_module(world_size=2)
    module.bind_store_events = events.bind_store
    ctx = cast(MagicMock, module.context)
    ctx.event_bus.has_subscribers.return_value = False
    cache = caches[1]
    cache.calculate_num_blocks.return_value = 32
    cache.kv_layer_groups_manager.num_kernel_groups = 1
    cache.kv_layer_groups_manager.object_groups = [
        ObjectGroupInfo(kernel_group_indices=[0])
    ]
    monkeypatch.setattr(transfer, "downsample_and_stage_block_ids", lambda _, ids: ids)
    monkeypatch.setattr(transfer, "submit_callback_to_stream", MagicMock())
    key = IPCCacheServerKey.from_token_ids(
        "model", 2, 1, range(512), start=0, end=512, request_id="engine-b"
    )
    key = replace(key, event_bindings=(EventBinding(PROFILE, tuple(range(32)), None),))
    objects = ipc_key_to_object_keys(
        key,
        registry.get_token_hasher("model", 2, "b").compute_packed_chunk_hashes(
            key.token_bytes
        ),
        [0],
        DEFAULT_SHARD_REPLICATION_DESC,
    )[0]
    ctx.resolve_obj_keys.return_value = [objects]
    reserved = {obj: MagicMock() for obj in objects}
    ctx.storage_manager.reserve_write.return_value = (
        reserved,
        dict.fromkeys(objects, 3),
    )
    assert module.store(key, 2, [list(range(32))], b"producer")[1]
    assert events.get_store_binding(objects[0]) is not None

    module.unregister_kv_cache(1)
    assert registry.find("model", 2, "a") is None
    assert registry.get_chunk_size("model", 2, "b") == 512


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


@pytest.mark.parametrize("replicas,shards", [(1, 1), (2, 2)])
def test_reregistration_rejects_changed_shard_geometry(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    replicas: int,
    shards: int,
) -> None:
    module, created = registration
    payload = list(_payload(profile=None))
    payload[6] = [msgspec.structs.replace(GROUP, tp_replicas=2)]
    module.register_kv_cache(*payload)
    entry = module.context_entries_snapshot()[1]
    before = entry.last_seen
    layout = module.context.layout_desc_registry.find("model", 2)

    payload[6] = [
        msgspec.structs.replace(GROUP, tp_replicas=replicas, dcp_shards=shards)
    ]
    with pytest.raises(InvalidRequestError, match="different shard geometry"):
        module.register_kv_cache(*payload)

    assert module.context_entries_snapshot()[1] is entry
    assert entry.last_seen == before
    assert module.context.layout_desc_registry.find("model", 2) is layout
    assert len(created) == 1
    created[0].close.assert_not_called()


def test_reregistration_accepts_equivalent_default_shard_geometry(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
) -> None:
    module, created = registration
    payload = list(_payload(profile=None))
    payload[6] = []
    module.register_kv_cache(*payload)
    payload[6] = [GROUP]
    module.register_kv_cache(*payload)
    assert len(created) == 1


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
        ("grpc", "sync"),
        ("grpc", "aio"),
        pytest.param("grpc", "native", marks=requires_pygrpc_native),
    ],
)
def test_registration_errors_reach_client_and_leave_server_usable(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    transport: Literal["grpc"],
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
    url = f"{transport}://127.0.0.1:{server.bound_port}"
    server.start()
    client = RequestClientFactory.create(url)
    try:
        assert client.register_kv_cache(*_payload()).result(timeout=5) == PROFILE
        with pytest.raises(MPRequestError) as error:
            client.register_kv_cache(*_payload(2, KVEventProfile("other", 16))).result(
                timeout=5
            )
        assert error.value.code == "INVALID_ARGUMENT"
        assert (
            "KV event profile conflicts with registration 1 "
            "for model 'model', world size 2"
        ) in error.value.details
        with pytest.raises(MPRequestError) as rejected:
            client.clear(False).result(timeout=5)
        assert rejected.value.code == "INVALID_ARGUMENT"
        assert "clear rejected without changing state" in rejected.value.details
        assert client.register_kv_cache(*_payload(2)).result(timeout=5) == PROFILE
        assert len(created) == module.tracked_instance_count() == 2
        client.unregister_kv_cache(1).result(timeout=5)
        client.unregister_kv_cache(2).result(timeout=5)
        assert client.register_kv_cache(*_payload(3, None)).result(timeout=5) is None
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
    qstore_payload = (*payload[:7], None, None)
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
    assert codec.request_decoder(native) == _payload()
