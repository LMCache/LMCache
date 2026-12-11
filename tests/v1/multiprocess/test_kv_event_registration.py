# SPDX-License-Identifier: Apache-2.0
"""Registration contracts through the real module and request transports."""

# Standard
from collections.abc import Iterator
from typing import Any, Literal, cast
from unittest.mock import MagicMock

# Third Party
import msgspec
import pytest
import torch

# First Party
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.common.api import MemoryLayoutDesc
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import (
    ENGINE_ID_CONFIG,
    EngineType,
    IPCCacheServerKey,
    KVEventProfile,
)
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.transport.grpc_impl.aio_server import (
    GrpcAioMultiprocessServer,
)
from lmcache.v1.multiprocess.transport.server_factory import create_request_server
from lmcache.v1.transport.errors import InvalidRequestError, MPRequestError
from lmcache.v1.transport.grpc.method_registry import (
    get_method_codec_registry,
)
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


def test_engine_registration_routes_lookup_prefetch_over_grpc(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker's registration selects the buffers planned for its scheduler."""
    module, _ = registration
    context = cast(MagicMock, module.context)
    monkeypatch.setattr(
        transfer,
        "get_layout_desc",
        lambda cache, chunk_size, object_group_id: MemoryLayoutDesc(
            [torch.Size([chunk_size])], [torch.bfloat16]
        ),
    )
    context.event_bus.has_subscribers.return_value = False
    context.session_manager.destroy_listeners = []
    lookup = LookupModule(context)
    server = create_request_server(
        [module, lookup],
        MPServerConfig(
            transport="grpc", host="127.0.0.1", port=0, grpc_server_mode="aio"
        ),
    )
    assert isinstance(server, GrpcAioMultiprocessServer)
    server.start()
    client = RequestClientFactory.create(f"grpc://127.0.0.1:{server.bound_port}")

    def lookup_from(engine_id: str | None, request_id: str) -> None:
        configs = {ENGINE_ID_CONFIG: engine_id} if engine_id is not None else None
        key = IPCCacheServerKey.from_token_ids(
            "model",
            2,
            None,
            list(range(512)),
            end=512,
            request_id=request_id,
            request_configs=configs,
        )
        client.lookup(key, 2).result(timeout=5)

    submitted = context.storage_manager.submit_prefetch_task
    try:
        for instance, engine_id, chunk_size in (
            (1, None, 128),
            (2, "a", 256),
            (3, "b", 512),
        ):
            assert (
                client.register_kv_cache(
                    *_payload(instance, None, chunk_size, engine_id)
                ).result(timeout=5)
                is None
            )
            lookup_from(engine_id, f"lookup-{instance}")
            group = submitted.call_args.args[0].key_groups[0]
            assert group.layout_desc.shapes == [torch.Size([chunk_size])]
            assert len(group.keys) == 512 // chunk_size
            assert all(ENGINE_ID_CONFIG not in key.identity.tags for key in group.keys)

        client.unregister_kv_cache(2).result(timeout=5)
        submitted.reset_mock()
        lookup_from("a", "unregistered-a")
        submitted.assert_not_called()
        lookup_from("b", "still-registered-b")
        assert submitted.call_args.args[0].key_groups[0].layout_desc.shapes == [
            torch.Size([512])
        ]
    finally:
        client.close()
        server.close()
        lookup.close()
