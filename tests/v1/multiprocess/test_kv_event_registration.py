# SPDX-License-Identifier: Apache-2.0
"""Registration contracts through the real module and request transports."""

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, cast
from unittest.mock import MagicMock

# Third Party
import grpc
import msgspec
import pytest

# First Party
from lmcache.v1.common.api import MemoryLayoutDesc
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import EngineType, KVEventProfile
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.transport.server_factory import create_request_server
from lmcache.v1.transport.errors import InvalidRequestError, MPRequestError
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    lmcache_driven_service_pb2 as transfer_pb2,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    management_service_pb2 as management_pb,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    qstore_service_pb2 as qstore_pb,
)
from lmcache.v1.transport.grpc.client import GrpcMultiprocessClient
from lmcache.v1.transport.grpc.messages import (
    engine_group_info_to_proto,
    event_profile_from_proto,
    event_profile_to_proto,
)
from tests.v1.multiprocess.transport_test_utils import (
    in_process_client,
    requires_pygrpc_native,
)

PROFILE = KVEventProfile("engine:sha256:bytes:v1", 16)
GROUP = EngineGroupInfo(0, (0,), tokens_per_block=16)


class RejectingModule:
    """Exercise typed rejection on a serialized operation other than registration."""

    @request_handler(HandlerType.SERIALIZED)
    def clear(
        self, _request: management_pb.ClearRequest
    ) -> management_pb.ClearResponse:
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


def _request(
    instance: int = 1, profile: KVEventProfile | None = PROFILE
) -> transfer_pb2.RegisterKvCacheRequest:
    return transfer_pb2.RegisterKvCacheRequest(
        instance_id=instance,
        model_name="model",
        world_size=2,
        engine_type=EngineType.VLLM.value,
        engine_group_infos=[engine_group_info_to_proto(GROUP)],
        event_profile=None if profile is None else event_profile_to_proto(profile),
    )


def _register(
    client: Any, request: transfer_pb2.RegisterKvCacheRequest
) -> KVEventProfile | None:
    reply = client.register_kv_cache(request).result(timeout=5)
    return event_profile_from_proto(reply.result) if reply.HasField("result") else None


def _unregister(instance: int) -> transfer_pb2.UnregisterKvCacheRequest:
    return transfer_pb2.UnregisterKvCacheRequest(instance_id=instance)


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
    module.register_paged_cache(*_payload())
    before = module.context_entries_snapshot()[1].last_seen
    layout = module.context.layout_desc_registry.find("model", 2)
    with pytest.raises(ValueError, match="conflicts with registration"):
        module.register_paged_cache(*_payload(instance, profile))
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
        module.register_paged_cache(*payload)
    assert created == [] and module.tracked_instance_count() == 0


def test_worker_engine_layouts_and_legacy_registration(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
) -> None:
    module, _ = registration
    registry = module.context.layout_desc_registry
    module.register_paged_cache(*_payload(1, None, 256, "a"))
    assert registry.get_chunk_size("model", 2) == 256
    module.register_paged_cache(*_payload(2, None, 512, "b"))
    assert registry.find("model", 2) is None
    module.register_paged_cache(*_payload(3, None, 128))
    assert registry.get_chunk_size("model", 2, "a") == 256
    assert registry.get_chunk_size("model", 2, "b") == 512
    assert registry.get_chunk_size("model", 2) == 128
    assert registry.find("model", 2, "unknown") is None
    module.unregister_kv_cache(_unregister(1))
    assert registry.find("model", 2, "a") is None
    assert registry.get_chunk_size("model", 2, "b") == 512


def test_profile_lifetime_and_identical_reregistration(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
) -> None:
    module, created = registration
    module.register_paged_cache(*_payload())
    module.register_paged_cache(*_payload())
    module.register_paged_cache(*_payload(2))
    assert len(created) == 2
    assert all(
        e.event_profile == PROFILE for e in module.context_entries_snapshot().values()
    )
    in_process_client(module).unregister_kv_cache(_unregister(1)).result()
    with pytest.raises(ValueError, match="conflicts"):
        module.register_paged_cache(*_payload(3, None))
    in_process_client(module).unregister_kv_cache(_unregister(2)).result()
    module.register_paged_cache(*_payload(3, None))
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
    module.register_paged_cache(*payload)
    entry = module.context_entries_snapshot()[1]
    before = entry.last_seen
    layout = module.context.layout_desc_registry.find("model", 2)

    payload[6] = [
        msgspec.structs.replace(GROUP, tp_replicas=replicas, dcp_shards=shards)
    ]
    with pytest.raises(InvalidRequestError, match="different shard geometry"):
        module.register_paged_cache(*payload)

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
    module.register_paged_cache(*payload)
    payload[6] = [GROUP]
    module.register_paged_cache(*payload)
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
        module.register_paged_cache(*payload)
    assert created == [] and module.tracked_instance_count() == 0


def test_profile_cannot_upgrade_an_active_unprofiled_registration(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
) -> None:
    module, created = registration
    module.register_paged_cache(*_payload(profile=None))
    with pytest.raises(ValueError, match="conflicts"):
        module.register_paged_cache(*_payload(2))
    assert len(created) == 1


def test_profile_cannot_change_instance_namespace(
    registration: tuple[transfer.LMCacheDrivenTransferModule, list[MagicMock]],
) -> None:
    module, created = registration
    module.register_paged_cache(*_payload())
    payload = list(_payload())
    payload[2] = "other-model"
    with pytest.raises(ValueError, match="instance context mismatch"):
        module.register_paged_cache(*payload)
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
    client = GrpcMultiprocessClient(url)
    try:
        assert _register(client, _request()) == PROFILE
        with pytest.raises(MPRequestError) as error:
            _register(client, _request(2, KVEventProfile("other", 16)))
        assert error.value.code == "INVALID_ARGUMENT"
        assert (
            "KV event profile conflicts with registration 1 "
            "for model 'model', world size 2"
        ) in error.value.details
        with pytest.raises(MPRequestError) as rejected:
            client.clear(management_pb.ClearRequest(force=False)).result(timeout=5)
        assert rejected.value.code == "INVALID_ARGUMENT"
        assert "clear rejected without changing state" in rejected.value.details
        assert _register(client, _request(2)) == PROFILE
        assert len(created) == module.tracked_instance_count() == 2
        client.unregister_kv_cache(_unregister(1)).result(timeout=5)
        client.unregister_kv_cache(_unregister(2)).result(timeout=5)
        assert _register(client, _request(3, None)) is None
    finally:
        client.close()
        server.close()


def test_none_profile_preserves_protobuf_request_and_success_bytes() -> None:
    """New client calls remain compatible with a server that omits the profile."""
    old_request = transfer_pb2.RegisterKvCacheRequest(
        instance_id=1,
        model_name="model",
        world_size=2,
        engine_type="vllm",
    ).SerializeToString()
    requests: list[bytes] = []

    def register(request: bytes, _context: grpc.ServicerContext) -> bytes:
        requests.append(request)
        return b""

    with ThreadPoolExecutor(max_workers=1) as executor:
        server = grpc.server(executor)
        register_method = grpc.unary_unary_rpc_method_handler(register)
        for service in ("LMCacheDrivenService", "QStoreService"):
            server.add_generic_rpc_handlers(
                (
                    grpc.method_handlers_generic_handler(
                        f"lmcache.mp.{service}",
                        {
                            "RegisterKvCache"
                            if service == "LMCacheDrivenService"
                            else "RegisterQCache": register_method
                        },
                    ),
                )
            )
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        client = GrpcMultiprocessClient(f"grpc://127.0.0.1:{port}")
        try:
            fields: dict[str, Any] = dict(
                instance_id=1,
                model_name="model",
                world_size=2,
                engine_type=EngineType.VLLM.value,
            )
            reply = client.register_kv_cache(
                transfer_pb2.RegisterKvCacheRequest(**fields)
            ).result(5)
            assert not reply.HasField("result")
            assert client.register_q_cache(
                qstore_pb.RegisterQCacheRequest(**fields)
            ).result(5) == (qstore_pb.RegisterQCacheResponse())
            assert requests == [old_request, old_request]
        finally:
            client.close()
            server.stop(0).wait()
