# SPDX-License-Identifier: Apache-2.0
"""Method-oriented client built directly from generated gRPC descriptors."""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from functools import wraps
from typing import Any, Callable, Concatenate, ParamSpec, TypeVar, cast
import threading
import uuid

# Third Party
import grpc

# First Party
from lmcache.v1.common.custom_types import (
    BlockAllocationRecord,
    CBMatchResult,
    CBUnifiedLookupResult,
    EngineType,
    IPCCacheServerKey,
    KVEventBatch,
    KVEventProfile,
    PrepareRetrieveResponse,
    PrepareStoreResponse,
    RegisterEngineDrivenContextPayload,
    RegisterEngineDrivenContextResponse,
    RequestSnapshot,
)
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.common.kv_format.types import LayoutHints
from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper
from lmcache.v1.transport.futures import MessagingFuture, MessagingStream
from lmcache.v1.transport.grpc.auth import (
    GrpcClientAuthenticationInterceptor,
)
from lmcache.v1.transport.grpc.descriptors import (
    client_method_name,
    iter_methods,
)
from lmcache.v1.transport.grpc.endpoint import (
    CLIENT_ID_METADATA_KEY,
    parse_grpc_target,
)
from lmcache.v1.transport.grpc.methods import (
    GrpcMethodCodec,
    get_method_codec_registry,
)
from lmcache.v1.transport.grpc.utils import GRPC_CHANNEL_OPTIONS, request_error
from lmcache.v1.transport.qstore import QRingInfo
from lmcache.v1.transport.rpc import rpc_method as mark_rpc_method
from lmcache.v1.transport.server_module import (
    ServerModuleCallRequest,
    ServerModuleCallResponse,
)


@dataclass(frozen=True)
class _ClientRpc:
    stub_method: Any
    codec: GrpcMethodCodec


P = ParamSpec("P")
R = TypeVar("R")


class RequestClient:
    """Expose typed worker RPCs backed by generated gRPC service methods."""

    @staticmethod
    def rpc_method(
        method: Callable[Concatenate[RequestClient, P], R],
    ) -> Callable[Concatenate[RequestClient, P], R]:
        """Bind the typed signature to its generated gRPC stub."""

        @wraps(method)
        def invoke(self: RequestClient, /, *args: P.args, **kwargs: P.kwargs) -> R:
            return cast(R, self._call(self._rpc_methods[method.__name__], args, kwargs))

        return mark_rpc_method(invoke)

    def __init__(self, server_url: str, api_key: str | None = None) -> None:
        target = parse_grpc_target(server_url)
        channel: grpc.Channel = grpc.insecure_channel(
            target, options=GRPC_CHANNEL_OPTIONS
        )
        if api_key is not None:
            channel = grpc.intercept_channel(
                channel, GrpcClientAuthenticationInterceptor(api_key)
            )
        self._channel = channel
        stubs: dict[str, Any] = {}
        self._rpc_methods: dict[str, _ClientRpc] = {}
        codec_registry = get_method_codec_registry()
        for binding, method in iter_methods():
            service_name = binding.descriptor.name
            stub = stubs.get(service_name)
            if stub is None:
                stub_class = getattr(binding.grpc_module, f"{service_name}Stub")
                stub = stub_class(self._channel)
                stubs[service_name] = stub
            name = client_method_name(method.name)
            if name in self._rpc_methods:
                raise RuntimeError(f"Duplicate gRPC client method: {name}")
            self._rpc_methods[name] = _ClientRpc(
                stub_method=getattr(stub, method.name),
                codec=codec_registry.by_full_name[method.full_name],
            )
        self._metadata = ((CLIENT_ID_METADATA_KEY, uuid.uuid4().bytes),)

    @rpc_method
    def register_kv_cache(
        self,
        instance_id: int,
        kv_cache: list[DeviceIPCWrapper],
        model_name: str,
        world_size: int,
        engine_type: EngineType,
        layout_hints: LayoutHints,
        engine_group_infos: list[EngineGroupInfo],
        event_profile: KVEventProfile | None,
        chunk_size: int | None = None,
        worker_set_id: str | None = None,
    ) -> MessagingFuture[KVEventProfile | None]:
        """Register caches and return their recorded native identity profile.

        ``event_profile`` is required; pass None to retain current event output.
        ``chunk_size`` is the effective logical chunk size; ``None`` uses the
        server default.
        The returned profile lets a caller detect an older gRPC server that
        ignored it. Integrations begin comparing profiles when they send one.
        A rejection raises MPRequestError with code INVALID_ARGUMENT and the
        server's reason. A transport disconnect raises MPServerUnavailableError,
        and a caller wait timeout raises LMCacheTimeoutError.
        Profiles do not activate native event output; bindings come separately.
        """
        raise NotImplementedError

    @rpc_method
    def unregister_kv_cache(
        self, instance_id: int | None = None, worker_set_id: str | None = None
    ) -> MessagingFuture[None]:
        raise NotImplementedError

    @rpc_method
    def register_q_cache(
        self,
        instance_id: int,
        q_cache: list[DeviceIPCWrapper],
        model_name: str,
        world_size: int,
        engine_type: EngineType,
        layout_hints: LayoutHints,
        engine_group_infos: list[EngineGroupInfo],
        chunk_size: int | None = None,
    ) -> MessagingFuture[None]:
        raise NotImplementedError

    @rpc_method
    def unregister_q_cache(self, instance_id: int) -> MessagingFuture[None]:
        raise NotImplementedError

    @rpc_method
    def store_q(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        block_ids: list[list[int]],
        event_ipc_handle: bytes,
    ) -> MessagingFuture[tuple[bytes, bool]]:
        raise NotImplementedError

    @rpc_method
    def report_q_ring_state(
        self,
        instance_id: int,
        worker_id: int,
        used_blocks: list[int],
        num_alloc: int,
    ) -> MessagingFuture[None]:
        raise NotImplementedError

    @rpc_method
    def get_q_ring(
        self, model_name: str, world_size: int
    ) -> MessagingFuture[list[QRingInfo]]:
        raise NotImplementedError

    @rpc_method
    def sdk_retrieve(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        object_group_ids: list[int],
        piece_ids: list[int],
        event_ipc_handle: bytes,
    ) -> MessagingFuture[tuple[bytes, bool]]:
        raise NotImplementedError

    @rpc_method
    def sdk_store(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        object_group_ids: list[int],
        piece_ids: list[int],
        event_ipc_handle: bytes,
    ) -> MessagingFuture[tuple[bytes, bool]]:
        raise NotImplementedError

    @rpc_method
    def store(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        block_ids: list[list[int]],
        event_ipc_handle: bytes,
    ) -> MessagingFuture[tuple[bytes, bool]]:
        raise NotImplementedError

    @rpc_method
    def retrieve(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        block_ids: list[list[int]],
        event_ipc_handle: bytes,
        skip_first_n_tokens: int,
    ) -> MessagingFuture[tuple[bytes, bool]]:
        raise NotImplementedError

    @rpc_method
    def lookup(self, key: IPCCacheServerKey, tp_size: int) -> MessagingFuture[None]:
        raise NotImplementedError

    @rpc_method
    def query_prefetch_status(self, request_id: str) -> MessagingFuture[int | None]:
        raise NotImplementedError

    @rpc_method
    def wait_prefetch_status(
        self, request_id: str, timeout: float
    ) -> MessagingFuture[int | None]:
        raise NotImplementedError

    @rpc_method
    def free_lookup_locks(
        self,
        key: IPCCacheServerKey,
        tp_size: int,
        extra_ranges: tuple[tuple[int, int], ...] = (),
    ) -> MessagingFuture[None]:
        raise NotImplementedError

    @rpc_method
    def end_session(self, request_id: str) -> MessagingFuture[None]:
        raise NotImplementedError

    @rpc_method
    def register_kv_cache_engine_driven_context(
        self, payload: RegisterEngineDrivenContextPayload
    ) -> MessagingFuture[RegisterEngineDrivenContextResponse]:
        raise NotImplementedError

    @rpc_method
    def unregister_kv_cache_engine_driven_context(
        self, instance_id: int | None = None, worker_set_id: str | None = None
    ) -> MessagingFuture[None]:
        raise NotImplementedError

    @rpc_method
    def prepare_store(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        skipped_chunks: tuple[tuple[int, ...], ...] = (),
    ) -> MessagingFuture[PrepareStoreResponse]:
        raise NotImplementedError

    @rpc_method
    def commit_store(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        data: bytes,
        chunk_start: int = 0,
        chunk_count: int = 0,
    ) -> MessagingFuture[bool]:
        raise NotImplementedError

    @rpc_method
    def prepare_retrieve(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        chunk_start: int = 0,
        chunk_count: int = 0,
    ) -> MessagingFuture[PrepareRetrieveResponse]:
        raise NotImplementedError

    @rpc_method
    def commit_retrieve(
        self, key: IPCCacheServerKey, instance_id: int, failed: bool = False
    ) -> MessagingFuture[bool]:
        raise NotImplementedError

    @rpc_method
    def clear(self, force: bool = False) -> MessagingFuture[None]:
        raise NotImplementedError

    @rpc_method
    def list_worker_sets(self) -> MessagingFuture[list[str]]:
        raise NotImplementedError

    @rpc_method
    def get_chunk_size(self) -> MessagingFuture[int]:
        raise NotImplementedError

    @rpc_method
    def ping(self, instance_id: int | None) -> MessagingFuture[bool]:
        raise NotImplementedError

    @rpc_method
    def ping_registered(
        self, instance_id: int, registration_type: str
    ) -> MessagingFuture[bool]:
        """Refresh worker liveness and report whether its KV registration exists."""
        raise NotImplementedError

    @rpc_method
    def report_block_allocation(
        self,
        instance_id: int,
        model_name: str,
        records: list[BlockAllocationRecord],
    ) -> MessagingFuture[None]:
        raise NotImplementedError

    @rpc_method
    def report_request_snapshot(
        self, snapshot: RequestSnapshot
    ) -> MessagingFuture[None]:
        """Publish observed requests to the server's best-effort event bus.

        Args:
            snapshot: Immutable scheduler observations, including empty updates.

        Returns:
            A future for handler completion, not subscriber delivery.
        """
        raise NotImplementedError

    @rpc_method
    def noop(self) -> MessagingFuture[str]:
        raise NotImplementedError

    @rpc_method
    def cb_register_rope(
        self,
        instance_id: int,
        cos_sin_caches_ipc: list[DeviceIPCWrapper],
        head_size: int,
        is_neox_style: bool,
        group_to_cache: list[int],
        group_rot: list[list[int]],
        group_head_size: list[int],
        kv_quant: str = "",
    ) -> MessagingFuture[None]:
        raise NotImplementedError

    @rpc_method
    def cb_unregister_rope(self, instance_id: int) -> MessagingFuture[None]:
        raise NotImplementedError

    @rpc_method
    def cb_retrieve_pre_computed(
        self,
        key: IPCCacheServerKey,
        match_results: list[CBMatchResult],
        block_ids: list[list[int]],
        instance_id: int,
        event_ipc_handle: bytes,
    ) -> MessagingFuture[tuple[bytes, bool]]:
        raise NotImplementedError

    @rpc_method
    def cb_unified_lookup(
        self, key: IPCCacheServerKey, tp_size: int
    ) -> MessagingFuture[CBUnifiedLookupResult | None]:
        raise NotImplementedError

    @rpc_method
    def cb_reorder_plan(
        self,
        key: IPCCacheServerKey,
        keep_prefix: int,
        budget_ms: int,
    ) -> MessagingFuture[list[int]]:
        raise NotImplementedError

    @rpc_method
    def cb_protocol_handshake(
        self, client_version: int
    ) -> MessagingFuture[tuple[int, bool]]:
        raise NotImplementedError

    @rpc_method
    def get_experimental(self) -> MessagingFuture[list[str]]:
        raise NotImplementedError

    @rpc_method
    def subscribe_kv_events(
        self, instance_id: int, model_name: str, cursor: int, max_events: int
    ) -> MessagingStream[KVEventBatch]:
        raise NotImplementedError

    @rpc_method
    def server_module_call(
        self, request: ServerModuleCallRequest
    ) -> MessagingFuture[ServerModuleCallResponse]:
        raise NotImplementedError

    @rpc_method
    def server_module_affinity_call(
        self, request: ServerModuleCallRequest
    ) -> MessagingFuture[ServerModuleCallResponse]:
        raise NotImplementedError

    # Deprecated alias (#4878), frozen: new params go on cb_register_rope.
    def cb_register_rope_v3(
        self,
        instance_id: int,
        cos_sin_caches_ipc: list[DeviceIPCWrapper],
        head_size: int,
        is_neox_style: bool,
        group_to_cache: list[int],
        group_rot: list[list[int]],
        group_head_size: list[int],
        kv_quant: str = "",
    ) -> MessagingFuture[None]:
        return self.cb_register_rope(
            instance_id,
            cos_sin_caches_ipc,
            head_size,
            is_neox_style,
            group_to_cache,
            group_rot,
            group_head_size,
            kv_quant,
        )

    def cb_unregister_rope_v3(self, instance_id: int) -> MessagingFuture[None]:
        return self.cb_unregister_rope(instance_id)

    def cb_retrieve_pre_computed_v3(
        self,
        key: IPCCacheServerKey,
        match_results: list[CBMatchResult],
        block_ids: list[list[int]],
        instance_id: int,
        event_ipc_handle: bytes,
    ) -> MessagingFuture[tuple[bytes, bool]]:
        return self.cb_retrieve_pre_computed(
            key, match_results, block_ids, instance_id, event_ipc_handle
        )

    def close(self) -> None:
        """Close the client and release its transport resources."""
        self._channel.close()

    def _call(
        self,
        rpc: _ClientRpc,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> MessagingFuture[Any] | MessagingStream[Any]:
        request = rpc.codec.request_encoder(args, kwargs)
        if isinstance(rpc.stub_method, grpc.UnaryStreamMultiCallable):
            call = rpc.stub_method(
                request, metadata=self._metadata, wait_for_ready=True
            )

            def read(closed: threading.Event) -> Any:
                try:
                    return rpc.codec.response_decoder(next(call))
                except grpc.RpcError as exc:
                    raise request_error(exc) from exc

            return MessagingStream(read, call.cancel)
        future: MessagingFuture[Any] = MessagingFuture()
        call = rpc.stub_method.future(
            request,
            metadata=self._metadata,
            wait_for_ready=True,
        )

        def on_done(grpc_future: grpc.Future[Any]) -> None:
            try:
                result = rpc.codec.response_decoder(grpc_future.result())
            except grpc.RpcError as exc:
                error = request_error(exc)
                error.__cause__ = exc
                future.set_exception(error)
            except BaseException as exc:
                future.set_exception(exc)
            else:
                future.set_result(result)

        call.add_done_callback(on_done)
        return future
