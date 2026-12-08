# SPDX-License-Identifier: Apache-2.0
"""Worker-side adapters for the generated multiprocess gRPC stubs."""

# Future
from __future__ import annotations

# Standard
from typing import Any, Callable, TypeVar
import threading
import uuid

# Third Party
from google.protobuf.message import Message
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
from lmcache.v1.transport.grpc import values
from lmcache.v1.transport.grpc._proto_gen import common_pb2 as common_pb
from lmcache.v1.transport.grpc._proto_gen.worker import blend_service_pb2 as blend_pb
from lmcache.v1.transport.grpc._proto_gen.worker import (
    blend_service_pb2_grpc as blend_grpc,
)
from lmcache.v1.transport.grpc._proto_gen.worker import (
    engine_driven_service_pb2 as engine_driven_pb,
)
from lmcache.v1.transport.grpc._proto_gen.worker import (
    engine_driven_service_pb2_grpc as engine_driven_grpc,
)
from lmcache.v1.transport.grpc._proto_gen.worker import (
    extension_service_pb2_grpc as extension_grpc,
)
from lmcache.v1.transport.grpc._proto_gen.worker import (
    kv_event_service_pb2 as kv_event_pb,
)
from lmcache.v1.transport.grpc._proto_gen.worker import (
    kv_event_service_pb2_grpc as kv_event_grpc,
)
from lmcache.v1.transport.grpc._proto_gen.worker import (
    lmcache_driven_service_pb2 as lmcache_driven_pb,
)
from lmcache.v1.transport.grpc._proto_gen.worker import (
    lmcache_driven_service_pb2_grpc as lmcache_driven_grpc,
)
from lmcache.v1.transport.grpc._proto_gen.worker import lookup_service_pb2 as lookup_pb
from lmcache.v1.transport.grpc._proto_gen.worker import (
    lookup_service_pb2_grpc as lookup_grpc,
)
from lmcache.v1.transport.grpc._proto_gen.worker import (
    management_service_pb2 as management_pb,
)
from lmcache.v1.transport.grpc._proto_gen.worker import (
    management_service_pb2_grpc as management_grpc,
)
from lmcache.v1.transport.grpc._proto_gen.worker import qstore_service_pb2 as qstore_pb
from lmcache.v1.transport.grpc._proto_gen.worker import (
    qstore_service_pb2_grpc as qstore_grpc,
)
from lmcache.v1.transport.grpc.auth import GrpcClientAuthenticationInterceptor
from lmcache.v1.transport.grpc.endpoint import CLIENT_ID_METADATA_KEY, parse_grpc_target
from lmcache.v1.transport.grpc.metadata import encode_mapping
from lmcache.v1.transport.grpc.utils import GRPC_CHANNEL_OPTIONS, request_error
from lmcache.v1.transport.qstore import QRingInfo
from lmcache.v1.transport.server_module import (
    ServerModuleCallRequest,
    ServerModuleCallResponse,
)

T = TypeVar("T")


class GrpcMultiprocessClient:
    """Adapt worker and SDK operations to generated gRPC messages."""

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
        self._blend = blend_grpc.BlendServiceStub(channel)
        self._engine_driven = engine_driven_grpc.EngineDrivenServiceStub(channel)
        self._extension = extension_grpc.ExtensionServiceStub(channel)
        self._kv_event = kv_event_grpc.KVEventServiceStub(channel)
        self._lmcache_driven = lmcache_driven_grpc.LMCacheDrivenServiceStub(channel)
        self._lookup = lookup_grpc.LookupServiceStub(channel)
        self._management = management_grpc.ManagementServiceStub(channel)
        self._qstore = qstore_grpc.QStoreServiceStub(channel)
        self._metadata = ((CLIENT_ID_METADATA_KEY, uuid.uuid4().bytes),)

    def cb_protocol_handshake(
        self, client_version: int
    ) -> MessagingFuture[tuple[int, bool]]:
        """Call CbProtocolHandshake on the BlendService."""
        return self._unary(
            self._blend.CbProtocolHandshake,
            blend_pb.CbProtocolHandshakeRequest(client_version=client_version),
            lambda reply: (reply.server_version, reply.client_compatible),
        )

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
        """Call CbRegisterRope on the BlendService."""
        return self._unary(
            self._blend.CbRegisterRope,
            blend_pb.CbRegisterRopeRequest(
                instance_id=instance_id,
                cos_sin_caches_ipc=[
                    values.device_ipc_to_proto(item) for item in cos_sin_caches_ipc
                ],
                head_size=head_size,
                is_neox_style=is_neox_style,
                group_to_cache=group_to_cache,
                group_rot=[blend_pb.RopeWindow(values=item) for item in group_rot],
                group_head_size=group_head_size,
                kv_quant=kv_quant,
            ),
            lambda _reply: None,
        )

    def cb_unregister_rope(self, instance_id: int) -> MessagingFuture[None]:
        """Call CbUnregisterRope on the BlendService."""
        return self._unary(
            self._blend.CbUnregisterRope,
            blend_pb.CbUnregisterRopeRequest(instance_id=instance_id),
            lambda _reply: None,
        )

    def cb_retrieve_pre_computed(
        self,
        key: IPCCacheServerKey,
        match_results: list[CBMatchResult],
        block_ids: list[list[int]],
        instance_id: int,
        event_ipc_handle: bytes,
    ) -> MessagingFuture[tuple[bytes, bool]]:
        """Call CbRetrievePreComputed on the BlendService."""
        return self._unary(
            self._blend.CbRetrievePreComputed,
            blend_pb.CbRetrievePreComputedRequest(
                key=values.cache_key_to_proto(key),
                cb_match_result=[
                    values.cb_match_to_proto(item) for item in match_results
                ],
                gpu_block_ids=[
                    common_pb.BlockIdGroup(block_ids=item) for item in block_ids
                ],
                instance_id=instance_id,
                event_ipc_handle=event_ipc_handle,
            ),
            lambda reply: (reply.result.event_ipc_handle, reply.result.success),
        )

    def cb_unified_lookup(
        self, key: IPCCacheServerKey, tp_size: int
    ) -> MessagingFuture[CBUnifiedLookupResult | None]:
        """Call CbUnifiedLookup on the BlendService."""
        return self._unary(
            self._blend.CbUnifiedLookup,
            blend_pb.CbUnifiedLookupRequest(
                key=values.cache_key_to_proto(key), tp_size=tp_size
            ),
            lambda reply: values.cb_lookup_payload_from_proto(reply.payload)
            if reply.HasField("payload")
            else None,
        )

    def cb_reorder_plan(
        self, key: IPCCacheServerKey, keep_prefix: int, budget_ms: int
    ) -> MessagingFuture[list[int]]:
        """Call CbReorderPlan on the BlendService."""
        return self._unary(
            self._blend.CbReorderPlan,
            blend_pb.CbReorderPlanRequest(
                key=values.cache_key_to_proto(key),
                keep_prefix=keep_prefix,
                budget_ms=budget_ms,
            ),
            lambda reply: list(reply.token_ids),
        )

    def register_kv_cache_engine_driven_context(
        self, payload: RegisterEngineDrivenContextPayload
    ) -> MessagingFuture[RegisterEngineDrivenContextResponse]:
        """Call RegisterKvCacheEngineDrivenContext on the EngineDrivenService."""
        return self._unary(
            self._engine_driven.RegisterKvCacheEngineDrivenContext,
            values.engine_context_request_to_proto(payload),
            values.engine_context_response_from_proto,
        )

    def unregister_kv_cache_engine_driven_context(
        self, instance_id: int | None = None, worker_set_id: str | None = None
    ) -> MessagingFuture[None]:
        """Call UnregisterKvCacheEngineDrivenContext on the EngineDrivenService."""
        return self._unary(
            self._engine_driven.UnregisterKvCacheEngineDrivenContext,
            engine_driven_pb.UnregisterKvCacheEngineDrivenContextRequest(
                instance_id=instance_id, worker_set_id=worker_set_id
            ),
            lambda _reply: None,
        )

    def prepare_store(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        skipped_chunks: tuple[tuple[int, ...], ...] = (),
    ) -> MessagingFuture[PrepareStoreResponse]:
        """Call PrepareStore on the EngineDrivenService."""
        return self._unary(
            self._engine_driven.PrepareStore,
            engine_driven_pb.PrepareStoreRequest(
                key=values.cache_key_to_proto(key),
                instance_id=instance_id,
                skipped_chunks=[
                    engine_driven_pb.ChunkIndexList(indices=item)
                    for item in skipped_chunks
                ],
            ),
            values.prepare_store_response_from_proto,
        )

    def commit_store(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        data: bytes,
        chunk_start: int = 0,
        chunk_count: int = 0,
    ) -> MessagingFuture[bool]:
        """Call CommitStore on the EngineDrivenService."""
        return self._unary(
            self._engine_driven.CommitStore,
            engine_driven_pb.CommitStoreRequest(
                key=values.cache_key_to_proto(key),
                instance_id=instance_id,
                data=data,
                chunk_start=chunk_start,
                chunk_count=chunk_count,
            ),
            lambda reply: reply.success,
        )

    def prepare_retrieve(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        chunk_start: int = 0,
        chunk_count: int = 0,
    ) -> MessagingFuture[PrepareRetrieveResponse]:
        """Call PrepareRetrieve on the EngineDrivenService."""
        return self._unary(
            self._engine_driven.PrepareRetrieve,
            engine_driven_pb.PrepareRetrieveRequest(
                key=values.cache_key_to_proto(key),
                instance_id=instance_id,
                chunk_start=chunk_start,
                chunk_count=chunk_count,
            ),
            values.prepare_retrieve_response_from_proto,
        )

    def commit_retrieve(
        self, key: IPCCacheServerKey, instance_id: int, failed: bool = False
    ) -> MessagingFuture[bool]:
        """Call CommitRetrieve on the EngineDrivenService."""
        return self._unary(
            self._engine_driven.CommitRetrieve,
            engine_driven_pb.CommitRetrieveRequest(
                key=values.cache_key_to_proto(key),
                instance_id=instance_id,
                failed=failed,
            ),
            lambda reply: reply.success,
        )

    def server_module_call(
        self, request: ServerModuleCallRequest
    ) -> MessagingFuture[ServerModuleCallResponse]:
        """Call ServerModuleCall on the ExtensionService."""
        return self._unary(
            self._extension.ServerModuleCall,
            values.server_module_call_request_to_proto(request),
            values.server_module_call_response_from_proto,
        )

    def server_module_affinity_call(
        self, request: ServerModuleCallRequest
    ) -> MessagingFuture[ServerModuleCallResponse]:
        """Call ServerModuleAffinityCall on the ExtensionService."""
        return self._unary(
            self._extension.ServerModuleAffinityCall,
            values.server_module_call_request_to_proto(request),
            values.server_module_call_response_from_proto,
        )

    def subscribe_kv_events(
        self, instance_id: int, model_name: str, cursor: int, max_events: int
    ) -> MessagingStream[KVEventBatch]:
        """Call SubscribeKvEvents on the KVEventService."""
        return self._stream(
            self._kv_event.SubscribeKvEvents,
            kv_event_pb.SubscribeKvEventsRequest(
                instance_id=instance_id,
                model_name=model_name,
                cursor=cursor,
                max_events=max_events,
            ),
            values.kv_event_batch_from_proto,
        )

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
        return self._unary(
            self._lmcache_driven.RegisterKvCache,
            lmcache_driven_pb.RegisterKvCacheRequest(
                instance_id=instance_id,
                kv_cache=[values.device_ipc_to_proto(item) for item in kv_cache],
                model_name=model_name,
                world_size=world_size,
                engine_type=engine_type.value,
                encoded_layout_hints=encode_mapping(layout_hints),
                engine_group_infos=[
                    values.engine_group_info_to_proto(item)
                    for item in engine_group_infos
                ],
                event_profile=values.kv_event_profile_to_proto(event_profile)
                if event_profile is not None
                else None,
                chunk_size=chunk_size,
                worker_set_id=worker_set_id,
            ),
            lambda reply: values.kv_event_profile_from_proto(reply.result)
            if reply.HasField("result")
            else None,
        )

    def unregister_kv_cache(
        self, instance_id: int | None = None, worker_set_id: str | None = None
    ) -> MessagingFuture[None]:
        """Call UnregisterKvCache on the LMCacheDrivenService."""
        return self._unary(
            self._lmcache_driven.UnregisterKvCache,
            lmcache_driven_pb.UnregisterKvCacheRequest(
                instance_id=instance_id, worker_set_id=worker_set_id
            ),
            lambda _reply: None,
        )

    def store(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        block_ids: list[list[int]],
        event_ipc_handle: bytes,
    ) -> MessagingFuture[tuple[bytes, bool]]:
        """Call Store on the LMCacheDrivenService."""
        return self._unary(
            self._lmcache_driven.Store,
            lmcache_driven_pb.StoreRequest(
                key=values.cache_key_to_proto(key),
                instance_id=instance_id,
                gpu_block_ids=[
                    common_pb.BlockIdGroup(block_ids=item) for item in block_ids
                ],
                event_ipc_handle=event_ipc_handle,
            ),
            lambda reply: (reply.result.event_ipc_handle, reply.result.success),
        )

    def retrieve(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        block_ids: list[list[int]],
        event_ipc_handle: bytes,
        skip_first_n_tokens: int,
    ) -> MessagingFuture[tuple[bytes, bool]]:
        """Call Retrieve on the LMCacheDrivenService."""
        return self._unary(
            self._lmcache_driven.Retrieve,
            lmcache_driven_pb.RetrieveRequest(
                key=values.cache_key_to_proto(key),
                instance_id=instance_id,
                gpu_block_ids=[
                    common_pb.BlockIdGroup(block_ids=item) for item in block_ids
                ],
                event_ipc_handle=event_ipc_handle,
                skip_first_n_tokens=skip_first_n_tokens,
            ),
            lambda reply: (reply.result.event_ipc_handle, reply.result.success),
        )

    def lookup(self, key: IPCCacheServerKey, tp_size: int) -> MessagingFuture[None]:
        """Call Lookup on the LookupService."""
        return self._unary(
            self._lookup.Lookup,
            lookup_pb.LookupRequest(
                key=values.cache_key_to_proto(key), tp_size=tp_size
            ),
            lambda _reply: None,
        )

    def query_prefetch_status(self, request_id: str) -> MessagingFuture[int | None]:
        """Call QueryPrefetchStatus on the LookupService."""
        return self._unary(
            self._lookup.QueryPrefetchStatus,
            lookup_pb.QueryPrefetchStatusRequest(request_id=request_id),
            lambda reply: reply.chunk_count if reply.HasField("chunk_count") else None,
        )

    def wait_prefetch_status(
        self, request_id: str, timeout: float
    ) -> MessagingFuture[int | None]:
        """Call WaitPrefetchStatus on the LookupService."""
        return self._unary(
            self._lookup.WaitPrefetchStatus,
            lookup_pb.WaitPrefetchStatusRequest(request_id=request_id, timeout=timeout),
            lambda reply: reply.chunk_count if reply.HasField("chunk_count") else None,
        )

    def free_lookup_locks(
        self,
        key: IPCCacheServerKey,
        tp_size: int,
        extra_ranges: tuple[tuple[int, int], ...] = (),
    ) -> MessagingFuture[None]:
        """Call FreeLookupLocks on the LookupService."""
        return self._unary(
            self._lookup.FreeLookupLocks,
            lookup_pb.FreeLookupLocksRequest(
                key=values.cache_key_to_proto(key),
                tp_size=tp_size,
                extra_ranges=[
                    lookup_pb.TokenRange(start=item[0], end=item[1])
                    for item in extra_ranges
                ],
            ),
            lambda _reply: None,
        )

    def end_session(self, request_id: str) -> MessagingFuture[None]:
        """Call EndSession on the LookupService."""
        return self._unary(
            self._lookup.EndSession,
            lookup_pb.EndSessionRequest(request_id=request_id),
            lambda _reply: None,
        )

    def list_worker_sets(self) -> MessagingFuture[list[str]]:
        """Call ListWorkerSets on the ManagementService."""
        return self._unary(
            self._management.ListWorkerSets,
            management_pb.ListWorkerSetsRequest(),
            lambda reply: list(reply.worker_set_ids),
        )

    def clear(self, force: bool = False) -> MessagingFuture[None]:
        """Call Clear on the ManagementService."""
        return self._unary(
            self._management.Clear,
            management_pb.ClearRequest(force=force),
            lambda _reply: None,
        )

    def get_chunk_size(self) -> MessagingFuture[int]:
        """Call GetChunkSize on the ManagementService."""
        return self._unary(
            self._management.GetChunkSize,
            management_pb.GetChunkSizeRequest(),
            lambda reply: reply.chunk_size,
        )

    def get_experimental(self) -> MessagingFuture[list[str]]:
        """Call GetExperimental on the ManagementService."""
        return self._unary(
            self._management.GetExperimental,
            management_pb.GetExperimentalRequest(),
            lambda reply: list(reply.names),
        )

    def noop(self) -> MessagingFuture[str]:
        """Call Noop on the ManagementService."""
        return self._unary(
            self._management.Noop,
            management_pb.NoopRequest(),
            lambda reply: reply.message,
        )

    def ping(self, instance_id: int | None) -> MessagingFuture[bool]:
        """Call Ping on the ManagementService."""
        return self._unary(
            self._management.Ping,
            management_pb.PingRequest(instance_id=instance_id),
            lambda reply: reply.ok,
        )

    def ping_registered(
        self, instance_id: int, registration_type: str
    ) -> MessagingFuture[bool]:
        """Refresh worker liveness and report whether its KV registration exists."""
        return self._unary(
            self._management.PingRegistered,
            management_pb.PingRegisteredRequest(
                instance_id=instance_id, registration_type=registration_type
            ),
            lambda reply: reply.registered,
        )

    def report_block_allocation(
        self, instance_id: int, model_name: str, records: list[BlockAllocationRecord]
    ) -> MessagingFuture[None]:
        """Call ReportBlockAllocation on the ManagementService."""
        return self._unary(
            self._management.ReportBlockAllocation,
            management_pb.ReportBlockAllocationRequest(
                instance_id=instance_id,
                model_name=model_name,
                records=[
                    values.block_allocation_record_to_proto(item) for item in records
                ],
            ),
            lambda _reply: None,
        )

    def report_request_snapshot(
        self, snapshot: RequestSnapshot
    ) -> MessagingFuture[None]:
        """Publish observed requests to the server's best-effort event bus.

        Args:
            snapshot: Immutable scheduler observations, including empty updates.

        Returns:
            A future for handler completion, not subscriber delivery.
        """
        return self._unary(
            self._management.ReportRequestSnapshot,
            management_pb.ReportRequestSnapshotRequest(
                snapshot=values.request_snapshot_to_proto(snapshot)
            ),
            lambda _reply: None,
        )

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
        """Call RegisterQCache on the QStoreService."""
        return self._unary(
            self._qstore.RegisterQCache,
            qstore_pb.RegisterQCacheRequest(
                instance_id=instance_id,
                kv_cache=[values.device_ipc_to_proto(item) for item in q_cache],
                model_name=model_name,
                world_size=world_size,
                engine_type=engine_type.value,
                encoded_layout_hints=encode_mapping(layout_hints),
                engine_group_infos=[
                    values.engine_group_info_to_proto(item)
                    for item in engine_group_infos
                ],
                chunk_size=chunk_size,
            ),
            lambda _reply: None,
        )

    def unregister_q_cache(self, instance_id: int) -> MessagingFuture[None]:
        """Call UnregisterQCache on the QStoreService."""
        return self._unary(
            self._qstore.UnregisterQCache,
            lmcache_driven_pb.UnregisterQCacheRequest(instance_id=instance_id),
            lambda _reply: None,
        )

    def store_q(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        block_ids: list[list[int]],
        event_ipc_handle: bytes,
    ) -> MessagingFuture[tuple[bytes, bool]]:
        """Call StoreQ on the QStoreService."""
        return self._unary(
            self._qstore.StoreQ,
            lmcache_driven_pb.StoreRequest(
                key=values.cache_key_to_proto(key),
                instance_id=instance_id,
                gpu_block_ids=[
                    common_pb.BlockIdGroup(block_ids=item) for item in block_ids
                ],
                event_ipc_handle=event_ipc_handle,
            ),
            lambda reply: (reply.result.event_ipc_handle, reply.result.success),
        )

    def report_q_ring_state(
        self, instance_id: int, worker_id: int, used_blocks: list[int], num_alloc: int
    ) -> MessagingFuture[None]:
        """Call ReportQRingState on the QStoreService."""
        return self._unary(
            self._qstore.ReportQRingState,
            qstore_pb.ReportQRingStateRequest(
                instance_id=instance_id,
                worker_id=worker_id,
                used_blocks=used_blocks,
                num_alloc=num_alloc,
            ),
            lambda _reply: None,
        )

    def get_q_ring(
        self, model_name: str, world_size: int
    ) -> MessagingFuture[list[QRingInfo]]:
        """Call GetQRing on the QStoreService."""
        return self._unary(
            self._qstore.GetQRing,
            qstore_pb.GetQRingRequest(model_name=model_name, world_size=world_size),
            lambda reply: [
                values.q_ring_info_from_proto(item) for item in reply.result
            ],
        )

    def sdk_retrieve(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        object_group_ids: list[int],
        piece_ids: list[int],
        event_ipc_handle: bytes,
    ) -> MessagingFuture[tuple[bytes, bool]]:
        """Call SDKRetrieve on the QStoreService."""
        return self._unary(
            self._qstore.SDKRetrieve,
            qstore_pb.SDKRetrieveRequest(
                key=values.cache_key_to_proto(key),
                instance_id=instance_id,
                object_group_ids=object_group_ids,
                piece_ids=piece_ids,
                event_ipc_handle=event_ipc_handle,
            ),
            lambda reply: (reply.result.event_ipc_handle, reply.result.success),
        )

    def sdk_store(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        object_group_ids: list[int],
        piece_ids: list[int],
        event_ipc_handle: bytes,
    ) -> MessagingFuture[tuple[bytes, bool]]:
        """Call SDKStore on the QStoreService."""
        return self._unary(
            self._qstore.SDKStore,
            qstore_pb.SDKStoreRequest(
                key=values.cache_key_to_proto(key),
                instance_id=instance_id,
                object_group_ids=object_group_ids,
                piece_ids=piece_ids,
                event_ipc_handle=event_ipc_handle,
            ),
            lambda reply: (reply.result.event_ipc_handle, reply.result.success),
        )

    def cb_register_rope_v3(
        self,
        instance_id: int,
        cos_sin_caches_ipc: list[DeviceIPCWrapper],
        head_size: int,
        is_neox_style: bool,
        group_to_cache: list[int],
        group_rot: list[list[int]],
        group_head_size: list[int],
    ) -> MessagingFuture[None]:
        """Call the compatibility alias for cb_register_rope."""
        return self.cb_register_rope(
            instance_id,
            cos_sin_caches_ipc,
            head_size,
            is_neox_style,
            group_to_cache,
            group_rot,
            group_head_size,
        )

    def cb_unregister_rope_v3(self, instance_id: int) -> MessagingFuture[None]:
        """Call the compatibility alias for cb_unregister_rope."""
        return self.cb_unregister_rope(instance_id)

    def cb_retrieve_pre_computed_v3(
        self,
        key: IPCCacheServerKey,
        match_results: list[CBMatchResult],
        block_ids: list[list[int]],
        instance_id: int,
        event_ipc_handle: bytes,
    ) -> MessagingFuture[tuple[bytes, bool]]:
        """Call the compatibility alias for cb_retrieve_pre_computed."""
        return self.cb_retrieve_pre_computed(
            key, match_results, block_ids, instance_id, event_ipc_handle
        )

    def close(self) -> None:
        """Close the underlying gRPC channel."""
        self._channel.close()

    def _unary(
        self,
        method: grpc.UnaryUnaryMultiCallable,
        request: Message,
        decode: Callable[[Any], T],
    ) -> MessagingFuture[T]:
        future: MessagingFuture[T] = MessagingFuture()
        call = method.future(request, metadata=self._metadata, wait_for_ready=True)

        def on_done(grpc_future: grpc.Future[Any]) -> None:
            try:
                result = decode(grpc_future.result())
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

    def _stream(
        self,
        method: grpc.UnaryStreamMultiCallable,
        request: Message,
        decode: Callable[[Any], T],
    ) -> MessagingStream[T]:
        call = method(request, metadata=self._metadata, wait_for_ready=True)

        def read(_closed: threading.Event) -> T:
            try:
                return decode(next(call))
            except grpc.RpcError as exc:
                raise request_error(exc) from exc

        return MessagingStream(read, call.cancel)
