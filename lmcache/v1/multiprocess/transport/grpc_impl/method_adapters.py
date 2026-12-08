# SPDX-License-Identifier: Apache-2.0
"""Translate generated gRPC messages at the business-module boundary."""

# Standard
from dataclasses import dataclass
from typing import Any, Callable, cast

# Third Party
from google.protobuf.message import Message

# First Party
from lmcache.v1.common.custom_types import EngineType
from lmcache.v1.common.kv_format.types import LayoutHints
from lmcache.v1.distributed import p2p_messages
from lmcache.v1.transport.grpc import values
from lmcache.v1.transport.grpc._proto_gen import common_pb2 as common_pb
from lmcache.v1.transport.grpc._proto_gen.peer import p2p_service_pb2 as p2p_pb
from lmcache.v1.transport.grpc._proto_gen.worker import blend_service_pb2 as blend_pb
from lmcache.v1.transport.grpc._proto_gen.worker import (
    engine_driven_service_pb2 as engine_driven_pb,
)
from lmcache.v1.transport.grpc._proto_gen.worker import (
    lmcache_driven_service_pb2 as lmcache_driven_pb,
)
from lmcache.v1.transport.grpc._proto_gen.worker import lookup_service_pb2 as lookup_pb
from lmcache.v1.transport.grpc._proto_gen.worker import (
    management_service_pb2 as management_pb,
)
from lmcache.v1.transport.grpc._proto_gen.worker import qstore_service_pb2 as qstore_pb
from lmcache.v1.transport.grpc.metadata import decode_mapping


@dataclass(frozen=True)
class MethodAdapter:
    """Convert one protobuf request to handler arguments and its result back."""

    decode_request: Callable[[Any], tuple[Any, ...]]
    encode_response: Callable[[Any], Message]


METHOD_ADAPTERS: dict[str, MethodAdapter] = {
    "cb_protocol_handshake": MethodAdapter(
        lambda request: (request.client_version,),
        lambda result: blend_pb.CbProtocolHandshakeResponse(
            server_version=result[0], client_compatible=result[1]
        ),
    ),
    "cb_register_rope": MethodAdapter(
        lambda request: (
            request.instance_id,
            [values.device_ipc_from_proto(item) for item in request.cos_sin_caches_ipc],
            request.head_size,
            request.is_neox_style,
            list(request.group_to_cache),
            [list(item.values) for item in request.group_rot],
            list(request.group_head_size),
            request.kv_quant,
        ),
        lambda _result: blend_pb.CbRegisterRopeResponse(),
    ),
    "cb_unregister_rope": MethodAdapter(
        lambda request: (request.instance_id,),
        lambda _result: blend_pb.CbUnregisterRopeResponse(),
    ),
    "cb_retrieve_pre_computed": MethodAdapter(
        lambda request: (
            values.cache_key_from_proto(request.key),
            [values.cb_match_from_proto(item) for item in request.cb_match_result],
            [list(item.block_ids) for item in request.gpu_block_ids],
            request.instance_id,
            request.event_ipc_handle,
        ),
        lambda result: blend_pb.CbRetrievePreComputedResponse(
            result=common_pb.EventIpcHandleResult(
                event_ipc_handle=result[0], success=result[1]
            )
        ),
    ),
    "cb_unified_lookup": MethodAdapter(
        lambda request: (values.cache_key_from_proto(request.key), request.tp_size),
        lambda result: blend_pb.CbUnifiedLookupResponse(
            payload=values.cb_lookup_payload_to_proto(result)
            if result is not None
            else None
        ),
    ),
    "cb_reorder_plan": MethodAdapter(
        lambda request: (
            values.cache_key_from_proto(request.key),
            request.keep_prefix,
            request.budget_ms,
        ),
        lambda result: blend_pb.CbReorderPlanResponse(token_ids=result),
    ),
    "register_kv_cache_engine_driven_context": MethodAdapter(
        lambda request: (values.engine_context_request_from_proto(request),),
        lambda result: values.engine_context_response_to_proto(result),
    ),
    "unregister_kv_cache_engine_driven_context": MethodAdapter(
        lambda request: (
            request.instance_id if request.HasField("instance_id") else None,
            request.worker_set_id if request.HasField("worker_set_id") else None,
        ),
        lambda _result: engine_driven_pb.UnregisterKvCacheEngineDrivenContextResponse(),
    ),
    "prepare_store": MethodAdapter(
        lambda request: (
            values.cache_key_from_proto(request.key),
            request.instance_id,
            tuple(tuple(item.indices) for item in request.skipped_chunks),
        ),
        lambda result: values.prepare_store_response_to_proto(result),
    ),
    "commit_store": MethodAdapter(
        lambda request: (
            values.cache_key_from_proto(request.key),
            request.instance_id,
            request.data,
            request.chunk_start,
            request.chunk_count,
        ),
        lambda result: engine_driven_pb.CommitStoreResponse(success=result),
    ),
    "prepare_retrieve": MethodAdapter(
        lambda request: (
            values.cache_key_from_proto(request.key),
            request.instance_id,
            request.chunk_start,
            request.chunk_count,
        ),
        lambda result: values.prepare_retrieve_response_to_proto(result),
    ),
    "commit_retrieve": MethodAdapter(
        lambda request: (
            values.cache_key_from_proto(request.key),
            request.instance_id,
            request.failed,
        ),
        lambda result: engine_driven_pb.CommitRetrieveResponse(success=result),
    ),
    "server_module_call": MethodAdapter(
        lambda request: (values.server_module_call_request_from_proto(request),),
        lambda result: values.server_module_call_response_to_proto(result),
    ),
    "server_module_affinity_call": MethodAdapter(
        lambda request: (values.server_module_call_request_from_proto(request),),
        lambda result: values.server_module_call_response_to_proto(result),
    ),
    "subscribe_kv_events": MethodAdapter(
        lambda request: (
            request.instance_id,
            request.model_name,
            request.cursor,
            request.max_events,
        ),
        lambda result: values.kv_event_batch_to_proto(result),
    ),
    "register_kv_cache": MethodAdapter(
        lambda request: (
            request.instance_id,
            [values.device_ipc_from_proto(item) for item in request.kv_cache],
            request.model_name,
            request.world_size,
            EngineType(request.engine_type),
            cast(LayoutHints, decode_mapping(request.encoded_layout_hints)),
            [
                values.engine_group_info_from_proto(item)
                for item in request.engine_group_infos
            ],
            values.kv_event_profile_from_proto(request.event_profile)
            if request.HasField("event_profile")
            else None,
            request.chunk_size if request.HasField("chunk_size") else None,
            request.worker_set_id if request.HasField("worker_set_id") else None,
        ),
        lambda result: lmcache_driven_pb.RegisterKvCacheResponse(
            result=values.kv_event_profile_to_proto(result)
            if result is not None
            else None
        ),
    ),
    "unregister_kv_cache": MethodAdapter(
        lambda request: (
            request.instance_id if request.HasField("instance_id") else None,
            request.worker_set_id if request.HasField("worker_set_id") else None,
        ),
        lambda _result: lmcache_driven_pb.UnregisterKvCacheResponse(),
    ),
    "store": MethodAdapter(
        lambda request: (
            values.cache_key_from_proto(request.key),
            request.instance_id,
            [list(item.block_ids) for item in request.gpu_block_ids],
            request.event_ipc_handle,
        ),
        lambda result: lmcache_driven_pb.StoreResponse(
            result=common_pb.EventIpcHandleResult(
                event_ipc_handle=result[0], success=result[1]
            )
        ),
    ),
    "retrieve": MethodAdapter(
        lambda request: (
            values.cache_key_from_proto(request.key),
            request.instance_id,
            [list(item.block_ids) for item in request.gpu_block_ids],
            request.event_ipc_handle,
            request.skip_first_n_tokens,
        ),
        lambda result: lmcache_driven_pb.RetrieveResponse(
            result=common_pb.EventIpcHandleResult(
                event_ipc_handle=result[0], success=result[1]
            )
        ),
    ),
    "lookup": MethodAdapter(
        lambda request: (values.cache_key_from_proto(request.key), request.tp_size),
        lambda _result: lookup_pb.LookupResponse(),
    ),
    "query_prefetch_status": MethodAdapter(
        lambda request: (request.request_id,),
        lambda result: lookup_pb.QueryPrefetchStatusResponse(chunk_count=result),
    ),
    "wait_prefetch_status": MethodAdapter(
        lambda request: (request.request_id, request.timeout),
        lambda result: lookup_pb.WaitPrefetchStatusResponse(chunk_count=result),
    ),
    "free_lookup_locks": MethodAdapter(
        lambda request: (
            values.cache_key_from_proto(request.key),
            request.tp_size,
            tuple((item.start, item.end) for item in request.extra_ranges),
        ),
        lambda _result: lookup_pb.FreeLookupLocksResponse(),
    ),
    "end_session": MethodAdapter(
        lambda request: (request.request_id,),
        lambda _result: lookup_pb.EndSessionResponse(),
    ),
    "list_worker_sets": MethodAdapter(
        lambda _request: (),
        lambda result: management_pb.ListWorkerSetsResponse(worker_set_ids=result),
    ),
    "clear": MethodAdapter(
        lambda request: (request.force,),
        lambda _result: management_pb.ClearResponse(),
    ),
    "get_chunk_size": MethodAdapter(
        lambda _request: (),
        lambda result: management_pb.GetChunkSizeResponse(chunk_size=result),
    ),
    "get_experimental": MethodAdapter(
        lambda _request: (),
        lambda result: management_pb.GetExperimentalResponse(names=result),
    ),
    "noop": MethodAdapter(
        lambda _request: (),
        lambda result: management_pb.NoopResponse(message=result),
    ),
    "ping": MethodAdapter(
        lambda request: (
            request.instance_id if request.HasField("instance_id") else None,
        ),
        lambda result: management_pb.PingResponse(ok=result),
    ),
    "ping_registered": MethodAdapter(
        lambda request: (request.instance_id, request.registration_type),
        lambda result: management_pb.PingRegisteredResponse(registered=result),
    ),
    "report_block_allocation": MethodAdapter(
        lambda request: (
            request.instance_id,
            request.model_name,
            [
                values.block_allocation_record_from_proto(item)
                for item in request.records
            ],
        ),
        lambda _result: management_pb.ReportBlockAllocationResponse(),
    ),
    "report_request_snapshot": MethodAdapter(
        lambda request: (values.request_snapshot_from_proto(request.snapshot),),
        lambda _result: management_pb.ReportRequestSnapshotResponse(),
    ),
    "register_q_cache": MethodAdapter(
        lambda request: (
            request.instance_id,
            [values.device_ipc_from_proto(item) for item in request.kv_cache],
            request.model_name,
            request.world_size,
            EngineType(request.engine_type),
            cast(LayoutHints, decode_mapping(request.encoded_layout_hints)),
            [
                values.engine_group_info_from_proto(item)
                for item in request.engine_group_infos
            ],
            request.chunk_size if request.HasField("chunk_size") else None,
        ),
        lambda _result: qstore_pb.RegisterQCacheResponse(),
    ),
    "unregister_q_cache": MethodAdapter(
        lambda request: (request.instance_id,),
        lambda _result: lmcache_driven_pb.UnregisterKvCacheResponse(),
    ),
    "store_q": MethodAdapter(
        lambda request: (
            values.cache_key_from_proto(request.key),
            request.instance_id,
            [list(item.block_ids) for item in request.gpu_block_ids],
            request.event_ipc_handle,
        ),
        lambda result: lmcache_driven_pb.StoreResponse(
            result=common_pb.EventIpcHandleResult(
                event_ipc_handle=result[0], success=result[1]
            )
        ),
    ),
    "report_q_ring_state": MethodAdapter(
        lambda request: (
            request.instance_id,
            request.worker_id,
            list(request.used_blocks),
            request.num_alloc,
        ),
        lambda _result: qstore_pb.ReportQRingStateResponse(),
    ),
    "get_q_ring": MethodAdapter(
        lambda request: (request.model_name, request.world_size),
        lambda result: qstore_pb.GetQRingResponse(
            result=[values.q_ring_info_to_proto(item) for item in result]
        ),
    ),
    "sdk_retrieve": MethodAdapter(
        lambda request: (
            values.cache_key_from_proto(request.key),
            request.instance_id,
            list(request.object_group_ids),
            list(request.piece_ids),
            request.event_ipc_handle,
        ),
        lambda result: qstore_pb.SDKRetrieveResponse(
            result=common_pb.EventIpcHandleResult(
                event_ipc_handle=result[0], success=result[1]
            )
        ),
    ),
    "sdk_store": MethodAdapter(
        lambda request: (
            values.cache_key_from_proto(request.key),
            request.instance_id,
            list(request.object_group_ids),
            list(request.piece_ids),
            request.event_ipc_handle,
        ),
        lambda result: qstore_pb.SDKStoreResponse(
            result=common_pb.EventIpcHandleResult(
                event_ipc_handle=result[0], success=result[1]
            )
        ),
    ),
    "p2p_lookup_and_lock": MethodAdapter(
        lambda request: (
            [p2p_messages.object_key_from_proto(item) for item in request.keys],
            {
                key: p2p_messages.memory_layout_desc_from_proto(item)
                for key, item in request.group_layout_descs.items()
            },
        ),
        lambda result: p2p_pb.P2pLookupAndLockResponse(task_id=result),
    ),
    "p2p_query_lookup_results": MethodAdapter(
        lambda request: (request.task_id,),
        lambda result: p2p_pb.P2pQueryLookupResultsResponse(
            addresses=p2p_pb.TransferChannelAddressList(
                addresses=[
                    p2p_messages.transfer_address_to_proto(item) for item in result
                ]
            )
            if result is not None
            else None
        ),
    ),
    "p2p_unlock_objects": MethodAdapter(
        lambda request: (
            [p2p_messages.object_key_from_proto(item) for item in request.keys],
        ),
        lambda _result: p2p_pb.P2pUnlockObjectsResponse(),
    ),
    "p2p_reserve_write": MethodAdapter(
        lambda request: (
            [p2p_messages.object_key_from_proto(item) for item in request.keys],
            p2p_messages.memory_layout_desc_from_proto(request.layout_desc),
        ),
        lambda result: p2p_pb.P2pReserveWriteResponse(
            addresses=[p2p_messages.transfer_address_to_proto(item) for item in result]
        ),
    ),
    "p2p_finish_write": MethodAdapter(
        lambda request: (
            [p2p_messages.object_key_from_proto(item) for item in request.keys],
            list(request.succeeded),
        ),
        lambda result: p2p_pb.P2pFinishWriteResponse(committed=result),
    ),
}
