# SPDX-License-Identifier: Apache-2.0
"""Convert worker and SDK values at the protobuf boundary."""

# First Party
from lmcache.v1.common.custom_types import (
    BlockAllocationRecord,
    CBMatchResult,
    CBUnifiedLookupResult,
    GroupLayout,
    IPCCacheServerKey,
    KVEventBatch,
    KVEventProfile,
    KVEventRecord,
    PrepareRetrieveResponse,
    PrepareStoreResponse,
    RegisterEngineDrivenContextPayload,
    RegisterEngineDrivenContextResponse,
    RequestSnapshot,
    RequestSnapshotEntry,
)
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper
from lmcache.v1.transport.grpc._proto_gen import common_pb2 as common_pb
from lmcache.v1.transport.grpc._proto_gen.worker import blend_service_pb2 as blend_pb
from lmcache.v1.transport.grpc._proto_gen.worker import (
    engine_driven_service_pb2 as engine_driven_pb,
)
from lmcache.v1.transport.grpc._proto_gen.worker import (
    extension_service_pb2 as extension_pb,
)
from lmcache.v1.transport.grpc._proto_gen.worker import (
    kv_event_service_pb2 as kv_event_pb,
)
from lmcache.v1.transport.grpc._proto_gen.worker import (
    management_service_pb2 as management_pb,
)
from lmcache.v1.transport.grpc._proto_gen.worker import qstore_service_pb2 as qstore_pb
from lmcache.v1.transport.grpc.metadata import decode_mapping, encode_mapping
from lmcache.v1.transport.qstore import QRingInfo
from lmcache.v1.transport.server_module import (
    ServerModuleCallRequest,
    ServerModuleCallResponse,
)


def block_allocation_record_from_proto(
    value: management_pb.BlockAllocationRecord,
) -> BlockAllocationRecord:
    """Convert the block allocation record from protobuf."""
    return BlockAllocationRecord(
        req_id=value.req_id,
        new_block_ids=list(value.new_block_ids),
        new_token_ids=list(value.new_token_ids),
    )


def block_allocation_record_to_proto(
    value: BlockAllocationRecord,
) -> management_pb.BlockAllocationRecord:
    """Convert the block allocation record to protobuf."""
    return management_pb.BlockAllocationRecord(
        req_id=value.req_id,
        new_block_ids=value.new_block_ids,
        new_token_ids=value.new_token_ids,
    )


def cache_key_from_proto(value: common_pb.IpcCacheServerKey) -> IPCCacheServerKey:
    """Convert the cache key from protobuf."""
    return IPCCacheServerKey(
        model_name=value.model_name,
        world_size=value.world_size,
        worker_id=value.worker_id if value.HasField("worker_id") else None,
        token_bytes=value.token_bytes,
        start=value.start,
        end=value.end,
        request_id=value.request_id,
        cache_salt=value.cache_salt,
        request_configs=decode_mapping(value.encoded_request_configs)
        if value.HasField("encoded_request_configs")
        else None,
        chunk_hashes=value.chunk_hashes,
    )


def cache_key_to_proto(value: IPCCacheServerKey) -> common_pb.IpcCacheServerKey:
    """Convert the cache key to protobuf."""
    return common_pb.IpcCacheServerKey(
        model_name=value.model_name,
        world_size=value.world_size,
        worker_id=value.worker_id,
        token_bytes=value.token_bytes,
        start=value.start,
        end=value.end,
        request_id=value.request_id,
        cache_salt=value.cache_salt,
        encoded_request_configs=encode_mapping(value.request_configs)
        if value.request_configs is not None
        else None,
        chunk_hashes=value.chunk_hashes,
    )


def cb_lookup_payload_from_proto(
    value: blend_pb.CbUnifiedLookupPayload,
) -> CBUnifiedLookupResult:
    """Convert the cb lookup payload from protobuf."""
    return CBUnifiedLookupResult(
        prefix_coverage_tokens=value.prefix_coverage_tokens,
        non_prefix_segments=[
            cb_match_from_proto(item) for item in value.non_prefix_segments
        ],
        segmented_prefix_segments=[
            cb_match_from_proto(item) for item in value.segmented_prefix_segments
        ],
    )


def cb_lookup_payload_to_proto(
    value: CBUnifiedLookupResult,
) -> blend_pb.CbUnifiedLookupPayload:
    """Convert the cb lookup payload to protobuf."""
    return blend_pb.CbUnifiedLookupPayload(
        prefix_coverage_tokens=value.prefix_coverage_tokens,
        non_prefix_segments=[
            cb_match_to_proto(item) for item in value.non_prefix_segments
        ],
        segmented_prefix_segments=[
            cb_match_to_proto(item) for item in value.segmented_prefix_segments
        ],
    )


def cb_match_from_proto(value: blend_pb.CbMatchResult) -> CBMatchResult:
    """Convert the cb match from protobuf."""
    return CBMatchResult(
        old_st=value.old_st,
        old_ed=value.old_ed,
        cur_st=value.cur_st,
        cur_ed=value.cur_ed,
        hash=value.hash,
    )


def cb_match_to_proto(value: CBMatchResult) -> blend_pb.CbMatchResult:
    """Convert the cb match to protobuf."""
    return blend_pb.CbMatchResult(
        old_st=value.old_st,
        old_ed=value.old_ed,
        cur_st=value.cur_st,
        cur_ed=value.cur_ed,
        hash=value.hash,
    )


def device_ipc_from_proto(value: common_pb.DeviceIpcWrapper) -> DeviceIPCWrapper:
    """Convert the device ipc from protobuf."""
    return DeviceIPCWrapper.Deserialize(value.descriptor_payload)


def device_ipc_to_proto(value: DeviceIPCWrapper) -> common_pb.DeviceIpcWrapper:
    """Convert the device ipc to protobuf."""
    return common_pb.DeviceIpcWrapper(
        descriptor_payload=DeviceIPCWrapper.Serialize(value),
    )


def engine_context_request_from_proto(
    value: engine_driven_pb.RegisterKvCacheEngineDrivenContextRequest,
) -> RegisterEngineDrivenContextPayload:
    """Convert the engine context request from protobuf."""
    return RegisterEngineDrivenContextPayload(
        instance_id=value.instance_id,
        model_name=value.model_name,
        world_size=value.world_size,
        block_size=value.block_size,
        num_layers=value.num_layers,
        hidden_dim_size=value.hidden_dim_size,
        dtype_str=value.dtype_str,
        use_mla=value.use_mla,
        chunk_size=value.chunk_size,
        num_physical_slots=value.num_physical_slots,
        group_layouts=[group_layout_from_proto(item) for item in value.group_layouts],
        worker_set_id=value.worker_set_id if value.HasField("worker_set_id") else None,
    )


def engine_context_request_to_proto(
    value: RegisterEngineDrivenContextPayload,
) -> engine_driven_pb.RegisterKvCacheEngineDrivenContextRequest:
    """Convert the engine context request to protobuf."""
    return engine_driven_pb.RegisterKvCacheEngineDrivenContextRequest(
        instance_id=value.instance_id,
        model_name=value.model_name,
        world_size=value.world_size,
        block_size=value.block_size,
        num_layers=value.num_layers,
        hidden_dim_size=value.hidden_dim_size,
        dtype_str=value.dtype_str,
        use_mla=value.use_mla,
        chunk_size=value.chunk_size,
        num_physical_slots=value.num_physical_slots,
        group_layouts=[group_layout_to_proto(item) for item in value.group_layouts],
        worker_set_id=value.worker_set_id,
    )


def engine_context_response_from_proto(
    value: engine_driven_pb.RegisterKvCacheEngineDrivenContextResponse,
) -> RegisterEngineDrivenContextResponse:
    """Convert the engine context response from protobuf."""
    return RegisterEngineDrivenContextResponse(
        shm_name=value.shm_name,
        pool_size=value.pool_size,
        null_block_id=value.null_block_id,
    )


def engine_context_response_to_proto(
    value: RegisterEngineDrivenContextResponse,
) -> engine_driven_pb.RegisterKvCacheEngineDrivenContextResponse:
    """Convert the engine context response to protobuf."""
    return engine_driven_pb.RegisterKvCacheEngineDrivenContextResponse(
        shm_name=value.shm_name,
        pool_size=value.pool_size,
        null_block_id=value.null_block_id,
    )


def engine_group_info_from_proto(value: common_pb.EngineGroupInfo) -> EngineGroupInfo:
    """Convert the engine group info from protobuf."""
    return EngineGroupInfo(
        engine_group_id=value.engine_group_id,
        layer_indices=tuple(value.layer_indices),
        tokens_per_block=value.tokens_per_block,
        sw_size_tokens=value.sw_size_tokens,
        extra_object_group_tag=value.extra_object_group_tag,
        recurrent_state=value.recurrent_state,
        tp_replicas=value.tp_replicas,
        dcp_shards=value.dcp_shards,
    )


def engine_group_info_to_proto(value: EngineGroupInfo) -> common_pb.EngineGroupInfo:
    """Convert the engine group info to protobuf."""
    return common_pb.EngineGroupInfo(
        engine_group_id=value.engine_group_id,
        layer_indices=value.layer_indices,
        tokens_per_block=value.tokens_per_block,
        sw_size_tokens=value.sw_size_tokens,
        extra_object_group_tag=value.extra_object_group_tag,
        recurrent_state=value.recurrent_state,
        tp_replicas=value.tp_replicas,
        dcp_shards=value.dcp_shards,
    )


def group_layout_from_proto(value: engine_driven_pb.GroupLayout) -> GroupLayout:
    """Convert the group layout from protobuf."""
    return GroupLayout(
        num_layers=value.num_layers,
        hidden_dim_size=value.hidden_dim_size,
        dtype_str=value.dtype_str,
        tokens_per_block=value.tokens_per_block,
        num_physical_slots=value.num_physical_slots,
        window_tokens=value.window_tokens,
        kv_size=value.kv_size,
        window_chunks=value.window_chunks,
        recurrent=value.recurrent,
    )


def group_layout_to_proto(value: GroupLayout) -> engine_driven_pb.GroupLayout:
    """Convert the group layout to protobuf."""
    return engine_driven_pb.GroupLayout(
        num_layers=value.num_layers,
        hidden_dim_size=value.hidden_dim_size,
        dtype_str=value.dtype_str,
        tokens_per_block=value.tokens_per_block,
        num_physical_slots=value.num_physical_slots,
        window_tokens=value.window_tokens,
        kv_size=value.kv_size,
        window_chunks=value.window_chunks,
        recurrent=value.recurrent,
    )


def kv_event_batch_from_proto(value: kv_event_pb.KVEventBatch) -> KVEventBatch:
    """Convert the kv event batch from protobuf."""
    return KVEventBatch(
        enabled=value.enabled,
        incarnation=value.incarnation,
        next_cursor=value.next_cursor,
        lost=value.lost,
        events=[kv_event_record_from_proto(item) for item in value.events],
    )


def kv_event_batch_to_proto(value: KVEventBatch) -> kv_event_pb.KVEventBatch:
    """Convert the kv event batch to protobuf."""
    return kv_event_pb.KVEventBatch(
        enabled=value.enabled,
        incarnation=value.incarnation,
        next_cursor=value.next_cursor,
        lost=value.lost,
        events=[kv_event_record_to_proto(item) for item in value.events],
    )


def kv_event_profile_from_proto(value: common_pb.KVEventProfile) -> KVEventProfile:
    """Convert the kv event profile from protobuf."""
    return KVEventProfile(
        profile_id=value.profile_id,
        block_size=value.block_size,
    )


def kv_event_profile_to_proto(value: KVEventProfile) -> common_pb.KVEventProfile:
    """Convert the kv event profile to protobuf."""
    return common_pb.KVEventProfile(
        profile_id=value.profile_id,
        block_size=value.block_size,
    )


def kv_event_record_from_proto(value: kv_event_pb.KVEventRecord) -> KVEventRecord:
    """Convert the kv event record from protobuf."""
    return KVEventRecord(
        seq=value.seq,
        kind=value.kind,
        medium=value.medium,
        model_name=value.model_name,
        block_hashes=list(value.block_hashes),
        parent_block_hash=value.parent_block_hash
        if value.HasField("parent_block_hash")
        else None,
        token_ids=list(value.token_ids),
    )


def kv_event_record_to_proto(value: KVEventRecord) -> kv_event_pb.KVEventRecord:
    """Convert the kv event record to protobuf."""
    return kv_event_pb.KVEventRecord(
        seq=value.seq,
        kind=value.kind,
        medium=value.medium,
        model_name=value.model_name,
        block_hashes=value.block_hashes,
        parent_block_hash=value.parent_block_hash,
        token_ids=value.token_ids,
    )


def prepare_retrieve_response_from_proto(
    value: engine_driven_pb.PrepareRetrieveResponse,
) -> PrepareRetrieveResponse:
    """Convert the prepare retrieve response from protobuf."""
    return PrepareRetrieveResponse(
        success=value.success,
        data=value.data,
        context=decode_mapping(value.encoded_context),
    )


def prepare_retrieve_response_to_proto(
    value: PrepareRetrieveResponse,
) -> engine_driven_pb.PrepareRetrieveResponse:
    """Convert the prepare retrieve response to protobuf."""
    return engine_driven_pb.PrepareRetrieveResponse(
        success=value.success,
        data=value.data,
        encoded_context=encode_mapping(value.context),
    )


def prepare_store_response_from_proto(
    value: engine_driven_pb.PrepareStoreResponse,
) -> PrepareStoreResponse:
    """Convert the prepare store response from protobuf."""
    return PrepareStoreResponse(
        context=decode_mapping(value.encoded_context),
    )


def prepare_store_response_to_proto(
    value: PrepareStoreResponse,
) -> engine_driven_pb.PrepareStoreResponse:
    """Convert the prepare store response to protobuf."""
    return engine_driven_pb.PrepareStoreResponse(
        encoded_context=encode_mapping(value.context),
    )


def q_ring_info_from_proto(value: qstore_pb.QRingInfo) -> QRingInfo:
    """Convert the q ring info from protobuf."""
    return QRingInfo(
        instance_id=value.instance_id,
        worker_id=value.worker_id,
        q_caches=[device_ipc_from_proto(item) for item in value.q_caches],
        used_blocks=list(value.used_blocks),
        num_alloc=value.num_alloc,
    )


def q_ring_info_to_proto(value: QRingInfo) -> qstore_pb.QRingInfo:
    """Convert the q ring info to protobuf."""
    return qstore_pb.QRingInfo(
        instance_id=value.instance_id,
        worker_id=value.worker_id,
        q_caches=[device_ipc_to_proto(item) for item in value.q_caches],
        used_blocks=value.used_blocks,
        num_alloc=value.num_alloc,
    )


def request_snapshot_entry_from_proto(
    value: management_pb.RequestSnapshotEntry,
) -> RequestSnapshotEntry:
    """Convert the request snapshot entry from protobuf."""
    return RequestSnapshotEntry(
        request_id=value.request_id,
        token_ids=tuple(value.token_ids),
        priority=value.priority,
        arrival_time=value.arrival_time,
        status=value.status,
    )


def request_snapshot_entry_to_proto(
    value: RequestSnapshotEntry,
) -> management_pb.RequestSnapshotEntry:
    """Convert the request snapshot entry to protobuf."""
    return management_pb.RequestSnapshotEntry(
        request_id=value.request_id,
        token_ids=value.token_ids,
        priority=value.priority,
        arrival_time=value.arrival_time,
        status=value.status,
    )


def request_snapshot_from_proto(
    value: management_pb.RequestSnapshot,
) -> RequestSnapshot:
    """Convert the request snapshot from protobuf."""
    return RequestSnapshot(
        scheduler_id=value.scheduler_id,
        sequence=value.sequence,
        model_name=value.model_name,
        scheduling_policy=value.scheduling_policy,
        requests=tuple(
            request_snapshot_entry_from_proto(item) for item in value.requests
        ),
    )


def request_snapshot_to_proto(value: RequestSnapshot) -> management_pb.RequestSnapshot:
    """Convert the request snapshot to protobuf."""
    return management_pb.RequestSnapshot(
        scheduler_id=value.scheduler_id,
        sequence=value.sequence,
        model_name=value.model_name,
        scheduling_policy=value.scheduling_policy,
        requests=[request_snapshot_entry_to_proto(item) for item in value.requests],
    )


def server_module_call_request_from_proto(
    value: extension_pb.ServerModuleCallRequest,
) -> ServerModuleCallRequest:
    """Convert the server module call request from protobuf."""
    return ServerModuleCallRequest(
        method=value.method,
        payload=value.payload,
    )


def server_module_call_request_to_proto(
    value: ServerModuleCallRequest,
) -> extension_pb.ServerModuleCallRequest:
    """Convert the server module call request to protobuf."""
    return extension_pb.ServerModuleCallRequest(
        method=value.method,
        payload=value.payload,
    )


def server_module_call_response_from_proto(
    value: extension_pb.ServerModuleCallResponse,
) -> ServerModuleCallResponse:
    """Convert the server module call response from protobuf."""
    return ServerModuleCallResponse(
        success=value.success,
        payload=value.payload,
        error=value.error,
    )


def server_module_call_response_to_proto(
    value: ServerModuleCallResponse,
) -> extension_pb.ServerModuleCallResponse:
    """Convert the server module call response to protobuf."""
    return extension_pb.ServerModuleCallResponse(
        success=value.success,
        payload=value.payload,
        error=value.error,
    )
