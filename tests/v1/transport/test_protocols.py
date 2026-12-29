# SPDX-License-Identifier: Apache-2.0
"""Tests for descriptor-driven multiprocess RPC discovery."""

# First Party
from lmcache.v1.common.custom_types import (
    IPCCacheServerKey,
    KVEventBatch,
    PrefetchStatus,
)
from lmcache.v1.transport.grpc.descriptors import (
    client_method_name,
    iter_methods,
)
from lmcache.v1.transport.rpc import get_rpc_spec, get_rpc_specs
from lmcache.v1.transport.server_module import (
    ServerModuleCallRequest,
    ServerModuleCallResponse,
)


def test_request_contract_matches_generated_grpc_methods() -> None:
    descriptor_operations = {
        client_method_name(method.name) for _binding, method in iter_methods()
    }
    assert set(get_rpc_specs()) == descriptor_operations


def test_rpc_types_come_from_request_client_annotations() -> None:
    lookup = get_rpc_spec("lookup")
    assert lookup.payload_types == (IPCCacheServerKey, int, str | None, bool)
    key = IPCCacheServerKey.from_token_ids("m", 1, None, ())
    assert lookup.bind_payloads((key, 1), {}) == (key, 1, None, False)
    assert lookup.bind_payloads((key, 1), {"return_status": True}) == (
        key,
        1,
        None,
        True,
    )
    assert lookup.response_type == (PrefetchStatus | None)

    query = get_rpc_spec("query_prefetch_status")
    assert query.payload_types == (str,)
    assert query.response_type is PrefetchStatus
    assert "query_prefetch_status_detail" not in get_rpc_specs()

    clear = get_rpc_spec("clear")
    assert clear.payload_types == (bool,)
    assert clear.bind_payloads((), {}) == (False,)
    assert clear.bind_payloads((), {"force": True}) == (True,)
    assert clear.response_type is type(None)

    stream = get_rpc_spec("subscribe_kv_events")
    assert stream.payload_types == (int, str, int, int)
    assert stream.response_type is KVEventBatch
    assert stream.streaming

    module_affinity = get_rpc_spec("server_module_affinity_call")
    assert module_affinity.payload_types == (ServerModuleCallRequest,)
    assert module_affinity.response_type is ServerModuleCallResponse
    assert not module_affinity.streaming
