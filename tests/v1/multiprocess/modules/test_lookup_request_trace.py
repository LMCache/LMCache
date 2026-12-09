# SPDX-License-Identifier: Apache-2.0
"""The ``MP_LOOKUP`` event carries the lookup key's prompt token ids."""

# Standard
from unittest.mock import MagicMock

# First Party
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    lookup_service_pb2 as lookup_pb,
)
from lmcache.v1.transport.grpc.messages import cache_key_to_proto

TOKEN_IDS = (11, 22, 33)


def test_lookup_event_carries_key_token_ids():
    """The handler attaches the key's token ids, unpacked."""
    ctx = MagicMock()
    ctx.default_chunk_size = 256
    ctx.event_bus.has_subscribers.side_effect = (
        lambda event_type: event_type is EventType.MP_LOOKUP
    )
    ctx.layout_desc_registry.find.return_value = MagicMock(dtypes=[], shapes=[])
    ctx.layout_desc_registry.find_attn_desc.return_value = AttnWindowDesc(
        num_chunks_in_sw=[-1], world_size=1
    )
    ctx.layout_desc_registry.find_group_layout_descs.return_value = {}
    token_hasher = MagicMock()
    token_hasher.compute_packed_chunk_hashes.return_value = [b"h"]
    ctx.layout_desc_registry.get_chunk_size.return_value = 256
    ctx.layout_desc_registry.get_token_hasher.return_value = token_hasher
    key = IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_ids=TOKEN_IDS,
        start=0,
        end=0,
        request_id="req-1",
    )

    LookupModule(ctx).lookup(
        lookup_pb.LookupRequest(key=cache_key_to_proto(key), tp_size=1)
    )

    (event,) = [
        call.args[0]
        for call in ctx.event_bus.publish.call_args_list
        if call.args[0].event_type is EventType.MP_LOOKUP
    ]
    assert event.metadata["token_ids"] == list(TOKEN_IDS)
