# SPDX-License-Identifier: Apache-2.0
"""Missing-registration responses for LMCache-driven GPU transfers."""

# Standard
from typing import Any
from unittest.mock import MagicMock

# Third Party
import pytest

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    lmcache_driven_service_pb2 as lmcache_driven_pb,
)
from lmcache.v1.transport.grpc.messages import block_ids_to_proto, cache_key_to_proto


def _cache_key(
    *,
    world_size: int,
    worker_id: int | None,
    request_id: str,
    start: int = 0,
    end: int = 4,
) -> IPCCacheServerKey:
    return IPCCacheServerKey.from_token_ids(
        model_name="test-model",
        world_size=world_size,
        worker_id=worker_id,
        token_ids=(1, 2, 3, 4),
        start=start,
        end=end,
        request_id=request_id,
    )


@pytest.mark.parametrize("method_name", ["store", "retrieve"])
def test_missing_registration_returns_terminal_false(method_name: str) -> None:
    """An absent context returns an event-free response instead of raising.

    The blocking-handler exception path does not send an error response.
    Returning a normal response therefore ensures the caller's future reaches
    a terminal state during the restart-before-registration window. The empty
    handle indicates that the server submitted no device work.
    """
    module = LMCacheDrivenTransferModule.__new__(LMCacheDrivenTransferModule)
    module.get_and_touch_context_entry = MagicMock(  # type: ignore[method-assign]
        return_value=None
    )
    module._ctx = MagicMock()
    producer_event = b"worker-producer-event"
    key = _cache_key(world_size=1, worker_id=0, request_id="request")

    fields: dict[str, Any] = dict(
        key=cache_key_to_proto(key),
        instance_id=42,
        gpu_block_ids=block_ids_to_proto([[0]]),
        event_ipc_handle=producer_event,
    )
    if method_name == "store":
        reply = module.store(lmcache_driven_pb.StoreRequest(**fields))
    else:
        reply = module.retrieve(
            lmcache_driven_pb.RetrieveRequest(**fields, skip_first_n_tokens=0)
        )

    # RETRIEVE answers through a Deferred, completed here before it returns.
    if method_name == "retrieve":
        reply = reply.result()
    assert (reply.result.event_ipc_handle, reply.result.success) == (b"", False)
    module.get_and_touch_context_entry.assert_called_once_with(42)
