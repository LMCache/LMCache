# SPDX-License-Identifier: Apache-2.0
"""Request snapshot delivery through the public MP transport and event bus."""

# Standard
from queue import Queue
from typing import cast
from unittest.mock import MagicMock
import socket

# Third Party
import pytest

# First Party
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventBus
from lmcache.v1.multiprocess.custom_types import RequestSnapshot, RequestSnapshotEntry
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.modules.management import ManagementModule
from lmcache.v1.multiprocess.transport.server_factory import create_request_server
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    management_service_pb2 as management_pb,
)

# Test helpers
from tests.v1.multiprocess.transport_test_utils import (
    REQUEST_TRANSPORTS,
    RequestTransport,
    in_process_client,
    request_server_config,
    request_server_url,
)


def _management(bus: EventBus) -> ManagementModule:
    """Build the reporting module with an isolated event bus and no cache engine."""
    context = MagicMock(spec=MPCacheServerContext)
    context.event_bus = bus
    return ManagementModule(context)


def _request(snapshot: RequestSnapshot) -> management_pb.ReportRequestSnapshotRequest:
    return management_pb.ReportRequestSnapshotRequest(
        snapshot=management_pb.RequestSnapshot(
            scheduler_id=snapshot.scheduler_id,
            sequence=snapshot.sequence,
            model_name=snapshot.model_name,
            scheduling_policy=snapshot.scheduling_policy,
            requests=[
                management_pb.RequestSnapshotEntry(
                    request_id=entry.request_id,
                    token_ids=entry.token_ids,
                    priority=entry.priority,
                    arrival_time=entry.arrival_time,
                    status=entry.status,
                )
                for entry in snapshot.requests
            ],
        )
    )


@pytest.mark.parametrize("request_transport", REQUEST_TRANSPORTS)
@pytest.mark.parametrize(
    "requests",
    [
        (),
        (
            RequestSnapshotEntry("a", (11, 12), -2, 12.5, "WAITING"),
            RequestSnapshotEntry("b", (21,), 4, 13.25, "PREEMPTED"),
        ),
    ],
    ids=["empty", "active"],
)
def test_request_snapshot_reaches_subscriber(
    request_transport: RequestTransport,
    requests: tuple[RequestSnapshotEntry, ...],
) -> None:
    """Both transports preserve copied fields and deliver empty observations."""
    bus = EventBus()
    received: Queue[Event] = Queue()
    bus.subscribe(EventType.MP_REQUEST_SNAPSHOT, received.put)
    module = _management(bus)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = cast(int, sock.getsockname()[1])
    url = request_server_url(request_transport, port)
    server = create_request_server(
        [module], request_server_config(request_transport, url)
    )
    bus.start()
    server.start()
    client = RequestClientFactory.create(url)
    try:
        snapshot = RequestSnapshot("scheduler-a", 3, "model", "priority", requests)
        assert client.report_request_snapshot(_request(snapshot)).result(timeout=5) == (
            management_pb.ReportRequestSnapshotResponse()
        )
        event = received.get(timeout=5)
        assert event.event_type is EventType.MP_REQUEST_SNAPSHOT
        assert event.metadata == {"snapshot": snapshot}
    finally:
        client.close()
        server.close()
        bus.stop()
        module.close()


def test_request_snapshot_without_subscribers_is_not_queued() -> None:
    """Reporting has no event queue cost when no consumer is registered."""
    bus = EventBus()
    module = _management(bus)

    in_process_client(module).report_request_snapshot(
        _request(RequestSnapshot("scheduler-a", 3, "model", "priority", ()))
    ).result()

    assert bus.queue_depth() == 0
