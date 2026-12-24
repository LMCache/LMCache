# SPDX-License-Identifier: Apache-2.0
"""Tests for real memory orchestrator processes and their client."""

# Standard
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import cast
from unittest.mock import Mock
import logging
import socket

# Third Party
import grpc
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKeyIdentity
from lmcache.v1.memory_orchestrator._proto_gen import memory_orchestrator_pb2 as pb2
from lmcache.v1.memory_orchestrator._proto_gen.memory_orchestrator_pb2_grpc import (
    MemoryOrchestratorStub,
    add_MemoryOrchestratorServicer_to_server,
)
from lmcache.v1.memory_orchestrator.api import (
    DEFAULT_LAYOUT_FINGERPRINT,
    CloseResult,
    DeleteStatus,
    OrchestratorUnavailableError,
    ReadRequest,
    ReadStatus,
    RegionContract,
    RegionFencedError,
    RegisterResult,
    RequestRejectedError,
    TokenStatus,
    WireLayout,
    WireObjectKey,
    WriteRequest,
    WriteStatus,
)
from lmcache.v1.memory_orchestrator.client import MemoryOrchestratorClient
from lmcache.v1.memory_orchestrator.server import OrchestratorConfig, parse_args, serve
from lmcache.v1.memory_orchestrator.service import OrchestratorServicer
from lmcache.v1.memory_orchestrator.state import RegionState
from lmcache.v1.transport.grpc._proto_gen import common_pb2
from lmcache.v1.transport.grpc._proto_gen.cache_server.p2p import p2p_service_pb2
from tests.v1.memory_orchestrator.harness import (
    REGION_ID,
    STARTUP_TIMEOUT_S,
    Orchestrator,
    free_port,
    spawn_orchestrator,
)

ALIGN = 4096
CAPACITY = 1024 * ALIGN
MAX_BATCH = 4
MODE = "software_fenced"
LAYOUT = WireLayout(shapes=((2, 8),), dtypes=("bfloat16",))


def _spawn(state_dir: Path, log_path: Path) -> Orchestrator:
    """Start an orchestrator with this module's settings, without waiting."""
    return spawn_orchestrator(
        state_dir,
        capacity_bytes=CAPACITY,
        alignment_bytes=ALIGN,
        visibility_mode=MODE,
        max_batch_entries=MAX_BATCH,
        log_path=log_path,
    )


def register(client: MemoryOrchestratorClient) -> RegisterResult:
    """Register ``client`` with this module's layout, capacity and mode."""
    return client.register(
        layout_fingerprint=DEFAULT_LAYOUT_FINGERPRINT,
        mapped_bytes=CAPACITY,
        visibility_mode=MODE,
    )


def connect(orchestrator: Orchestrator, client_id: str) -> MemoryOrchestratorClient:
    """Return a client registered with ``orchestrator``."""
    client = MemoryOrchestratorClient(orchestrator.endpoint, REGION_ID, client_id)
    register(client)
    return client


def key(name: str) -> WireObjectKey:
    """Return the key of the object named ``name``."""
    return WireObjectKey(
        identity=ObjectKeyIdentity(
            chunk_hash=name.encode(), model_name="model", kv_rank=0
        )
    )


def write(name: str, payload_bytes: int = ALIGN) -> WriteRequest:
    """Return a write request for the object named ``name``."""
    return WriteRequest(key=key(name), payload_bytes=payload_bytes, layout=LAYOUT)


def raw_reserve_write(
    client: MemoryOrchestratorClient, names: list[str]
) -> pb2.ReserveWriteRequest:
    """Return a ReserveWrite request in ``client``'s name with a fixed request id."""
    return pb2.ReserveWriteRequest(
        env=pb2.Envelope(
            region_id=REGION_ID,
            expected_region_epoch=client.region_epoch,
            client_id=client.client_id,
            client_incarnation=client.client_incarnation,
            request_id=1 << 40,  # far above any id the client itself allocates
        ),
        entries=[
            pb2.WriteEntry(
                key=p2p_service_pb2.ObjectKey(
                    identity=common_pb2.ObjectKeyIdentity(
                        chunk_hash=name.encode(), model_name="model"
                    )
                ),
                payload_bytes=ALIGN,
                layout=p2p_service_pb2.MemoryLayoutDesc(
                    shapes=[p2p_service_pb2.TensorShape(dims=[2, 8])],
                    dtypes=["bfloat16"],
                ),
            )
            for name in names
        ],
    )


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Orchestrator]:
    """One orchestrator for the tests that only need a running region."""
    root = tmp_path_factory.mktemp("shared-orchestrator")
    orchestrator = _spawn(root / "state", root / "orchestrator.log")
    orchestrator.wait_for_marker()
    yield orchestrator
    orchestrator.kill()


@pytest.fixture
def clients(
    shared: Orchestrator,
) -> Iterator[Callable[[str], MemoryOrchestratorClient]]:
    """Registers clients with the shared orchestrator; closes them after."""
    opened: list[MemoryOrchestratorClient] = []

    def open_client(client_id: str) -> MemoryOrchestratorClient:
        client = connect(shared, client_id)
        opened.append(client)
        return client

    yield open_client
    for client in opened:
        client.close()


@pytest.fixture
def spawn(tmp_path: Path) -> Iterator[Callable[[Path], Orchestrator]]:
    """Starts orchestrators on a given state dir; kills them after the test."""
    spawned: list[Orchestrator] = []

    def start(state_dir: Path) -> Orchestrator:
        orchestrator = _spawn(state_dir, tmp_path / f"orchestrator-{len(spawned)}.log")
        spawned.append(orchestrator)
        return orchestrator

    yield start
    for orchestrator in spawned:
        orchestrator.kill()


def test_write_finish_read_flow_in_split_batches(clients):
    writer = clients("mp-writer")
    reader = clients("mp-reader")
    assert writer.describe_region() == RegionContract(
        REGION_ID,
        writer.region_epoch,
        CAPACITY,
        ALIGN,
        DEFAULT_LAYOUT_FINGERPRINT,
        MODE,
        MAX_BATCH,
        False,
    )
    # More entries than one RPC may carry, so the client splits every call below.
    names = [f"flow-{i}" for i in range(2 * MAX_BATCH + 2)]
    count = len(names)

    grants = writer.reserve_write([write(n, 100 + i) for i, n in enumerate(names)])
    assert [g.status for g in grants] == [WriteStatus.WRITE_GRANTED] * count
    offsets = [g.handle.offset for g in grants]
    assert offsets == sorted(set(offsets))
    assert all(offset % ALIGN == 0 for offset in offsets)
    assert {g.handle.length for g in grants} == {ALIGN}
    busy = reader.reserve_read([ReadRequest(key(name), 1) for name in names])
    assert [r.status for r in busy] == [ReadStatus.BUSY_WRITING] * count

    assert writer.finish_write([g.token for g in grants]) == [TokenStatus.OK] * count
    reads = reader.reserve_read([ReadRequest(key(n), 2) for n in [*names, "absent"]])
    assert [r.status for r in reads[:count]] == [ReadStatus.READ_GRANTED] * count
    assert reads[count].status is ReadStatus.MISS
    for i, (grant, granted) in enumerate(zip(grants, reads[:count], strict=True)):
        assert granted.handle == grant.handle
        assert granted.layout == LAYOUT
        assert granted.payload_bytes == 100 + i
        assert len(granted.leases) == 2

    leases = [lease for granted in reads for lease in granted.leases]
    leased = reader.usage().read_leases
    assert reader.finish_read(leases) == [TokenStatus.OK] * 2 * count
    assert reader.finish_read(leases[:1]) == [TokenStatus.OK]
    assert reader.usage().read_leases == leased - 2 * count
    again = reader.reserve_write([write(name, 100 + i) for i, name in enumerate(names)])
    assert [g.status for g in again] == [WriteStatus.EXISTS_VALID] * count


def test_delete_objects_and_published_in_split_batches(clients):
    writer = clients("mp-deleter")
    reader = clients("mp-delete-reader")
    names = [f"delete-{i}" for i in range(MAX_BATCH + 2)]
    tokens = [g.token for g in writer.reserve_write([write(name) for name in names])]
    assert writer.finish_write(tokens) == [TokenStatus.OK] * len(names)
    pending = writer.reserve_write([write("delete-pending")])[0]
    leases = list(reader.reserve_read([ReadRequest(key(names[0]), 1)])[0].leases)
    allocated = reader.usage().allocated_bytes
    statuses = reader.delete_objects(
        [key(name) for name in names[:-1]] + [key("delete-pending"), key("absent")]
    )
    deleted = [DeleteStatus.DELETED] * (len(names) - 1)
    assert statuses == [*deleted, DeleteStatus.BUSY_WRITING, DeleteStatus.MISS]
    assert reader.finish_read(leases) == [TokenStatus.OK]
    assert writer.finish_write([pending.token]) == [TokenStatus.OK]
    # Only the writer's own committed objects go; extents are never reclaimed.
    assert reader.delete_published() == 0
    assert writer.delete_published() == 2
    found = reader.reserve_read([ReadRequest(key(name), 1) for name in names])
    assert {r.status for r in found} == {ReadStatus.MISS}
    assert reader.usage().allocated_bytes == allocated


def test_repeated_request_id_replays_or_rejects(shared, clients):
    client = clients("mp-replay")
    request = raw_reserve_write(client, ["replay-0", "replay-1"])
    with grpc.insecure_channel(shared.endpoint) as channel:
        stub = MemoryOrchestratorStub(channel)
        first = stub.ReserveWrite(request, timeout=5)
        allocated = client.usage().allocated_bytes
        # The same request again gets the recorded reply and allocates nothing.
        second = stub.ReserveWrite(request, timeout=5)
        assert second == first
        assert [g.status for g in first.grants] == [pb2.WriteGrant.WRITE_GRANTED] * 2
        assert client.usage().allocated_bytes == allocated
        # The same request id with another payload is refused.
        with pytest.raises(grpc.RpcError) as excinfo:
            stub.ReserveWrite(raw_reserve_write(client, ["replay-2"]), timeout=5)
        assert excinfo.value.code() is grpc.StatusCode.ALREADY_EXISTS
    assert client.usage().allocated_bytes == allocated
    # The replayed tokens are the live ones.
    assert client.finish_write([g.token for g in second.grants]) == [TokenStatus.OK] * 2


@pytest.mark.parametrize("operation", ["write", "read"])
@pytest.mark.parametrize(
    ("field_name", "field_value"),
    [
        ("model_name", "bad@model"),
        ("object_group_id", -1),
        ("cache_salt", "bad/salt"),
        ("cache_salt", "x" * 129),
    ],
    ids=["model-name", "group-id", "salt-character", "salt-length"],
)
def test_invalid_wire_key_rejects_entire_batch(
    shared: Orchestrator,
    clients: Callable[[str], MemoryOrchestratorClient],
    operation: str,
    field_name: str,
    field_value: str | int,
) -> None:
    client = clients("mp-invalid-key")
    valid_name = f"validation-{operation}-{field_name}-{field_value}"
    request = raw_reserve_write(client, [valid_name, "invalid"])
    setattr(request.entries[1].key.identity, field_name, field_value)
    if operation == "read":
        grant = client.reserve_write([write(valid_name)])[0]
        assert grant.token is not None
        client.finish_write([grant.token])
    before = client.usage()
    with grpc.insecure_channel(shared.endpoint) as channel:
        stub = MemoryOrchestratorStub(channel)
        with pytest.raises(grpc.RpcError) as excinfo:
            if operation == "write":
                stub.ReserveWrite(request, timeout=5)
            else:
                stub.ReserveRead(
                    pb2.ReserveReadRequest(
                        env=request.env,
                        entries=[
                            pb2.ReadEntry(key=e.key, reader_count=1)
                            for e in request.entries
                        ],
                    ),
                    timeout=5,
                )
        assert excinfo.value.code() is grpc.StatusCode.INVALID_ARGUMENT
    assert client.usage() == before


@pytest.mark.parametrize("lost_replies", [1, 3])
def test_write_reply_loss_and_expiry(
    monkeypatch: pytest.MonkeyPatch, lost_replies: int
) -> None:
    clock = Mock(return_value=100.0)
    monkeypatch.setattr("lmcache.v1.memory_orchestrator.state.monotonic", clock)
    state = RegionState(
        REGION_ID,
        CAPACITY,
        ALIGN,
        DEFAULT_LAYOUT_FINGERPRINT,
        MODE,
        MAX_BATCH,
        region_epoch=1,
        reset_required=False,
        write_ttl_seconds=1.0,
    )
    requests: list[pb2.ReserveWriteRequest] = []

    class LosingReplyServicer(OrchestratorServicer):
        def ReserveWrite(
            self, request: pb2.ReserveWriteRequest, context: grpc.ServicerContext
        ) -> pb2.ReserveWriteReply:
            """Drop replies after the production handler records the reservation."""
            reply = super().ReserveWrite(request, context)
            if request.env.client_id == "writer":
                requests.append(request)
                if len(requests) <= lost_replies:
                    context.abort(grpc.StatusCode.UNAVAILABLE, "injected reply loss")
            return reply

    with ThreadPoolExecutor(max_workers=2) as executor:
        server = grpc.server(executor)
        add_MemoryOrchestratorServicer_to_server(LosingReplyServicer(state), server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        writer = MemoryOrchestratorClient(f"127.0.0.1:{port}", REGION_ID, "writer")
        peer = MemoryOrchestratorClient(f"127.0.0.1:{port}", REGION_ID, "peer")
        try:
            register(writer)
            register(peer)
            if lost_replies == 3:
                with pytest.raises(OrchestratorUnavailableError):
                    writer.reserve_write([write("lost")])
            else:
                assert (
                    writer.reserve_write([write("lost")])[0].status
                    is WriteStatus.WRITE_GRANTED
                )
            assert len(requests) == min(lost_replies + 1, 3)
            assert len({r.env.request_id for r in requests}) == 1
            assert peer.usage().allocated_bytes == ALIGN
            assert (
                peer.reserve_write([write("lost")])[0].status
                is WriteStatus.BUSY_WRITING
            )
            clock.return_value = 101.0
            new = peer.reserve_write([write("lost")])[0]
            assert new.status is WriteStatus.WRITE_GRANTED
            assert new.handle is not None and new.handle.offset == ALIGN
            # Replaying an expired grant must not let it commit a replacement.
            with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
                old = MemoryOrchestratorStub(channel).ReserveWrite(
                    requests[0], timeout=5
                )
            assert old.grants[0].handle.offset == 0
            assert writer.finish_write([old.grants[0].token]) == [
                TokenStatus.STALE_TOKEN
            ]
            assert writer.close() == CloseResult(0, 0)
            assert new.token is not None
            assert peer.finish_write([new.token]) == [TokenStatus.OK]
            assert peer.usage().consumed == 1
        finally:
            writer.close()
            peer.close()
            server.stop(0).wait()


def test_failed_split_batch_rolls_back_the_earlier_rpcs(clients):
    client = clients("mp-partial")
    names = [f"partial-{i}" for i in range(MAX_BATCH)]
    before = client.usage()
    with pytest.raises(RequestRejectedError) as excinfo:
        client.reserve_write([write(name) for name in names] + [write("partial-x", 0)])
    assert excinfo.value.code == "INVALID_ARGUMENT"
    assert client.usage().consumed == before.consumed + MAX_BATCH
    grants = client.reserve_write([write(name) for name in names])
    assert [g.status for g in grants] == [WriteStatus.WRITE_GRANTED] * MAX_BATCH

    client.finish_write([g.token for g in grants])
    with pytest.raises(RequestRejectedError) as excinfo:
        client.reserve_read(
            [ReadRequest(key(name), 1) for name in names] + [ReadRequest(key("x"), 0)]
        )
    assert excinfo.value.code == "INVALID_ARGUMENT"
    assert client.usage().read_leases == before.read_leases


@pytest.mark.parametrize(
    ("invalid_payload_bytes", "expected_error"),
    [
        (-1, ValueError),
        (1 << 64, ValueError),
        ("invalid", TypeError),
        (None, RequestRejectedError),
    ],
)
def test_split_write_encoding_failure_rolls_back_earlier_grants(
    clients: Callable[[str], MemoryOrchestratorClient],
    invalid_payload_bytes: int | str | None,
    expected_error: type[Exception],
) -> None:
    """A rejected write batch must not leave earlier split batches pending."""
    client = clients(f"mp-write-encoding-{invalid_payload_bytes}")
    names = [f"write-encoding-{invalid_payload_bytes}-{i}" for i in range(MAX_BATCH)]
    before = client.usage()
    with pytest.raises(expected_error):
        client.reserve_write(
            [write(name) for name in names]
            + [write("invalid", cast(int, invalid_payload_bytes))]
        )
    after = client.usage()
    assert after.writing == before.writing
    assert after.consumed == before.consumed + MAX_BATCH
    grants = client.reserve_write([write(name) for name in names])
    assert [grant.status for grant in grants] == [WriteStatus.WRITE_GRANTED] * MAX_BATCH


@pytest.mark.parametrize(
    ("invalid_reader_count", "expected_error"),
    [
        (-1, ValueError),
        (1 << 32, ValueError),
        ("invalid", TypeError),
        (None, RequestRejectedError),
    ],
)
def test_split_read_encoding_failure_releases_earlier_leases(
    clients: Callable[[str], MemoryOrchestratorClient],
    invalid_reader_count: int | str | None,
    expected_error: type[Exception],
) -> None:
    """A rejected read batch must release leases from earlier split batches."""
    client = clients(f"mp-read-encoding-{invalid_reader_count}")
    names = [f"read-encoding-{invalid_reader_count}-{i}" for i in range(MAX_BATCH)]
    grants = client.reserve_write([write(name) for name in names])
    for grant in grants:
        assert grant.token is not None
        assert client.finish_write([grant.token]) == [TokenStatus.OK]
    before = client.usage()
    with pytest.raises(expected_error):
        client.reserve_read(
            [ReadRequest(key(name), 1) for name in names]
            + [ReadRequest(key("invalid"), cast(int, invalid_reader_count))]
        )
    assert client.usage().read_leases == before.read_leases


def test_close_client_retires_writes(clients):
    closer = clients("mp-closer")
    observer = clients("mp-observer")
    committed = closer.reserve_write([write("close-valid")])[0]
    closer.finish_write([committed.token])
    closer.reserve_read([ReadRequest(key("close-valid"), 1)])
    busy = closer.reserve_write([write("close-busy")])[0]
    blocked = observer.reserve_write([write("close-busy")])[0]
    assert blocked.status is WriteStatus.BUSY_WRITING
    before = observer.usage()

    assert closer.close() == CloseResult(aborted_writes=1, released_leases=1)
    assert closer.close() is None
    after = observer.usage()
    assert after.consumed == before.consumed + 1
    assert after.read_leases == before.read_leases - 1
    assert after.clients == before.clients - 1
    regrant = observer.reserve_write([write("close-busy")])[0]
    assert regrant.status is WriteStatus.WRITE_GRANTED
    assert regrant.handle.offset > busy.handle.offset


@contextmanager
def _inproc_server(
    servicer_cls: type[OrchestratorServicer] = OrchestratorServicer,
) -> Iterator[tuple[RegionState, str]]:
    state = RegionState(
        REGION_ID,
        CAPACITY,
        ALIGN,
        DEFAULT_LAYOUT_FINGERPRINT,
        MODE,
        MAX_BATCH,
        region_epoch=1,
        reset_required=False,
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        server = grpc.server(executor)
        add_MemoryOrchestratorServicer_to_server(servicer_cls(state), server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        try:
            yield state, f"127.0.0.1:{port}"
        finally:
            server.stop(0).wait()


def test_close_client_reply_loss_replays_recorded_reply(
    caplog: pytest.LogCaptureFixture,
) -> None:
    requests: list[pb2.Envelope] = []

    class LosingCloseReplyServicer(OrchestratorServicer):
        def CloseClient(
            self, request: pb2.Envelope, context: grpc.ServicerContext
        ) -> pb2.CloseClientReply:
            reply = super().CloseClient(request, context)
            if request.client_id == "closer":
                requests.append(request)
                if len(requests) == 1:
                    context.abort(grpc.StatusCode.UNAVAILABLE, "injected reply loss")
            return reply

    with _inproc_server(LosingCloseReplyServicer) as (_, endpoint):
        closer = MemoryOrchestratorClient(endpoint, REGION_ID, "closer")
        observer = MemoryOrchestratorClient(endpoint, REGION_ID, "observer")
        try:
            register(closer)
            register(observer)
            committed = closer.reserve_write([write("close-retry-valid")])[0]
            assert committed.token is not None
            closer.finish_write([committed.token])
            closer.reserve_read([ReadRequest(key("close-retry-valid"), 1)])
            closer.reserve_write([write("close-retry-busy")])

            caplog.clear()
            with caplog.at_level(
                logging.ERROR, logger="lmcache.v1.memory_orchestrator"
            ):
                result = closer.close()

            assert result == CloseResult(aborted_writes=1, released_leases=1)
            assert (
                len(requests) == 2 and requests[0].request_id == requests[1].request_id
            )
            assert not caplog.records
            usage = observer.usage()
            assert (usage.clients, usage.writing, usage.read_leases) == (1, 0, 0)
        finally:
            closer.close()
            observer.close()


def test_close_client_replay_validation_and_cache_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "lmcache.v1.memory_orchestrator.service._CLOSED_REPLY_CACHE_SIZE", 2
    )

    def env(client_id: str = "c1", request_id: int = 2, epoch: int = 1) -> pb2.Envelope:
        return pb2.Envelope(
            region_id=REGION_ID,
            expected_region_epoch=epoch,
            client_id=client_id,
            client_incarnation=1,
            request_id=request_id,
        )

    def assert_rpc_error(call: Callable[[], object], code: grpc.StatusCode) -> None:
        with pytest.raises(grpc.RpcError) as excinfo:
            call()
        assert excinfo.value.code() is code

    with _inproc_server() as (state, endpoint), grpc.insecure_channel(endpoint) as ch:
        stub = MemoryOrchestratorStub(ch)

        def register_raw(client_id: str) -> None:
            stub.RegisterClient(
                pb2.RegisterClientRequest(
                    env=env(client_id, request_id=1),
                    layout_fingerprint=DEFAULT_LAYOUT_FINGERPRINT,
                    mapped_bytes=CAPACITY,
                    visibility_mode=MODE,
                ),
                timeout=5,
            )

        register_raw("c1")
        close_env = env("c1", request_id=2)
        first = stub.CloseClient(close_env, timeout=5)
        assert stub.CloseClient(close_env, timeout=5) == first

        assert_rpc_error(
            lambda: stub.CloseClient(env("c1", request_id=2, epoch=2), timeout=5),
            grpc.StatusCode.ALREADY_EXISTS,
        )
        assert_rpc_error(
            lambda: stub.CloseClient(env("c1", request_id=3), timeout=5),
            grpc.StatusCode.FAILED_PRECONDITION,
        )
        assert_rpc_error(
            lambda: stub.DeletePublished(close_env, timeout=5),
            grpc.StatusCode.FAILED_PRECONDITION,
        )

        # Re-registering clears cached close reply; two more closes evict c1 (size 2).
        register_raw("c1")
        assert state.registered_clients() == 1
        assert stub.CloseClient(close_env, timeout=5) == first
        assert state.registered_clients() == 0

        for cid in ("c2", "c3"):
            register_raw(cid)
            stub.CloseClient(env(cid, request_id=2), timeout=5)
        assert_rpc_error(
            lambda: stub.CloseClient(close_env, timeout=5),
            grpc.StatusCode.FAILED_PRECONDITION,
        )


def test_new_incarnation_fences_the_previous_client(shared):
    old = connect(shared, "mp-restarted")
    grant = old.reserve_write([write("restart-busy")])[0]

    new = MemoryOrchestratorClient(shared.endpoint, REGION_ID, "mp-restarted")
    assert register(new) == RegisterResult(
        region_epoch=old.region_epoch, retired_writes=1, released_leases=0
    )
    with pytest.raises(RegionFencedError) as excinfo:
        old.finish_write([grant.token])
    assert excinfo.value.reset_required is False
    assert "client not registered" in str(excinfo.value)
    assert new.finish_write([grant.token]) == [TokenStatus.STALE_TOKEN]
    assert new.close() == CloseResult(aborted_writes=0, released_leases=0)
    assert old.close() is None  # the retired client's refusal is logged, not raised


def test_wrong_region_is_fenced(shared):
    client = MemoryOrchestratorClient(shared.endpoint, "pool-other", "mp-lost")
    with pytest.raises(RegionFencedError) as excinfo:
        client.describe_region()
    assert excinfo.value.reset_required is False
    assert client.close() is None


def test_client_connects_directly_when_a_proxy_is_set(shared, monkeypatch):
    monkeypatch.setenv("grpc_proxy", "http://127.0.0.1:1")
    monkeypatch.delenv("no_grpc_proxy", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    client = MemoryOrchestratorClient(shared.endpoint, REGION_ID, "mp-proxied")
    assert register(client).region_epoch == client.region_epoch
    client.close()


def test_unreachable_orchestrator_raises_unavailable():
    endpoint = f"127.0.0.1:{free_port()}"
    client = MemoryOrchestratorClient(
        endpoint, REGION_ID, "mp-alone", rpc_timeout_s=1.0, max_attempts=2
    )
    # Empty batches send nothing, so they succeed even without a server.
    assert client.reserve_write([]) == []
    assert client.finish_read([]) == []
    with pytest.raises(OrchestratorUnavailableError):
        client.describe_region()
    assert client.close() is None


def test_bind_failure_leaves_no_startup_marker(tmp_path: Path) -> None:
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        config = parse_args(
            [
                "--region-id",
                REGION_ID,
                "--capacity-bytes",
                str(CAPACITY),
                "--alignment",
                str(ALIGN),
                "--state-dir",
                str(tmp_path),
                "--listen",
                f"127.0.0.1:{occupied.getsockname()[1]}",
            ]
        )
        with pytest.raises(RuntimeError, match="Failed to bind"):
            serve(config)
    assert not (tmp_path / f"{REGION_ID}.marker").exists()


def test_second_orchestrator_on_the_same_state_dir_exits_2(shared, spawn):
    second = spawn(shared.state_dir)
    assert second.process.wait(timeout=STARTUP_TIMEOUT_S) == 2
    assert shared.marker()["pid"] == shared.process.pid
    assert str(shared.process.pid) in second.log()


@pytest.mark.parametrize(
    "marker_text",
    [
        '{"region_id": "pool-test", "hostname": "elsewhere", "pid": 1, '
        '"region_epoch": 1, "endpoint": "10.0.0.9:7700", "started_at": "", '
        '"reset_required": false}',
        '{"pid": 1, "hostname": "elsewhere", "endpoint": "10.0.0.9:7700"}',
        "not json",
    ],
    ids=["another-host", "incomplete", "unreadable"],
)
def test_marker_of_another_host_or_unreadable_marker_is_refused(
    spawn, tmp_path, marker_text
):
    (tmp_path / f"{REGION_ID}.marker").write_text(marker_text)
    refused = spawn(tmp_path)
    assert refused.process.wait(timeout=STARTUP_TIMEOUT_S) == 2
    assert refused.marker_path.read_text() == marker_text


def test_restart_after_kill_requires_reset(spawn, tmp_path):
    first = spawn(tmp_path / "state")
    first.wait_for_marker()
    grant = connect(first, "mp-crash").reserve_write([write("crash-busy")])[0]
    assert grant.status is WriteStatus.WRITE_GRANTED
    # Reap it too: a zombie still counts as a live pid.
    first.kill()

    second = spawn(first.state_dir)
    second.wait_for_marker()
    assert second.marker()["reset_required"] is True
    fresh = MemoryOrchestratorClient(second.endpoint, REGION_ID, "mp-crash")
    assert fresh.describe_region().reset_required is True
    with pytest.raises(RegionFencedError) as excinfo:
        register(fresh)
    assert excinfo.value.reset_required is True
    with pytest.raises(RegionFencedError) as excinfo:
        fresh.reserve_write([write("crash-busy")])
    assert excinfo.value.reset_required is True
    assert fresh.close() is None

    # A clean stop keeps the marker: the region still needs an offline reset.
    assert second.stop() == 0
    assert second.marker_path.exists()


def test_graceful_stop_removes_the_marker_unless_clients_remain(spawn, tmp_path):
    idle = spawn(tmp_path / "idle")
    lingering = spawn(tmp_path / "lingering")
    idle.wait_for_marker()
    lingering.wait_for_marker()
    client = connect(idle, "mp-graceful")
    assert client.close() == CloseResult(aborted_writes=0, released_leases=0)
    connect(lingering, "mp-lingering")

    assert idle.stop() == 0
    assert not idle.marker_path.exists()
    assert lingering.stop() == 0
    assert lingering.marker_path.exists()
    assert "clients are still registered" in lingering.log()


def test_parse_args_defaults_and_capacity_rounding(tmp_path):
    required = ["--region-id", "r", "--state-dir", str(tmp_path)]
    assert parse_args([*required, "--capacity-gb", "1.001"]) == OrchestratorConfig(
        region_id="r",
        capacity_bytes=1 << 30,
        alignment_bytes=2 << 20,
        layout_fingerprint=DEFAULT_LAYOUT_FINGERPRINT,
        visibility_mode="software_fenced",
        max_batch_entries=4096,
        listen="0.0.0.0:7700",
        state_dir=tmp_path,
        max_workers=16,
        write_ttl_seconds=600.0,
    )
    config = parse_args(
        [*required, "--capacity-bytes", str(10 * ALIGN + 5), "--alignment", "4k"]
        + ["--layout-fingerprint", "custom", "--visibility-mode", "coherent"]
        + ["--listen", "[::]:0", "--write-ttl-seconds", "12.5"]
    )
    assert config.capacity_bytes == 10 * ALIGN
    assert config.alignment_bytes == ALIGN
    assert config.layout_fingerprint == b"custom"
    assert config.visibility_mode == "coherent"
    assert config.listen == "[::]:0"
    assert config.write_ttl_seconds == 12.5


@pytest.mark.parametrize(
    "extra",
    [
        ["--capacity-gb", "1"],  # both capacity flags
        ["--alignment", "3000"],  # not a power of two
        ["--alignment", "2X"],  # bad size suffix
        ["--capacity-bytes", "4095", "--alignment", "4K"],  # below the alignment
        ["--listen", "7700"],  # no host
        ["--region-id", "../escape"],  # would leave the state dir
        ["--max-batch-entries", "0"],  # not positive
        ["--write-ttl-seconds", "0"],
        ["--write-ttl-seconds", "-1"],
        ["--write-ttl-seconds", "nan"],
        ["--write-ttl-seconds", "inf"],
    ],
)
def test_parse_args_rejects_invalid_flags(tmp_path, extra):
    argv = ["--region-id", "r", "--capacity-bytes", str(CAPACITY)]
    with pytest.raises(SystemExit) as excinfo:
        parse_args([*argv, "--state-dir", str(tmp_path), *extra])
    assert excinfo.value.code == 2
