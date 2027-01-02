# SPDX-License-Identifier: Apache-2.0
"""Unit tests for transfer-channel context initialization rollback and logging."""

# Standard
from unittest.mock import patch
import logging
import socket
import sys
import types

# Third Party
import pytest
import zmq

# First Party
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.transfer_channel.impl import nixl_impl
from lmcache.v1.distributed.transfer_channel.impl.mooncake_te_impl import (
    MooncakeTeTransferChannelClient,
    MooncakeTeTransferChannelContext,
)
from lmcache.v1.distributed.transfer_channel.impl.nixl_impl import (
    NixlTransferChannelContext,
)


def _bind_occupied_port() -> tuple[socket.socket, int]:
    """Bind a local TCP port so ZMQ bind on the same address fails."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    return sock, sock.getsockname()[1]


def _make_fake_mooncake_modules(engine_cls: type) -> dict[str, types.ModuleType]:
    pkg = types.ModuleType("mooncake")
    eng = types.ModuleType("mooncake.engine")
    eng.TransferEngine = engine_cls  # type: ignore[attr-defined]
    pkg.engine = eng  # type: ignore[attr-defined]
    return {"mooncake": pkg, "mooncake.engine": eng}


def test_mooncake_register_memory_failure_raises() -> None:
    """A non-zero register_memory() return code fails context creation."""
    events: list[tuple] = []

    class _FakeEngine:
        def initialize(self, host, metadata, protocol, device) -> int:
            events.append(("initialize", host))
            return 0

        def get_rpc_port(self) -> int:
            return 18591

        def register_memory(self, ptr: int, size: int) -> int:
            events.append(("register", ptr, size))
            return -1

        def unregister_memory(self, ptr: int) -> int:
            events.append(("unregister", ptr))
            return 0

    with (
        patch.dict(sys.modules, _make_fake_mooncake_modules(_FakeEngine)),
        pytest.raises(RuntimeError, match="Failed to register mooncake_te L1 memory"),
    ):
        MooncakeTeTransferChannelContext(
            l1_memory_desc=L1MemoryDesc(ptr=0x1000, size=4096, align_bytes=256),
            listen_url="127.0.0.1:0",
            advertise_url="127.0.0.1:0",
        )

    assert events == [("initialize", "127.0.0.1"), ("register", 0x1000, 4096)]


def test_mooncake_server_bind_failure_unregisters_l1_memory() -> None:
    """If binding the ZMQ handshake server fails, L1 memory is unregistered."""
    events: list[tuple] = []

    class _FakeEngine:
        def initialize(self, host, metadata, protocol, device) -> int:
            return 0

        def get_rpc_port(self) -> int:
            return 18591

        def register_memory(self, ptr: int, size: int) -> int:
            events.append(("register", ptr, size))
            return 0

        def unregister_memory(self, ptr: int) -> int:
            events.append(("unregister", ptr))
            return 0

    blocker, port = _bind_occupied_port()
    try:
        with (
            patch.dict(sys.modules, _make_fake_mooncake_modules(_FakeEngine)),
            pytest.raises(zmq.ZMQError),
        ):
            MooncakeTeTransferChannelContext(
                l1_memory_desc=L1MemoryDesc(ptr=0x2000, size=4096, align_bytes=256),
                listen_url=f"127.0.0.1:{port}",
                advertise_url=f"127.0.0.1:{port}",
            )
    finally:
        blocker.close()

    assert events == [("register", 0x2000, 4096), ("unregister", 0x2000)]


def test_mooncake_cached_client_lookup_does_not_log_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Returning an already-registered client must not emit an ERROR log."""

    class _FakeEngine:
        def initialize(self, host, metadata, protocol, device) -> int:
            return 0

        def get_rpc_port(self) -> int:
            return 18591

        def register_memory(self, ptr: int, size: int) -> int:
            return 0

        def unregister_memory(self, ptr: int) -> int:
            return 0

    with patch.dict(sys.modules, _make_fake_mooncake_modules(_FakeEngine)):
        ctx = MooncakeTeTransferChannelContext(
            l1_memory_desc=L1MemoryDesc(ptr=0x3000, size=4096, align_bytes=256),
            listen_url="127.0.0.1:0",
            advertise_url="127.0.0.1:0",
        )
        try:
            client = MooncakeTeTransferChannelClient(
                context=ctx,
                remote_session_id="127.0.0.1:18592",
                remote_buffer_ptr=0x4000,
            )
            ctx.register_client("peer:7600", client)
            caplog.clear()
            with caplog.at_level(logging.ERROR):
                found = ctx.get_transfer_channel_client("peer:7600")
            assert found is client
            assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
        finally:
            ctx.close()


class _FakeNixlAgent:
    """Minimal fake NIXL agent recording registration and cleanup calls."""

    def __init__(self, fail_on_prep_call: int | None = None) -> None:
        self._fail_on_prep_call = fail_on_prep_call
        self._prep_calls = 0
        self.registered: list[object] = []
        self.deregistered: list[object] = []
        self.released_dlists: list[object] = []

    def get_reg_descs(self, descs, mem_type):
        return ("reg", tuple(descs), mem_type)

    def register_memory(self, reg_descs) -> None:
        self.registered.append(reg_descs)

    def deregister_memory(self, reg_descs) -> None:
        self.deregistered.append(reg_descs)

    def get_xfer_descs(self, xfer_list, mem_type):
        return ("xfer", len(xfer_list), mem_type)

    def get_serialized_descs(self, xfer_descs) -> bytes:
        return b"serialized"

    def prep_xfer_dlist(self, agent_name, xfer_descs, mem_type):
        self._prep_calls += 1
        if (
            self._fail_on_prep_call is not None
            and self._prep_calls == self._fail_on_prep_call
        ):
            raise RuntimeError("prep_xfer_dlist failed")
        return ("handle", self._prep_calls)

    def release_dlist_handle(self, handle) -> None:
        self.released_dlists.append(handle)


def test_nixl_register_memory_region_failure_deregisters_cleanly() -> None:
    """A failure after agent.register_memory() rolls back the registration."""
    agent = _FakeNixlAgent(fail_on_prep_call=2)

    with patch.object(
        nixl_impl,
        "_load_nixl",
        return_value=(lambda name, cfg: agent, lambda backends: backends),
    ):
        ctx = NixlTransferChannelContext(
            l1_memory_desc=L1MemoryDesc(ptr=0x1000, size=512, align_bytes=256),
            listen_url="127.0.0.1:0",
            advertise_url="127.0.0.1:0",
        )
        try:
            with pytest.raises(RuntimeError, match="prep_xfer_dlist failed"):
                ctx.register_memory_region(0x5000, 512, device_id=0)

            assert len(agent.registered) == 2
            assert agent.deregistered == [agent.registered[1]]
            assert list(ctx.local_handles.keys()) == [ctx.default_region]
        finally:
            ctx.close()

    assert len(agent.deregistered) == 2
    assert agent.released_dlists == [("handle", 1)]


def test_nixl_server_bind_failure_releases_and_deregisters_l1() -> None:
    """If binding the ZMQ handshake server fails, L1 handle and MR are freed."""
    agent = _FakeNixlAgent()
    blocker, port = _bind_occupied_port()
    try:
        with (
            patch.object(
                nixl_impl,
                "_load_nixl",
                return_value=(lambda name, cfg: agent, lambda backends: backends),
            ),
            pytest.raises(zmq.ZMQError),
        ):
            NixlTransferChannelContext(
                l1_memory_desc=L1MemoryDesc(ptr=0x1000, size=512, align_bytes=256),
                listen_url=f"127.0.0.1:{port}",
                advertise_url=f"127.0.0.1:{port}",
            )
    finally:
        blocker.close()

    assert len(agent.registered) == 1
    assert agent.released_dlists == [("handle", 1)]
    assert agent.deregistered == [agent.registered[0]]
