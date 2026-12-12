# SPDX-License-Identifier: Apache-2.0
"""Nixl-backed implementation of the transfer channel abstraction."""

# Standard
from typing import TYPE_CHECKING, Optional, TypeVar, Union
import importlib
import itertools
import threading
import uuid

# Third Party
import msgspec
import zmq

# First Party
from lmcache.v1.common.errors import LMCacheTimeoutError
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.transfer_channel.api import (
    TransferChannelAddress,
    TransferChannelTransferResult,
)
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.transfer_channel.abstract import (
    TransferChannelClient,
    TransferChannelContext,
    TransferChannelServer,
)
from lmcache.v1.distributed.transfer_channel.factory import (
    register_transfer_channel_factory,
)

if TYPE_CHECKING:
    # Third Party
    from nixl._api import nixl_agent, nixl_agent_config
    from nixl._bindings import nixlRegDList, nixlXferDList

logger = init_logger(__name__)

# Timeout for each blocking recv during the client handshake. Without it a
# misconfigured/unreachable server url would block the connecting thread
# forever. Hard-coded for now.
_HANDSHAKE_TIMEOUT_MS = 60_000

# Bumped whenever the handshake messages change, so peers on either side of
# the change fail the first stage with a clear error instead of misreading the
# second. Peers that predate the field count as version 0.
_HANDSHAKE_PROTOCOL_VERSION = 2


############################################################
# Helper functions
############################################################
def _load_nixl() -> tuple["nixl_agent", "nixl_agent_config"]:
    """Import the nixl Python bindings, tolerating the cuXX-suffixed packages."""
    last_err: Optional[Exception] = None
    for modname in ("nixl._api", "nixl_cu12._api", "nixl_cu13._api"):
        try:
            mod = importlib.import_module(modname)
            return mod.nixl_agent, mod.nixl_agent_config
        except ImportError as err:  # noqa: PERF203
            last_err = err
    raise RuntimeError(
        "NIXL is not available (tried nixl._api, nixl_cu12._api, nixl_cu13._api)"
    ) from last_err


def _parse_url(url: str) -> tuple[str, int]:
    """Parse a ``host:port`` (optionally ``tcp://host:port``) into (host, port)."""
    stripped = url.split("://", 1)[-1]
    host, _, port = stripped.rpartition(":")
    if not host or not port:
        raise ValueError(f"Invalid transfer channel url: {url!r} (expected host:port)")
    return host, int(port)


def _version_mismatch_message(peer_version: int, who: str) -> str:
    """Describe a handshake protocol mismatch for logs and errors."""
    return (
        f"Transfer channel protocol mismatch: {who} speaks version "
        f"{peer_version}, this side speaks {_HANDSHAKE_PROTOCOL_VERSION}. "
        f"Run the same LMCache version on both peers."
    )


############################################################
# Handshake messages (msgspec, tagged union)
############################################################
class HandshakeMsgBase(msgspec.Struct, tag=True):
    pass


class InitReq(HandshakeMsgBase):
    agent_name: str
    agent_meta: bytes
    # Peers before the field existed decode as version 0.
    protocol_version: int = 0


class InitResp(HandshakeMsgBase):
    agent_name: str
    agent_meta: bytes
    protocol_version: int = 0


class MemRegReq(HandshakeMsgBase):
    sender_agent_name: str
    sender_advertise_url: str
    l1_base_ptr: int


class MemRegResp(HandshakeMsgBase):
    l1_base_ptr: int


class ErrorResp(HandshakeMsgBase):
    message: str


HandshakeMsg = Union[InitReq, InitResp, MemRegReq, MemRegResp, ErrorResp]
_ReplyT = TypeVar("_ReplyT", InitResp, MemRegResp)


############################################################
# Client
############################################################
class NixlTransferChannelClient(TransferChannelClient):
    def __init__(
        self,
        context: "NixlTransferChannelContext",
        remote_agent_name: str,
        remote_l1_base_ptr: int,
    ):
        self._ctx = context
        self._remote_agent_name = remote_agent_name
        self._remote_l1_base_ptr = remote_l1_base_ptr

        self._task_counter = 0
        # task_id -> (xfer_handle, remote_addresses)
        self._tasks: dict[int, tuple] = {}
        self._lock = threading.Lock()

    def submit_read(
        self,
        local_addresses: list[TransferChannelAddress],
        remote_addresses: list[TransferChannelAddress],
        local_region: int | None = None,
    ) -> int:
        """Submit a read transfer from the remote addresses to the local addresses.

        Args:
            local_addresses: The local addresses to read into.
            remote_addresses: The remote addresses to read from.
            local_region: Region to read into; None means L1.

        Returns:
            A unique task ID for this transfer.
        """
        return self._submit_transfer(
            "READ", local_addresses, remote_addresses, local_region
        )

    def submit_write(
        self,
        local_addresses: list[TransferChannelAddress],
        remote_addresses: list[TransferChannelAddress],
    ) -> int:
        """Submit a write transfer from the local addresses to the remote addresses.

        Args:
            local_addresses: The local addresses to send from.
            remote_addresses: The remote addresses to write into.

        Returns:
            A unique task ID for this transfer.
        """
        return self._submit_transfer("WRITE", local_addresses, remote_addresses)

    def query_status(self, task_id: int) -> TransferChannelTransferResult:
        """Query the status of a previously submitted read or write.

        Args:
            task_id: The ID of the transfer task to query.

        Returns:
            A TransferChannelTransferResult indicating whether the transfer is
            finished and which objects succeeded (if finished).

        Raises:
            KeyError: ``task_id`` is unknown or was already reported finished.
        """
        with self._lock:
            if task_id not in self._tasks:
                raise KeyError(f"Unknown transfer task id: {task_id}")
            handle, remote_addresses = self._tasks[task_id]

        status = self._ctx.agent.check_xfer_state(handle)
        if status == "PROC":
            return TransferChannelTransferResult(finished=False, succeeded_mask=[])

        # Terminal state (DONE or ERR): release the handle and report.
        with self._lock:
            self._tasks.pop(task_id, None)
        self._ctx.agent.release_xfer_handle(handle)

        if status == "DONE":
            return TransferChannelTransferResult(
                finished=True, succeeded_mask=[True] * len(remote_addresses)
            )

        # status == "ERR" (or any unexpected state): finished but nothing succeeded.
        return TransferChannelTransferResult(
            finished=True, succeeded_mask=[False] * len(remote_addresses)
        )

    def cancel(self, task_id: int) -> bool:
        """Try to stop a task; see the base class.

        Releasing an active nixl transfer asks nixl to cancel it, and raises
        while it cannot be cancelled yet.

        Args:
            task_id: The ID of the transfer task to stop.

        Returns:
            True once the transfer is stopped and released; False while it is
            still running.

        Raises:
            KeyError: ``task_id`` is unknown or was already reported finished.
        """
        with self._lock:
            if task_id not in self._tasks:
                raise KeyError(f"Unknown transfer task id: {task_id}")
            handle = self._tasks[task_id][0]
        try:
            self._ctx.agent.release_xfer_handle(handle)
        except Exception:  # noqa: BLE001 - nixl raises while the transfer runs
            return False
        with self._lock:
            self._tasks.pop(task_id, None)
        return True

    def close(self) -> None:
        """
        Close the transfer channel, releasing any pending tasks.

        Note:
            This function does not send any notifications to the server side. The
            server-side teardown needs to be done by other ways (if needed).
        """
        with self._lock:
            tasks = list(self._tasks.values())
            self._tasks.clear()
        for handle, _ in tasks:
            try:
                self._ctx.agent.release_xfer_handle(handle)
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass

    def _submit_transfer(
        self,
        operation: str,
        local_addresses: list[TransferChannelAddress],
        remote_addresses: list[TransferChannelAddress],
        local_region: int | None = None,
    ) -> int:
        """Submit one batched transfer and return its task id.

        Args:
            operation: ``"READ"`` (remote to local) or ``"WRITE"`` (local to
                remote).
            local_addresses: The local addresses of the transfer.
            remote_addresses: The remote addresses of the transfer.
            local_region: Local region of the transfer; None means L1.

        Raises:
            ValueError: The two address lists differ in length.
        """
        if len(local_addresses) != len(remote_addresses):
            raise ValueError(
                "local_addresses and remote_addresses must have equal length "
                f"({len(local_addresses)} != {len(remote_addresses)})"
            )

        if local_region is None:
            local_region = self._ctx.default_region
        # One descriptor per object, built per transfer: a prepped list would
        # need one descriptor per alignment page of the whole region, which
        # makes the handshake and each submit cost scale with bytes.
        agent = self._ctx.agent
        local_descs = self._ctx.get_local_xfer_descs(local_region, local_addresses)
        remote_descs = agent.get_xfer_descs(
            [
                (self._remote_l1_base_ptr + a.offset, a.size, 0)
                for a in remote_addresses
            ],
            "cpu",
        )
        with self._ctx.remote_md_lock:
            handle = agent.initialize_xfer(
                operation, local_descs, remote_descs, self._remote_agent_name
            )
        agent.transfer(handle)

        with self._lock:
            task_id = self._task_counter
            self._task_counter += 1
            self._tasks[task_id] = (handle, list(remote_addresses))
        return task_id


############################################################
# Server
############################################################
class NixlTransferChannelServer(TransferChannelServer):
    """
    Note:
        The server uses a ZMQ REP socket for the metadata handshake.
        It's not using the LMCache request transport because we think that's an overkill
        and we don't want to register the transfer-channel specific
        functions into the global LMCache request transport.
    """

    def __init__(
        self,
        listen_url: str,
        advertise_url: str,
        l1_memory_desc: L1MemoryDesc,
        context: "NixlTransferChannelContext",
    ) -> None:
        self._ctx = context
        self._listen_url = listen_url
        self._advertise_url = advertise_url
        self._l1_memory_desc = l1_memory_desc

        self._running = True
        self._socket = self._ctx.zmq_context.socket(zmq.REP)
        self._socket.setsockopt(zmq.LINGER, 0)
        host, port = _parse_url(listen_url)
        self._socket.bind(f"tcp://{host}:{port}")

        self._thread = threading.Thread(
            target=self._serve_loop, name="tc-nixl-server", daemon=True
        )
        self._thread.start()

    def _serve_loop(self) -> None:
        poller = zmq.Poller()
        poller.register(self._socket, zmq.POLLIN)
        while self._running:
            try:
                events = dict(poller.poll(timeout=1000))  # ms
                if self._socket not in events:
                    continue
                req_bytes = self._socket.recv()
            except Exception:  # noqa: BLE001
                if self._running:
                    logger.exception("Error in transfer channel server loop")
                continue
            # A REP socket accepts no request until it replies to this one, so
            # every received request gets a reply, an error one if handling
            # fails; otherwise one bad request blocks every later handshake.
            try:
                req = msgspec.msgpack.decode(req_bytes, type=HandshakeMsg)
                resp_bytes = msgspec.msgpack.encode(self._handle_msg(req))
            except Exception as err:  # noqa: BLE001
                logger.exception("Rejected a transfer channel handshake request")
                resp_bytes = msgspec.msgpack.encode(
                    ErrorResp(message=f"{type(err).__name__}: {err}")
                )
            try:
                self._socket.send(resp_bytes)
            except Exception:  # noqa: BLE001
                if self._running:
                    logger.exception("Error in transfer channel server loop")

    def _handle_msg(self, req: HandshakeMsg) -> HandshakeMsg:
        agent = self._ctx.agent
        if isinstance(req, InitReq):
            if req.protocol_version != _HANDSHAKE_PROTOCOL_VERSION:
                message = _version_mismatch_message(
                    req.protocol_version, f"dialing agent {req.agent_name!r}"
                )
                logger.warning("%s", message)
                return ErrorResp(message=message)
            # Learn the connecting peer's agent (idempotent on repeat).
            with self._ctx.remote_md_lock:
                agent.add_remote_agent(req.agent_meta)
            return InitResp(
                agent_name=self._ctx.agent_name,
                agent_meta=agent.get_agent_metadata(),
                protocol_version=_HANDSHAKE_PROTOCOL_VERSION,
            )
        elif isinstance(req, MemRegReq):
            # A server restarted between the two stages never loaded the
            # sender's agent, so a client cached here could never transfer.
            with self._ctx.remote_md_lock:
                known = agent.check_remote_metadata(req.sender_agent_name)
            if not known:
                raise ValueError(
                    f"Unknown agent {req.sender_agent_name!r}; redo the handshake"
                )
            self._ctx.register_client(
                key=req.sender_advertise_url,
                client=NixlTransferChannelClient(
                    context=self._ctx,
                    remote_agent_name=req.sender_agent_name,
                    remote_l1_base_ptr=req.l1_base_ptr,
                ),
            )
            return MemRegResp(l1_base_ptr=self._ctx.l1_base_ptr)
        else:
            raise ValueError(f"Unexpected handshake message: {type(req)}")

    def close(self) -> None:
        """
        Close the transfer channel server, stopping the serve loop and
        closing the socket.
        """
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=5)
        self._socket.close(linger=0)


############################################################
# Context
############################################################
class NixlTransferChannelContext(TransferChannelContext):
    """Owns the single nixl agent, the registered L1 buffer, and support
    the address translation.
    """

    def __init__(
        self,
        l1_memory_desc: L1MemoryDesc,
        listen_url: str,
        advertise_url: str,
        backends: Optional[list[str]] = None,
    ) -> None:
        """
        Creates the transfer channel context using nixl.

        Args:
            l1_memory_desc: The description of the local L1 memory buffer to register.
            listen_url: The URL to listen on for incoming connections.
            advertise_url: The URL to advertise to peers for them to connect to us.
            backends: Optional list of nixl backends to use (e.g., ["UCX"])
        """
        nixl_agent, nixl_agent_config = _load_nixl()

        self._l1_memory_desc = l1_memory_desc
        self.l1_base_ptr = l1_memory_desc.ptr
        self._align = l1_memory_desc.align_bytes
        self.listen_url = listen_url
        self.advertise_url = advertise_url
        backends = backends if backends else ["UCX"]

        self.agent_name = str(uuid.uuid4())
        self.agent = nixl_agent(self.agent_name, nixl_agent_config(backends=backends))
        # Transfers resolve the remote agent's metadata and the local
        # registrations on every submit, from the prefetch and store threads,
        # while the handshake can add a remote agent and a caller can register
        # a region at any time. The agent runs without internal locking, so
        # this lock serializes those calls.
        self.remote_md_lock = threading.Lock()

        # Local regions by id. L1 is registered first and is the only one
        # peers see.
        self._region_sizes: dict[int, int] = {}
        self._reg_descs: dict[int, "nixlRegDList"] = {}
        # Region id -> (base pointer, nixl memory type, device id).
        self._region_bases: dict[int, tuple[int, str, int]] = {}
        self._region_ids = itertools.count()
        self.default_region = self.register_memory_region(
            l1_memory_desc.ptr, l1_memory_desc.size
        )

        self.zmq_context = zmq.Context.instance()

        # Clients keyed by the peer's advertised url. Populated either actively
        # (we dialed the peer) or reactively (the peer connected to our server).
        self._clients: dict[str, NixlTransferChannelClient] = {}
        self._lock = threading.Lock()

        # Exactly one server per context, bound eagerly at construction.
        self._server = NixlTransferChannelServer(
            listen_url=listen_url,
            advertise_url=advertise_url,
            l1_memory_desc=l1_memory_desc,
            context=self,
        )

    ############################################################
    # Address translation
    ############################################################
    def get_transfer_channel_address(
        self,
        lmcache_addresses: list[tuple[int, int]],
        region: int | None = None,
    ) -> list[TransferChannelAddress]:
        """
        Validate the given LMCache addresses (offset, size) against the
        registered L1 memory region and convert it to TransferChannelAddress

        Args:
            lmcache_addresses: List of (offset, size) tuples representing the LMCache
                addresses.
            region: Region the offsets are in; None means L1.

        Returns:
            A list of TransferChannelAddress corresponding to the given LMCache
            addresses.
        """
        size = self._region_sizes[self.default_region if region is None else region]
        out = []
        for offset, obj_size in lmcache_addresses:
            if offset < 0 or offset + obj_size > size:
                raise ValueError(
                    f"Object [{offset:#x}, {offset + obj_size:#x}) is outside the "
                    f"registered L1 region [0x0, {size:#x})"
                )
            out.append(TransferChannelAddress(offset=offset, size=obj_size))
        return out

    def register_memory_region(
        self, ptr: int, size: int, device_id: int | None = None
    ) -> int:
        """Register a local memory region to read into.

        Args:
            ptr: Base address.
            size: Size in bytes, a multiple of the L1 alignment.
            device_id: GPU index; None means host memory.

        Returns:
            The region id.

        Raises:
            ValueError: If the size is not a multiple of the L1 alignment.
        """
        is_l1 = not self._reg_descs  # the constructor registers L1 first
        # L1 is not checked, as before.
        if not is_l1 and (size <= 0 or size % self._align):
            raise ValueError(
                f"Region size {size} is not a positive multiple of {self._align}"
            )
        mem_type, dev_id = ("cpu", 0) if device_id is None else ("VRAM", device_id)
        reg_descs = self.agent.get_reg_descs([(ptr, size, dev_id, "")], mem_type)
        with self.remote_md_lock:
            self.agent.register_memory(reg_descs)
        region = next(self._region_ids)
        self._region_sizes[region] = size
        self._reg_descs[region] = reg_descs
        self._region_bases[region] = (ptr, mem_type, dev_id)
        return region

    def deregister_memory_region(self, region: int) -> None:
        """Remove a region.

        Args:
            region: The id from ``register_memory_region``.

        Raises:
            KeyError: If ``region`` is L1 or unknown.
        """
        if region == self.default_region:
            raise KeyError(region)
        del self._region_sizes[region]
        del self._region_bases[region]
        with self.remote_md_lock:
            self.agent.deregister_memory(self._reg_descs.pop(region))

    def get_local_xfer_descs(
        self, region: int, addresses: list[TransferChannelAddress]
    ) -> "nixlXferDList":
        """Build one transfer descriptor per address in a local region.

        Args:
            region: The local region the offsets are in.
            addresses: ``(offset, size)`` addresses relative to the region base.

        Returns:
            The nixl transfer-descriptor list, in address order.
        """
        base, mem_type, dev_id = self._region_bases[region]
        return self.agent.get_xfer_descs(
            [(base + a.offset, a.size, dev_id) for a in addresses], mem_type
        )

    ############################################################
    # Server / client management
    ############################################################
    def get_transfer_channel_server(self) -> NixlTransferChannelServer:
        return self._server

    def get_transfer_channel_client(
        self,
        peer_advertise_url: str,
    ) -> NixlTransferChannelClient:
        with self._lock:
            client = self._clients.get(peer_advertise_url)
            if client is not None:
                return client

        # Not yet known: actively connect to the peer and perform the handshake.
        client = self._connect(peer_advertise_url)
        return self.register_client(peer_advertise_url, client)

    def get_num_connected_clients(self) -> int:
        with self._lock:
            return len(self._clients)

    def register_client(
        self, key: str, client: NixlTransferChannelClient
    ) -> NixlTransferChannelClient:
        """
        Register a client for the given key (peer advertise url).

        A client already registered for ``key`` is kept; ``client`` is then a
        redundant duplicate (the active connect and the peer's inbound
        connection can race) and is closed.

        Args:
            key: The peer advertise url to register the client under.
            client: A freshly created NixlTransferChannelClient for the peer.

        Returns:
            The canonical client for ``key``: the previously registered one if
            present, otherwise ``client``.
        """
        with self._lock:
            existing = self._clients.get(key)
            if existing is None:
                self._clients[key] = client
                return client
            if existing is client:
                return client

        logger.debug("Reusing existing transfer channel client for %s", key)
        try:
            client.close()
        except Exception:  # noqa: BLE001
            logger.exception(
                "Error closing duplicate transfer channel client for %s", key
            )
        return existing

    def remove_transfer_channel_client(self, peer_advertise_url: str) -> None:
        """Discard the client for ``peer_advertise_url`` and free its resources.

        Call this when reads from the peer are no longer needed (e.g. the
        owning L2 adapter is being removed). Any task ids previously returned by
        that client become invalid. A later ``get_transfer_channel_client`` for
        the same peer returns a fresh client. The peer is not notified.

        Calling this for a peer with no current client does nothing.

        Args:
            peer_advertise_url: The ``host:port`` of the peer, as passed to
                ``get_transfer_channel_client``.
        """
        with self._lock:
            client = self._clients.pop(peer_advertise_url, None)
        if client is None:
            return
        try:
            client.close()
        except Exception:  # noqa: BLE001 - best-effort cleanup
            logger.exception(
                "Error closing transfer channel client for %s", peer_advertise_url
            )

    ############################################################
    # Cleanup
    ############################################################
    def close(self) -> None:
        with self._lock:
            server = self._server
            clients = list(self._clients.values())
            self._clients.clear()

        if server is not None:
            server.close()
        for client in clients:
            client.close()

        for region in list(self._reg_descs):
            self._region_bases.pop(region, None)
            try:
                self.agent.deregister_memory(self._reg_descs.pop(region))
            except Exception:  # noqa: BLE001
                pass

    ############################################################
    # Helper functions
    ############################################################
    def _recv_handshake(self, socket: "zmq.Socket", server_url: str) -> bytes:
        """Receive one handshake reply, mapping a timeout to a clear error.

        Args:
            socket: The REQ socket awaiting the server's reply.
            server_url: The peer url being dialed (for the error message).

        Returns:
            The raw reply bytes.

        Raises:
            TimeoutError: If no reply arrives within the handshake timeout
                (e.g. the url is wrong/unreachable or the port is blocked).
        """
        try:
            return socket.recv()
        except zmq.Again as err:
            raise LMCacheTimeoutError(
                f"Timed out after {_HANDSHAKE_TIMEOUT_MS / 1000:.0f}s waiting for "
                f"a transfer-channel handshake reply from {server_url!r}. Check "
                f"that the peer is running and that the url/port is correct and "
                f"reachable."
            ) from err

    def _decode_reply(
        self, socket: "zmq.Socket", server_url: str, expected: type[_ReplyT]
    ) -> _ReplyT:
        """Receive and decode one handshake reply of the ``expected`` type.

        Args:
            socket: The REQ socket awaiting the server's reply.
            server_url: The peer url being dialed (for error messages).
            expected: The reply type this stage expects.

        Returns:
            The decoded reply.

        Raises:
            RuntimeError: The server rejected the request, or replied with
                something this version cannot read as ``expected``.
        """
        reply_bytes = self._recv_handshake(socket, server_url)
        try:
            reply = msgspec.msgpack.decode(reply_bytes, type=HandshakeMsg)
        except msgspec.DecodeError as err:
            raise RuntimeError(
                f"Unreadable transfer channel handshake reply from {server_url!r}; "
                f"the peer may run a different LMCache version: {err}"
            ) from err
        if isinstance(reply, ErrorResp):
            raise RuntimeError(
                f"Transfer channel handshake rejected by {server_url!r}: "
                f"{reply.message}"
            )
        if not isinstance(reply, expected):
            raise RuntimeError(
                f"Unexpected transfer channel handshake reply from {server_url!r}: "
                f"{type(reply).__name__}, expected {expected.__name__}"
            )
        return reply

    def _connect(self, server_url: str) -> NixlTransferChannelClient:
        socket = self.zmq_context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, _HANDSHAKE_TIMEOUT_MS)
        host, port = _parse_url(server_url)
        socket.connect(f"tcp://{host}:{port}")
        try:
            # Stage 1: exchange agent metadata.
            socket.send(
                msgspec.msgpack.encode(
                    InitReq(
                        agent_name=self.agent_name,
                        agent_meta=self.agent.get_agent_metadata(),
                        protocol_version=_HANDSHAKE_PROTOCOL_VERSION,
                    )
                )
            )
            init_resp = self._decode_reply(socket, server_url, InitResp)
            if init_resp.protocol_version != _HANDSHAKE_PROTOCOL_VERSION:
                raise RuntimeError(
                    _version_mismatch_message(
                        init_resp.protocol_version, f"peer {server_url!r}"
                    )
                )
            with self.remote_md_lock:
                server_agent_name = self.agent.add_remote_agent(init_resp.agent_meta)

            # Stage 2: exchange L1 base addresses. The agent metadata from
            # stage 1 already carries the registered memory, so a transfer
            # builds its remote descriptors from the base plus each offset.
            socket.send(
                msgspec.msgpack.encode(
                    MemRegReq(
                        sender_agent_name=self.agent_name,
                        sender_advertise_url=self.advertise_url,
                        l1_base_ptr=self.l1_base_ptr,
                    )
                )
            )
            memreg_resp = self._decode_reply(socket, server_url, MemRegResp)
        finally:
            socket.close(linger=0)

        return NixlTransferChannelClient(
            context=self,
            remote_agent_name=server_agent_name,
            remote_l1_base_ptr=memreg_resp.l1_base_ptr,
        )


############################################################
# Factory registration
############################################################
def create_nixl_transfer_channel_context(
    l1_memory_desc: L1MemoryDesc,
    listen_url: str,
    advertise_url: str,
    **kwargs,
) -> NixlTransferChannelContext:
    """Create a ``NixlTransferChannelContext``.

    Args:
        l1_memory_desc: Describes the L1 memory region to register.
        listen_url: ``host:port`` this peer's server binds to.
        advertise_url: ``host:port`` this peer advertises as its identity.
        **kwargs: Accepts ``backends`` (an optional list of nixl backends,
            e.g. ``["UCX"]``).

    Returns:
        A new ``NixlTransferChannelContext`` instance.
    """
    return NixlTransferChannelContext(
        l1_memory_desc=l1_memory_desc,
        listen_url=listen_url,
        advertise_url=advertise_url,
        backends=kwargs.get("backends"),
    )


register_transfer_channel_factory("nixl", create_nixl_transfer_channel_context)
