# SPDX-License-Identifier: Apache-2.0
"""Nixl-backed implementation of the transfer channel abstraction."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType
from typing import TYPE_CHECKING, Callable, Optional, Union
import importlib
import itertools
import math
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
    from nixl._api import (
        nixl_prepped_dlist_handle,
        nixl_xfer_handle,
    )
    from nixl._bindings import nixlRegDList

logger = init_logger(__name__)

# Timeout for each blocking recv during the client handshake. Without it a
# misconfigured/unreachable server url would block the connecting thread
# forever. Hard-coded for now.
_HANDSHAKE_TIMEOUT_MS = 60_000


############################################################
# Helper functions
############################################################
def _load_nixl() -> ModuleType:
    """Import the nixl Python API module, tolerating the cuXX-suffixed packages."""
    last_err: Optional[Exception] = None
    for modname in ("nixl._api", "nixl_cu12._api", "nixl_cu13._api"):
        try:
            return importlib.import_module(modname)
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


############################################################
# Handshake messages (msgspec, tagged union)
############################################################
class HandshakeMsgBase(msgspec.Struct, tag=True):
    pass


class InitReq(HandshakeMsgBase):
    agent_name: str
    agent_meta: bytes


class InitResp(HandshakeMsgBase):
    agent_name: str
    agent_meta: bytes


class MemRegReq(HandshakeMsgBase):
    sender_agent_name: str
    sender_advertise_url: str
    xfer_descs: bytes


class MemRegResp(HandshakeMsgBase):
    xfer_descs: bytes


HandshakeMsg = Union[InitReq, InitResp, MemRegReq, MemRegResp]


############################################################
# Transfer lanes
############################################################
class TransferLanes:
    """Posting threads for the UCX backend, one per UCX worker.

    The UCX backend binds each posting thread to one of its workers in
    round-robin order, and each worker has its own endpoints and QPs. Only
    these threads post, so lane ``i`` keeps using the same worker. A transfer
    goes to the lane with the fewest bytes in flight: a short transfer then
    does not queue behind a long one to the same peer while another lane has
    less work, and long transfers proceed on several QPs at once.
    """

    def __init__(self, num_lanes: int) -> None:
        """Start one single-thread executor per lane.

        Args:
            num_lanes: Number of lanes; equals the UCX backend's worker count.
        """
        self._executors = tuple(
            ThreadPoolExecutor(1, thread_name_prefix=f"nixl-lane-{i}")
            for i in range(num_lanes)
        )
        self._bytes_in_flight = [0] * num_lanes
        self._lock = threading.Lock()

    def post(
        self, nbytes: int, post_fn: Callable[[], "nixl_xfer_handle"]
    ) -> tuple[int, "nixl_xfer_handle"]:
        """Run ``post_fn`` on the lane with the fewest bytes in flight.

        The lane counts ``nbytes`` until :meth:`finish` is called for it.

        Args:
            nbytes: Size of the transfer.
            post_fn: Creates and posts the transfer, returning its handle.

        Returns:
            The chosen lane and the handle ``post_fn`` returned.

        Raises:
            Exception: Whatever ``post_fn`` raises; ``nbytes`` is then not
                counted.
        """
        with self._lock:
            lane = min(
                range(len(self._executors)), key=self._bytes_in_flight.__getitem__
            )
            self._bytes_in_flight[lane] += nbytes
        try:
            return lane, self._executors[lane].submit(post_fn).result()
        except Exception:
            self.finish(lane, nbytes)
            raise

    def finish(self, lane: int, nbytes: int) -> None:
        """Stop counting a transfer that :meth:`post` put on ``lane``.

        Args:
            lane: The lane :meth:`post` returned.
            nbytes: The size passed to :meth:`post`.
        """
        with self._lock:
            self._bytes_in_flight[lane] -= nbytes

    def shutdown(self) -> None:
        """Run the posts already queued, then stop the threads."""
        for executor in self._executors:
            executor.shutdown(wait=True)


############################################################
# Client
############################################################
class NixlTransferChannelClient(TransferChannelClient):
    def __init__(
        self,
        context: "NixlTransferChannelContext",
        remote_agent_name: str,
        remote_dlist_handle: "nixl_prepped_dlist_handle",
    ):
        self._ctx = context
        self._remote_agent_name = remote_agent_name
        self._remote_handle = remote_dlist_handle

        self._task_counter = 0
        # task_id -> (xfer_handle, remote_addresses, (lane, nbytes) or None)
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
            handle, remote_addresses, _ = self._tasks[task_id]

        status = self._ctx.agent.check_xfer_state(handle)
        if status == "PROC":
            return TransferChannelTransferResult(finished=False, succeeded_mask=[])

        # Terminal state (DONE or ERR): release the handle and report. Only
        # the caller that drops the task releases it.
        if self._forget(task_id) is not None:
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
        self._forget(task_id)
        return True

    def close(self) -> None:
        """
        Close the transfer channel, releasing any pending tasks and the remote handle.

        Note:
            This function does not send any notifications to the server side. The
            server-side teardown needs to be done by other ways (if needed).
        """
        with self._lock:
            task_ids = list(self._tasks)
        for task_id in task_ids:
            entry = self._forget(task_id)
            if entry is None:
                continue
            try:
                self._ctx.agent.release_xfer_handle(entry[0])
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
        if self._remote_handle is not None:
            try:
                self._ctx.agent.release_dlist_handle(self._remote_handle)
            except Exception:  # noqa: BLE001
                pass
            self._remote_handle = None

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
        local_idx = self._ctx.addresses_to_indices(local_addresses)
        remote_idx = self._ctx.addresses_to_indices(remote_addresses)

        agent = self._ctx.agent

        def post() -> "nixl_xfer_handle":
            handle = agent.make_prepped_xfer(
                operation,
                self._ctx.local_handles[local_region],
                local_idx,
                self._remote_handle,
                remote_idx,
            )
            agent.transfer(handle)
            return handle

        lanes = self._ctx.transfer_lanes
        lane_slot: Optional[tuple[int, int]] = None
        if lanes is None:
            handle = post()
        else:
            nbytes = sum(a.size for a in remote_addresses)
            lane, handle = lanes.post(nbytes, post)
            lane_slot = (lane, nbytes)

        with self._lock:
            task_id = self._task_counter
            self._task_counter += 1
            self._tasks[task_id] = (handle, list(remote_addresses), lane_slot)
        return task_id

    def _forget(self, task_id: int) -> Optional[tuple]:
        """Drop a task and stop counting its bytes on its lane.

        Returns:
            The task entry, or None if another caller already dropped it.
        """
        with self._lock:
            entry = self._tasks.pop(task_id, None)
        lanes = self._ctx.transfer_lanes
        if entry is not None and entry[2] is not None and lanes is not None:
            lanes.finish(*entry[2])
        return entry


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
                req = msgspec.msgpack.decode(req_bytes, type=HandshakeMsg)
                resp = self._handle_msg(req)
                self._socket.send(msgspec.msgpack.encode(resp))
            except Exception:  # noqa: BLE001
                if self._running:
                    logger.exception("Error in transfer channel server loop")

    def _handle_msg(self, req: HandshakeMsg) -> HandshakeMsg:
        agent = self._ctx.agent
        if isinstance(req, InitReq):
            # Learn the connecting peer's agent (idempotent on repeat).
            agent.add_remote_agent(req.agent_meta)
            return InitResp(
                agent_name=self._ctx.agent_name,
                agent_meta=agent.get_agent_metadata(),
            )
        elif isinstance(req, MemRegReq):
            remote_xfer_dlist = agent.deserialize_descs(req.xfer_descs)
            remote_handle = agent.prep_xfer_dlist(
                req.sender_agent_name, remote_xfer_dlist
            )

            self._ctx.register_client(
                key=req.sender_advertise_url,
                client=NixlTransferChannelClient(
                    context=self._ctx,
                    remote_agent_name=req.sender_agent_name,
                    remote_dlist_handle=remote_handle,
                ),
            )
            return MemRegResp(xfer_descs=self._ctx.serialized_xfer_descs)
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
        transfer_lanes: int = 0,
    ) -> None:
        """
        Creates the transfer channel context using nixl.

        Args:
            l1_memory_desc: The description of the local L1 memory buffer to register.
            listen_url: The URL to listen on for incoming connections.
            advertise_url: The URL to advertise to peers for them to connect to us.
            backends: Optional list of nixl backends to use (e.g., ["UCX"])
            transfer_lanes: Number of UCX workers that post transfers, each
                from its own thread (see :class:`TransferLanes`). 0 or 1 keeps
                the single worker. Only the UCX backend supports more.

        Raises:
            ValueError: If ``transfer_lanes`` is negative, or above 1 without
                the UCX backend alone.
        """
        nixl_api = _load_nixl()

        self._l1_memory_desc = l1_memory_desc
        self._align = l1_memory_desc.align_bytes
        self.listen_url = listen_url
        self.advertise_url = advertise_url
        backends = backends if backends else ["UCX"]

        if transfer_lanes < 0:
            raise ValueError(f"transfer_lanes must be >= 0, got {transfer_lanes}")
        if transfer_lanes > 1 and backends != ["UCX"]:
            raise ValueError(
                f"transfer_lanes > 1 needs the UCX backend alone, got {backends}"
            )

        self.agent_name = str(uuid.uuid4())
        self.transfer_lanes: Optional[TransferLanes]
        if transfer_lanes > 1:
            # Completions are polled from the caller's thread while the lanes
            # post, so the agent and its UCX workers must be multi-thread safe.
            self.agent = nixl_api.nixl_agent(
                self.agent_name,
                nixl_api.nixl_agent_config(
                    backends=[],
                    sync_mode=nixl_api.nixl_thread_sync_t.NIXL_THREAD_SYNC_RW,
                ),
            )
            self.agent.create_backend("UCX", {"num_workers": str(transfer_lanes)})
            self.transfer_lanes = TransferLanes(transfer_lanes)
        else:
            self.agent = nixl_api.nixl_agent(
                self.agent_name, nixl_api.nixl_agent_config(backends=backends)
            )
            self.transfer_lanes = None

        # Local regions by id. L1 is registered first and is the only one
        # peers see.
        self._region_sizes: dict[int, int] = {}
        self._reg_descs: dict[int, "nixlRegDList"] = {}
        self.local_handles: dict[int, "nixl_prepped_dlist_handle"] = {}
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
        is_l1 = not self.local_handles  # the constructor registers L1 first
        # L1 is not checked, as before.
        if not is_l1 and (size <= 0 or size % self._align):
            raise ValueError(
                f"Region size {size} is not a positive multiple of {self._align}"
            )
        mem_type, dev_id = ("cpu", 0) if device_id is None else ("VRAM", device_id)
        reg_descs = self.agent.get_reg_descs([(ptr, size, dev_id, "")], mem_type)
        self.agent.register_memory(reg_descs)
        xfer_list = [
            (addr, self._align, dev_id) for addr in range(ptr, ptr + size, self._align)
        ]
        xfer_descs = self.agent.get_xfer_descs(xfer_list, mem_type)
        region = next(self._region_ids)
        if is_l1:
            self.serialized_xfer_descs = self.agent.get_serialized_descs(xfer_descs)
        self._region_sizes[region] = size
        self._reg_descs[region] = reg_descs
        self.local_handles[region] = self.agent.prep_xfer_dlist(
            "", xfer_descs, mem_type
        )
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
        self.agent.release_dlist_handle(self.local_handles.pop(region))
        self.agent.deregister_memory(self._reg_descs.pop(region))

    def addresses_to_indices(
        self, addresses: list[TransferChannelAddress]
    ) -> list[int]:
        """Translate (offset, size) addresses into page indices in the prepped dlist."""
        indices: list[int] = []
        for a in addresses:
            if a.offset % self._align != 0:
                raise ValueError(
                    f"Address offset {a.offset} is not aligned to {self._align}"
                )
            start = a.offset // self._align
            n_pages = max(1, math.ceil(a.size / self._align))
            indices.extend(range(start, start + n_pages))
        return indices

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
        # Finish queued posts before their clients' remote handles go away.
        if self.transfer_lanes is not None:
            self.transfer_lanes.shutdown()
        with self._lock:
            server = self._server
            clients = list(self._clients.values())
            self._clients.clear()

        if server is not None:
            server.close()
        for client in clients:
            client.close()

        for region in list(self.local_handles):
            try:
                self.agent.release_dlist_handle(self.local_handles.pop(region))
            except Exception:  # noqa: BLE001
                pass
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
                    )
                )
            )
            init_resp = msgspec.msgpack.decode(
                self._recv_handshake(socket, server_url), type=HandshakeMsg
            )
            assert isinstance(init_resp, InitResp)
            server_agent_name = self.agent.add_remote_agent(init_resp.agent_meta)

            # Stage 2: exchange transfer-descriptor lists.
            socket.send(
                msgspec.msgpack.encode(
                    MemRegReq(
                        sender_agent_name=self.agent_name,
                        sender_advertise_url=self.advertise_url,
                        xfer_descs=self.serialized_xfer_descs,
                    )
                )
            )
            memreg_resp = msgspec.msgpack.decode(
                self._recv_handshake(socket, server_url), type=HandshakeMsg
            )
            assert isinstance(memreg_resp, MemRegResp)
            remote_xfer_dlist = self.agent.deserialize_descs(memreg_resp.xfer_descs)
            remote_handle = self.agent.prep_xfer_dlist(
                server_agent_name, remote_xfer_dlist
            )
        finally:
            socket.close(linger=0)

        return NixlTransferChannelClient(
            context=self,
            remote_agent_name=server_agent_name,
            remote_dlist_handle=remote_handle,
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
            e.g. ``["UCX"]``) and ``transfer_lanes`` (see
            :class:`NixlTransferChannelContext`).

    Returns:
        A new ``NixlTransferChannelContext`` instance.
    """
    return NixlTransferChannelContext(
        l1_memory_desc=l1_memory_desc,
        listen_url=listen_url,
        advertise_url=advertise_url,
        backends=kwargs.get("backends"),
        transfer_lanes=kwargs.get("transfer_lanes", 0),
    )


register_transfer_channel_factory("nixl", create_nixl_transfer_channel_context)
