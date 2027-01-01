# SPDX-License-Identifier: Apache-2.0
"""Abstract base classes for the transfer channel abstraction.

Main classes:
* ``TransferChannelContext`` -- the global singleton that owns the underlying
  transfer engine, maintains the registered L1 memory, and translates L1 addresses
  into transfer-channel-specific addresses.
* ``TransferChannelServer`` -- listens for client connections and exchanges the
  metadata during the handshake.
* ``TransferChannelClient`` -- performs read and write operations against a
  peer's registered L1 memory.
"""

# Standard
import abc

# First Party
from lmcache.v1.common.transfer_channel.api import (
    TransferChannelAddress,
    TransferChannelTransferResult,
)
from lmcache.v1.distributed.internal_api import L1MemoryDesc


class TransferChannelServer(metaclass=abc.ABCMeta):
    """Listens for incoming client connections and exchanges transfer metadata."""

    @abc.abstractmethod
    def __init__(
        self,
        listen_url: str,
        advertise_url: str,
        l1_memory_desc: L1MemoryDesc,
    ) -> None:
        """Creates the server listening on ``listen_url``.

        Args:
            listen_url: The ``host:port`` to bind and listen on (e.g.
                ``0.0.0.0:7600``).
            advertise_url: The ``host:port`` this peer is reachable at and
                announces in its outgoing handshakes.
            l1_memory_desc: Describes the L1 memory region to register.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def close(self) -> None:
        """Free the resources created by the server."""
        raise NotImplementedError


class TransferChannelClient(metaclass=abc.ABCMeta):
    """Performs read and write operations against a remote peer's memory.

    Reads pull bytes from the peer's registered L1 buffer into the local one;
    writes push bytes from the local registered L1 buffer into the peer's.
    Both are one-sided: the peer is not involved in completing a transfer.
    """

    @abc.abstractmethod
    def __init__(self, transfer_channel_server_url: str) -> None:
        """Connect to the server at ``transfer_channel_server_url``."""
        raise NotImplementedError

    @abc.abstractmethod
    def submit_read(
        self,
        local_addresses: list[TransferChannelAddress],
        remote_addresses: list[TransferChannelAddress],
        local_region: int | None = None,
    ) -> int:
        """Read data from the remote addresses into the local addresses.

        Args:
            local_addresses: addresses in ``local_region``.
            remote_addresses: addresses in the L1 buffer this client
                targets: a peer's, or this context's own for the local
                client. Must have the same length as ``local_addresses``.
            local_region: Region to read into; None means L1.

        Returns:
            A task id, to be passed to ``query_status``.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def submit_write(
        self,
        local_addresses: list[TransferChannelAddress],
        remote_addresses: list[TransferChannelAddress],
        local_region: int | None = None,
    ) -> int:
        """Write data from the local addresses into the remote addresses.

        Args:
            local_addresses: addresses in ``local_region`` holding the
                bytes to send.
            remote_addresses: addresses to overwrite in the L1 buffer this
                client targets: a peer's, or this context's own for the local
                client. Must have the same length as ``local_addresses``,
                and element ``i`` must have the same size as
                ``local_addresses[i]``.
            local_region: Region to write from; None means L1.

        Returns:
            A task id, to be passed to ``query_status``.

        Note:
            The caller must hold the right to overwrite the remote region for
            the lifetime of the transfer. This layer does not check it.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def query_status(self, task_id: int) -> TransferChannelTransferResult:
        """Query the status of a previously submitted read or write.

        Args:
            task_id: The task id returned by ``submit_read`` or
                ``submit_write``. Both share one id space per client.

        Note:
            A task is reported finished **at most once**. A later query for
            the same id is an error.
        """
        raise NotImplementedError

    def cancel(self, task_id: int) -> bool:
        """Try to stop a submitted read or write that has not been reported
        finished.

        Args:
            task_id: The task id returned by ``submit_read`` or
                ``submit_write``.

        Returns:
            True once the transfer is stopped and no more bytes will move; the
            task id is then forgotten. False while it is still running, or if
            this implementation cannot stop a transfer. A caller that waits
            for True needs an implementation that can.

        Raises:
            KeyError: ``task_id`` is unknown or was already reported finished.
        """
        return False

    @abc.abstractmethod
    def close(self) -> None:
        """Terminate in-flight requests, deregister from the server, free resources."""
        raise NotImplementedError


class TransferChannelContext(metaclass=abc.ABCMeta):
    """Global singleton that owns the server singleton, and all clients."""

    @abc.abstractmethod
    def get_transfer_channel_server(self) -> TransferChannelServer:
        """Return the transfer channel server singleton."""
        raise NotImplementedError

    @abc.abstractmethod
    def get_transfer_channel_client(
        self,
        peer_advertise_url: str,
    ) -> TransferChannelClient:
        """Get or create a client that is connected to the peer identified by
        ``peer_advertise_url``.

        Args:
            peer_advertise_url: The ``host:port`` url that can connects to the
                peer.

        Notes:
            For some bi-directional transport libraries (like NIXL), the client
            might be created passively when the current context (server) is
            connected by the remote peer.
            This behavior is per implementation and transparent to the caller.
        """
        raise NotImplementedError

    def get_local_transfer_channel_client(self) -> TransferChannelClient:
        """Return the client whose remote side is this context's own L1.

        It moves bytes between a region from register_memory_region and the
        local L1 through the channel, with no peer and no server.

        Returns:
            The client, the same on every call; the context closes it.

        Raises:
            NotImplementedError: If the channel cannot target its own L1.
        """
        raise NotImplementedError("This transfer channel has no local client")

    @abc.abstractmethod
    def remove_transfer_channel_client(self, peer_advertise_url: str) -> None:
        """Discard the client for ``peer_advertise_url`` and free its resources.

        Call this when reads from the peer are no longer needed (e.g. the
        owning L2 adapter is being removed). Any task ids previously returned by
        that client become invalid. A later ``get_transfer_channel_client`` for
        the same peer returns a fresh client.

        Calling this for a peer with no current client does nothing.

        Args:
            peer_advertise_url: The ``host:port`` of the peer, as passed to
                ``get_transfer_channel_client``.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def get_transfer_channel_address(
        self,
        lmcache_addresses: list[tuple[int, int]],
        region: int | None = None,
    ) -> list[TransferChannelAddress]:
        """Translate ``(offset, size)`` L1 objects into the transfer-channel-specific
        addresses.

        Args:
            lmcache_addresses: A list of tuples of the form ``(offset, size)``, where
                ``offset`` is the offset into the L1 buffer, and ``size`` is the
                size of the region.
            region: Region the offsets are in; None means L1.

        Returns:
            A list of transfer-channel-specific addresses that can be used in the
                client read operations. Must have the same length as
                ``lmcache_addresses``.
        """
        raise NotImplementedError

    @property
    def align_bytes(self) -> int:
        """Alignment of a region passed to register_memory_region.

        Returns:
            The alignment in bytes of the region's start and size.

        Raises:
            NotImplementedError: If the channel registers no extra regions.
        """
        raise NotImplementedError

    def register_memory_region(
        self, ptr: int, size: int, device_id: int | None = None
    ) -> int:
        """Register a local memory region (e.g. GPU memory) to read into or
        write from.

        Peers never see it; only L1 is advertised.

        Args:
            ptr: Base address.
            size: Size in bytes, a multiple of the L1 alignment.
            device_id: GPU index; None means host memory.

        Returns:
            The region id, to pass as ``region`` / ``local_region``.

        Raises:
            NotImplementedError: If only L1 is supported.
            ValueError: If the size is not a multiple of the L1 alignment.
        """
        raise NotImplementedError

    def deregister_memory_region(self, region: int) -> None:
        """Remove a region. No transfer that uses it may be in flight.

        Args:
            region: The id from ``register_memory_region``.

        Raises:
            NotImplementedError: If only L1 is supported.
            KeyError: If ``region`` is L1 or unknown.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def get_num_connected_clients(self) -> int:
        """Return the number of currently connected clients."""
        raise NotImplementedError

    @abc.abstractmethod
    def close(self) -> None:
        """Stop and clean up all servers and clients; free context resources."""
        raise NotImplementedError
