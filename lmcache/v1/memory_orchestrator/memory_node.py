# SPDX-License-Identifier: Apache-2.0
"""Memory node: serve an orchestrator's region to the NIC (prototype).

The orchestrator hands out extents and never touches bytes. This daemon is
the other half for servers that do not map the region: it maps the whole
region and registers it with a transfer channel, so an MP server reads and
writes extents over RDMA at the offsets the orchestrator granted. It takes
no part in a transfer; the NIC serves them.

    python -m lmcache.v1.memory_orchestrator.memory_node \\
        --orchestrator 10.0.0.1:7700 --region-id pool-a \\
        --listen 0.0.0.0:7800 --advertise 10.0.0.1:7800

Without ``--backing-path`` the region is anonymous DRAM of this process, so
its bytes die with the daemon; reset the orchestrator when it restarts.
"""

# Standard
from dataclasses import dataclass
from typing import Any, Callable, Sequence
import argparse
import ctypes
import mmap
import os
import signal
import threading

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.transfer_channel import TransferChannelContext
from lmcache.v1.distributed.transfer_channel.factory import (
    create_transfer_channel_context,
)
from lmcache.v1.memory_orchestrator.api import RegionContract
from lmcache.v1.memory_orchestrator.client import MemoryOrchestratorClient
from lmcache.v1.server_common.memory.allocators.devdax_memory_allocator import (
    DevDaxMemoryAllocator,
)

logger = init_logger(__name__)


@dataclass(frozen=True)
class MemoryNodeConfig:
    """What one memory node serves and where.

    Attributes:
        orchestrator_url: ``HOST:PORT`` of the region's orchestrator.
        region_id: The region to serve.
        listen_url: ``HOST:PORT`` the transfer channel binds.
        advertise_url: ``HOST:PORT`` MP servers reach it at.
        backing_path: Device-DAX device or file holding the region; empty
            means anonymous DRAM.
        backing_offset: Byte offset of the region in ``backing_path``.
        transfer_engine: Transfer channel implementation.
    """

    orchestrator_url: str
    region_id: str
    listen_url: str
    advertise_url: str
    backing_path: str = ""
    backing_offset: int = 0
    transfer_engine: str = "nixl"


class MemoryNode:
    """A mapped region registered with a transfer channel.

    Args:
        config: The region and the endpoints.
        contract: The region's contract, from the orchestrator.

    Raises:
        RuntimeError: If the region needs a reset or cannot be mapped.
        OSError: If the backing path cannot be opened or mapped.
        ValueError: If the transfer engine is unknown.
    """

    def __init__(self, config: MemoryNodeConfig, contract: RegionContract) -> None:
        if contract.reset_required:
            raise RuntimeError(f"Region {config.region_id!r} needs an offline reset")
        self._config = config
        self._contract = contract
        self._context: TransferChannelContext | None = None
        ptr, self._unmap = _map_region(
            config.backing_path, contract.capacity_bytes, config.backing_offset
        )
        try:
            # The region is registered as this process's "L1": offset 0 of
            # the channel is offset 0 of the region, so an extent's offset is
            # its transfer-channel address.
            self._context = create_transfer_channel_context(
                config.transfer_engine,
                L1MemoryDesc(
                    ptr=ptr,
                    size=contract.capacity_bytes,
                    align_bytes=contract.alignment_bytes,
                ),
                listen_url=config.listen_url,
                advertise_url=config.advertise_url,
            )
        except BaseException:
            self._unmap()
            raise
        logger.info(
            "Memory node serves region %s: %d bytes, alignment %d, at %s",
            config.region_id,
            contract.capacity_bytes,
            contract.alignment_bytes,
            config.advertise_url,
        )

    @property
    def num_connected_clients(self) -> int:
        """Return how many MP servers are connected."""
        if self._context is None:
            return 0
        return self._context.get_num_connected_clients()

    def close(self) -> None:
        """Stop the transfer channel, then unmap the region; idempotent.

        A transfer still in flight is cut off: stop the MP servers first.
        """
        if self._context is None:
            return
        context, self._context = self._context, None
        context.close()
        self._unmap()


def _map_region(path: str, size: int, offset: int) -> tuple[int, Callable[[], None]]:
    """Map the region and return its base address and its unmap call.

    Args:
        path: Device-DAX device or file; empty maps anonymous DRAM.
        size: Region capacity in bytes.
        offset: Byte offset of the region in ``path``.

    Raises:
        RuntimeError: If the range leaves the device or breaks its alignment.
        OSError: If the path cannot be opened or mapped.
    """
    if not path:
        anonymous = mmap.mmap(-1, size)
        # Exported so the mapping has a stable address to register.
        exported: Any = (ctypes.c_char * size).from_buffer(anonymous)

        def unmap_anonymous() -> None:
            nonlocal exported
            exported = None
            anonymous.close()

        return ctypes.addressof(exported), unmap_anonymous

    fd, mapped, mmap_buffer, buffer = DevDaxMemoryAllocator.open_devdax_mapping(
        path, size, offset
    )
    ptr = buffer.data_ptr()
    held: list[Any] = [buffer, mmap_buffer]

    def unmap_device() -> None:
        held.clear()
        mapped.close()
        os.close(fd)

    del buffer, mmap_buffer
    return ptr, unmap_device


def describe_region(config: MemoryNodeConfig) -> RegionContract:
    """Fetch the region's contract without registering as a client.

    Raises:
        OrchestratorError: If the orchestrator cannot be reached.
    """
    client = MemoryOrchestratorClient(
        config.orchestrator_url, config.region_id, "memory-node"
    )
    try:
        return client.describe_region()
    finally:
        client.close()


def add_memory_node_args(parser: argparse.ArgumentParser) -> None:
    """Add the memory node's flags to ``parser``."""
    parser.add_argument("--orchestrator", required=True, help="orchestrator HOST:PORT")
    parser.add_argument("--region-id", required=True, help="region to serve")
    parser.add_argument("--listen", required=True, help="transfer HOST:PORT to bind")
    parser.add_argument(
        "--advertise", default="", help="transfer HOST:PORT servers reach (= listen)"
    )
    parser.add_argument(
        "--backing-path",
        default="",
        help="Device-DAX device or file holding the region (default: anonymous DRAM)",
    )
    parser.add_argument(
        "--backing-offset", type=int, default=0, help="byte offset in --backing-path"
    )
    parser.add_argument(
        "--transfer-engine", default="nixl", help="transfer channel implementation"
    )


def config_from_args(args: argparse.Namespace) -> MemoryNodeConfig:
    """Build the config from the flags added by ``add_memory_node_args``."""
    return MemoryNodeConfig(
        orchestrator_url=args.orchestrator,
        region_id=args.region_id,
        listen_url=args.listen,
        advertise_url=args.advertise or args.listen,
        backing_path=args.backing_path,
        backing_offset=args.backing_offset,
        transfer_engine=args.transfer_engine,
    )


def serve(config: MemoryNodeConfig) -> int:
    """Serve the region until SIGTERM or SIGINT; call from the main thread.

    Returns:
        0 after a signal-driven stop.
    """
    node = MemoryNode(config, describe_region(config))
    stop = threading.Event()

    def request_stop(signum: int, _frame: object) -> None:
        logger.info("Received signal %d; stopping", signum)
        stop.set()

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, request_stop)
    try:
        stop.wait()
    finally:
        node.close()
    return 0


def main(argv: Sequence[str] | None = None) -> None:
    """Run the memory node from the command line."""
    parser = argparse.ArgumentParser(
        prog="python -m lmcache.v1.memory_orchestrator.memory_node",
        description="Serve a memory orchestrator's region to the NIC.",
    )
    add_memory_node_args(parser)
    raise SystemExit(serve(config_from_args(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
