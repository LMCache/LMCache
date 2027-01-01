# SPDX-License-Identifier: Apache-2.0
"""Memory node: serve an orchestrator's region to the NIC (prototype).

The orchestrator hands out extents and never touches bytes. This daemon is
the other half for servers that do not map the region: it maps the whole
region and registers it with a transfer channel, so an MP server reads and
writes extents over RDMA at the offsets the orchestrator granted. It takes
no part in a transfer; the NIC serves them.

    python -m lmcache.v1.memory_orchestrator.memory_node \
        --orchestrator 10.0.0.1:7700 --region-id pool-a \
        --listen 0.0.0.0:7800 --advertise 10.0.0.1:7800

The region is anonymous DRAM of this process, so its bytes die with the
daemon; reset the orchestrator when it restarts.
"""

# Standard
from typing import Any, Sequence
import argparse
import ctypes
import mmap
import signal
import threading

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.transfer_channel import TransferChannelContext
from lmcache.v1.distributed.transfer_channel.factory import (
    create_transfer_channel_context,
)
from lmcache.v1.memory_orchestrator.client import MemoryOrchestratorClient

logger = init_logger(__name__)


class MemoryNode:
    """An orchestrator's region, mapped and registered with a transfer channel.

    Args:
        orchestrator_url: ``HOST:PORT`` of the region's orchestrator.
        region_id: The region to serve.
        listen_url: ``HOST:PORT`` the transfer channel binds.
        advertise_url: ``HOST:PORT`` MP servers reach it at; defaults to
            ``listen_url``.

    Raises:
        RuntimeError: If the region needs a reset.
        OrchestratorError: If the orchestrator cannot be reached.
    """

    def __init__(
        self,
        orchestrator_url: str,
        region_id: str,
        listen_url: str,
        advertise_url: str = "",
    ) -> None:
        client = MemoryOrchestratorClient(orchestrator_url, region_id, "memory-node")
        try:
            contract = client.describe_region()
        finally:
            client.close()
        if contract.reset_required:
            raise RuntimeError(f"Region {region_id!r} needs an offline reset")
        size = contract.capacity_bytes
        self._mapping = mmap.mmap(-1, size)
        # Exported so the mapping has a stable address to register.
        self._exported: Any = (ctypes.c_char * size).from_buffer(self._mapping)
        # The region is registered as this process's "L1": offset 0 of the
        # channel is offset 0 of the region, so an extent's offset is its
        # transfer-channel address.
        self._context: TransferChannelContext | None = create_transfer_channel_context(
            "nixl",
            L1MemoryDesc(
                ptr=ctypes.addressof(self._exported),
                size=size,
                align_bytes=contract.alignment_bytes,
            ),
            listen_url=listen_url,
            advertise_url=advertise_url or listen_url,
        )
        logger.info(
            "Memory node serves region %s: %d bytes, alignment %d, at %s",
            region_id,
            size,
            contract.alignment_bytes,
            advertise_url or listen_url,
        )

    def close(self) -> None:
        """Stop the transfer channel, then unmap the region; idempotent.

        A transfer still in flight is cut off: stop the MP servers first.
        """
        if self._context is None:
            return
        self._context.close()
        self._context = None
        self._exported = None
        self._mapping.close()


def main(argv: Sequence[str] | None = None) -> None:
    """Serve one region until SIGTERM or SIGINT."""
    parser = argparse.ArgumentParser(
        prog="python -m lmcache.v1.memory_orchestrator.memory_node",
        description="Serve a memory orchestrator's region to the NIC.",
    )
    parser.add_argument("--orchestrator", required=True, help="orchestrator HOST:PORT")
    parser.add_argument("--region-id", required=True, help="region to serve")
    parser.add_argument("--listen", required=True, help="transfer HOST:PORT to bind")
    parser.add_argument(
        "--advertise", default="", help="transfer HOST:PORT servers reach (= listen)"
    )
    args = parser.parse_args(argv)
    node = MemoryNode(args.orchestrator, args.region_id, args.listen, args.advertise)
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    try:
        stop.wait()
    finally:
        node.close()


if __name__ == "__main__":
    main()
