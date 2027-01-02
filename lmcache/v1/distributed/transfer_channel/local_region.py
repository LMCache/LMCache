# SPDX-License-Identifier: Apache-2.0
"""The server's own DRAM L1 as a region of its transfer channel.

register_local_l1 registers the L1 with the channel and gives its objects
read_many and write_many, which move bytes between the L1 and a registered
local region through the channel's local client.
"""

# Standard
from functools import partial
from typing import Callable, Sequence
import threading
import time

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.memory_management import set_l1_region_transfers
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import (
    L1ManagerId,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
)
from lmcache.v1.distributed.internal_api import L1MemoryInfo
from lmcache.v1.distributed.transfer_channel import (
    get_transfer_channel_context,
    initialize_transfer_channel_context,
)
from lmcache.v1.distributed.transfer_channel.abstract import TransferChannelClient
from lmcache.v1.memory_management import MemoryObj, PendingRead

logger = init_logger(__name__)

# A local read or write is cancelled after this long.
LOCAL_TRANSFER_TIMEOUT_S = 30.0
_LOCAL_DRAM = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)

# A client's submit_read or submit_write: (local, remote, local region).
_Submit = Callable[
    [list[TransferChannelAddress], list[TransferChannelAddress], int | None], int
]


def register_local_l1(owner: L1ManagerId, info: L1MemoryInfo) -> None:
    """Make sure a transfer channel has this DRAM L1 registered, and give
    its objects their read_many and write_many through it.

    P2P registers the server's first L1 when it is enabled; otherwise a nixl
    channel without a server is created here. The server deletes it at
    shutdown.

    Args:
        owner: The L1; the server's first.
        info: Its description.

    Raises:
        ValueError: If the L1 is not local DRAM with a registerable buffer.
        NotImplementedError: If the existing channel has no local client.
    """
    memory_desc = info.memory_desc
    if info.memory_tags != _LOCAL_DRAM or memory_desc is None:
        raise ValueError("NIC DMA needs a local DRAM L1 with a registerable buffer")
    try:
        get_transfer_channel_context()
    except RuntimeError:
        initialize_transfer_channel_context(
            "nixl", memory_desc, listen_url="", advertise_url=""
        )
    # Taken here, so a channel that cannot target its own L1 fails at startup.
    client = get_transfer_channel_context().get_local_transfer_channel_client()

    def start(
        submit: _Submit,
        region_id: int,
        targets: Sequence[tuple[MemoryObj, int]],
    ) -> PendingRead:
        staging, l1 = [], []
        for obj, offset in targets:
            staging.append(TransferChannelAddress(offset, obj.get_size()))
            l1.append(TransferChannelAddress(obj.shm_offset, obj.get_size()))
        return _LocalTransfer(client, submit(staging, l1, region_id))

    set_l1_region_transfers(
        owner, partial(start, client.submit_read), partial(start, client.submit_write)
    )


class _LocalTransfer:
    """One submitted read or write of the local L1.

    Past its deadline it is cancelled, and it is finished only once the
    transport confirms it stopped: one still running could land in staging
    that is reused.
    """

    def __init__(self, client: TransferChannelClient, task_id: int) -> None:
        self._client = client
        self._task_id = task_id
        self._deadline = time.monotonic() + LOCAL_TRANSFER_TIMEOUT_S
        self._succeeded: bool | None = None
        self._query_failed = False
        # A finished task can be queried only once: one poller at a time.
        self._lock = threading.Lock()

    def is_finished(self) -> bool:
        """Return whether the transfer stopped; any thread may call it."""
        with self._lock:
            if self._succeeded is not None:
                return True
            try:
                result = self._client.query_status(self._task_id)
            except Exception:
                # Transport errors vary, and a closed client no longer knows
                # the task. The transfer may still run, so it is finished
                # only if the transport can cancel it.
                if not self._query_failed:
                    self._query_failed = True
                    logger.exception("Cannot query a local NIC transfer")
                return self._cancel()
            if result.is_finished():
                self._succeeded = all(result.succeeded_mask)
                return True
            return time.monotonic() > self._deadline and self._cancel()

    def succeeded(self) -> bool:
        """Return whether every byte arrived; only meaningful once finished."""
        return self._succeeded is True

    def _cancel(self) -> bool:
        """Cancel the transfer; return whether the transport stopped it."""
        try:
            cancelled = self._client.cancel(self._task_id)
        except Exception:
            # Polled again; the failed query was logged.
            return False
        if cancelled:
            self._succeeded = False
        return cancelled
