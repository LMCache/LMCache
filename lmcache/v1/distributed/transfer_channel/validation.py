# SPDX-License-Identifier: Apache-2.0
"""Check channel-specific L1 requirements before MP allocates memory."""

# Future
from __future__ import annotations

# Standard
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.config import L1MemoryManagerConfig


def _validate_hixl_l1_config(memory: L1MemoryManagerConfig) -> None:
    """Reject L1 settings that bypass fixed ACL Host allocation."""
    if memory.use_lazy or memory.shm_name or memory.use_hugepages:
        raise ValueError(
            "HIXL P2P requires a fixed ACL Host L1 buffer without lazy "
            "allocation, named SHM or hugepages. Use --no-l1-use-lazy "
            '--shm-name "" and --no-l1-use-hugepages.'
        )


def validate_transfer_channel_l1_config(
    transfer_channel_type: str,
    memory: L1MemoryManagerConfig,
) -> None:
    """Check the effective L1 settings without creating a channel context.

    Only HIXL requires an additional check. The factory still rejects unknown
    channel types at context creation.

    Args:
        transfer_channel_type: Selected transfer channel name.
        memory: L1 memory configuration with any MP overrides applied.

    Raises:
        ValueError: If the L1 settings are incompatible with the channel.
    """
    if transfer_channel_type == "hixl":
        _validate_hixl_l1_config(memory)
