# SPDX-License-Identifier: Apache-2.0
"""Build L1 managers from their configurations."""

# Standard
from collections.abc import Sequence
from typing import TypeGuard

# First Party
from lmcache.v1.distributed import l1_manager
from lmcache.v1.distributed.config import L1ManagerConfig, create_l1_manager
from lmcache.v1.distributed.internal_api import L1ManagerInterface


def is_devdax_manager(
    manager: L1ManagerInterface,
) -> TypeGuard["l1_manager.DevDaxL1Manager"]:
    """Check for a live Device-DAX manager without loading it for other pools."""
    return bool(manager.config.memory_config.devdax_path) and isinstance(
        manager, l1_manager.DevDaxL1Manager
    )


def create_l1_managers(configs: Sequence[L1ManagerConfig]) -> list[L1ManagerInterface]:
    """Create one L1 manager per configuration, in placement order.

    Args:
        configs: L1 settings in write-placement order.

    Returns:
        The open managers, in the order of ``configs``.

    Raises:
        ValueError: If a Device-DAX configuration maps a device range an
            earlier manager already owns, or a single configuration is invalid.
            Managers created before the failure are closed again.

    Note:
        Device ownership is checked against the live mappings of the earlier
        managers, so device aliases resolve the way the allocator sees them.
    """
    created: list[L1ManagerInterface] = []
    try:
        for config in configs:
            memory = config.memory_config
            path = memory.devdax_path
            if path and any(
                manager.owns_range(
                    path, memory.devdax_offset_in_bytes, memory.size_in_bytes
                )
                for manager in created
                if is_devdax_manager(manager)
            ):
                raise ValueError(f"Device-DAX path already owned by an L1: {path}")
            created.append(create_l1_manager(config))
    except Exception:
        for manager in reversed(created):
            manager.close()
        raise
    return created
