# SPDX-License-Identifier: Apache-2.0
"""Build L1 managers from their configurations."""

# Standard
from collections.abc import Sequence

# First Party
from lmcache.v1.distributed.config import L1ManagerConfig
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l1_manager.devdax import DevDaxL1Manager


def create_l1_manager(config: L1ManagerConfig) -> L1ManagerInterface:
    """Ask the validated configuration to open its manager.

    Args:
        config: Settings for one L1.

    Returns:
        A new, open L1 manager.

    Raises:
        ValueError: The memory configuration is invalid.
        TypeError: The config returned an incompatible manager.
    """
    manager = config.create_manager()
    if not isinstance(manager, L1ManagerInterface):
        raise TypeError(
            f"{type(config).__name__}.create_manager() must return an "
            "L1ManagerInterface"
        )
    return manager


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
                if isinstance(manager, DevDaxL1Manager)
            ):
                raise ValueError(f"Device-DAX path already owned by an L1: {path}")
            created.append(create_l1_manager(config))
    except Exception:
        for manager in reversed(created):
            manager.close()
        raise
    return created
