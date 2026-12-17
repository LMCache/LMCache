# SPDX-License-Identifier: Apache-2.0
"""Build L1 managers from their configurations."""

# Standard
from collections.abc import Sequence

# First Party
from lmcache.v1.distributed.config import L1ManagerConfig, create_l1_manager
from lmcache.v1.distributed.internal_api import L1ManagerInterface


def create_l1_managers(configs: Sequence[L1ManagerConfig]) -> list[L1ManagerInterface]:
    """Create one L1 manager per configuration, in placement order.

    Args:
        configs: L1 settings in write-placement order.

    Returns:
        The open managers, in the order of ``configs``.

    Raises:
        ValueError: If a configuration maps a device range an
            earlier manager already owns, or a single configuration is invalid.
            Managers created before the failure are closed again.

    Note:
        Device ownership is checked against the live mappings of the earlier
        managers, so device aliases resolve the way the allocator sees them.
    """
    created: list[L1ManagerInterface] = []
    try:
        for config in configs:
            for region in config.get_device_ranges():
                if any(
                    control.owns_range(
                        region.device_path, region.offset_bytes, region.size_bytes
                    )
                    for manager in created
                    if (control := manager.device_control()) is not None
                ):
                    raise ValueError(
                        f"Device range already owned by an L1: {region.device_path}"
                    )
            created.append(create_l1_manager(config))
    except Exception:
        for manager in reversed(created):
            manager.close()
        raise
    return created
