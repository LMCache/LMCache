# SPDX-License-Identifier: Apache-2.0
"""L1 managers: one object-lifecycle state machine, one subclass per medium.

- :class:`DramL1Manager`, :class:`DevDaxL1Manager` and :class:`GdsL1Manager`
  implement :class:`~lmcache.v1.distributed.internal_api.L1ManagerInterface`
  for one memory medium each, sharing the state machine in ``base.py``
  (an implementation detail of this package).
- :class:`ShadowL1Manager` is an index of a peer's memory: borrowed views,
  no bytes of its own.
- :func:`create_l1_manager` / :func:`create_l1_managers` open the managers
  selected by an :class:`~lmcache.v1.distributed.config.L1ManagerConfig`.
"""

# Standard
from typing import TYPE_CHECKING
import importlib

# First Party
from lmcache.v1.distributed.config import create_l1_manager
from lmcache.v1.distributed.l1_manager.base import (
    MAX_READ_LOCK_COUNT,
    L1ObjectState,
    l1_mgr_synchronized,
    next_l1_manager_id,
    validate_read_locks,
)
from lmcache.v1.distributed.l1_manager.factory import create_l1_managers

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.l1_manager.devdax import DevDaxL1Manager
    from lmcache.v1.distributed.l1_manager.dram import DramL1Manager
    from lmcache.v1.distributed.l1_manager.gds import GdsL1Manager
    from lmcache.v1.distributed.l1_manager.shadow import ShadowL1Manager

__all__ = [
    "MAX_READ_LOCK_COUNT",
    "DevDaxL1Manager",
    "DramL1Manager",
    "GdsL1Manager",
    "L1ObjectState",
    "ShadowL1Manager",
    "create_l1_manager",
    "create_l1_managers",
    "l1_mgr_synchronized",
    "next_l1_manager_id",
    "validate_read_locks",
]


def __getattr__(name: str) -> object:
    """Keep the original package exports without importing all four managers."""
    if name in __all__ and name.endswith("L1Manager"):
        module = name.removesuffix("L1Manager").lower()
        return getattr(importlib.import_module(f"{__name__}.{module}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
