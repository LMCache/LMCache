# SPDX-License-Identifier: Apache-2.0

# Standard
import importlib

# First Party
from lmcache.v1.distributed.config import EvictionConfig, _l1_eviction_policy
from lmcache.v1.distributed.eviction import EvictionPolicy
from lmcache.v1.distributed.eviction_policy.arc import ARCEvictionPolicy
from lmcache.v1.distributed.eviction_policy.fifo import FIFOEvictionPolicy
from lmcache.v1.distributed.eviction_policy.isolated_lru import (
    IsolatedLRUEvictionPolicy,
)
from lmcache.v1.distributed.eviction_policy.lru import LRUEvictionPolicy
from lmcache.v1.distributed.eviction_policy.noop import NoOpEvictionPolicy


def CreateEvictionPolicy(eviction_config: EvictionConfig) -> EvictionPolicy:
    """
    Factory method to create an eviction policy based on the provided configuration.

    Args:
        eviction_config (EvictionConfig): The configuration for the eviction policy.

    Returns:
        An instance of the specified eviction policy.
    """
    if eviction_config.eviction_policy == "LRU":
        return LRUEvictionPolicy()
    elif eviction_config.eviction_policy == "FIFO":
        return FIFOEvictionPolicy()
    elif eviction_config.eviction_policy == "ARC":
        return ARCEvictionPolicy()
    elif eviction_config.eviction_policy == "IsolatedLRU":
        return IsolatedLRUEvictionPolicy()
    elif eviction_config.eviction_policy == "noop":
        return NoOpEvictionPolicy()
    else:
        raise ValueError(
            f"Unsupported eviction policy: {eviction_config.eviction_policy}"
        )


def create_l1_eviction_policy(config: EvictionConfig) -> EvictionPolicy:
    """Construct one policy for an L1 controller at startup.

    Args:
        config: A built-in policy name or a trusted module:Class in the
            eviction_policy field. External classes take no arguments.

    Returns:
        A new eviction policy for this L1.

    Raises:
        ValueError: The selector or policy implementation is invalid.
        ImportError: The selected module could not be imported.
        AttributeError: The module does not define the selected class.
        Exception: The selected constructor failed.
    """
    selector = config.eviction_policy
    if ":" not in selector:
        return CreateEvictionPolicy(config)

    module, name = _l1_eviction_policy(selector).split(":")
    cls = getattr(importlib.import_module(module), name)
    if not isinstance(cls, type) or not issubclass(cls, EvictionPolicy):
        raise ValueError(f"{selector} must be an EvictionPolicy subclass")

    policy = cls()
    if policy.support_isolation:
        raise ValueError(f"{selector} requires cache_salt, which L1 does not supply")

    # EvictionPolicy declares abstract methods but does not use ABCMeta.
    for method in (
        "register_eviction_destination",
        "on_keys_created",
        "on_keys_reserved",
        "on_keys_touched",
        "on_keys_removed",
        "get_eviction_actions",
    ):
        callback = getattr(policy, method, None)
        if not callable(callback) or getattr(callback, "__isabstractmethod__", False):
            raise ValueError(f"{selector} must implement {method}")
    return policy
