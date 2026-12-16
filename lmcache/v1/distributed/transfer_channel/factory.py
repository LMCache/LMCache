# SPDX-License-Identifier: Apache-2.0
"""Factory registry for transfer channel contexts.

Each implementation under ``impl/`` registers a factory and an optional L1
configuration check via ``register_transfer_channel_factory`` at import time.
``create_transfer_channel_context`` looks the factory up by transfer-channel
type name and invokes it.
"""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

# First Party
from lmcache.v1.common.logging import init_logger

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.config import L1MemoryManagerConfig
    from lmcache.v1.distributed.internal_api import L1MemoryDesc
    from lmcache.v1.distributed.transfer_channel.abstract import (
        TransferChannelContext,
    )

logger = init_logger(__name__)

# A factory creates a ``TransferChannelContext``. It is always called with the
# keyword arguments ``l1_memory_desc``, ``listen_url`` and ``advertise_url``,
# plus any implementation-specific keyword arguments forwarded by the caller.
TransferChannelFactory = Callable[..., "TransferChannelContext"]
L1ConfigValidator = Callable[["L1MemoryManagerConfig"], None]


@dataclass(frozen=True)
class _TransferChannelRegistration:
    factory: TransferChannelFactory
    validate_l1_config: L1ConfigValidator | None


_TRANSFER_CHANNEL_FACTORY_REGISTRY: dict[str, _TransferChannelRegistration] = {}


def register_transfer_channel_factory(
    transfer_channel_type: str,
    factory: TransferChannelFactory,
    *,
    validate_l1_config: L1ConfigValidator | None = None,
) -> None:
    """Register a factory that creates a context for ``transfer_channel_type``.

    Each implementation module should call this at import time.

    Args:
        transfer_channel_type: The type name to register the factory under
            (e.g. ``"nixl"``).
        factory: A callable invoked with the keyword arguments
            ``l1_memory_desc``, ``listen_url``, ``advertise_url`` and any
            implementation-specific keyword arguments, returning a
            ``TransferChannelContext``.
        validate_l1_config: Optional check of the effective L1 configuration
            before MP allocates L1. Validators must not modify the configuration.

    Raises:
        ValueError: If a factory is already registered for this type name.
    """
    if transfer_channel_type in _TRANSFER_CHANNEL_FACTORY_REGISTRY:
        raise ValueError(
            f"Transfer channel factory already registered: {transfer_channel_type!r}"
        )
    _TRANSFER_CHANNEL_FACTORY_REGISTRY[transfer_channel_type] = (
        _TransferChannelRegistration(factory, validate_l1_config)
    )


def validate_transfer_channel_l1_config(
    transfer_channel_type: str,
    memory: L1MemoryManagerConfig,
) -> None:
    """Check L1 settings without creating a transfer channel context.

    Skip channels without a registered check. Unknown channel types are
    still rejected at context creation.

    Args:
        transfer_channel_type: Selected transfer channel name.
        memory: L1 memory configuration with any MP overrides applied.

    Raises:
        ValueError: If the channel rejects the L1 settings.
    """
    registration = _TRANSFER_CHANNEL_FACTORY_REGISTRY.get(transfer_channel_type)
    if registration is not None and registration.validate_l1_config is not None:
        registration.validate_l1_config(memory)


def create_transfer_channel_context(
    transfer_channel_type: str,
    l1_memory_desc: "L1MemoryDesc",
    listen_url: str,
    advertise_url: str,
    **kwargs,
) -> "TransferChannelContext":
    """Create a transfer channel context using the registered factory.

    Args:
        transfer_channel_type: The type name of the implementation to create
            (e.g. ``"nixl"``).
        l1_memory_desc: Describes the L1 memory region to register.
        listen_url: ``host:port`` this peer's server binds to.
        advertise_url: ``host:port`` this peer advertises as its identity.
        **kwargs: Implementation-specific keyword arguments forwarded to the
            factory.

    Returns:
        A new ``TransferChannelContext`` instance.

    Raises:
        ValueError: If no factory is registered for ``transfer_channel_type``.
    """
    registration = _TRANSFER_CHANNEL_FACTORY_REGISTRY.get(transfer_channel_type)
    if registration is None:
        known = sorted(_TRANSFER_CHANNEL_FACTORY_REGISTRY)
        raise ValueError(
            f"Unsupported transfer_channel_type: {transfer_channel_type!r}. "
            f"Registered types: {known}"
        )

    return registration.factory(
        l1_memory_desc=l1_memory_desc,
        listen_url=listen_url,
        advertise_url=advertise_url,
        **kwargs,
    )
