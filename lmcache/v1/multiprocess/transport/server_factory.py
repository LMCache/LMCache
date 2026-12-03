# SPDX-License-Identifier: Apache-2.0
"""Request server construction behind a transport-neutral boundary."""

# Future
from __future__ import annotations

# Standard
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.multiprocess.config import MPServerConfig
    from lmcache.v1.multiprocess.engine_module import EngineModule
    from lmcache.v1.multiprocess.transport.base import RequestServer


def create_request_server(
    modules: list[EngineModule],
    mp_config: MPServerConfig,
) -> RequestServer:
    """Create the configured gRPC request server.

    Args:
        modules: Ordered business modules composing the cache server.
        mp_config: Multiprocess server configuration. Accepted request keys
            are enforced on every request; they also protect the HTTP API.

    Returns:
        Configured, but not yet started, request server.
    """
    # First Party
    from lmcache.v1.multiprocess.transport.grpc_impl.server_builder import (
        build_grpc_request_server,
    )

    return build_grpc_request_server(modules, mp_config)
