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
    """Create a configured request server for the selected transport.

    Args:
        modules: Ordered business modules composing the cache server.
        mp_config: Multiprocess server configuration for the gRPC request server.
            Both transports load the same accepted request keys and enforce
            them on every request; keys also protect the HTTP API.

    Returns:
        Configured, but not yet started, request server.
    """
    # First Party
    from lmcache.v1.multiprocess.transport.grpc_impl.server_builder import (
        build_grpc_request_server,
    )

    return build_grpc_request_server(modules, mp_config)
