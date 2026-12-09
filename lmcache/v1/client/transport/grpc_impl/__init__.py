# SPDX-License-Identifier: Apache-2.0
"""gRPC request client for multiprocess requests."""

# Future
from __future__ import annotations

# Standard
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.client.transport.grpc_impl.client import GrpcMultiprocessClient


def create_request_client(
    server_url: str,
    *,
    api_key: str | None = None,
) -> GrpcMultiprocessClient:
    """Create a generated-stub gRPC request client.

    Args:
        server_url: gRPC endpoint selected by the request client factory.
        api_key: Optional explicit request credential. Environment request-key
            sources are used when omitted.

    Returns:
        A method-oriented gRPC request client.
    """
    # First Party
    from lmcache.v1.client.transport.grpc_impl.client import (
        GrpcMultiprocessClient,
    )
    from lmcache.v1.transport.auth import load_request_client_api_key

    return GrpcMultiprocessClient(
        server_url, api_key=load_request_client_api_key(api_key)
    )
