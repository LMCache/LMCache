# SPDX-License-Identifier: Apache-2.0
"""Request client factory selected by endpoint URL scheme."""

# Future
from __future__ import annotations

# Standard
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.client.transport.grpc_impl.client import GrpcMultiprocessClient

_GRPC_SCHEMES = frozenset({"grpc", "grpc+unix"})


def _normalize_server_url(server_url: str) -> tuple[str, str]:
    url = server_url.strip()
    if not url:
        raise ValueError("Request client server URL must not be empty")
    if "://" not in url:
        return "grpc", f"grpc://{url}"

    scheme, target = url.split("://", 1)
    scheme = scheme.lower()
    if not scheme or not target:
        raise ValueError(f"Invalid request client server URL: {server_url!r}")
    if scheme == "tcp":
        scheme = "grpc"
    return scheme, f"{scheme}://{target}"


class RequestClientFactory:
    """Create a transport-specific request client from a server URL."""

    @staticmethod
    def create(
        server_url: str,
        *,
        context: Any | None = None,
        api_key: str | None = None,
    ) -> GrpcMultiprocessClient:
        """Create a request client selected by ``server_url`` scheme.

        Bare ``host:port`` and ``tcp://host:port`` endpoints default to
        ``grpc://``. Supported schemes: ``grpc://`` and ``grpc+unix://``.

        Args:
            server_url: Multiprocess server endpoint, optionally without a
                scheme for the default transport.
            context: Optional transport context; transports that do not need a
                context ignore it.
            api_key: Optional request-transport API key. If omitted, falls back
                to the shared key environment variables.

        Returns:
            A method-oriented request client for the selected transport.

        Raises:
            ValueError: If the URL is empty, malformed, or uses an unsupported
                scheme.
        """
        scheme, normalized_url = _normalize_server_url(server_url)
        if scheme in _GRPC_SCHEMES:
            # First Party
            from lmcache.v1.client.transport import grpc_impl

            return grpc_impl.create_request_client(
                normalized_url,
                context=context,
                api_key=api_key,
            )

        supported = sorted(_GRPC_SCHEMES)
        raise ValueError(
            f"Unsupported request client URL scheme {scheme!r}; "
            f"supported schemes: {supported}"
        )
