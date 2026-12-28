# SPDX-License-Identifier: Apache-2.0
"""
SDK for retrieving Q tensors.
"""

# Future
from __future__ import annotations

# First Party
from lmcache.sdk.context import LMCacheSDKCacheKind, LMCacheSDKContext
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)


def connect(
    url: str,
    http_url: str,
    model_name: str,
    timeout: float = 60.0,
    *,
    engine_id: str | None = None,
) -> LMCacheSDKContext:
    """Connect to the LMCache server and return a context for Q cache.
    The technique to get the query tensors are the same as KV cache,
    however, specific model name prefix needs to be used.

    Args:
        url: Multiprocess request endpoint.
        http_url: The HTTP URL of the LMCache server.
        model_name: The original model name.
        timeout: The timeout for the connection.
        engine_id: Select a specific engine registration for this model.

    Returns:
        An LMCacheSDKContext instance for Q cache.
    """
    ctx = LMCacheSDKContext(
        url=url,
        http_url=http_url,
        model_name=model_name,
        kind=LMCacheSDKCacheKind.QUERY,
        timeout=timeout,
        engine_id=engine_id,
    )
    ctx.register_caches()
    return ctx
