# SPDX-License-Identifier: Apache-2.0
"""
SDK for retrieving and storing KV cache tensors.
"""

# Future
from __future__ import annotations

# Standard
from contextlib import ExitStack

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
) -> "LMCacheSDKContext":
    """Create and initialize the LMCache SDK context.

    Args:
        url: Multiprocess request endpoint.
        http_url: HTTP endpoint URL for fetching server configuration.
        model_name: Model name used by the running LMCache server instance.
        timeout: Timeout in seconds for blocking server calls. Defaults to 60.
        engine_id: Select a specific engine registration for this model.

    Returns:
        An initialized LMCacheSDKContext instance.
        Ready to be passed to close(), retrieve(), and store() functions.
    """
    ctx = LMCacheSDKContext(
        url=url,
        http_url=http_url,
        model_name=model_name,
        kind=LMCacheSDKCacheKind.KV,
        timeout=timeout,
        engine_id=engine_id,
    )
    with ExitStack() as cleanup:
        cleanup.callback(ctx.close)
        ctx.register_caches()
        cleanup.pop_all()
    return ctx
