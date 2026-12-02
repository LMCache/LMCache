# SPDX-License-Identifier: Apache-2.0
"""Compatibility imports for LMCache in-process and external plugins."""

# First Party
from lmcache.v1.server_common.http.router_discovery import discover_api_routers

__all__ = ["discover_api_routers"]
