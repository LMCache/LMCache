# SPDX-License-Identifier: Apache-2.0
# Standard
import socket

# First Party
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)


def get_ip() -> str:
    """Return the local IPv4 address selected for the default route.

    Returns:
        The route-selected source address, or the loopback address if the
        route cannot be determined.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # "Connect" to a public IP — just to determine local IP
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        logger.warning(
            "Failed to get local IP address. Falling back to loopback address."
        )
        return "127.0.0.1"  # Fallback to loopback
    finally:
        s.close()
