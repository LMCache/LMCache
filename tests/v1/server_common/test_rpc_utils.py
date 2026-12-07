# SPDX-License-Identifier: Apache-2.0

# Standard
from unittest.mock import patch

# First Party
from lmcache.v1.server_common.rpc_utils import get_ip


def test_get_ip_returns_route_selected_address() -> None:
    """Return the local IPv4 address chosen by the socket."""
    with patch("socket.socket") as socket:
        socket.return_value.getsockname.return_value = ("192.0.2.10", 12345)

        assert get_ip() == "192.0.2.10"


def test_get_ip_returns_loopback_when_route_lookup_fails() -> None:
    """Use loopback when the host has no route to the probe address."""
    with patch("socket.socket") as socket:
        socket.return_value.connect.side_effect = OSError("network unreachable")

        assert get_ip() == "127.0.0.1"
