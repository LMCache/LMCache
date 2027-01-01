# SPDX-License-Identifier: Apache-2.0
"""A bad handshake request must not stop the transfer-channel server replying.

The handshake server is a ZMQ REP socket, which must reply before it can
receive again. Each case runs in a fresh interpreter with fake ``nixl`` and
``mooncake`` packages, so no real SDK is needed.
"""

# Standard
import subprocess
import sys

# Third Party
import pytest

_PROBE = """
import importlib, socket, sys, types

import msgspec
import zmq

backend, bad = sys.argv[1:]


class Fake:
    def __init__(self, *args, **kwargs): ...

    def __getattr__(self, name):
        return lambda *args, **kwargs: b"x"

    def get_rpc_port(self):
        return 18591

    def initialize(self, *args):
        return 0


for pkg in ("nixl", "mooncake"):
    sys.modules[pkg] = types.ModuleType(pkg)
sys.modules["nixl._api"] = types.SimpleNamespace(
    nixl_agent=Fake, nixl_agent_config=Fake
)
sys.modules["mooncake.engine"] = types.SimpleNamespace(TransferEngine=Fake)

from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.transfer_channel import (
    delete_transfer_channel_context,
    initialize_transfer_channel_context,
)

impl = importlib.import_module(
    "lmcache.v1.distributed.transfer_channel.impl.%s_impl" % backend
)


def request(url, payload):
    sock = zmq.Context.instance().socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, 3000)
    sock.connect("tcp://" + url)
    try:
        sock.send(payload)
        return sock.recv()
    except zmq.Again:
        return None
    finally:
        sock.close()


with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    url = "127.0.0.1:%d" % s.getsockname()[1]
fields = {"nixl": dict(agent_name="p", agent_meta=b"m")}.get(
    backend, dict(advertise_url=url, session_id="p:1", buffer_base_ptr=1)
)
initialize_transfer_channel_context(
    backend, L1MemoryDesc(ptr=4096, size=4096, align_bytes=256), url, url
)
try:
    wrong_type = msgspec.msgpack.encode(impl.InitResp(**fields))
    bad_request = {"garbage": b"\\x00garbage", "wrong_type": wrong_type}[bad]
    assert request(url, bad_request) is not None, "no reply to the bad request"
    reply = request(url, msgspec.msgpack.encode(impl.InitReq(**fields)))
    assert reply, "server stopped replying after the bad request"
    msg = msgspec.msgpack.decode(reply, type=impl.HandshakeMsg)
    assert isinstance(msg, impl.InitResp)
finally:
    delete_transfer_channel_context()
    zmq.Context.instance().term()
"""


@pytest.mark.parametrize("backend", ["nixl", "mooncake_te"])
@pytest.mark.parametrize("bad_request", ["garbage", "wrong_type"])
def test_bad_request_gets_reply_and_server_keeps_serving(
    backend: str, bad_request: str
) -> None:
    """The bad request gets some reply, then a valid InitReq gets an InitResp."""
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, backend, bad_request],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
