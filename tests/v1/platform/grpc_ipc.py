# SPDX-License-Identifier: Apache-2.0
"""Exercise the MP registration wire format with real device IPC descriptors."""

# Standard
from collections.abc import Sequence

# First Party
from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper
from lmcache.v1.transport.grpc._proto_gen.lmcache_driven_service_pb2 import (
    RegisterKvCacheRequest,
)
from lmcache.v1.transport.grpc.codecs.common import get_message_codecs


def encode_wrappers(wrappers: Sequence[DeviceIPCWrapper]) -> bytes:
    """Serialize the KV wrapper list sent when a worker registers its cache."""
    request = RegisterKvCacheRequest()
    (codec,) = get_message_codecs()
    for wrapper in wrappers:
        codec.writer(request.kv_cache.add(), wrapper)
    return request.SerializeToString()


def decode_wrappers(payload: bytes) -> list[DeviceIPCWrapper]:
    """Reconstruct the registered wrappers on the receiving process."""
    (codec,) = get_message_codecs()
    return [
        codec.reader(item)
        for item in RegisterKvCacheRequest.FromString(payload).kv_cache
    ]
