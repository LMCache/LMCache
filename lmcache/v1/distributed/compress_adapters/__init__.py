# SPDX-License-Identifier: Apache-2.0
"""Factory registration for accelerated KV compression serde adapters.

Registers the "accel_kv_compress" serde type with the LMCache serde factory.
This module is imported by the distributed package __init__ to ensure
registration happens at startup.

Integration via SerdeL2AdapterWrapper: registered as serde type
"accel_kv_compress", creates AccelCompressSerdeProcessor for
serialize/deserialize.
The wrapper can be paired with any L2AdapterInterface (DramL2Adapter for
in-DRAM compression, SSD adapter for offload, etc.).

Config example:
    {
        "serde": {
            "type": "accel_kv_compress",
            "backend": "iaxl",
            "dtype": "bfloat16",
            "num_groups": 1,
            "max_workers": 4
        }
    }

``backend`` names a backend registered with
:func:`~lmcache.v1.distributed.compress_adapters.backend.register_compress_backend`;
the keys other than ``backend``, ``num_groups`` and ``max_workers`` go to its
factory.
The built-in ``iaxl`` backend (intel-accel-for-llm) compresses on QAT, IAA or
CPU workers. ``dtype`` names the KV element type; iaxl's ``IAXL_*``
environment variables select data shuffling and lossy truncation.

``num_groups`` splits each object into that many independently decodable
groups. Under a layer-major layout, setting it to the number of layer groups
makes one group one N-layer slice, so a consumer can decompress and use layer
groups one at a time instead of waiting for the whole chunk.
"""

# First Party
from lmcache.v1.distributed.compress_adapters import iaxl_backend  # noqa: F401
from lmcache.v1.distributed.compress_adapters.backend import (
    create_compress_backend,
)
from lmcache.v1.distributed.compress_adapters.serde import (
    AccelCompressDeserializer,
    AccelCompressSerdeProcessor,
    AccelCompressSerializer,
)
from lmcache.v1.distributed.serde.base import SerdeProcessor
from lmcache.v1.distributed.serde.factory import register_serde_factory

_SERDE_KEYS = ("backend", "num_groups", "max_workers")


def _create_accel_kv_compress(kwargs: dict[str, object]) -> SerdeProcessor:
    """Factory function for the 'accel_kv_compress' serde type."""
    backend = create_compress_backend(
        str(kwargs.get("backend", "iaxl")).lower(),
        {k: v for k, v in kwargs.items() if k not in _SERDE_KEYS},
    )

    max_workers = int(kwargs.get("max_workers", 1))  # type: ignore[call-overload]
    num_groups = int(kwargs.get("num_groups", 1))  # type: ignore[call-overload]

    serializer = AccelCompressSerializer(backend=backend, num_groups=num_groups)
    deserializer = AccelCompressDeserializer(backend=backend)

    return AccelCompressSerdeProcessor(
        serializer=serializer,
        deserializer=deserializer,
        max_workers=max_workers,
    )


# Register serde factory on import
register_serde_factory("accel_kv_compress", _create_accel_kv_compress)
