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
            "max_workers": 4,
            "pipelined_load": false
        }
    }

``backend`` names a backend registered with
:func:`~lmcache.v1.distributed.compress_adapters.backend.register_compress_backend`;
the keys other than ``backend``, ``num_groups``, ``max_workers`` and
``pipelined_load`` go to its factory.
The built-in ``iaxl`` backend (intel-accel-for-llm) compresses on QAT, IAA or
CPU workers. ``dtype`` names the KV element type; iaxl's ``IAXL_*``
environment variables select data shuffling and lossy truncation.

``num_groups`` splits each object into that many independently decodable
groups. Under a layer-major layout, setting it to the number of layer groups
makes one group one N-layer slice, so a consumer can decompress and use layer
groups one at a time instead of waiting for the whole chunk.

``pipelined_load`` completes a load once the compressed bytes are in memory
and decompresses group by group in the background, so a layer-wise retrieve
can overlap decompression with its copies and the forward pass.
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

_SERDE_KEYS = ("backend", "num_groups", "max_workers", "pipelined_load")


def _create_accel_kv_compress(kwargs: dict[str, object]) -> SerdeProcessor:
    """Factory function for the 'accel_kv_compress' serde type."""
    backend = create_compress_backend(
        str(kwargs.get("backend", "iaxl")).lower(),
        {k: v for k, v in kwargs.items() if k not in _SERDE_KEYS},
    )

    max_workers = int(kwargs.get("max_workers", 1))  # type: ignore[call-overload]
    num_groups = int(kwargs.get("num_groups", 1))  # type: ignore[call-overload]
    pipelined_load = kwargs.get("pipelined_load", False)
    if not isinstance(pipelined_load, bool):
        raise ValueError(f"pipelined_load must be a boolean, got {pipelined_load!r}")

    serializer = AccelCompressSerializer(backend=backend, num_groups=num_groups)
    deserializer = AccelCompressDeserializer(backend=backend)

    return AccelCompressSerdeProcessor(
        serializer=serializer,
        deserializer=deserializer,
        max_workers=max_workers,
        pipelined_load=pipelined_load,
    )


# Register serde factory on import
register_serde_factory("accel_kv_compress", _create_accel_kv_compress)
