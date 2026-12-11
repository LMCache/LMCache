# SPDX-License-Identifier: Apache-2.0
"""Name the KV cache dtype that goes into an object identity.

The server cannot derive it from a registration, so each integration reports
the dtype it actually writes through the request tags.
"""

# Standard
from typing import Any

#: Identity tag key inside ``ObjectKeyIdentity.tags``.
KV_DTYPE_TAG_KEY = "kv_dtype"

#: Request-configuration key that turns into an identity tag. It is part of the
#: object name, so the value stays short.
KV_DTYPE_TAG_NAME = f"lmcache.tag.{KV_DTYPE_TAG_KEY}"

#: Per-token-head modes have long names, so they get short codes.
_ENGINE_DTYPE_CODES = {
    "fp8_per_token_head": "f8pth",
    "int8_per_token_head": "i8pth",
}

_MODEL_DTYPE_CODES = {
    "bfloat16": "bf16",
    "float16": "f16",
    "float32": "f32",
    "float64": "f64",
    "float8_e4m3fn": "f8e4m3",
    "float8_e4m3fnuz": "f8e4m3uz",
    "float8_e5m2": "f8e5m2",
    "float8_e5m2fnuz": "f8e5m2uz",
    "int8": "i8",
}


def kv_dtype_tag_code(dtype: Any) -> str:
    """Return the tag value for a torch dtype, dtype name, or engine string.

    Unknown engine strings are kept verbatim so two modes cannot collide.
    """
    if dtype is None:
        return ""
    name = str(dtype).removeprefix("torch.")
    if name in _MODEL_DTYPE_CODES:
        return _MODEL_DTYPE_CODES[name]
    return _ENGINE_DTYPE_CODES.get(name, name)
