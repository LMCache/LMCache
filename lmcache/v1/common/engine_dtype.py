# SPDX-License-Identifier: Apache-2.0
"""Name the KV cache dtype that goes into an object identity.

The server cannot derive it from a registration, so each integration reports
the dtype it actually writes through the request tags.
"""

# Standard
from collections.abc import Mapping, Sequence
from typing import Any
import hashlib
import json

#: Request-configuration key that turns into an identity tag. It is part of the
#: object name, so the value stays short.
KV_DTYPE_TAG_NAME = "lmcache.tag.kv_dtype"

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


def kv_dtype_tag(cache_dtypes: Mapping[str, Sequence[Any]]) -> str:
    """Encode the actual dtypes of the KV cache groups for an object key.

    Args:
        cache_dtypes: Stable cache roles mapped to dtypes in layer/plane order.
            Engines use the same role names even if their allocation groups
            differ. An empty role has no effect.

    Returns:
        An empty string for no dtypes, one short code for a uniform typed cache, or
        a role-qualified signature for a mixed cache. Signatures longer than
        256 characters are replaced with a SHA-256 digest.
    """
    roles = {
        role: [kv_dtype_tag_code(dtype) for dtype in dtypes]
        for role, dtypes in cache_dtypes.items()
        if dtypes
    }
    distinct = {code for codes in roles.values() for code in codes}
    if len(distinct) <= 1 and distinct != {"uint8"}:
        return next(iter(distinct), "")

    # Keep vLLM's spelling and order for the main KV, convolution and SSM.
    order = dict.fromkeys(("attention", "mamba", "ssm", *sorted(roles)))
    groups = [
        (role, codes[:1] if len(set(codes)) == 1 and codes[0] != "uint8" else codes)
        for role in order
        if (codes := roles.get(role))
    ]
    readable = "|".join(
        ",".join(codes) if role == "attention" else f"{role}:{','.join(codes)}"
        for role, codes in groups
    )
    if len(readable) <= 256:
        return readable
    payload = json.dumps(groups, ensure_ascii=False, separators=(",", ":"))
    return f"sha256:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"
