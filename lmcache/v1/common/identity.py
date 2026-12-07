# SPDX-License-Identifier: Apache-2.0
"""Identity fields shared by object keys and the gRPC wire messages.

They live in ``common`` because ``transport`` ships in the client wheel and
must not import the server-side ``distributed`` package.
"""

# Standard
from collections.abc import Mapping
from dataclasses import dataclass, field

# First Party
from lmcache.v1.common.frozen_dict import freeze_dict

#: Reserved identity slot for the engine's KV dtype signature. It is ``kv_dtype``
#: on the wire and in storage names so names written before the field existed
#: keep the same bytes; the field is the canonical in-memory representation.
ENGINE_DTYPE_TAG = "kv_dtype"


def validate_identity_tags(tags: Mapping[str, str]) -> None:
    """Validate identity tag names and values."""
    for name, value in tags.items():
        if not isinstance(name, str) or not name or not isinstance(value, str):
            raise ValueError("tags require non-empty string names and string values")


def identity_wire_tags(identity: "ObjectKeyIdentity") -> Mapping[str, str]:
    """Return the tag map that carries the reserved dtype slot.

    ``engine_dtype`` is a named identity field, but older readers (and the
    AES-GCM associated data written before it existed) only look at tags. Put
    the value back into the reserved ``kv_dtype`` slot at the wire boundary so
    both views describe the same identity.
    """
    tags = dict(identity.tags)
    if identity.engine_dtype:
        tags[ENGINE_DTYPE_TAG] = identity.engine_dtype
    return freeze_dict(tags, sort_keys=True)


@dataclass(frozen=True)
class ObjectKeyIdentity:
    """Matching fields shared by local objects and internal wire messages."""

    chunk_hash: bytes
    kv_rank: int
    model_name: str
    object_group_id: int = 0
    cache_salt: str = ""
    tags: Mapping[str, str] = field(default_factory=dict)
    engine_dtype: str = ""
    """The engine's declared KV dtype compatibility signature.

    Unlike request-scoped tags this changes the bytes the engine stores, so it
    is a fixed identity field. Empty means the engine did not report one.
    """

    def __post_init__(self) -> None:
        if "@" in self.model_name:
            raise ValueError("model_name must not contain '@'")
        if self.object_group_id < 0:
            raise ValueError("object_group_id must be >= 0")
        if any(char in self.cache_salt for char in "@/\\\x00"):
            raise ValueError("cache_salt must not contain '@', '/', '\\' or NUL")
        if len(self.cache_salt) > 128:
            raise ValueError("cache_salt exceeds max length 128")
        engine_dtype = self.engine_dtype
        tags = dict(self.tags)
        legacy = tags.pop(ENGINE_DTYPE_TAG, None)
        if legacy is not None:
            if engine_dtype and engine_dtype != legacy:
                raise ValueError(
                    f"engine_dtype conflicts with the legacy {ENGINE_DTYPE_TAG} tag"
                )
            engine_dtype = legacy
        if any(char in engine_dtype for char in "@/\\\x00"):
            raise ValueError("engine_dtype must not contain '@', '/', '\\' or NUL")
        if len(engine_dtype) > 256:
            raise ValueError("engine_dtype exceeds max length 256")
        validate_identity_tags(tags)
        object.__setattr__(self, "engine_dtype", engine_dtype)
        object.__setattr__(self, "tags", freeze_dict(tags, sort_keys=True))
