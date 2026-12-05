# SPDX-License-Identifier: Apache-2.0
"""Object key identities and the optional Rust backing store."""

# Standard
from collections.abc import Mapping
from dataclasses import FrozenInstanceError, dataclass, field
from typing import SupportsIndex

# First Party
from lmcache.v1.common.frozen_dict import freeze_dict

try:
    # First Party
    import lmcache.lmcache_rust_core as _native_core
except ModuleNotFoundError as exc:
    if exc.name != "lmcache.lmcache_rust_core":
        raise
    # The CLI and source-only distributions have no native extensions.
    _native_core = None


def validate_identity_tags(tags: Mapping[str, str]) -> None:
    """Validate identity tag names and values."""
    for name, value in tags.items():
        if not isinstance(name, str) or not name or not isinstance(value, str):
            raise ValueError("tags require non-empty string names and string values")


def require_native_object_keys() -> None:
    """Require the Rust key extension before starting a cache server.

    Raises:
        RuntimeError: The active installation has no Rust key extension.
    """
    if _native_core is None:
        raise RuntimeError(
            "The LMCache cache server requires lmcache.lmcache_rust_core. "
            "Install the full LMCache package with native extensions."
        )


@dataclass(frozen=True)
class ObjectKeyIdentity:
    """Matching fields shared by local objects and internal wire messages."""

    chunk_hash: bytes
    kv_rank: int
    model_name: str
    object_group_id: int = 0
    cache_salt: str = ""
    tags: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if "@" in self.model_name:
            raise ValueError("model_name must not contain '@'")
        if self.object_group_id < 0:
            raise ValueError("object_group_id must be >= 0")
        if any(char in self.cache_salt for char in "@/\\\x00"):
            raise ValueError("cache_salt must not contain '@', '/', '\\' or NUL")
        if len(self.cache_salt) > 128:
            raise ValueError("cache_salt exceeds max length 128")
        validate_identity_tags(self.tags)
        object.__setattr__(self, "tags", freeze_dict(self.tags, sort_keys=True))
        self.__dict__["_identity_initialized"] = True

    def __reduce_ex__(self, protocol: SupportsIndex) -> str | tuple[object, ...]:
        if type(self) in (ObjectKeyIdentity, _NativeObjectKeyIdentity):
            # Keep unpickling through the constructor, including on older releases.
            *fields, tags = _matching_fields(self)
            return ObjectKeyIdentity, (*fields, dict(tags))
        return super().__reduce_ex__(protocol)

    def __setstate__(
        self,
        state: dict[str, object] | tuple[dict[str, object] | None, dict[str, object]],
    ) -> None:
        if isinstance(self, _NativeObjectKeyIdentity):
            raise FrozenInstanceError(
                "cannot restore state on a native object key identity"
            )
        # Subclass defaults assigned by __new__ can be replaced during unpickling.
        if type(self) is ObjectKeyIdentity and (
            self.__dict__.get("_identity_initialized") or "chunk_hash" in self.__dict__
        ):
            raise FrozenInstanceError(
                "cannot restore state on an initialized object key identity"
            )
        if isinstance(state, tuple):
            attrs, slots = state
        else:
            attrs, slots = state, {}
        if attrs is not None:
            self.__dict__.update(attrs)
        for name, value in slots.items():
            object.__setattr__(self, name, value)
        if type(self) is ObjectKeyIdentity and hasattr(self, "tags"):
            object.__setattr__(self, "tags", freeze_dict(self.tags, sort_keys=True))
        self.__dict__["_identity_initialized"] = True


# Keep the public name used by existing pickles and older LMCache releases.
ObjectKeyIdentity.__module__ = "lmcache.v1.distributed.api"


class _NativeObjectKeyIdentity(ObjectKeyIdentity):
    __slots__ = ("_native_key",)

    _native_key: "_native_core.ObjectKey"

    def __new__(
        cls,
        chunk_hash: bytes,
        kv_rank: int,
        model_name: str,
        object_group_id: int = 0,
        cache_salt: str = "",
        tags: Mapping[str, str] | None = None,
    ):
        # dataclasses.replace calls this constructor directly. Rust cannot
        # preserve the equality or hashing of Python field subclasses.
        if tags is None:
            tags = {}
        if (
            _native_core is not None
            and type(chunk_hash) is bytes
            and type(kv_rank) is int
            and type(model_name) is str
            and type(object_group_id) is int
            and type(cache_salt) is str
            and all(
                type(name) is str and type(value) is str for name, value in tags.items()
            )
        ):
            return super().__new__(cls)
        return ObjectKeyIdentity(
            chunk_hash=chunk_hash,
            kv_rank=kv_rank,
            model_name=model_name,
            object_group_id=object_group_id,
            cache_salt=cache_salt,
            tags=tags,
        )

    def __setattr__(self, name: str, value: object) -> None:
        raise FrozenInstanceError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        raise FrozenInstanceError(f"cannot delete field {name!r}")

    def __init__(
        self,
        chunk_hash: bytes,
        kv_rank: int,
        model_name: str,
        object_group_id: int = 0,
        cache_salt: str = "",
        tags: Mapping[str, str] | None = None,
    ) -> None:
        if hasattr(self, "_native_key"):
            raise FrozenInstanceError("cannot reinitialize object key identity")
        if tags is not None:
            validate_identity_tags(tags)
        object.__setattr__(
            self,
            "_native_key",
            _native_core.ObjectKey(
                chunk_hash,
                model_name,
                kv_rank,
                object_group_id,
                cache_salt,
                dict(tags) if tags is not None else {},
            ),
        )

    @property
    def native_key(self) -> "_native_core.ObjectKey":
        return self._native_key

    @property
    def chunk_hash(self) -> bytes:
        return self._native_key.chunk_hash

    @property
    def kv_rank(self) -> int:
        return self._native_key.kv_rank

    @property
    def model_name(self) -> str:
        return self._native_key.model_name

    @property
    def object_group_id(self) -> int:
        return self._native_key.object_group_id

    @property
    def cache_salt(self) -> str:
        return self._native_key.cache_salt

    @property
    def tags(self) -> Mapping[str, str]:
        return freeze_dict(self._native_key.tags)

    def __eq__(self, other: object) -> bool:
        if type(other) is _NativeObjectKeyIdentity:
            return self._native_key == other.native_key
        if type(other) is ObjectKeyIdentity:
            return _matching_fields(self) == _matching_fields(other)
        return NotImplemented

    # Native identities can compare equal to Python identities.
    __hash__ = ObjectKeyIdentity.__hash__


def _matching_fields(
    identity: ObjectKeyIdentity,
) -> tuple[bytes, int, str, int, str, Mapping[str, str]]:
    return (
        identity.chunk_hash,
        identity.kv_rank,
        identity.model_name,
        identity.object_group_id,
        identity.cache_salt,
        identity.tags,
    )
