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


def validate_identity_tags(tags: Mapping[str, str]) -> None:
    """Validate identity tag names and values."""
    for name, value in tags.items():
        if not isinstance(name, str) or not name or not isinstance(value, str):
            raise ValueError("tags require non-empty string names and string values")


def identity_tags_match(
    stored_tags: Mapping[str, str],
    query_tags: Mapping[str, str],
    *,
    optional_tags: frozenset[str] = frozenset(),
) -> bool:
    """Compare stored identity tags with a query.

    Args:
        stored_tags: Tags from an existing object key.
        query_tags: Tags specified by the query.
        optional_tags: Tag names whose stored values can be ignored when the
            name is absent from the query.

    Returns:
        Whether the tags match exactly after ignoring those stored values.
    """
    ignored_tags = optional_tags.difference(query_tags)
    if not ignored_tags:
        return stored_tags == query_tags
    return {
        name: value for name, value in stored_tags.items() if name not in ignored_tags
    } == query_tags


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

    def derive(
        self,
        chunk_hash: bytes | None = None,
        kv_rank: int | None = None,
    ) -> "ObjectKeyIdentity":
        """Copy this identity, replacing the chunk hash and/or kv rank.

        Skips ``__post_init__``: neither replaced field carries a
        construction invariant, and every other field is taken, already
        validated and frozen, from this instance. The copy shares this
        identity's ``tags`` mapping, so bulk key expansion validates and
        freezes the tags once per template instead of once per key.

        Args:
            chunk_hash: Replacement content hash; this identity's when None.
            kv_rank: Replacement packed KV rank; this identity's when None.

        Returns:
            A new identity equal to one the constructor would build from
            the same field values.
        """
        new = object.__new__(ObjectKeyIdentity)
        set_attr = object.__setattr__
        set_attr(
            new,
            "chunk_hash",
            chunk_hash if chunk_hash is not None else self.chunk_hash,
        )
        set_attr(new, "kv_rank", kv_rank if kv_rank is not None else self.kv_rank)
        set_attr(new, "model_name", self.model_name)
        set_attr(new, "object_group_id", self.object_group_id)
        set_attr(new, "cache_salt", self.cache_salt)
        set_attr(new, "tags", self.tags)
        return new
