# SPDX-License-Identifier: Apache-2.0
"""HTTP wire models for the MP server's ``/cache/*`` endpoints.

These describe request bodies only -- the HTTP boundary. FastAPI validates them
(field types -> 422) before a handler runs; semantic validation and responses
belong to the ``cache_control`` services. ``Tier`` is imported from the domain
(it is cache vocabulary, not an HTTP type).
"""

# Standard
from collections.abc import Mapping
from dataclasses import field
from typing import Annotated, TypeAlias

# Third Party
from pydantic import ConfigDict, Field, StrictBool
from pydantic.dataclasses import dataclass

# First Party
from lmcache.v1.common.frozen_dict import freeze_dict
from lmcache.v1.distributed.api import EncodedObjectKey, Tier, validate_identity_tags
from lmcache.v1.multiprocess.cache_control.key_resolver import (
    MAX_KEYS_PER_REQUEST,
    MAX_TOKEN_IDS,
)
from lmcache.v1.multiprocess.cache_control.object_service import MAX_DELETE_BATCH

_REQUEST_CONFIG = ConfigDict(extra="forbid")
_Identifier: TypeAlias = Annotated[str, Field(min_length=1, max_length=1024)]
_Salt: TypeAlias = Annotated[str, Field(max_length=128)]
_Index: TypeAlias = Annotated[int, Field(strict=True, ge=0, le=2**31 - 1)]
_Tags: TypeAlias = Annotated[
    Mapping[_Identifier, Annotated[str, Field(max_length=1024)]],
    Field(max_length=64),
]


@dataclass(frozen=True, config=_REQUEST_CONFIG)
class _HTTPObjectKey(EncodedObjectKey):
    """Constrain the nested HTTP representation without changing shared keys."""

    chunk_hash_hex: Annotated[str, Field(min_length=2, max_length=256)]
    model_name: _Identifier
    kv_rank: Annotated[int, Field(strict=True, ge=0, le=2**32 - 1)]
    object_group_id: _Index = 0
    cache_salt: _Salt = ""
    tags: _Tags = field(default_factory=dict)


@dataclass(frozen=True, config=_REQUEST_CONFIG)
class DeleteObjectsRequest:
    """Wire body for ``DELETE /cache/objects``.

    Key-addressed delete for L1, L2, or both. ``keys`` field types are validated
    by FastAPI along with the batch cap (422). The service checks
    ``ObjectKey`` invariants. ``tier`` selects the tier(s) -- ``l1`` / ``l2`` /
    ``all`` (default ``l2`` for backward compatibility with the eviction loop).
    ``force`` deletes L1 keys even if read/write-locked. ``adapter`` selects an
    L2 adapter, else the primary (ignored when ``tier`` is ``l1``).
    """

    keys: Annotated[list[_HTTPObjectKey], Field(max_length=MAX_DELETE_BATCH)]
    tier: Tier = Tier.L2
    force: StrictBool = False
    adapter: _Identifier | None = None


@dataclass(frozen=True, config=_REQUEST_CONFIG)
class PrefetchRequest:
    """Wire body for ``POST /cache/prefetches``.

    Supply exactly one form. ``token_ids`` (with ``model_name`` /
    ``world_size``): the server resolves the per-rank keys of the sequence's
    whole chunks itself. ``keys``: each key names a chunk, which is warmed in
    every object group and rank; this reaches a chunk in the middle of a
    prompt without its prefix chunks. ``source_tier`` / ``target_tier`` are
    request data (today only ``l2`` -> ``l1``). Both forms accept an optional
    ``engine_id`` to select a registered layout.

    Raises:
        ValueError: both or neither of ``keys`` / ``token_ids`` is supplied,
            ``token_ids`` comes without ``model_name`` or a ``world_size`` of
            at least 1, there are more than ``MAX_KEYS_PER_REQUEST`` keys, a
            key cannot convert into an ``ObjectKey``, or a tag is invalid
            (surfaced as 422).
    """

    model_name: Annotated[str, Field(max_length=1024)] = ""
    world_size: Annotated[int, Field(strict=True, ge=0, le=255)] = 0
    token_ids: Annotated[list[_Index], Field(max_length=MAX_TOKEN_IDS)] = field(
        default_factory=list
    )
    cache_salt: _Salt = ""
    source_tier: Tier = Tier.L2
    target_tier: Tier = Tier.L1
    tags: _Tags = field(default_factory=dict)
    keys: Annotated[list[_HTTPObjectKey], Field(max_length=MAX_KEYS_PER_REQUEST)] = (
        field(default_factory=list)
    )
    engine_id: _Identifier | None = None

    def __post_init__(self) -> None:
        if bool(self.keys) == bool(self.token_ids):
            raise ValueError("supply exactly one of 'keys' or 'token_ids'")
        if self.token_ids and not self.model_name:
            raise ValueError("'model_name' is required with 'token_ids'")
        if self.token_ids and self.world_size < 1:
            raise ValueError("'world_size' (>= 1) is required with 'token_ids'")
        for encoded in self.keys:
            encoded.to_object_key()
        validate_identity_tags(self.tags)
        object.__setattr__(self, "tags", freeze_dict(self.tags, sort_keys=True))


@dataclass(frozen=True, config=_REQUEST_CONFIG)
class ClearRequest:
    """Wire body for ``POST /cache/clear``.

    ``tier`` is request data (today only ``l1``). ``force=true`` means active
    locks may be ignored if the implementation supports forced cleanup.
    """

    tier: Tier = Tier.L1
    force: StrictBool = False


@dataclass(frozen=True, config=_REQUEST_CONFIG)
class ChecksumRequest:
    """Wire body for ``POST /cache/checksums``.

    ``block_ids`` are the target GPU block IDs; ``chunk_size`` blocks are hashed
    per chunk. ``instance_id`` selects the GPU context; ``layerwise`` returns
    per-layer digests.
    """

    block_ids: Annotated[list[_Index], Field(min_length=1, max_length=1_000_000)]
    chunk_size: Annotated[int, Field(strict=True, ge=1, le=2**31 - 1)]
    instance_id: Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)] = 0
    layerwise: StrictBool = False
