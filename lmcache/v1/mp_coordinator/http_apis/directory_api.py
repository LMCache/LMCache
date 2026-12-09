# SPDX-License-Identifier: Apache-2.0
"""Key-directory endpoints on the coordinator (fleet-level).

The ``/directory`` surface, thin over the :class:`KeyDirectory` carried
on the typed :class:`CoordinatorContext`: placement lookup, fragment
(blend) lookup, key, chunk and token-id listing, and stats — all read-only. The
directory is written by the cache-event stream, which arrives on
``POST /events`` (see :mod:`events_api`). See
``docs/design/v1/mp_coordinator/views/key_directory.md``.
"""

# Standard
from collections.abc import Mapping
from typing import cast
import asyncio

# Third Party
from fastapi import APIRouter, HTTPException, Query, Request

# First Party
from lmcache.v1.distributed.api import ObjectKey, Tier
from lmcache.v1.mp_coordinator.api import BlendMatch, BlendNamespace
from lmcache.v1.mp_coordinator.http_apis.dependencies import get_context
from lmcache.v1.mp_coordinator.schemas import (
    BlendLookupRequest,
    BlendLookupResponse,
    BlendMatchModel,
    DirectoryChunkInfo,
    DirectoryChunkKey,
    DirectoryChunkListResponse,
    DirectoryChunkPlacement,
    DirectoryKeyInfo,
    DirectoryKeyPlacements,
    DirectoryListResponse,
    DirectoryLookupRequest,
    DirectoryLookupResponse,
    decode_tokens,
)
from lmcache.v1.mp_coordinator.views.key_directory import (
    DirectoryStats,
    KeyDirectory,
    Placement,
)
from lmcache.v1.multiprocess.cache_control.key_resolver import (
    hash_token_ids,
    resolve_chunk_object_keys,
)

router = APIRouter()


@router.post("/directory/lookup")
async def lookup_placements(
    body: DirectoryLookupRequest, request: Request
) -> DirectoryLookupResponse:
    """Resolve keys — or a request's token sequence, or chunk hashes — to
    placements.

    The tokens form hashes ``token_ids`` with the fleet's token hasher
    and expands each complete chunk into its per-rank object keys.
    Chunk hashes are prefix-chained, so ``token_ids`` must be the
    request's full sequence from position 0; trailing incomplete chunks
    are ignored. The chunk-hash form expands each named chunk the same
    way, so a chunk in the middle of a prompt is reached without its
    prefix; without a world size, at each world size the directory holds
    the chunk at. Both then reach every object group the directory holds.

    Args:
        body: The keys to resolve, or the token sequence or chunk hashes
            and their key-resolution parameters.

    Returns:
        Chunk count plus one result per resolved key, in request order,
        each with its known placements, the chunk's token ids, and the
        key's access count. Unknown keys get empty lists and ``0``.

    Raises:
        HTTPException: 400 when the token sequence exceeds the
            per-request cap or a key field is invalid (tokens and
            chunk-hash forms).
    """
    ctx = get_context(request)
    directory = ctx.views.get(KeyDirectory)
    if body.keys:
        encoded_keys = list(body.keys)
        obj_keys = [encoded.to_object_key() for encoded in encoded_keys]
        chunks = len(obj_keys)
    else:
        try:
            if body.chunk_hashes and body.world_size is None:
                obj_keys = resolve_chunk_keys_at_stored_world_sizes(
                    directory,
                    body.chunk_hashes,
                    body.model_name,
                    body.cache_salt,
                    body.tags,
                )
                chunks = len(set(body.chunk_hashes))
            elif body.chunk_hashes:
                obj_keys, chunks = resolve_chunk_object_keys(
                    body.chunk_hashes,
                    body.model_name,
                    # The branch above takes chunk hashes without one.
                    cast(int, body.world_size),
                    body.cache_salt,
                    tags=body.tags,
                )
            else:
                obj_keys, chunks = resolve_chunk_object_keys(
                    hash_token_ids(ctx.token_hasher, body.token_ids),
                    body.model_name,
                    # The tokens form defaults to a single-GPU setup.
                    body.world_size or 1,
                    body.cache_salt,
                    tags=body.tags,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        obj_keys = directory.get_keys_across_object_groups(obj_keys)
        encoded_keys = [key.to_encoded_object_key() for key in obj_keys]
    placements = directory.lookup(obj_keys)
    keys_with_placements = [
        key
        for key, key_placements in zip(obj_keys, placements, strict=True)
        if key_placements
    ]
    # By tokens or hash, a chunk counts once across its ranks and object groups.
    chunks_found = (
        len(keys_with_placements)
        if body.keys
        else len({key.chunk_hash for key in keys_with_placements})
    )
    directory.record_lookup(
        "prefix", chunks_requested=chunks, chunks_found=chunks_found
    )
    token_ids = directory.get_token_ids([key.chunk_hash for key in obj_keys])
    access_counts = directory.get_access_counts(obj_keys)
    return DirectoryLookupResponse(
        chunks=chunks,
        results=[
            DirectoryKeyPlacements(
                key=encoded,
                placements=key_placements,
                token_ids=list(tokens),
                access_count=access_count,
            )
            for encoded, key_placements, tokens, access_count in zip(
                encoded_keys, placements, token_ids, access_counts, strict=True
            )
        ],
    )


@router.post("/directory/blend-lookup")
async def blend_lookup(
    body: BlendLookupRequest, request: Request
) -> BlendLookupResponse:
    """Find cached chunk content anywhere inside a query sequence.

    The fragment counterpart to ``/directory/lookup``: the query need not
    be a prefix, and each match reports both where the content sits in
    the query and where it sat when stored, so the caller can re-RoPE it.

    Matches are restricted to the namespace the body names.

    Args:
        body: The query tokens and the caller's key-resolution
            parameters.
        request: The FastAPI request carrying the coordinator context.

    Returns:
        Matched chunks, ascending by query position.
    """
    ctx = get_context(request)
    directory = ctx.views.get(KeyDirectory)
    tokens = decode_tokens(body.tokens_b64)
    namespace = BlendNamespace(
        model_name=body.model_name,
        cache_salt=body.cache_salt,
        world_size=body.world_size,
        tags=body.tags,
    )

    chunk_size = ctx.token_hasher.chunk_size

    def _match() -> BlendLookupResponse:
        """Run the fragment match, count it, and shape it for the wire."""
        matches = directory.blend_match(tokens, namespace)
        directory.record_lookup(
            "non_prefix",
            chunks_requested=len(tokens) // chunk_size,
            chunks_found=_covered_chunks(matches, chunk_size),
        )
        return BlendLookupResponse(
            matches=[
                BlendMatchModel(
                    chunk_hash=match.chunk_hash.hex(),
                    old_st=match.old_st,
                    cur_st=match.cur_st,
                )
                for match in matches
            ]
        )

    # The rolling hash walks the whole query — keep it off the event loop.
    return await asyncio.to_thread(_match)


@router.get("/directory/keys")
async def list_directory_keys(
    request: Request,
    tier: Tier = Tier.ALL,
    instance_id: str = "",
    backend: str = "",
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=1000, ge=1, le=10000),
    chunk_hash: str = "",
) -> DirectoryListResponse:
    """List directory keys and their placements, one page at a time.

    A snapshot for inspection: pages of a changing directory may skip
    or repeat keys.

    Args:
        request: The FastAPI request carrying the coordinator context.
        tier: Keep placements on this tier (``all`` keeps every tier).
        instance_id: Keep placements reported by this instance (empty
            keeps every instance).
        backend: Keep placements on this backend (empty keeps every
            backend).
        offset: Matching keys to skip.
        limit: Maximum keys to return.
        chunk_hash: Keep keys of this hex-encoded chunk hash, as
            ``GET /directory/chunks`` lists it, on any rank, object group,
            world size or tenant (empty keeps every key).

    Returns:
        The number of keys matching the filters plus the requested page,
        each key with its matching placements, the number of token ids
        known for its chunk, and its access count.

    Raises:
        HTTPException: 422 when ``chunk_hash`` is not hex.
    """
    directory = get_context(request).views.get(KeyDirectory)
    try:
        chunk_hash_bytes = bytes.fromhex(chunk_hash) if chunk_hash else None
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail=f"chunk_hash is not hex: {chunk_hash!r}"
        ) from exc

    def _scan() -> DirectoryListResponse:
        """Page the directory and shape the rows for the wire."""
        total, page = directory.list_keys(
            tier, instance_id, backend, offset, limit, chunk_hash=chunk_hash_bytes
        )
        token_ids = directory.get_token_ids([key.chunk_hash for key in page])
        access_counts = directory.get_access_counts(list(page))
        return DirectoryListResponse(
            total=total,
            keys=[
                DirectoryKeyInfo(
                    key=key.to_encoded_object_key(),
                    placements=placements,
                    num_tokens=len(tokens),
                    access_count=access_count,
                )
                for (key, placements), tokens, access_count in zip(
                    page.items(), token_ids, access_counts, strict=True
                )
            ],
        )

    # ``total`` walks every matching record — keep the scan off the event loop.
    return await asyncio.to_thread(_scan)


@router.get("/directory/chunks")
async def list_directory_chunks(
    request: Request,
    tier: Tier = Tier.ALL,
    instance_id: str = "",
    backend: str = "",
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=1000, ge=1, le=10000),
) -> DirectoryChunkListResponse:
    """List directory chunks and where they are held, one page at a time.

    One entry per chunk -- every key sharing its hash, model, cache salt
    and tags, on any rank, object group or world size -- so a caller gets
    the ``chunk_hash_hex`` values the ``chunk_hashes`` form takes without
    grouping ``GET /directory/keys`` rows itself. A snapshot for
    inspection: pages of a changing directory may skip or repeat chunks.

    Args:
        request: The FastAPI request carrying the coordinator context.
        tier: Keep placements on this tier (``all`` keeps every tier).
        instance_id: Keep placements reported by this instance (empty
            keeps every instance).
        backend: Keep placements on this backend (empty keeps every
            backend).
        offset: Matching chunks to skip.
        limit: Maximum chunks to return.

    Returns:
        The number of chunks matching the filters plus the requested page.
    """
    directory = get_context(request).views.get(KeyDirectory)

    def _scan() -> DirectoryChunkListResponse:
        """Page the directory's chunks and shape the rows for the wire."""
        total, page = directory.list_chunks(tier, instance_id, backend, offset, limit)
        token_ids = directory.get_token_ids(
            [next(iter(chunk)).chunk_hash for chunk in page]
        )
        access_counts = iter(
            directory.get_access_counts([key for chunk in page for key in chunk])
        )
        return DirectoryChunkListResponse(
            total=total,
            chunks=[
                _chunk_info(chunk, len(tokens), [next(access_counts) for _ in chunk])
                for chunk, tokens in zip(page, token_ids, strict=True)
            ],
        )

    # ``total`` walks every matching record -- keep the scan off the event loop.
    return await asyncio.to_thread(_scan)


@router.get("/directory/stats")
async def directory_stats(request: Request) -> DirectoryStats:
    """Return a point-in-time summary of directory contents.

    Returns:
        Key/placement counts, per-instance L1 key counts, and the
        blend-index counts. Per-emitter stream state (incarnation,
        applied seq, gap flag) lives on the ingest gate and is not
        exposed yet.
    """
    return get_context(request).views.get(KeyDirectory).stats()


def _chunk_info(
    chunk: dict[ObjectKey, list[Placement]],
    num_tokens: int,
    access_counts: list[int],
) -> DirectoryChunkInfo:
    """Shape one listed chunk for the wire.

    Args:
        chunk: The chunk's matching keys and their matching placements.
        num_tokens: Token ids known for the chunk.
        access_counts: Each key's access count, in ``chunk`` order.

    Returns:
        The row: the chunk's identity from its first key, each place and
        world size any of its keys is held at once (first-seen order), each
        key with its own placements, and the highest access count. Counts
        are not added, since one read reaches every rank's key.
    """
    first = next(iter(chunk))
    # ``shared`` belongs to the backend, so one place reports one value.
    places: dict[tuple[str, Tier, str, int], bool] = {}
    for key, placements in chunk.items():
        world_size = ObjectKey.WorldSizeFromKVRank(key.kv_rank)
        for p in placements:
            places.setdefault((p.instance_id, p.tier, p.backend, world_size), p.shared)
    return DirectoryChunkInfo(
        chunk_hash_hex=first.chunk_hash.hex(),
        model_name=first.model_name,
        cache_salt=first.cache_salt,
        tags=dict(first.identity.tags),
        placements=[
            DirectoryChunkPlacement(
                instance_id=instance,
                tier=tier,
                backend=backend,
                world_size=world_size,
                shared=shared,
            )
            for (instance, tier, backend, world_size), shared in places.items()
        ],
        keys=[
            DirectoryChunkKey(
                key=key.to_encoded_object_key(), placements=key_placements
            )
            for key, key_placements in chunk.items()
        ],
        num_tokens=num_tokens,
        access_count=max(access_counts),
    )


def _covered_chunks(matches: list[BlendMatch], chunk_size: int) -> int:
    """Return how many chunks' worth of the query the matches cover.

    Matches can overlap in the query (two stored chunks sharing tokens), so
    their count can exceed the chunks the query holds; the tokens they
    cover together, overlaps counted once, cannot.

    Args:
        matches: Matches in ascending ``cur_st`` order, each covering
            ``chunk_size`` query tokens from ``cur_st``.
        chunk_size: Tokens per chunk.

    Returns:
        Covered query tokens divided by ``chunk_size``, rounded down.
    """
    covered_tokens = 0
    covered_until = 0
    for match in matches:
        start = max(match.cur_st, covered_until)
        end = match.cur_st + chunk_size
        if end > start:
            covered_tokens += end - start
            covered_until = end
    return covered_tokens // chunk_size


def get_stored_world_sizes(
    directory: KeyDirectory,
    chunk_hashes: list[bytes],
    model_name: str,
    cache_salt: str,
    tags: Mapping[str, str],
    instance_id: str = "",
) -> dict[int, list[bytes]]:
    """Group chunk hashes by the world sizes the directory holds them at.

    A chunk-hash request that names no world size acts on each world size
    its chunks are stored at, so it resolves each group at its world size.

    Args:
        directory: The key directory.
        chunk_hashes: The chunks' hashes; a repeated hash counts once.
        model_name: Model the chunks were stored for.
        cache_salt: Per-tenant isolation salt.
        tags: Matching tags supplied when the chunks were stored.
        instance_id: Count only copies with a placement this instance
            reported (empty counts every copy).

    Returns:
        ``{world_size: hashes stored at it}`` in ascending world size, each
        list in first-named order. A hash stored at several world sizes
        appears under each; a hash stored nowhere, under none.
    """
    keys = [
        key
        for key in directory.get_stored_keys_of_hashes(chunk_hashes)
        if key.model_name == model_name
        and key.cache_salt == cache_salt
        and dict(key.identity.tags) == dict(tags)
    ]
    if instance_id:
        keys = [
            key
            for key, placements in zip(keys, directory.lookup(keys), strict=True)
            if any(placement.instance_id == instance_id for placement in placements)
        ]
    hashes_by_world_size: dict[int, dict[bytes, None]] = {}
    for key in keys:
        world_size = ObjectKey.WorldSizeFromKVRank(key.kv_rank)
        hashes_by_world_size.setdefault(world_size, {})[key.chunk_hash] = None
    return {
        world_size: list(hashes)
        for world_size, hashes in sorted(hashes_by_world_size.items())
    }


def resolve_chunk_keys_at_stored_world_sizes(
    directory: KeyDirectory,
    chunk_hashes: list[bytes],
    model_name: str,
    cache_salt: str,
    tags: Mapping[str, str],
) -> list[ObjectKey]:
    """Resolve chunks named by hash at each world size the directory holds
    them at, as one request per world size would.

    Args:
        directory: The key directory.
        chunk_hashes: The chunks' hashes.
        model_name: Model the chunks were stored for.
        cache_salt: Per-tenant isolation salt.
        tags: Matching tags supplied when the chunks were stored.

    Returns:
        :func:`resolve_chunk_object_keys`'s keys for each stored world size,
        in ascending world size.

    Raises:
        ValueError: A key field (e.g. ``cache_salt``) is invalid.
    """
    return [
        key
        for world_size, hashes in get_stored_world_sizes(
            directory, chunk_hashes, model_name, cache_salt, tags
        ).items()
        for key in resolve_chunk_object_keys(
            hashes, model_name, world_size, cache_salt, tags=tags
        )[0]
    ]
