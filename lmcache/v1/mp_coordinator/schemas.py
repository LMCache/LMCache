# SPDX-License-Identifier: Apache-2.0
"""Shared request/response schemas for the mp coordinator REST API.

These Pydantic models are the wire contract between the coordinator and mp
servers. The coordinator uses them to validate requests and shape responses; an
mp server (when it registers) imports the same models to build its request
bodies and parse replies, so both sides agree on the schema in one place.

This module holds HTTP models only.
"""

# Standard
from typing import Annotated
import base64
import ipaddress

# Third Party
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    Field,
    PlainSerializer,
    StringConstraints,
    WithJsonSchema,
    field_validator,
    model_validator,
)
import numpy as np

# First Party
from lmcache.v1.distributed.api import EncodedObjectKey  # noqa: F401  re-exported
from lmcache.v1.distributed.api import ObjectKey, Tier, validate_identity_tags
from lmcache.v1.mp_coordinator.api import CacheEventBatch
from lmcache.v1.mp_coordinator.views.key_directory import Placement
from lmcache.v1.multiprocess.cache_control.key_resolver import (
    MAX_KEYS_PER_REQUEST,
    named_chunks_of_keys,
)


def _validate_matching_tags(value: dict[str, str]) -> dict[str, str]:
    """Share identity validation across token-addressed request schemas."""
    validate_identity_tags(value)
    return dict(sorted(value.items()))


MatchingTags = Annotated[dict[str, str], AfterValidator(_validate_matching_tags)]


def _decode_chunk_hash_hex(value: object) -> object:
    """Decode a chunk hash from the hex form the directory and pin listings
    use.

    Args:
        value: The hex-encoded chunk hash.

    Returns:
        The hash's bytes, or ``value`` unchanged when it is not a string, for
        the type check to reject.

    Raises:
        ValueError: If ``value`` is an empty or non-hex string.
    """
    if not isinstance(value, str):
        return value
    if not value:
        raise ValueError("a chunk hash must not be empty")
    return bytes.fromhex(value)


# A chunk hash: hex on the wire, bytes once validated.
ChunkHash = Annotated[
    bytes,
    BeforeValidator(_decode_chunk_hash_hex),
    PlainSerializer(bytes.hex, return_type=str),
    WithJsonSchema({"type": "string", "format": "hex"}),
]


_URL_HOST_DELIMITERS = frozenset("/\\:?#@[]")


def _validate_instance_host(value: str) -> str:
    """Validate an MP server address without resolving it.

    Args:
        value: A bare IPv4 address, IPv6 address, or resolver host name.

    Returns:
        The unchanged address after validation.

    Raises:
        ValueError: If ``value`` contains URL syntax or control characters.
    """
    try:
        ipaddress.ip_address(value)
    except ValueError:
        if any(
            char in _URL_HOST_DELIMITERS
            or char.isspace()
            or ord(char) < 0x20
            or ord(char) == 0x7F
            for char in value
        ):
            raise ValueError(
                "ip must be a bare IP address or host name without URL delimiters"
            ) from None
    return value


def encode_tokens(tokens: "list[int] | np.ndarray") -> str:
    """Encode token ids into a compact base64 wire string.

    Token ids fit in ``uint32``, so a little-endian ``uint32`` buffer is far
    smaller than a JSON integer list and decodes in one ``np.frombuffer`` call.

    Args:
        tokens: Token ids (a ``list[int]`` or any array castable to ``uint32``).

    Returns:
        Base64 of the little-endian ``uint32`` token buffer.
    """
    arr = np.ascontiguousarray(np.asarray(tokens, dtype="<u4"))
    return base64.b64encode(arr.tobytes()).decode("ascii")


def decode_tokens(tokens_b64: str) -> np.ndarray:
    """Decode a base64 token string produced by :func:`encode_tokens`.

    Args:
        tokens_b64: Base64 of a little-endian ``uint32`` token buffer.

    Returns:
        A ``uint64`` array of token ids (widened so it feeds the hashers
        directly).

    Raises:
        ValueError: If ``tokens_b64`` is not valid base64 or not a multiple of
            4 bytes.
    """
    try:
        raw = base64.b64decode(tokens_b64, validate=True)
    except Exception as exc:
        raise ValueError(f"tokens_b64 is not valid base64: {exc}") from exc
    if len(raw) % 4 != 0:
        raise ValueError(
            f"tokens_b64 byte length {len(raw)} is not a multiple of 4 "
            "(malformed uint32 token buffer)"
        )
    return np.frombuffer(raw, dtype="<u4").astype(np.uint64)


class RegisterRequest(BaseModel):
    """Body of a ``POST /instances`` registration request.

    Attributes:
        instance_id: Identifier of the mp server. Optional -- if empty (or
            whitespace-only), the coordinator generates one and returns it.
        ip: Bare IPv4 address, IPv6 address, or resolver host name of the mp
            server's HTTP API. Schemes, ports, paths, queries, fragments, and
            userinfo are rejected because the coordinator combines this field
            with ``http_port`` to build outbound URLs. Resolver-specific names
            such as Docker service names containing underscores are accepted.
        http_port: Port of the mp server's HTTP server, which the coordinator
            calls to push work to this instance.
        metadata: Free-form registration hints.
        chunk_size: Configured MP server chunk size. Optional for compatibility
            with servers that predate coordinator chunk-size validation.
        p2p_advertised_url: URL the instance advertises for peer-to-peer
            transfers. Optional -- empty when the instance does not participate
            in P2P.
        mq_port: Port of the instance's P2P gRPC listener that P2P peers
            send lookup/unlock RPCs to, reachable at the instance's ``ip``.
            Optional -- 0 when P2P is disabled.
    """

    instance_id: Annotated[str, StringConstraints(strip_whitespace=True)] = ""
    ip: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    http_port: int = Field(ge=1, le=65535)
    metadata: dict[str, str] = Field(default_factory=dict)
    chunk_size: int | None = Field(default=None, ge=1)
    p2p_advertised_url: Annotated[str, StringConstraints(strip_whitespace=True)] = ""
    mq_port: int = Field(default=0, ge=0, le=65535)

    @field_validator("ip")
    @classmethod
    def _validate_ip(cls, value: str) -> str:
        """Reject URL components in the registered server address.

        Args:
            value: The stripped ``ip`` field.

        Returns:
            The unchanged address after validation.

        Raises:
            ValueError: If ``value`` contains URL delimiters or control characters.
        """
        return _validate_instance_host(value)


class RegisterResponse(BaseModel):
    """Reply to a successful ``POST /instances``.

    Attributes:
        instance_id: The registered instance's id.
        re_registered: ``True`` if this replaced an existing registration.
    """

    instance_id: str
    re_registered: bool


class HeartbeatResponse(BaseModel):
    """Reply to a successful ``PUT /instances/{id}/heartbeat``.

    Attributes:
        instance_id: The instance whose heartbeat was recorded.
    """

    instance_id: str


# -- Quota management --------------------------------------------------------


class SetQuotaRequest(BaseModel):
    """Body of ``PUT /quota/{cache_salt}``.

    Attributes:
        limit_gb: Non-negative byte budget in GiB.
        tier: Cache tier the quota applies to (only ``l2`` is supported today).
    """

    limit_gb: float = Field(ge=0.0)
    tier: Tier = Tier.L2


class QuotaResponse(BaseModel):
    """Reply to ``PUT`` or ``DELETE /quota/{cache_salt}``.

    Attributes:
        cache_salt: The tenant identifier (``_default`` for empty salt).
        limit_gb: The current limit in GiB (0.0 after deletion).
        status: ``"ok"`` or ``"removed"`` or ``"not_found"``.
    """

    cache_salt: str
    limit_gb: float
    status: str


class QuotaConfigRequest(BaseModel):
    """Body of ``PUT /quota/config``.

    Attributes:
        default_limit_gb: Byte budget in GiB applied to salts with no
            explicit quota entry. ``None`` (default) leaves unquota'd
            salts exempt from eviction.
        tier: Cache tier the config applies to (only ``l2`` today).
    """

    default_limit_gb: float | None = Field(default=None, ge=0.0)
    tier: Tier = Tier.L2


class QuotaConfigResponse(BaseModel):
    """Reply to ``GET`` / ``PUT /quota/config``.

    Attributes:
        default_limit_gb: Current default limit in GiB, or ``None``
            when unquota'd salts are exempt from eviction.
    """

    default_limit_gb: float | None


# -- Usage / quota status ----------------------------------------------------


class StatusResponse(BaseModel):
    """Combined quota and usage for a single ``cache_salt``, on one tier.

    Every field describes the tier the request asked for. Quotas are
    enforced on L2 only, so an ``l1`` request reports L1 usage with
    ``quota_exists=False`` — never the L2 quota, which governs different
    bytes.

    Attributes:
        cache_salt: The tenant identifier.
        quota_limit_gb: The byte budget in GiB (0.0 if no quota applies
            to the requested tier).
        quota_exists: Whether an explicit quota is registered for the
            requested tier.
        usage_gb: Current usage in GiB on the requested tier.
    """

    cache_salt: str
    quota_limit_gb: float
    quota_exists: bool
    usage_gb: float


class StatusListResponse(BaseModel):
    """Reply to ``GET /quota``, scoped to the requested tier.

    Attributes:
        total_gb: Aggregate usage in GiB on the requested tier.
        by_cache_salt: Per-tenant breakdown with quota and usage. Rows
            come from the tier's usage plus the quotas that apply to it,
            so an ``l1`` listing holds only salts with L1 usage.
    """

    total_gb: float
    by_cache_salt: list[StatusResponse]


# -- Memory pressure ---------------------------------------------------------


class ModuleMemoryStatus(BaseModel):
    """Usage joined to declared capacity for one memory compartment.

    Attributes:
        tier: ``l1`` or ``l2``.
        backend: Storage backend within the tier.
        shared: Set for a fleet-shared pool, whose bytes are counted once
            for the fleet, not once per mounting instance.
        used_bytes: Bytes held, from the admitted cache-event stream.
        capacity_bytes: Declared capacity, or ``0`` if none was declared.
        usage_ratio: ``used_bytes / capacity_bytes``, or ``None`` when no
            capacity was declared -- ``None`` rather than a sentinel, which
            would read as real occupancy. Values above ``1.0`` are not
            clamped: they mean the declared cap disagrees with what the
            tier admitted.
    """

    tier: Tier
    backend: str
    shared: bool
    used_bytes: int
    capacity_bytes: int
    usage_ratio: float | None = None


class InstanceMemoryStatus(BaseModel):
    """One MP server's memory compartments.

    Attributes:
        instance_id: The server this describes.
        registered: Whether it is currently in the instance registry. A
            deregistered server can still hold L2 bytes, so ``False`` is
            valid.
        declared_capacity: Whether any capacity was declared. When
            ``False``, every module's ``usage_ratio`` is ``None``.
        modules: Privately-owned compartments, sorted by tier then backend.
            Shared pools are reported at the fleet level instead.
    """

    instance_id: str
    registered: bool
    declared_capacity: bool
    modules: list[ModuleMemoryStatus] = Field(default_factory=list)


class FleetMemoryResponse(BaseModel):
    """Fleet-wide memory view: every server plus the shared pools.

    Attributes:
        instances: Per-server status, sorted by ``instance_id``.
        shared_modules: Fleet-shared compartments, counted once. Capacity is
            reported only when every declaring server agrees; a disagreement
            reads as undeclared.
    """

    instances: list[InstanceMemoryStatus] = Field(default_factory=list)
    shared_modules: list[ModuleMemoryStatus] = Field(default_factory=list)


# -- Key directory -----------------------------------------------------------


class CacheEventsRequest(BaseModel):
    """Body of ``POST /events``.

    Attributes:
        batches: Event batches to apply, in emission order per instance.
            Includes ``config`` batches, which declare capacity rather than
            report placements.
    """

    batches: list[CacheEventBatch] = Field(default_factory=list)

    @field_validator("batches")
    @classmethod
    def _validate_batches(cls, value: list[CacheEventBatch]) -> list[CacheEventBatch]:
        """Enforce encoding-level constraints on every entry.

        Args:
            value: The hydrated batches.

        Returns:
            The unchanged batches once every constraint holds.

        Raises:
            ValueError: If an entry's key cannot convert into an
                ``ObjectKey`` (surfaced as 422).
        """
        for batch in value:
            for entry in batch.entries:
                entry.key.to_object_key()
        return value


class CacheEventsResponse(BaseModel):
    """Reply to ``POST /events``.

    Attributes:
        applied: Batches applied to the directory.
        duplicates: Batches dropped as already-applied replays.
        stale: Batches dropped for carrying an outdated incarnation.
    """

    applied: int = 0
    duplicates: int = 0
    stale: int = 0


class DirectoryLookupRequest(BaseModel):
    """Body of ``POST /directory/lookup``.

    Supply exactly one of the three lookup forms:

    * ``keys`` — resolve these keys directly.
    * ``token_ids`` (with ``model_name`` / ``world_size``) — resolve a
      request's token sequence to the object keys of its complete
      chunks, the same fan-out the pin APIs use. Chunk hashes are
      prefix-chained, so this must be the request's **full** token
      sequence from position 0; a mid-request slice resolves to
      different keys. Trailing incomplete chunks are ignored.
    * ``chunk_hashes`` (with ``model_name``) — resolve chunks named by hash
      exactly as the tokens form resolves the chunks it hashes, so a chunk
      in the middle of a prompt is reached without its prefix. Without a
      ``world_size`` each hash resolves at every world size the directory
      holds its chunk at. At most ``MAX_KEYS_PER_REQUEST`` hashes; a
      repeated hash counts once.

    Attributes:
        keys: The keys to resolve (keys form).
        token_ids: The request's full token sequence (tokens form).
        chunk_hashes: Chunk hashes, hex-encoded on the wire (chunk-hash form).
        model_name: Model whose rank fan-out to use (tokens and chunk-hash
            forms).
        world_size: World size selecting the per-rank fan-out (tokens and
            chunk-hash forms). ``None``: ``1`` in the tokens form, every
            stored world size in the chunk-hash form.
        cache_salt: Per-tenant isolation salt applied to produced keys
            (tokens and chunk-hash forms).
        tags: Matching tags supplied when the content was stored (tokens and
            chunk-hash forms).
    """

    keys: list[EncodedObjectKey] = Field(default_factory=list)
    token_ids: list[int] = Field(default_factory=list)
    chunk_hashes: list[ChunkHash] = Field(
        default_factory=list, max_length=MAX_KEYS_PER_REQUEST
    )
    model_name: str = ""
    world_size: int | None = Field(default=None, ge=1)
    cache_salt: str = ""
    tags: MatchingTags = Field(default_factory=dict)

    @field_validator("keys")
    @classmethod
    def _validate_keys(cls, value: list[EncodedObjectKey]) -> list[EncodedObjectKey]:
        """Reject undecodable keys at request validation (surfaced as 422).

        Args:
            value: The hydrated keys.

        Returns:
            The unchanged keys once each converts to an ``ObjectKey``.

        Raises:
            ValueError: If a key cannot convert into an ``ObjectKey``.
        """
        for encoded in value:
            encoded.to_object_key()
        return value

    @model_validator(mode="after")
    def _validate_one_form(self) -> "DirectoryLookupRequest":
        """Enforce that exactly one lookup form is supplied.

        Returns:
            The unchanged request once exactly one form is present.

        Raises:
            ValueError: If not exactly one of ``keys`` / ``token_ids`` /
                ``chunk_hashes`` is supplied, or the tokens or chunk-hash
                form omits ``model_name``.
        """
        _require_one_form(self.keys, self.token_ids, self.chunk_hashes)
        if (self.token_ids or self.chunk_hashes) and not self.model_name:
            form = "token_ids" if self.token_ids else "chunk_hashes"
            raise ValueError(f"'model_name' is required with '{form}'")
        return self


class CacheContentRequest(BaseModel):
    """Cache content named by object keys, a token sequence, or chunk hashes.

    The base of the coordinator bodies that act on cache content: pin and
    unpin, prefetch, delete. Supply exactly one of the three forms:

    * ``keys`` — name chunks by key, in the wire form the directory and pin
      listings return. It reaches a chunk in the middle of a prompt without
      its prefix chunks. At most ``MAX_KEYS_PER_REQUEST`` keys. A key names
      its whole chunk, whichever object group and rank it carries:

      - pin / unpin cover the chunk in every object group and on every rank
        of the key's world size;
      - delete removes every stored copy of the chunk in those groups and
        ranks;
      - prefetch warms the chunk in every group and rank the target
        registered, with no sliding window, so all named chunks load even
        for a sliding-window model.

    * ``token_ids`` (with ``model_name`` and ``world_size``) — resolve a
      token sequence to the keys of its complete chunks. Chunk hashes are
      prefix-chained, so this must be the **full** sequence from position 0
      and always covers every chunk from there; trailing incomplete chunks
      are ignored. ``world_size`` must be stated: a defaulted one resolves
      another parallel setup's keys, and the request would report success
      having touched nothing.

    * ``chunk_hashes`` (with ``model_name``) — name chunks by hash, in the
      hex form the directory and chunk listings return, with the setup that
      stores them stated once rather than per key. Like the keys form it
      reaches a chunk in the middle of a prompt, and each hash names its
      whole chunk exactly as a key of that setup does. Without a
      ``world_size`` the request acts at each world size the directory holds
      the chunk at (a prefetch: the one world size the target stored the
      chunks at). At most ``MAX_KEYS_PER_REQUEST`` hashes; a repeated hash
      counts once.

    Attributes:
        keys: Keys naming the chunks (keys form).
        token_ids: The full token sequence (tokens form).
        chunk_hashes: Chunk hashes, hex-encoded on the wire (chunk-hash form).
        model_name: Model whose rank fan-out to use (tokens and chunk-hash
            forms).
        world_size: World size selecting the per-rank fan-out: required in
            the tokens form; in the chunk-hash form, ``None`` means each
            stored world size.
        cache_salt: Per-tenant isolation salt applied to produced keys
            (tokens and chunk-hash forms).
        tags: Matching tags supplied when the content was stored (tokens and
            chunk-hash forms).
    """

    keys: list[EncodedObjectKey] = Field(default_factory=list)
    token_ids: list[int] = Field(default_factory=list)
    chunk_hashes: list[ChunkHash] = Field(
        default_factory=list, max_length=MAX_KEYS_PER_REQUEST
    )
    model_name: str = ""
    world_size: int | None = Field(default=None, ge=1)
    cache_salt: str = ""
    tags: MatchingTags = Field(default_factory=dict)

    @field_validator("keys")
    @classmethod
    def _validate_keys(cls, value: list[EncodedObjectKey]) -> list[EncodedObjectKey]:
        """Reject undecodable keys at request validation (surfaced as 422).

        Args:
            value: The hydrated keys.

        Returns:
            The unchanged keys once each converts to an ``ObjectKey``.

        Raises:
            ValueError: If there are more than ``MAX_KEYS_PER_REQUEST`` keys,
                a key cannot convert into an ``ObjectKey``, or a key's
                ``kv_rank`` packs no world size.
        """
        if len(value) > MAX_KEYS_PER_REQUEST:
            raise ValueError(
                f"too many keys in a single request "
                f"(limit={MAX_KEYS_PER_REQUEST}, got={len(value)})"
            )
        for encoded in value:
            # No stored key has world size 0, so such a key would act on
            # nothing and the request would still report success.
            if not ObjectKey.WorldSizeFromKVRank(encoded.to_object_key().kv_rank):
                raise ValueError(
                    "a key's kv_rank packs no world size; pass keys as the "
                    "directory lists them"
                )
        return value

    @model_validator(mode="after")
    def _validate_one_form(self) -> "CacheContentRequest":
        """Enforce that exactly one form is supplied (surfaced as 422).

        Returns:
            The unchanged request once exactly one form is present.

        Raises:
            ValueError: If not exactly one of ``keys`` / ``token_ids`` /
                ``chunk_hashes`` is supplied, the tokens or chunk-hash form
                omits ``model_name``, or the tokens form omits
                ``world_size``.
        """
        _require_one_form(self.keys, self.token_ids, self.chunk_hashes)
        if (self.token_ids or self.chunk_hashes) and not self.model_name:
            form = "token_ids" if self.token_ids else "chunk_hashes"
            raise ValueError(f"'model_name' is required with '{form}'")
        # A defaulted world size would resolve another parallel setup's keys,
        # and the request would report success having touched nothing.
        if self.token_ids and self.world_size is None:
            raise ValueError("'world_size' is required with 'token_ids'")
        return self


class DirectoryKeyPlacements(BaseModel):
    """Placements, token ids, and access count for one resolved key.

    Attributes:
        key: The resolved key, echoed back.
        placements: Known placements; empty when the directory knows
            nothing about the key.
        token_ids: The chunk's token ids; empty when unknown.
        access_count: ``ACCESS`` entries applied to the key since its
            creation.
    """

    key: EncodedObjectKey
    placements: list[Placement] = Field(default_factory=list)
    token_ids: list[int] = Field(default_factory=list)
    access_count: int = 0


class DirectoryLookupResponse(BaseModel):
    """Reply to ``POST /directory/lookup``.

    Attributes:
        chunks: Complete chunks the request resolved to — the token
            sequence's chunk count (tokens form) or the number of
            requested keys (keys form).
        results: One entry per resolved key, in request order (tokens
            form: ``chunks`` x per-rank fan-out).
    """

    chunks: int = 0
    results: list[DirectoryKeyPlacements] = Field(default_factory=list)


class DirectoryKeyInfo(BaseModel):
    """One listed directory key.

    Attributes:
        key: The listed key.
        placements: The key's placements that matched the listing filters.
        num_tokens: Token ids known for the key's chunk (``0`` = unknown).
        access_count: ``ACCESS`` entries applied to the key since its
            creation.
    """

    key: EncodedObjectKey
    placements: list[Placement] = Field(default_factory=list)
    num_tokens: int = 0
    access_count: int = 0


class DirectoryListResponse(BaseModel):
    """Reply to ``GET /directory/keys``.

    Attributes:
        total: Keys with at least one placement matching the filters.
        keys: The requested page of them, in directory iteration order.
    """

    total: int = 0
    keys: list[DirectoryKeyInfo] = Field(default_factory=list)


class DirectoryChunkPlacement(BaseModel):
    """A place holding some of a listed chunk's keys at one world size. A
    chunk's keys may be spread over several places, such as each node
    holding its own ranks' shares, so a place need not hold the whole chunk.

    Attributes:
        instance_id: The emitter that reported the placement.
        tier: Tier the bytes live on (``l1`` or ``l2``).
        backend: Backend within the tier.
        world_size: World size of the keys held here: the setup the
            instance stored them for, and so the ``world_size`` a prefetch
            of the chunk on it uses.
        shared: ``True`` when the backend is a fleet-shared pool.
    """

    instance_id: str
    tier: Tier
    backend: str
    world_size: int
    shared: bool = False


class DirectoryChunkKey(BaseModel):
    """One key of a listed chunk and where that key is held.

    Attributes:
        key: The key: one rank's share of one object group at one world
            size.
        placements: The key's placements that matched the listing filters.
    """

    key: EncodedObjectKey
    placements: list[Placement] = Field(default_factory=list)


class DirectoryChunkInfo(BaseModel):
    """One listed directory chunk.

    Attributes:
        chunk_hash_hex: The chunk's hash, as the ``chunk_hashes`` form of
            lookup, pin, delete and prefetch takes it.
        model_name: Model the chunk was stored for.
        cache_salt: Per-tenant isolation salt.
        tags: Matching tags supplied when the chunk was stored.
        placements: Each place any of its keys is held that matched the
            listing filters, once per instance, tier, backend and world
            size.
        keys: The chunk's keys with a matching placement, each with its
            own placements, to tell which key is held where.
        num_tokens: Token ids known for the chunk (``0`` = unknown).
        access_count: The most ``ACCESS`` entries applied to any one of its
            keys -- roughly how often the chunk was read in its busiest
            setup. A heuristic: keys are counted apart and can differ (other
            world sizes serve other requests, a windowed group skips
            out-of-window chunks, an L2 load adds an access, a re-stored key
            starts again from 0), and adding them would count one read once
            per rank.
    """

    chunk_hash_hex: str
    model_name: str
    cache_salt: str = ""
    tags: dict[str, str] = Field(default_factory=dict)
    placements: list[DirectoryChunkPlacement] = Field(default_factory=list)
    keys: list[DirectoryChunkKey] = Field(default_factory=list)
    num_tokens: int = 0
    access_count: int = 0


class DirectoryChunkListResponse(BaseModel):
    """Reply to ``GET /directory/chunks``.

    Attributes:
        total: Chunks with at least one placement matching the filters.
        chunks: The requested page of them.
    """

    total: int = 0
    chunks: list[DirectoryChunkInfo] = Field(default_factory=list)


class BlendLookupRequest(BaseModel):
    """Body of ``POST /directory/blend-lookup``.

    Unlike ``/directory/lookup`` the query need not be a prefix. It
    carries the same identity fields, but uses them to scope matches to
    the caller's namespace rather than to build keys.

    Attributes:
        tokens_b64: The query tokens, packed via :func:`encode_tokens`
            (base64 little-endian ``uint32``).
        model_name: Model the caller retrieves under; matches are
            restricted to chunks stored for it.
        world_size: The caller's world size (TP x PP), selecting its rank
            fan-out.
        cache_salt: The caller's per-tenant isolation salt.
        tags: Matching tags supplied when the content was stored.
    """

    tokens_b64: str = ""
    model_name: str = ""
    world_size: int = Field(default=1, ge=1)
    cache_salt: str = ""
    tags: dict[str, str] = Field(default_factory=dict)

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, value: dict[str, str]) -> dict[str, str]:
        """Validate and canonicalize the matching-tag namespace."""
        validate_identity_tags(value)
        return dict(sorted(value.items()))

    @field_validator("tokens_b64")
    @classmethod
    def _validate_tokens_b64(cls, value: str) -> str:
        """Reject a malformed token buffer at request validation.

        Validating here returns 422 rather than the 500 a decode failure
        inside the handler would produce.

        Args:
            value: The base64 ``tokens_b64`` field.

        Returns:
            The unchanged value once it is confirmed decodable.

        Raises:
            ValueError: If ``value`` is not valid base64 or not a whole
                number of ``uint32`` tokens.
        """
        decode_tokens(value)
        return value

    @model_validator(mode="after")
    def _validate_namespace(self) -> "BlendLookupRequest":
        """Enforce that the query names the namespace to scope it to.

        Returns:
            The unchanged request once a query sequence names a model.

        Raises:
            ValueError: If ``tokens_b64`` is supplied without
                ``model_name``.
        """
        if self.tokens_b64 and not self.model_name:
            raise ValueError("'model_name' is required with 'tokens_b64'")
        return self


class BlendMatchModel(BaseModel):
    """Wire form of one blend match (see ``BlendMatch``).

    Attributes:
        chunk_hash: Hex of the matched chunk's ``ObjectKey.chunk_hash``.
        old_st: Its position in the sequence it was stored under
            (re-RoPE source).
        cur_st: Its position in the query (re-RoPE target).
    """

    chunk_hash: str
    old_st: int
    cur_st: int


class BlendLookupResponse(BaseModel):
    """Reply to ``POST /directory/blend-lookup``.

    Attributes:
        matches: Matched chunks, ascending by ``cur_st``. They may
            overlap in the query; the caller resolves overlaps.
    """

    matches: list[BlendMatchModel] = Field(default_factory=list)


class PrefetchRequest(CacheContentRequest):
    """Body of ``POST /cache/prefetches`` on the coordinator.

    Asks the coordinator to warm one MP server's L1 with the named chunks, in
    either form of :class:`CacheContentRequest`. The coordinator forwards
    the supplied form alone to that server's own ``POST /cache/prefetches``,
    which resolves it against its registered layouts. A key names its chunk:
    the server warms that chunk in every object group and rank.

    Attributes:
        instance_id: Identifier of the target MP server (must be registered).
    """

    instance_id: str

    @model_validator(mode="after")
    def _validate_one_setup(self) -> "PrefetchRequest":
        """Reject keys that no single parallel setup holds (surfaced as 422).

        One prefetch warms one model's layout on the target, which would
        reject such keys itself; checking here reports the caller's error
        as a 422 rather than a relayed 502.

        Returns:
            The unchanged request.

        Raises:
            ValueError: The keys disagree on model, world size, cache salt or
                tags, or their ``kv_rank`` packs no world size.
        """
        if self.keys:
            named_chunks_of_keys([encoded.to_object_key() for encoded in self.keys])
        return self


class PrefetchResponse(BaseModel):
    """Reply to ``POST /cache/prefetches`` on the coordinator.

    Attributes:
        instance_id: The target MP server the prefetch was submitted to.
        request_id: The server's job id to poll via
            ``GET /cache/prefetches/{instance_id}/{request_id}``. Empty when
            ``status`` is ``"noop"`` (nothing to warm).
        chunks: Number of whole chunks submitted to warm.
        status: ``"submitted"`` (a job is in flight) or ``"noop"`` (the
            sequence was shorter than one chunk).
    """

    instance_id: str
    request_id: str = ""
    chunks: int = 0
    status: str


class PinRequest(CacheContentRequest):
    """Body of ``POST`` / ``DELETE /cache/pins`` on the coordinator.

    Pinning protects keys from L2 eviction until unpinned. L2 pins are
    fleet-wide (per ``cache_salt``), so no target instance is needed. Content
    is named in either form of :class:`CacheContentRequest`; the coordinator
    resolves the tokens form locally. A pin covers its chunk in every object
    group and on every rank of its world size, and one request pins each
    chunk once however many of its keys it names.
    """


class PinResponse(BaseModel):
    """Reply to ``POST`` / ``DELETE /cache/pins`` on the coordinator.

    Attributes:
        requested: Number of whole chunks the request named: those the token
            sequence resolved to, or the distinct chunks the keys name.
        affected: Number of keys the request resolved to and pinned (on pin)
            or unpinned (on unpin), disambiguated by ``status``; each covers
            its whole chunk.
        status: ``"pinned"`` / ``"unpinned"``.
    """

    requested: int = 0
    affected: int = 0
    status: str


class PinnedKeyInfo(BaseModel):
    """One L2-pinned chunk as listed by ``GET /cache/pins``.

    Attributes:
        key: The chunk's rank-0 key in object group 0; the pin covers every
            group and rank of its world size.
        pin_count: Active pins on the chunk. Each ``DELETE /cache/pins`` that
            names the chunk lowers it by one; a force delete removes it.
    """

    key: EncodedObjectKey
    pin_count: int = 0


class PinListResponse(BaseModel):
    """Reply to ``GET /cache/pins``.

    Attributes:
        total: Pinned chunks matching the filters.
        pins: The requested page of them, in first-pinned order.
    """

    total: int = 0
    pins: list[PinnedKeyInfo] = Field(default_factory=list)


class DeleteRequest(CacheContentRequest):
    """Body of ``POST /cache/delete`` on the coordinator.

    Content is named in either form of :class:`CacheContentRequest`; the
    coordinator expands each key to every copy of its chunk the directory
    holds, in any object group and on any rank of the key's world size, and
    sends them to the node in batches it accepts.

    Attributes:
        instance_id: Identifier of the target MP server (must be registered).
        tier: Which tier(s) to delete: ``l1`` (L1 only), ``l2`` (L2 only), or
            ``all`` (both). ``l1`` never touches L2 and vice versa.
        force: When True, delete even locked/pinned keys -- bypasses L1
            locks/pins on the node and the coordinator's L2 pin filter.
        optional_tags: Override the configured optional tag names for the
            tokens form, the only form that takes them. An empty list
            requests exact matching.
    """

    instance_id: str
    tier: Tier = Tier.ALL
    force: bool = False
    optional_tags: list[Annotated[str, StringConstraints(min_length=1)]] = Field(
        default_factory=list
    )

    @property
    def optional_tags_override(self) -> list[str] | None:
        """Return the supplied list, or None when the field was omitted."""
        if "optional_tags" not in self.model_fields_set:
            return None
        return self.optional_tags

    @model_validator(mode="after")
    def _validate_optional_tags_form(self) -> "DeleteRequest":
        """Reject optional tags outside the tokens form: keys and chunk
        hashes name their tags exactly."""
        if not self.token_ids and self.optional_tags_override is not None:
            raise ValueError("optional_tags is only supported with token_ids")
        return self


class DeleteResponse(BaseModel):
    """Reply to ``POST /cache/delete`` on the coordinator.

    Attributes:
        instance_id: The target MP server the request was dispatched to.
        requested: Number of whole chunks the request named: those the token
            sequence resolved to, or the distinct chunks the keys name.
        affected: Total keys removed across the tiers acted on -- L1 keys deleted
            by the node plus L2 keys deleted by the coordinator. A chunk resident
            in both tiers (``tier=all``) contributes to both, so ``affected`` may
            exceed ``requested`` (which counts chunks, not per-tier keys).
        skipped: Total keys refused because they were locked/pinned (non-force
            only) -- L1 keys the node refused plus L2 keys held back for an L2 pin.
        status: ``"deleted"`` / ``"noop"``.
    """

    instance_id: str
    requested: int = 0
    affected: int = 0
    skipped: int = 0
    status: str


def _require_one_form(
    keys: list[EncodedObjectKey], token_ids: list[int], chunk_hashes: list[bytes]
) -> None:
    """Require exactly one way of naming cache content.

    Args:
        keys: The request's ``keys``.
        token_ids: The request's ``token_ids``.
        chunk_hashes: The request's ``chunk_hashes``.

    Raises:
        ValueError: If not exactly one of them is non-empty.
    """
    if [bool(keys), bool(token_ids), bool(chunk_hashes)].count(True) != 1:
        raise ValueError("supply exactly one of 'keys', 'token_ids' or 'chunk_hashes'")
