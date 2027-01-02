# SPDX-License-Identifier: Apache-2.0
"""Reversible L2 key names shared by storage adapters."""

# Standard
from collections.abc import Callable, Mapping
import base64
import hashlib
import urllib.parse

# Third Party
import msgspec

# First Party
from lmcache.v1.common.frozen_dict import freeze_dict
from lmcache.v1.distributed.api import ObjectKey, validate_identity_tags


def encode_tags(tags: Mapping[str, str]) -> str:
    """Return a canonical path-safe tag token."""
    if not tags:
        return ""
    payload = msgspec.json.encode(dict(sorted(tags.items())))
    return "x1-" + base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def decode_tags(token: str) -> Mapping[str, str]:
    """Decode a tag token, rejecting malformed or noncanonical encodings."""
    if not token:
        return {}
    if not token.startswith("x1-"):
        raise ValueError("unsupported identity tags version")
    encoded = token[3:]
    payload = base64.b64decode(
        encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True
    )
    decoded = msgspec.json.decode(payload, type=dict[str, str])
    validate_identity_tags(decoded)
    tags = freeze_dict(decoded, sort_keys=True)
    if encode_tags(tags) != token:
        raise ValueError("non-canonical identity tags token")
    return tags


def encode_storage_key(key: ObjectKey) -> str:
    """Return the canonical L2 wire name, including every matching field."""
    return format_storage_key(key, "{model}@{rank}@{group}@{hash}{suffix}")


def format_storage_key(
    key: ObjectKey,
    template: str,
    *,
    model_separator: str = "/",
    rank_format: str = "08x",
    model_suffix: str = "",
) -> str:
    """Format an adapter's existing key template and append matching tags.

    Args:
        key: Object whose identity determines the name.
        template: Format string accepting ``model``, ``quoted_model``, ``rank``,
            ``group``, ``hash``, ``hash_prefix``, ``salt`` and ``suffix``.
            ``suffix`` includes the salt and tags; templates without it receive
            a trailing tags token. Empty trailing ``@{salt}`` is omitted only
            for untagged keys, preserving their existing storage names.
        model_separator: Replacement for slashes in ``model``.
        rank_format: Python integer format for ``rank``.
        model_suffix: Adapter-specific suffix applied to ``model``.

    Returns:
        The formatted storage name. Tag order does not affect the result.
    """
    token = encode_tags(key.identity.tags)
    if not key.cache_salt and not token and template.endswith("@{salt}"):
        template = template[:-7]
    suffix = f"@{key.cache_salt}" if key.cache_salt else ""
    if token:
        suffix = f"@{key.cache_salt}@{token}"
    chunk_hex = key.chunk_hash.hex()
    result = template.format(
        model=key.model_name.replace("/", model_separator) + model_suffix,
        quoted_model=urllib.parse.quote(key.model_name, safe=""),
        rank=format(key.kv_rank, rank_format),
        group=f"{key.object_group_id:x}",
        hash=chunk_hex,
        hash_prefix=chunk_hex[:4],
        salt=key.cache_salt,
        suffix=suffix,
    )
    if "{suffix}" not in template and token:
        result += f"@{token}"
    return result


#: NAME_MAX is bytes, not characters. A 32-byte chunk hash costs 64 hex
#: characters, so a long model path plus a salt and identity tags can push a
#: previously valid name over it.
FS_NAME_MAX_BYTES = 255

#: Prefix of a name that had to be replaced by a digest.
FS_LONG_NAME_PREFIX = "l-"


#: Directory holding the hierarchical encoding used by the Python FS adapter.
FS_LONG_PATH_DIR = "_long"

#: Maximum number of filename chunks below :data:`FS_LONG_PATH_DIR`.
FS_LONG_PATH_MAX_CHUNKS = 8


def _legacy_fs_filename(key: ObjectKey) -> str:
    """Return the full legacy FS filename, including ``.data``."""
    return format_storage_key(
        key,
        "{model}@{rank}@{group}@{hash}{suffix}.data",
        model_separator="-SEP-",
        rank_format="#010x",
    )


def encode_fs_filename(key: ObjectKey) -> str:
    """Return the Python/native FS filename, preserving legacy untagged names.

    A name over :data:`FS_NAME_MAX_BYTES` becomes ``l-<sha256>.data``. The
    fallback keeps key -> path deterministic for store, load and delete, but
    the name is no longer reversible; callers that enumerate a directory get
    no key back for it.
    """
    name = _legacy_fs_filename(key)
    if len(name.encode()) <= FS_NAME_MAX_BYTES:
        return name
    return f"{FS_LONG_NAME_PREFIX}{hashlib.sha256(name.encode()).hexdigest()}.data"


def _split_fs_path_chunks(body: str, max_bytes: int) -> list[str]:
    """Split *body* into UTF-8-safe chunks no longer than *max_bytes*."""
    chunks: list[str] = []
    current: list[str] = []
    current_bytes = 0
    for char in body:
        char_bytes = len(char.encode("utf-8"))
        if current and current_bytes + char_bytes > max_bytes:
            chunks.append("".join(current))
            current = []
            current_bytes = 0
        current.append(char)
        current_bytes += char_bytes
    if current:
        chunks.append("".join(current))
    return chunks


def encode_fs_path(key: ObjectKey) -> str:
    """Return the relative FS path while keeping overlong names reversible.

    Names that fit ``NAME_MAX`` keep the legacy flat filename. Overlong names
    are split on UTF-8 boundaries into ``_long/<last chunk>/.../<first>.data``
    so a directory scan can recover the key without a sidecar. Chunks are
    ordered from the shared tail toward the object-specific head: the final
    filename holds the varying prefix, while shared trailing fields form
    shared directories. Names whose split would exceed
    :data:`FS_LONG_PATH_MAX_CHUNKS` fall back to the digest name.
    """
    name = _legacy_fs_filename(key)
    if len(name.encode()) <= FS_NAME_MAX_BYTES:
        return name

    body = name[: -len(".data")]
    chunks = _split_fs_path_chunks(body, FS_NAME_MAX_BYTES - len(".data"))
    if len(chunks) > FS_LONG_PATH_MAX_CHUNKS or any(
        chunk in ("", ".", "..") for chunk in chunks
    ):
        return encode_fs_filename(key)

    chunks[0] += ".data"
    return "/".join([FS_LONG_PATH_DIR, *reversed(chunks)])


def decode_fs_path(relative_path: str) -> ObjectKey:
    """Recover a key from a flat name or a hierarchical long-name path.

    Raises:
        ValueError: If the path is malformed or does not decode to an object
            key.
    """
    parts = relative_path.split("/")
    if len(parts) == 1:
        return decode_fs_filename(parts[0])

    if parts[0] != FS_LONG_PATH_DIR:
        raise ValueError("invalid FS object path")
    chunks = parts[1:]
    if (
        not chunks
        or len(chunks) > FS_LONG_PATH_MAX_CHUNKS
        or any(chunk in ("", ".", "..") for chunk in chunks)
        or any(len(chunk.encode("utf-8")) > FS_NAME_MAX_BYTES for chunk in chunks)
    ):
        raise ValueError("invalid FS object path")

    last = chunks[-1]
    if len(last) <= len(".data") or not last.endswith(".data"):
        raise ValueError("invalid FS object path extension")
    filename = last[: -len(".data")] + "".join(reversed(chunks[:-1])) + ".data"
    return decode_fs_filename(filename)


def try_decode_fs_path(relative_path: str) -> ObjectKey | None:
    """Recover a key, or return None for a foreign or malformed path."""
    try:
        return decode_fs_path(relative_path)
    except ValueError:
        return None


def decode_storage_key(
    encoded: str, *, model_decoder: Callable[[str], str] = str
) -> ObjectKey:
    """Recover an L2 key from a legacy or tagged storage name.

    Args:
        encoded: ``model@rank@group@hash[@salt[@tags_token]]``.
        model_decoder: Decoder for backend-specific model escaping.

    Returns:
        An identity-equivalent key.

    Raises:
        ValueError: Fields or the versioned tags token are malformed.
    """
    parts = encoded.split("@")
    token = parts.pop() if len(parts) == 6 else ""
    if len(parts) == 4:
        parts.append("")
    if len(parts) != 5:
        raise ValueError("invalid ObjectKey encoding: expected 4, 5 or 6 fields")
    model, rank, group, chunk_hash, salt = parts
    return ObjectKey(
        chunk_hash=bytes.fromhex(chunk_hash),
        kv_rank=int(rank, 16),
        object_group_id=int(group, 16),
        model_name=model_decoder(model),
        cache_salt=salt,
        tags=decode_tags(token),
    )


def decode_fs_filename(filename: str) -> ObjectKey:
    """Recover a Python/native FS key; reject invalid suffixes and fields."""
    if not filename.endswith(".data"):
        raise ValueError("invalid ObjectKey filename extension")
    return decode_storage_key(
        filename[:-5], model_decoder=lambda model: model.replace("-SEP-", "/")
    )


def try_decode_fs_filename(filename: str) -> ObjectKey | None:
    """Recover a key, or return None for a foreign or digest name."""
    try:
        return decode_fs_filename(filename)
    except ValueError:
        return None
