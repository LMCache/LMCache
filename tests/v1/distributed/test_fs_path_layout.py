# SPDX-License-Identifier: Apache-2.0
"""Hierarchical path encoding for overlong FS L2 names."""

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.key_codec import (
    FS_LONG_PATH_DIR,
    FS_NAME_MAX_BYTES,
    encode_fs_filename,
    encode_fs_path,
    try_decode_fs_path,
)


def _long_key(model_name: str | None = None) -> ObjectKey:
    return ObjectKey(
        chunk_hash=bytes(range(32)),
        model_name=model_name or "models--Qwen--Qwen3-1.7B/snapshots/" + "a" * 12,
        kv_rank=1,
        cache_salt="s" * 64,
        tags={"kv_dtype": "f8pth", "revision": "abc123"},
    )


def test_short_name_keeps_the_flat_layout() -> None:
    key = ObjectKey(
        chunk_hash=b"\xde\xad\xbe\xef",
        model_name="org/model",
        kv_rank=42,
        object_group_id=3,
        cache_salt="alice",
    )

    path = encode_fs_path(key)

    assert path == encode_fs_filename(key)
    assert "/" not in path
    assert try_decode_fs_path(path) == key


def test_long_name_splits_into_bounded_path_components() -> None:
    key = _long_key()

    path = encode_fs_path(key)
    parts = path.split("/")

    assert parts[0] == FS_LONG_PATH_DIR
    assert len(parts) >= 3
    assert all(0 < len(part.encode()) <= FS_NAME_MAX_BYTES for part in parts)
    assert parts[-1].endswith(".data")
    assert try_decode_fs_path(path) == key
    assert encode_fs_path(key) == path


def test_utf8_split_roundtrips_non_ascii_model() -> None:
    key = _long_key("模型" * 100)

    path = encode_fs_path(key)

    assert path.startswith(FS_LONG_PATH_DIR + "/")
    assert all(len(part.encode()) <= FS_NAME_MAX_BYTES for part in path.split("/"))
    assert try_decode_fs_path(path) == key


def test_extremely_long_name_falls_back_to_digest() -> None:
    key = _long_key("m" * 5000)

    path = encode_fs_path(key)

    assert path == encode_fs_filename(key)
    assert path.startswith("l-") and "/" not in path
    assert try_decode_fs_path(path) is None


def test_foreign_nested_paths_are_not_decoded() -> None:
    assert try_decode_fs_path("nested/a@0x00000001@0@deadbeef.data") is None
    assert try_decode_fs_path("_long/../a@0x00000001@0@deadbeef.data") is None
    assert try_decode_fs_path("_long/") is None
    flat = encode_fs_filename(
        ObjectKey(chunk_hash=b"\xde\xad\xbe\xef", model_name="org/model", kv_rank=1)
    )
    assert try_decode_fs_path(f"_long/{flat[:-5]}/.data") is None


def test_long_names_share_a_directory_for_a_shared_tail() -> None:
    """Different objects with the same long trailing fields share one dir."""
    keys = [
        ObjectKey(
            chunk_hash=i.to_bytes(32, "little"),
            model_name="models--Qwen--Qwen3-1.7B/snapshots/" + "a" * 12,
            kv_rank=1,
            cache_salt="s" * 64,
            tags={"kv_dtype": "f8pth", "revision": "abc123"},
        )
        for i in range(200)
    ]
    paths = [encode_fs_path(key) for key in keys]

    assert all(path.startswith("_long/") for path in paths)
    assert len({path.rsplit("/", 1)[0] for path in paths}) == 1
    assert all(
        try_decode_fs_path(path) == key for path, key in zip(paths, keys, strict=False)
    )
