# SPDX-License-Identifier: Apache-2.0
"""Shared codecs preserve established backend names and escaping."""

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.key_codec import (
    FS_NAME_MAX_BYTES,
    decode_fs_filename,
    decode_storage_key,
    encode_digest_storage_name,
    encode_fs_filename,
    encode_storage_key,
    format_storage_key,
    model_separator_is_lossy,
    try_decode_fs_filename,
)
from lmcache.v1.distributed.l2_adapters.bigtable_key_encoder import BigtableL2KeyEncoder
from lmcache.v1.distributed.l2_adapters.raw_block.key_codec import (
    decode_object_key,
    object_key_to_string,
)


def test_a_name_over_name_max_becomes_a_stable_digest() -> None:
    """The shared codec owns the limit, so every caller gets a usable name."""
    key = ObjectKey(
        chunk_hash=bytes(range(32)),
        model_name="models--Qwen--Qwen3-1.7B/snapshots/" + "a" * 12,
        kv_rank=1,
        cache_salt="s" * 64,
        tags={"kv_dtype": "f8pth", "revision": "abc123"},
    )
    name = encode_fs_filename(key)

    assert len(name.encode()) <= FS_NAME_MAX_BYTES
    assert name.startswith("l-") and name.endswith(".data")
    assert len(name) == len("l-") + 64 + len(".data")
    assert encode_fs_filename(key) == name
    assert try_decode_fs_filename(name) is None


@pytest.mark.parametrize("salt", ["", "tenant"])
def test_legacy_backend_bytes_and_recovery(salt: str) -> None:
    key = ObjectKey(b"\xde\xad\xbe\xef", "org/model", 42, 3, salt)
    suffix = f"@{salt}" if salt else ""
    assert encode_storage_key(key) == f"org/model@0000002a@3@deadbeef{suffix}"
    assert decode_storage_key(encode_storage_key(key)) == key
    assert (
        encode_fs_filename(key) == f"org-SEP-model@0x0000002a@3@deadbeef{suffix}.data"
    )
    assert decode_fs_filename(encode_fs_filename(key)) == key
    assert object_key_to_string(key) == f"org%2Fmodel@0x0000002a@3@deadbeef{suffix}"
    assert decode_object_key(object_key_to_string(key)) == key
    assert (
        format_storage_key(
            key, "{model}_{rank}_{group}_{hash}{suffix}.bin", model_separator="--"
        )
        == f"org--model_0000002a_3_deadbeef{suffix}.bin"
    )
    assert BigtableL2KeyEncoder().encode_row_key(key) == (
        f"dead@org/model@0000002a@3@deadbeef{suffix}".encode()
    )
    assert BigtableL2KeyEncoder(layer_group_size=4).encode_row_key(key) == (
        f"dead@org/model@lg4@0000002a@3@deadbeef{suffix}".encode()
    )


def _key(model_name: str) -> ObjectKey:
    return ObjectKey(b"\xde\xad\xbe\xef", model_name, 42, 3)


def test_fs_literal_marker_does_not_collide_with_slash() -> None:
    """org/model-SEP-name and org/model/name must not share a file."""
    literal = _key("org/model-SEP-name")
    slashed = _key("org/model/name")

    assert encode_fs_filename(slashed) == (
        "org-SEP-model-SEP-name@0x0000002a@3@deadbeef.data"
    )
    assert decode_fs_filename(encode_fs_filename(slashed)) == slashed
    assert encode_fs_filename(literal) != encode_fs_filename(slashed)
    assert encode_fs_filename(literal).startswith("l-")
    assert try_decode_fs_filename(encode_fs_filename(literal)) is None


def test_fs_marker_formed_across_slash_boundary() -> None:
    """-SEP/x and /SEP-x both substituted to -SEP-SEP-x before the fix."""
    assert encode_fs_filename(_key("-SEP/x")) != encode_fs_filename(_key("/SEP-x"))


def test_nixl_double_hyphen_does_not_collide_with_slash() -> None:
    """The dynamic NIXL '--' substitution has the same collision class."""
    literal = _key("org--model")
    slashed = _key("org/model")

    assert model_separator_is_lossy(literal.model_name, "--")
    assert not model_separator_is_lossy(slashed.model_name, "--")
    assert not model_separator_is_lossy("meta-llama/Llama-3.1-8B", "--")
    legacy = format_storage_key(
        slashed,
        "{model}_{rank}_{group}_{hash}{suffix}.bin",
        model_separator="--",
    )
    assert legacy == "org--model_0000002a_3_deadbeef.bin"
    assert encode_digest_storage_name(literal, ".bin") != legacy
    assert encode_digest_storage_name(literal, ".bin").startswith("l-")
    # Keys differing only in salt or tags still get different digests.
    salted = ObjectKey(b"\xde\xad\xbe\xef", "org--model", 42, 3, "tenant")
    assert encode_digest_storage_name(salted, ".bin") != encode_digest_storage_name(
        literal, ".bin"
    )
