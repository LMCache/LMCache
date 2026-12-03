# SPDX-License-Identifier: Apache-2.0

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.key_codec import (
    decode_raw_block_key,
    encode_raw_block_key,
)


def test_raw_block_object_key_codec_preserves_sep_literal() -> None:
    """Object-key encoding must not treat literal -SEP- as a slash escape."""
    key = ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(123),
        model_name="my-SEP-model",
        kv_rank=1,
        cache_salt="tenant",
    )

    decoded = decode_raw_block_key(encode_raw_block_key(key))

    assert decoded == key


def test_raw_block_object_key_codec_roundtrips_slash_and_sep() -> None:
    """Object-key encoding must round-trip slashes and literal -SEP- strings."""
    key = ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(456),
        model_name="org/model-SEP-name",
        kv_rank=2,
    )

    encoded = encode_raw_block_key(key)
    decoded = decode_raw_block_key(encoded)

    assert "%2F" in encoded
    assert decoded == key


def test_raw_block_object_key_codec_roundtrips_object_group_id() -> None:
    """object_group_id must survive encode/decode for salted and unsalted keys."""
    for object_group_id in (0, 1, 255):
        for cache_salt in ("", "tenant"):
            key = ObjectKey(
                chunk_hash=ObjectKey.IntHash2Bytes(789),
                model_name="org/model",
                kv_rank=7,
                object_group_id=object_group_id,
                cache_salt=cache_salt,
            )
            assert decode_raw_block_key(encode_raw_block_key(key)) == key


def test_raw_block_object_group_id_distinguishes_encoding() -> None:
    """Keys differing only in object_group_id must encode differently."""
    chunk_hash = ObjectKey.IntHash2Bytes(1)
    enc0 = encode_raw_block_key(
        ObjectKey(chunk_hash=chunk_hash, model_name="m", kv_rank=0, object_group_id=0)
    )
    enc1 = encode_raw_block_key(
        ObjectKey(chunk_hash=chunk_hash, model_name="m", kv_rank=0, object_group_id=1)
    )
    assert enc0 != enc1
