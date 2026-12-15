# SPDX-License-Identifier: Apache-2.0
"""Cache identity tag contracts."""

# Standard
from collections import UserString
from dataclasses import replace

# Third Party
import msgspec
import pytest

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.frozen_dict import freeze_dict
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    STORED_LAYOUT_TAG,
    EncodedObjectKey,
    ObjectKey,
    ObjectKeyIdentity,
    ShardReplicationDesc,
    get_request_tags,
    ipc_key_to_object_keys,
)
from lmcache.v1.distributed.key_codec import (
    decode_tags,
    encode_storage_key,
    encode_tags,
)


def test_identity_tags_are_canonical_and_immutable() -> None:
    tags = {"tenant": "a", "version": "1"}
    identity = ObjectKeyIdentity(
        chunk_hash=b"1234", kv_rank=1, model_name="model", tags=tags
    )
    key = ObjectKey(identity=identity)
    reordered = replace(
        key, identity=replace(identity, tags=dict(reversed(tags.items())))
    )

    assert key == reordered
    assert hash(key) == hash(reordered)
    assert decode_tags(encode_tags(identity.tags)) == identity.tags

    tags["tenant"] = "b"
    assert identity.tags["tenant"] == "a"
    with pytest.raises(TypeError, match="immutable"):
        identity.tags["tenant"] = "b"  # type: ignore[index]
    assert key != replace(key, identity=replace(identity, tags=tags))


@pytest.mark.parametrize("token", ["x2-abc", "x1-!", "x1-e30"])
def test_decode_tags_rejects_invalid_tokens(token: str) -> None:
    with pytest.raises(ValueError):
        decode_tags(token)


@pytest.mark.parametrize("tags", [{"": "v"}, {"a": 1}])
def test_identity_rejects_invalid_tags(tags: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        ObjectKeyIdentity(chunk_hash=b"1234", kv_rank=1, model_name="model", tags=tags)


def test_for_chunks_matches_constructed_identities() -> None:
    chunks = [(b"1234", 1), (b"5678", 3)]

    identities = ObjectKeyIdentity.for_chunks(
        chunks, model_name="model", cache_salt="salt", tags={"b": "2", "a": "1"}
    )

    expected = [
        ObjectKeyIdentity(h, r, "model", cache_salt="salt", tags={"a": "1", "b": "2"})
        for h, r in chunks
    ]
    assert identities == expected
    assert list(map(hash, identities)) == list(map(hash, expected))


@pytest.mark.parametrize(
    "fields",
    [
        {"model_name": "bad@model"},
        {"model_name": "model", "cache_salt": "bad/salt"},
        {"model_name": "model", "tags": freeze_dict({"a": UserString("1")})},
        {"model_name": "model", "tags": []},
    ],
)
def test_for_chunks_checks_the_shared_fields(fields: dict) -> None:
    with pytest.raises((ValueError, AttributeError)):
        ObjectKeyIdentity.for_chunks([(b"1234", 0)], **fields)
    assert ObjectKeyIdentity.for_chunks([], **fields) == []


def test_encoded_object_key_round_trip_preserves_tags() -> None:
    key = ObjectKey(
        identity=ObjectKeyIdentity(
            chunk_hash=b"1234",
            kv_rank=1,
            model_name="model",
            tags={"tenant": "a", "app": "v1"},
        )
    )
    encoded = key.to_encoded_object_key()
    reordered_encoded = replace(
        encoded, tags=dict(reversed(list(encoded.tags.items())))
    )

    assert hash(encoded) == hash(reordered_encoded)

    for codec in (msgspec.msgpack, msgspec.json):
        recovered = codec.decode(codec.encode(encoded), type=EncodedObjectKey)
        assert recovered.to_object_key() == key
        assert list(recovered.tags) == ["app", "tenant"]


def test_request_tags_reach_expanded_object_keys() -> None:
    ipc_key = IPCCacheServerKey.from_token_ids(
        model_name="model",
        world_size=2,
        worker_id=None,
        token_ids=[1, 2],
        request_configs={
            "lmcache.tag.tenant": "a",
            "lmcache.tag.app": "v1",
            "lmcache.skip_load": True,
        },
    )

    groups = ipc_key_to_object_keys(
        ipc_key, [b"1234"], [0, 1], DEFAULT_SHARD_REPLICATION_DESC
    )

    assert get_request_tags(ipc_key.request_configs) == {
        "app": "v1",
        "tenant": "a",
    }
    assert all(
        key.identity.tags == {"app": "v1", "tenant": "a"}
        for group in groups
        for key in group
    )
    assert ipc_key_to_object_keys(
        ipc_key, [], [0, 1], DEFAULT_SHARD_REPLICATION_DESC
    ) == [[], []]
    assert groups[1][0] == ObjectKey(
        b"1234", "model", groups[1][0].kv_rank, 1, tags={"app": "v1", "tenant": "a"}
    )


@pytest.mark.parametrize(
    "request_configs",
    [
        {"lmcache.tag.priority": 1},
        {"lmcache.tag.": "value"},
    ],
)
def test_request_tags_reject_invalid_values(
    request_configs: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="string values"):
        get_request_tags(request_configs)


def test_stored_layout_tag_is_reserved_for_internal_use() -> None:
    with pytest.raises(ValueError, match="reserved for internal use"):
        get_request_tags({f"lmcache.tag.{STORED_LAYOUT_TAG}": "blocked_scale_v1"})


def test_layout_tag_reaches_only_its_object_group() -> None:
    """A group whose stored layout changed gets its own key namespace (and L2
    name); the other groups' keys stay exactly as before."""
    ipc_key = IPCCacheServerKey.from_token_ids(
        model_name="model",
        world_size=1,
        worker_id=None,
        token_ids=[1, 2],
        request_configs={"lmcache.tag.tenant": "a"},
    )
    tagged_group, plain_group = ipc_key_to_object_keys(
        ipc_key,
        [b"1234"],
        [0, 1],
        ShardReplicationDesc(group_layout_tags=("blocked_scale_v1", "")),
    )
    (before,) = ipc_key_to_object_keys(
        ipc_key, [b"1234"], [0], DEFAULT_SHARD_REPLICATION_DESC
    )

    assert tagged_group[0].identity.tags == {
        "tenant": "a",
        STORED_LAYOUT_TAG: "blocked_scale_v1",
    }
    assert plain_group[0].identity.tags == {"tenant": "a"}
    assert tagged_group[0] != before[0]
    assert encode_storage_key(tagged_group[0]) != encode_storage_key(before[0])
