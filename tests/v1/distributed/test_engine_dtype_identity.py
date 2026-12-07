# SPDX-License-Identifier: Apache-2.0
"""The engine KV dtype signature is a named identity field, not a tag.

The field is canonical in memory and travels in the reserved ``kv_dtype``
slot on the wire/storage name, so names written while the dtype lived in the
tag map keep the same bytes.
"""

# Third Party
import pytest

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    ENGINE_DTYPE_TAG,
    ObjectKey,
    ObjectKeyIdentity,
    identity_wire_tags,
    ipc_key_to_object_keys,
)
from lmcache.v1.distributed.key_codec import (
    decode_fs_filename,
    decode_storage_key,
    encode_fs_filename,
    encode_storage_key,
    encode_tags,
)


def _key(engine_dtype: str = "", tags: dict[str, str] | None = None) -> ObjectKey:
    return ObjectKey(
        chunk_hash=bytes(range(32)),
        model_name="org/model",
        kv_rank=3,
        object_group_id=7,
        cache_salt="tenant",
        engine_dtype=engine_dtype,
        tags=tags or {},
    )


class TestIdentityField:
    def test_defaults_to_empty(self):
        identity = ObjectKeyIdentity(
            chunk_hash=bytes(range(32)), kv_rank=0, model_name="m"
        )
        assert identity.engine_dtype == ""

    def test_clashes_with_legacy_tag(self):
        with pytest.raises(ValueError, match="conflicts"):
            ObjectKeyIdentity(
                chunk_hash=bytes(range(32)),
                kv_rank=0,
                model_name="m",
                engine_dtype="f8pth",
                tags={ENGINE_DTYPE_TAG: "bf16"},
            )

    def test_legacy_tag_is_lifted(self):
        identity = ObjectKeyIdentity(
            chunk_hash=bytes(range(32)),
            kv_rank=0,
            model_name="m",
            tags={ENGINE_DTYPE_TAG: "f8pth"},
        )
        assert identity.engine_dtype == "f8pth"
        assert dict(identity.tags) == {}

    @pytest.mark.parametrize("value", ["a@b", "a/b", "a\\b", "a\x00b", "x" * 257])
    def test_rejects_unusable_signature(self, value: str):
        with pytest.raises(ValueError):
            ObjectKeyIdentity(
                chunk_hash=bytes(range(32)),
                kv_rank=0,
                model_name="m",
                engine_dtype=value,
            )

    def test_flat_constructor_and_replace(self):
        key = _key("f8pth")
        assert key.engine_dtype == "f8pth"
        moved = ObjectKey(chunk_hash=b"x" * 32, model_name="m", kv_rank=0)
        assert moved.engine_dtype == ""
        assert (
            ObjectKey(identity=key.identity, engine_dtype="bf16").engine_dtype == "bf16"
        )


class TestWireTags:
    def test_reserved_slot_is_reintroduced(self):
        assert dict(identity_wire_tags(_key("f8pth").identity)) == {
            ENGINE_DTYPE_TAG: "f8pth"
        }
        assert dict(identity_wire_tags(_key("").identity)) == {}

    def test_aad_binds_the_dtype(self):
        # First Party
        from lmcache.v1.distributed.serde.aesgcm import _associated_data

        plain = _associated_data(_key("").identity)
        typed = _associated_data(_key("f8pth").identity)
        assert plain != typed
        assert b"kv_dtype" in typed and b"f8pth" in typed

    def test_blend_namespace_carries_the_dtype(self):
        # First Party
        from lmcache.v1.mp_coordinator.api import BlendNamespace

        ns = BlendNamespace.from_object_key(_key("f8pth"))
        assert dict(ns.tags)[ENGINE_DTYPE_TAG] == "f8pth"
        assert ns != BlendNamespace.from_object_key(_key("bf16"))

    def test_chunk_key_forks_on_dtype(self):
        # First Party
        from lmcache.v1.multiprocess.modules.kv_events import _chunk_key

        assert _chunk_key(_key("f8pth")) != _chunk_key(_key("bf16"))
        assert _chunk_key(_key("f8pth")) == _chunk_key(_key("f8pth"))

    def test_named_chunks_rejects_a_dtype_mismatch(self):
        # First Party
        from lmcache.v1.multiprocess.cache_control.key_resolver import (
            named_chunks_of_keys,
        )

        with pytest.raises(ValueError, match="same model"):
            named_chunks_of_keys([_key("f8pth"), _key("bf16")])

    def test_lookup_ipc_key_keeps_the_reserved_slot(self):
        # First Party
        from lmcache.v1.multiprocess.cache_control.key_resolver import (
            lookup_ipc_key,
        )

        ipc = lookup_ipc_key("m", 1, "tenant", tags={ENGINE_DTYPE_TAG: "f8pth"})
        assert ipc.request_configs is not None
        assert ipc.request_configs["lmcache.tag.kv_dtype"] == "f8pth"
        (keys,) = ipc_key_to_object_keys(
            ipc, [b"a" * 32], [0], DEFAULT_SHARD_REPLICATION_DESC
        )
        assert keys[0].engine_dtype == "f8pth"


class TestGrpcWire:
    def test_identity_keeps_the_reserved_tag_for_older_peers(self):
        # First Party
        from lmcache.v1.transport.grpc._proto_gen import p2p_service_pb2
        from lmcache.v1.transport.grpc.proto_codec import (
            compile_request_codec_for_types,
        )

        encode, decode = compile_request_codec_for_types(
            p2p_service_pb2.P2pUnlockObjectsRequest, (list[ObjectKey],)
        )
        key = _key("f8pth")
        message = encode(([key],), {})

        wire = message.keys[0].identity
        assert wire.engine_dtype == "f8pth"
        assert dict(wire.tags)[ENGINE_DTYPE_TAG] == "f8pth"
        assert decode(message)[0][0] == key


class TestPositionalCompatibility:
    def test_identity_tags_stay_the_sixth_positional_argument(self):
        identity = ObjectKeyIdentity(bytes(range(32)), 0, "m", 0, "", {"a": "b"})
        assert dict(identity.tags) == {"a": "b"}
        assert identity.engine_dtype == ""

    def test_ipc_chunk_hashes_stay_the_tenth_positional_argument(self):
        ipc = IPCCacheServerKey("m", 1, 0, b"", 0, 1, "r", "", None, b"x" * 32)
        assert ipc.chunk_hashes == b"x" * 32
        assert ipc.engine_dtype == ""

    def test_encoded_tags_stay_the_sixth_positional_argument(self):
        # First Party
        from lmcache.v1.distributed.api import EncodedObjectKey

        encoded = EncodedObjectKey("aa", "m", 0, 0, "", {"a": "b"})
        assert dict(encoded.tags) == {"a": "b"}
        assert encoded.engine_dtype == ""


class TestStorageName:
    def test_roundtrip_keeps_the_field(self):
        key = _key("fp8_e4m3|skip:3,7|auto:bf16")
        recovered = decode_storage_key(encode_storage_key(key))
        assert recovered.engine_dtype == key.engine_dtype
        assert dict(recovered.identity.tags) == {}

    def test_name_is_byte_identical_to_the_legacy_tag_slot(self):
        key = _key("f8pth")
        token = encode_tags({ENGINE_DTYPE_TAG: "f8pth"})
        expected = f"org/model@00000003@7@{bytes(range(32)).hex()}@tenant@{token}"
        assert encode_storage_key(key) == expected

    def test_a_legacy_tag_name_decodes_to_the_field(self):
        token = encode_tags({ENGINE_DTYPE_TAG: "f8pth"})
        legacy = f"org/model@00000003@7@{bytes(range(32)).hex()}@tenant@{token}"
        recovered = decode_storage_key(legacy)
        assert recovered.engine_dtype == "f8pth"
        assert dict(recovered.identity.tags) == {}

    def test_encoded_key_keeps_the_reserved_tag_for_older_readers(self):
        encoded = _key("f8pth").to_encoded_object_key()
        assert encoded.engine_dtype == "f8pth"
        assert dict(encoded.tags)[ENGINE_DTYPE_TAG] == "f8pth"
        # An older reader ignores engine_dtype and still sees the tag.
        old_view = encoded.to_object_key()
        assert old_view.engine_dtype == "f8pth"
        assert dict(old_view.identity.tags) == {}

    def test_fs_filename_roundtrip(self):
        key = _key("f8pth")
        assert decode_fs_filename(encode_fs_filename(key)) == key


class TestIpcPropagation:
    def test_ipc_key_carries_the_field_into_object_keys(self):
        ipc = IPCCacheServerKey.from_token_ids(
            model_name="m",
            world_size=1,
            worker_id=0,
            token_ids=[1, 2, 3],
            cache_salt="tenant",
            engine_dtype="f8pth",
        )
        out = ipc_key_to_object_keys(
            ipc, [b"a" * 32], [0], DEFAULT_SHARD_REPLICATION_DESC
        )[0]
        assert len(out) == 1
        assert out[0].engine_dtype == "f8pth"
        assert dict(out[0].identity.tags) == {}

    def test_no_worker_id_version_keeps_the_field(self):
        ipc = IPCCacheServerKey.from_token_ids(
            model_name="m",
            world_size=1,
            worker_id=0,
            token_ids=[1],
            engine_dtype="f8pth",
        )
        assert ipc.no_worker_id_version().engine_dtype == "f8pth"

    @pytest.mark.parametrize("value", ["a@b", "a/b", "x" * 257])
    def test_ipc_key_rejects_unusable_signature(self, value: str):
        with pytest.raises(ValueError):
            IPCCacheServerKey.from_token_ids(
                model_name="m",
                world_size=1,
                worker_id=0,
                token_ids=[1],
                engine_dtype=value,
            )
