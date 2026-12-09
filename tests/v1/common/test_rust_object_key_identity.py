# SPDX-License-Identifier: Apache-2.0

"""Test the exported Rust type directly, independently of the Python dataclass."""

# Standard
import pickle  # noqa: TID251

# Third Party
import pytest

native = pytest.importorskip("lmcache.v1.common._rust_core")


def test_identity_equality_and_hash() -> None:
    identity = native.ObjectKeyIdentity(
        b"chunk", 7, "model", 2, "salt", {"tenant": "a", "region": "west"}
    )
    same = native.ObjectKeyIdentity(
        b"chunk", 7, "model", 2, "salt", {"region": "west", "tenant": "a"}
    )
    assert {identity: "found"}[same] == "found"
    assert native.ObjectKeyIdentity(b"chunk", 7, "model").object_group_id == 0
    assert identity != native.ObjectKeyIdentity(
        b"chunk", 7, "model", 3, "salt", {"tenant": "a", "region": "west"}
    )


def test_exported_fields_and_pickle() -> None:
    tags = {"tenant": "a"}
    identity = native.ObjectKeyIdentity(b"chunk", 2**80, "model\ud800", 2, "salt", tags)
    tags["tenant"] = "b"
    restored = pickle.loads(pickle.dumps(identity))

    assert type(restored) is native.ObjectKeyIdentity
    assert restored == identity
    assert restored.chunk_hash == b"chunk"
    assert restored.kv_rank == 2**80
    assert restored.model_name == "model\ud800"
    assert restored.object_group_id == 2
    assert restored.cache_salt == "salt"
    assert restored.tags == {"tenant": "a"}


def test_rejects_truthy_empty_tag_name() -> None:
    class TruthyString(str):
        def __bool__(self) -> bool:
            return True

    with pytest.raises(ValueError, match="tags require non-empty string names"):
        native.ObjectKeyIdentity(b"chunk", 7, "model", tags={TruthyString(""): "a"})


def test_rejects_duplicate_encoded_tag_names() -> None:
    class IdentityString(str):
        __hash__ = object.__hash__

        def __eq__(self, other: object) -> bool:
            return self is other

    tags = {IdentityString("tenant"): "a", IdentityString("tenant"): "b"}
    assert len(tags) == 2
    with pytest.raises(ValueError, match="duplicate encoded tag name"):
        native.ObjectKeyIdentity(b"chunk", 7, "model", tags=tags)
