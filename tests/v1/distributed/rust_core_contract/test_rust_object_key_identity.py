# SPDX-License-Identifier: Apache-2.0

"""Run shared identity contracts and Rust-specific binding tests."""

# Standard
import pickle  # noqa: TID251

# Third Party
import pytest

# First Party
from lmcache.v1.common.identity import ObjectKeyIdentity


@pytest.fixture(params=["python", "rust"])
def identity_class(request: pytest.FixtureRequest) -> type[ObjectKeyIdentity]:
    if request.param == "python":
        return ObjectKeyIdentity
    return pytest.importorskip("lmcache.v1.distributed._rust_core").ObjectKeyIdentity


def test_identity_equality_and_hash(identity_class: type[ObjectKeyIdentity]) -> None:
    identity = identity_class(
        b"chunk", 7, "model", 2, "salt", {"tenant": "a", "region": "west"}
    )
    same = identity_class(
        b"chunk", 7, "model", 2, "salt", {"region": "west", "tenant": "a"}
    )
    assert {identity: "found"}[same] == "found"
    assert identity_class(b"chunk", 7, "model").object_group_id == 0
    assert identity != identity_class(
        b"chunk", 7, "model", 3, "salt", {"tenant": "a", "region": "west"}
    )


def test_identity_fields_are_preserved(identity_class: type[ObjectKeyIdentity]) -> None:
    tags = {"tenant": "a"}
    identity = identity_class(b"chunk", 2**80, "model\ud800", 2, "salt", tags)
    tags["tenant"] = "b"
    assert identity.chunk_hash == b"chunk"
    assert identity.kv_rank == 2**80
    assert identity.model_name == "model\ud800"
    assert identity.object_group_id == 2
    assert identity.cache_salt == "salt"
    assert identity.tags == {"tenant": "a"}


def test_native_pickle_round_trip() -> None:
    native = pytest.importorskip("lmcache.v1.distributed._rust_core")
    identity = native.ObjectKeyIdentity(
        b"chunk", 2**80, "model\ud800", 2, "salt", {"tenant": "a"}
    )
    restored = pickle.loads(pickle.dumps(identity))
    assert type(restored) is native.ObjectKeyIdentity
    assert restored == identity


def test_rejects_truthy_empty_tag_name() -> None:
    native = pytest.importorskip("lmcache.v1.distributed._rust_core")

    class TruthyString(str):
        def __bool__(self) -> bool:
            return True

    with pytest.raises(ValueError, match="tags require non-empty string names"):
        native.ObjectKeyIdentity(b"chunk", 7, "model", tags={TruthyString(""): "a"})


def test_rejects_duplicate_encoded_tag_names() -> None:
    native = pytest.importorskip("lmcache.v1.distributed._rust_core")

    class IdentityString(str):
        __hash__ = object.__hash__

        def __eq__(self, other: object) -> bool:
            return self is other

    tags = {IdentityString("tenant"): "a", IdentityString("tenant"): "b"}
    assert len(tags) == 2
    with pytest.raises(ValueError, match="duplicate encoded tag name"):
        native.ObjectKeyIdentity(b"chunk", 7, "model", tags=tags)
