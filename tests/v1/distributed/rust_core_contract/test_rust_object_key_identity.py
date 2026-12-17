# SPDX-License-Identifier: Apache-2.0

"""Run shared identity contracts and Rust-specific binding tests."""

# Standard
from types import MappingProxyType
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
    assert identity != identity_class(b"chunk", 7, "model", 2, "other", identity.tags)
    changed = dict(identity.tags, tenant="b")
    assert identity != identity_class(b"chunk", 7, "model", 2, "salt", changed)


def test_identity_fields_are_preserved(identity_class: type[ObjectKeyIdentity]) -> None:
    tags = {"tenant": "a"}
    salt = "é" * 127 + "\ud800"
    identity = identity_class(
        b"chunk", 2**80, "model\ud800", 2, salt, MappingProxyType(tags)
    )
    tags["tenant"] = "b"
    assert identity.chunk_hash == b"chunk"
    assert identity.kv_rank == 2**80
    assert identity.model_name == "model\ud800"
    assert identity.object_group_id == 2
    assert identity.cache_salt == salt
    assert identity.tags == {"tenant": "a"}
    original_hash = hash(identity.tags)
    with pytest.raises(TypeError):
        identity.tags["tenant"] = "b"  # type: ignore[index]
    assert hash(identity.tags) == original_hash


@pytest.mark.parametrize(
    "model,group,salt",
    [("bad@model", 0, ""), ("m", -1, ""), ("m", 0, "é" * 129)]
    + [("m", 0, c) for c in "@/\\\x00"],
)
def test_identity_rejects_invalid_fields(
    identity_class: type[ObjectKeyIdentity], model: str, group: int, salt: str
) -> None:
    with pytest.raises(ValueError):
        identity_class(b"chunk", 0, model, group, salt)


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


def test_for_chunks(identity_class: type[ObjectKeyIdentity]) -> None:
    pairs = [(b"", 0), (b"a" * 32, 2**90), (b"b" * 33, -(2**90))]
    tags = {"zone": "west"}
    keys = identity_class.for_chunks(iter(pairs), "model", 5, "tenant", tags)
    tags.clear()
    fields = ("model", 5, "tenant", {"zone": "west"})
    assert keys == [identity_class(h, r, *fields) for h, r in pairs]
    assert identity_class.for_chunks([[b"x", 1]], "m") == [  # type: ignore[list-item]
        identity_class(b"x", 1, "m")
    ]
    assert identity_class.for_chunks([], "bad@model") == []
    with pytest.raises(ValueError, match="model_name"):
        identity_class.for_chunks(pairs, "bad@model")


def test_native_memory_handles_require_a_native_owner() -> None:
    native = pytest.importorskip("lmcache.v1.distributed._rust_core")
    with pytest.raises(TypeError):
        native.MemoryHandle()
