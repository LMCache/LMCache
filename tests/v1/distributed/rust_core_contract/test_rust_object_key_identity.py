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


@pytest.mark.parametrize(
    ("model_name", "group_id", "salt", "message"),
    [
        ("bad@model", 0, "", "model_name must not contain"),
        ("model", -1, "", "object_group_id must be"),
        ("model", 0, "bad/salt", "cache_salt must not contain"),
        ("model", 0, "bad@salt", "cache_salt must not contain"),
        ("model", 0, "bad\\salt", "cache_salt must not contain"),
        ("model", 0, "bad\x00salt", "cache_salt must not contain"),
        ("model", 0, "é" * 129, "cache_salt exceeds max length"),
    ],
)
def test_identity_rejects_invalid_fields(
    identity_class: type[ObjectKeyIdentity],
    model_name: str,
    group_id: int,
    salt: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        identity_class(b"chunk", 0, model_name, group_id, salt)


def test_identity_accepts_read_only_tags_and_unicode_salt(
    identity_class: type[ObjectKeyIdentity],
) -> None:
    tags = {"tenant": "a"}
    salt = "é" * 127 + "\ud800"
    identity = identity_class(b"chunk", 0, "model", 0, salt, MappingProxyType(tags))
    tags["tenant"] = "b"
    assert identity.cache_salt == salt
    assert identity.tags == {"tenant": "a"}


def test_identity_tags_are_immutable_and_hashable(
    identity_class: type[ObjectKeyIdentity],
) -> None:
    identity = identity_class(b"chunk", 0, "model", tags={"tenant": "a"})
    tags = identity.tags
    original_hash = hash(tags)
    with pytest.raises(TypeError):
        tags["tenant"] = "b"  # type: ignore[index]
    assert identity.tags == {"tenant": "a"}
    assert hash(identity.tags) == original_hash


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


def test_for_chunks_shares_validated_fields(
    identity_class: type[ObjectKeyIdentity],
) -> None:
    pairs = [(b"", 0), (b"a" * 32, 2**90), (b"b" * 33, -(2**90))]
    tags = {"zone": "west"}
    keys = identity_class.for_chunks(iter(pairs), "model", 5, "tenant", tags)
    tags.clear()
    assert keys == [
        identity_class(chunk, rank, "model", 5, "tenant", {"zone": "west"})
        for chunk, rank in pairs
    ]
    assert identity_class.for_chunks([], "bad@model") == []
    with pytest.raises(ValueError, match="model_name"):
        identity_class.for_chunks(pairs, "bad@model")


def test_native_memory_handles_require_a_native_owner() -> None:
    native = pytest.importorskip("lmcache.v1.distributed._rust_core")
    with pytest.raises(TypeError):
        native.MemoryHandle()


def test_for_chunks_accepts_iterable_pairs(
    identity_class: type[ObjectKeyIdentity],
) -> None:
    pairs = [[b"a", 1], [b"b", 2]]
    assert identity_class.for_chunks(pairs, "m") == [  # type: ignore[arg-type]
        identity_class(b"a", 1, "m"),
        identity_class(b"b", 2, "m"),
    ]
