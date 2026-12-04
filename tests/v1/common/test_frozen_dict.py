# SPDX-License-Identifier: Apache-2.0
"""Tests for immutable dictionary helpers."""

# Standard
import pickle  # noqa: TID251

# Third Party
import pytest

# First Party
from lmcache.v1.common.frozen_dict import freeze_dict


def test_freeze_dict_snapshots_and_hashes_independent_of_order() -> None:
    source = {"a": 1, "b": 2}
    frozen = freeze_dict(source)

    source["a"] = 3

    assert frozen == {"a": 1, "b": 2}
    assert hash(frozen) == hash(freeze_dict({"b": 2, "a": 1}))
    with pytest.raises(TypeError, match="immutable"):
        frozen["a"] = 3


def test_freeze_dict_can_sort_keys() -> None:
    frozen = freeze_dict({"b": 2, "a": 1}, sort_keys=True)

    assert list(frozen) == ["a", "b"]


@pytest.mark.parametrize("protocol", [0, pickle.HIGHEST_PROTOCOL])
def test_pickle_roundtrip_preserves_contents_and_immutability(protocol: int) -> None:
    frozen = freeze_dict({"b": 2, "a": 1})
    recovered = pickle.loads(pickle.dumps(frozen, protocol=protocol))
    assert list(recovered.items()) == list(frozen.items())
    assert hash(recovered) == hash(frozen)
    with pytest.raises(TypeError, match="immutable"):
        recovered["a"] = 3
