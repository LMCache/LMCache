# SPDX-License-Identifier: Apache-2.0
"""Immutable dictionary helpers."""

# Standard
from collections.abc import Mapping
from typing import Any, NoReturn, TypeVar, cast

K = TypeVar("K")
V = TypeVar("V")


class FrozenDict(dict[K, V]):
    """An immutable dictionary snapshot.

    Like other immutable containers, hashing requires every contained key and
    value to be hashable.
    """

    __slots__ = ()

    def __hash__(self) -> int:  # type: ignore[override]
        return hash(frozenset(self.items()))

    def __reduce__(self) -> tuple[Any, ...]:
        # Reconstruct via the constructor so pickle/deepcopy never invoke the
        # disabled ``__setitem__`` mutator on non-empty snapshots.
        return (type(self), (list(self.items()),))

    def _immutable(self, *args: object, **kwargs: object) -> NoReturn:
        raise TypeError("FrozenDict is immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable
    __ior__ = _immutable


_EMPTY_FROZEN_DICT: FrozenDict[Any, Any] = FrozenDict()


def freeze_dict(mapping: Mapping[K, V], *, sort_keys: bool = False) -> FrozenDict[K, V]:
    """Return an immutable snapshot, optionally ordered by key."""
    if not mapping:
        return cast(FrozenDict[K, V], _EMPTY_FROZEN_DICT)
    if sort_keys:
        return FrozenDict(sorted(mapping.items(), key=lambda item: cast(Any, item[0])))
    return FrozenDict(mapping)
