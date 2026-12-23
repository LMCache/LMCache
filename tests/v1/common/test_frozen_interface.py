# SPDX-License-Identifier: Apache-2.0
"""The frozen-interface decorators mark their target and change nothing else."""

# Standard
from abc import ABC, abstractmethod
from dataclasses import FrozenInstanceError, dataclass
from typing import Protocol, runtime_checkable
import enum
import inspect
import warnings

# Third Party
import pytest

# First Party
from lmcache.v1.common.frozen_interface import deprecated_interface, frozen_interface


def test_frozen_interface_marks_the_class_only() -> None:
    class Plain:
        def run(self) -> int:
            return 1

    marked = frozen_interface(Plain)

    class Child(Plain):
        pass

    assert marked is Plain
    assert vars(Plain)["__frozen_interface__"] is True
    assert "__frozen_interface__" not in vars(Child)
    assert Plain().run() == 1


def test_frozen_dataclass_keeps_dataclass_behaviour() -> None:
    @frozen_interface
    @dataclass(frozen=True)
    class Point:
        x: int
        y: int = 0

    assert Point(1) == Point(1, 0)
    assert hash(Point(1)) == hash(Point(1, 0))
    with pytest.raises(FrozenInstanceError):
        Point(1).x = 2  # type: ignore[misc]
    assert vars(Point)["__frozen_interface__"] is True


def test_frozen_enum_keeps_its_members() -> None:
    @frozen_interface
    class Color(enum.Enum):
        RED = 1
        BLUE = 2

    assert list(Color) == [Color.RED, Color.BLUE]
    assert Color(2) is Color.BLUE
    assert vars(Color)["__frozen_interface__"] is True


def test_frozen_abc_stays_abstract() -> None:
    @frozen_interface
    class Base(ABC):
        @abstractmethod
        def run(self) -> int: ...

    class Impl(Base):
        def run(self) -> int:
            return 1

    with pytest.raises(TypeError):
        Base()  # type: ignore[abstract]
    assert Impl().run() == 1


def test_frozen_protocol_keeps_structural_checks() -> None:
    @frozen_interface
    @runtime_checkable
    class Runner(Protocol):
        def run(self) -> int: ...

    class Structural:
        def run(self) -> int:
            return 1

    class Other:
        pass

    assert isinstance(Structural(), Runner)
    assert not isinstance(Other(), Runner)


def test_deprecated_member_warns_once_and_names_the_replacement() -> None:
    class Plain:
        @deprecated_interface("run")
        def run_old(self, n: int = 1) -> int:
            """Old spelling of run."""
            return n

    with pytest.warns(
        DeprecationWarning, match=r"Plain.run_old is deprecated: use run"
    ):
        assert Plain().run_old(2) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert Plain().run_old() == 1
    assert vars(Plain.run_old)["__deprecated_interface__"] == "run"
    assert Plain.run_old.__name__ == "run_old"
    assert Plain.run_old.__doc__ == "Old spelling of run."
    assert str(inspect.signature(Plain.run_old)) == "(self, n: int = 1) -> int"


def test_deprecated_member_without_replacement_still_warns() -> None:
    @deprecated_interface()
    def gone() -> int:
        return 2

    with pytest.warns(DeprecationWarning, match="gone is deprecated: .*no replacement"):
        assert gone() == 2
    assert vars(gone)["__deprecated_interface__"] == ""


def test_deprecated_member_keeps_property_and_abstractmethod() -> None:
    class Base(ABC):
        @property
        @deprecated_interface("size")
        def length(self) -> int:
            return 3

        @abstractmethod
        @deprecated_interface("run")
        def run_old(self) -> int: ...

    class Impl(Base):
        def run_old(self) -> int:
            return 1

    class Missing(Base):
        pass

    with pytest.raises(TypeError):
        Missing()  # type: ignore[abstract]
    with pytest.warns(DeprecationWarning, match="length is deprecated"):
        assert Impl().length == 3
    assert Impl().run_old() == 1


def test_deprecated_class_is_marked_not_wrapped() -> None:
    class Older:
        pass

    marked = deprecated_interface("Newer")(Older)

    class Child(Older):
        pass

    assert marked is Older
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert isinstance(Child(), Older)
    assert vars(Older)["__deprecated_interface__"] == "Newer"
    assert "__deprecated_interface__" not in vars(Child)
