# SPDX-License-Identifier: Apache-2.0
"""The frozen-interface decorators mark their target and change nothing else."""

# Standard
from abc import ABC, abstractmethod
from dataclasses import FrozenInstanceError, dataclass
from typing import Protocol, runtime_checkable
import enum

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


def test_deprecated_interface_marks_a_member() -> None:
    class Plain:
        @deprecated_interface("run")
        def run_old(self) -> int:
            return 1

        @deprecated_interface()
        def gone(self) -> int:
            return 2

    assert Plain().run_old() == 1
    assert vars(Plain.run_old)["__deprecated_interface__"] == "run"
    assert Plain().gone() == 2
    assert vars(Plain.gone)["__deprecated_interface__"] == ""


def test_deprecated_interface_marks_a_class() -> None:
    @deprecated_interface("Newer")
    class Older:
        pass

    class Child(Older):
        pass

    assert vars(Older)["__deprecated_interface__"] == "Newer"
    assert "__deprecated_interface__" not in vars(Child)
