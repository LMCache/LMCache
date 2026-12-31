# SPDX-License-Identifier: Apache-2.0
"""Decorators that mark a frozen public interface.

The rule: a frozen interface may not gain, lose or change a public member, a
signature or its documented semantics without an approved design change.

``frozen_interface`` changes no behaviour; ``deprecated_interface`` makes a
function or method warn on its first call.
``tools/check_frozen_interfaces.py`` reads them from the source and compares
the public surface of every frozen class with the committed snapshot
``tools/frozen_interfaces.lock``; see ``docs/design/FROZEN_INTERFACES.md``.
"""

# Standard
from typing import Any, Callable, Protocol, TypeVar
import functools
import warnings

# First Party
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

_ClassT = TypeVar("_ClassT", bound=type)
_TargetT = TypeVar("_TargetT", bound=Callable[..., Any])


def _warn_on_first_call(func: _TargetT, reason: str) -> _TargetT:
    # One warning per callable, not per call site: a deprecated member on a hot
    # path must not flood the log.
    warned = False

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal warned
        if not warned:
            message = f"{func.__qualname__} is deprecated: {reason}"
            warnings.warn(message, DeprecationWarning, stacklevel=2)
            logger.warning(message)
            warned = True
        return func(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


def _mark(target: Any, name: str, value: object) -> None:
    # A protocol class is left alone: before Python 3.12 every attribute in its
    # __dict__ counts as a protocol member, so a marker would make isinstance()
    # reject every structural implementation.
    if Protocol not in getattr(target, "__bases__", ()):
        setattr(target, name, value)


def frozen_interface(cls: _ClassT) -> _ClassT:
    """Mark a class as a frozen interface.

    Every public member of the class is frozen: members may not be added,
    removed or renamed, and no signature, default, annotation or documented
    semantics may change, without an approved design change. Members whose name
    starts with a single underscore are not part of the interface.

    Example::

        @frozen_interface
        class StorageManager:
            def close(self) -> None: ...

    Args:
        cls: The class to mark. Put the decorator above ``@dataclass`` and
            ``@runtime_checkable``.

    Returns:
        The same class. Its own ``__dict__`` gains ``__frozen_interface__ =
        True``; subclasses are not marked. A ``Protocol`` class gets no
        attribute, because on Python 3.10 and 3.11 every attribute of a
        protocol class is a member that ``isinstance`` requires.
    """
    _mark(cls, "__frozen_interface__", True)
    return cls


def deprecated_interface(
    replacement: str | None = None,
) -> Callable[[_TargetT], _TargetT]:
    """Mark a member or a class as frozen but no longer maintained.

    A deprecated interface is kept exactly as it is. It follows the rule for a
    frozen interface, and no updates to it are accepted: callers should move to
    the replacement.

    Example::

        @frozen_interface
        class StorageManager:
            @deprecated_interface("submit_prefetch_task")
            def prefetch(self) -> None: ...

    Args:
        replacement: What to use instead, as plain text for readers, or None
            when there is no replacement.

    Returns:
        A decorator. A function or method is wrapped: its first call emits a
        ``DeprecationWarning`` and a log warning, "<name> is deprecated: use
        <replacement> instead", and name, docstring and signature are kept. A
        class is returned unchanged, so subclassing and ``isinstance`` are not
        affected, and constructing it does not warn. Either target gets the
        attribute ``__deprecated_interface__``, which holds ``replacement`` (an
        empty string for None). A ``Protocol`` class gets no attribute, as with
        ``frozen_interface``. Put the decorator below ``@property`` and
        ``@abstractmethod``.
    """
    reason = (
        f"use {replacement} instead"
        if replacement
        else "it is no longer maintained and has no replacement"
    )

    def mark(target: _TargetT) -> _TargetT:
        if not isinstance(target, type):
            target = _warn_on_first_call(target, reason)
        _mark(target, "__deprecated_interface__", replacement or "")
        return target

    return mark
