# SPDX-License-Identifier: Apache-2.0
"""A request handler's answer that may come after the handler returned."""

# Standard
from typing import Any, Callable, Generic, TypeVar, cast, get_args, get_origin
import threading

# First Party
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

T = TypeVar("T")


def unwrap_deferred_type(annotation: Any) -> Any:
    """Return T for Deferred[T], and any other annotation as is."""
    if get_origin(annotation) is Deferred:
        return get_args(annotation)[0]
    return annotation


class Deferred(Generic[T]):
    """A handler's answer that may be set after the handler returned.

    The reply is sent when it is set; the handler's thread is free as soon
    as the handler returns. Annotate the handler -> Deferred[T]: T is the
    wire type. Only client-affinity handlers may return one. Any thread may
    set it, once; it cannot be cancelled.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._done = False
        self._result: T | None = None
        self._error: BaseException | None = None
        self._callbacks: list[Callable[["Deferred[T]"], None]] = []

    @classmethod
    def completed(cls, result: T) -> "Deferred[T]":
        """Return a Deferred that already holds result."""
        deferred: Deferred[T] = cls()
        deferred.set_result(result)
        return deferred

    def done(self) -> bool:
        """Whether the answer is set."""
        return self._done

    def result(self) -> T:
        """Return the answer.

        Raises:
            BaseException: The error the answer is, if it is one.
            RuntimeError: If the answer is not set yet.
        """
        if not self._done:
            raise RuntimeError("The deferred answer is not set yet")
        if self._error is not None:
            raise self._error
        return cast(T, self._result)

    def exception(self) -> BaseException | None:
        """Return the error the answer is, or None."""
        return self._error

    def set_result(self, result: T) -> None:
        """Answer with result.

        Raises:
            RuntimeError: If it is already answered.
        """
        self._answer(result, None)

    def set_exception(self, error: BaseException) -> None:
        """Answer with an error.

        Raises:
            RuntimeError: If it is already answered.
        """
        self._answer(None, error)

    def add_done_callback(self, fn: Callable[["Deferred[T]"], None]) -> None:
        """Call fn(self) once answered: now if it is, else on the thread
        that answers. A callback that raises is logged."""
        with self._lock:
            if not self._done:
                self._callbacks.append(fn)
                return
        self._run(fn)

    def _answer(self, result: T | None, error: BaseException | None) -> None:
        with self._lock:
            if self._done:
                raise RuntimeError("The deferred is already answered")
            self._result, self._error = result, error
            self._done = True
            callbacks, self._callbacks = self._callbacks, []
        for fn in callbacks:
            self._run(fn)

    def _run(self, fn: Callable[["Deferred[T]"], None]) -> None:
        try:
            fn(self)
        except Exception:
            logger.exception("A deferred answer's callback failed")
