# SPDX-License-Identifier: Apache-2.0
"""A request handler's answer that may come after the handler returned."""

# Standard
from concurrent.futures import Future
from typing import Any, TypeVar, get_args, get_origin

T = TypeVar("T")


class Deferred(Future[T]):
    """A handler result that may be completed after the handler returned.

    The reply is sent when it completes; the handler's thread is free as
    soon as the handler returns. Annotate the handler -> Deferred[T]:
    T is the wire type. Only client-affinity handlers may return one.
    """

    @classmethod
    def completed(cls, result: T) -> "Deferred[T]":
        """Return a Deferred that already holds result."""
        deferred: Deferred[T] = cls()
        deferred.set_result(result)
        return deferred


def unwrap_deferred_type(annotation: Any) -> Any:
    """Return T for Deferred[T], and any other annotation as is."""
    if get_origin(annotation) is Deferred:
        return get_args(annotation)[0]
    return annotation
