# SPDX-License-Identifier: Apache-2.0
"""A request handler's answer that may come after the handler returned."""

# Standard
from typing import Any, TypeVar, get_args, get_origin

# First Party
from lmcache.v1.transport.futures import MessagingFuture

T = TypeVar("T")


def unwrap_deferred_type(annotation: Any) -> Any:
    """Return T for Deferred[T], and any other annotation as is."""
    if get_origin(annotation) is Deferred:
        return get_args(annotation)[0]
    return annotation


class Deferred(MessagingFuture[T]):
    """A handler's answer that may be set after the handler returned.

    The reply is sent when it is set; the handler's thread is free as soon
    as the handler returns. Annotate the handler -> Deferred[T]: T is the
    wire type. Only client-affinity handlers may return one. The handler's
    code sets it, from any thread, once.

    While it is pending the client's next request waits, unless the
    handler called allow_overlap.
    """

    def __init__(self) -> None:
        super().__init__()
        self._overlap_allowed = False

    @property
    def overlap_allowed(self) -> bool:
        """Whether the client's next request may start while this is pending."""
        return self._overlap_allowed

    def allow_overlap(self) -> None:
        """Let the client's next request start while this is pending. Call
        before the handler returns."""
        self._overlap_allowed = True

    @classmethod
    def completed(cls, result: T) -> "Deferred[T]":
        """Return a Deferred that already holds result."""
        deferred: Deferred[T] = cls()
        deferred.set_result(result)
        return deferred
