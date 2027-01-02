# SPDX-License-Identifier: Apache-2.0

"""Shared OTel span registry for cross-subscriber context propagation.

:class:`SpanRegistry` stores active spans keyed by
``(session_id, span_name, transfer_key)`` so that multiple subscribers sharing
the same instance can look up parent span contexts without tight coupling.
Request-level and legacy spans use an empty transfer key.

All reads and writes happen on the single EventBus drain thread — no locking
is needed.
"""

# Future
from __future__ import annotations

# Standard
from typing import Any

# First Party
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)


class SpanRegistry:
    """Registry of spans keyed by session, logical name and transfer key.

    ``span_name`` is a logical identifier (e.g. ``"request"``, ``"retrieve"``,
    ``"store"``) that decouples parent-lookup from the concrete OTel span name.
    ``transfer_key`` distinguishes concurrent transfers of the same request;
    omit it for request-level spans and events without a transfer key.

    All methods must be called from the EventBus drain thread; no locking is
    performed.

    Example usage across two subscribers that share one registry::

        registry = SpanRegistry()
        bus.register_subscriber(MPServerTracingSubscriber(registry))
        bus.register_subscriber(MyL1TracingSubscriber(registry))

        # Inside MyL1TracingSubscriber._on_l1_start:
        parent_ctx = (
            registry.get_context(
                session_id, "retrieve", transfer_key=transfer_key
            )
            or registry.get_context(session_id, "request")
        )
        span = tracer.start_span("l1.read", context=parent_ctx, ...)
    """

    def __init__(self) -> None:
        # (session_id, span_name, transfer_key) -> (span, otel_context)
        self._active: dict[tuple[str, str, str], tuple[Any, Any]] = {}
        # session_id -> set of (span_name, transfer_key) for O(session_spans) cleanup
        self._by_session: dict[str, set[tuple[str, str]]] = {}

    def open(
        self,
        session_id: str,
        span_name: str,
        span: Any,
        ctx: Any,
        *,
        transfer_key: str = "",
    ) -> None:
        """Register an open span and its OTel context.

        Args:
            session_id: The request session identifier.
            span_name: Logical name for the span (e.g. ``"request"``,
                ``"retrieve"``).
            span: The OTel span object.
            ctx: The OTel context containing the span (from
                ``trace.set_span_in_context(span)``).
            transfer_key: Operation identifier, or empty for request-level
                and legacy spans.
        """
        self._active[(session_id, span_name, transfer_key)] = (span, ctx)
        session_spans = self._by_session.get(session_id)
        if session_spans is None:
            self._by_session[session_id] = {(span_name, transfer_key)}
        else:
            session_spans.add((span_name, transfer_key))

    def get(
        self, session_id: str, span_name: str, *, transfer_key: str = ""
    ) -> tuple[Any, Any] | None:
        """Return ``(span, context)`` for an open span, or ``None``.

        Args:
            session_id: The request session identifier.
            span_name: Logical span name to look up.
            transfer_key: Operation identifier; empty selects a request-level
                or legacy span, not an arbitrary active transfer.

        Returns:
            ``(span, otel_context)`` if the span is registered, else ``None``.
        """
        return self._active.get((session_id, span_name, transfer_key))

    def get_context(
        self, session_id: str, span_name: str, *, transfer_key: str = ""
    ) -> Any | None:
        """Return the OTel context for an open span, or ``None``.

        Convenience wrapper over :meth:`get` for callers that only need the
        context to pass as a ``context=`` argument when starting a child span.

        Args:
            session_id: The request session identifier.
            span_name: Logical span name to look up.
            transfer_key: Operation identifier; empty selects a request-level
                or legacy span.

        Returns:
            The OTel context, or ``None`` if the span is not registered.
        """
        entry = self.get(session_id, span_name, transfer_key=transfer_key)
        return entry[1] if entry is not None else None

    def pop(
        self, session_id: str, span_name: str, *, transfer_key: str = ""
    ) -> tuple[Any, Any] | None:
        """Remove and return ``(span, context)``, or ``None`` if absent.

        Args:
            session_id: The request session identifier.
            span_name: Logical span name to remove.
            transfer_key: Operation identifier; empty selects a request-level
                or legacy span.

        Returns:
            ``(span, otel_context)`` if the span was registered, else ``None``.
        """
        return self._remove_entry((session_id, span_name, transfer_key))

    def all_session_ids(self) -> set[str]:
        """Return the set of session IDs that have at least one open span.

        Returns:
            Set of session ID strings currently tracked in the registry.
        """
        return set(self._by_session)

    def clear_session(self, session_id: str) -> None:
        """End all open spans for *session_id* and remove them.

        Intended for use in ``shutdown()`` to clean up leaked spans when the
        EventBus stops unexpectedly.

        Args:
            session_id: The request session identifier to clean up.
        """
        session_spans = self._by_session.pop(session_id, None)
        if not session_spans:
            return
        for span_name, transfer_key in session_spans:
            entry = self._active.pop((session_id, span_name, transfer_key), None)
            if entry is None:
                continue
            span, _ = entry
            try:
                span.end()
            except Exception:
                logger.debug(
                    "SpanRegistry: error ending leaked span for session %s key %s",
                    session_id,
                    span_name,
                )

    def _remove_entry(self, key: tuple[str, str, str]) -> tuple[Any, Any] | None:
        """Remove one active span entry and prune its per-session index."""
        entry = self._active.pop(key, None)
        if entry is None:
            return None
        session_id, span_name, transfer_key = key
        session_spans = self._by_session.get(session_id)
        if session_spans is not None:
            session_spans.discard((span_name, transfer_key))
            if not session_spans:
                del self._by_session[session_id]
        return entry


_registry: SpanRegistry | None = None


def get_span_registry() -> SpanRegistry:
    """Return the process-level singleton :class:`SpanRegistry`.

    The registry is created on first call.  Pass a fresh :class:`SpanRegistry`
    directly to subscriber constructors when test isolation is needed.

    Returns:
        The shared :class:`SpanRegistry` instance.
    """
    global _registry
    if _registry is None:
        _registry = SpanRegistry()
    return _registry
