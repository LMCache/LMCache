# SPDX-License-Identifier: Apache-2.0

"""Dispatcher mapping recorded ``qualname`` strings to live callables.

The recorder writes one :class:`~lmcache.v1.mp_observability.trace.format.Record`
per decorated call, tagged by the function's fully-qualified name.
The dispatcher translates those strings back into concrete calls on a
live :class:`~lmcache.v1.distributed.storage_manager.StorageManager`.

Adding support for a new traced operation is a two-line change: put
``@enable_tracing`` on the function, then register a handler here with
a matching ``qualname``.  No per-op schemas, no new event types.
"""

# Future
from __future__ import annotations

# Standard
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import L1ManagerId, ObjectKey
from lmcache.v1.distributed.storage_manager import StorageManager

logger = init_logger(__name__)

#: Fully-qualified name of the ``StorageManager`` class.  Used to
#: build the qualnames of all its traced methods.  Kept as a constant
#: so tests and dispatcher registrations stay in lock-step if the class
#: is ever renamed or moved.
_SM_PREFIX = "lmcache.v1.distributed.storage_manager.StorageManager"


@dataclass
class OpenRead:
    """A replayed read of an old trace whose context has not exited yet.

    Attributes:
        read_keys: The keys ``unsafe_read`` returned.  Their read locks
            are released when the read gives up.
        complete: Whether every requested key was read.  A complete read
            that exits normally keeps its locks for a later
            ``finish_read`` record.
    """

    read_keys: list[ObjectKey]
    complete: bool


@dataclass
class ReplayContext:
    """State carried across dispatcher invocations during one replay.

    The driver creates exactly one ``ReplayContext`` per trace file,
    hands it to every dispatched handler, and closes the StorageManager
    when replay finishes.

    Attributes:
        sm: The live StorageManager that receives replayed calls.
        write_owners: The L1 manager that admitted each key in a replayed
            ``reserve_write`` whose ``finish_write`` has not been replayed
            yet, by the recorded writer tag (``None`` in traces recorded
            without one) and the key.  The recorder redacts owner ids
            because they are process-local, so replay rebuilds them from
            its own reservations.
        open_read_contexts: FIFO queue of the reads of an old trace's
            ``read_prefetched_results`` contexts entered but not yet
            exited.  Matching ``__enter__``/``__exit__`` records are
            popped in the order they were entered for the same
            ``keys`` tuple.  A dict-of-deques keyed on
            ``tuple(keys)`` supports interleaved contexts across
            different key sets.
    """

    sm: StorageManager
    write_owners: dict[tuple[str | None, ObjectKey], L1ManagerId] = field(
        default_factory=dict
    )
    open_read_contexts: dict[tuple[ObjectKey, ...], deque[OpenRead]] = field(
        default_factory=dict
    )


#: Type of a dispatcher handler: takes a :class:`ReplayContext` and an
#: already-decoded ``args`` dict (keys = parameter names, values =
#: native Python values restored by
#: :mod:`lmcache.v1.mp_observability.trace.codecs`).  Handlers return
#: nothing; any return value from the live call is discarded.
Handler = Callable[[ReplayContext, dict[str, Any]], None]


class CallDispatcher:
    """Registry mapping recorded qualnames to replay handlers.

    Handlers are plain callables — no per-op subclass hierarchy.  The
    default factory :func:`build_default_dispatcher` populates the
    registry with every v1 ``StorageManager`` operation.
    """

    def __init__(self) -> None:
        self._handlers: dict[str, Handler] = {}

    def register(self, qualname: str, handler: Handler) -> None:
        """Register a handler for *qualname*.

        Args:
            qualname: Fully-qualified call-site name exactly matching
                the ``qualname`` field written by the recorder.
            handler: Callable invoked on each matching record.

        Raises:
            ValueError: If a handler is already registered for
                *qualname*.
        """
        if qualname in self._handlers:
            raise ValueError(f"handler already registered for {qualname!r}")
        self._handlers[qualname] = handler

    def has(self, qualname: str) -> bool:
        """Return ``True`` if a handler is registered for *qualname*."""
        return qualname in self._handlers

    def registered_qualnames(self) -> list[str]:
        """Return the list of currently registered qualnames.

        Returns:
            A new list of qualname strings, suitable for inspection or
            assertion in tests.
        """
        return list(self._handlers)

    def dispatch(
        self,
        qualname: str,
        context: ReplayContext,
        args: dict[str, Any],
    ) -> None:
        """Invoke the handler for *qualname*.

        Args:
            qualname: The recorded qualname.
            context: Replay context passed through to the handler.
            args: Decoded argument dict for the call.

        Raises:
            KeyError: If no handler is registered for *qualname*.  The
                driver catches this and logs a warning so unknown
                qualnames (e.g. from a future trace level) do not stop
                replay.
        """
        handler = self._handlers.get(qualname)
        if handler is None:
            raise KeyError(qualname)
        handler(context, args)


# ---------------------------------------------------------------------------
# Default handlers for v1 StorageManager operations
# ---------------------------------------------------------------------------


def _call_sm_method(method_name: str) -> Handler:
    """Build a handler that forwards a record to ``sm.<method_name>``.

    The returned callable invokes ``getattr(ctx.sm, method_name)(**args)``
    and discards the result.  Used for every "plain" traced method on
    StorageManager — ``submit_prefetch_task``, ``finish_read``.

    Args:
        method_name: Attribute name on the live StorageManager.

    Returns:
        A :data:`Handler` closure.
    """

    def _handler(ctx: ReplayContext, args: dict[str, Any]) -> None:
        method = getattr(ctx.sm, method_name)
        method(**args)

    _handler.__name__ = f"_call_sm_{method_name}"
    return _handler


def _reserve_write(ctx: ReplayContext, args: dict[str, Any]) -> None:
    """Handle a ``reserve_write`` record.

    Reserves on the live StorageManager and remembers which L1 manager
    took each key, so the matching ``finish_write`` record can name the
    owners the recorder left out.

    Args:
        ctx: Active replay context.
        args: Decoded record arguments, forwarded as keyword arguments.
    """
    _, owners = ctx.sm.reserve_write(**args)
    writer_tag = args.get("writer_tag")
    ctx.write_owners.update({(writer_tag, k): o for k, o in owners.items()})


def _finish_write(ctx: ReplayContext, args: dict[str, Any]) -> None:
    """Handle a ``finish_write`` record.

    Finishes the keys with the owners stashed by :func:`_reserve_write`.
    A key without a stashed owner — the trace was truncated before its
    reservation, or the replay target had no room for it — is logged
    and left out so replay does not abort.

    Args:
        ctx: Active replay context.
        args: Decoded record arguments.  Must contain ``"keys"``.
    """
    _complete_write(ctx, args, "finish_write")


def _abort_write(ctx: ReplayContext, args: dict[str, Any]) -> None:
    """Replay a staging discard using owners from the replay target."""
    _complete_write(ctx, args, "abort_write")


def _complete_write(ctx: ReplayContext, args: dict[str, Any], method: str) -> None:
    """Consume the owners of the named completion's replayed reservations."""
    keys = args["keys"]
    writer_tag = args.get("writer_tag")
    owners = {
        key: ctx.write_owners.pop((writer_tag, key))
        for key in keys
        if (writer_tag, key) in ctx.write_owners
    }
    if len(owners) != len(keys):
        logger.warning(
            "trace replay: %s with no matching reserve_write for "
            "%d of %d keys; completing the rest",
            method,
            len(keys) - len(owners),
            len(keys),
        )
    if owners:
        completion_args = {**args, "keys": list(owners)}
        if method == "abort_write":
            ctx.sm.abort_write(**completion_args, l1_owners=owners)
        else:
            ctx.sm.finish_write(**completion_args, l1_owners=owners)


def _enter_read_prefetched(ctx: ReplayContext, args: dict[str, Any]) -> None:
    """Handle an old trace's ``read_prefetched_results.__enter__`` record.

    StorageManager no longer has that context manager, so the read is
    replayed through ``unsafe_read`` and stashed under ``tuple(keys)``.
    The matching ``__exit__`` handler pops the oldest entry for that key
    tuple, preserving FIFO order when multiple contexts are
    simultaneously open for identical key lists.

    Args:
        ctx: Active replay context.
        args: Decoded record arguments.  Must contain ``"keys"``.
    """
    keys = args["keys"]
    read_keys, _ = ctx.sm.unsafe_read(keys)
    ctx.open_read_contexts.setdefault(tuple(keys), deque()).append(
        OpenRead(read_keys=read_keys, complete=len(read_keys) == len(keys))
    )


def _exit_read_prefetched(ctx: ReplayContext, args: dict[str, Any]) -> None:
    """Handle an old trace's ``read_prefetched_results.__exit__`` record.

    Pops the oldest read opened for ``tuple(keys)``.  If it did not read
    every key, releases the keys it read, as the recorded context did on
    exit.  If no matching open read exists — typically because the trace
    was truncated between the enter and exit events — logs a warning and
    continues so replay does not abort.

    Args:
        ctx: Active replay context.
        args: Decoded record arguments.  Must contain ``"keys"``.
    """
    keys = args["keys"]
    key_tuple = tuple(keys)
    pending = ctx.open_read_contexts.get(key_tuple)
    if not pending:
        logger.warning(
            "trace replay: read_prefetched_results.__exit__ with no "
            "matching __enter__ (keys=%d); ignoring",
            len(keys),
        )
        return
    read = pending.popleft()
    if not pending:
        del ctx.open_read_contexts[key_tuple]
    # Replay does not reproduce caller-side exceptions, so this is a clean
    # exit: only an incomplete read gives its locks back here.
    if not read.complete and read.read_keys:
        ctx.sm.finish_read(keys=read.read_keys)


def release_open_reads(ctx: ReplayContext) -> None:
    """Release the read locks of every read whose context never exited.

    The recorded run released them when the context was torn down, so a
    replay that stops early (truncated trace, interruption) does the same
    before it closes the StorageManager.

    Args:
        ctx: Active replay context.  Its ``open_read_contexts`` is empty
            afterwards.
    """
    for key_tuple, pending in list(ctx.open_read_contexts.items()):
        while pending:
            read = pending.popleft()
            if not read.read_keys:
                continue
            try:
                ctx.sm.finish_read(keys=read.read_keys)
            except Exception:
                # Keep releasing the other reads: this runs while replay
                # unwinds, possibly from an interruption.
                logger.exception(
                    "trace replay: releasing a dangling read raised (keys=%d)",
                    len(key_tuple),
                )
        ctx.open_read_contexts.pop(key_tuple, None)


def build_default_dispatcher() -> CallDispatcher:
    """Return a :class:`CallDispatcher` populated with v1 handlers.

    Covers every qualname the storage-level recorder emits:

    * ``StorageManager.reserve_write``
    * ``StorageManager.finish_write``
    * ``StorageManager.abort_write``
    * ``StorageManager.submit_prefetch_task``
    * ``StorageManager.finish_read`` (also under its former qualname
      ``StorageManager.finish_read_prefetched``, so older traces replay)
    * ``StorageManager.read_prefetched_results.__enter__`` and
      ``__exit__``, which only older traces carry: replayed through
      ``StorageManager.unsafe_read``

    Returns:
        A ready-to-use dispatcher.  Callers may further register
        additional handlers on it for future trace levels.
    """
    dispatcher = CallDispatcher()
    for method_name in ("submit_prefetch_task", "finish_read"):
        dispatcher.register(
            f"{_SM_PREFIX}.{method_name}",
            _call_sm_method(method_name),
        )
    # Older trace files carry the former qualname; keep them replayable.
    dispatcher.register(
        f"{_SM_PREFIX}.finish_read_prefetched", _call_sm_method("finish_read")
    )
    dispatcher.register(f"{_SM_PREFIX}.reserve_write", _reserve_write)
    dispatcher.register(f"{_SM_PREFIX}.finish_write", _finish_write)
    dispatcher.register(f"{_SM_PREFIX}.abort_write", _abort_write)
    # Older trace files record reads as a context manager StorageManager no
    # longer has; keep them replayable.
    dispatcher.register(
        f"{_SM_PREFIX}.read_prefetched_results.__enter__",
        _enter_read_prefetched,
    )
    dispatcher.register(
        f"{_SM_PREFIX}.read_prefetched_results.__exit__",
        _exit_read_prefetched,
    )
    return dispatcher
