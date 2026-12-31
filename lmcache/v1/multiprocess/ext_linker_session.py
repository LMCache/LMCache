# SPDX-License-Identifier: Apache-2.0
"""Optional MP-side fence for external linkers. No transport registration."""

# Standard
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
import math
import threading

# First Party
from lmcache.v1.multiprocess.deferred import Deferred

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.common.custom_types import IPCCacheServerKey
    from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
        EngineDrivenTransferModule,
    )
    from lmcache.v1.multiprocess.modules.lookup import LookupModule


@dataclass(frozen=True)
class Rejected:
    reason: Literal["closed", "busy", "duplicate"]


@dataclass(frozen=True)
class Pending:
    """Call finish on the MP worker, never on the transport receive thread."""

    reply: Deferred[bool]
    finish: Callable[[bool], None]


@dataclass
class _Request:
    reply: Deferred[bool]
    finalize: Callable[[bool], None]
    claimed: bool = False


class LinkerSession:
    """One connection generation. Admit before dispatching asynchronous work.

    Each request owns a distinct MP reservation. The supplied finalizer must
    quiesce its producer on failure and release the reservation synchronously.
    It must be bounded and must not reenter close. A late finish cannot touch
    a newer request, even if the caller reuses the same request ID.
    """

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError("limit must be positive")
        self._limit = limit
        self._condition = threading.Condition()
        self._closed = False
        self._active: dict[str, _Request] = {}

    @property
    def inflight(self) -> int:
        with self._condition:
            return len(self._active)

    def admit(
        self, request_id: str, finalize: Callable[[bool], None]
    ) -> Pending | Rejected:
        """Reserve capacity. Rejection never transfers resource ownership."""
        with self._condition:
            if self._closed:
                return Rejected("closed")
            if request_id in self._active:
                return Rejected("duplicate")
            if len(self._active) >= self._limit:
                return Rejected("busy")
            request = _Request(Deferred(), finalize)
            request.reply.allow_overlap()
            self._active[request_id] = request
        return Pending(request.reply, lambda ok: self._finish(request_id, request, ok))

    def lookup(
        self, module: "LookupModule", key: "IPCCacheServerKey", tp_size: int
    ) -> Pending | Rejected:
        """Fence an abandoned or lookup-only range, never one owned by retrieve.

        Finish after prefetch completion. On cancellation end_session also
        abandons any still controller-owned job via the session destroy hook.
        """

        def unlock(_: bool) -> None:
            try:
                module.free_lookup_locks(key, tp_size)
            finally:
                module.end_session(key.request_id)

        return self.admit(key.request_id, unlock)

    def store(
        self,
        module: "EngineDrivenTransferModule",
        key: "IPCCacheServerKey",
        instance_id: int,
        payload: Callable[[], bytes],
        abort: Callable[[], None],
    ) -> Pending | Rejected:
        """Commit a whole inline store or invoke the producer's reservation abort.

        The transfer module has no generic store rollback RPC. Never send an
        empty payload as a substitute for cancelling an unfinished store.
        """

        def commit(ok: bool) -> None:
            if not ok:
                abort()
                return
            try:
                data = payload()
            except Exception:
                abort()
                raise
            if not module.commit_store(key, instance_id, data):
                raise RuntimeError("store commit failed")

        return self.admit(key.request_id, commit)

    def retrieve(
        self,
        module: "EngineDrivenTransferModule",
        key: "IPCCacheServerKey",
        instance_id: int,
    ) -> Pending | Rejected:
        """Own a prepared retrieve through its final page or abort."""

        def commit(ok: bool) -> None:
            if not module.commit_retrieve(key, instance_id, failed=not ok) and ok:
                raise RuntimeError("retrieve commit failed")

        return self.admit(key.request_id, commit)

    def _finish(self, request_id: str, request: _Request, ok: bool) -> None:
        with self._condition:
            if request.claimed:
                return
            request.claimed = True
        self._settle(request_id, request, ok)

    def _settle(
        self, request_id: str, request: _Request, ok: bool, *, cancel: bool = False
    ) -> None:
        # Neither module calls nor inline Deferred callbacks may hold our lock.
        try:
            request.finalize(ok)
        except Exception as exc:
            request.reply.set_exception(exc)
        else:
            if cancel:
                request.reply.set_exception(CancelledError(request_id))
            else:
                request.reply.set_result(ok)
        finally:
            with self._condition:
                del self._active[request_id]
                self._condition.notify_all()

    def close(self, timeout: float = 0, *, abort_timeout: float = 1) -> bool:
        """Drain for timeout seconds, then allow abort_timeout for cleanup.

        A stalled finalizer keeps its generation fenced. Retry close or
        registration later. Never release a worker-owned reservation twice.
        """
        for value in (timeout, abort_timeout):
            if not math.isfinite(value) or not 0 <= value <= threading.TIMEOUT_MAX:
                raise ValueError("invalid timeout")
        with self._condition:
            self._closed = True
            if self._condition.wait_for(lambda: not self._active, timeout):
                return True
            remaining = [(k, r) for k, r in self._active.items() if not r.claimed]
            for _, request in remaining:
                request.claimed = True

        def abort() -> None:
            for request_id, request in remaining:
                self._settle(request_id, request, False, cancel=True)

        if remaining:
            threading.Thread(target=abort, daemon=True).start()
        with self._condition:
            return self._condition.wait_for(lambda: not self._active, abort_timeout)


class LinkerSlot:
    """Keep one slot per logical linker and retain the generation on disconnect."""

    def __init__(self, limit: int) -> None:
        self._lock = threading.Lock()
        self._current = LinkerSession(limit)
        self._limit = limit

    def register(self, timeout: float = 0) -> LinkerSession | Rejected:
        """Replace the prior generation only after its reservations drain."""
        with self._lock:
            old = self._current
        if not old.close(timeout):
            return Rejected("busy")
        with self._lock:
            if old is not self._current:
                return Rejected("duplicate")
            self._current = LinkerSession(self._limit)
            return self._current
