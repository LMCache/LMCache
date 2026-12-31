# SPDX-License-Identifier: Apache-2.0
# Standard
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch
import ast
import threading

# Third Party
import pytest

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.multiprocess import ext_linker_session
from lmcache.v1.multiprocess.ext_linker_session import (
    LinkerSession,
    LinkerSlot,
    Pending,
    Rejected,
)
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import SessionManager


def key(i: int) -> IPCCacheServerKey:
    return IPCCacheServerKey("model", 1, 0, bytes(16), 0, 4, str(i))


def test_close_fences_concurrent_unlocks():
    session = LinkerSession(8)
    module = Mock(spec=LookupModule)
    entered = threading.Barrier(9)
    release = threading.Event()

    def unlock(*args):
        entered.wait(5)
        assert release.wait(5)

    module.free_lookup_locks.side_effect = unlock
    with ThreadPoolExecutor(9) as pool:
        requests = []
        for i in range(8):
            pending = session.lookup(module, key(i), 1)
            assert isinstance(pending, Pending)
            requests.append(pending)
        closing = pool.submit(session.close, 5)
        for pending in requests:
            pool.submit(pending.finish, True)
        entered.wait(5)
        assert not closing.done()
        assert session.inflight == 8
        assert not any(p.reply.query() for p in requests)
        release.set()
        assert closing.result(5)
    assert all(p.reply.result(1) for p in requests)
    assert module.free_lookup_locks.call_count == module.end_session.call_count == 8
    assert session.inflight == 0


def test_timeout_abandons_controller_owned_prefetch_once():
    ctx = Mock()
    ctx.session_manager = SessionManager(Mock(), cleanup_interval=None)
    with patch.object(LookupModule, "_setup_metrics"):
        module = LookupModule(ctx)
    ctx.session_manager.get_or_create("1").lookup_layout = Mock()
    job = Mock()
    module._prefetch_jobs["1"] = job
    session = LinkerSession(1)
    pending = session.lookup(module, key(1), 1)
    assert isinstance(pending, Pending)
    with patch.object(module, "_consume_prefetch_result", return_value=None):
        assert session.close(0.001)
    pending.finish(True)
    assert session.close()
    with pytest.raises(CancelledError):
        pending.reply.result(1)
    ctx.storage_manager.abandon_prefetch_task.assert_called_once_with(job.handle)
    assert ctx.session_manager.get("1") is None
    assert module.report_status()["active_prefetch_jobs"] == 0


def test_backpressure_and_reused_id():
    session = LinkerSession(1)
    healthy = LinkerSession(1)
    release = Mock()
    first = session.admit("a", release)
    assert isinstance(first, Pending) and first.reply.overlap_allowed
    assert session.admit("a", release) == Rejected("duplicate")
    assert session.admit("b", release) == Rejected("busy")
    other = healthy.admit("b", release)
    assert isinstance(other, Pending)
    other.finish(True)
    first.finish(True)
    next_request = session.admit("a", release)
    assert isinstance(next_request, Pending)
    first.finish(False)
    assert not next_request.reply.query()
    assert session.close()
    assert session.admit("c", release) == Rejected("closed")
    assert release.call_count == 3
    assert healthy.inflight == session.inflight == 0


def test_stalled_abort_keeps_generation_fenced():
    session = LinkerSession(1)
    release = threading.Event()
    pending = session.admit("a", lambda _: release.wait(5))
    assert isinstance(pending, Pending)
    assert not session.close(abort_timeout=0.01)
    pending.finish(True)
    assert session.inflight == 1
    release.set()
    assert session.close(timeout=2)
    with pytest.raises(CancelledError):
        pending.reply.result(1)


def test_cleanup_failure_does_not_strand_siblings():
    session = LinkerSession(2)
    failed = session.admit("a", Mock(side_effect=ValueError("unlock")))
    other = session.admit("b", Mock())
    assert isinstance(failed, Pending) and isinstance(other, Pending)
    assert session.close()
    with pytest.raises(ValueError, match="unlock"):
        failed.reply.result(1)
    with pytest.raises(CancelledError):
        other.reply.result(1)


def test_concurrent_disconnect_and_reregister():
    def cycle(index: int):
        slot = LinkerSlot(3)
        session = slot.register()
        with ThreadPoolExecutor(5) as workers:
            for generation in range(30):
                assert isinstance(session, LinkerSession)
                lookup = Mock(spec=LookupModule)
                transfer = Mock(spec=EngineDrivenTransferModule)
                store = Mock()
                base = 1000 * index + 3 * generation
                requests = [
                    session.lookup(lookup, key(base), 1),
                    session.store(
                        transfer, key(base + 1), index, lambda: b"data", store
                    ),
                    session.retrieve(transfer, key(base + 2), index),
                ]
                start = threading.Barrier(5)

                def race(fn, *args, start=start):
                    start.wait(5)
                    return fn(*args)

                jobs = []
                for request in requests:
                    assert isinstance(request, Pending)
                    jobs.append(workers.submit(race, request.finish, True))
                jobs.append(workers.submit(race, session.close))
                replacement = workers.submit(race, slot.register)
                for job in jobs:
                    job.result(5)
                new = replacement.result(5)
                assert isinstance(new, LinkerSession)
                assert session.close() and session.inflight == 0
                for request in requests:
                    assert isinstance(request, Pending)
                    request.finish(False)
                    try:
                        assert request.reply.result(1)
                    except CancelledError:
                        pass
                lookup.free_lookup_locks.assert_called_once_with(key(base), 1)
                lookup.end_session.assert_called_once_with(str(base))
                transfer.commit_retrieve.assert_called_once()
                assert transfer.commit_store.call_count + store.call_count == 1
                session = new

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(cycle, range(4), timeout=30))


def test_replacement_aborts_old_transfers_before_reusing_ids():
    slot = LinkerSlot(2)
    old = slot.register()
    assert isinstance(old, LinkerSession)
    module = Mock(spec=EngineDrivenTransferModule)
    abort = Mock()
    store = old.store(module, key(1), 3, lambda: b"unused", abort)
    retrieve = old.retrieve(module, key(2), 3)
    assert isinstance(store, Pending) and isinstance(retrieve, Pending)
    new = slot.register()
    assert isinstance(new, LinkerSession)
    fresh = new.store(module, key(1), 3, lambda: b"fresh", abort)
    assert isinstance(fresh, Pending)
    for pending in (store, retrieve):
        pending.finish(True)
        with pytest.raises(CancelledError):
            pending.reply.result(1)
    assert old.close() and new.inflight == 1
    abort.assert_called_once_with()
    module.commit_retrieve.assert_called_once_with(key(2), 3, failed=True)
    module.commit_store.assert_not_called()
    fresh.finish(True)
    module.commit_store.assert_called_once_with(key(1), 3, b"fresh")
    assert fresh.reply.result(1) and new.inflight == 0


def test_mp_only_sources():
    for path in (Path(__file__), Path(ext_linker_session.__file__)):
        source = path.read_text()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "pickle"
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] != "pickle" for a in node.names)
        for name in ("inprocess", "in_process"):
            assert "lmcache/" + name not in source.replace(".", "/")
