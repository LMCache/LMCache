# SPDX-License-Identifier: Apache-2.0
"""Exercise the operator report and the synchronous restore transaction."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import threading

# Third Party
import pytest

# First Party
from lmcache.integration.vllm.experimental.adaptive_restore import (
    AdaptiveRestore,
    layout_digest,
)
from lmcache.integration.vllm.experimental.prefix_integrity import PIAReport
from lmcache.v1.common.continuation import Boundary, Checkpoint, Component

KEEP = Component("global", 0, 0, 512, "k")
LOAD = Component("window", 0, 448, 512, "v")
BOUNDARY = Boundary("ns", "e" * 64, "prefix", 512, "one", (KEEP, LOAD), ((512, 512),))
DATA = {KEEP: b"kept", LOAD: b"disk"}
CP = Checkpoint.capture(BOUNDARY, DATA, provenance="exact")


def measurement() -> dict[str, object]:
    return {
        "execution": BOUNDARY.execution,
        "layout": layout_digest(CP, frozenset({KEEP})),
        "tokens": 512,
        "prefill": [[512, 512]],
        "warm_match": True,
        "fetch_bytes": 4,
        "pairs_us": [[40, 80], [50, 80], [50, 90]],
    }


def policy(tmp_path, *, pin=True, **changes):
    doc = {
        "model": "test",
        "schema": "lmcache.pia.v4",
        "rules": [],
        "continuation": {
            "action": "recompute",
            "components": ["global_kv", "local_kv", "positions"],
            "observations": [
                {
                    "sha256": "a" * 64,
                    "replay": "drift",
                    "checkpoint": "exact_on_sample",
                    "serving": "untested",
                }
            ],
        },
        "calibration": [measurement()],
    }
    doc.update(changes)
    path = tmp_path / "pia.json"
    raw = json.dumps(doc).encode()
    path.write_bytes(raw)
    return PIAReport.load(
        path, "test", hashlib.sha256(raw).hexdigest() if pin else None
    )


class Target:
    def __init__(self):
        self.live = bytearray(DATA[KEEP])
        self.raw = {CP.key(LOAD): DATA[LOAD]}
        self.published = []
        self.staged = None
        self.reads = 0

    @contextmanager
    def reserve(self):
        self.reads += 1
        try:
            yield self
        finally:
            self.staged = None

    def read(self):
        return self.raw, {KEEP: memoryview(self.live).toreadonly()}

    def stage(self, payload):
        self.staged = payload
        return {p: memoryview(data) for p, data in payload.items()}

    def publish(self):
        self.published.append(self.staged)


def attempt(connector, target, boundary=BOUNDARY, **kw):
    return connector.try_restore(boundary, CP, frozenset({KEEP}), target.reserve, **kw)


def test_report_drives_verified_install(tmp_path: Path):
    target = Target()
    connector = AdaptiveRestore(policy(tmp_path), world_size=1)
    assert attempt(connector, target)
    assert target.published == [{LOAD: DATA[LOAD]}]
    assert target.staged is None
    assert not attempt(
        AdaptiveRestore(policy(tmp_path, pin=False), world_size=1), target
    )
    assert not attempt(connector, target, queue_us=22)
    assert target.reads == 1


@pytest.mark.parametrize(
    "field", ["execution", "generation", "namespace", "prefix", "tokens"]
)
def test_boundary_mismatch(tmp_path, field):
    target = Target()
    boundary = (
        replace(BOUNDARY, tokens=1024, prefill=((1024, 1024),))
        if field == "tokens"
        else replace(BOUNDARY, **{field: "other"})
    )
    assert not attempt(
        AdaptiveRestore(policy(tmp_path), world_size=1), target, boundary
    )
    assert target.reads == 0


@pytest.mark.parametrize("damage", ["missing", "old", "live", "stage", "overlap", "io"])
def test_no_partial_install(tmp_path, damage):
    target = Target()
    if damage == "missing":
        target.raw.clear()
    if damage == "old":
        target.raw[CP.key(LOAD)] = b"lost"
    if damage == "live":
        target.live[0] ^= 1
    if damage == "stage":
        target.stage = lambda payload: {LOAD: memoryview(b"lost")}
    if damage == "overlap":
        target.raw[CP.key(KEEP)] = b"kept"
    if damage == "io":

        def failed():
            raise OSError("short read")

        target.read = failed
    assert not attempt(AdaptiveRestore(policy(tmp_path), world_size=1), target)
    assert not target.published and target.staged is None


def test_history_selects_its_own_cost_before_reservation(tmp_path: Path) -> None:
    row = measurement()
    split = dict(row, prefill=[[256, 256], [256, 256]], pairs_us=[[90, 80]] * 3)
    doc = policy(tmp_path, calibration=[row, split])
    assert len(doc.calibration) == 2
    assert {cost.prefill for cost in doc.calibration} == {
        ((512, 512),),
        ((256, 256), (256, 256)),
    }
    connector = AdaptiveRestore(doc, world_size=1)
    target = Target()
    assert attempt(connector, target)
    for steps in ((), ((256, 256), (256, 256)), ((512, 1024),), ((513, 513),)):
        expected = replace(BOUNDARY, prefill=steps)
        cp = Checkpoint.capture(expected, DATA, provenance="exact")
        for actual in (CP, cp):
            assert not connector.try_restore(
                expected,
                actual,
                frozenset({KEEP}),
                lambda: pytest.fail("unexpected reservation"),
            )
    with pytest.raises(ValueError, match="Duplicate"):
        policy(tmp_path, calibration=[row, row])


def test_require_history_and_warm_agreement(tmp_path: Path) -> None:
    row = measurement()
    assert not policy(tmp_path, calibration=[dict(row, warm_match=False)]).calibration
    with pytest.raises(ValueError):
        policy(tmp_path, calibration=[dict(row, warm_match=1)])
    del row["prefill"]
    del row["warm_match"]
    with pytest.raises(ValueError):
        policy(tmp_path, calibration=[row])
    old = policy(tmp_path, schema="lmcache.pia.v3", calibration=[row])
    assert old.requires_continuation and not old.calibration
    assert not attempt(AdaptiveRestore(old, world_size=1), Target())


@pytest.mark.parametrize(
    "steps",
    [
        None,
        [],
        [512],
        [[512]],
        [[True, 512]],
        [[512, 512.0]],
        [[0, 512]],
        [[512, 511]],
        [[511, 512]],
        [[512, 512], [1, 1]],
        [[512, 2**63]],
    ],
)
def test_invalid_prefill(tmp_path: Path, steps: object) -> None:
    row = measurement()
    with pytest.raises(ValueError, match="prefill"):
        policy(tmp_path, calibration=[dict(row, prefill=steps)])


def test_cancel_busy_and_retry(tmp_path):
    connector = AdaptiveRestore(policy(tmp_path), world_size=1)
    owner, peer = Target(), Target()
    start = threading.Event()
    release = threading.Event()
    original = owner.stage

    def stage(payload):
        readback = original(payload)
        start.set()
        assert release.wait(5)
        return readback

    owner.stage = stage
    with ThreadPoolExecutor(2) as pool:
        pending = pool.submit(attempt, connector, owner)
        assert start.wait(5)
        try:
            assert not pool.submit(attempt, connector, peer).result(2)
            connector.cancel()
            assert not attempt(connector, peer)
            assert peer.reads == 0
        finally:
            release.set()
        assert not pending.result(2)
    assert not owner.published and owner.staged is None
    assert attempt(connector, peer)


@pytest.mark.parametrize("value", [False, 0, -1, 1.5, None, "1"])
def test_bad_latency(tmp_path, value):
    with pytest.raises(ValueError):
        policy(
            tmp_path,
            calibration=[
                {
                    "execution": "a" * 64,
                    "layout": "b" * 64,
                    "tokens": 1,
                    "prefill": [[1, 1]],
                    "warm_match": True,
                    "fetch_bytes": 4,
                    "pairs_us": [[value, 5]] * 3,
                }
            ],
        )


def test_rollback_and_retry_on_publish_failure(tmp_path):
    class Fault(Target):
        @contextmanager
        def reserve(self):
            try:
                with super().reserve() as active:
                    yield active
            except Exception:
                self.published.clear()
                raise

        def publish(self):
            super().publish()
            raise RuntimeError("failed commit")

    connector = AdaptiveRestore(policy(tmp_path), world_size=1)
    target = Fault()
    with pytest.raises(RuntimeError, match="failed commit"):
        attempt(connector, target)
    assert not target.published and target.staged is None
    assert attempt(connector, Target())


def test_mismatch_and_outlier_do_not_authorize_restore(tmp_path):
    target = Target()
    doc = policy(tmp_path)
    row = doc.calibration[0]
    for bad in (
        replace(row, restore_us=80),
        replace(row, layout="f" * 64),
        replace(row, fetch_bytes=42),
        replace(row, tokens=256),
        replace(row, execution="f" * 64),
    ):
        assert not attempt(
            AdaptiveRestore(replace(doc, calibration=(bad,)), world_size=1), target
        )
    assert not attempt(
        AdaptiveRestore(
            policy(
                tmp_path,
                continuation={
                    "action": "recompute",
                    "components": ["positions"],
                    "observations": [],
                },
            ),
            world_size=1,
        ),
        target,
    )
    assert target.reads == 0


def test_partial_block_publication_is_removed(tmp_path):
    # Standard
    from types import SimpleNamespace

    # First Party
    from lmcache.integration.vllm.experimental.adaptive_restore import BlockReservation

    events = []

    class Pool:
        null_block = None

        def touch(self, blocks):
            events.append(("pin", len(blocks)))

        def get_new_blocks(self, n):
            return [SimpleNamespace(block_id=i) for i in range(n)]

        def cache_full_blocks(self, request, blocks, start, end, size, gid):
            events.append(("commit", gid))
            if gid == 2:
                raise RuntimeError("commit fault")

        def evict_blocks(self, ids):
            events.append(("rollback", ids))

        def free_blocks(self, blocks):
            events.append(("free", len(blocks)))

        def get_num_free_blocks(self):
            return 10

    target = Target()
    live = [SimpleNamespace(block_id=7, block_hash=b"valid", ref_cnt=0)]
    reservation = BlockReservation(
        Pool(),
        SimpleNamespace(block_hashes=[b"key"]),
        512,
        live,
        {1: (448, 64), 2: (448, 64)},
        target.read,
        lambda payload, blocks: target.stage(payload),
    )
    with pytest.raises(RuntimeError, match="commit fault"):
        attempt(AdaptiveRestore(policy(tmp_path), world_size=1), reservation)
    assert events == [
        ("pin", 1),
        ("commit", 1),
        ("commit", 2),
        ("rollback", {0, 1}),
        ("free", 2),
        ("free", 1),
    ]


@pytest.mark.parametrize(
    "fault", ["cancel", "busy", "pressure", "stale", "publish", "events", "moved", "ok"]
)
def test_scheduler_pool(tmp_path, fault, monkeypatch):
    """Use vLLM's actual prefix hash table, free list and reference counts."""
    # Standard
    from types import SimpleNamespace

    # First Party
    from lmcache.integration.vllm.experimental.adaptive_restore import BlockReservation

    BlockPool = pytest.importorskip("vllm.v1.core.block_pool").BlockPool
    pool = BlockPool(12, True, 64)
    hashes = [bytes([i]) * 32 for i in range(8)]
    request = SimpleNamespace(block_hashes=hashes, all_token_ids=list(range(512)))
    live = pool.get_new_blocks(8)
    pool.cache_full_blocks(request, live, 0, 8, 64, 0)
    pool.free_blocks(live)
    free = pool.get_num_free_blocks()
    connector = AdaptiveRestore(policy(tmp_path), world_size=1)
    target = Target()
    ranges = {1: (448, 64), 2: (448, 64)}
    started = threading.Event()
    release = threading.Event()

    def read():
        if fault == "cancel":
            started.set()
            assert release.wait(10)
        return target.read()

    def transaction():
        return BlockReservation(
            pool,
            request,
            512,
            live,
            ranges,
            read,
            lambda payload, blocks: target.stage(payload),
        )

    reservation = transaction()
    if fault == "events":
        pool.enable_kv_cache_events = True
    if fault == "moved":
        request.block_hashes = list(reversed(hashes))
    if fault == "pressure":
        ranges[1] = (0, 64)
        reservation = transaction()
    if fault == "stale":
        pool.evict_blocks({live[-1].block_id})
    if fault == "busy":
        pool.touch(live)
    if fault == "publish":
        original = pool.cache_full_blocks

        def partial(*args):
            original(*args)
            raise RuntimeError("partial")

        with monkeypatch.context() as ctx:
            ctx.setattr(pool, "cache_full_blocks", partial)
            with pytest.raises(RuntimeError, match="partial"):
                attempt(connector, reservation)
    elif fault == "cancel":

        def interrupt():
            assert started.wait(10)
            try:
                assert not attempt(connector, transaction())
                connector.cancel()
            finally:
                release.set()

        with ThreadPoolExecutor(1) as peer:
            future = peer.submit(interrupt)
            assert not attempt(connector, reservation)
            future.result(timeout=10)
    else:
        assert attempt(connector, reservation) == (fault == "ok")
    if fault == "busy":
        assert all(b.ref_cnt == 1 for b in live)
        pool.free_blocks(live)
    for gid in ranges:
        assert bool(pool.get_cached_block(hashes[-1], [gid])) == (fault == "ok")
    if fault in {"publish", "cancel"}:
        assert attempt(connector, transaction())
        assert pool.get_cached_block(hashes[-1], [0, 1, 2])
    assert pool.get_num_free_blocks() == free
    assert all(b.ref_cnt == 0 for b in pool.blocks if not b.is_null)


def test_multi_rank_does_not_reserve(tmp_path):
    target = Target()
    assert not attempt(AdaptiveRestore(policy(tmp_path), world_size=2), target)
    assert target.reads == 0


def test_cleanup_error_is_fatal(tmp_path):
    # First Party
    from lmcache.v1.common.continuation import RestoreMiss

    class Broken(Target):
        @contextmanager
        def reserve(self):
            yield self
            raise RestoreMiss("bad cleanup")

    with pytest.raises(RestoreMiss, match="bad cleanup"):
        attempt(AdaptiveRestore(policy(tmp_path), world_size=1), Broken())


def test_declined_restore_hides_sparse_junction():
    # Standard
    from types import SimpleNamespace

    # First Party
    from lmcache.integration.vllm.experimental.adaptive_restore import resolve_lookup

    manager = SimpleNamespace(empty_kv_cache_blocks=object())

    def lookup():
        raise AssertionError("partial prefix reached scheduler")

    assert resolve_lookup(manager, False, lookup) == (
        manager.empty_kv_cache_blocks,
        0,
        0,
    )
    assert resolve_lookup(manager, True, lambda: ("blocks", 512, 0)) == (
        "blocks",
        512,
        0,
    )


class LocalManager:
    empty_kv_cache_blocks = ()

    def prefix_cache_lookup_enabled(self, request):
        return request.enabled

    def get_computed_blocks(self, request, max_cache_hit_length=None):
        return ("native", request.hit, 64)


class LocalRequest:
    enabled = True
    hit = 512

    def get_max_cache_hit_length(self):
        return 512


def test_scheduler_scope(tmp_path):
    # First Party
    from lmcache.integration.vllm.experimental.adaptive_restore import (
        _bind_lookup,
        _Plan,
    )

    manager, target, selected = LocalManager(), Target(), LocalRequest()

    def choose(req):
        if req is selected:
            return _Plan(BOUNDARY, CP, frozenset({KEEP}), target.reserve)
        return None

    with _bind_lookup(manager, policy(tmp_path), choose, world_size=1):
        assert manager.get_computed_blocks(LocalRequest()) == ("native", 512, 64)
        assert not target.published
        assert manager.get_computed_blocks(selected) == ("native", 512, 64)
        assert target.published == [{LOAD: DATA[LOAD]}]
        target.raw.clear()
        assert manager.get_computed_blocks(selected) == ((), 0, 0)
    assert manager.get_computed_blocks(selected) == ("native", 512, 64)


def test_scheduler_guardrails(tmp_path):
    # First Party
    from lmcache.integration.vllm.experimental.adaptive_restore import (
        _bind_lookup,
        _Plan,
    )

    manager, target, req = LocalManager(), Target(), LocalRequest()
    report = policy(tmp_path)

    def choose(req):
        return _Plan(BOUNDARY, CP, frozenset({KEEP}), target.reserve)

    with pytest.raises(ValueError):
        with _bind_lookup(manager, report, choose, world_size=2):
            pytest.fail("bound parallel lookup")
    with pytest.raises(ZeroDivisionError):
        with _bind_lookup(manager, report, choose, world_size=1):
            with pytest.raises(RuntimeError):
                with _bind_lookup(manager, report, choose, world_size=1):
                    pytest.fail("double bind")
            with ThreadPoolExecutor(1) as peer, pytest.raises(RuntimeError):
                peer.submit(manager.get_computed_blocks, req).result()
            assert manager.get_computed_blocks(req, 511) == ((), 0, 0)
            req.enabled = False
            manager.get_computed_blocks(req)
            assert target.reads == 0
            req.enabled = True
            req.hit = 256
            assert manager.get_computed_blocks(req) == ((), 0, 0)
            raise ZeroDivisionError
    assert manager.get_computed_blocks(req) == ("native", 256, 64)


def test_scheduler_waits_for_worker_exit(tmp_path):
    """Losing a worker after the write must leave the block unindexed."""
    # Standard
    from types import SimpleNamespace
    import mmap
    import subprocess
    import sys

    # First Party
    from lmcache.integration.vllm.experimental.adaptive_restore import BlockReservation

    BlockPool = pytest.importorskip("vllm.v1.core.block_pool").BlockPool
    pool = BlockPool(12, True, 64)
    hashes = [bytes([i]) * 32 for i in range(8)]
    request = SimpleNamespace(block_hashes=hashes, all_token_ids=list(range(512)))
    live = pool.get_new_blocks(8)
    pool.cache_full_blocks(request, live, 0, 8, 64, 0)
    pool.free_blocks(live)
    free = pool.get_num_free_blocks()
    connector = AdaptiveRestore(policy(tmp_path), world_size=1)
    target = Target()
    path = tmp_path / "blocks"
    path.write_bytes(bytes(12 * len(DATA[LOAD])))
    worker = """
import mmap, os, sys
with open(sys.argv[1], "r+b") as f, mmap.mmap(f.fileno(), 0) as blocks:
    value = sys.stdin.buffer.read()
    offset = int(sys.argv[2])
    blocks[offset:offset+len(value)] = value
    if sys.argv[3] == "crash":
        os._exit(23)
"""

    def write(payload, blocks):
        offset = blocks[1][0].block_id * len(DATA[LOAD])
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(path), str(offset), mode],
            input=payload[LOAD],
            timeout=20,
            check=False,
        )
        assert not pool.get_cached_block(hashes[-1], [1])
        with path.open("r+b") as f, mmap.mmap(f.fileno(), 0) as view:
            actual = view[offset : offset + len(DATA[LOAD])]
        assert actual == DATA[LOAD]
        if proc.returncode == 23:
            raise OSError("No completion from worker")
        proc.check_returncode()
        return {LOAD: memoryview(actual)}

    for mode in ("crash", "retry"):
        reservation = BlockReservation(
            pool, request, 512, live, {1: (448, 64)}, target.read, write
        )
        success = mode == "retry"
        assert attempt(connector, reservation) is success
        assert bool(pool.get_cached_block(hashes[-1], [0, 1])) is success
        assert pool.get_num_free_blocks() == free


def test_missing_index_entry_does_not_expose_native_hit(tmp_path):
    # First Party
    from lmcache.integration.vllm.experimental.adaptive_restore import _bind_lookup
    from lmcache.v1.common.continuation import RestoreMiss

    manager = LocalManager()

    def select(request):
        raise RestoreMiss("No trusted entry for selected request")

    with _bind_lookup(manager, policy(tmp_path), select, world_size=1):
        assert manager.get_computed_blocks(LocalRequest()) == ((), 0, 0)
