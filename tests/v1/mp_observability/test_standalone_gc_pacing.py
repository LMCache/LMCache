# SPDX-License-Identifier: Apache-2.0

"""Test standalone MP GC pacing with an isolated heap."""

# Standard
from types import SimpleNamespace
import gc
import weakref

# Third Party
import pytest

# First Party
from lmcache.v1.mp_observability import gc_monitor as m


@pytest.fixture
def heap(monkeypatch):
    monkeypatch.delenv("LMCACHE_MP_GC_PACING", raising=False)
    h = SimpleNamespace(
        now=0.0,
        callbacks=[],
        threshold=(2000, 10, 10),
        enabled=True,
        frozen=0,
    )
    h.isenabled = lambda: h.enabled
    h.get_freeze_count = lambda: h.frozen
    h.get_threshold = lambda: h.threshold
    h.set_threshold = lambda *v: setattr(h, "threshold", v)
    monkeypatch.setattr(
        m,
        "sys",
        SimpleNamespace(
            implementation=SimpleNamespace(name="cpython"), version_info=(3, 14, 11)
        ),
    )
    monkeypatch.setattr(m, "sysconfig", SimpleNamespace(get_config_var=lambda _: 0))
    monkeypatch.setattr(m, "gc", h)
    monkeypatch.setattr(m, "time", SimpleNamespace(monotonic=lambda: h.now))
    return h


def sweep(heap, duration=0.40, gen=2, collected=3, uncollectable=0):
    info = dict(generation=gen, collected=collected, uncollectable=uncollectable)
    for cb in heap.callbacks:
        cb("start", info)
    heap.now += duration
    for cb in heap.callbacks:
        cb("stop", info)


def test_frequent_slow_sweeps_change_only_old_generation(heap):
    with m.standalone_gc_pacing():
        sweep(heap)
        assert heap.threshold == (2000, 10, 10)
        sweep(heap)
        assert heap.threshold == (2000, 10, 512)
        sweep(heap, 0.1, gen=1)
        assert heap.threshold == (2000, 10, 512)
        sweep(heap, 0.1)
        assert heap.threshold == (2000, 10, 10)
    assert not heap.callbacks


@pytest.mark.parametrize(
    "condition", ["frozen", "disabled", "manual", "off", "gil", "old"]
)
def test_leave_host_policy_alone(heap, monkeypatch, condition):
    if condition == "frozen":
        heap.frozen = 100
    elif condition == "disabled":
        heap.enabled = False
    elif condition == "manual":
        heap.threshold = (10000, 20, 50)
    elif condition == "off":
        monkeypatch.setenv("LMCACHE_MP_GC_PACING", "0")
    elif condition == "gil":
        monkeypatch.setattr(m, "sysconfig", SimpleNamespace(get_config_var=lambda _: 1))
    else:
        monkeypatch.setattr(
            m,
            "sys",
            SimpleNamespace(
                implementation=m.sys.implementation, version_info=(3, 14, 4)
            ),
        )
    prev = heap.threshold
    with m.standalone_gc_pacing():
        assert not heap.callbacks
    assert heap.threshold == prev


def test_slow_but_infrequent_or_brief_collections_stay_normal(heap):
    with m.standalone_gc_pacing():
        for _ in range(3):
            sweep(heap)
            heap.now += 91.0
        sweep(heap, 0.02)
        sweep(heap)
        assert heap.threshold == (2000, 10, 10)


@pytest.mark.parametrize(
    "case", ["timer", "uncollectable", "many", "freeze", "disable"]
)
def test_restore_after_elapsed_budget_or_cycle_pressure(heap, case):
    with m.standalone_gc_pacing():
        sweep(heap)
        sweep(heap)
        if case == "timer":
            heap.now += 60.0
            sweep(heap, 0.001, gen=0)
        elif case == "uncollectable":
            sweep(heap, uncollectable=1)
        elif case == "many":
            sweep(heap, collected=1024, gen=1)
        elif case == "freeze":
            heap.frozen = 10
            sweep(heap)
        else:
            heap.enabled = False
            sweep(heap)
        assert heap.threshold == (2000, 10, 10)


@pytest.mark.parametrize("override", [False, True])
def test_shutdown_does_not_overwrite_external_policy(heap, override):
    with pytest.raises(TimeoutError):
        with m.standalone_gc_pacing():
            with m.standalone_gc_pacing():
                assert len(heap.callbacks) == 1
                sweep(heap)
            sweep(heap)
            assert heap.threshold == (2000, 10, 512)
            if override:
                heap.threshold = (703, 12, 13)
                sweep(heap)
            raise TimeoutError
    assert not heap.callbacks
    assert heap.threshold == ((703, 12, 13) if override else (2000, 10, 10))


def test_actual_cpython_cycles_and_unwind(monkeypatch):
    class Cycle:
        pass

    monkeypatch.delenv("LMCACHE_MP_GC_PACING", raising=False)
    original = gc.get_threshold()
    old_cb = list(gc.callbacks)
    if (
        m.sys.implementation.name != "cpython"
        or m.sys.version_info[:3] != (3, 14, 11)
        or m.sysconfig.get_config_var("Py_GIL_DISABLED")
        or not gc.isenabled()
        or gc.get_freeze_count()
    ):
        pytest.skip("Requires the supported unfrozen CPython heap")
    try:
        gc.set_threshold(2000, 10, 10)
        with m.standalone_gc_pacing():
            (cb,) = [x for x in gc.callbacks if isinstance(x, m._SlowFullGC)]
            for _ in range(2):
                cb.started = m.time.monotonic() - 0.5
                cb("stop", dict(generation=2, collected=0, uncollectable=0))
            assert gc.get_threshold() == (2000, 10, 512)
            c = Cycle()
            c.self = c
            ref = weakref.ref(c)
            del c
            gc.collect()
            assert ref() is None
        assert gc.get_threshold() == (2000, 10, 10)
        assert gc.isenabled() and not gc.get_freeze_count()
        assert gc.callbacks == old_cb
    finally:
        gc.set_threshold(*original)
