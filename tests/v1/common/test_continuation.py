# SPDX-License-Identifier: Apache-2.0
"""A global hit must not mask a stale, partial or damaged continuation."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import threading

# Third Party
import pytest

# First Party
from lmcache.v1.common.continuation import (
    Boundary,
    Checkpoint,
    Component,
    Prefill,
    RestoreMiss,
)


def test_resume_after_eviction() -> None:
    """Reassemble independent state across two ranks before use."""
    parts = tuple(
        Component(kind, rank, start, 64, "fp16")
        for rank in (0, 1)
        for kind, start in (("global", 0), ("local", 49), ("conv", 0), ("recurrent", 0))
    )
    boundary = Boundary("tenant", "revision", "prefix", 64, "generation", parts)
    data = {part: bytes([i + 1]) * 16 for i, part in enumerate(parts)}
    cp = Checkpoint.capture(boundary, data, provenance="exact")
    fetched = {cp.key(part): buf for part, buf in data.items()}
    assert cp.restore(boundary, fetched) == data
    for part in parts:
        key = cp.key(part)
        incomplete = fetched.copy()
        del incomplete[key]
        with pytest.raises(RestoreMiss):
            cp.restore(boundary, incomplete)
        with pytest.raises(RestoreMiss):
            cp.restore(boundary, {**fetched, key: b"z" * 16})
    for changed in (
        dict(generation="old"),
        dict(execution="edited"),
        dict(namespace="other"),
        dict(prefix="other"),
        dict(components=parts[:-1]),
    ):
        with pytest.raises(RestoreMiss):
            cp.restore(replace(boundary, **changed), fetched)


def test_prefill_is_part_of_the_storage_key() -> None:
    part = Component("global", 0, 0, 8, "u8")
    boundary = Boundary("n", "exec", "prefix", 8, "v1", (part,))
    keys = set()
    for steps in ((), ((8, 8),), ((9, 9),), ((4, 4), (4, 4)), ((8, 16),)):
        producer = replace(boundary, prefill=steps)
        cp = Checkpoint.capture(producer, {part: b"kv"}, provenance="exact")
        assert cp.key(part) not in keys
        keys.add(cp.key(part))
    with pytest.raises(RestoreMiss):
        cp.restore(replace(boundary, prefill=((8, 8),)), {cp.key(part): b"kv"})


@pytest.mark.parametrize(
    "steps",
    [[], ([8, 8],), ((8,),), ((True, 8),), ((8, 7),), ((7, 7),), ((8, 8), (1, 1))],
)
def test_invalid_producer_history(steps: Prefill) -> None:
    part = Component("global", 0, 0, 8, "u8")
    with pytest.raises(ValueError, match="prefill"):
        replace(Boundary("n", "exec", "prefix", 8, "v1", (part,)), prefill=steps)


def test_checkpoint_requires_trusted_complete_producer() -> None:
    """A partial producer cannot define completeness from the bytes it found."""
    part = Component("buffer", 0, 0, 8, "u8")
    boundary = Boundary("n", "exec", "prefix", 8, "v1", (part,))
    for provenance, data in (
        ("approximate", {part: b"a"}),
        ("exact", {}),
        ("exact", {part: b""}),
    ):
        with pytest.raises(RestoreMiss):
            Checkpoint.capture(boundary, data, provenance=provenance)
    with pytest.raises(ValueError):
        replace(boundary, components=(part, part))
    with pytest.raises(ValueError):
        replace(boundary, tokens=7)


def test_parallel_mixed_restore() -> None:
    """Verify retained and fetched shards as one generation, or fail together."""
    parts = tuple(Component(name, 0, 0, 32, "u8") for name in ("global", "state"))
    keep, load = parts
    boundary = Boundary("ns", "exec", "ids", 32, "v1", parts)
    data = {keep: b"k" * 4096, load: b"s" * 4096}
    checkpoint = Checkpoint.capture(boundary, data, provenance="exact")
    fetched = {checkpoint.key(load): data[load]}
    resident = {keep: data[keep]}
    with ThreadPoolExecutor(2) as pool:
        assert (
            checkpoint.restore(boundary, fetched, resident=resident, workers=pool)
            == data
        )
        for retained, remote in (
            ({}, fetched),
            (resident, {}),
            ({keep: b"x" * 4096}, fetched),
            (resident, {checkpoint.key(load): b"x" * 4096}),
            ({keep: bytearray(data[keep])}, fetched),
            (resident, {**fetched, checkpoint.key(keep): data[keep]}),
            ({**resident, replace(keep, rank=1): data[keep]}, fetched),
        ):
            with pytest.raises(RestoreMiss):
                checkpoint.restore(boundary, remote, resident=retained, workers=pool)
        with pytest.raises(RestoreMiss):
            checkpoint.restore(
                replace(boundary, generation="v2"),
                fetched,
                resident=resident,
                workers=pool,
            )
        assert checkpoint.restore(boundary, {}, resident=data, workers=pool) == data
    assert checkpoint.restore(boundary, fetched, resident=resident) == data


def test_verify_pinned_state_without_returning_a_view() -> None:
    keep, load = (Component(name, 0, 0, 32, "u8") for name in ("global", "local"))
    boundary = Boundary("ns", "exec", "ids", 32, "v1", (keep, load))
    data = {keep: b"k" * 4096, load: b"s" * 4096}
    cp = Checkpoint.capture(boundary, data, provenance="exact")
    raw = {cp.key(load): data[load]}
    buf = bytearray(data[keep])
    view = memoryview(buf).toreadonly()
    with ThreadPoolExecutor(2) as pool:
        restored = cp.restore_missing(boundary, raw, pinned={keep: view}, workers=pool)
        assert restored == {load: data[load]}
        for bad in (memoryview(buf), view[::2], view[:-1]):
            with pytest.raises(RestoreMiss):
                cp.restore_missing(boundary, raw, pinned={keep: bad})
        with pytest.raises(RestoreMiss):
            cp.restore_missing(boundary, {}, pinned={keep: view})
        with pytest.raises(RestoreMiss):
            cp.restore_missing(
                boundary, {**raw, cp.key(keep): data[keep]}, pinned={keep: view}
            )
        buf[0] ^= 1
        with pytest.raises(RestoreMiss):
            cp.restore_missing(boundary, raw, pinned={keep: view}, workers=pool)
        view.release()
        with pytest.raises(RestoreMiss):
            cp.restore_missing(boundary, raw, pinned={keep: view})


def test_partial_submission_drains_snapshot_reads() -> None:
    parts = tuple(Component(str(i), 0, 0, 32, "u8") for i in range(2))
    boundary = Boundary("ns", "exec", "ids", 32, "v1", parts)
    data = dict.fromkeys(parts, b"x" * 4096)
    cp = Checkpoint.capture(boundary, data, provenance="exact")
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class FailingPool(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            if started.is_set():
                release.set()
                raise RuntimeError("pool closed")

            def read():
                started.set()
                assert release.wait(timeout=2)
                result = fn(*args, **kwargs)
                finished.set()
                return result

            future = super().submit(read)
            assert started.wait(timeout=2)
            return future

    with FailingPool(1) as pool:
        with pytest.raises(RuntimeError, match="pool closed"):
            cp.restore_missing(
                boundary,
                {},
                pinned={p: memoryview(v) for p, v in data.items()},
                workers=pool,
            )
        assert finished.is_set()
