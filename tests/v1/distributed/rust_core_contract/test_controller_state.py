# SPDX-License-Identifier: Apache-2.0

"""Shared contracts of the Python and Rust controller state."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from typing import cast
import os

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey, PrefetchTaskSpec
from lmcache.v1.distributed.config import ControllerImplementation
from lmcache.v1.distributed.storage_controllers.controller_state import (
    PrefetchLoop,
    PrefetchQueue,
    PrefetchStep,
    PrefetchTransition,
    StoreBudget,
    StoreLoop,
    StoreStep,
    create_prefetch_loop,
    create_prefetch_queue,
    create_store_budget,
    create_store_loop,
)
from lmcache.v1.platform import create_event_notifier


@pytest.fixture(params=["python", "rust-state", "rust"])
def implementation(request: pytest.FixtureRequest) -> ControllerImplementation:
    if request.param != "python":
        pytest.importorskip("lmcache.v1.distributed._rust_core")
    return request.param


@pytest.fixture
def budget(implementation: ControllerImplementation) -> StoreBudget:
    return create_store_budget(implementation)


@pytest.fixture
def queue(implementation: ControllerImplementation) -> PrefetchQueue:
    return create_prefetch_queue(implementation)


@pytest.fixture(params=["python", "rust"])
def loop_implementation(request: pytest.FixtureRequest) -> ControllerImplementation:
    if request.param == "rust":
        pytest.importorskip("lmcache.v1.distributed._rust_core")
    return request.param


@pytest.fixture
def store_loop(loop_implementation: ControllerImplementation) -> StoreLoop:
    return create_store_loop(loop_implementation)


@pytest.fixture
def prefetch_loop(loop_implementation: ControllerImplementation) -> PrefetchLoop:
    return create_prefetch_loop(loop_implementation)


def _key(chunk: int, salt: str = "") -> ObjectKey:
    return ObjectKey(
        chunk_hash=chunk.to_bytes(4, "big"),
        model_name="model",
        kv_rank=0,
        cache_salt=salt,
        extra_attributes={"request": chunk},
    )


def _spec(name: str) -> PrefetchTaskSpec:
    return cast(PrefetchTaskSpec, name)


def test_budget_counts_a_shared_key_once_until_its_last_store_ends(
    budget: StoreBudget,
) -> None:
    budget.record((0, 1), 100, [_key(1), _key(2)], [10, 20])
    budget.record((1, 1), 200, [_key(2), _key(3)], [99, 30])
    assert budget.bytes() == 60

    budget.finish((0, 1))
    assert budget.bytes() == 50
    budget.finish((1, 1))
    assert budget.bytes() == 0


def test_budget_keys_differ_by_identity_not_extra_attributes(
    budget: StoreBudget,
) -> None:
    other_request = ObjectKey(identity=_key(1).identity, extra_attributes={})
    budget.record((0, 1), 100, [_key(1), _key(1, salt="tenant")], [10, 20])
    budget.record((0, 2), 100, [other_request], [40])
    assert budget.bytes() == 30


def test_budget_expires_due_stores_and_ignores_finish_afterwards(
    budget: StoreBudget,
) -> None:
    budget.record((0, 1), 100, [_key(1)], [10])
    budget.record((0, 2), 200, [_key(2)], [20])

    budget.expire(99)
    assert budget.bytes() == 30
    budget.expire(100)
    assert budget.bytes() == 20
    budget.finish((0, 1))
    assert budget.bytes() == 20
    budget.finish((0, 2))
    budget.expire(300)
    assert budget.bytes() == 0


def test_budget_rejects_a_recorded_task_and_mismatched_sizes(
    budget: StoreBudget,
) -> None:
    budget.record((0, 1), 100, [_key(1)], [10])
    with pytest.raises(ValueError):
        budget.record((0, 1), 100, [_key(2)], [10])
    with pytest.raises(ValueError):
        budget.record((0, 2), 100, [_key(2)], [10, 20])
    assert budget.bytes() == 10


def test_budget_accepts_any_int_task_id(budget: StoreBudget) -> None:
    budget.record((0, 2**70), 100, [_key(1)], [10])
    budget.finish((0, 2**70))
    assert budget.bytes() == 0


def test_budget_clear_forgets_every_store(budget: StoreBudget) -> None:
    budget.record((0, 1), 100, [_key(1)], [10])
    budget.clear()
    assert budget.bytes() == 0
    budget.finish((0, 1))
    budget.record((0, 1), 100, [_key(1)], [5])
    assert budget.bytes() == 5


def test_queue_ids_are_unique_across_threads(queue: PrefetchQueue) -> None:
    with ThreadPoolExecutor(8) as pool:
        ids = list(pool.map(lambda _: queue.next_id(), range(1000)))
    assert sorted(ids) == list(range(1000))


def test_queue_keeps_submissions_from_concurrent_threads(
    queue: PrefetchQueue,
) -> None:
    def submit(request_id: int) -> None:
        queue.submit(request_id, _spec("spec"), False)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(submit, range(1000)))
    queue.drain_submissions()
    assert queue.sizes() == (0, 1000, 0)


def test_queue_admits_high_priority_first_in_arrival_order(
    queue: PrefetchQueue,
) -> None:
    for request_id, high in enumerate([False, True, False, True]):
        queue.submit(request_id, _spec(f"spec{request_id}"), high)
    assert queue.peek() is None
    assert queue.sizes() == (4, 0, 0)

    queue.drain_submissions()
    assert queue.sizes() == (0, 2, 2)
    order = []
    while (head := queue.peek()) is not None:
        assert queue.pop() == head
        order.append(head)
    assert order == [(1, "spec1"), (3, "spec3"), (0, "spec0"), (2, "spec2")]
    assert queue.pop() is None


def test_queue_new_high_request_overtakes_a_waiting_normal_one(
    queue: PrefetchQueue,
) -> None:
    queue.submit(0, _spec("normal"), False)
    queue.drain_submissions()
    queue.submit(1, _spec("high"), True)
    queue.drain_submissions()
    assert queue.peek() == (1, "high")


def test_store_loop_runs_every_step_and_completes_only_when_signaled(
    store_loop: StoreLoop,
) -> None:
    with (
        create_event_notifier() as writes,
        create_event_notifier() as control,
        create_event_notifier() as done,
    ):
        store_loop.watch_writes(writes.fileno())
        store_loop.watch_control(control.fileno())
        store_loop.watch_completions(done.fileno(), 3)
        every_round = [
            StoreStep.CONTROL,
            StoreStep.WRITES,
            StoreStep.SUBMIT,
            StoreStep.DETACH,
            StoreStep.RETRY,
        ]
        assert store_loop.poll(0) == (every_round, set(), set())

        writes.notify()
        done.notify()
        done.notify()
        steps, completed, loaded = store_loop.poll(1000)
        assert steps == every_round[:2] + [StoreStep.COMPLETE] + every_round[2:]
        assert (completed, loaded) == ({3}, set())
        assert store_loop.poll(0)[1] == set()


def test_prefetch_loop_schedules_by_notifier(prefetch_loop: PrefetchLoop) -> None:
    with (
        create_event_notifier() as submissions,
        create_event_notifier() as control,
        create_event_notifier() as lookup,
        create_event_notifier() as load,
    ):
        prefetch_loop.watch_submissions(submissions.fileno())
        prefetch_loop.watch_control(control.fileno())
        prefetch_loop.watch_lookups(lookup.fileno(), 1)
        prefetch_loop.watch_loads(load.fileno(), 2)
        idle = [PrefetchStep.CONTROL, PrefetchStep.ADMIT, PrefetchStep.DETACH]
        assert prefetch_loop.poll(0) == (idle, set(), set())

        submissions.notify()
        assert prefetch_loop.poll(1000)[0] == [
            PrefetchStep.CONTROL,
            PrefetchStep.SUBMISSIONS,
            PrefetchStep.ADMIT,
            PrefetchStep.DETACH,
        ]

        lookup.notify()
        load.notify()
        steps, lookups, loads = prefetch_loop.poll(1000)
        assert steps == [
            PrefetchStep.CONTROL,
            PrefetchStep.ADVANCE,
            PrefetchStep.ADMIT,
            PrefetchStep.DETACH,
        ]
        assert (lookups, loads) == ({1}, {2})

        prefetch_loop.unwatch(load.fileno())
        load.notify()
        assert prefetch_loop.poll(0) == (idle, set(), set())
        with pytest.raises(KeyError):
            prefetch_loop.unwatch(load.fileno())


@pytest.mark.parametrize(
    ("in_lookup", "lookups_done", "loads_done", "expected"),
    [
        (True, False, False, None),
        (True, True, False, PrefetchTransition.PLAN),
        (True, True, True, PrefetchTransition.PLAN),
        (False, True, False, None),
        (False, True, True, PrefetchTransition.FINISH),
    ],
)
def test_prefetch_transitions(
    prefetch_loop: PrefetchLoop,
    in_lookup: bool,
    lookups_done: bool,
    loads_done: bool,
    expected: PrefetchTransition | None,
) -> None:
    assert (
        prefetch_loop.next_transition(
            in_lookup=in_lookup, lookups_done=lookups_done, loads_done=loads_done
        )
        == expected
    )


def test_loop_consumes_a_pipe_notifier(store_loop: StoreLoop) -> None:
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    try:
        store_loop.watch_completions(read_fd, 0)
        os.write(write_fd, b"\x01" * 3)
        assert store_loop.poll(1000)[1] == {0}
        assert store_loop.poll(0)[1] == set()
    finally:
        os.close(read_fd)
        os.close(write_fd)
