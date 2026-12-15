# SPDX-License-Identifier: Apache-2.0
"""Tests of the transfer-lane scheduler, which needs no nixl runtime."""

# Standard
import threading
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.transfer_channel.impl.nixl_impl import TransferLanes


def test_transfer_lanes_pick_the_lane_with_fewest_bytes_in_flight() -> None:
    """A transfer goes to the least loaded lane, not the next lane in turn,
    and a finished transfer stops counting."""
    lanes = TransferLanes(2)
    try:
        assert [lanes.post(n, lambda: None)[0] for n in (100, 10, 10)] == [0, 1, 1]
        lanes.finish(0, 100)
        assert lanes.post(5, lambda: None)[0] == 0
    finally:
        lanes.shutdown()


def test_transfer_lanes_post_from_one_thread_per_lane():
    lanes = TransferLanes(2)
    try:
        names = {}
        for nbytes in (1, 1, 1, 1):
            lane, name = lanes.post(nbytes, lambda: threading.current_thread().name)
            names.setdefault(lane, set()).add(name)
        assert len(names) == 2
        assert all(len(v) == 1 for v in names.values())
        assert names[0] != names[1]
    finally:
        lanes.shutdown()


def test_transfer_lanes_do_not_count_a_failed_post():
    lanes = TransferLanes(2)

    def fail():
        raise RuntimeError("post failed")

    try:
        with pytest.raises(RuntimeError, match="post failed"):
            lanes.post(100, fail)
        first, _ = lanes.post(1, lambda: None)
        assert lanes.post(1, lambda: None)[0] != first
    finally:
        lanes.shutdown()


def test_transfer_lanes_reject_posts_after_shutdown():
    lanes = TransferLanes(2)
    lanes.shutdown()
    with pytest.raises(RuntimeError):
        lanes.post(1, lambda: None)
    assert lanes.bytes_in_flight() == [0, 0]


def test_transfer_lanes_post_after_a_lane_went_idle():
    """A lane that has gone to sleep still runs the next post."""
    lanes = TransferLanes(1)
    try:
        lanes.post(1, lambda: None)
        threading.Event().wait(0.05)
        assert lanes.post(1, lambda: 7) == (0, 7)
    finally:
        lanes.shutdown()


def test_transfer_lanes_shutdown_runs_queued_posts_in_order():
    """Posts queued before shutdown run in order; later posts are refused."""
    lanes = TransferLanes(1)
    started, release, refused = threading.Event(), threading.Event(), threading.Event()
    done: list[int] = []
    threads: list[threading.Thread] = []

    def start(target, *args) -> None:
        threads.append(threading.Thread(target=target, args=args))
        threads[-1].start()

    def block() -> None:
        started.set()
        release.wait()

    def probe() -> None:
        try:
            lanes.post(0, lambda: None)
        except RuntimeError:
            refused.set()

    try:
        start(lanes.post, 1, block)
        assert started.wait(5)
        for i in range(3):
            start(lanes.post, 1, lambda i=i: done.append(i))
            deadline = time.monotonic() + 5
            while lanes.bytes_in_flight() != [2 + i]:
                assert time.monotonic() < deadline
                time.sleep(0.001)
        start(lanes.shutdown)
        # Wait until shutdown refuses new posts while the queued ones still
        # wait; a probe that got in before that just runs after them.
        deadline = time.monotonic() + 5
        while not refused.is_set():
            assert time.monotonic() < deadline
            start(probe)
            refused.wait(0.01)
    finally:
        release.set()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()
    assert done == [0, 1, 2]


def test_transfer_lanes_hand_any_exception_to_the_caller():
    """A post that raises outside ``Exception`` still reaches the caller,
    and the lane keeps working."""
    lanes = TransferLanes(1)

    class Stop(BaseException):
        pass

    def fail():
        raise Stop

    try:
        with pytest.raises(Stop):
            lanes.post(1, fail)
        assert lanes.bytes_in_flight() == [0]
        assert lanes.post(1, lambda: 3) == (0, 3)
    finally:
        lanes.shutdown()
