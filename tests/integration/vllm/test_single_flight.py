# SPDX-License-Identifier: Apache-2.0
"""Single flight of KV loads: who waits for whom, and for how long."""

# Standard
import random

# First Party
from lmcache.integration.vllm.single_flight import InflightLoads, common_blocks

BLOCK = 64


def chain(*segments: tuple[int, int]) -> list[bytes]:
    """Chained block hashes of a prompt made of (seed, blocks) segments."""
    out: list[bytes] = []
    prev = b""
    for seed, blocks in segments:
        for i in range(blocks):
            prev = hash((prev, seed, i)).to_bytes(8, "little", signed=True)
            out.append(prev)
    return out


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_common_blocks_matches_linear_scan() -> None:
    rng = random.Random(7)
    for _ in range(300):
        shared = rng.randrange(0, 40)
        a = chain((1, shared), (2, rng.randrange(0, 20)))
        b = chain((1, shared), (3, rng.randrange(0, 20)))
        linear = 0
        for x, y in zip(a, b, strict=False):
            if x != y:
                break
            linear += 1
        assert common_blocks(a, b) == linear


def test_branch_waits_for_the_load_of_its_context_then_stops() -> None:
    loads = InflightLoads(BLOCK)
    context = (1, 512)  # 32,768 tokens
    leader = chain(context, (10, 1))
    follower = chain(context, (11, 1))
    loads.started("leader", leader, 0, 512 * BLOCK)

    assert loads.tokens_coming("follower", follower, 0) == 512 * BLOCK
    assert loads.should_wait("follower", follower, 0)
    # The loader itself never waits on its own record.
    assert not loads.should_wait("leader", leader, 0)

    # Landed: still recorded until the pass that publishes it has ended ...
    loads.landed("leader")
    assert loads.should_wait("follower", follower, 0)
    # ... and a follower that already sees the blocks locally is not held.
    assert not loads.should_wait("follower", follower, 512 * BLOCK)
    loads.sweep()
    assert len(loads) == 0
    assert not loads.should_wait("follower", follower, 0)


def test_record_keeps_its_own_copy_of_the_hashes() -> None:
    loads = InflightLoads(BLOCK)
    leader = chain((1, 128), (2, 1))
    follower = chain((1, 128), (3, 1))
    loads.started("leader", leader, 0, 128 * BLOCK)
    # vLLM truncates the hash list of a request it resets.
    del leader[:]
    assert loads.should_wait("follower", follower, 0)


def test_short_shared_head_is_not_worth_a_long_load() -> None:
    loads = InflightLoads(BLOCK, min_share=0.5)
    head = (1, 64)  # 4,096 tokens shared
    loads.started("leader", chain(head, (2, 448)), 0, 512 * BLOCK)
    sibling = chain(head, (3, 300))
    assert not loads.should_wait("sibling", sibling, 0)
    # With no share threshold the head alone is reason enough.
    eager = InflightLoads(BLOCK, min_share=0.0)
    eager.started("leader", chain(head, (2, 448)), 0, 512 * BLOCK)
    assert eager.should_wait("sibling", sibling, 0)


def test_only_the_part_being_loaded_counts() -> None:
    loads = InflightLoads(BLOCK)
    context = (1, 400)
    # The loader held the first 300 blocks locally and loads blocks 300..400.
    loads.started("leader", chain(context, (2, 1)), 300 * BLOCK, 400 * BLOCK)
    follower = chain(context, (3, 1))
    # A request without the loader's local part would still miss afterwards.
    assert not loads.should_wait("f", follower, 0)
    assert loads.should_wait("f", follower, 300 * BLOCK)
    # Nothing left to gain.
    assert not loads.should_wait("f", follower, 400 * BLOCK)
    # An unrelated prompt never waits.
    assert not loads.should_wait("x", chain((9, 400)), 300 * BLOCK)


def test_wait_is_bounded() -> None:
    clock = Clock()
    loads = InflightLoads(BLOCK, timeout_s=5.0, clock=clock)
    context = (1, 128)
    follower = chain(context, (3, 1))
    loads.started("leader", chain(context, (2, 1)), 0, 128 * BLOCK)

    assert loads.should_wait("f", follower, 0)
    clock.now += 4.0
    assert loads.should_wait("f", follower, 0)
    clock.now += 2.0
    assert not loads.should_wait("f", follower, 0)
    # A request that timed out is not held again, by this or a later load.
    assert not loads.should_wait("f", follower, 0)
    loads.started("leader2", chain(context, (5, 1)), 0, 128 * BLOCK)
    assert not loads.should_wait("f", follower, 0)
    # Another request starts its own clock.
    assert loads.should_wait("g", chain(context, (4, 1)), 0)


def test_wait_clock_restarts_when_there_was_nothing_to_wait_for() -> None:
    clock = Clock()
    loads = InflightLoads(BLOCK, timeout_s=5.0, clock=clock)
    context = (1, 128)
    follower = chain(context, (3, 1))
    loads.started("leader", chain(context, (2, 1)), 0, 128 * BLOCK)
    assert loads.should_wait("f", follower, 0)
    loads.forget("leader")
    assert not loads.should_wait("f", follower, 0)

    clock.now += 60.0
    loads.started("leader2", chain(context, (4, 1)), 0, 128 * BLOCK)
    assert loads.should_wait("f", follower, 0)


def test_forgotten_load_releases_its_waiters() -> None:
    loads = InflightLoads(BLOCK)
    context = (1, 128)
    follower = chain(context, (3, 1))
    loads.started("leader", chain(context, (2, 1)), 0, 128 * BLOCK)
    assert loads.should_wait("f", follower, 0)
    loads.forget("leader")
    assert not loads.should_wait("f", follower, 0)


def test_tiny_loads_are_not_recorded() -> None:
    loads = InflightLoads(BLOCK, min_tokens=256)
    loads.started("leader", chain((1, 10)), 9 * BLOCK, 10 * BLOCK)
    assert len(loads) == 0
