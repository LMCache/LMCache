# SPDX-License-Identifier: Apache-2.0
"""Single flight for loads of the same KV into one engine.

vLLM publishes the blocks of an asynchronous KV load to its prefix cache only
when the whole load has landed. Until then every other request with the same
prefix sees a local miss, asks LMCache, and loads its own copy into its own
GPU blocks: N requests branching from one context move that context to the
GPU N times and hold it N times in GPU memory.

``InflightLoads`` records the loads that have started on this engine. A request
whose prefix is being loaded by another request is told to wait; once the load
lands, vLLM's own prefix cache serves the shared part and the request looks up
and loads only what is left.

Prefixes are compared through vLLM's chained block hashes: equal hashes at
index ``i`` imply equal prompts through block ``i``, cache salt and LoRA
included. See ``docs/design/integration/vllm/mp_single_flight.md``.
"""

# Standard
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import time

# One LMCache chunk at the default chunk size. Waiting costs the follower at
# least one scheduler pass, which a shorter load does not repay.
MIN_LOAD_TOKENS = 256
# A request waits only when it shares at least this fraction of the load. A
# request that shares a short head with a long load would wait for bytes it
# does not need.
MIN_SHARED_FRACTION = 0.5
# Longest time one request waits for other requests' loads. Loads take
# milliseconds from DRAM and seconds from a slow L2; a load that takes longer
# has stalled, and its followers load for themselves.
WAIT_TIMEOUT_S = 10.0


@dataclass
class _Load:
    block_hashes: Sequence[bytes]
    start: int
    end: int
    landed: bool = False


def common_blocks(a: Sequence[bytes], b: Sequence[bytes]) -> int:
    """Count the leading block hashes two prompts share.

    Block hashes are chained, so equality at one index implies equality at
    every lower index and the boundary is found by binary search.

    Args:
        a: Block hashes of one prompt.
        b: Block hashes of the other prompt.

    Returns:
        The number of leading hashes ``a`` and ``b`` share.
    """
    hi = min(len(a), len(b))
    if hi <= 0 or a[0] != b[0]:
        return 0
    if a[hi - 1] == b[hi - 1]:
        return hi
    lo = 1  # a[lo - 1] == b[lo - 1] holds
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if a[mid - 1] == b[mid - 1]:
            lo = mid
        else:
            hi = mid
    return lo


class InflightLoads:
    """KV loads that have started on this engine and are not yet usable.

    Not thread-safe: every method is called on vLLM's scheduler thread.
    """

    def __init__(
        self,
        block_tokens: int,
        min_tokens: int = MIN_LOAD_TOKENS,
        min_share: float = MIN_SHARED_FRACTION,
        timeout_s: float = WAIT_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create an empty record.

        Args:
            block_tokens: Tokens covered by one vLLM block hash.
            min_tokens: Loads shorter than this are not recorded, and a
                request does not wait to gain fewer tokens than this.
            min_share: A request waits only if what it gains is at least
                this fraction of the other request's load.
            timeout_s: Longest time one request waits.
            clock: Monotonic clock in seconds.

        Raises:
            ValueError: If ``block_tokens`` is not positive.
        """
        if block_tokens <= 0:
            raise ValueError("block_tokens must be positive")
        self._block_tokens = block_tokens
        self._min_tokens = min_tokens
        self._min_share = min_share
        self._timeout_s = timeout_s
        self._clock = clock
        self._loads: dict[str, _Load] = {}
        # Requests that are waiting, and when each began.
        self._waiting_since: dict[str, float] = {}
        # Requests that waited the full timeout once; they never wait again.
        self._timed_out: set[str] = set()

    def __len__(self) -> int:
        """Return the number of recorded loads."""
        return len(self._loads)

    def started(
        self, request_id: str, block_hashes: Sequence[bytes], start: int, end: int
    ) -> None:
        """Record that a request began loading part of its prompt.

        Args:
            request_id: The loading request.
            block_hashes: The request's block hashes; the record keeps its
                own copy of the ones that cover the load.
            start: First token of the load. The request holds every token
                below it in local blocks.
            end: Token after the last one loaded.
        """
        if end - start < self._min_tokens:
            return
        blocks_covered = -(-end // self._block_tokens)
        # A copy: vLLM may rewrite the hash list of a live request.
        self._loads[request_id] = _Load(
            tuple(block_hashes[:blocks_covered]), start, end
        )

    def landed(self, request_id: str) -> None:
        """Mark a load as complete on the GPU.

        vLLM publishes the blocks when its next scheduling pass reaches the
        loading request. The record stays until ``sweep()`` so that a request
        examined before the loader in that pass does not start a second load.

        Args:
            request_id: The loading request.
        """
        load = self._loads.get(request_id)
        if load is not None:
            load.landed = True

    def forget(self, request_id: str) -> None:
        """Drop everything recorded about a request.

        Called when the request's load failed or the request went away; its
        blocks will not be published, so nobody waits for them any longer.

        Args:
            request_id: The request to forget.
        """
        self._loads.pop(request_id, None)
        self._waiting_since.pop(request_id, None)
        self._timed_out.discard(request_id)

    def sweep(self) -> None:
        """Forget the loads that have landed.

        Called once after every scheduling pass: that pass published them.
        """
        for request_id in [r for r, load in self._loads.items() if load.landed]:
            del self._loads[request_id]

    def tokens_coming(
        self, request_id: str, block_hashes: Sequence[bytes], have_tokens: int
    ) -> int:
        """Count the tokens a request gains by waiting for a recorded load.

        Args:
            request_id: The request that asks.
            block_hashes: Its block hashes.
            have_tokens: Leading tokens it already has in local blocks.

        Returns:
            Tokens beyond ``have_tokens`` that the best recorded load of
            another request provides, or 0 when no load is worth waiting for.
        """
        best = 0
        for other_id, load in self._loads.items():
            if other_id == request_id:
                continue
            # The loader held [0, start) in local blocks when it started. A
            # request that shares the loaded range but lacks that part would
            # still miss after the load lands.
            if have_tokens < load.start:
                continue
            shared = common_blocks(load.block_hashes, block_hashes)
            gain = min(shared * self._block_tokens, load.end) - have_tokens
            if gain < self._min_tokens:
                continue
            if gain < self._min_share * (load.end - load.start):
                continue
            best = max(best, gain)
        return best

    def should_wait(
        self, request_id: str, block_hashes: Sequence[bytes], have_tokens: int
    ) -> bool:
        """Decide whether a request waits for another request's load.

        Args:
            request_id: The request that asks.
            block_hashes: Its block hashes.
            have_tokens: Leading tokens it already has in local blocks.

        Returns:
            True if the request should be asked again later instead of
            looking up and loading now. A request that has waited for the
            timeout gets False from then on.
        """
        if not self._loads:
            # Nothing is in flight, so no wait is under way either. A request
            # that waits again later starts a new clock.
            self._waiting_since.clear()
            return False
        if request_id in self._timed_out:
            return False
        if self.tokens_coming(request_id, block_hashes, have_tokens) <= 0:
            self._waiting_since.pop(request_id, None)
            return False
        now = self._clock()
        since = self._waiting_since.setdefault(request_id, now)
        if now - since > self._timeout_s:
            del self._waiting_since[request_id]
            self._timed_out.add(request_id)
            return False
        return True
