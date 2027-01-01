# SPDX-License-Identifier: Apache-2.0
"""Cold-store and warm-retrieve baseline case."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Literal
import itertools
import threading
import time

# First Party
from lmcache.cli.commands.bench.server_bench.cases.base import BenchCase, BenchResult
from lmcache.cli.commands.bench.server_bench.client import (
    LookupResult,
    RequestContext,
    ServerBenchClient,
    TransferResult,
)

# A STORE reply can arrive before the stored objects are visible to lookups
# (lmcache_driven mode commits them with a later stream callback). A warm
# LOOKUP that fully misses, or hits only a prefix, right after a successful cold
# STORE is retried for at most this long before it is accepted as a real one.
_VISIBILITY_RETRY_INTERVAL_S = 0.01
_VISIBILITY_RETRY_BUDGET_S = 0.5


def _lookup_succeeded(outcome: _RequestOutcome | None) -> bool:
    return outcome is not None and outcome.lookup.succeeded


def _transfer_succeeded(transfer: TransferResult | None) -> bool:
    return (
        transfer is not None
        and bool(transfer.attempted_worker_ranks)
        and transfer.succeeded
    )


def _not_yet_visible(lookup: LookupResult) -> bool:
    """Whether a warm LOOKUP may still be racing the cold STORE: nothing found,
    or only a prefix found."""
    return lookup.is_full_miss or lookup.is_partial_hit


def _stored_new_chunks(outcome: _RequestOutcome | None) -> bool:
    """Return whether a cold request stored chunks the warm one must find."""
    return (
        outcome is not None
        and outcome.store is not None
        and _transfer_succeeded(outcome.store)
    )


@dataclass(frozen=True)
class _RequestOutcome:
    """Outcome of one cold or warm request."""

    lookup: LookupResult
    checksums: dict[int, list[str]] | None = None
    retrieve: TransferResult | None = None
    store: TransferResult | None = None
    server_checksum_match: bool | None = None


@dataclass(frozen=True)
class BaselineBenchCase(BenchCase):
    """Run the existing cold-store and warm-retrieve baseline."""

    sequence_count: int | None
    interval_seconds: float
    num_tokens: int = field(default=512, kw_only=True)
    sequence_id_offset: int = 0
    sequence_id_stride: int = 1
    stop: threading.Event | None = field(default=None, compare=False)
    name: str = "baseline"

    def __post_init__(self) -> None:
        if self.sequence_count is not None and self.sequence_count < 0:
            raise ValueError(
                f"sequence_count must be non-negative, got {self.sequence_count}"
            )
        if self.interval_seconds < 0:
            raise ValueError(
                f"interval_seconds must be non-negative, got {self.interval_seconds}"
            )
        if self.sequence_id_stride < 1:
            raise ValueError(
                f"sequence_id_stride must be positive, got {self.sequence_id_stride}"
            )

    def run(
        self,
        client: ServerBenchClient,
        log: Callable[[str], None],
    ) -> BenchResult:
        """Run the configured baseline sequence range.

        Args:
            client: Started server-bench client.
            log: Progress logger.

        Returns:
            Structured checks and operation latencies. An interrupted or
            stopped run contains results from completed sequences.
        """
        result = BenchResult(case_name=self.name)
        try:
            for sequence_id in self._sequence_ids():
                if self.stop is not None and self.stop.is_set():
                    result.interrupted = True
                    break
                self._run_sequence(client, sequence_id, result, log)
        except KeyboardInterrupt:
            result.interrupted = True
        return result

    def _sequence_ids(self) -> Iterator[int]:
        stride = self.sequence_id_stride
        if self.sequence_count is None:
            return itertools.count(self.sequence_id_offset, stride)
        return iter(
            range(
                self.sequence_id_offset,
                self.sequence_id_offset + self.sequence_count * stride,
                stride,
            )
        )

    def _run_sequence(
        self,
        client: ServerBenchClient,
        sequence_id: int,
        result: BenchResult,
        log: Callable[[str], None],
    ) -> None:
        log("=== Request seq=%d ===" % sequence_id)

        cold_outcome = self._execute_request(client, sequence_id, "cold")
        self._record_request_latencies(result, "cold", cold_outcome)

        time.sleep(self.interval_seconds)

        warm_outcome = self._execute_request(
            client,
            sequence_id,
            "warm",
            expect_visible=_stored_new_chunks(cold_outcome),
            log=log,
        )
        self._record_request_latencies(result, "warm", warm_outcome)

        result.completed_runs += 1
        result.record_checks(self._evaluate_sequence(cold_outcome, warm_outcome))
        self._record_checksum_result(
            result,
            sequence_id,
            cold_outcome,
            warm_outcome,
            log,
        )

        log("")
        time.sleep(self.interval_seconds)

    @staticmethod
    def _evaluate_sequence(
        cold: _RequestOutcome | None,
        warm: _RequestOutcome | None,
    ) -> dict[str, bool]:
        return {
            "cold_lookup_succeeded": _lookup_succeeded(cold),
            "cold_full_miss": bool(cold and cold.lookup.is_full_miss),
            "cold_store_succeeded": _transfer_succeeded(cold.store if cold else None),
            "warm_lookup_succeeded": _lookup_succeeded(warm),
            "warm_full_hit": bool(warm and warm.lookup.is_full_hit),
            "warm_retrieve_succeeded": _transfer_succeeded(
                warm.retrieve if warm else None
            ),
        }

    @staticmethod
    def _record_request_latencies(
        result: BenchResult,
        request_kind: Literal["cold", "warm"],
        outcome: _RequestOutcome | None,
    ) -> None:
        if outcome is None or not outcome.lookup.succeeded:
            return
        result.record_latency(f"{request_kind}.lookup", outcome.lookup.latency_ms)
        if outcome.store is not None:
            result.record_latency(f"{request_kind}.store", outcome.store.latency_ms)
        if outcome.retrieve is not None:
            result.record_latency(
                f"{request_kind}.retrieve",
                outcome.retrieve.latency_ms,
            )

    @staticmethod
    def _record_checksum_result(
        result: BenchResult,
        sequence_id: int,
        cold_outcome: _RequestOutcome | None,
        warm_outcome: _RequestOutcome | None,
        log: Callable[[str], None],
    ) -> None:
        for kind, outcome in (("cold", cold_outcome), ("warm", warm_outcome)):
            if outcome is not None and outcome.server_checksum_match is not None:
                result.record_check(
                    f"{kind}.server_checksum_match", outcome.server_checksum_match
                )
        cold_checksums = cold_outcome.checksums if cold_outcome else None
        warm_checksums = warm_outcome.checksums if warm_outcome else None
        if not cold_checksums or not warm_checksums:
            result.record_check("checksum_available", False)
            return

        result.record_check("checksum_available", True)
        # The cold pass hashed only the chunks it stored, so leave out the ones
        # that were already cached.
        first_chunk = cold_outcome.lookup.hit_chunks if cold_outcome else 0
        warm_checksums = {
            rank: digests[first_chunk:] for rank, digests in warm_checksums.items()
        }
        matched = cold_checksums == warm_checksums
        result.record_check("checksum_match", matched)
        if matched:
            log("  [seq %d] CHECKSUM MATCH OK" % sequence_id)
            return

        log("  [seq %d] CHECKSUM MISMATCH!" % sequence_id)
        for rank, reference in cold_checksums.items():
            for index, (cold_checksum, warm_checksum) in enumerate(
                zip(reference, warm_checksums[rank], strict=False),
                start=first_chunk,
            ):
                log(
                    "    rank %d chunk %d: cold=%s warm=%s %s"
                    % (
                        rank,
                        index,
                        cold_checksum[:12],
                        warm_checksum[:12],
                        "OK" if cold_checksum == warm_checksum else "FAIL",
                    )
                )

    def _execute_request(
        self,
        client: ServerBenchClient,
        sequence_id: int,
        request_kind: Literal["cold", "warm"],
        expect_visible: bool = False,
        log: Callable[[str], None] | None = None,
    ) -> _RequestOutcome | None:
        # First Party
        from lmcache.cli.commands.bench.server_bench.helpers import _build_token_ids

        request = client.create_request(
            sequence_id,
            request_id="req-%d-%s" % (sequence_id, request_kind),
            request_kind=request_kind,
            token_ids=_build_token_ids(sequence_id, self.num_tokens),
        )
        if request is None:
            return None

        try:
            lookup = client.lookup(request)
            if expect_visible:
                lookup = self._retry_until_visible(client, request, lookup, log)
            if not lookup.succeeded:
                return _RequestOutcome(lookup=lookup)

            hit_tokens = lookup.hit_chunks * request.chunk_size
            miss_tokens = request.num_full_tokens - hit_tokens

            checksums: dict[int, list[str]] | None = None
            server_checksum_match: bool | None = None
            if request_kind == "cold" and miss_tokens > 0:
                client.fill_deterministic_kv(request)
                checksums = client.compute_checksums(
                    request,
                    start_token=hit_tokens,
                    token_count=miss_tokens,
                    operation="store",
                )
                server_checksum_match = client.verify_server_checksums(
                    request, hit_tokens, miss_tokens, operation="store"
                )
            if request_kind == "warm" and hit_tokens > 0:
                client.zero_destination(
                    request,
                    start_token=0,
                    token_count=hit_tokens,
                )

            retrieve = client.retrieve(
                request,
                start_token=0,
                token_count=hit_tokens,
            )
            store = client.store(
                request,
                start_token=hit_tokens,
                token_count=miss_tokens,
            )

            if request_kind == "warm" and hit_tokens > 0:
                checksums = client.compute_checksums(
                    request,
                    start_token=0,
                    token_count=hit_tokens,
                    operation="retrieve",
                )
                server_checksum_match = client.verify_server_checksums(
                    request, 0, hit_tokens, operation="retrieve"
                )

            return _RequestOutcome(
                lookup=lookup,
                checksums=checksums,
                retrieve=retrieve,
                store=store,
                server_checksum_match=server_checksum_match,
            )
        finally:
            client.release_request(request)

    @staticmethod
    def _retry_until_visible(
        client: ServerBenchClient,
        request: RequestContext,
        lookup: LookupResult,
        log: Callable[[str], None] | None,
    ) -> LookupResult:
        """Re-run a warm LOOKUP that missed, or only partly hit, a just-completed STORE.

        The STORE reply does not mean the objects are readable yet: the warm
        LOOKUP can miss everything, or see just a cached prefix while the newly
        stored chunks are still write-locked. The retry is bounded, so a store
        the server really dropped still shows as a miss or a partial hit.
        """
        deadline = time.monotonic() + _VISIBILITY_RETRY_BUDGET_S
        retries = 0
        while _not_yet_visible(lookup) and time.monotonic() < deadline:
            time.sleep(_VISIBILITY_RETRY_INTERVAL_S)
            # The sleep may cross the deadline; do not start a LOOKUP after it.
            if time.monotonic() >= deadline:
                break
            lookup = client.lookup(request)
            retries += 1
        if retries and log is not None:
            if not lookup.succeeded:
                log(
                    "  [seq %d/warm] LOOKUP retried %d time(s); the last retry "
                    "failed: %s" % (request.sequence_id, retries, lookup.error)
                )
            elif lookup.is_full_miss:
                log(
                    "  [seq %d/warm] LOOKUP retried %d time(s); cold STORE "
                    "still not visible after retry budget"
                    % (request.sequence_id, retries)
                )
            elif lookup.is_partial_hit:
                log(
                    "  [seq %d/warm] LOOKUP retried %d time(s); cold STORE "
                    "still not fully visible after retry budget (%d of %d chunks)"
                    % (
                        request.sequence_id,
                        retries,
                        lookup.hit_chunks,
                        lookup.total_chunks,
                    )
                )
            else:
                log(
                    "  [seq %d/warm] LOOKUP retried %d time(s) until the cold "
                    "STORE was visible" % (request.sequence_id, retries)
                )
        return lookup
