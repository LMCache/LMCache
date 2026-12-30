# SPDX-License-Identifier: Apache-2.0
"""
Sharded RDMA worker pool that partitions the L1 arena across EFA cards.

``ValkeyShardedRdmaPool`` divides the L1 arena into K equal shards (one per
EFA card) and builds a ``ValkeyRdmaWorkerPool`` sub-pool for each.  Each
sub-pool registers only its card's shard, so the per-card registration
budget is ``workers_per_card × shard_size`` instead of
``workers_per_card × l1_size``.  SET and GET are routed to the sub-pool
whose shard covers the buffer's address.  EXISTS and DEL are non-RDMA and
round-robin across sub-pools.

When the arena is too large for the available cards (each card's
``max_mr_size`` is smaller than ``l1_size / num_cards``), the shard size is
clamped to ``max_mr_size`` and objects in the unregistered tail fall back to
a ``ValkeyBlobTcpWorkerPool`` that sends the same module objects over the
RESP stream — slower, but nothing is lost.

The auto-sizing algorithm maximizes RDMA coverage and concurrency::

    shard_size     = min(l1_size // num_cards, max_mr_size)
    workers/card   = max_mr_size // shard_size
    rdma_coverage  = num_cards × shard_size
    fallback_zone  = l1_size − rdma_coverage   (served by blob-tcp)
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Sequence
from concurrent.futures import Future
from typing import Any, Optional
import ctypes

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.l2_adapters.valkey.blob_tcp_worker_pool import (
    ValkeyBlobTcpWorkerPool,
)
from lmcache.v1.distributed.l2_adapters.valkey.rdma_worker_pool import (
    ValkeyRdmaWorkerPool,
)

logger = init_logger(__name__)

#: Sentinel returned by :meth:`_resolve_shard` for addresses in the
#: unregistered fallback zone.
_FALLBACK: int = -1

#: Default ``max_mr_size`` assumed when the caller does not supply one
#: (the actual value comes from the fabric at runtime; this is a safe
#: underestimate for g6.8xlarge — the smallest EFA instance).
DEFAULT_MAX_MR_SIZE_BYTES: int = 96 * (1 << 30)


def compute_layout(
    l1_size: int,
    num_cards: int,
    max_mr_size: int = DEFAULT_MAX_MR_SIZE_BYTES,
    align_bytes: int = 4096,
) -> tuple[int, int, int, int]:
    """Compute the optimal shard layout for the given hardware.

    Args:
        l1_size: Total L1 arena size in bytes.
        num_cards: Number of EFA cards (fabric domains).
        max_mr_size: Per-card registration budget in bytes.
        align_bytes: Alignment boundary (must match the L1 allocator's
            ``align_bytes`` so shard boundaries agree with segment
            boundaries).

    Returns:
        ``(shard_size, workers_per_card, rdma_coverage, fallback_bytes)``
        where ``rdma_coverage + fallback_bytes == l1_size`` (modulo
        alignment rounding).
    """
    if num_cards <= 0:
        raise ValueError(f"num_cards must be > 0, got {num_cards}")
    if l1_size <= 0:
        raise ValueError(f"l1_size must be > 0, got {l1_size}")
    if max_mr_size <= 0:
        raise ValueError(f"max_mr_size must be > 0, got {max_mr_size}")

    ideal_shard = l1_size // num_cards

    if ideal_shard <= max_mr_size:
        # Happy path: each card's shard fits.  Pack as many workers as the
        # budget allows.  Once shared registration per card is supported,
        # workers share one registration and this budget division
        # becomes unnecessary — workers_per_card can be set independently.
        shard_size = ideal_shard
        workers_per_card = max(1, max_mr_size // shard_size)
    else:
        # Constrained: even one registration of the ideal shard exceeds the
        # card's budget.  Max out at the budget with one worker.
        shard_size = max_mr_size
        workers_per_card = 1

    # Round down to the allocator's alignment so the pool's shard
    # boundaries match the allocator's segment boundaries exactly.
    shard_size = (shard_size // align_bytes) * align_bytes

    rdma_coverage = num_cards * shard_size
    fallback_bytes = l1_size - rdma_coverage
    return shard_size, workers_per_card, rdma_coverage, fallback_bytes


class ValkeyShardedRdmaPool:
    """Sharded RDMA pool: K per-card ``ValkeyRdmaWorkerPool`` sub-pools.

    Each sub-pool registers only its card's shard of the L1 arena.
    SET/GET are routed by buffer address; EXISTS/DEL round-robin.
    When the arena exceeds the aggregate registration budget, a
    ``ValkeyBlobTcpWorkerPool`` serves the unregistered tail.
    """

    def __init__(
        self,
        *,
        l1_base: int,
        l1_size: int,
        rdma_provider: str,
        rdma_interfaces: Sequence[str],
        max_mr_size: int = DEFAULT_MAX_MR_SIZE_BYTES,
        align_bytes: int = 4096,
        num_workers_override: Optional[int] = None,
        **pool_kwargs: Any,
    ) -> None:
        """Build the sharded pool with auto-sized layout.

        Args:
            l1_base: Virtual address where the L1 arena starts.
            l1_size: Size of the L1 arena in bytes.
            rdma_provider: Fabric provider name (``"efa-direct"`` or
                ``"tcp"``).
            rdma_interfaces: One fabric domain name per EFA card.
            max_mr_size: Per-card registration budget in bytes.  Pass the
                device's ``max_mr_size`` from ``fi_info``; defaults to a
                safe underestimate.
            align_bytes: Allocation alignment within the L1 arena (must
                match the allocator's ``align_bytes`` so shard boundaries
                agree with segment boundaries).
            num_workers_override: If set, cap ``workers_per_card`` to
                ``num_workers_override // num_cards`` instead of the
                budget-derived maximum.  Useful for benchmarking the
                concurrency knee.
            **pool_kwargs: Forwarded to each sub-pool's
                ``ValkeyRdmaWorkerPool`` (and to the fallback
                ``ValkeyBlobTcpWorkerPool``): ``addresses``,
                ``username``, ``password``, ``request_timeout``,
                ``connection_timeout``, ``tls_enable``, ``cluster_mode``,
                ``database_id``, ``ttl_seconds``.

        Raises:
            ValueError: If inputs are invalid.
            RuntimeError: If RDMA is unavailable, a sub-pool's
                registration fails, or the blob-tcp fallback cannot reach
                the module.
        """
        num_cards = len(rdma_interfaces)
        shard_size, auto_workers, rdma_coverage, fallback_bytes = compute_layout(
            l1_size, num_cards, max_mr_size, align_bytes=align_bytes
        )

        if num_workers_override is not None:
            # Today each worker independently registers the shard, so
            # workers_per_card × shard_size must fit in max_mr_size.
            # Once valkey-glide shared registration is supported,
            # all workers on a card share one registration and workers_per_card
            # no longer needs to be derived.
            workers_per_card = max(1, num_workers_override // num_cards)
            # Verify the override fits in the budget.
            if workers_per_card * shard_size > max_mr_size:
                workers_per_card = max(1, max_mr_size // shard_size)
                logger.warning(
                    "num_workers_override=%d exceeds the registration budget; "
                    "clamping to %d workers/card",
                    num_workers_override,
                    workers_per_card,
                )
        else:
            workers_per_card = auto_workers

        self._l1_base: int = l1_base
        self._l1_size: int = l1_size
        self._shard_size: int = shard_size
        self._num_cards: int = num_cards
        self._workers_per_card: int = workers_per_card
        self._rdma_coverage: int = rdma_coverage
        self._fallback_bytes: int = fallback_bytes
        self._rr_counter: int = 0

        # Per-path operation counters (approximate — no lock; the GIL
        # serializes int increments in CPython and a small race on a
        # status snapshot is acceptable).
        self._rdma_sets: list[int] = [0] * num_cards
        self._rdma_gets: list[int] = [0] * num_cards
        self._rdma_set_bytes: list[int] = [0] * num_cards
        self._rdma_get_bytes: list[int] = [0] * num_cards
        self._fallback_sets: int = 0
        self._fallback_gets: int = 0
        self._fallback_set_bytes: int = 0
        self._fallback_get_bytes: int = 0

        # Build one RDMA sub-pool per card.  ``pool_kwargs`` must NOT
        # contain ``num_workers`` — we pass ``workers_per_card`` directly.
        sub_pool_kwargs = {k: v for k, v in pool_kwargs.items() if k != "num_workers"}

        self._shards: list[ValkeyRdmaWorkerPool] = []
        self._fallback: Optional[ValkeyBlobTcpWorkerPool] = None
        try:
            for card_id in range(num_cards):
                shard_base = l1_base + card_id * shard_size
                pool = ValkeyRdmaWorkerPool(
                    l1_base=shard_base,
                    l1_size=shard_size,
                    rdma_provider=rdma_provider,
                    rdma_interface=rdma_interfaces[card_id],
                    num_workers=workers_per_card,
                    **sub_pool_kwargs,
                )
                self._shards.append(pool)

            # Fallback pool for the unregistered tail (if any).
            if fallback_bytes > 0:
                fallback_workers = max(1, workers_per_card)
                self._fallback = ValkeyBlobTcpWorkerPool(
                    num_workers=fallback_workers,
                    **sub_pool_kwargs,
                )
        except Exception:
            # Clean up any sub-pools that were successfully created
            # before the failure.
            self.close()
            raise

        logger.info(
            "ValkeyShardedRdmaPool: %d cards × %d GiB shards × %d workers "
            "= %d GiB RDMA coverage (%.0f%%)%s",
            num_cards,
            shard_size >> 30,
            workers_per_card,
            rdma_coverage >> 30,
            rdma_coverage / l1_size * 100,
            f", {fallback_bytes >> 30} GiB blob-tcp fallback"
            if fallback_bytes > 0
            else "",
        )
        if fallback_bytes > 0 and fallback_bytes / l1_size > 0.25:
            logger.warning(
                "ValkeyShardedRdmaPool: %.0f%% of L1 (%d GiB) falls back to "
                "blob-tcp. If your EFA cards support more than %d GiB, set "
                "max_mr_size_gb in the adapter config to increase RDMA "
                "coverage.",
                fallback_bytes / l1_size * 100,
                fallback_bytes >> 30,
                max_mr_size >> 30,
            )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def num_workers(self) -> int:
        """Total worker count across all sub-pools (including fallback)."""
        total = sum(s.num_workers for s in self._shards)
        if self._fallback is not None:
            total += self._fallback.num_workers
        return total

    @property
    def has_buffer_get(self) -> bool:
        """Whether the glide client supports buffer GET."""
        return self._shards[0].has_buffer_get

    @property
    def shard_size(self) -> int:
        """Bytes per card shard."""
        return self._shard_size

    @property
    def num_cards(self) -> int:
        """Number of EFA cards (fabric domains)."""
        return self._num_cards

    @property
    def rdma_coverage(self) -> int:
        """Total bytes of L1 covered by RDMA registrations."""
        return self._rdma_coverage

    @property
    def fallback_bytes(self) -> int:
        """Bytes of L1 served by the blob-tcp fallback (0 when fully covered)."""
        return self._fallback_bytes

    # ------------------------------------------------------------------
    # Shard routing
    # ------------------------------------------------------------------

    def _resolve_shard(self, buf: Any) -> int:
        """O(1) shard lookup from a buffer's virtual address.

        Args:
            buf: A writable buffer (``memoryview``, ``bytearray``, or
                anything supporting the buffer protocol).

        Returns:
            The shard index ``[0, num_cards)``, or :data:`_FALLBACK` if the
            buffer is in the unregistered tail.

        Raises:
            ValueError: If the buffer is entirely outside the L1 arena.
        """
        view = buf if isinstance(buf, memoryview) else memoryview(buf)
        if view.format != "B":
            view = view.cast("B")
        address = ctypes.addressof(ctypes.c_char.from_buffer(view))
        offset = address - self._l1_base
        if offset < 0 or offset + view.nbytes > self._l1_size:
            raise ValueError(
                f"buffer at {address:#x} ({view.nbytes} bytes) is outside the "
                f"L1 arena [{self._l1_base:#x}, "
                f"{self._l1_base + self._l1_size:#x})"
            )
        shard_id = offset // self._shard_size
        if shard_id >= self._num_cards:
            return _FALLBACK
        return shard_id

    def _any_shard(self) -> ValkeyRdmaWorkerPool:
        """Round-robin shard selection for non-RDMA operations."""
        idx = self._rr_counter % self._num_cards
        self._rr_counter += 1
        return self._shards[idx]

    # ------------------------------------------------------------------
    # Submit API (mirrors ValkeyWorkerPool)
    # ------------------------------------------------------------------

    def submit_set(self, key_str: str, data: Any) -> Future:
        """Route a SET to the shard that covers ``data``, or fallback."""
        shard = self._resolve_shard(data)
        view = data if isinstance(data, memoryview) else memoryview(data)
        nbytes = view.nbytes
        if shard == _FALLBACK:
            if self._fallback is None:
                raise ValueError(
                    "buffer is in the unregistered tail but no blob-tcp "
                    "fallback pool is configured"
                )
            self._fallback_sets += 1
            self._fallback_set_bytes += nbytes
            return self._fallback.submit_set(key_str, data)
        self._rdma_sets[shard] += 1
        self._rdma_set_bytes[shard] += nbytes
        return self._shards[shard].submit_set(key_str, data)

    def submit_get_into(self, key_str: str, buf: Any) -> Future:
        """Route a GET to the shard that covers ``buf``, or fallback."""
        shard = self._resolve_shard(buf)
        view = buf if isinstance(buf, memoryview) else memoryview(buf)
        nbytes = view.nbytes
        if shard == _FALLBACK:
            if self._fallback is None:
                raise ValueError(
                    "buffer is in the unregistered tail but no blob-tcp "
                    "fallback pool is configured"
                )
            self._fallback_gets += 1
            self._fallback_get_bytes += nbytes
            return self._fallback.submit_get_into(key_str, buf)
        self._rdma_gets[shard] += 1
        self._rdma_get_bytes[shard] += nbytes
        return self._shards[shard].submit_get_into(key_str, buf)

    def submit_exists(self, key_str: str) -> Future:
        """Round-robin EXISTS to any sub-pool (non-RDMA command)."""
        return self._any_shard().submit_exists(key_str)

    def submit_delete(self, key_str: str) -> Future:
        """Round-robin DEL to any sub-pool (non-RDMA command)."""
        return self._any_shard().submit_delete(key_str)

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    def node_memory_usage(self) -> dict[str, dict[str, int]]:
        """Delegate to the first sub-pool (all share the same nodes)."""
        return self._shards[0].node_memory_usage()

    def transport_stats(self) -> dict[str, Any]:
        """Return a point-in-time snapshot of per-path operation counters.

        The snapshot is approximate (counters are plain ints with no
        lock), but accurate enough for monitoring and diagnostics.

        Returns:
            A JSON-serializable dict with RDMA vs fallback totals and
            per-card breakdowns (counts and bytes).
        """
        rdma_total_sets = sum(self._rdma_sets)
        rdma_total_gets = sum(self._rdma_gets)
        rdma_total_set_bytes = sum(self._rdma_set_bytes)
        rdma_total_get_bytes = sum(self._rdma_get_bytes)
        return {
            "rdma_sets": rdma_total_sets,
            "rdma_gets": rdma_total_gets,
            "rdma_set_bytes": rdma_total_set_bytes,
            "rdma_get_bytes": rdma_total_get_bytes,
            "fallback_sets": self._fallback_sets,
            "fallback_gets": self._fallback_gets,
            "fallback_set_bytes": self._fallback_set_bytes,
            "fallback_get_bytes": self._fallback_get_bytes,
            "per_card_sets": list(self._rdma_sets),
            "per_card_gets": list(self._rdma_gets),
            "per_card_set_bytes": list(self._rdma_set_bytes),
            "per_card_get_bytes": list(self._rdma_get_bytes),
        }

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close every sub-pool and the fallback pool.

        All pools are closed even if some raise; the first exception is
        re-raised after all pools have been attempted.
        """
        first_exc: Optional[Exception] = None
        for shard in self._shards:
            try:
                shard.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error closing shard: %s", exc)
                if first_exc is None:
                    first_exc = exc
        if self._fallback is not None:
            try:
                self._fallback.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error closing fallback pool: %s", exc)
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc
