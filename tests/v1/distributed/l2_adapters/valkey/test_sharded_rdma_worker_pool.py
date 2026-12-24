# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for ``ValkeyShardedRdmaPool`` and ``compute_layout``.

``compute_layout`` is a pure function and tested directly.  The pool
tests mock out ``ValkeyRdmaWorkerPool`` and ``ValkeyBlobTcpWorkerPool``
so no glide, libfabric, or Valkey server is needed.
"""

# Future
from __future__ import annotations

# Standard
from concurrent.futures import Future
from typing import Any, Optional
from unittest.mock import MagicMock, patch
import ctypes
import logging

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.valkey.sharded_rdma_worker_pool import (
    _FALLBACK,
    DEFAULT_MAX_MR_SIZE_BYTES,
    ValkeyShardedRdmaPool,
    compute_layout,
)

GiB = 1 << 30


# ======================================================================
# compute_layout
# ======================================================================


class TestComputeLayout:
    """Pure-function tests for the shard layout calculator."""

    @pytest.mark.parametrize(
        "l1, cards, mr, expect",
        [
            # Happy: 8 cards × 100 GiB each fit in 338 GiB budget
            (800 * GiB, 8, 338 * GiB, (100 * GiB, 3, 800 * GiB, 0)),
            # Constrained: 2 TiB / 8 = 256 GiB > 96 GiB budget
            (2048 * GiB, 8, 96 * GiB, (96 * GiB, 1, 768 * GiB, 1280 * GiB)),
            # Single card, shard == l1
            (96 * GiB, 1, 96 * GiB, (96 * GiB, 1, 96 * GiB, 0)),
            # Exact fit: l1 == cards × max_mr
            (768 * GiB, 8, 96 * GiB, (96 * GiB, 1, 768 * GiB, 0)),
            # Small: shard fits many workers
            (8 * GiB, 4, 96 * GiB, (2 * GiB, 48, 8 * GiB, 0)),
        ],
        ids=[
            "happy_8x100",
            "constrained_2tib",
            "single_card",
            "exact_fit",
            "small_many_workers",
        ],
    )
    def test_layout(self, l1, cards, mr, expect):
        assert compute_layout(l1, cards, mr) == expect

    def test_coverage_plus_fallback_equals_l1(self):
        """Invariant: rdma_coverage + fallback == l1_size."""
        l1 = 2048 * GiB
        _, _, coverage, fallback = compute_layout(l1, 8, 96 * GiB)
        assert coverage + fallback == l1

    @pytest.mark.parametrize(
        "l1, cards, mr",
        [
            (0, 8, 96 * GiB),
            (800 * GiB, 0, 96 * GiB),
            (800 * GiB, 8, 0),
        ],
        ids=["zero_l1", "zero_cards", "zero_mr"],
    )
    def test_invalid_inputs(self, l1, cards, mr):
        with pytest.raises(ValueError):
            compute_layout(l1, cards, mr)

    def test_shard_aligned_to_match_allocator(self):
        """Shard size is rounded down to align_bytes so the pool's shard
        boundaries match the allocator's segment boundaries."""
        # 500 GiB / 31 cards = 17,318,416,516 bytes, not 4096-aligned.
        l1 = 500 * GiB
        shard, _, coverage, fallback = compute_layout(
            l1, num_cards=31, max_mr_size=96 * GiB, align_bytes=4096
        )
        assert shard % 4096 == 0
        assert coverage + fallback == l1
        # Without alignment the shard would be 500*GiB//31 = 17318416516;
        # aligned down to 4096 it's 17318416384.
        assert shard == (l1 // 31 // 4096) * 4096


# ======================================================================
# Helpers for pool tests
# ======================================================================

# A contiguous buffer that lives at a known virtual address so
# _resolve_shard can route by address.


class _Arena:
    """A bytearray arena with a known base address for shard routing tests."""

    def __init__(self, size: int) -> None:
        self.buf = bytearray(size)
        self.base = ctypes.addressof(ctypes.c_char.from_buffer(self.buf))
        self.size = size

    def slice_at(self, offset: int, length: int) -> memoryview:
        """Return a memoryview into the arena at the given offset."""
        return memoryview(self.buf)[offset : offset + length]


def _done_future(value: Any = None) -> Future:
    """A pre-resolved future for mock return values."""
    f: Future = Future()
    f.set_result(value)
    return f


def _mock_rdma_pool(**kwargs: Any) -> MagicMock:
    """A mock standing in for ValkeyRdmaWorkerPool."""
    pool = MagicMock()
    pool.num_workers = kwargs.get("num_workers", 1)
    pool.has_buffer_get = True
    pool.submit_set.return_value = _done_future()
    pool.submit_get_into.return_value = _done_future()
    pool.submit_exists.return_value = _done_future()
    pool.submit_delete.return_value = _done_future()
    pool.node_memory_usage.return_value = {}
    pool.close.return_value = None
    return pool


def _mock_tcp_pool(**kwargs: Any) -> MagicMock:
    """A mock standing in for ValkeyBlobTcpWorkerPool."""
    pool = MagicMock()
    pool.num_workers = kwargs.get("num_workers", 1)
    pool.submit_set.return_value = _done_future()
    pool.submit_get_into.return_value = _done_future()
    pool.close.return_value = None
    return pool


def _build_pool(
    arena: _Arena,
    num_cards: int = 4,
    max_mr_size: Optional[int] = None,
    num_workers_override: Optional[int] = None,
) -> ValkeyShardedRdmaPool:
    """Build a ValkeyShardedRdmaPool with mocked sub-pools.

    Patches both pool constructors so no glide or fabric is needed.
    """
    if max_mr_size is None:
        # Default: each card can hold the whole per-card shard.
        max_mr_size = arena.size

    interfaces = [f"efa{i}" for i in range(num_cards)]
    mock_rdma_pools = [_mock_rdma_pool() for _ in range(num_cards)]
    mock_tcp = _mock_tcp_pool()

    rdma_idx = 0

    def _make_rdma(**kw: Any) -> MagicMock:
        nonlocal rdma_idx
        pool = mock_rdma_pools[rdma_idx]
        pool._init_kwargs = kw
        rdma_idx += 1
        return pool

    def _make_tcp(**kw: Any) -> MagicMock:
        mock_tcp._init_kwargs = kw
        return mock_tcp

    with (
        patch(
            "lmcache.v1.distributed.l2_adapters.valkey."
            "sharded_rdma_worker_pool.ValkeyRdmaWorkerPool",
            side_effect=_make_rdma,
        ),
        patch(
            "lmcache.v1.distributed.l2_adapters.valkey."
            "sharded_rdma_worker_pool.ValkeyBlobTcpWorkerPool",
            side_effect=_make_tcp,
        ),
    ):
        pool = ValkeyShardedRdmaPool(
            l1_base=arena.base,
            l1_size=arena.size,
            rdma_provider="tcp",
            rdma_interfaces=interfaces,
            max_mr_size=max_mr_size,
            num_workers_override=num_workers_override,
            addresses=[("localhost", 6379)],
        )

    # Stash mocks on the pool for assertion access in tests.
    pool._mock_shards = mock_rdma_pools  # type: ignore[attr-defined]
    pool._mock_fallback = mock_tcp  # type: ignore[attr-defined]
    return pool


# ======================================================================
# _resolve_shard (address-based routing)
# ======================================================================


class TestResolveShard:
    """Shard routing by buffer address — the boundary case from review."""

    def test_routes_to_correct_shard(self):
        """Buffers in each shard route to their shard index."""
        arena = _Arena(4096 * 4)  # 4 shards of 4096
        pool = _build_pool(arena, num_cards=4)
        shard_size = pool.shard_size
        for i in range(4):
            buf = arena.slice_at(i * shard_size, 64)
            assert pool._resolve_shard(buf) == i

    def test_last_byte_of_shard_stays_in_shard(self):
        """A buffer ending at a shard boundary belongs to the shard, not
        the next one."""
        arena = _Arena(4096 * 4)
        pool = _build_pool(arena, num_cards=4)
        shard_size = pool.shard_size
        # 1-byte buffer at the last byte of shard 0.
        buf = arena.slice_at(shard_size - 1, 1)
        assert pool._resolve_shard(buf) == 0

    def test_fallback_zone(self):
        """Buffers beyond RDMA coverage route to _FALLBACK."""
        arena = _Arena(4096 * 5)  # 5 pages
        pool = _build_pool(arena, num_cards=4, max_mr_size=4096)
        # Shard size = min(5*4096/4, 4096) = 4096 → 4 shards of 4096,
        # fallback = 4096 (the 5th page).
        buf = arena.slice_at(4 * 4096, 64)
        assert pool._resolve_shard(buf) == _FALLBACK

    def test_outside_arena_raises(self):
        """A buffer not in the L1 arena is rejected."""
        arena = _Arena(4096 * 4)
        pool = _build_pool(arena, num_cards=4)
        outside = bytearray(64)
        with pytest.raises(ValueError, match="outside the L1 arena"):
            pool._resolve_shard(outside)


# ======================================================================
# Construction
# ======================================================================


class TestConstruction:
    """Pool construction: sub-pool creation, fallback, workers."""

    def test_creates_one_sub_pool_per_card(self):
        arena = _Arena(4096 * 4)
        pool = _build_pool(arena, num_cards=4)
        assert len(pool._shards) == 4
        assert pool.num_cards == 4

    def test_fallback_created_when_needed(self):
        arena = _Arena(4096 * 5)
        pool = _build_pool(arena, num_cards=4, max_mr_size=4096)
        assert pool._fallback is not None
        assert pool.fallback_bytes == 4096

    def test_no_fallback_when_fully_covered(self):
        arena = _Arena(4096 * 4)
        pool = _build_pool(arena, num_cards=4)
        assert pool._fallback is None
        assert pool.fallback_bytes == 0

    def test_workers_override_clamped_to_budget(self, caplog):
        """An override exceeding the budget is clamped with a warning."""
        arena = _Arena(4096 * 4)
        # max_mr = 4096, shard = 4096 → 1 worker fits, so override=100
        # yields workers_per_card = 100//4 = 25, 25*4096 > 4096 → clamp to 1
        with caplog.at_level(logging.WARNING):
            pool = _build_pool(
                arena, num_cards=4, max_mr_size=4096, num_workers_override=100
            )
        assert pool._workers_per_card == 1
        assert "clamping" in caplog.text


# ======================================================================
# Routing: submit_set / submit_get_into
# ======================================================================


class TestRouting:
    """SET and GET route to the correct sub-pool or fallback."""

    def test_set_routes_to_shard(self):
        arena = _Arena(4096 * 4)
        pool = _build_pool(arena, num_cards=4)
        buf = arena.slice_at(2 * 4096, 64)  # shard 2
        pool.submit_set("k", buf)
        pool._mock_shards[2].submit_set.assert_called_once()

    def test_get_routes_to_shard(self):
        arena = _Arena(4096 * 4)
        pool = _build_pool(arena, num_cards=4)
        buf = arena.slice_at(3 * 4096, 64)  # shard 3
        pool.submit_get_into("k", buf)
        pool._mock_shards[3].submit_get_into.assert_called_once()

    def test_set_routes_to_fallback(self):
        arena = _Arena(4096 * 5)
        pool = _build_pool(arena, num_cards=4, max_mr_size=4096)
        buf = arena.slice_at(4 * 4096, 64)  # fallback zone
        pool.submit_set("k", buf)
        pool._mock_fallback.submit_set.assert_called_once()


# ======================================================================
# Transport stats counters
# ======================================================================


class TestTransportStats:
    """Per-path operation and byte counters."""

    def test_fresh_pool_has_zero_counters(self):
        arena = _Arena(4096 * 4)
        pool = _build_pool(arena, num_cards=4)
        stats = pool.transport_stats()
        assert stats["rdma_sets"] == 0
        assert stats["fallback_sets"] == 0
        assert stats["rdma_set_bytes"] == 0
        assert all(c == 0 for c in stats["per_card_sets"])

    def test_counts_and_bytes_after_operations(self):
        arena = _Arena(4096 * 5)
        pool = _build_pool(arena, num_cards=4, max_mr_size=4096)

        # 2 SETs to shard 0, 1 SET to shard 1, 1 SET to fallback
        pool.submit_set("a", arena.slice_at(0, 100))
        pool.submit_set("b", arena.slice_at(50, 200))
        pool.submit_set("c", arena.slice_at(4096, 300))
        pool.submit_set("d", arena.slice_at(4 * 4096, 400))

        # 1 GET from shard 2
        pool.submit_get_into("e", arena.slice_at(2 * 4096, 500))

        stats = pool.transport_stats()
        assert stats["rdma_sets"] == 3
        assert stats["fallback_sets"] == 1
        assert stats["rdma_gets"] == 1
        assert stats["fallback_gets"] == 0

        assert stats["per_card_sets"] == [2, 1, 0, 0]
        assert stats["per_card_gets"] == [0, 0, 1, 0]

        assert stats["rdma_set_bytes"] == 100 + 200 + 300
        assert stats["fallback_set_bytes"] == 400
        assert stats["rdma_get_bytes"] == 500


# ======================================================================
# Cleanup and close
# ======================================================================


class TestCleanup:
    """Init-failure cleanup and close resilience."""

    def test_init_failure_closes_earlier_shards(self):
        """If shard k fails, shards 0..k-1 are closed."""
        arena = _Arena(4096 * 4)
        call_count = 0
        closed: list[int] = []

        def _make_rdma(**kw: Any) -> MagicMock:
            nonlocal call_count
            idx = call_count
            call_count += 1
            if idx == 2:
                raise RuntimeError("registration failed")
            mock = _mock_rdma_pool()
            mock.close.side_effect = lambda: closed.append(idx)
            return mock

        with (
            patch(
                "lmcache.v1.distributed.l2_adapters.valkey."
                "sharded_rdma_worker_pool.ValkeyRdmaWorkerPool",
                side_effect=_make_rdma,
            ),
            patch(
                "lmcache.v1.distributed.l2_adapters.valkey."
                "sharded_rdma_worker_pool.ValkeyBlobTcpWorkerPool",
            ),
            pytest.raises(RuntimeError, match="registration failed"),
        ):
            ValkeyShardedRdmaPool(
                l1_base=arena.base,
                l1_size=arena.size,
                rdma_provider="tcp",
                rdma_interfaces=["e0", "e1", "e2", "e3"],
                addresses=[("localhost", 6379)],
            )

        assert sorted(closed) == [0, 1]

    def test_close_continues_through_errors(self):
        """close() attempts every pool even if some raise."""
        arena = _Arena(4096 * 4)
        pool = _build_pool(arena, num_cards=4)

        pool._mock_shards[1].close.side_effect = RuntimeError("boom")
        # Replace the real mocks with our configured ones.
        pool._shards = pool._mock_shards

        with pytest.raises(RuntimeError, match="boom"):
            pool.close()

        # All 4 shards attempted despite shard 1 raising.
        for shard in pool._mock_shards:
            shard.close.assert_called_once()


# ======================================================================
# Startup warning
# ======================================================================


class TestStartupWarning:
    """Warning when fallback exceeds 25% of L1."""

    def test_warning_at_large_fallback(self, caplog):
        # 8 pages, 4 cards, max_mr=1 page → 50% fallback
        arena = _Arena(4096 * 8)
        with caplog.at_level(logging.WARNING):
            _build_pool(arena, num_cards=4, max_mr_size=4096)
        assert "falls back to" in caplog.text

    def test_no_warning_when_fully_covered(self, caplog):
        arena = _Arena(4096 * 4)
        with caplog.at_level(logging.WARNING):
            _build_pool(arena, num_cards=4)
        assert "falls back to" not in caplog.text


# ======================================================================
# Config: max_mr_size_gb (extends existing TestConfig in
# test_valkey_l2_adapter_rdma.py — these are standalone so the RDMA
# test file's fake-glide fixtures aren't needed)
# ======================================================================


class TestMaxMrSizeConfig:
    """ValkeyL2AdapterConfig max_mr_size_gb field."""

    def test_default_is_96_gib(self):
        # First Party
        from lmcache.v1.distributed.l2_adapters.valkey_l2_adapter import (
            ValkeyL2AdapterConfig,
        )

        cfg = ValkeyL2AdapterConfig(startup_nodes=[("h", 6379)])
        assert cfg.max_mr_size == DEFAULT_MAX_MR_SIZE_BYTES

    def test_explicit_value_converts_to_bytes(self):
        # First Party
        from lmcache.v1.distributed.l2_adapters.valkey_l2_adapter import (
            ValkeyL2AdapterConfig,
        )

        cfg = ValkeyL2AdapterConfig(startup_nodes=[("h", 6379)], max_mr_size_gb=338)
        assert cfg.max_mr_size == int(338 * GiB)

    @pytest.mark.parametrize("bad", [0, -1, True, "big"])
    def test_rejects_invalid(self, bad):
        # First Party
        from lmcache.v1.distributed.l2_adapters.valkey_l2_adapter import (
            ValkeyL2AdapterConfig,
        )

        with pytest.raises(ValueError):
            ValkeyL2AdapterConfig(startup_nodes=[("h", 6379)], max_mr_size_gb=bad)

    def test_from_dict_parses(self):
        # First Party
        from lmcache.v1.distributed.l2_adapters.valkey_l2_adapter import (
            ValkeyL2AdapterConfig,
        )

        cfg = ValkeyL2AdapterConfig.from_dict(
            {"startup_nodes": "h:6379", "max_mr_size_gb": 338}
        )
        assert cfg.max_mr_size == int(338 * GiB)

    def test_from_dict_omitted_uses_default(self):
        # First Party
        from lmcache.v1.distributed.l2_adapters.valkey_l2_adapter import (
            ValkeyL2AdapterConfig,
        )

        cfg = ValkeyL2AdapterConfig.from_dict({"startup_nodes": "h:6379"})
        assert cfg.max_mr_size == DEFAULT_MAX_MR_SIZE_BYTES

    def test_help_mentions_field(self):
        # First Party
        from lmcache.v1.distributed.l2_adapters.valkey_l2_adapter import (
            ValkeyL2AdapterConfig,
        )

        assert "max_mr_size_gb" in ValkeyL2AdapterConfig.help()
