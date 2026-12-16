# SPDX-License-Identifier: Apache-2.0
"""Tests for the TP retrieve broadcast in ``tp_retrieve_broadcast``.

The ranks of a tensor-parallel group run in one thread each and meet in a CPU
stand-in for the broadcast's communication group, which copies the root's
tensor into every peer's. Each rank owns its own KV tensors, so a test can tell
the rows a drain filled from those it must leave alone.
"""

# Standard
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast
from unittest.mock import MagicMock
import sys
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.integration.vllm import tp_retrieve_broadcast as mod
from lmcache.integration.vllm.tp_retrieve_broadcast import (
    ResolvedRetrieve,
    TPRetrieveBroadcast,
    create_broadcast_group,
    tp_broadcast_layout_issue,
)
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.transport.errors import MPRequestError
from lmcache.v1.transport.futures import MessagingFuture

_NUM_BLOCKS = 8
"""Block rows in every KV tensor."""

_TOKENS_PER_BLOCK = 4

_LAYERS = 3

_ROW_BYTES = 96
"""Bytes in one block row: 4 tokens x 2 heads x 3 dimensions x 4 bytes."""

_GROUPS = (
    EngineGroupInfo(
        engine_group_id=0, layer_indices=(0, 1), tokens_per_block=_TOKENS_PER_BLOCK
    ),
    EngineGroupInfo(
        engine_group_id=1, layer_indices=(2,), tokens_per_block=_TOKENS_PER_BLOCK
    ),
)
"""Two KV groups: layers 0 and 1, then layer 2."""

_BLOCK_IDS = ((1, 4), (2, 6))
"""Blocks that a retrieve fills, per group."""

_ERROR_BLOCK_IDS = (1, 4, 2, 6)

_REQUEST_ID = "req-7"

_COPIED_ROWS = {0: (1, 4), 1: (1, 4), 2: (2, 6)}
"""Rows that a retrieve of ``_BLOCK_IDS`` fills, per layer."""

_COLLECTIVE_TIMEOUT = 5.0

_JOIN_TIMEOUT = 10.0


class FakeBroadcastGroup:
    """CPU stand-in for the broadcast's communication group of the ranks of a test.

    A collective completes once every rank entered it, and copies the root's
    tensor into each peer's. A test can hold the collectives to observe a rank
    in the middle of a drain.
    """

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self.calls = 0
        """Collectives completed so far."""
        self._condition = threading.Condition()
        self._round = 0
        self._arrivals: dict[int, tuple[torch.Tensor, int]] = {}
        self._errors: dict[int, Exception | None] = {}
        self._gate = threading.Event()
        self._gate.set()

    def hold_collectives(self) -> None:
        """Keep the ranks that entered a collective waiting."""
        self._gate.clear()

    def release_collectives(self) -> None:
        """Let the waiting ranks complete their collective."""
        with self._condition:
            self._gate.set()
            self._condition.notify_all()

    def wait_for_arrivals(self) -> None:
        """Wait until every rank entered the current collective."""
        with self._condition:
            assert self._condition.wait_for(
                lambda: len(self._arrivals) == self.world_size, _COLLECTIVE_TIMEOUT
            ), "the ranks did not all enter the collective"

    def broadcast(self, tensor: torch.Tensor, src: int, rank: int) -> None:
        """Copy the tensor of rank ``src`` into the tensor of every rank."""
        deadline = time.monotonic() + _COLLECTIVE_TIMEOUT
        with self._condition:
            round_ = self._round
            self._arrivals[rank] = (tensor, src)
            self._condition.notify_all()
            if len(self._arrivals) == self.world_size:
                self._complete(round_, deadline)
            while self._round == round_:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._condition.wait(remaining):
                    raise TimeoutError(f"rank {rank} timed out in collective {round_}")
            error = self._errors[round_]
        if error is not None:
            raise error

    def _complete(self, round_: int, deadline: float) -> None:
        """Complete the collective that every rank entered."""
        # The caller holds the condition.
        error: Exception | None = None
        if {src for _, src in self._arrivals.values()} != {0}:
            error = RuntimeError(f"collective {round_} was entered from several ranks")
        elif not self._condition.wait_for(
            self._gate.is_set, max(0.0, deadline - time.monotonic())
        ):
            error = TimeoutError(f"collective {round_} was held past its deadline")
        if error is None:
            error = self._copy_to_peers(round_)
        if error is None:
            self.calls += 1
        self._errors[round_] = error
        self._round += 1
        self._arrivals.clear()
        self._condition.notify_all()

    def _copy_to_peers(self, round_: int) -> Exception | None:
        """Copy the root's tensor into the peers'; report a mismatch instead."""
        source = self._arrivals[0][0]
        for rank, (tensor, _) in self._arrivals.items():
            if tensor.shape != source.shape or tensor.dtype != source.dtype:
                return RuntimeError(
                    f"rank {rank} entered collective {round_} with "
                    f"{tensor.shape} {tensor.dtype}, the root with "
                    f"{source.shape} {source.dtype}"
                )
        for rank, (tensor, _) in self._arrivals.items():
            if rank != 0:
                tensor.copy_(source)
        return None


class _RankGroup:
    """One rank's view of a ``FakeBroadcastGroup``, as one rank sees the group."""

    def __init__(self, group: FakeBroadcastGroup, rank: int) -> None:
        self._group = group
        self._rank = rank

    @property
    def world_size(self) -> int:
        return self._group.world_size

    def broadcast(self, input_: torch.Tensor, src: int = 0) -> torch.Tensor:
        self._group.broadcast(input_, src, self._rank)
        return input_


@dataclass
class _Rank:
    """One rank's broadcast and the KV tensors it works on."""

    broadcast: TPRetrieveBroadcast
    layers: list[torch.Tensor]
    before: list[torch.Tensor]
    """The layers before the first drain."""


def _kv_layers(seed: int = 0) -> list[torch.Tensor]:
    """Return KV tensors for ``_LAYERS`` layers whose block rows all differ."""
    return [
        torch.randn(
            _NUM_BLOCKS,
            _TOKENS_PER_BLOCK,
            2,
            3,
            generator=torch.Generator().manual_seed(seed * _LAYERS + layer),
        )
        for layer in range(_LAYERS)
    ]


def _make_ranks(
    group: FakeBroadcastGroup,
    groups: Sequence[EngineGroupInfo] = _GROUPS,
    max_slice_bytes: int = 1 << 20,
) -> list[_Rank]:
    """Build one rank per member of ``group``, each with its own KV tensors."""
    ranks: list[_Rank] = []
    for rank in range(group.world_size):
        layers = _kv_layers(seed=rank + 1)
        ranks.append(
            _Rank(
                broadcast=TPRetrieveBroadcast(
                    _RankGroup(group, rank),
                    layers,
                    groups,
                    is_root=rank == 0,
                    max_slice_bytes=max_slice_bytes,
                ),
                layers=layers,
                before=[layer.clone() for layer in layers],
            )
        )
    return ranks


def _register(
    ranks: Sequence[_Rank],
    request_id: str = _REQUEST_ID,
    block_ids: Sequence[Sequence[int]] = _BLOCK_IDS,
    skip_first_n_tokens: int = 0,
    error_block_ids: Sequence[int] = _ERROR_BLOCK_IDS,
) -> None:
    """Register the same retrieve on every given rank."""
    for rank in ranks:
        rank.broadcast.add(
            request_id,
            [list(ids) for ids in block_ids],
            skip_first_n_tokens,
            list(error_block_ids),
        )


def _future(result: bool) -> MessagingFuture[bool]:
    """Return a future that completed with ``result``."""
    future: MagicMock = MagicMock(spec=MessagingFuture)
    future.query.return_value = True
    future.result.return_value = result
    return cast(MessagingFuture[bool], future)


def _future_in(kind: str) -> MessagingFuture[bool] | None:
    """Return a retrieve's future in the state ``kind`` names.

    ``none`` is a request that was not sent, ``pending`` one without an
    answer yet, and ``timeout`` and ``request-error`` ones that failed.
    """
    if kind == "none":
        return None
    if kind in ("true", "false"):
        return _future(result=kind == "true")
    if kind == "pending":
        future: MagicMock = MagicMock(spec=MessagingFuture)
        future.query.return_value = False
        return cast(MessagingFuture[bool], future)
    error = (
        TimeoutError("timed out")
        if kind == "timeout"
        else MPRequestError("INTERNAL", "boom")
    )
    failed: MagicMock = MagicMock(spec=MessagingFuture)
    failed.query.side_effect = error
    failed.result.side_effect = error
    return cast(MessagingFuture[bool], failed)


def _drain_rank(
    rank: _Rank, index: int, root_healthy: bool, errors: list[Exception | None]
) -> None:
    """Drain ``rank`` and record what the drain raised."""
    try:
        rank.broadcast.drain(root_healthy)
    except Exception as exc:
        errors[index] = exc


def _start_drains(
    ranks: Sequence[_Rank], root_healthy: bool = True
) -> tuple[list[threading.Thread], list[Exception | None]]:
    """Start a drain of every rank in its own thread."""
    errors: list[Exception | None] = [None] * len(ranks)
    threads = [
        threading.Thread(
            target=_drain_rank, args=(rank, index, root_healthy, errors), daemon=True
        )
        for index, rank in enumerate(ranks)
    ]
    for thread in threads:
        thread.start()
    return threads, errors


def _finish_drains(
    threads: Sequence[threading.Thread], errors: Sequence[Exception | None]
) -> None:
    """Wait for the drain threads and raise the first failure they met."""
    for thread in threads:
        thread.join(_JOIN_TIMEOUT)
    assert not any(thread.is_alive() for thread in threads), "a drain did not end"
    # A rank that failed left the others waiting for it: its failure says why.
    for error in errors:
        if error is not None and not isinstance(error, TimeoutError):
            raise error
    for error in errors:
        if isinstance(error, TimeoutError):
            raise error


def _drain_all(ranks: Sequence[_Rank], root_healthy: bool = True) -> None:
    """Drain every rank at once."""
    threads, errors = _start_drains(ranks, root_healthy)
    _finish_drains(threads, errors)


def _expect_rows(peer: _Rank, root: _Rank, copied: Mapping[int, Sequence[int]]) -> None:
    """Check that the peer holds the root's rows ``copied`` and no others.

    Args:
        peer: The rank whose tensors are checked.
        root: The rank whose KV was retrieved.
        copied: Block rows written on the peer, per layer.
    """
    for layer in range(_LAYERS):
        written = list(copied.get(layer, ()))
        kept = [row for row in range(_NUM_BLOCKS) if row not in written]
        assert torch.equal(peer.layers[layer][written], root.layers[layer][written])
        assert torch.equal(peer.layers[layer][kept], peer.before[layer][kept])


# ------------------------------------------------------------------ #
#  Drains                                                             #
# ------------------------------------------------------------------ #


def test_ready_retrieve_is_copied_from_the_root_into_every_peer() -> None:
    """Every peer receives the root's KV in the retrieved blocks and every
    rank reports the retrieve."""
    group = FakeBroadcastGroup(world_size=3)
    ranks = _make_ranks(group)
    _register(ranks)
    ranks[0].broadcast.attach_future(_REQUEST_ID, _future(result=True))

    _drain_all(ranks)

    for peer in ranks[1:]:
        _expect_rows(peer, ranks[0], _COPIED_ROWS)
    resolved = [ResolvedRetrieve(_REQUEST_ID, True, list(_ERROR_BLOCK_IDS))]
    for rank in ranks:
        assert rank.broadcast.take_finished() == resolved
        assert not rank.broadcast.holds(_REQUEST_ID)
    assert group.calls == 5

    _drain_all(ranks)

    assert group.calls == 5


@pytest.mark.parametrize(
    "skip_first_n_tokens", [_TOKENS_PER_BLOCK, _TOKENS_PER_BLOCK + 3]
)
def test_blocks_the_engine_already_holds_are_left_alone(
    skip_first_n_tokens: int,
) -> None:
    """Only the blocks after the skipped tokens are filled; the block that
    straddles the boundary is filled whole."""
    group = FakeBroadcastGroup(world_size=2)
    ranks = _make_ranks(group)
    _register(ranks, skip_first_n_tokens=skip_first_n_tokens)
    ranks[0].broadcast.attach_future(_REQUEST_ID, _future(result=True))

    _drain_all(ranks)

    _expect_rows(ranks[1], ranks[0], {0: (4,), 1: (4,), 2: (6,)})


def test_a_retrieve_whose_blocks_are_all_skipped_sends_no_kv() -> None:
    """Nothing is broadcast for a retrieve whose blocks the engine holds."""
    group = FakeBroadcastGroup(world_size=2)
    ranks = _make_ranks(group)
    _register(ranks, skip_first_n_tokens=2 * _TOKENS_PER_BLOCK)
    ranks[0].broadcast.attach_future(_REQUEST_ID, _future(result=True))

    _drain_all(ranks)

    _expect_rows(ranks[1], ranks[0], {})
    assert [rank.broadcast.take_finished() for rank in ranks] == [
        [ResolvedRetrieve(_REQUEST_ID, True, list(_ERROR_BLOCK_IDS))]
    ] * len(ranks)
    assert group.calls == 2


def test_a_pending_retrieve_is_resolved_by_a_later_drain() -> None:
    """A retrieve that the root is still waiting for stays registered on every
    rank and is not answered twice."""
    group = FakeBroadcastGroup(world_size=2)
    ranks = _make_ranks(group)
    _register(ranks)
    ranks[0].broadcast.attach_future(_REQUEST_ID, _future_in("pending"))

    _drain_all(ranks)

    assert group.calls == 2
    _expect_rows(ranks[1], ranks[0], {})
    for rank in ranks:
        assert rank.broadcast.take_finished() == []
        assert rank.broadcast.holds(_REQUEST_ID)

    ranks[0].broadcast.attach_future(_REQUEST_ID, _future(result=True))

    _drain_all(ranks)

    assert group.calls == 7
    _expect_rows(ranks[1], ranks[0], _COPIED_ROWS)
    resolved = [ResolvedRetrieve(_REQUEST_ID, True, list(_ERROR_BLOCK_IDS))]
    assert [rank.broadcast.take_finished() for rank in ranks] == [resolved] * len(ranks)


@pytest.mark.parametrize("kind", ["false", "none", "timeout", "request-error"])
def test_a_failed_retrieve_fails_on_every_rank(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retrieve that failed on the root sends no KV and is reported as failed
    everywhere, so the engine invalidates the same blocks on every rank."""
    group = FakeBroadcastGroup(world_size=2)
    ranks = _make_ranks(group)
    _register(ranks)
    ranks[0].broadcast.attach_future(_REQUEST_ID, _future_in(kind))
    # The peer's own lock-only retrieve released its locks: only the root's
    # failure may log.
    ranks[1].broadcast.attach_future(_REQUEST_ID, _future(result=True))
    warning = MagicMock()
    monkeypatch.setattr(mod.logger, "warning", warning)

    _drain_all(ranks)

    _expect_rows(ranks[1], ranks[0], {})
    resolved = [ResolvedRetrieve(_REQUEST_ID, False, list(_ERROR_BLOCK_IDS))]
    assert [rank.broadcast.take_finished() for rank in ranks] == [resolved] * len(ranks)
    assert group.calls == 2
    # A retrieve that raised says so; one that answered "not stored" needs no log.
    assert warning.call_count == (1 if kind in ("timeout", "request-error") else 0)


def test_an_unhealthy_root_stops_waiting_for_its_retrieve() -> None:
    """A root whose worker adapter is unhealthy reports its unfinished
    retrieves as failed instead of making every rank wait for them."""
    group = FakeBroadcastGroup(world_size=2)
    ranks = _make_ranks(group)
    _register(ranks)
    ranks[0].broadcast.attach_future(_REQUEST_ID, _future_in("pending"))

    _drain_all(ranks, root_healthy=False)

    resolved = [ResolvedRetrieve(_REQUEST_ID, False, list(_ERROR_BLOCK_IDS))]
    assert [rank.broadcast.take_finished() for rank in ranks] == [resolved] * len(ranks)
    assert group.calls == 2


def test_a_peer_whose_blocks_differ_from_the_roots_fails_that_retrieve() -> None:
    """A peer that planned other bytes than the root broadcasts discards the
    KV and reports a failure; its other retrieves resolve normally."""
    group = FakeBroadcastGroup(world_size=3)
    ranks = _make_ranks(group)
    for request_id, block_ids, error_block_ids in (
        ("req-8", ((1, 4), (2, 6)), (8,)),
        ("req-9", ((0,), (3,)), (9,)),
    ):
        _register(ranks, request_id, block_ids, error_block_ids=error_block_ids)
    _register(ranks[2:], "req-8", ((1,), (2,)), error_block_ids=(8,))
    for request_id in ("req-8", "req-9"):
        ranks[0].broadcast.attach_future(request_id, _future(result=True))

    _drain_all(ranks)

    _expect_rows(ranks[2], ranks[0], {0: (0,), 1: (0,), 2: (3,)})
    assert ranks[2].broadcast.take_finished() == [
        ResolvedRetrieve("req-8", False, [8]),
        ResolvedRetrieve("req-9", True, [9]),
    ]
    _expect_rows(ranks[1], ranks[0], {0: (0, 1, 4), 1: (0, 1, 4), 2: (2, 6, 3)})
    assert ranks[1].broadcast.take_finished() == [
        ResolvedRetrieve("req-8", True, [8]),
        ResolvedRetrieve("req-9", True, [9]),
    ]


def test_a_retrieve_the_root_never_resolves_fails_on_the_peer() -> None:
    """Once the root has nothing left to wait for, a peer reports as failed
    the retrieves that the root did not answer."""
    group = FakeBroadcastGroup(world_size=2)
    ranks = _make_ranks(group)
    _register(ranks)
    _register(ranks[1:], "orphan", ((0,), (7,)), error_block_ids=(0, 7))
    ranks[0].broadcast.attach_future(_REQUEST_ID, _future(result=True))

    _drain_all(ranks)

    _expect_rows(ranks[1], ranks[0], _COPIED_ROWS)
    assert ranks[1].broadcast.take_finished() == [
        ResolvedRetrieve(_REQUEST_ID, True, list(_ERROR_BLOCK_IDS)),
        ResolvedRetrieve("orphan", False, [0, 7]),
    ]
    assert not ranks[1].broadcast.holds("orphan")
    assert group.calls == 5


def test_one_drain_resolves_each_retrieve_the_root_finished() -> None:
    """One drain reports the ready and the failed retrieves and keeps the
    pending one for a later drain."""
    group = FakeBroadcastGroup(world_size=2)
    ranks = _make_ranks(group)
    for request_id, block_ids, kind in (
        ("a", ((0,), (3,)), "true"),
        ("b", ((1,), (7,)), "pending"),
        ("c", ((2,), (5,)), "false"),
        ("d", ((4,), (6,)), "true"),
    ):
        _register(ranks, request_id, block_ids, error_block_ids=())
        ranks[0].broadcast.attach_future(request_id, _future_in(kind))

    _drain_all(ranks)

    _expect_rows(ranks[1], ranks[0], {0: (0, 4), 1: (0, 4), 2: (3, 6)})
    resolved = [
        ResolvedRetrieve("a", True, []),
        ResolvedRetrieve("c", False, []),
        ResolvedRetrieve("d", True, []),
    ]
    assert [rank.broadcast.take_finished() for rank in ranks] == [resolved] * len(ranks)
    assert group.calls == 8

    ranks[0].broadcast.attach_future("b", _future(result=True))

    _drain_all(ranks)

    _expect_rows(ranks[1], ranks[0], {0: (0, 4, 1), 1: (0, 4, 1), 2: (3, 6, 7)})
    assert [rank.broadcast.take_finished() for rank in ranks] == [
        [ResolvedRetrieve("b", True, [])]
    ] * len(ranks)
    assert group.calls == 13


@pytest.mark.parametrize(
    ("kind", "warns"),
    [
        pytest.param("none", True, id="no-request"),
        pytest.param("false", True, id="locks-held"),
        pytest.param("timeout", True, id="timeout"),
        pytest.param("request-error", True, id="request-error"),
        pytest.param("true", False, id="locks-released"),
        pytest.param("pending", False, id="not-answered-yet"),
    ],
)
def test_a_peer_warns_when_its_lock_only_retrieve_is_known_to_hold_locks(
    kind: str, warns: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A peer warns about read locks that its lock-only retrieve is known to
    keep, not about an answer it is still waiting for; it receives the root's
    KV either way."""
    group = FakeBroadcastGroup(world_size=2)
    ranks = _make_ranks(group)
    _register(ranks)
    ranks[0].broadcast.attach_future(_REQUEST_ID, _future(result=True))
    ranks[1].broadcast.attach_future(_REQUEST_ID, _future_in(kind))
    warning = MagicMock()
    monkeypatch.setattr(mod.logger, "warning", warning)

    _drain_all(ranks)

    _expect_rows(ranks[1], ranks[0], _COPIED_ROWS)
    assert ranks[1].broadcast.take_finished() == [
        ResolvedRetrieve(_REQUEST_ID, True, list(_ERROR_BLOCK_IDS))
    ]
    assert warning.call_count == int(warns)


def test_a_rank_without_retrieves_enters_no_collective() -> None:
    """A drain of a rank that holds no retrieve does nothing."""
    group = FakeBroadcastGroup(world_size=1)
    broadcast = _make_ranks(group)[0].broadcast

    broadcast.drain(root_healthy=True)

    assert group.calls == 0
    assert broadcast.take_finished() == []


def test_holds_is_answered_while_a_drain_waits_for_the_group() -> None:
    """A drain that waits in a collective leaves its rank's state readable, so
    ``get_finished`` on another thread is not held up by it."""
    group = FakeBroadcastGroup(world_size=2)
    ranks = _make_ranks(group)
    _register(ranks)
    ranks[0].broadcast.attach_future(_REQUEST_ID, _future(result=True))
    seen: list[tuple[bool, list[ResolvedRetrieve]]] = []
    group.hold_collectives()
    threads, errors = _start_drains(ranks)
    try:
        group.wait_for_arrivals()
        probe = threading.Thread(target=_probe, args=(ranks, seen))
        probe.start()
        probe.join(_JOIN_TIMEOUT)
        assert not probe.is_alive()
        assert seen == [(True, [])] * len(ranks)
    finally:
        group.release_collectives()
    _finish_drains(threads, errors)

    _expect_rows(ranks[1], ranks[0], _COPIED_ROWS)
    assert ranks[0].broadcast.take_finished() == [
        ResolvedRetrieve(_REQUEST_ID, True, list(_ERROR_BLOCK_IDS))
    ]


def _probe(
    ranks: Sequence[_Rank], seen: list[tuple[bool, list[ResolvedRetrieve]]]
) -> None:
    """Record what each rank answers about the request while a drain runs."""
    for rank in ranks:
        seen.append((rank.broadcast.holds(_REQUEST_ID), rank.broadcast.take_finished()))


# ------------------------------------------------------------------ #
#  Registration and layout                                            #
# ------------------------------------------------------------------ #


def test_add_rejects_block_ids_that_do_not_fit_the_groups() -> None:
    """A retrieve whose block IDs do not fit the groups is refused on the
    model thread, before a drain could divide the ranks."""
    group = FakeBroadcastGroup(world_size=1)
    broadcast = _make_ranks(group)[0].broadcast

    with pytest.raises(ValueError):
        broadcast.add(_REQUEST_ID, [[1, 4]], 0, [])
    with pytest.raises(ValueError, match="negative block ID"):
        broadcast.add(_REQUEST_ID, [[1, -4], [2, 6]], 0, [])

    assert not broadcast.holds(_REQUEST_ID)
    broadcast.drain(root_healthy=True)
    assert group.calls == 0


def test_attaching_a_future_of_an_unknown_retrieve_only_warns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A future attached for a retrieve that was never registered is dropped."""
    broadcast = _make_ranks(FakeBroadcastGroup(world_size=1))[0].broadcast
    warning = MagicMock()
    monkeypatch.setattr(mod.logger, "warning", warning)

    broadcast.attach_future(_REQUEST_ID, _future(result=True))

    assert warning.call_count == 1
    assert not broadcast.holds(_REQUEST_ID)


def test_a_group_without_a_declared_block_size_reads_it_from_its_tensor() -> None:
    """The tokens that the engine already holds skip as many blocks with a
    group that declares no block size as with one that does."""
    groups = (EngineGroupInfo(engine_group_id=0, layer_indices=(0, 1, 2)),)
    group = FakeBroadcastGroup(world_size=2)
    ranks = _make_ranks(group, groups)
    _register(ranks, block_ids=((1, 4),), skip_first_n_tokens=_TOKENS_PER_BLOCK + 3)
    ranks[0].broadcast.attach_future(_REQUEST_ID, _future(result=True))

    _drain_all(ranks)

    _expect_rows(ranks[1], ranks[0], {0: (4,), 1: (4,), 2: (4,)})


def test_units_are_slices_of_at_most_max_slice_bytes() -> None:
    """A unit holds up to ``max_slice_bytes`` of block rows of one layer."""
    broadcast = TPRetrieveBroadcast(
        _RankGroup(FakeBroadcastGroup(world_size=1), 0),
        _kv_layers(),
        _GROUPS,
        is_root=True,
        max_slice_bytes=2 * _ROW_BYTES + 1,
    )
    broadcast.add(_REQUEST_ID, [[1, 4, 6, 7, 3], [2, 6]], 0, [])
    entry = broadcast._pending[_REQUEST_ID]

    units = [
        (layer, idx.tolist(), nbytes)
        for layer, idx, nbytes in broadcast._plan_units(entry)
    ]

    assert units == [
        (0, [1, 4], 2 * _ROW_BYTES),
        (1, [1, 4], 2 * _ROW_BYTES),
        (0, [6, 7], 2 * _ROW_BYTES),
        (1, [6, 7], 2 * _ROW_BYTES),
        (0, [3], _ROW_BYTES),
        (1, [3], _ROW_BYTES),
        (2, [2, 6], 2 * _ROW_BYTES),
    ]


def _unchanged(layers: list[torch.Tensor]) -> None:
    """Leave the layers as they are."""


def _two_dimensional(layers: list[torch.Tensor]) -> None:
    layers[0] = torch.randn(_NUM_BLOCKS, _TOKENS_PER_BLOCK)


def _empty_rows(layers: list[torch.Tensor]) -> None:
    layers[0] = torch.empty(_NUM_BLOCKS, _TOKENS_PER_BLOCK, 0, 3)


def _wider_rows(layers: list[torch.Tensor]) -> None:
    layers[1] = torch.randn(_NUM_BLOCKS, _TOKENS_PER_BLOCK, 2, 4)


def _other_dtype(layers: list[torch.Tensor]) -> None:
    layers[1] = layers[1].double()


@pytest.mark.parametrize(
    ("groups", "change", "reason"),
    [
        pytest.param((), _unchanged, "no engine group metadata", id="no-groups"),
        pytest.param(
            (EngineGroupInfo(engine_group_id=0),),
            _unchanged,
            "engine group 0 has no layers",
            id="no-layers",
        ),
        pytest.param(
            (EngineGroupInfo(engine_group_id=0, layer_indices=(_LAYERS,)),),
            _unchanged,
            f"layer {_LAYERS} is outside the registered KV caches",
            id="layer-too-far",
        ),
        pytest.param(
            (EngineGroupInfo(engine_group_id=0, layer_indices=(-1,)),),
            _unchanged,
            "layer -1 is outside the registered KV caches",
            id="negative-layer",
        ),
        pytest.param(
            _GROUPS[:1],
            _two_dimensional,
            "KV tensor 0 has 2 dimensions",
            id="two-dimensional",
        ),
        pytest.param(
            _GROUPS[:1],
            _empty_rows,
            "KV tensor 0 has empty block rows",
            id="empty-rows",
        ),
        pytest.param(
            (
                EngineGroupInfo(
                    engine_group_id=0,
                    layer_indices=(0, 1),
                    tokens_per_block=2 * _TOKENS_PER_BLOCK,
                ),
            ),
            _unchanged,
            f"KV tensor 0 has {_TOKENS_PER_BLOCK} tokens per block",
            id="other-block-size",
        ),
        pytest.param(_GROUPS[:1], _wider_rows, "differ in layout", id="wider-rows"),
        pytest.param(_GROUPS[:1], _other_dtype, "differ in layout", id="other-dtype"),
    ],
)
def test_layout_issue_names_the_problem(
    groups: tuple[EngineGroupInfo, ...],
    change: Callable[[list[torch.Tensor]], None],
    reason: str,
) -> None:
    """Every layout the broadcast cannot address is refused with its reason."""
    layers = _kv_layers()
    change(layers)

    assert reason in (tp_broadcast_layout_issue(layers, groups) or "")


def test_the_broadcast_refuses_an_unsupported_layout() -> None:
    """Building the broadcast for an unsupported layout fails."""
    with pytest.raises(ValueError, match="has no layers"):
        TPRetrieveBroadcast(
            _RankGroup(FakeBroadcastGroup(world_size=1), 0),
            _kv_layers(),
            (EngineGroupInfo(engine_group_id=0),),
            is_root=True,
        )


@pytest.mark.parametrize("tokens_per_block", [0, _TOKENS_PER_BLOCK])
def test_layout_issue_is_empty_for_a_supported_layout(
    tokens_per_block: int,
) -> None:
    """Layers of a group that share one layout are accepted."""
    groups = (
        EngineGroupInfo(
            engine_group_id=0, layer_indices=(0, 1), tokens_per_block=tokens_per_block
        ),
    )

    assert tp_broadcast_layout_issue(_kv_layers(), groups) is None


def test_create_broadcast_group_is_none_without_vllm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without vLLM's distributed module there is no group to broadcast in."""
    monkeypatch.setitem(sys.modules, "vllm.distributed", None)

    assert create_broadcast_group() is None


def test_create_broadcast_group_is_none_before_vllm_has_a_tp_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ranks of the group are those of vLLM's tensor-parallel group."""
    pytest.importorskip("vllm.distributed")

    def uninitialized() -> None:
        raise AssertionError("tensor model parallel group is not initialized")

    monkeypatch.setattr("vllm.distributed.get_tp_group", uninitialized)

    assert create_broadcast_group() is None


def test_create_broadcast_group_makes_a_sibling_of_the_tp_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The group has the ranks of the TP group and a communicator of its own.

    vLLM runs the collectives of the model, CUDA graphs included, on the
    communicator of the tensor-parallel group. The broadcast must not share
    that communicator, so it takes the sibling group that vLLM makes for it.
    """
    pytest.importorskip("vllm.distributed")
    tp_group: MagicMock = MagicMock()
    tp_group.ranks = [3, 1, 2, 0]
    sibling: MagicMock = MagicMock(name="sibling_device_group")
    tp_group.make_sibling_device_group.return_value = sibling
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: tp_group)

    group = create_broadcast_group()

    assert group is not None
    assert group.world_size == 4
    tp_group.make_sibling_device_group.assert_called_once_with(
        group_desc="lmcache_tp_retrieve_broadcast"
    )

    # torch.distributed names the source of a broadcast by its global rank.
    calls: list[tuple[int, object]] = []

    def record(input_: torch.Tensor, src: int, group: object) -> None:
        calls.append((src, group))

    monkeypatch.setattr(torch.distributed, "broadcast", record)
    tensor = torch.zeros(2)

    assert group.broadcast(tensor, src=0) is tensor
    group.broadcast(tensor, src=2)
    assert calls == [(3, sibling), (2, sibling)]
