# SPDX-License-Identifier: Apache-2.0
"""Worker-adapter tests for the TP broadcast of replicated-KV retrieves.

The request client and the transfer context are stubbed, and the broadcast's
communication group is a fake that records what the root broadcasts and
replays it to a peer, so no GPU or LMCache server is needed. The broadcast
protocol itself is covered by ``test_tp_retrieve_broadcast.py``; these tests
check that the adapter routes each rank's retrieves through it and reports
every retrieve exactly once.
"""

# Standard
from collections.abc import Callable, Sequence
from unittest.mock import MagicMock
import logging

# Third Party
import pytest
import torch

pytest.importorskip("vllm", reason="the MP adapter imports vLLM at module top")

# First Party
from lmcache.integration.vllm import lmcache_mp_connector as connector_mod  # noqa: E402
from lmcache.integration.vllm import vllm_multi_process_adapter as adapter_mod  # noqa: E402
from lmcache.integration.vllm.tp_retrieve_broadcast import (  # noqa: E402
    BroadcastGroup,
    TPRetrieveBroadcast,
)
from lmcache.integration.vllm.vllm_multi_process_adapter import (  # noqa: E402
    LMCacheMPWorkerAdapter,
    LoadStoreOp,
    ParallelStrategy,
)
from lmcache.v1.client.worker_transfer import (  # noqa: E402
    EngineDrivenTransferContext,
    LMCacheDrivenTransferContext,
    TransferContext,
)
from lmcache.v1.common.custom_types import IPCCacheServerKey  # noqa: E402
from lmcache.v1.common.group_view import EngineGroupInfo  # noqa: E402
from lmcache.v1.common.token_codec import pack_token_ids  # noqa: E402
from lmcache.v1.transport.request_client import RequestClient  # noqa: E402

_Broadcast = tuple[tuple[int, ...], torch.dtype, torch.Tensor]


class _TapeBroadcastGroup:
    """Records what the root broadcasts, for a peer to replay later."""

    def __init__(self, world_size: int = 2) -> None:
        self.world_size = world_size
        self.tape: list[_Broadcast] = []

    def broadcast(self, input_: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Keep a copy of what the root broadcasts."""
        self.tape.append((tuple(input_.shape), input_.dtype, input_.clone()))
        return input_


class _ReplayBroadcastGroup:
    """Feeds a peer what the root broadcast, one collective at a time."""

    world_size = 2

    def __init__(self, tape: Sequence[_Broadcast]) -> None:
        self._tape = tape
        self._next = 0

    def broadcast(self, input_: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Overwrite the peer's buffer with what the root broadcast."""
        shape, dtype, payload = self._tape[self._next]
        self._next += 1
        if tuple(input_.shape) != shape or input_.dtype != dtype:
            raise AssertionError(
                f"the root broadcast {shape} {dtype} but this rank expected "
                f"{tuple(input_.shape)} {input_.dtype}"
            )
        return input_.copy_(payload)


class _CountingGroupFactory:
    """A replacement for ``create_broadcast_group`` that counts its calls."""

    def __init__(self) -> None:
        self.calls = 0
        self.group = _TapeBroadcastGroup()

    def __call__(self) -> BroadcastGroup:
        self.calls += 1
        return self.group


class _Future:
    """A retrieve future in a fixed state."""

    def __init__(self, done: bool, ok: bool = True) -> None:
        self.done = done
        self.ok = ok

    def query(self) -> bool:
        """Whether the retrieve has completed."""
        return self.done

    def result(self, timeout: int = 0) -> bool:
        """Whether the retrieved KV is complete."""
        return self.ok


def _tp_strategy(
    *,
    vllm_world_size: int = 2,
    vllm_worker_id: int = 0,
    tp_size: int = 2,
    pp_size: int = 1,
    n_servers: int = 1,
    dcp_size: int = 1,
    enable_dp_attention: bool = False,
) -> ParallelStrategy:
    """A parallel strategy for a TP group of ``tp_size`` ranks on this worker."""
    return ParallelStrategy(
        vllm_world_size=vllm_world_size,
        vllm_worker_id=vllm_worker_id,
        tp_size=tp_size,
        pp_size=pp_size,
        n_servers=n_servers,
        dcp_size=dcp_size,
        enable_dp_attention=enable_dp_attention,
    )


def _make_adapter(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rank: int = 0,
    tp_size: int = 2,
    strategy: ParallelStrategy | None = None,
    groups: Sequence[EngineGroupInfo] | None = None,
    kv_caches: dict[str, torch.Tensor] | None = None,
    context_kind: type[TransferContext] = LMCacheDrivenTransferContext,
    group_factory: Callable[[], BroadcastGroup | None] = _TapeBroadcastGroup,
    tp_broadcast: bool = True,
    register: bool = True,
) -> tuple[LMCacheMPWorkerAdapter, MagicMock]:
    """Build a worker adapter whose RPCs and KV transfers are stubbed.

    Args:
        monkeypatch: pytest's patcher.
        rank: this worker's position in the TP group.
        tp_size: size of the engine's TP group.
        strategy: parallel strategy, overriding ``rank`` and ``tp_size``.
        groups: KV cache groups the engine reports.
        kv_caches: KV tensors keyed by layer; one 16-token block per row.
        context_kind: class the stubbed transfer context impersonates.
        group_factory: replacement for ``create_broadcast_group``.
        tp_broadcast: whether ``lmcache.mp.tp_broadcast_retrieve`` is enabled.
        register: whether to register the KV caches, which joins the broadcast.

    Returns:
        The adapter and its stubbed transfer context.
    """
    if strategy is None:
        strategy = _tp_strategy(
            vllm_world_size=tp_size, vllm_worker_id=rank, tp_size=tp_size
        )
    if groups is None:
        groups = (EngineGroupInfo(0, (0,), tokens_per_block=16, tp_replicas=tp_size),)
    if kv_caches is None:
        kv_caches = {"layer_0": torch.zeros(4, 16, 2, 1)}

    client = MagicMock(name="req_client", spec=RequestClient)
    future = MagicMock(name="future")
    future.result.return_value = None
    for name, method in RequestClient.__dict__.items():
        if not name.startswith("_") and name != "close" and callable(method):
            getattr(client, name).return_value = future
    client.get_experimental.return_value = MagicMock(name="experimental")
    client.get_experimental.return_value.result.return_value = []
    factory = MagicMock(name="request_client_factory")
    factory.create.return_value = client
    monkeypatch.setattr(adapter_mod, "RequestClientFactory", factory)
    monkeypatch.setattr(adapter_mod, "get_lmcache_chunk_size", lambda *a, **kw: 256)
    monkeypatch.setattr(
        adapter_mod, "HeartbeatThread", MagicMock(name="HeartbeatThread")
    )
    transfer_ctx = MagicMock(name="transfer_ctx", spec=context_kind)
    monkeypatch.setattr(
        adapter_mod, "create_transfer_context", lambda *a, **kw: transfer_ctx
    )
    monkeypatch.setattr(adapter_mod, "create_broadcast_group", group_factory)

    extra_config = {"lmcache.mp.tp_broadcast_retrieve": True} if tp_broadcast else None
    adapter = LMCacheMPWorkerAdapter(
        server_url="tcp://127.0.0.1:0",
        context=None,
        model_name="test-model",
        vllm_block_size=16,
        parallel_strategy=strategy,
        mq_timeout=5.0,
        extra_config=extra_config,
    )
    if register:
        adapter.register_kv_caches(kv_caches, groups, layout_hints={})
    return adapter, transfer_ctx


def _retrieve_op() -> LoadStoreOp:
    """A retrieve of engine blocks 1 and 2, i.e. tokens 0 to 31."""
    return LoadStoreOp(
        token_bytes=pack_token_ids(range(32)), block_ids=[[1, 2]], start=0, end=32
    )


def _submit_retrieve(adapter: LMCacheMPWorkerAdapter, request_id: str = "req") -> None:
    """Submit one retrieve to the adapter."""
    adapter.submit_retrieve_request(request_id, _retrieve_op(), None)  # type: ignore[arg-type]


####
# Joining the TP broadcast
####


def test_tp_broadcast_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, transfer_ctx = _make_adapter(monkeypatch, tp_broadcast=False)
    assert adapter._tp_broadcast is None

    _submit_retrieve(adapter)

    transfer_ctx.submit_retrieve.assert_called_once()
    transfer_ctx.submit_lock_only_retrieve.assert_not_called()
    assert set(adapter.retrieve_futures) == {"req"}


@pytest.mark.parametrize("rank", [0, 1])
def test_eligible_worker_joins_the_tp_broadcast(
    monkeypatch: pytest.MonkeyPatch, rank: int, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        adapter, _ = _make_adapter(monkeypatch, rank=rank)

    broadcast = adapter._tp_broadcast
    assert broadcast is not None
    assert broadcast.is_root == (rank == 0)
    assert "Retrieves are broadcast over a dedicated communication group" in caplog.text
    assert ("this worker copies and broadcasts the KV" in caplog.text) == (rank == 0)


_AdapterFactory = Callable[
    [pytest.MonkeyPatch], tuple[LMCacheMPWorkerAdapter, MagicMock]
]


@pytest.mark.parametrize(
    ("make", "reason", "config_allows"),
    [
        pytest.param(
            lambda mp: _make_adapter(mp, strategy=_tp_strategy(n_servers=2)),
            "it needs a single LMCache server and no pipeline stages",
            False,
            id="two-servers",
        ),
        pytest.param(
            lambda mp: _make_adapter(mp, strategy=_tp_strategy(pp_size=2)),
            "it needs a single LMCache server and no pipeline stages",
            False,
            id="pipeline",
        ),
        pytest.param(
            lambda mp: _make_adapter(mp, strategy=_tp_strategy(dcp_size=2)),
            "the KV cache is not replicated across the whole TP group",
            False,
            id="dcp",
        ),
        pytest.param(
            lambda mp: _make_adapter(
                mp, strategy=_tp_strategy(enable_dp_attention=True)
            ),
            "the KV cache is not replicated across the whole TP group",
            False,
            id="dp-attention",
        ),
        pytest.param(
            lambda mp: _make_adapter(mp, tp_size=1),
            "the TP group has a single rank",
            False,
            id="single-rank",
        ),
        pytest.param(
            lambda mp: _make_adapter(mp, groups=()),
            "the engine reported no KV cache groups",
            True,
            id="no-groups",
        ),
        pytest.param(
            lambda mp: _make_adapter(
                mp,
                groups=(EngineGroupInfo(0, (0,), tokens_per_block=16, tp_replicas=1),),
            ),
            "KV cache group 0 is not full-attention KV replicated by every TP rank",
            True,
            id="replicated-subgroup",
        ),
        pytest.param(
            lambda mp: _make_adapter(mp, context_kind=EngineDrivenTransferContext),
            "the worker, not the LMCache server, copies the KV",
            True,
            id="engine-driven",
        ),
        pytest.param(
            lambda mp: _make_adapter(mp, group_factory=lambda: None),
            "the broadcast's communication group could not be created",
            True,
            id="no-broadcast-group",
        ),
        pytest.param(
            lambda mp: _make_adapter(mp, group_factory=lambda: _TapeBroadcastGroup(4)),
            "the communication group does not match the KV caches' TP size",
            True,
            id="broadcast-group-size",
        ),
        pytest.param(
            lambda mp: _make_adapter(
                mp, kv_caches={"layer_0": torch.zeros(4, 8, 2, 1)}
            ),
            "KV tensor 0 has 8 tokens per block",
            True,
            id="layout",
        ),
    ],
)
def test_ineligible_worker_retrieves_on_every_rank(
    make: _AdapterFactory,
    reason: str,
    config_allows: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    adapter, transfer_ctx = make(monkeypatch)

    assert "lmcache.mp.tp_broadcast_retrieve is enabled" in caplog.text
    assert reason in caplog.text
    assert adapter._tp_broadcast is None
    # The parallel configuration alone decides whether vLLM may poll this
    # worker for finished transfers: the KV caches are not known when vLLM asks.
    assert adapter.broadcasts_retrieves is config_allows

    _submit_retrieve(adapter)

    transfer_ctx.submit_retrieve.assert_called_once()
    if isinstance(transfer_ctx, LMCacheDrivenTransferContext):
        transfer_ctx.submit_lock_only_retrieve.assert_not_called()
    assert set(adapter.retrieve_futures) == {"req"}


####
# Submitting retrieves
####


def test_root_submits_the_copying_retrieve(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, transfer_ctx = _make_adapter(monkeypatch)
    future = _Future(done=False)
    transfer_ctx.submit_retrieve.return_value = future

    _submit_retrieve(adapter)

    transfer_ctx.submit_lock_only_retrieve.assert_not_called()
    call = transfer_ctx.submit_retrieve.call_args
    assert call.args[0] == "req"
    assert call.args[2] is adapter.kv_caches
    assert call.args[3] == [[1, 2]]
    assert call.args[4] is None
    assert call.args[5] == 16
    assert call.kwargs == {"skip_first_n_tokens": 0}
    assert adapter.retrieve_futures == {"req": (future, [1, 2])}
    assert adapter._tp_broadcast is not None
    assert adapter._tp_broadcast.holds("req")


def test_peer_only_releases_the_read_locks_of_its_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, root_ctx = _make_adapter(monkeypatch, rank=0)
    root.submit_retrieve_request("req", _retrieve_op(), None)
    peer, peer_ctx = _make_adapter(monkeypatch, rank=1)

    peer.submit_retrieve_request("req", _retrieve_op(), None)

    peer_ctx.submit_retrieve.assert_not_called()
    peer_ctx.submit_lock_only_retrieve.assert_called_once()
    assert peer.retrieve_futures == {}
    root_key = root_ctx.submit_retrieve.call_args.args[1]
    peer_key = peer_ctx.submit_lock_only_retrieve.call_args.args[0]
    assert isinstance(peer_key, IPCCacheServerKey)
    # Each rank keys the server by its own worker id; the objects match.
    assert (root_key.worker_id, peer_key.worker_id) == (0, 1)
    assert peer_key.token_bytes == root_key.token_bytes
    assert (peer_key.start, peer_key.end, peer_key.request_id) == (
        root_key.start,
        root_key.end,
        root_key.request_id,
    )


def test_unhealthy_peer_leaves_its_retrieve_to_the_broadcast_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_kv = torch.arange(128, dtype=torch.float32).reshape(4, 16, 2, 1)
    peer_kv = torch.zeros(4, 16, 2, 1)
    tape = _TapeBroadcastGroup()
    root, root_ctx = _make_adapter(
        monkeypatch, kv_caches={"layer_0": root_kv}, group_factory=lambda: tape
    )
    root_ctx.submit_retrieve.return_value = _Future(done=True)
    root.submit_retrieve_request("req", _retrieve_op(), None)
    peer, peer_ctx = _make_adapter(
        monkeypatch,
        rank=1,
        kv_caches={"layer_0": peer_kv},
        group_factory=lambda: _ReplayBroadcastGroup(tape.tape),
    )
    peer._health_event.clear()
    peer.submit_retrieve_request("req", _retrieve_op(), None)

    peer_ctx.submit_lock_only_retrieve.assert_not_called()
    # This rank drops nothing on its own: the broadcast reports the retrieve
    # on every rank in the same step.
    assert peer._dropped_retrieves == set()
    assert peer.error_block_ids == set()
    assert peer._failed_request_ids == set()

    # Its KV still arrives from the root.
    assert root.get_finished(set()) == (set(), {"req"})
    assert peer.get_finished(set()) == (set(), {"req"})
    assert torch.equal(peer_kv[1:3], root_kv[1:3])
    assert peer.error_block_ids == set()
    assert peer.get_finished(set()) == (set(), set())


####
# Reporting retrieves
####


def test_unhealthy_root_fails_the_retrieve_on_every_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tape = _TapeBroadcastGroup()
    root, _ = _make_adapter(monkeypatch, group_factory=lambda: tape)
    root._health_event.clear()
    root.submit_retrieve_request("req", _retrieve_op(), None)
    peer, _ = _make_adapter(
        monkeypatch, rank=1, group_factory=lambda: _ReplayBroadcastGroup(tape.tape)
    )
    peer.submit_retrieve_request("req", _retrieve_op(), None)

    # The root's get_finished broadcasts first; the peer replays it.
    for adapter in (root, peer):
        assert adapter.get_finished(set()) == (set(), {"req"})
        assert adapter.error_block_ids == {1, 2}
        assert adapter._failed_request_ids == {"req"}
        assert adapter.get_finished(set()) == (set(), set())


def test_failed_root_retrieve_fails_on_every_rank(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    tape = _TapeBroadcastGroup()
    root, root_ctx = _make_adapter(monkeypatch, group_factory=lambda: tape)
    root_ctx.submit_retrieve.return_value = _Future(done=True, ok=False)
    root.submit_retrieve_request("req", _retrieve_op(), None)
    peer, _ = _make_adapter(
        monkeypatch, rank=1, group_factory=lambda: _ReplayBroadcastGroup(tape.tape)
    )
    peer.submit_retrieve_request("req", _retrieve_op(), None)

    for adapter in (root, peer):
        assert adapter.get_finished(set()) == (set(), {"req"})
        assert adapter.error_block_ids == {1, 2}
        assert adapter._failed_request_ids == {"req"}

    assert "on the broadcast group" in caplog.text


def test_held_retrieve_is_reported_only_once_the_broadcast_resolves_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, transfer_ctx = _make_adapter(monkeypatch)
    future = _Future(done=False)
    transfer_ctx.submit_retrieve.return_value = future
    _submit_retrieve(adapter)

    # A step without a forward pass calls get_finished only, so the drain
    # must not wait for wait_for_save.
    assert adapter.get_finished(set()) == (set(), set())
    assert set(adapter.retrieve_futures) == {"req"}

    future.done = True
    assert adapter.get_finished(set()) == (set(), {"req"})
    assert adapter.retrieve_futures == {}
    assert adapter.get_finished(set()) == (set(), set())


def test_retrieves_resolve_in_the_same_step_on_every_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_kv = torch.arange(128, dtype=torch.float32).reshape(4, 16, 2, 1)
    peer_kv = torch.zeros(4, 16, 2, 1)
    tape = _TapeBroadcastGroup()
    root, root_ctx = _make_adapter(
        monkeypatch, kv_caches={"layer_0": root_kv}, group_factory=lambda: tape
    )
    root_ctx.submit_retrieve.return_value = _Future(done=True)
    root.submit_retrieve_request("req", _retrieve_op(), None)
    peer, _ = _make_adapter(
        monkeypatch,
        rank=1,
        kv_caches={"layer_0": peer_kv},
        group_factory=lambda: _ReplayBroadcastGroup(tape.tape),
    )
    peer.submit_retrieve_request("req", _retrieve_op(), None)

    # Every rank reports the retrieve in the step that drained it, exactly once.
    assert root.get_finished(set()) == (set(), {"req"})
    assert peer.get_finished(set()) == (set(), {"req"})
    assert torch.equal(peer_kv[1:3], root_kv[1:3])
    assert not peer_kv[[0, 3]].any()
    assert root.get_finished(set()) == (set(), set())
    assert peer.get_finished(set()) == (set(), set())


def test_pending_retrieve_resolves_through_get_finished_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only ``get_finished`` runs in a step without a forward pass.

    The drain there must keep the ranks in step while the root's retrieve is
    pending, and resolve the retrieve on every rank in the same step.
    """
    tape = _TapeBroadcastGroup()
    root, root_ctx = _make_adapter(monkeypatch, group_factory=lambda: tape)
    future = _Future(done=False)
    root_ctx.submit_retrieve.return_value = future
    root.submit_retrieve_request("req", _retrieve_op(), None)
    peer, _ = _make_adapter(
        monkeypatch, rank=1, group_factory=lambda: _ReplayBroadcastGroup(tape.tape)
    )
    peer.submit_retrieve_request("req", _retrieve_op(), None)

    # Step 1: the root's retrieve is still copying. Both ranks drain and wait.
    assert root.get_finished(set()) == (set(), set())
    assert peer.get_finished(set()) == (set(), set())

    # Step 2: the root's retrieve has completed.
    future.done = True
    assert root.get_finished(set()) == (set(), {"req"})
    assert peer.get_finished(set()) == (set(), {"req"})
    assert root.get_finished(set()) == (set(), set())
    assert peer.get_finished(set()) == (set(), set())


def test_drain_passes_the_worker_health_to_the_broadcast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _ = _make_adapter(monkeypatch)
    broadcast = MagicMock(spec=TPRetrieveBroadcast)
    adapter._tp_broadcast = broadcast

    assert adapter.get_finished(set()) == (set(), set())
    broadcast.drain.assert_called_once_with(True)

    adapter._health_event.clear()
    assert adapter.get_finished(set()) == (set(), set())
    broadcast.drain.assert_called_with(False)


def test_lazy_offload_get_finished_reports_broadcast_retrieves_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, transfer_ctx = _make_adapter(monkeypatch)
    adapter.lazy_offload = True
    future = _Future(done=False)
    transfer_ctx.submit_retrieve.return_value = future
    _submit_retrieve(adapter)
    assert adapter.get_finished_with_lazy_offload() == (None, set())

    future.done = True

    assert adapter.get_finished_with_lazy_offload() == (None, {"req"})
    assert adapter.get_finished_with_lazy_offload() == (None, set())


####
# Registering the KV caches
####


def test_unregister_drops_the_broadcast_and_restore_rebuilds_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _CountingGroupFactory()
    adapter, _ = _make_adapter(monkeypatch, rank=1, group_factory=factory)
    first = adapter._tp_broadcast
    group = adapter._broadcast_group

    adapter.unregister_kv_caches()
    assert adapter._tp_broadcast is None

    adapter.restore_kv_caches()
    second = adapter._tp_broadcast
    assert second is not None
    assert second is not first
    assert not second.is_root
    # The restore runs at a different time on each rank, so it reuses the group
    # that the registration made instead of creating one.
    assert adapter._broadcast_group is group
    assert factory.calls == 1


def test_re_registration_keeps_the_broadcast_and_its_pending_retrieves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _CountingGroupFactory()
    adapter, transfer_ctx = _make_adapter(monkeypatch, group_factory=factory)
    broadcast = adapter._tp_broadcast
    assert broadcast is not None
    transfer_ctx.submit_retrieve.return_value = _Future(done=False)
    _submit_retrieve(adapter)

    # The heartbeat re-registers the KV caches after the server recovers.
    assert adapter._send_register_kv_caches_request(adapter.kv_caches) is True

    assert adapter._tp_broadcast is broadcast
    assert broadcast.holds("req")
    assert set(adapter.retrieve_futures) == {"req"}
    # A re-registration runs at a different time on each rank, so it must not
    # create a communication group again.
    assert factory.calls == 1


_GroupAdapterFactory = Callable[
    [pytest.MonkeyPatch, _CountingGroupFactory],
    tuple[LMCacheMPWorkerAdapter, MagicMock],
]


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(
            lambda mp, factory: _make_adapter(mp, rank=0, group_factory=factory),
            id="root",
        ),
        pytest.param(
            lambda mp, factory: _make_adapter(mp, rank=1, group_factory=factory),
            id="peer",
        ),
        pytest.param(
            lambda mp, factory: _make_adapter(mp, groups=(), group_factory=factory),
            id="no-kv-cache-groups",
        ),
    ],
)
def test_broadcast_group_is_created_when_the_kv_caches_are_registered(
    make: _GroupAdapterFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Creating the group takes every rank at once.

    Every rank registers its KV caches at the same point of its start-up, so
    the group is made there. The parallel configuration alone decides whether
    it is made: the KV cache groups are known only afterwards, and a group
    without a broadcast is harmless.
    """
    factory = _CountingGroupFactory()
    adapter, _ = make(monkeypatch, factory)

    assert factory.calls == 1
    assert adapter._broadcast_group is factory.group


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(
            lambda mp, factory: _make_adapter(
                mp, tp_broadcast=False, group_factory=factory
            ),
            id="flag-off",
        ),
        pytest.param(
            lambda mp, factory: _make_adapter(
                mp, strategy=_tp_strategy(n_servers=2), group_factory=factory
            ),
            id="two-servers",
        ),
        pytest.param(
            lambda mp, factory: _make_adapter(
                mp, register=False, group_factory=factory
            ),
            id="kv-caches-not-registered",
        ),
    ],
)
def test_broadcast_group_is_not_created_unless_the_worker_may_broadcast(
    make: _GroupAdapterFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No rank creates the group unless the configuration lets every rank do so."""
    factory = _CountingGroupFactory()
    adapter, _ = make(monkeypatch, factory)

    assert factory.calls == 0
    assert adapter._broadcast_group is None


def test_deferred_registration_creates_the_broadcast_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """vLLM 0.35 and later register the KV caches once they are allocated."""
    factory = _CountingGroupFactory()
    adapter, _ = _make_adapter(monkeypatch, register=False, group_factory=factory)
    assert adapter._broadcast_group is None

    adapter.register_kv_caches(
        {"layer_0": torch.zeros(4, 16, 2, 1)},
        (EngineGroupInfo(0, (0,), tokens_per_block=16, tp_replicas=2),),
        layout_hints={},
    )

    assert factory.calls == 1
    assert adapter._broadcast_group is factory.group
    assert adapter._tp_broadcast is not None


####
# vLLM's polling between steps
####


def test_broadcasting_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, _ = _make_adapter(monkeypatch, tp_broadcast=False, register=False)
    assert adapter.broadcasts_retrieves is False


@pytest.mark.parametrize("rank", [0, 1])
def test_broadcasting_is_decided_before_the_kv_caches_are_registered(
    monkeypatch: pytest.MonkeyPatch, rank: int
) -> None:
    """vLLM asks whether it may poll the worker right after ``register_kv_caches``.

    On a vLLM that defers the registration to ``on_kv_cache_ready``, the worker
    has no KV caches at that point, so only the parallel configuration answers.
    """
    adapter, _ = _make_adapter(monkeypatch, rank=rank, register=False)
    assert adapter.broadcasts_retrieves is True
    assert adapter._tp_broadcast is None
    assert adapter._broadcast_group is None


def _connector(
    worker_adapter: LMCacheMPWorkerAdapter | None,
    role: connector_mod.KVConnectorRole = connector_mod.KVConnectorRole.WORKER,
) -> connector_mod.LMCacheMPConnector:
    """Build a connector with only what ``supports_transfer_polling`` reads."""
    connector = connector_mod.LMCacheMPConnector.__new__(
        connector_mod.LMCacheMPConnector
    )
    connector._role = role
    if worker_adapter is not None:
        connector.worker_adapter = worker_adapter
    return connector


def test_connector_opts_a_broadcasting_worker_out_of_polling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The broadcast's collectives must not be issued at rank-local poll times."""
    adapter, _ = _make_adapter(monkeypatch)
    assert _connector(adapter).supports_transfer_polling is False


def test_connector_keeps_polling_a_worker_that_retrieves_on_every_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _ = _make_adapter(monkeypatch, tp_size=1)
    assert _connector(adapter).supports_transfer_polling is True


def test_connector_keeps_polling_a_worker_with_the_broadcast_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _ = _make_adapter(monkeypatch, tp_broadcast=False)
    assert _connector(adapter).supports_transfer_polling is True


def test_connector_keeps_polling_the_scheduler_role() -> None:
    """The scheduler role has no worker adapter to ask."""
    connector = _connector(None, connector_mod.KVConnectorRole.SCHEDULER)

    assert connector.supports_transfer_polling is True
