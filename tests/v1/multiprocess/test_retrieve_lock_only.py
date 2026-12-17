# SPDX-License-Identifier: Apache-2.0
"""Tests for the lock-only retrieve mode in ``lmcache_driven_transfer``.

A TP rank whose KV is replicated by another rank's retrieve (MLA models hold
the same KV on every TP rank) sends RETRIEVE with ``RetrieveMode.LOCK_ONLY``:
the server skips the host read and the H2D copy and only returns the read
locks that the lookup reserved for that rank.
"""

# Standard
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TypeVar, cast
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.client import worker_transfer
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.common.custom_types import (
    IPCCacheServerKey,
    RetrieveMode,
)
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as mod
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    ContextEntry,
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.transport.futures import DeviceMessagingFuture, MessagingFuture
from lmcache.v1.transport.rpc import get_rpc_spec

# Test helpers
from tests.v1.multiprocess.modules.event_ipc_test_utils import FakeEventBackend
from tests.v1.multiprocess.transport_test_utils import (
    REQUEST_TRANSPORTS,
    RequestTransport,
    create_cache_key,
    request_server_url,
    start_lookup_request_server,
)


def _make_module(
    monkeypatch: pytest.MonkeyPatch,
    num_chunks: int,
    num_chunks_in_sw: list[int],
    group_kinds: tuple[str, ...] = (),
) -> tuple[LMCacheDrivenTransferModule, ContextEntry, MagicMock, MagicMock]:
    """Build a transfer module whose collaborators are mocks.

    Args:
        monkeypatch: Replaces the module's device-side helpers by mocks.
        num_chunks: Full chunks in every object group.
        num_chunks_in_sw: Sliding-window length of every object group.
        group_kinds: Attention kind of every object group.

    Returns:
        ``(module, entry, event_backend, ctx)``: the module, the context entry
        a retrieve is answered from, that entry's event backend, and the
        server context the module resolves keys through and releases read
        locks to.
    """
    num_object_groups = len(num_chunks_in_sw)

    module = LMCacheDrivenTransferModule.__new__(LMCacheDrivenTransferModule)

    cache_context = MagicMock()
    cache_context.kv_layer_groups_manager = SimpleNamespace(
        num_object_groups=num_object_groups,
        num_kernel_groups=num_object_groups,
        get_attn_desc=lambda: SimpleNamespace(
            num_chunks_in_sw=num_chunks_in_sw, group_kinds=tuple(group_kinds)
        ),
        object_groups=[],
    )
    cache_context.calculate_num_blocks.return_value = 1  # 1 block per chunk
    event_backend = MagicMock()
    entry = ContextEntry(
        cache_context=cache_context,
        model_name="m",
        world_size=1,
        event_backend=event_backend,
        token_hasher=TokenHasher(256),
    )
    monkeypatch.setattr(
        module, "get_and_touch_context_entry", MagicMock(return_value=entry)
    )

    # One distinct object key per (object group, chunk).
    ctx = MagicMock()
    ctx.get_read_owners.return_value = None
    ctx.resolve_obj_keys.return_value = [
        [f"g{group}c{chunk}" for chunk in range(num_chunks)]
        for group in range(num_object_groups)
    ]
    ctx.resolve_unfull_chunk_obj_keys.return_value = []
    ctx.storage_manager.unsafe_read.side_effect = _found_read
    module._ctx = ctx

    for name in (
        "downsample_and_stage_block_ids",
        "submit_callback_to_stream",
        "torch_dev",
        "Event",
    ):
        monkeypatch.setattr(mod, name, MagicMock())

    return module, entry, event_backend, ctx


def _found_read(keys, l1_owners=None):
    """Answer a storage read with every key found."""
    return list(keys), [MagicMock(get_size=MagicMock(return_value=10)) for _ in keys]


def _key(has_unfull_chunk: bool = False) -> SimpleNamespace:
    """Build a cache key stub for one chunk of the request ``req``."""
    return SimpleNamespace(
        request_id="req",
        cache_salt="salt",
        end=256,
        has_unfull_chunk=lambda chunk_size: has_unfull_chunk,
    )


# ------------------------------------------------------------------ #
#  RPC contract                                                       #
# ------------------------------------------------------------------ #


def test_retrieve_rpc_contract_takes_an_optional_mode() -> None:
    """The retrieve payload ends with the optional retrieve mode."""
    payload_types = get_rpc_spec("retrieve").payload_types
    assert len(payload_types) == 6
    assert payload_types[-1] == RetrieveMode | None


class _RetrieveHandler:
    """Record RETRIEVE calls from a request server."""

    def __init__(self) -> None:
        self.calls: list[RetrieveMode | None] = []

    @request_handler(HandlerType.BLOCKING)
    def retrieve(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        gpu_block_ids: list[list[int]],
        event_ipc_handle: bytes,
        skip_first_n_tokens: int = 0,
        mode: RetrieveMode | None = None,
    ) -> tuple[bytes, bool]:
        """Record the decoded retrieve mode."""
        self.calls.append(mode)
        return (b"", mode is RetrieveMode.LOCK_ONLY)


@pytest.mark.parametrize("request_transport", REQUEST_TRANSPORTS)
def test_retrieve_mode_request_transport(request_transport: RequestTransport) -> None:
    """RETRIEVE carries its mode, and an omitted mode arrives as None."""
    handler = _RetrieveHandler()
    server_url = request_server_url(
        request_transport,
        15587,
    )
    server = start_lookup_request_server(request_transport, server_url, handler)
    client = RequestClientFactory.create(server_url)
    try:
        key = create_cache_key(0)
        future = client.retrieve(key, 1, [[7]], b"producer", 0, RetrieveMode.LOCK_ONLY)
        assert future.result(timeout=5) == (b"", True)
        future = client.retrieve(key, 1, [[7]], b"producer", 0)
        assert future.result(timeout=5) == (b"", False)
        assert handler.calls == [RetrieveMode.LOCK_ONLY, None]
    finally:
        client.close()
        server.close()


# ------------------------------------------------------------------ #
#  Server handler                                                     #
# ------------------------------------------------------------------ #


def test_lock_only_returns_the_lookup_read_locks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lock-only retrieve releases one read lock per retained key and
    neither reads the cache nor submits device work."""
    module, entry, event_backend, ctx = _make_module(
        monkeypatch, num_chunks=5, num_chunks_in_sw=[-1, 1]
    )
    owners = {"g0c0": 1}
    ctx.get_read_owners.return_value = owners

    response = module.retrieve(_key(), 1, [], b"", mode=RetrieveMode.LOCK_ONLY)
    assert response.result() == (b"", True)

    storage_manager = ctx.storage_manager
    # Full attention keeps every chunk; the sliding-window group only its
    # last one.
    storage_manager.finish_read_prefetched.assert_called_once_with(
        ["g0c0", "g0c1", "g0c2", "g0c3", "g0c4", "g1c4"],
        read_locks=1,
        l1_owners=owners,
    )
    storage_manager.prepare_read_completion.assert_not_called()
    storage_manager.unsafe_read.assert_not_called()
    cast(MagicMock, entry.cache_context.transfer_object_group).assert_not_called()

    event_backend.create_event.assert_not_called()
    ctx.event_bus.publish.assert_not_called()
    ctx.event_bus.publish_on_stream.assert_not_called()
    cast(MagicMock, mod.Event).assert_not_called()
    cast(MagicMock, mod.downsample_and_stage_block_ids).assert_not_called()
    cast(MagicMock, mod.submit_callback_to_stream).assert_not_called()


def test_lock_only_skips_aux_groups_and_keeps_the_unfull_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The keys whose locks are returned are those the lookup locked: the
    in-window chunks of the non-aux groups and the unfull chunk."""
    module, _entry, _event_backend, ctx = _make_module(
        monkeypatch,
        num_chunks=3,
        num_chunks_in_sw=[-1, -1],
        group_kinds=("attention", "aux"),
    )
    ctx.resolve_unfull_chunk_obj_keys.return_value = ["g0u", "g1u"]

    response = module.retrieve(
        _key(has_unfull_chunk=True), 1, [], b"", mode=RetrieveMode.LOCK_ONLY
    )
    assert response.result() == (b"", True)

    ctx.storage_manager.finish_read_prefetched.assert_called_once_with(
        ["g0c0", "g0c1", "g0c2", "g0u"],
        read_locks=1,
        l1_owners=None,
    )


def test_lock_only_on_a_closed_entry_returns_no_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A closed entry answers a lock-only retrieve like an unregistered
    instance, without touching the storage manager."""
    module, entry, _event_backend, ctx = _make_module(
        monkeypatch, num_chunks=2, num_chunks_in_sw=[-1]
    )
    entry.close()

    response = module.retrieve(_key(), 1, [], b"", mode=RetrieveMode.LOCK_ONLY)
    assert response.result() == (b"", False)

    ctx.storage_manager.finish_read_prefetched.assert_not_called()


def test_lock_only_for_an_unregistered_instance_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unregistered instance ID is rejected before any key is resolved."""
    module, _entry, _event_backend, ctx = _make_module(
        monkeypatch, num_chunks=2, num_chunks_in_sw=[-1]
    )
    monkeypatch.setattr(
        module, "get_and_touch_context_entry", MagicMock(return_value=None)
    )

    response = module.retrieve(_key(), 1, [], b"", mode=RetrieveMode.LOCK_ONLY)
    assert response.result() == (b"", False)

    ctx.resolve_obj_keys.assert_not_called()
    ctx.storage_manager.finish_read_prefetched.assert_not_called()


@pytest.mark.parametrize("mode", [None, RetrieveMode.COPY])
def test_copy_mode_still_reads_and_transfers(
    monkeypatch: pytest.MonkeyPatch,
    mode: RetrieveMode | None,
) -> None:
    """An unspecified or COPY mode takes the copying retrieve path."""
    module, _entry, event_backend, ctx = _make_module(
        monkeypatch, num_chunks=2, num_chunks_in_sw=[-1]
    )

    response = module.retrieve(_key(), 1, [[1, 2]], b"producer", mode=mode)
    assert response.result() == (event_backend.export_event.return_value, True)

    storage_manager = ctx.storage_manager
    storage_manager.prepare_read_completion.assert_called_once_with(
        ["g0c0", "g0c1"], None
    )
    storage_manager.unsafe_read.assert_called_once()
    storage_manager.finish_read_prefetched.assert_not_called()


# ------------------------------------------------------------------ #
#  Worker transfer context                                            #
# ------------------------------------------------------------------ #

_T = TypeVar("_T")


def _resolved_future(result: _T) -> MessagingFuture[_T]:
    """Return a messaging future already resolved to ``result``."""
    future: MessagingFuture[_T] = MessagingFuture()
    future.set_result(result)
    return future


def _registered_transfer_context(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[worker_transfer.LMCacheDrivenTransferContext, MagicMock]:
    """Build a registered LMCache-driven context over a mock request client."""
    monkeypatch.setattr(
        worker_transfer, "get_event_ipc_backend", lambda device: FakeEventBackend()
    )
    monkeypatch.setattr(
        worker_transfer, "wrap_kv_caches", lambda kv_caches: list(kv_caches.values())
    )
    monkeypatch.setattr(
        worker_transfer,
        "kv_wrapper_fds_delivered",
        lambda wrappers, fd_channel_path, timeout: nullcontext(),
    )
    client = MagicMock()
    client.register_kv_cache.return_value = _resolved_future(True)
    context = worker_transfer.LMCacheDrivenTransferContext(
        1, client, worker_set_id="p1"
    )
    context.register(
        {"layer_0": torch.empty(1)}, "model", 1, 1, 1.0, lmcache_chunk_tokens=256
    )
    return context, client


def test_lock_only_retrieve_carries_no_blocks_and_no_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker sends no block ids and no completion event, and the
    response finishes the future without importing an event."""
    context, client = _registered_transfer_context(monkeypatch)
    client.retrieve.return_value = _resolved_future((b"", True))

    future = context.submit_lock_only_retrieve("key")

    assert isinstance(future, DeviceMessagingFuture)
    assert future.query()
    assert future.result(timeout=1) is True
    assert future.event_ is None

    arguments = (
        get_rpc_spec("retrieve")
        .signature.bind(*client.retrieve.call_args.args)
        .arguments
    )
    assert arguments["instance_id"] == 1
    assert arguments["block_ids"] == []
    assert arguments["event_ipc_handle"] == b""
    assert arguments["skip_first_n_tokens"] == 0
    assert arguments["mode"] is RetrieveMode.LOCK_ONLY


def test_lock_only_retrieve_on_an_unregistered_context_is_rejected() -> None:
    """A context that never registered has no device to answer for."""
    context = worker_transfer.LMCacheDrivenTransferContext(
        1, MagicMock(), worker_set_id="p1"
    )

    with pytest.raises(RuntimeError, match="not registered"):
        context.submit_lock_only_retrieve("key")


def test_lock_only_retrieve_on_a_closed_context_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing a registered context withdraws the device and the backend."""
    context, client = _registered_transfer_context(monkeypatch)
    context.close()

    with pytest.raises(RuntimeError, match="not registered"):
        context.submit_lock_only_retrieve("key")
    client.retrieve.assert_not_called()
