# SPDX-License-Identifier: Apache-2.0
"""Retry and lifetime contracts for a storage-backed borrowing peer."""

# Standard
from collections.abc import Iterator
from typing import NamedTuple, TypeVar
from unittest.mock import MagicMock, patch
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.transfer_channel.api import (
    TransferChannelAddress,
    TransferChannelTransferResult,
)
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.l2_adapters import gdr_peer_l2_adapter as gdr
from lmcache.v1.distributed.l2_adapters import gds_peer_l2_adapter as gds
from lmcache.v1.distributed.l2_adapters import p2p_l2_adapter as p2p
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.config import get_l2_adapter_config_class
from lmcache.v1.distributed.l2_adapters.factory import create_l2_adapter_from_registry
from lmcache.v1.distributed.memory_manager import ShadowL1MemoryManager
from lmcache.v1.distributed.p2p import P2PClient
from lmcache.v1.gpu_connector.gds_peer import GDS_PEER_BUSY
from lmcache.v1.memory_management import BorrowedMemoryObj
from lmcache.v1.transport.futures import MessagingFuture

_T = TypeVar("_T")
_KEYS = [ObjectKey(b"key", "model", 0)]
_LAYOUT = MemoryLayoutDesc([torch.Size([4096])], [torch.uint8])


def _reply(value: _T) -> MessagingFuture[_T]:
    """A peer reply already available on the polling thread."""
    future = MessagingFuture[_T]()
    future.set_result(value)
    return future


class _Reader(NamedTuple):
    adapter: L2AdapterInterface
    rpc: MagicMock
    channel: MagicMock

    def borrow(self) -> BorrowedMemoryObj:
        """Bind the lookup hit to one shadow object and consume the reservation."""
        _, objects = ShadowL1MemoryManager().allocate(_LAYOUT, 1)
        task = self.adapter.submit_load_task(_KEYS, objects)
        loaded = self.adapter.query_load_result(task)
        assert loaded is not None and loaded.popcount() == 1
        self.adapter.submit_unlock(_KEYS)
        obj = objects[0]
        assert isinstance(obj, BorrowedMemoryObj)
        return obj


@pytest.fixture
def reader() -> Iterator[_Reader]:
    """Look up one key without opening sockets or event descriptors.

    The unconfirmed-transfer test deliberately leaves its adapter unclosable.
    """
    rpc = MagicMock(spec=P2PClient)
    rpc.p2p_lookup_gds.return_value = _reply(7)
    rpc.p2p_query_lookup_results.return_value = _reply(
        [TransferChannelAddress(0, 4096)]
    )
    rpc.p2p_unlock_objects.return_value = _reply(None)
    rpc.p2p_release_read.return_value = _reply(None)
    config = get_l2_adapter_config_class("p2p_gds").from_dict(
        {
            "peer_mq_server_url": "grpc://peer:5555",
            "peer_transfer_channel_server_url": "peer:7600",
        }
    )
    with (
        patch.object(p2p, "P2PClient", return_value=rpc),
        patch.object(p2p, "create_event_notifier"),
        patch.object(p2p, "PeriodicEventNotifier"),
        patch.object(gdr, "get_transfer_channel_context") as context,
    ):
        adapter = create_l2_adapter_from_registry(config)
        task = adapter.submit_lookup_and_lock_task(_KEYS, {0: _LAYOUT})
        hits = adapter.query_lookup_and_lock_result(task)
        assert hits is not None and hits.popcount() == 1
        channel = context.return_value.get_transfer_channel_client.return_value
        yield _Reader(adapter, rpc, channel)


def test_busy_retries_prepare_only(reader: _Reader) -> None:
    """A busy reply holds no ticket. Only the successful prepare starts a DMA."""
    adapter, rpc, channel = reader
    obj = reader.borrow()
    rpc.p2p_prepare_read.side_effect = [_reply(GDS_PEER_BUSY), _reply(0)]
    channel.submit_read.return_value = 1
    channel.query_status.return_value = TransferChannelTransferResult(True, [True])
    pending = obj.read_many(7, [(obj, 0)])
    deadline = time.monotonic() + 2
    while not pending.is_finished():
        assert time.monotonic() < deadline
        time.sleep(0.001)
    assert pending.succeeded()
    channel.submit_read.assert_called_once()
    rpc.p2p_release_read.assert_called_once_with(rpc.p2p_prepare_read.call_args.args[0])
    obj.release()
    adapter.close()


def test_late_prepare_returns_its_slot(reader: _Reader) -> None:
    """A reply after timeout returns the unused ticket without submitting DMA."""
    adapter, rpc, channel = reader
    obj = reader.borrow()
    reply = MessagingFuture[int]()
    rpc.p2p_prepare_read.return_value = reply
    pending = obj.read_many(7, [(obj, 0)])
    with patch.object(gds, "time") as clock:
        clock.monotonic.return_value = time.monotonic() + 60
        assert pending.is_finished() and not pending.succeeded()
    rpc.p2p_release_read.assert_not_called()
    reply.set_result(0)
    rpc.p2p_release_read.assert_called_once_with(rpc.p2p_prepare_read.call_args.args[0])
    channel.submit_read.assert_not_called()
    obj.release()
    adapter.close()


def test_unconfirmed_submit_cannot_be_replayed(reader: _Reader) -> None:
    """Retiring a wave rechecks its reads. An unknown post must never be retried."""
    adapter, rpc, channel = reader
    obj = reader.borrow()
    rpc.p2p_prepare_read.return_value = _reply(0)
    channel.submit_read.side_effect = RuntimeError("lost transfer id")
    pending = obj.read_many(7, [(obj, 0)])
    for _ in range(2):
        with pytest.raises(RuntimeError):
            pending.is_finished()
    with patch.object(gds, "time") as clock:
        clock.monotonic.return_value = time.monotonic() + 120
        with pytest.raises(RuntimeError):
            pending.is_finished()
    channel.submit_read.assert_called_once()
    rpc.p2p_prepare_read.assert_called_once()
    rpc.p2p_release_read.assert_not_called()
    obj.release()
    with pytest.raises(RuntimeError, match="reads in flight"):
        adapter.close()
