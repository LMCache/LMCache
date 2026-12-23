# SPDX-License-Identifier: Apache-2.0
"""Opt-in two-process GDS round trip on two GPUs sharing a machine."""

# Standard
from collections.abc import Callable
from contextlib import ExitStack
from multiprocessing.connection import Connection
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
import multiprocessing
import os
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.config import parse_args, with_shadow_l1
from lmcache.v1.distributed.l2_adapters.config import get_l2_adapter_config_class
from lmcache.v1.distributed.p2p import P2PClient
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.distributed.transfer_channel import (
    delete_transfer_channel_context,
    get_transfer_channel_context,
)
from lmcache.v1.gpu_connector.gds_context import SlabDirection, get_l1_gds_context
from lmcache.v1.memory_management import BorrowedMemoryObj, GDSMemoryObject
from lmcache.v1.multiprocess.config import CoordinatorConfig, MPServerConfig, P2PConfig
from lmcache.v1.multiprocess.modules.p2p_controller import P2PController
from lmcache.v1.multiprocess.transport.grpc_impl.server_builder import (
    build_grpc_request_server,
)
from lmcache.v1.platform import torch_dev, torch_device_type
from tests.v1.distributed.utils import single_row_spec, wait_for_prefetch_result

_SIZE = 8 << 20
_LAYOUT = MemoryLayoutDesc([torch.Size([_SIZE])], [torch.uint8])
_KEYS = [ObjectKey(bytes([i]), "gds-test", 0) for i in (1, 2)]


def _write(manager: StorageManager) -> None:
    """Seed the owner through the actual GDS backend and publish after completion."""
    l1 = manager.get_l1_manager_by_tags(
        MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL)
    )
    slab = get_l1_gds_context(l1.l1_manager_id)
    reserved = l1.reserve_write(_KEYS, [False, False], _LAYOUT)
    buf = torch.empty(_SIZE, device=torch_device_type, dtype=torch.uint8)
    stream = torch_dev.Stream(device=buf.device)
    with torch_dev.stream(stream):
        slab.register_gpu_buffer(buf)
        try:
            for i, key in enumerate(_KEYS):
                obj = reserved[key][1]
                assert isinstance(obj, GDSMemoryObject)
                buf.fill_(71 + i)
                slab.transfer_async(obj, buf, SlabDirection.WRITE)
                slab.synchronize_and_check(buf.device, stream)
        finally:
            slab.deregister_gpu_buffer(buf)
    l1.finish_write(_KEYS)


def _read(manager: StorageManager, rpc_port: int, owner_port: int) -> None:
    """Fetch both keys through prefetch and check every transferred byte."""
    manager.add_l2_adapter(
        get_l2_adapter_config_class("p2p_gds").from_dict(
            {
                "peer_mq_server_url": f"grpc://127.0.0.1:{rpc_port}",
                "peer_transfer_channel_server_url": f"127.0.0.1:{owner_port}",
            }
        )
    )
    handle = manager.submit_prefetch_task(single_row_spec(_KEYS, _LAYOUT))
    result = wait_for_prefetch_result(manager, handle)
    assert result is not None and result.l2_hit_cells[0].popcount() == 2
    keys, objs = manager.unsafe_read(_KEYS, l1_owners=result.l1_owners)
    assert keys == _KEYS
    a, b = objs
    assert isinstance(a, BorrowedMemoryObj) and isinstance(b, BorrowedMemoryObj)
    channel = get_transfer_channel_context()
    buf = torch.empty(2 * _SIZE, device=torch_device_type, dtype=torch.uint8)
    region = channel.register_memory_region(
        buf.data_ptr(), buf.numel(), buf.device.index
    )
    pending = a.read_many(region, [(a, _SIZE), (b, 0)])
    deadline = time.monotonic() + 60
    while not pending.is_finished():
        assert time.monotonic() < deadline
        time.sleep(0.001)
    try:
        assert pending.succeeded()
        assert torch.all(buf[:_SIZE] == 72)
        assert torch.all(buf[_SIZE:] == 71)
    finally:
        channel.deregister_memory_region(region)
        manager.finish_read(keys, l1_owners=result.l1_owners)


def _node(
    root: str, port: int, owner_port: int, rpc_port: int, pipe: Connection
) -> None:
    """Run an isolated peer with direct discovery of its loopback endpoint."""
    with ExitStack() as stack:
        path = stack.enter_context(TemporaryDirectory(dir=root))
        backend = os.getenv("LMCACHE_GDS_TEST_BACKEND", "auto")
        cfg = parse_args(
            [
                "--eviction-policy",
                "LRU",
                "--l1-size-gb",
                "1",
                "--gds-l1-path",
                path,
                "--gds-l1-backend",
                backend,
            ]
        )
        stack.callback(delete_transfer_channel_context)
        manager = StorageManager(with_shadow_l1(cfg, MemorySegment.GDS))
        stack.callback(manager.close)
        if backend != "auto":
            local = manager.get_l1_manager_by_tags(
                MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL)
            )
            assert get_l1_gds_context(local.l1_manager_id).backend.name == backend
        stack.enter_context(
            patch(
                "lmcache.v1.multiprocess.modules.p2p_controller.create_periodic_thread"
            )
        )
        controller = P2PController(
            MagicMock(storage_manager=manager),
            P2PConfig(advertise_url=f"127.0.0.1:{port}"),
            CoordinatorConfig(),
            str(port),
        )
        stack.callback(controller.close)
        if port == owner_port:
            _write(manager)
            server = build_grpc_request_server(
                [controller],
                MPServerConfig(host="127.0.0.1", port=rpc_port),
                rpc_client=P2PClient,
            )
            server.start()
            stack.callback(server.close, wait=True)
            pipe.send("ready")
            assert pipe.poll(180) and pipe.recv() == "done"
        else:
            _read(manager, rpc_port, owner_port)


def test_two_gpu_gds_peer_read(
    unused_tcp_port_factory: Callable[[], int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run only with an explicit GDS volume and two visible GPUs."""
    root = os.getenv("LMCACHE_GDS_TEST_DIR")
    if not root or not torch_dev.is_available() or torch_dev.device_count() < 2:
        pytest.skip("Set LMCACHE_GDS_TEST_DIR and expose two GPUs")
    pytest.importorskip("nixl")
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    owner, reader, rpc = (unused_tcp_port_factory() for _ in range(3))
    workers = []
    try:
        for gpu, port in zip(visible[:2], [owner, reader], strict=True):
            with monkeypatch.context() as env:
                env.setenv("CUDA_VISIBLE_DEVICES", gpu)
                worker = ctx.Process(target=_node, args=(root, port, owner, rpc, child))
                worker.start()
                workers.append(worker)
            if port == owner:
                assert parent.poll(120) and parent.recv() == "ready"
            else:
                worker.join(120)
                assert worker.exitcode == 0
        parent.send("done")
        workers[0].join(30)
        assert workers[0].exitcode == 0
    finally:
        for worker in reversed(workers):
            if worker.is_alive():
                worker.terminate()
            worker.join(10)
        parent.close()
        child.close()
