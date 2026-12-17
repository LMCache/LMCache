# SPDX-License-Identifier: Apache-2.0
"""
Integration tests for the nixl-backed transfer channel implementation.

Tests are written against the public contracts documented in
``transfer_channel/abstract.py`` and ``common/transfer_channel/api.py`` (the
``TransferChannelContext`` / ``TransferChannelServer`` / ``TransferChannelClient``
interfaces). They use only public methods and do not access private fields.

These tests require a working nixl runtime (with a UCX backend) and are skipped
when nixl is unavailable.

Most tests share a single module-scoped context-pair to avoid paying the (slow)
nixl agent initialization for every test. The reads are self-verifying -- each
reads fresh remote data into its target region and checks that region -- so a
reused buffer and connection do not affect their outcome. The one test that must
observe a pristine connection state (the 0 -> 1 connection-count transition)
uses its own function-scoped pair instead, since there is no public way to reset
an existing context's connected clients short of closing it.
"""

# Standard
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock
import importlib
import itertools
import logging
import time

# Third Party
import pytest
import torch

nixl = pytest.importorskip("nixl")

# First Party
from lmcache import torch_dev, torch_device_type  # noqa: E402
from lmcache.v1.distributed.internal_api import L1MemoryDesc  # noqa: E402
from lmcache.v1.distributed.transfer_channel.impl import nixl_impl  # noqa: E402
from lmcache.v1.distributed.transfer_channel.impl.nixl_impl import (  # noqa: E402
    NixlTransferChannelContext,
)

_ALIGN = 256
_BUF_SIZE = 4096

# Each context must bind to a distinct port so multiple pairs can coexist in one
# process without clashing.
_port_counter = itertools.count(17900)


def _next_url() -> str:
    return f"127.0.0.1:{next(_port_counter)}"


def _make_context_pair(transfer_lanes: int = 0):
    """Create two contexts backed by two distinct CPU buffers.

    ``buf_b`` holds a known byte pattern so transfers can be content-verified;
    ``buf_a`` starts zeroed. ``ctx_a`` posts on ``transfer_lanes`` lanes.
    Returns ``(ctx_a, buf_a, ctx_b, buf_b)``.
    """
    buf_a = torch.zeros(_BUF_SIZE, dtype=torch.uint8)
    buf_b = torch.arange(0, 256, dtype=torch.uint8).repeat(_BUF_SIZE // 256)
    desc_a = L1MemoryDesc(ptr=buf_a.data_ptr(), size=buf_a.numel(), align_bytes=_ALIGN)
    desc_b = L1MemoryDesc(ptr=buf_b.data_ptr(), size=buf_b.numel(), align_bytes=_ALIGN)

    url_a, url_b = _next_url(), _next_url()
    ctx_a = NixlTransferChannelContext(
        desc_a, listen_url=url_a, advertise_url=url_a, transfer_lanes=transfer_lanes
    )
    ctx_b = NixlTransferChannelContext(desc_b, listen_url=url_b, advertise_url=url_b)
    return ctx_a, buf_a, ctx_b, buf_b


@pytest.fixture(scope="module")
def shared_contexts():
    """A single context-pair reused across connection-state-insensitive tests."""
    ctx_a, buf_a, ctx_b, buf_b = _make_context_pair()
    try:
        yield ctx_a, buf_a, ctx_b, buf_b
    finally:
        ctx_a.close()
        ctx_b.close()


@pytest.fixture(scope="module")
def lane_contexts():
    """A context-pair whose reading side posts on two transfer lanes."""
    ctx_a, buf_a, ctx_b, buf_b = _make_context_pair(transfer_lanes=2)
    try:
        yield ctx_a, buf_a, ctx_b, buf_b
    finally:
        ctx_a.close()
        ctx_b.close()


@pytest.fixture
def fresh_contexts():
    """A brand-new context-pair for tests that need pristine connection state."""
    ctx_a, buf_a, ctx_b, buf_b = _make_context_pair()
    try:
        yield ctx_a, buf_a, ctx_b, buf_b
    finally:
        ctx_a.close()
        ctx_b.close()


def _wait_finished(client, task_id, timeout_s=5.0):
    """Poll query_status until the task reports finished (or timeout)."""
    deadline = time.monotonic() + timeout_s
    result = client.query_status(task_id)
    while not result.is_finished() and time.monotonic() < deadline:
        time.sleep(0.01)
        result = client.query_status(task_id)
    return result


# =========================================================
# Address translation (get_transfer_channel_address)
# =========================================================
def test_get_address_returns_matching_offsets_and_sizes(shared_contexts):
    ctx_a, _, _, _ = shared_contexts
    addrs = ctx_a.get_transfer_channel_address([(0, 512), (1024, 256)])
    assert len(addrs) == 2
    assert (addrs[0].offset, addrs[0].size) == (0, 512)
    assert (addrs[1].offset, addrs[1].size) == (1024, 256)


def test_get_address_out_of_region_raises_value_error(shared_contexts):
    ctx_a, _, _, _ = shared_contexts
    with pytest.raises(ValueError):
        ctx_a.get_transfer_channel_address([(_BUF_SIZE, 256)])
    with pytest.raises(ValueError):
        ctx_a.get_transfer_channel_address([(_BUF_SIZE - 128, 256)])


# =========================================================
# End-to-end read (submit_read / query_status)
# =========================================================
@pytest.mark.parametrize("pair", ["shared_contexts", "lane_contexts"])
def test_cancel_stops_a_task_and_forgets_it(pair, request):
    ctx_a, _, ctx_b, _ = request.getfixturevalue(pair)
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    task_id = client.submit_read(
        ctx_a.get_transfer_channel_address([(0, 512)]),
        ctx_b.get_transfer_channel_address([(0, 512)]),
    )

    # False while nixl cannot stop the transfer yet; True once it is released.
    deadline = time.monotonic() + 5.0
    while not client.cancel(task_id):
        assert time.monotonic() < deadline, "transfer was never stopped"
        time.sleep(0.001)

    with pytest.raises(KeyError):
        client.query_status(task_id)
    with pytest.raises(KeyError):
        client.cancel(task_id)
    if ctx_a.transfer_lanes is not None:
        assert ctx_a.transfer_lanes.bytes_in_flight() == [0, 0]


@pytest.fixture
def recorded_client(fresh_contexts, monkeypatch):
    """A client whose agent calls are recorded.

    Returns ``(ctx_a, ctx_b, client, rec)``. ``rec["made"]`` lists the
    transfer handles in posting order and ``rec["released"]`` every release
    (``"dlist"`` for a descriptor list). While ``rec["hold"]`` is set, every
    transfer reports ``PROC``; checking a handle in ``rec["check_fails"]`` or
    releasing one in ``rec["fail"]`` raises.
    """
    ctx_a, _, ctx_b, _ = fresh_contexts
    agent = ctx_a.agent
    rec = {"made": [], "released": [], "hold": False, "fail": [], "check_fails": []}
    make, check = agent.make_prepped_xfer, agent.check_xfer_state
    release, release_dlist = agent.release_xfer_handle, agent.release_dlist_handle

    def make_prepped_xfer(*args):
        rec["made"].append(make(*args))
        return rec["made"][-1]

    def check_xfer_state(handle):
        if any(handle is h for h in rec["check_fails"]):
            raise RuntimeError("transfer failed")
        return "PROC" if rec["hold"] else check(handle)

    def release_xfer_handle(handle):
        rec["released"].append(handle)
        if any(handle is h for h in rec["fail"]):
            raise RuntimeError("release failed")
        release(handle)

    def release_dlist_handle(handle):
        rec["released"].append("dlist")
        release_dlist(handle)

    monkeypatch.setattr(agent, "make_prepped_xfer", make_prepped_xfer)
    monkeypatch.setattr(agent, "check_xfer_state", check_xfer_state)
    monkeypatch.setattr(agent, "release_xfer_handle", release_xfer_handle)
    monkeypatch.setattr(agent, "release_dlist_handle", release_dlist_handle)
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    return ctx_a, ctx_b, client, rec


def _submit_until_released(ctx_a, ctx_b, client, rec, handle) -> None:
    """Submit reads until ``handle`` is released, then one more."""
    deadline = time.monotonic() + 5.0
    while not any(h is handle for h in rec["released"]):
        assert time.monotonic() < deadline, "abandoned transfer never released"
        _wait_finished(client, _read(ctx_a, ctx_b, client))
    _wait_finished(client, _read(ctx_a, ctx_b, client))


def _read(ctx_a, ctx_b, client) -> int:
    spans = [(0, 512)]
    return client.submit_read(
        ctx_a.get_transfer_channel_address(spans),
        ctx_b.get_transfer_channel_address(spans),
    )


def test_abandoned_transfer_is_released_once_after_it_ends(recorded_client):
    ctx_a, ctx_b, client, rec = recorded_client
    task_id = _read(ctx_a, ctx_b, client)
    rec["hold"] = True
    client.abandon(task_id)
    with pytest.raises(KeyError):
        client.query_status(task_id)
    with pytest.raises(KeyError):
        client.abandon(task_id)

    # Still running: a later submit leaves it alone.
    second = _read(ctx_a, ctx_b, client)
    assert rec["released"] == []

    rec["hold"] = False
    assert _wait_finished(client, second).is_finished() is True
    # Released once after it ends; the submits after that leave it alone.
    _submit_until_released(ctx_a, ctx_b, client, rec, rec["made"][0])
    assert sum(h is rec["made"][0] for h in rec["released"]) == 1


def test_an_abandoned_transfer_that_failed_is_released(recorded_client):
    """A status check that raises means the transfer failed: it is released
    once, and the error does not reach the submit."""
    ctx_a, ctx_b, client, rec = recorded_client
    task_id = _read(ctx_a, ctx_b, client)
    rec["check_fails"].append(rec["made"][0])
    client.abandon(task_id)
    _submit_until_released(ctx_a, ctx_b, client, rec, rec["made"][0])
    assert sum(h is rec["made"][0] for h in rec["released"]) == 1


def test_a_failed_abandoned_release_is_logged_not_raised(recorded_client, caplog):
    ctx_a, ctx_b, client, rec = recorded_client
    task_id = _read(ctx_a, ctx_b, client)
    rec["fail"].append(rec["made"][0])
    client.abandon(task_id)
    # The module logger does not propagate, so attach caplog's handler.
    module_logger = logging.getLogger(nixl_impl.__name__)
    module_logger.addHandler(caplog.handler)
    try:
        _submit_until_released(ctx_a, ctx_b, client, rec, rec["made"][0])
    finally:
        module_logger.removeHandler(caplog.handler)
    # Dropped after the failure, not retried.
    assert sum(h is rec["made"][0] for h in rec["released"]) == 1
    assert any(
        "abandoned nixl transfer" in r.getMessage() and r.exc_info
        for r in caplog.records
    )


def test_close_releases_abandoned_transfers_before_the_remote_handle(
    recorded_client,
):
    """``close`` releases an abandoned transfer even while it still runs,
    before the remote handle."""
    ctx_a, ctx_b, client, rec = recorded_client
    rec["hold"] = True
    client.abandon(_read(ctx_a, ctx_b, client))
    ctx_a.remove_transfer_channel_client(ctx_b.advertise_url)
    assert rec["released"] == [rec["made"][0], "dlist"]


def test_read_copies_remote_data_into_local_buffer(shared_contexts):
    ctx_a, buf_a, ctx_b, buf_b = shared_contexts
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)

    local = ctx_a.get_transfer_channel_address([(0, 512)])
    remote = ctx_b.get_transfer_channel_address([(0, 512)])
    task_id = client.submit_read(local, remote)

    result = _wait_finished(client, task_id)
    assert result.is_finished() is True
    assert result.succeeded_mask == [True] * len(remote)
    assert torch.equal(buf_a[:512], buf_b[:512])


def test_read_into_offset_region(shared_contexts):
    ctx_a, buf_a, ctx_b, buf_b = shared_contexts
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)

    # Read remote [0, 256) into local [1024, 1280).
    local = ctx_a.get_transfer_channel_address([(1024, 256)])
    remote = ctx_b.get_transfer_channel_address([(0, 256)])
    task_id = client.submit_read(local, remote)

    result = _wait_finished(client, task_id)
    assert result.is_finished() is True
    assert torch.equal(buf_a[1024:1280], buf_b[0:256])


def test_submit_read_mismatched_lengths_raises_value_error(shared_contexts):
    ctx_a, _, ctx_b, _ = shared_contexts
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    local = ctx_a.get_transfer_channel_address([(0, 256)])
    remote = ctx_b.get_transfer_channel_address([(0, 256), (256, 256)])
    with pytest.raises(ValueError):
        client.submit_read(local, remote)


def test_query_unknown_task_id_raises_key_error(shared_contexts):
    ctx_a, _, ctx_b, _ = shared_contexts
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    with pytest.raises(KeyError):
        client.query_status(99999)


# =========================================================
# End-to-end write (submit_write / query_status)
# =========================================================
def test_write_copies_local_data_into_remote_buffer(fresh_contexts):
    ctx_a, buf_a, ctx_b, buf_b = fresh_contexts
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    buf_a[:512] = 0xAB

    # Write local [0, 512) into remote [0, 512).
    local = ctx_a.get_transfer_channel_address([(0, 512)])
    remote = ctx_b.get_transfer_channel_address([(0, 512)])
    task_id = client.submit_write(local, remote)

    result = _wait_finished(client, task_id)
    assert result.is_finished() is True
    assert result.succeeded_mask == [True] * len(remote)
    assert torch.all(buf_b[:512] == 0xAB)
    # Bytes outside the written region keep the peer's pattern.
    assert torch.equal(buf_b[512:768], torch.arange(0, 256, dtype=torch.uint8))


def test_write_into_offset_region(fresh_contexts):
    ctx_a, buf_a, ctx_b, buf_b = fresh_contexts
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    buf_a[0:256] = 0x5C

    # Write local [0, 256) into remote [1024, 1280).
    local = ctx_a.get_transfer_channel_address([(0, 256)])
    remote = ctx_b.get_transfer_channel_address([(1024, 256)])
    task_id = client.submit_write(local, remote)

    result = _wait_finished(client, task_id)
    assert result.is_finished() is True
    assert torch.all(buf_b[1024:1280] == 0x5C)
    assert torch.equal(buf_b[1280:1536], torch.arange(0, 256, dtype=torch.uint8))


def test_write_then_read_back_round_trips(fresh_contexts):
    """Bytes written into the peer can be read back through the same client."""
    ctx_a, buf_a, ctx_b, _ = fresh_contexts
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    buf_a[0:256] = torch.arange(255, -1, -1, dtype=torch.uint8)

    local_src = ctx_a.get_transfer_channel_address([(0, 256)])
    remote = ctx_b.get_transfer_channel_address([(2048, 256)])
    write_id = client.submit_write(local_src, remote)
    assert _wait_finished(client, write_id).succeeded_mask == [True]

    local_dst = ctx_a.get_transfer_channel_address([(2048, 256)])
    read_id = client.submit_read(local_dst, remote)
    assert _wait_finished(client, read_id).succeeded_mask == [True]
    # Read and write task ids come from one counter.
    assert read_id != write_id
    assert torch.equal(buf_a[2048:2304], buf_a[0:256])


def test_write_multiple_objects_reports_one_flag_each(fresh_contexts):
    ctx_a, buf_a, ctx_b, buf_b = fresh_contexts
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    buf_a[0:256] = 1
    buf_a[256:512] = 2

    local = ctx_a.get_transfer_channel_address([(0, 256), (256, 256)])
    remote = ctx_b.get_transfer_channel_address([(512, 256), (0, 256)])
    task_id = client.submit_write(local, remote)

    result = _wait_finished(client, task_id)
    assert result.succeeded_mask == [True, True]
    assert torch.all(buf_b[512:768] == 1)
    assert torch.all(buf_b[0:256] == 2)


def test_submit_write_mismatched_lengths_raises_value_error(shared_contexts):
    ctx_a, _, ctx_b, _ = shared_contexts
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    local = ctx_a.get_transfer_channel_address([(0, 256)])
    remote = ctx_b.get_transfer_channel_address([(0, 256), (256, 256)])
    with pytest.raises(ValueError):
        client.submit_write(local, remote)


def test_finished_write_cannot_be_queried_again(fresh_contexts):
    ctx_a, _, ctx_b, _ = fresh_contexts
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    local = ctx_a.get_transfer_channel_address([(0, 256)])
    remote = ctx_b.get_transfer_channel_address([(0, 256)])
    task_id = client.submit_write(local, remote)
    assert _wait_finished(client, task_id).is_finished() is True
    with pytest.raises(KeyError):
        client.query_status(task_id)


# =========================================================
# Client / server management
# =========================================================
def test_get_client_is_idempotent(shared_contexts):
    ctx_a, _, ctx_b, _ = shared_contexts
    first = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    second = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    assert first is second


def test_register_client_keeps_first_and_closes_duplicate(fresh_contexts):
    """A racing second registration keeps the first client and closes the dup."""
    ctx_a, _, _, _ = fresh_contexts
    key = "10.255.255.1:65000"
    first = MagicMock()
    second = MagicMock()

    assert ctx_a.register_client(key, first) is first
    # The peer's inbound connection registers a duplicate for the same key.
    assert ctx_a.register_client(key, second) is first
    second.close.assert_called_once()
    first.close.assert_not_called()
    assert ctx_a.get_num_connected_clients() == 1


def test_remove_client_closes_and_drops_it(fresh_contexts):
    """Removing a peer closes its client and drops it from the context."""
    ctx_a, _, _, _ = fresh_contexts
    key = "10.255.255.1:65000"
    client = MagicMock()
    ctx_a.register_client(key, client)
    assert ctx_a.get_num_connected_clients() == 1

    ctx_a.remove_transfer_channel_client(key)

    client.close.assert_called_once()
    assert ctx_a.get_num_connected_clients() == 0


def test_remove_unknown_client_is_noop(fresh_contexts):
    """Removing a peer with no registered client does nothing and does not raise."""
    ctx_a, _, _, _ = fresh_contexts
    ctx_a.remove_transfer_channel_client("10.255.255.1:65000")
    assert ctx_a.get_num_connected_clients() == 0


def test_remove_client_after_connect(fresh_contexts):
    """A live client obtained via get_transfer_channel_client can be removed."""
    ctx_a, _, ctx_b, _ = fresh_contexts
    ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    assert ctx_a.get_num_connected_clients() == 1

    ctx_a.remove_transfer_channel_client(ctx_b.advertise_url)
    assert ctx_a.get_num_connected_clients() == 0


def test_connecting_registers_clients_on_both_sides(fresh_contexts):
    ctx_a, _, ctx_b, _ = fresh_contexts
    assert ctx_a.get_num_connected_clients() == 0
    assert ctx_b.get_num_connected_clients() == 0

    ctx_a.get_transfer_channel_client(ctx_b.advertise_url)

    # A actively dialed B; B passively learned a reverse client for A.
    assert ctx_a.get_num_connected_clients() == 1
    assert ctx_b.get_num_connected_clients() == 1


def test_server_is_available_from_context(shared_contexts):
    ctx_a, _, _, _ = shared_contexts
    assert ctx_a.get_transfer_channel_server() is not None


# =========================================================
# Extra memory regions
# =========================================================
_REGION_KINDS = [
    pytest.param(None, "cpu", id="host"),
    pytest.param(
        0,
        "cuda",
        id="device",
        marks=pytest.mark.skipif(
            torch_device_type != "cuda", reason="needs a CUDA device"
        ),
    ),
]


@pytest.mark.parametrize("device_id, device", _REGION_KINDS)
def test_read_into_registered_region(fresh_contexts, device_id, device):
    ctx_a, buf_a, ctx_b, buf_b = fresh_contexts
    target = torch.zeros(_BUF_SIZE, dtype=torch.uint8, device=device)
    region = ctx_a.register_memory_region(target.data_ptr(), target.numel(), device_id)
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)

    local = ctx_a.get_transfer_channel_address([(512, 1024)], region=region)
    remote = ctx_b.get_transfer_channel_address([(256, 1024)])
    task_id = client.submit_read(local, remote, local_region=region)

    assert _wait_finished(client, task_id).succeeded_mask == [True]
    result = target.cpu()
    assert torch.equal(result[512:1536], buf_b[256:1280])
    assert not result[:512].any() and not result[1536:].any()
    assert not buf_a.any()

    ctx_a.deregister_memory_region(region)
    with pytest.raises(KeyError):
        ctx_a.get_transfer_channel_address([(0, 256)], region=region)


@pytest.mark.skipif(
    torch_device_type != "cuda" or torch_dev.device_count() < 2,
    reason="needs two CUDA devices",
)
def test_concurrent_reads_into_one_region_per_device(fresh_contexts):
    ctx_a, _, ctx_b, buf_b = fresh_contexts
    targets = [
        torch.zeros(_BUF_SIZE, dtype=torch.uint8, device=f"cuda:{device_id}")
        for device_id in range(torch_dev.device_count())
    ]
    regions = [
        ctx_a.register_memory_region(t.data_ptr(), t.numel(), device_id)
        for device_id, t in enumerate(targets)
    ]
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)

    # Each device reads a different slice, so a read landing in the wrong
    # region shows up as wrong bytes.
    offsets = [_ALIGN * i for i in range(len(regions))]
    task_ids = [
        client.submit_read(
            ctx_a.get_transfer_channel_address([(offset, 512)], region=region),
            ctx_b.get_transfer_channel_address([(offset, 512)]),
            local_region=region,
        )
        for offset, region in zip(offsets, regions, strict=True)
    ]

    for task_id in task_ids:
        assert _wait_finished(client, task_id).succeeded_mask == [True]
    for offset, target in zip(offsets, targets, strict=True):
        result = target.cpu()
        assert torch.equal(result[offset : offset + 512], buf_b[offset : offset + 512])
        assert not result[:offset].any() and not result[offset + 512 :].any()


def test_region_size_must_be_multiple_of_alignment(shared_contexts):
    ctx_a, buf_a, _, _ = shared_contexts
    with pytest.raises(ValueError):
        ctx_a.register_memory_region(buf_a.data_ptr(), _ALIGN + 1)


# =========================================================
# Transfer lanes
# =========================================================
def test_transfer_lanes_move_correct_data(lane_contexts):
    """Reads of several sizes and a write complete with correct data."""
    ctx_a, buf_a, ctx_b, buf_b = lane_contexts
    # 251 is prime, so no two aligned pages hold the same bytes.
    buf_b.copy_((torch.arange(_BUF_SIZE) % 251).to(torch.uint8))
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    reads = ([(_ALIGN, 4 * _ALIGN), (5 * _ALIGN, 2 * _ALIGN)], [(0, _ALIGN)])
    tasks = [
        client.submit_read(
            ctx_a.get_transfer_channel_address(spans),
            ctx_b.get_transfer_channel_address(spans),
        )
        for spans in reads
    ]
    for task_id, spans in zip(tasks, reads, strict=True):
        assert _wait_finished(client, task_id).succeeded_mask == [True] * len(spans)
    assert torch.equal(buf_a[: 7 * _ALIGN], buf_b[: 7 * _ALIGN])

    small = [(0, _ALIGN)]
    buf_a[:_ALIGN] = 7
    write_id = client.submit_write(
        ctx_a.get_transfer_channel_address(small),
        ctx_b.get_transfer_channel_address(small),
    )
    assert _wait_finished(client, write_id).succeeded_mask == [True]
    assert torch.equal(buf_b[:_ALIGN], buf_a[:_ALIGN])
    assert ctx_a.transfer_lanes.bytes_in_flight() == [0, 0]


def test_an_abandoned_transfer_stops_counting_once_it_ends(lane_contexts):
    """A transfer given up on stops counting on its lane once it ends, while
    several threads post at once."""
    ctx_a, _, ctx_b, _ = lane_contexts
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    big = [(0, 8 * _ALIGN)]
    client.abandon(
        client.submit_read(
            ctx_a.get_transfer_channel_address(big),
            ctx_b.get_transfer_channel_address(big),
        )
    )

    def small_reads(i: int) -> None:
        spans = [((8 + i) * _ALIGN, _ALIGN)]
        for _ in range(20):
            task_id = client.submit_read(
                ctx_a.get_transfer_channel_address(spans),
                ctx_b.get_transfer_channel_address(spans),
            )
            assert _wait_finished(client, task_id).succeeded_mask == [True]

    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in [pool.submit(small_reads, i) for i in range(3)]:
            future.result(timeout=10)

    # The client's next submit after the abandoned read ends uncounts it.
    deadline = time.monotonic() + 5.0
    while ctx_a.transfer_lanes.bytes_in_flight() != [0, 0]:
        assert time.monotonic() < deadline, "abandoned bytes never uncounted"
        spans = [(8 * _ALIGN, _ALIGN)]
        _wait_finished(
            client,
            client.submit_read(
                ctx_a.get_transfer_channel_address(spans),
                ctx_b.get_transfer_channel_address(spans),
            ),
        )


def test_a_submit_to_another_peer_uncounts_an_abandoned_transfer(lane_contexts):
    """Lanes are shared by all peers, so an ended transfer abandoned on one
    peer's client stops counting on the next submit to any peer."""
    ctx_a, _, ctx_b, _ = lane_contexts
    buf_c = torch.zeros(_BUF_SIZE, dtype=torch.uint8)
    desc_c = L1MemoryDesc(ptr=buf_c.data_ptr(), size=buf_c.numel(), align_bytes=_ALIGN)
    url_c = _next_url()
    ctx_c = NixlTransferChannelContext(desc_c, listen_url=url_c, advertise_url=url_c)
    try:
        to_b = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
        to_c = ctx_a.get_transfer_channel_client(url_c)
        spans = [(0, _ALIGN)]
        to_b.abandon(
            to_b.submit_read(
                ctx_a.get_transfer_channel_address(spans),
                ctx_b.get_transfer_channel_address(spans),
            )
        )
        deadline = time.monotonic() + 5.0
        while ctx_a.transfer_lanes.bytes_in_flight() != [0, 0]:
            assert time.monotonic() < deadline, "abandoned bytes never uncounted"
            task_id = to_c.submit_read(
                ctx_a.get_transfer_channel_address(spans),
                ctx_c.get_transfer_channel_address(spans),
            )
            assert _wait_finished(to_c, task_id).succeeded_mask == [True]
    finally:
        ctx_a.remove_transfer_channel_client(url_c)
        ctx_c.close()


def test_closing_a_client_uncounts_its_transfers(lane_contexts):
    """Bytes of transfers still in flight, abandoned or not, stop counting
    once when their client closes."""
    ctx_a, _, ctx_b, _ = lane_contexts
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    spans = [(0, 8 * _ALIGN)]
    task_ids = [
        client.submit_read(
            ctx_a.get_transfer_channel_address(spans),
            ctx_b.get_transfer_channel_address(spans),
        )
        for _ in range(2)
    ]
    client.abandon(task_ids[0])
    ctx_a.remove_transfer_channel_client(ctx_b.advertise_url)
    assert ctx_a.transfer_lanes.bytes_in_flight() == [0, 0]


def test_a_failed_status_check_uncounts_the_transfer(lane_contexts, monkeypatch):
    """When nixl raises a transfer's error from the status check, the query
    raises it and the task's lane bytes stop counting."""
    ctx_a, _, ctx_b, _ = lane_contexts
    real_check = ctx_a.agent.check_xfer_state

    def check(handle):
        if real_check(handle) == "PROC":
            return "PROC"
        raise RuntimeError("transfer failed")

    monkeypatch.setattr(ctx_a.agent, "check_xfer_state", check)
    client = ctx_a.get_transfer_channel_client(ctx_b.advertise_url)
    spans = [(0, _ALIGN)]
    task_id = client.submit_read(
        ctx_a.get_transfer_channel_address(spans),
        ctx_b.get_transfer_channel_address(spans),
    )
    with pytest.raises(RuntimeError, match="transfer failed"):
        _wait_finished(client, task_id)
    assert ctx_a.transfer_lanes.bytes_in_flight() == [0, 0]
    with pytest.raises(KeyError):
        client.query_status(task_id)


@pytest.mark.parametrize("lanes", [0, 1, 3])
def test_transfer_lanes_set_up_the_ucx_backend(monkeypatch, lanes):
    """Above 1 lane the agent is multi-thread safe and the UCX backend has
    one worker per lane; 0 and 1 keep the default agent and no lanes."""
    # The same module the context loads: the first of these that imports.
    for name in ("nixl._api", "nixl_cu12._api", "nixl_cu13._api"):
        try:
            api = importlib.import_module(name)
            break
        except ImportError:
            continue
    real_config = api.nixl_agent_config
    sync_modes = []

    def config(*args, **kwargs):
        sync_modes.append(kwargs.get("sync_mode"))
        return real_config(*args, **kwargs)

    monkeypatch.setattr(api, "nixl_agent_config", config)
    buf = torch.zeros(_BUF_SIZE, dtype=torch.uint8)
    desc = L1MemoryDesc(ptr=buf.data_ptr(), size=buf.numel(), align_bytes=_ALIGN)
    url = _next_url()
    ctx = NixlTransferChannelContext(
        desc, listen_url=url, advertise_url=url, transfer_lanes=lanes
    )
    try:
        params = ctx.agent.get_backend_params("UCX")
        if lanes > 1:
            assert sync_modes == [api.nixl_thread_sync_t.NIXL_THREAD_SYNC_RW]
            assert params["num_workers"] == str(lanes)
            assert ctx.transfer_lanes.bytes_in_flight() == [0] * lanes
        else:
            assert sync_modes == [None]
            assert "num_workers" not in params
            assert ctx.transfer_lanes is None
    finally:
        ctx.close()


def test_transfer_lanes_reject_invalid_settings():
    buf = torch.zeros(_BUF_SIZE, dtype=torch.uint8)
    desc = L1MemoryDesc(ptr=buf.data_ptr(), size=buf.numel(), align_bytes=_ALIGN)
    url = _next_url()
    with pytest.raises(ValueError, match="must be >= 0"):
        NixlTransferChannelContext(
            desc, listen_url=url, advertise_url=url, transfer_lanes=-1
        )
    with pytest.raises(ValueError, match="UCX backend alone"):
        NixlTransferChannelContext(
            desc,
            listen_url=url,
            advertise_url=url,
            backends=["UCX", "POSIX"],
            transfer_lanes=2,
        )
