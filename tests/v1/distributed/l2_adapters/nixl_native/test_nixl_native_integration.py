# SPDX-License-Identifier: Apache-2.0
"""Opt-in public-interface integration tests for native NIXL storage."""

# Standard
from pathlib import Path
from typing import Any
import ctypes
import errno
import importlib.util
import os
import select
import threading
import time
import uuid

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.l2_adapters import create_l2_adapter
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.nixl_native_l2_adapter import (
    NixlNativeL2AdapterConfig,
    load_nixl_client_class,
)
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObj,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from lmcache.v1.platform import consume_fd

_ALIGNMENT = 4096
_CHUNK_SIZE = 4096
_EMPTY_LAYOUT = MemoryLayoutDesc(shapes=[], dtypes=[])

requires_nixl_integration = pytest.mark.skipif(
    os.environ.get("LMCACHE_NIXL_INTEGRATION") != "1",
    reason="set LMCACHE_NIXL_INTEGRATION=1 to run native NIXL tests",
)
requires_nixl_extension = pytest.mark.skipif(
    importlib.util.find_spec("lmcache.lmcache_nixl") is None
    and importlib.util.find_spec("lmcache_nixl") is None,
    reason="neither the lmcache_nixl extension nor lmcache-nixl is installed",
)
requires_nixl_object_integration = pytest.mark.skipif(
    os.environ.get("LMCACHE_NIXL_OBJECT_INTEGRATION") != "1",
    reason="set LMCACHE_NIXL_OBJECT_INTEGRATION=1 to run NIXL OBJ tests",
)
requires_nixl_rados_integration = pytest.mark.skipif(
    os.environ.get("LMCACHE_NIXL_RADOS_INTEGRATION") != "1",
    reason="set LMCACHE_NIXL_RADOS_INTEGRATION=1 to run native NIXL RADOS tests",
)
requires_nixl_redis_integration = pytest.mark.skipif(
    os.environ.get("LMCACHE_NIXL_REDIS_INTEGRATION") != "1",
    reason="set LMCACHE_NIXL_REDIS_INTEGRATION=1 to run native NIXL REDIS tests",
)


def _aligned_arena(size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate a page-aligned CPU byte arena and retain its owner."""
    owner = torch.empty(size + _ALIGNMENT, dtype=torch.uint8)
    offset = -owner.data_ptr() % _ALIGNMENT
    return owner, owner[offset : offset + size]


def _memory_obj(
    arena: torch.Tensor,
    offset: int,
    fill_value: int,
) -> TensorMemoryObj:
    """Create a public MemoryObj backed by one aligned arena chunk."""
    tensor = arena[offset : offset + _CHUNK_SIZE]
    tensor.fill_(fill_value)
    metadata = MemoryObjMetadata(
        shape=torch.Size([_CHUNK_SIZE]),
        dtype=torch.uint8,
        address=offset,
        phy_size=_CHUNK_SIZE,
        fmt=MemoryFormat.BINARY_BUFFER,
        ref_count=1,
    )
    return TensorMemoryObj(tensor, metadata, parent_allocator=None)


def _wait_for_fd(event_fd: int, timeout: float = 10.0) -> None:
    """Wait for and consume one public adapter completion notification."""
    readable, _, _ = select.select([event_fd], [], [], timeout)
    assert readable, "timed out waiting for native NIXL completion"
    consume_fd(event_fd)


def _make_posix_adapter(
    base_path: Path,
    arena: torch.Tensor,
    *,
    use_direct_io: bool = False,
    num_workers: int = 1,
) -> L2AdapterInterface:
    """Create a POSIX native NIXL adapter for an existing L1 arena."""
    config = NixlNativeL2AdapterConfig.from_dict(
        {
            "backend": "POSIX",
            "backend_params": {
                "file_path": str(base_path),
                "use_direct_io": str(use_direct_io).lower(),
            },
            "num_workers": num_workers,
        }
    )
    descriptor = L1MemoryDesc(
        ptr=arena.data_ptr(),
        size=arena.numel(),
        align_bytes=_ALIGNMENT,
    )
    return create_l2_adapter(config, descriptor)


def _supports_direct_io(base_path: Path) -> tuple[bool, str]:
    """Report whether the test filesystem accepts an O_DIRECT file."""
    direct_flag = getattr(os, "O_DIRECT", None)
    if direct_flag is None:
        return False, "Python does not expose O_DIRECT on this platform"

    probe_path = base_path / ".nixl-direct-io-probe"
    try:
        descriptor = os.open(
            probe_path,
            os.O_CREAT | os.O_EXCL | os.O_RDWR | direct_flag,
            0o600,
        )
    except OSError as error:
        unsupported_errors = {errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP}
        if error.errno in unsupported_errors:
            return False, f"test filesystem does not support O_DIRECT: {error}"
        raise
    else:
        os.close(descriptor)
        return True, ""
    finally:
        probe_path.unlink(missing_ok=True)


def _wait_for_store_tasks(
    adapter: L2AdapterInterface,
    task_ids: set[int],
) -> None:
    """Wait until all requested public store tasks complete successfully."""
    pending = set(task_ids)
    deadline = time.monotonic() + 10.0
    while pending:
        _wait_for_fd(
            adapter.get_store_event_fd(),
            timeout=max(0.0, deadline - time.monotonic()),
        )
        completed = adapter.pop_completed_store_tasks()
        for task_id in pending & completed.keys():
            assert completed[task_id].is_successful()
        pending.difference_update(completed)


def _aligned_arena_to(size: int, alignment: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate a CPU byte arena aligned to the given byte alignment."""
    owner = torch.empty(size + alignment, dtype=torch.uint8)
    offset = -owner.data_ptr() % alignment
    return owner, owner[offset : offset + size]


def _direct_io_stride(block_size: int) -> int:
    """Return a chunk stride aligned to both the block size and page size."""
    return max(block_size, _ALIGNMENT)


def _client_key(index: int) -> str:
    """Build one simple key string in the native-connector wire format."""
    return f"model@00000000@0@{index:08x}"


def _live_object_salt() -> str:
    """Return a per-test UUID salt isolating live object keys between runs."""
    return uuid.uuid4().hex


def _salted_client_key(salt: str, index: int) -> str:
    """Build one wire-format key namespaced by a per-test UUID model salt."""
    return f"model-{salt}@00000000@0@{index:08x}"


def _arena_view(arena: torch.Tensor, offset: int, length: int) -> memoryview:
    """Expose a zero-copy byte memoryview over one arena subrange."""
    address = arena.data_ptr() + offset
    array_type = ctypes.c_ubyte * length
    return memoryview(array_type.from_address(address))


def _make_posix_client(
    base_path: Path,
    arena: torch.Tensor,
    *,
    use_direct_io: bool = True,
    l1_alignment: int = _ALIGNMENT,
    enable_reactor: bool = False,
) -> Any:
    """Create a public native NIXL client over one registered L1 arena."""
    return load_nixl_client_class()(
        backend="POSIX",
        backend_params={
            "file_path": str(base_path),
            "use_direct_io": str(use_direct_io).lower(),
        },
        num_workers=1,
        l1_base=arena.data_ptr(),
        l1_size=arena.numel(),
        l1_alignment=l1_alignment,
        enable_reactor=enable_reactor,
    )


def _drain_client_completion(
    client: Any, future_id: int, timeout: float = 10.0
) -> tuple[bool, str, list[bool] | None]:
    """Wait for one public client future and return its completion tuple."""
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        assert remaining > 0, "timed out waiting for native NIXL completion"
        readable, _, _ = select.select([client.event_fd()], [], [], remaining)
        assert readable, "timed out waiting for native NIXL completion"
        completions = client.drain_completions()
        for completed_id, ok, error, results in completions:
            if completed_id == future_id:
                return ok, error, results


def _client_store(
    client: Any, keys: list[str], views: list[memoryview], timeout: float = 10.0
) -> None:
    """Store views through the public client API."""
    future = client.submit_batch_set(keys, views)
    ok, error, _ = _drain_client_completion(client, future, timeout)
    assert ok, f"native NIXL store failed: {error}"


def _client_load(
    client: Any, keys: list[str], views: list[memoryview], timeout: float = 10.0
) -> None:
    """Load views through the public client API and assert every key hit."""
    future = client.submit_batch_get(keys, views)
    ok, error, results = _drain_client_completion(client, future, timeout)
    assert ok, f"native NIXL load failed: {error}"
    assert results is not None
    assert list(results) == [True] * len(keys)


def _client_round_trip(
    client: Any,
    keys: list[str],
    source_views: list[memoryview],
    destination_views: list[memoryview],
    timeout: float = 10.0,
) -> None:
    """Store then load the same keys through the public client API."""
    _client_store(client, keys, source_views, timeout)
    _client_load(client, keys, destination_views, timeout)


def _drain_client_completions(
    client: Any,
    future_ids: list[int],
    timeout: float = 10.0,
) -> dict[int, tuple[bool, str, list[bool] | None]]:
    """Collect each requested future's tuple, retaining coalesced drains."""
    deadline = time.monotonic() + timeout
    collected: dict[int, tuple[bool, str, list[bool] | None]] = {}
    outstanding = set(future_ids)
    while outstanding:
        remaining = deadline - time.monotonic()
        assert remaining > 0, "timed out waiting for native NIXL completions"
        readable, _, _ = select.select([client.event_fd()], [], [], remaining)
        assert readable, "timed out waiting for native NIXL completions"
        for completed_id, ok, error, results in client.drain_completions():
            if completed_id in outstanding:
                collected[completed_id] = (ok, error, results)
        outstanding -= collected.keys()
    return collected


def _client_overlap_store(
    client: Any, keys: list[str], views: list[memoryview], timeout: float = 10.0
) -> None:
    """Store each key as its own batch before draining any completion."""
    future_ids = [
        client.submit_batch_set([key], [view])
        for key, view in zip(keys, views, strict=True)
    ]
    assert len(set(future_ids)) == len(future_ids)
    completions = _drain_client_completions(client, future_ids, timeout)
    for future_id in future_ids:
        ok, error, _ = completions[future_id]
        assert ok, f"native NIXL overlapped store failed: {error}"


def _client_overlap_load(
    client: Any, keys: list[str], views: list[memoryview], timeout: float = 10.0
) -> None:
    """Load each key as its own batch before draining any completion."""
    future_ids = [
        client.submit_batch_get([key], [view])
        for key, view in zip(keys, views, strict=True)
    ]
    assert len(set(future_ids)) == len(future_ids)
    completions = _drain_client_completions(client, future_ids, timeout)
    for future_id in future_ids:
        ok, error, results = completions[future_id]
        assert ok, f"native NIXL overlapped load failed: {error}"
        assert results == [True]


def _make_reactor_backend_client(
    backend: str,
    backend_params: dict[str, str],
    arena: torch.Tensor,
    *,
    enable_reactor: bool,
) -> Any:
    """Create a public client for one reactor-allowlisted object backend."""
    # First Party
    from lmcache.lmcache_nixl import LMCacheNixlClient

    return LMCacheNixlClient(
        backend=backend,
        backend_params=backend_params,
        num_workers=1,
        l1_base=arena.data_ptr(),
        l1_size=arena.numel(),
        l1_alignment=_ALIGNMENT,
        enable_reactor=enable_reactor,
    )


def _require_live_extension_support(opt_in_flag: str) -> None:
    """Fail, never skip, when an opted-in live backend lacks the extension."""
    if importlib.util.find_spec("lmcache.lmcache_nixl") is None:
        pytest.fail(
            f"{opt_in_flag}=1 is set but the lmcache_nixl extension is not "
            "built; rebuild LMCache with the NIXL storage backend extension "
            "(setup_extensions/storage_backend_profiles/nixl.py) and rerun"
        )


def _rados_backend_params() -> dict[str, str]:
    """Build RADOS parameters, failing when the opted-in config is incomplete."""
    _require_live_extension_support("LMCACHE_NIXL_RADOS_INTEGRATION")
    required_env = (
        "LMCACHE_NIXL_RADOS_CONF",
        "LMCACHE_NIXL_RADOS_NAME",
        "LMCACHE_NIXL_RADOS_POOL",
    )
    missing = [name for name in required_env if not os.environ.get(name)]
    if missing:
        pytest.fail(
            "LMCACHE_NIXL_RADOS_INTEGRATION=1 is set but these required "
            f"environment values are unset: {', '.join(missing)}"
        )
    conf = os.environ["LMCACHE_NIXL_RADOS_CONF"]
    if not Path(conf).is_file():
        pytest.fail(f"LMCACHE_NIXL_RADOS_CONF={conf} is not a readable file")
    params = {
        "conf": conf,
        "name": os.environ["LMCACHE_NIXL_RADOS_NAME"],
        "pool": os.environ["LMCACHE_NIXL_RADOS_POOL"],
    }
    namespace = os.environ.get("LMCACHE_NIXL_RADOS_NAMESPACE", "")
    if namespace:
        params["namespace"] = namespace
    return params


def _redis_backend_params() -> dict[str, str]:
    """Build REDIS parameters, failing when the opted-in config is incomplete."""
    _require_live_extension_support("LMCACHE_NIXL_REDIS_INTEGRATION")
    host = os.environ.get("LMCACHE_NIXL_REDIS_HOST", "")
    port = os.environ.get("LMCACHE_NIXL_REDIS_PORT", "")
    if not host or not port:
        missing = [
            name
            for name in ("LMCACHE_NIXL_REDIS_HOST", "LMCACHE_NIXL_REDIS_PORT")
            if not os.environ.get(name)
        ]
        pytest.fail(
            "LMCACHE_NIXL_REDIS_INTEGRATION=1 is set but these required "
            f"environment values are unset: {', '.join(missing)}"
        )
    if not port.isdigit() or not 0 < int(port) < 65536:
        pytest.fail("LMCACHE_NIXL_REDIS_PORT must be a numeric TCP port")
    params = {"host": host, "port": port}
    db = os.environ.get("LMCACHE_NIXL_REDIS_DB", "")
    if db:
        if not db.isdigit():
            pytest.fail("LMCACHE_NIXL_REDIS_DB must be numeric")
        params["db"] = db
    for env_name, param in (
        ("LMCACHE_NIXL_REDIS_USERNAME", "username"),
        ("LMCACHE_NIXL_REDIS_PASSWORD", "password"),
    ):
        value = os.environ.get(env_name, "")
        if value:
            params[param] = value
    return params


def _object_round_trip_views(
    arena: torch.Tensor, num_keys: int, chunk_size: int, salt: str
) -> tuple[list[str], list[memoryview], list[memoryview], list[bytes]]:
    """Fill one half of the arena and return paired salted store/load views."""
    keys = [_salted_client_key(salt, index) for index in range(1, num_keys + 1)]
    source_views = [
        _arena_view(arena, index * chunk_size, chunk_size) for index in range(num_keys)
    ]
    destination_views = [
        _arena_view(arena, (num_keys + index) * chunk_size, chunk_size)
        for index in range(num_keys)
    ]
    for index in range(num_keys):
        arena[index * chunk_size : (index + 1) * chunk_size].fill_(101 + index)
        arena[
            (num_keys + index) * chunk_size : (num_keys + index + 1) * chunk_size
        ].zero_()
    return keys, source_views, destination_views, [bytes(v) for v in source_views]


@requires_nixl_integration
@requires_nixl_extension
def test_posix_public_batch_round_trip_persistence_and_delete(
    tmp_path: Path,
) -> None:
    """Exercise FILE storage through only the public L2 adapter interface."""
    _, arena = _aligned_arena(6 * _CHUNK_SIZE)
    keys = [
        ObjectKey(
            chunk_hash=bytes.fromhex("00112233"),
            model_name="org/model",
            kv_rank=42,
            object_group_id=7,
            cache_salt="tenant",
        ),
        ObjectKey(
            chunk_hash=bytes.fromhex("44556677"),
            model_name="org/model",
            kv_rank=42,
            object_group_id=8,
        ),
        ObjectKey(
            chunk_hash=bytes.fromhex("8899aabb"),
            model_name="org/model",
            kv_rank=42,
            object_group_id=9,
        ),
    ]
    sources: list[MemoryObj] = [
        _memory_obj(arena, 0, 17),
        _memory_obj(arena, _CHUNK_SIZE, 29),
        _memory_obj(arena, 2 * _CHUNK_SIZE, 37),
    ]
    expected = [bytes(obj.byte_array) for obj in sources]

    adapter = _make_posix_adapter(tmp_path, arena)
    try:
        status = adapter.report_status()
        assert status["storage_type"] == "FILE"
        assert status["supports_delete"] is True
        assert status["atomic_publication"] is True
        task_id = adapter.submit_store_task(keys, sources)
        _wait_for_fd(adapter.get_store_event_fd())
        assert adapter.pop_completed_store_tasks()[task_id].is_successful()
    finally:
        adapter.close()

    expected_names = {
        "org-SEP-model@0x0000002a@7@00112233@tenant.data",
        "org-SEP-model@0x0000002a@8@44556677.data",
        "org-SEP-model@0x0000002a@9@8899aabb.data",
    }
    assert {path.name for path in tmp_path.iterdir()} == expected_names

    destinations: list[MemoryObj] = [
        _memory_obj(arena, 3 * _CHUNK_SIZE, 0),
        _memory_obj(arena, 4 * _CHUNK_SIZE, 0),
        _memory_obj(arena, 5 * _CHUNK_SIZE, 0),
    ]

    adapter = _make_posix_adapter(tmp_path, arena)
    try:
        lookup_id = adapter.submit_lookup_and_lock_task(keys, {0: _EMPTY_LAYOUT})
        _wait_for_fd(adapter.get_lookup_and_lock_event_fd())
        lookup = adapter.query_lookup_and_lock_result(lookup_id)
        assert lookup is not None
        assert [lookup.test(index) for index in range(3)] == [True, True, True]

        load_id = adapter.submit_load_task(keys, destinations)
        _wait_for_fd(adapter.get_load_event_fd())
        loaded = adapter.query_load_result(load_id)
        assert loaded is not None
        assert [loaded.test(index) for index in range(3)] == [True, True, True]
        assert [bytes(obj.byte_array) for obj in destinations] == expected

        adapter.submit_unlock(keys)
        adapter.delete(keys)
        assert not list(tmp_path.iterdir())
    finally:
        adapter.close()


@requires_nixl_integration
@requires_nixl_extension
def test_posix_rejects_out_of_arena_and_accepts_unaligned_buffered_io(
    tmp_path: Path,
) -> None:
    """Reject foreign buffers while allowing unaligned buffered transfers."""
    _, arena = _aligned_arena(2 * _CHUNK_SIZE)
    _, foreign_arena = _aligned_arena(_CHUNK_SIZE)
    valid = _memory_obj(arena, _CHUNK_SIZE, 11)
    foreign = _memory_obj(foreign_arena, 0, 13)
    misaligned_tensor = arena[1 : 1 + _CHUNK_SIZE]
    misaligned = TensorMemoryObj(
        misaligned_tensor,
        MemoryObjMetadata(
            shape=torch.Size([_CHUNK_SIZE]),
            dtype=torch.uint8,
            address=1,
            phy_size=_CHUNK_SIZE,
            fmt=MemoryFormat.BINARY_BUFFER,
            ref_count=1,
        ),
        parent_allocator=None,
    )
    keys = [
        ObjectKey(ObjectKey.IntHash2Bytes(1), "model", 0),
        ObjectKey(ObjectKey.IntHash2Bytes(2), "model", 0),
        ObjectKey(ObjectKey.IntHash2Bytes(3), "model", 0),
    ]

    adapter = _make_posix_adapter(tmp_path, arena)
    try:
        valid_id = adapter.submit_store_task([keys[0]], [valid])
        _wait_for_fd(adapter.get_store_event_fd())
        assert adapter.pop_completed_store_tasks()[valid_id].is_successful()

        foreign_id = adapter.submit_store_task([keys[1]], [foreign])
        _wait_for_fd(adapter.get_store_event_fd())
        assert not adapter.pop_completed_store_tasks()[foreign_id].is_successful()
        misaligned_id = adapter.submit_store_task([keys[2]], [misaligned])
        _wait_for_fd(adapter.get_store_event_fd())
        assert adapter.pop_completed_store_tasks()[misaligned_id].is_successful()

        recovery_id = adapter.submit_store_task([keys[1]], [valid])
        _wait_for_fd(adapter.get_store_event_fd())
        assert adapter.pop_completed_store_tasks()[recovery_id].is_successful()
        assert {path.name for path in tmp_path.iterdir()} == {
            "model@0x00000000@0@00000001.data",
            "model@0x00000000@0@00000002.data",
            "model@0x00000000@0@00000003.data",
        }
    finally:
        adapter.close()


@requires_nixl_integration
@requires_nixl_extension
def test_posix_repeated_round_trips_release_file_descriptors(
    tmp_path: Path,
) -> None:
    """Return to post-initialization fd baseline and release it on close."""
    _, arena = _aligned_arena(4 * _CHUNK_SIZE)
    keys = [
        ObjectKey(ObjectKey.IntHash2Bytes(index), "fd/model", 1, index)
        for index in range(1, 3)
    ]
    sources: list[MemoryObj] = [
        _memory_obj(arena, 0, 61),
        _memory_obj(arena, _CHUNK_SIZE, 67),
    ]
    destinations: list[MemoryObj] = [
        _memory_obj(arena, 2 * _CHUNK_SIZE, 0),
        _memory_obj(arena, 3 * _CHUNK_SIZE, 0),
    ]
    bootstrap = _make_posix_adapter(tmp_path, arena)
    bootstrap.close()
    post_initialization_baseline = len(os.listdir("/proc/self/fd"))

    adapter = _make_posix_adapter(tmp_path, arena)
    try:
        # Warm up plugin and worker paths before establishing the fd baseline.
        store_id = adapter.submit_store_task(keys, sources)
        _wait_for_store_tasks(adapter, {store_id})
        load_id = adapter.submit_load_task(keys, destinations)
        _wait_for_fd(adapter.get_load_event_fd())
        loaded = adapter.query_load_result(load_id)
        assert loaded is not None
        assert all(loaded.test(index) for index in range(len(keys)))
        initialized_baseline = len(os.listdir("/proc/self/fd"))

        for _ in range(5):
            store_id = adapter.submit_store_task(keys, sources)
            _wait_for_store_tasks(adapter, {store_id})
            load_id = adapter.submit_load_task(keys, destinations)
            _wait_for_fd(adapter.get_load_event_fd())
            loaded = adapter.query_load_result(load_id)
            assert loaded is not None
            assert all(loaded.test(index) for index in range(len(keys)))
            assert len(os.listdir("/proc/self/fd")) == initialized_baseline
    finally:
        adapter.close()

    assert len(os.listdir("/proc/self/fd")) == post_initialization_baseline
    assert not list(tmp_path.glob("*.tmp.*"))


@requires_nixl_integration
@requires_nixl_extension
def test_posix_concurrent_thread_atomic_publication(tmp_path: Path) -> None:
    """Publish one complete file from concurrent threads sharing an adapter."""
    _, arena = _aligned_arena(2 * _CHUNK_SIZE)
    key = ObjectKey(ObjectKey.IntHash2Bytes(77), "shared/model", 3, 5)
    fill_values = (71, 83)
    sources: list[MemoryObj] = [
        _memory_obj(arena, index * _CHUNK_SIZE, fill_value)
        for index, fill_value in enumerate(fill_values)
    ]
    adapter = _make_posix_adapter(tmp_path, arena, num_workers=2)
    final_path = tmp_path / "shared-SEP-model@0x00000003@5@0000004d.data"
    stop_observer = threading.Event()
    observed_contents: list[bytes] = []
    start = threading.Barrier(len(sources))
    task_ids: list[int] = []
    task_ids_lock = threading.Lock()

    def submit(source: MemoryObj) -> None:
        """Submit one store when both test threads reach the barrier."""
        start.wait(timeout=10.0)
        task_id = adapter.submit_store_task([key], [source])
        with task_ids_lock:
            task_ids.append(task_id)

    def observe_publication() -> None:
        """Record every visible final-file state during publication."""
        while not stop_observer.wait(0.0005):
            try:
                observed_contents.append(final_path.read_bytes())
            except FileNotFoundError:
                pass

    threads = [threading.Thread(target=submit, args=(source,)) for source in sources]
    observer = threading.Thread(target=observe_publication)
    try:
        observer.start()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10.0)
            assert not thread.is_alive()
        assert len(task_ids) == len(sources)
        _wait_for_store_tasks(adapter, set(task_ids))
    finally:
        stop_observer.set()
        observer.join(timeout=10.0)
        assert not observer.is_alive()
        adapter.close()

    paths = list(tmp_path.iterdir())
    assert [path.name for path in paths] == [
        "shared-SEP-model@0x00000003@5@0000004d.data"
    ]
    contents = paths[0].read_bytes()
    assert len(contents) == _CHUNK_SIZE
    complete_contents = {bytes([value]) * _CHUNK_SIZE for value in fill_values}
    assert contents in complete_contents
    assert all(observed in complete_contents for observed in observed_contents)
    assert not list(tmp_path.glob("*.tmp.*"))


@requires_nixl_integration
@requires_nixl_extension
def test_posix_direct_io_batch_round_trip(tmp_path: Path) -> None:
    """Round-trip a path-mode batch with direct I/O when supported."""
    supported, reason = _supports_direct_io(tmp_path)
    if not supported:
        pytest.skip(reason)

    _, arena = _aligned_arena(4 * _CHUNK_SIZE)
    keys = [
        ObjectKey(ObjectKey.IntHash2Bytes(index), "direct/model", 2, index)
        for index in range(1, 3)
    ]
    sources: list[MemoryObj] = [
        _memory_obj(arena, 0, 101),
        _memory_obj(arena, _CHUNK_SIZE, 103),
    ]
    destinations: list[MemoryObj] = [
        _memory_obj(arena, 2 * _CHUNK_SIZE, 0),
        _memory_obj(arena, 3 * _CHUNK_SIZE, 0),
    ]
    expected = [bytes(source.byte_array) for source in sources]
    adapter = _make_posix_adapter(tmp_path, arena, use_direct_io=True)
    try:
        store_id = adapter.submit_store_task(keys, sources)
        _wait_for_store_tasks(adapter, {store_id})
        load_id = adapter.submit_load_task(keys, destinations)
        _wait_for_fd(adapter.get_load_event_fd())
        loaded = adapter.query_load_result(load_id)
        assert loaded is not None
        assert all(loaded.test(index) for index in range(len(keys)))
        assert [bytes(obj.byte_array) for obj in destinations] == expected
    finally:
        adapter.close()

    assert not list(tmp_path.glob("*.tmp.*"))


@requires_nixl_integration
@requires_nixl_extension
def test_posix_client_direct_io_aligned_round_trip(tmp_path: Path) -> None:
    """Round-trip fully aligned buffers through the public client.

    Both descriptors qualify for direct I/O, so skip when the filesystem
    does not accept O_DIRECT.
    """
    supported, reason = _supports_direct_io(tmp_path)
    if not supported:
        pytest.skip(reason)

    stride = _direct_io_stride(os.statvfs(str(tmp_path)).f_bsize)
    _, arena = _aligned_arena_to(4 * stride, stride)
    keys = [_client_key(1), _client_key(2)]
    source_views = [
        _arena_view(arena, 0, stride),
        _arena_view(arena, stride, stride),
    ]
    arena[0:stride].fill_(101)
    arena[stride : 2 * stride].fill_(103)
    destination_views = [
        _arena_view(arena, 2 * stride, stride),
        _arena_view(arena, 3 * stride, stride),
    ]
    arena[2 * stride : 4 * stride].zero_()
    expected = [bytes(view) for view in source_views]

    client = _make_posix_client(tmp_path, arena, enable_reactor=True)
    try:
        assert client.supports_direct_io
        _client_overlap_store(client, keys, source_views)
        _client_overlap_load(client, keys, destination_views)
    finally:
        client.close()

    assert [bytes(view) for view in destination_views] == expected
    assert not list(tmp_path.glob("*.tmp.*"))


@requires_nixl_integration
@requires_nixl_extension
def test_posix_client_direct_io_misaligned_address_round_trip(
    tmp_path: Path,
) -> None:
    """Round-trip a block-length buffer whose address is not block aligned.

    The descriptor silently falls back to buffered I/O, so this passes
    regardless of filesystem O_DIRECT support (no probe gating).
    """
    block_size = os.statvfs(str(tmp_path)).f_bsize
    stride = _direct_io_stride(block_size)
    _, arena = _aligned_arena_to(4 * stride, stride)
    key = _client_key(1)
    # Source and destination begin one byte into an aligned chunk.
    source_view = _arena_view(arena, 1, block_size)
    arena[1 : 1 + block_size].fill_(55)
    destination_view = _arena_view(arena, 2 * stride + 1, block_size)
    arena[2 * stride + 1 : 2 * stride + 1 + block_size].zero_()
    expected = bytes(source_view)

    client = _make_posix_client(tmp_path, arena)
    try:
        _client_round_trip(client, [key], [source_view], [destination_view])
    finally:
        client.close()

    assert bytes(destination_view) == expected
    assert not list(tmp_path.glob("*.tmp.*"))


@requires_nixl_integration
@requires_nixl_extension
def test_posix_client_direct_io_misaligned_length_round_trip(
    tmp_path: Path,
) -> None:
    """Round-trip an unaligned length and verify the stored file size.

    The exact unaligned length reaches the C++ connector (the client does
    no padding), so the descriptor uses buffered I/O and this passes
    regardless of filesystem O_DIRECT support.
    """
    block_size = os.statvfs(str(tmp_path)).f_bsize
    stride = _direct_io_stride(block_size)
    unaligned_length = block_size + 123
    _, arena = _aligned_arena_to(4 * stride, stride)
    key = _client_key(1)
    source_view = _arena_view(arena, 0, unaligned_length)
    arena[0:unaligned_length].fill_(77)
    destination_view = _arena_view(arena, 2 * stride, unaligned_length)
    arena[2 * stride : 2 * stride + unaligned_length].zero_()
    expected = bytes(source_view)

    client = _make_posix_client(tmp_path, arena)
    try:
        _client_round_trip(client, [key], [source_view], [destination_view])
    finally:
        client.close()

    assert bytes(destination_view) == expected
    stored_files = list(tmp_path.glob("*.data"))
    assert len(stored_files) == 1
    assert stored_files[0].stat().st_size == unaligned_length
    assert not list(tmp_path.glob("*.tmp.*"))


@requires_nixl_integration
@requires_nixl_extension
def test_posix_client_direct_io_mixed_batch_round_trip(tmp_path: Path) -> None:
    """Round-trip one batch mixing direct and buffered descriptors.

    The fully aligned buffer uses direct I/O while the misaligned-address
    and misaligned-length buffers fall back to buffered I/O, all inside
    the same batched NIXL request, so skip when O_DIRECT is unsupported.
    """
    supported, reason = _supports_direct_io(tmp_path)
    if not supported:
        pytest.skip(reason)

    block_size = os.statvfs(str(tmp_path)).f_bsize
    stride = _direct_io_stride(block_size)
    slot = 2 * stride
    _, arena = _aligned_arena_to(6 * slot, stride)
    keys = [_client_key(1), _client_key(2), _client_key(3)]
    # Fully aligned (direct), misaligned address, and misaligned length.
    lengths = [stride, block_size, block_size + 123]
    source_offsets = [0, slot + 1, 2 * slot]
    destination_offsets = [3 * slot, 4 * slot + 1, 5 * slot]
    source_views = [
        _arena_view(arena, offset, length)
        for offset, length in zip(source_offsets, lengths, strict=True)
    ]
    destination_views = [
        _arena_view(arena, offset, length)
        for offset, length in zip(destination_offsets, lengths, strict=True)
    ]
    for fill, offset, length in zip((11, 22, 33), source_offsets, lengths, strict=True):
        arena[offset : offset + length].fill_(fill)
    for offset, length in zip(destination_offsets, lengths, strict=True):
        arena[offset : offset + length].zero_()
    expected = [bytes(view) for view in source_views]

    client = _make_posix_client(tmp_path, arena)
    try:
        _client_round_trip(client, keys, source_views, destination_views)
    finally:
        client.close()

    assert [bytes(view) for view in destination_views] == expected
    expected_sizes = {
        "model@0x00000000@0@00000001.data": lengths[0],
        "model@0x00000000@0@00000002.data": lengths[1],
        "model@0x00000000@0@00000003.data": lengths[2],
    }
    actual_sizes = {path.name: path.stat().st_size for path in tmp_path.glob("*.data")}
    assert actual_sizes == expected_sizes
    assert not list(tmp_path.glob("*.tmp.*"))


@requires_nixl_integration
@requires_nixl_extension
def test_posix_client_direct_io_fallback_releases_file_descriptors(
    tmp_path: Path,
) -> None:
    """Return to the fd baseline after repeated unaligned round-trips."""
    block_size = os.statvfs(str(tmp_path)).f_bsize
    stride = _direct_io_stride(block_size)
    slot = 2 * stride
    _, arena = _aligned_arena_to(4 * slot, stride)
    keys = [_client_key(1), _client_key(2)]
    # Misaligned address and misaligned length: both use buffered I/O.
    lengths = [block_size, block_size + 123]
    source_offsets = [1, slot]
    destination_offsets = [2 * slot + 1, 3 * slot]
    source_views = [
        _arena_view(arena, offset, length)
        for offset, length in zip(source_offsets, lengths, strict=True)
    ]
    destination_views = [
        _arena_view(arena, offset, length)
        for offset, length in zip(destination_offsets, lengths, strict=True)
    ]
    for fill, offset, length in zip((61, 67), source_offsets, lengths, strict=True):
        arena[offset : offset + length].fill_(fill)
    expected = [bytes(view) for view in source_views]

    bootstrap = _make_posix_client(tmp_path, arena)
    bootstrap.close()
    post_initialization_baseline = len(os.listdir("/proc/self/fd"))

    client = _make_posix_client(tmp_path, arena)
    try:
        # Warm up plugin and worker paths before establishing the fd baseline.
        _client_round_trip(client, keys, source_views, destination_views)
        assert [bytes(view) for view in destination_views] == expected
        initialized_baseline = len(os.listdir("/proc/self/fd"))

        for _ in range(5):
            for offset, length in zip(destination_offsets, lengths, strict=True):
                arena[offset : offset + length].zero_()
            _client_round_trip(client, keys, source_views, destination_views)
            assert [bytes(view) for view in destination_views] == expected
            assert len(os.listdir("/proc/self/fd")) == initialized_baseline
    finally:
        client.close()

    assert len(os.listdir("/proc/self/fd")) == post_initialization_baseline
    assert not list(tmp_path.glob("*.tmp.*"))


@requires_nixl_integration
@requires_nixl_extension
def test_failed_plugin_initialization_rolls_back_resources(tmp_path: Path) -> None:
    """Repeated plugin-discovery failures leak no descriptors or files."""
    _, arena = _aligned_arena(_CHUNK_SIZE)
    descriptor = L1MemoryDesc(
        ptr=arena.data_ptr(),
        size=arena.numel(),
        align_bytes=_ALIGNMENT,
    )
    config = NixlNativeL2AdapterConfig.from_dict(
        {
            "backend": "NO_SUCH_NIXL_BACKEND",
            "backend_params": {
                "file_path": str(tmp_path),
                "use_direct_io": "false",
            },
            "num_workers": 2,
        }
    )
    descriptor_count = len(os.listdir("/proc/self/fd"))

    for _ in range(3):
        with pytest.raises(RuntimeError, match="plugin discovery"):
            create_l2_adapter(config, descriptor)

    assert len(os.listdir("/proc/self/fd")) == descriptor_count
    assert not list(tmp_path.iterdir())


@requires_nixl_object_integration
@requires_nixl_extension
def test_object_public_round_trip_and_capabilities() -> None:
    """Exercise whole-object store, lookup, and load through the public API."""
    endpoint = os.environ.get("LMCACHE_NIXL_OBJECT_ENDPOINT")
    bucket = os.environ.get("LMCACHE_NIXL_OBJECT_BUCKET")
    if not endpoint or not bucket:
        pytest.skip("OBJ integration requires endpoint and bucket environment values")

    _, arena = _aligned_arena(4 * _CHUNK_SIZE)
    keys = [
        ObjectKey(
            chunk_hash=bytes.fromhex("00112233"),
            model_name="lmcache/nixl-native-integration",
            kv_rank=42,
            object_group_id=7,
            cache_salt="tenant",
        ),
        ObjectKey(
            chunk_hash=bytes.fromhex("44556677"),
            model_name="lmcache/nixl-native-integration",
            kv_rank=42,
            object_group_id=8,
        ),
    ]
    sources: list[MemoryObj] = [
        _memory_obj(arena, 0, 41),
        _memory_obj(arena, _CHUNK_SIZE, 53),
    ]
    expected = [bytes(obj.byte_array) for obj in sources]
    config = NixlNativeL2AdapterConfig.from_dict(
        {
            "backend": "OBJ",
            "backend_params": {
                "bucket": bucket,
                "endpoint_override": endpoint,
                "scheme": os.environ.get("LMCACHE_NIXL_OBJECT_SCHEME", "https"),
                "use_virtual_addressing": "false",
            },
            "num_workers": 1,
        }
    )
    descriptor = L1MemoryDesc(
        ptr=arena.data_ptr(),
        size=arena.numel(),
        align_bytes=_ALIGNMENT,
    )
    adapter = create_l2_adapter(config, descriptor)
    try:
        status = adapter.report_status()
        assert status["storage_type"] == "OBJECT"
        assert status["supports_delete"] is False
        assert status["atomic_publication"] is False
        assert "backend_params" not in status

        store_id = adapter.submit_store_task(keys, sources)
        _wait_for_fd(adapter.get_store_event_fd(), timeout=30.0)
        assert adapter.pop_completed_store_tasks()[store_id].is_successful()

        missing = ObjectKey(
            chunk_hash=uuid.uuid4().bytes,
            model_name="lmcache/nixl-native-missing",
            kv_rank=42,
            object_group_id=9,
        )
        lookup_id = adapter.submit_lookup_and_lock_task(
            [*keys, missing], {0: _EMPTY_LAYOUT}
        )
        _wait_for_fd(adapter.get_lookup_and_lock_event_fd(), timeout=30.0)
        lookup = adapter.query_lookup_and_lock_result(lookup_id)
        assert lookup is not None
        assert [lookup.test(index) for index in range(3)] == [True, True, False]

        destinations: list[MemoryObj] = [
            _memory_obj(arena, 2 * _CHUNK_SIZE, 0),
            _memory_obj(arena, 3 * _CHUNK_SIZE, 0),
        ]
        load_id = adapter.submit_load_task(keys, destinations)
        _wait_for_fd(adapter.get_load_event_fd(), timeout=30.0)
        loaded = adapter.query_load_result(load_id)
        assert loaded is not None
        assert [loaded.test(index) for index in range(2)] == [True, True]
        assert bytes(destinations[0].byte_array) == expected[0]
        assert bytes(destinations[1].byte_array) == expected[1]
        adapter.submit_unlock(keys)
    finally:
        adapter.close()


@requires_nixl_rados_integration
def test_rados_reactor_multi_key_round_trip() -> None:
    """Overlap salted RADOS stores and loads on one worker, then verify all."""
    params = _rados_backend_params()
    salt = _live_object_salt()
    _, arena = _aligned_arena(8 * _CHUNK_SIZE)
    keys, sources, destinations, expected = _object_round_trip_views(
        arena, 4, _CHUNK_SIZE, salt
    )
    client = _make_reactor_backend_client("RADOS", params, arena, enable_reactor=True)
    try:
        _client_overlap_store(client, keys, sources, timeout=30.0)
        _client_overlap_load(client, keys, destinations, timeout=30.0)
    finally:
        client.close()
    assert [bytes(view) for view in destinations] == expected


@requires_nixl_rados_integration
def test_rados_reactor_enable_disable_parity() -> None:
    """Reactor-on and serial RADOS clients read each other's salted bytes."""
    params = _rados_backend_params()
    salt = _live_object_salt()
    _, arena = _aligned_arena(4 * _CHUNK_SIZE)
    keys, sources, destinations, expected = _object_round_trip_views(
        arena, 2, _CHUNK_SIZE, salt
    )
    serial = _make_reactor_backend_client("RADOS", params, arena, enable_reactor=False)
    reactor = _make_reactor_backend_client("RADOS", params, arena, enable_reactor=True)
    try:
        _client_overlap_store(reactor, keys, sources, timeout=30.0)
        _client_load(serial, keys, destinations, timeout=30.0)
        assert [bytes(view) for view in destinations] == expected
        for index in range(len(sources)):
            arena[index * _CHUNK_SIZE : (index + 1) * _CHUNK_SIZE].fill_(199 + index)
        second_payload = [bytes(view) for view in sources]
        _client_store(serial, keys, sources, timeout=30.0)
        _client_overlap_load(reactor, keys, destinations, timeout=30.0)
        assert [bytes(view) for view in destinations] == second_payload
    finally:
        reactor.close()
        serial.close()


@requires_nixl_redis_integration
def test_redis_reactor_multi_key_round_trip() -> None:
    """Overlap salted REDIS stores and loads on one worker, then verify all."""
    params = _redis_backend_params()
    salt = _live_object_salt()
    _, arena = _aligned_arena(8 * _CHUNK_SIZE)
    keys, sources, destinations, expected = _object_round_trip_views(
        arena, 4, _CHUNK_SIZE, salt
    )
    client = _make_reactor_backend_client("REDIS", params, arena, enable_reactor=True)
    try:
        _client_overlap_store(client, keys, sources, timeout=30.0)
        _client_overlap_load(client, keys, destinations, timeout=30.0)
    finally:
        client.close()
    assert [bytes(view) for view in destinations] == expected


@requires_nixl_redis_integration
def test_redis_reactor_enable_disable_parity() -> None:
    """Reactor-on and serial REDIS clients read each other's salted bytes."""
    params = _redis_backend_params()
    salt = _live_object_salt()
    _, arena = _aligned_arena(4 * _CHUNK_SIZE)
    keys, sources, destinations, expected = _object_round_trip_views(
        arena, 2, _CHUNK_SIZE, salt
    )
    serial = _make_reactor_backend_client("REDIS", params, arena, enable_reactor=False)
    reactor = _make_reactor_backend_client("REDIS", params, arena, enable_reactor=True)
    try:
        _client_overlap_store(reactor, keys, sources, timeout=30.0)
        _client_load(serial, keys, destinations, timeout=30.0)
        assert [bytes(view) for view in destinations] == expected
        for index in range(len(sources)):
            arena[index * _CHUNK_SIZE : (index + 1) * _CHUNK_SIZE].fill_(199 + index)
        second_payload = [bytes(view) for view in sources]
        _client_store(serial, keys, sources, timeout=30.0)
        _client_overlap_load(reactor, keys, destinations, timeout=30.0)
        assert [bytes(view) for view in destinations] == second_payload
    finally:
        reactor.close()
        serial.close()
