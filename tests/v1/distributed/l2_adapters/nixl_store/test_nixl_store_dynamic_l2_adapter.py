# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for DynamicNixlStoreL2Adapter with POSIX backend.

Tests cover the L2AdapterInterface contract, dynamic file operations,
persist, secondary lookup, and capacity management.
"""

# Standard
from pathlib import Path
from unittest.mock import patch
import asyncio
import errno
import inspect
import os
import select
import shutil
import tempfile
import threading
import time

# Third Party
import pytest
import torch

nixl = pytest.importorskip("nixl")

# First Party
from lmcache import torch_device_type  # noqa: E402
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey  # noqa: E402
from lmcache.v1.distributed.internal_api import (  # noqa: E402
    L1MemoryDesc,
    L2AdapterListener,
    L2StoreResult,
)
from lmcache.v1.distributed.l2_adapters.base import L2TaskId  # noqa: E402
from lmcache.v1.distributed.l2_adapters.config import PersistConfig  # noqa: E402
from lmcache.v1.distributed.l2_adapters.nixl_store_agents.dynamic_nixl_store_agent import (  # noqa: E402, E501
    DynamicNixlStorageAgent,
    _object_key_to_filename,
    _object_key_to_relpath,
)
from lmcache.v1.distributed.l2_adapters.nixl_store_agents.file_dynamic_nixl_store_agent import (  # noqa: E402, E501
    FileDynamicNixlStorageAgent,
)
from lmcache.v1.distributed.l2_adapters.nixl_store_dynamic_l2_adapter import (  # noqa: E402, E501
    DynamicNixlStoreL2Adapter,
    DynamicNixlStoreL2AdapterConfig,
)
from lmcache.v1.memory_management import (  # noqa: E402
    MemoryFormat,
    MemoryObj,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from lmcache.v1.platform import consume_fd  # noqa: E402

_EMPTY_LAYOUT = MemoryLayoutDesc(shapes=[], dtypes=[])


class _RecordingListener(L2AdapterListener):
    """Listener that records all events for inspection in tests."""

    def __init__(self) -> None:
        self.stored: list[list[ObjectKey]] = []
        self.accessed: list[list[ObjectKey]] = []
        self.deleted: list[list[ObjectKey]] = []

    def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        self.stored.append(list(keys))

    def on_l2_keys_accessed(self, keys: list[ObjectKey]) -> None:
        self.accessed.append(list(keys))

    def on_l2_keys_deleted(self, keys: list[ObjectKey]) -> None:
        self.deleted.append(list(keys))


# =============================================================================
# Constants
# =============================================================================

PAGE_SIZE = 4096  # 4 KB per page
NUM_BUFFER_PAGES = 20  # pages in the registered memory buffer
MAX_CAPACITY_GB = 0.001  # ~1 MB

if torch_device_type == "xpu":
    pytest.skip(
        (
            "Skip on XPU: in vllm/vllm-openai-xpu:v0.26.0, "
            "NIXL dynamic store backends are unavailable at runtime "
            "(including POSIX), adapter init can fail with "
            "NIXL_ERR_NOT_FOUND, so this suite is not runnable "
            "on XPU in the current test environment."
        ),
        allow_module_level=True,
    )


def test_dynamic_nixl_storage_agent_is_abstract() -> None:
    """The backend-neutral storage agent must only be used via a subclass."""
    assert inspect.isabstract(DynamicNixlStorageAgent)
    assert issubclass(FileDynamicNixlStorageAgent, DynamicNixlStorageAgent)
    assert not inspect.isabstract(FileDynamicNixlStorageAgent)


def test_file_agent_creates_directory_before_nixl_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A directory creation failure must not initialize NIXL resources."""
    base_initialized = False

    def fake_base_init(
        self: DynamicNixlStorageAgent,
        device: str,
        backend: str,
        backend_params: dict[str, str],
        l1_memory_desc: L1MemoryDesc,
    ) -> None:
        del self, device, backend, backend_params, l1_memory_desc
        nonlocal base_initialized
        base_initialized = True

    def raise_permission_error(path: str, exist_ok: bool) -> None:
        del path, exist_ok
        raise PermissionError("cannot create storage directory")

    monkeypatch.setattr(DynamicNixlStorageAgent, "__init__", fake_base_init)
    monkeypatch.setattr(os, "makedirs", raise_permission_error)

    with pytest.raises(PermissionError, match="cannot create storage directory"):
        FileDynamicNixlStorageAgent(
            device="cpu",
            backend="POSIX",
            backend_params={"file_path": "/unwritable", "use_direct_io": "false"},
            l1_memory_desc=L1MemoryDesc(ptr=0, size=0, align_bytes=1),
        )

    assert not base_initialized


# =============================================================================
# Test Helpers
# =============================================================================


def create_object_key(
    chunk_id: int,
    model_name: str = "test_model",
    cache_salt: str = "",
) -> ObjectKey:
    """Create a test ObjectKey with the given chunk ID."""
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name=model_name,
        kv_rank=0,
        cache_salt=cache_salt,
    )


def create_memory_obj(
    buffer: torch.Tensor,
    page_index: int,
    fill_value: float = 1.0,
    num_pages: int = 1,
) -> TensorMemoryObj:
    """Create a TensorMemoryObj that references page(s) in the registered buffer."""
    obj_size = PAGE_SIZE * num_pages
    start = page_index * PAGE_SIZE
    end = start + obj_size
    num_floats = obj_size // 4

    raw_data = buffer[start:end].view(torch.float32)
    raw_data.fill_(fill_value)

    metadata = MemoryObjMetadata(
        shape=torch.Size([num_floats]),
        dtype=torch.float32,
        address=page_index * PAGE_SIZE,
        phy_size=obj_size,
        fmt=MemoryFormat.KV_2LTD,
        ref_count=1,
    )
    return TensorMemoryObj(raw_data, metadata, parent_allocator=None)


def wait_for_event_fd(event_fd: int, timeout: float = 5.0) -> bool:
    """Wait for an event fd to be signaled."""
    poll = select.poll()
    poll.register(event_fd, select.POLLIN)
    events = poll.poll(timeout * 1000)
    if events:
        try:
            consume_fd(event_fd)
        except BlockingIOError:
            pass
        return True
    return False


def _drain_scheduled_unlocks(
    adpt: DynamicNixlStoreL2Adapter, barrier_key: ObjectKey
) -> None:
    """Deterministically wait until previously scheduled unlocks have run.

    Event-loop callbacks run FIFO, so an eventfd-signaled lookup of a
    never-stored ``barrier_key`` finishes strictly after every unlock.
    """
    task_id = adpt.submit_lookup_and_lock_task([barrier_key], {0: _EMPTY_LAYOUT})
    assert wait_for_event_fd(adpt.get_lookup_and_lock_event_fd(), timeout=5.0)
    bitmap = adpt.query_lookup_and_lock_result(task_id)
    assert bitmap is not None
    assert not bitmap.test(0)


def create_adapter_for_path(
    file_path: Path,
    buffer: torch.Tensor,
    *,
    persist_enabled: bool = False,
    shard_dirs: bool = False,
    shared: bool = False,
) -> tuple[
    DynamicNixlStoreL2Adapter,
    L1MemoryDesc,
    DynamicNixlStoreL2AdapterConfig,
]:
    """Create a POSIX dynamic adapter using ``file_path``."""
    l1_memory = L1MemoryDesc(
        ptr=buffer.data_ptr(),
        size=buffer.numel(),
        align_bytes=PAGE_SIZE,
    )
    config = DynamicNixlStoreL2AdapterConfig(
        backend="POSIX",
        backend_params={
            "file_path": str(file_path),
            "use_direct_io": "false",
            "max_capacity_gb": str(MAX_CAPACITY_GB),
            "shard_dirs": str(shard_dirs).lower(),
        },
    )
    config.persist_config = PersistConfig(persist_enabled=persist_enabled)
    config.shared = shared
    return DynamicNixlStoreL2Adapter(config, l1_memory), l1_memory, config


def store_and_wait(
    adapter: DynamicNixlStoreL2Adapter,
    keys: list[ObjectKey],
    objects: list[MemoryObj],
) -> None:
    """Store objects and assert successful asynchronous completion."""
    task_id = adapter.submit_store_task(keys, objects)
    assert wait_for_event_fd(adapter.get_store_event_fd())
    result = adapter.pop_completed_store_tasks()[task_id]
    assert result.is_successful()


def list_data_files(file_path: Path) -> list[str]:
    """Return sorted data-file paths relative to ``file_path``."""
    return sorted(
        str(path.relative_to(file_path))
        for path in file_path.rglob("*.bin")
        if path.is_file()
    )


# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def adapter():
    """Create a DynamicNixlStoreL2Adapter with POSIX backend.

    Yields (adapter, buffer) so tests can create memory objects that
    reference pages inside the registered buffer.
    """
    tmp_dir = tempfile.mkdtemp(prefix="nixl_dyn_l2_test_")

    buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8, device="cpu")

    l1_memory = L1MemoryDesc(
        ptr=buffer.data_ptr(),
        size=buffer.numel(),
        align_bytes=PAGE_SIZE,
    )

    config = DynamicNixlStoreL2AdapterConfig(
        backend="POSIX",
        backend_params={
            "file_path": tmp_dir,
            "use_direct_io": "false",
            "max_capacity_gb": str(MAX_CAPACITY_GB),
        },
    )
    adpt = DynamicNixlStoreL2Adapter(config, l1_memory)

    yield adpt, buffer, tmp_dir

    adpt.close()
    shutil.rmtree(tmp_dir, ignore_errors=True)


@pytest.fixture
def adapter_with_persist():
    """Create a DynamicNixlStoreL2Adapter with persist enabled.

    Yields (adapter, buffer, tmp_dir, l1_memory, config) and does NOT call
    close() — tests manage the lifecycle themselves.
    """
    tmp_dir = tempfile.mkdtemp(prefix="nixl_dyn_l2_persist_test_")

    buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8, device="cpu")

    l1_memory = L1MemoryDesc(
        ptr=buffer.data_ptr(),
        size=buffer.numel(),
        align_bytes=PAGE_SIZE,
    )

    config = DynamicNixlStoreL2AdapterConfig(
        backend="POSIX",
        backend_params={
            "file_path": tmp_dir,
            "use_direct_io": "false",
            "max_capacity_gb": str(MAX_CAPACITY_GB),
        },
    )
    config.persist_config = PersistConfig(persist_enabled=True)
    adpt = DynamicNixlStoreL2Adapter(config, l1_memory)

    yield adpt, buffer, tmp_dir, l1_memory, config

    shutil.rmtree(tmp_dir, ignore_errors=True)


# =============================================================================
# Dynamic Storage Agent Tests
# =============================================================================


class TestDynamicStorageAgent:
    """Tests for storage-agent selection and common agent behavior."""

    def test_file_backend_creates_file_storage_agent(self, adapter) -> None:
        """A file backend selects the file-specific storage agent."""
        adpt, _, _ = adapter

        assert isinstance(adpt.nixl_agent, FileDynamicNixlStorageAgent)

    @pytest.mark.parametrize("operation", ["dynamic_store", "dynamic_load"])
    @pytest.mark.parametrize("stage", ["get_xfer_descs", "prep_xfer_dlist"])
    def test_file_registration_rollback(self, adapter, operation, stage) -> None:
        """Preparation failures must return the file registration before close."""
        adpt, _, tmp_dir = adapter
        agent = adpt.nixl_agent
        key = create_object_key(1)
        path = Path(tmp_dir) / _object_key_to_filename(key)
        if operation == "dynamic_load":
            path.write_bytes(bytes(PAGE_SIZE))

        backend = agent.nixl_agent
        with (
            patch.object(backend, stage, side_effect=RuntimeError("prep failed")),
            patch.object(
                backend, "deregister_memory", wraps=backend.deregister_memory
            ) as deregister,
            pytest.raises(RuntimeError, match="prep failed"),
        ):
            asyncio.run(getattr(agent, operation)([0], key))

        deregister.assert_called_once()
        assert not list(Path(tmp_dir).glob("*.tmp.*"))

    def test_storage_agent_calculates_and_validates_page_indices(self, adapter) -> None:
        """The shared agent validates ranges and returns their page indices."""
        adpt, _, _ = adapter

        assert adpt.nixl_agent.get_memory_indices(PAGE_SIZE, PAGE_SIZE * 2) == [1, 2]

        with pytest.raises(ValueError, match="not aligned"):
            adpt.nixl_agent.get_memory_indices(PAGE_SIZE + 1, PAGE_SIZE)
        with pytest.raises(ValueError, match="not a multiple"):
            adpt.nixl_agent.get_memory_indices(PAGE_SIZE, PAGE_SIZE + 1)


# =============================================================================
# Event Fd Interface Tests
# =============================================================================


class TestEventFdInterface:
    def test_get_store_event_fd_returns_valid_fd(self, adapter):
        adpt, _, _ = adapter
        fd = adpt.get_store_event_fd()
        assert isinstance(fd, int)
        assert fd >= 0

    def test_get_lookup_and_lock_event_fd_returns_valid_fd(self, adapter):
        adpt, _, _ = adapter
        fd = adpt.get_lookup_and_lock_event_fd()
        assert isinstance(fd, int)
        assert fd >= 0

    def test_get_load_event_fd_returns_valid_fd(self, adapter):
        adpt, _, _ = adapter
        fd = adpt.get_load_event_fd()
        assert isinstance(fd, int)
        assert fd >= 0

    def test_event_fds_are_different(self, adapter):
        adpt, _, _ = adapter
        fds = {
            adpt.get_store_event_fd(),
            adpt.get_lookup_and_lock_event_fd(),
            adpt.get_load_event_fd(),
        }
        assert len(fds) == 3


# =============================================================================
# Store Interface Tests
# =============================================================================


class TestStoreInterface:
    def test_submit_store_task_returns_task_id(self, adapter):
        adpt, buf, _ = adapter
        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0)

        task_id = adpt.submit_store_task([key], [obj])
        assert isinstance(task_id, int)

    def test_submit_store_task_signals_event_fd(self, adapter):
        adpt, buf, _ = adapter
        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0)

        adpt.submit_store_task([key], [obj])
        assert wait_for_event_fd(adpt.get_store_event_fd())

    def test_pop_completed_store_tasks_returns_completed(self, adapter):
        adpt, buf, _ = adapter
        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0)

        task_id = adpt.submit_store_task([key], [obj])
        wait_for_event_fd(adpt.get_store_event_fd())

        completed = adpt.pop_completed_store_tasks()
        assert task_id in completed
        assert completed[task_id].is_successful()

    def test_store_creates_file_on_disk(self, adapter):
        adpt, buf, tmp_dir = adapter
        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0)

        adpt.submit_store_task([key], [obj])
        wait_for_event_fd(adpt.get_store_event_fd())

        expected_file = os.path.join(tmp_dir, _object_key_to_filename(key))
        assert os.path.exists(expected_file)

    def test_submit_multiple_store_tasks_unique_ids(self, adapter):
        adpt, buf, _ = adapter
        key1 = create_object_key(1)
        key2 = create_object_key(2)
        obj1 = create_memory_obj(buf, page_index=0)
        obj2 = create_memory_obj(buf, page_index=1)

        task_id1 = adpt.submit_store_task([key1], [obj1])
        task_id2 = adpt.submit_store_task([key2], [obj2])
        assert task_id1 != task_id2

    def test_waiting_store_retries_after_inflight_store_fails(self, adapter):
        """A store that overlaps a failed in-flight store stores the key itself."""
        adpt, buf, _ = adapter
        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0)
        agent = adpt.nixl_agent
        real_store = agent.dynamic_store
        calls = 0

        async def first_store_fails(mem_indices, store_key):
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.05)
            if calls == 1:
                raise RuntimeError("injected store failure")
            await real_store(mem_indices, store_key)

        with patch.object(agent, "dynamic_store", side_effect=first_store_fails):
            task_a = adpt.submit_store_task([key], [obj])
            task_b = adpt.submit_store_task([key], [obj])
            completed: dict[L2TaskId, L2StoreResult] = {}
            while len(completed) < 2:
                assert wait_for_event_fd(adpt.get_store_event_fd(), timeout=5.0)
                completed.update(adpt.pop_completed_store_tasks())

        assert not completed[task_a].is_successful()
        assert completed[task_b].is_successful()
        assert completed[task_b].bytes_transferred() == PAGE_SIZE
        assert adpt.get_usage().total_bytes_used == PAGE_SIZE


# =============================================================================
# Lookup and Lock Interface Tests
# =============================================================================


class TestLookupAndLockInterface:
    def test_lookup_nonexistent_key_returns_zeros(self, adapter):
        adpt, _, _ = adapter
        key = create_object_key(999)

        task_id = adpt.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())

        bitmap = adpt.query_lookup_and_lock_result(task_id)
        assert bitmap is not None
        assert not bitmap.test(0)

    def test_lookup_existing_key_returns_ones(self, adapter):
        adpt, buf, _ = adapter
        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0)

        # Store first
        adpt.submit_store_task([key], [obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()

        # Lookup
        task_id = adpt.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())

        bitmap = adpt.query_lookup_and_lock_result(task_id)
        assert bitmap is not None
        assert bitmap.test(0)

        # Unlock
        adpt.submit_unlock([key])

    def test_query_lookup_result_clears_result(self, adapter):
        adpt, _, _ = adapter
        key = create_object_key(1)

        task_id = adpt.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())

        result1 = adpt.query_lookup_and_lock_result(task_id)
        result2 = adpt.query_lookup_and_lock_result(task_id)
        assert result1 is not None
        assert result2 is None


# =============================================================================
# Load Interface Tests
# =============================================================================


class TestLoadInterface:
    def test_load_existing_key_copies_data(self, adapter):
        adpt, buf, _ = adapter
        key = create_object_key(1)
        store_obj = create_memory_obj(buf, page_index=0, fill_value=42.0)

        # Store
        adpt.submit_store_task([key], [store_obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()

        # Lookup and lock
        task_id = adpt.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())
        adpt.query_lookup_and_lock_result(task_id)

        # Load into a different page
        load_obj = create_memory_obj(buf, page_index=1, fill_value=0.0)
        task_id = adpt.submit_load_task([key], [load_obj])
        wait_for_event_fd(adpt.get_load_event_fd())

        bitmap = adpt.query_load_result(task_id)
        assert bitmap is not None
        assert bitmap.test(0)

        # Verify data was copied
        loaded_data = buf[PAGE_SIZE : 2 * PAGE_SIZE].view(torch.float32)
        assert torch.all(loaded_data == 42.0)

        adpt.submit_unlock([key])

    def test_load_multiple_keys_concurrent(self, adapter):
        """A multi-key load task reads every chunk correctly.

        Exercises the concurrent (gather-based) load loop: store several
        keys, then load them all in a single task and verify each landed in
        its own page with the right data.
        """
        adpt, buf, _ = adapter
        keys = [create_object_key(i) for i in range(1, 4)]
        fills = [11.0, 22.0, 33.0]
        store_objs = [
            create_memory_obj(buf, page_index=i, fill_value=fills[i]) for i in range(3)
        ]

        # Store all three
        adpt.submit_store_task(keys, store_objs)
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()

        # Lookup and lock
        task_id = adpt.submit_lookup_and_lock_task(keys, {0: _EMPTY_LAYOUT})
        wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())
        adpt.query_lookup_and_lock_result(task_id)

        # Load all three into separate pages (3, 4, 5) in ONE task
        load_objs = [
            create_memory_obj(buf, page_index=3 + i, fill_value=0.0) for i in range(3)
        ]
        task_id = adpt.submit_load_task(keys, load_objs)
        wait_for_event_fd(adpt.get_load_event_fd())

        bitmap = adpt.query_load_result(task_id)
        assert bitmap is not None
        for i in range(3):
            assert bitmap.test(i)
            page = 3 + i
            loaded = buf[page * PAGE_SIZE : (page + 1) * PAGE_SIZE].view(torch.float32)
            assert torch.all(loaded == fills[i])

        adpt.submit_unlock(keys)

    def test_load_partial_failure_marks_only_successful(self, adapter):
        """One chunk's failure must not discard the others in the same task.

        With ``asyncio.gather(..., return_exceptions=True)``, a single failed
        load (here: its backing file is removed) is reported as failed for
        that key while the sibling keys still load successfully.
        """
        adpt, buf, tmp_dir = adapter
        keys = [create_object_key(i) for i in range(1, 4)]
        fills = [11.0, 22.0, 33.0]
        store_objs = [
            create_memory_obj(buf, page_index=i, fill_value=fills[i]) for i in range(3)
        ]

        adpt.submit_store_task(keys, store_objs)
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()

        task_id = adpt.submit_lookup_and_lock_task(keys, {0: _EMPTY_LAYOUT})
        wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())
        adpt.query_lookup_and_lock_result(task_id)

        # Sabotage the middle key's backing file so its load raises.
        os.remove(os.path.join(tmp_dir, _object_key_to_filename(keys[1])))

        load_objs = [
            create_memory_obj(buf, page_index=3 + i, fill_value=0.0) for i in range(3)
        ]
        task_id = adpt.submit_load_task(keys, load_objs)
        wait_for_event_fd(adpt.get_load_event_fd())

        bitmap = adpt.query_load_result(task_id)
        assert bitmap is not None
        assert bitmap.test(0)  # loaded ok
        assert not bitmap.test(1)  # file removed -> failed, not crashed
        assert bitmap.test(2)  # loaded ok despite sibling failure

        # The two successful loads landed correct data.
        for i in (0, 2):
            page = 3 + i
            loaded = buf[page * PAGE_SIZE : (page + 1) * PAGE_SIZE].view(torch.float32)
            assert torch.all(loaded == fills[i])

        adpt.submit_unlock(keys)

    def test_query_load_result_clears_result(self, adapter):
        adpt, buf, _ = adapter
        key = create_object_key(1)
        store_obj = create_memory_obj(buf, page_index=0, fill_value=1.0)

        adpt.submit_store_task([key], [store_obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()

        task_id = adpt.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())
        adpt.query_lookup_and_lock_result(task_id)

        load_obj = create_memory_obj(buf, page_index=1)
        task_id = adpt.submit_load_task([key], [load_obj])
        wait_for_event_fd(adpt.get_load_event_fd())

        result1 = adpt.query_load_result(task_id)
        result2 = adpt.query_load_result(task_id)
        assert result1 is not None
        assert result2 is None

        adpt.submit_unlock([key])


# =============================================================================
# Store-Lookup-Load End-to-End Test
# =============================================================================


class TestEndToEnd:
    def test_store_lookup_load_workflow(self, adapter):
        adpt, buf, _ = adapter
        key = create_object_key(1)
        store_obj = create_memory_obj(buf, page_index=0, fill_value=99.0)

        # Store
        store_task = adpt.submit_store_task([key], [store_obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        completed = adpt.pop_completed_store_tasks()
        assert completed[store_task].is_successful()

        # Lookup
        lookup_task = adpt.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())
        bitmap = adpt.query_lookup_and_lock_result(lookup_task)
        assert bitmap is not None
        assert bitmap.test(0)

        # Load into different page
        load_obj = create_memory_obj(buf, page_index=2, fill_value=0.0)
        load_task = adpt.submit_load_task([key], [load_obj])
        wait_for_event_fd(adpt.get_load_event_fd())
        bitmap = adpt.query_load_result(load_task)
        assert bitmap is not None
        assert bitmap.test(0)

        # Verify
        loaded = buf[2 * PAGE_SIZE : 3 * PAGE_SIZE].view(torch.float32)
        assert torch.all(loaded == 99.0)

        # Unlock
        adpt.submit_unlock([key])


# =============================================================================
# Cache Salt Isolation Tests
# =============================================================================


class TestCacheSaltIsolation:
    @pytest.mark.parametrize("shard_dirs", [False, True], ids=["flat", "sharded"])
    def test_store_load_and_delete_are_isolated_by_salt(
        self, tmp_path: Path, shard_dirs: bool
    ) -> None:
        """Store, load, and delete must preserve salt isolation."""
        buffer = torch.empty(
            PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8, device="cpu"
        )
        adpt, _, _ = create_adapter_for_path(tmp_path, buffer, shard_dirs=shard_dirs)
        key_a = create_object_key(1, cache_salt="tenant-a")
        key_b = create_object_key(1, cache_salt="tenant-b")

        try:
            store_and_wait(
                adpt,
                [key_a, key_b],
                [
                    create_memory_obj(buffer, page_index=0, fill_value=11.0),
                    create_memory_obj(buffer, page_index=1, fill_value=22.0),
                ],
            )

            assert len(list_data_files(tmp_path)) == 2
            assert dict(adpt.get_usage().bytes_by_cache_salt) == {
                "tenant-a": PAGE_SIZE,
                "tenant-b": PAGE_SIZE,
            }

            load_objects: list[MemoryObj] = [
                create_memory_obj(buffer, page_index=2, fill_value=0.0),
                create_memory_obj(buffer, page_index=3, fill_value=0.0),
            ]
            load_task = adpt.submit_load_task([key_a, key_b], load_objects)
            assert wait_for_event_fd(adpt.get_load_event_fd())
            bitmap = adpt.query_load_result(load_task)
            assert bitmap is not None
            assert bitmap.test(0) and bitmap.test(1)
            assert torch.all(
                buffer[2 * PAGE_SIZE : 3 * PAGE_SIZE].view(torch.float32) == 11.0
            )
            assert torch.all(
                buffer[3 * PAGE_SIZE : 4 * PAGE_SIZE].view(torch.float32) == 22.0
            )

            adpt.delete([key_a])
            assert dict(adpt.get_usage().bytes_by_cache_salt) == {"tenant-b": PAGE_SIZE}

            lookup_task = adpt.submit_lookup_and_lock_task(
                [key_a, key_b], {0: _EMPTY_LAYOUT}
            )
            assert wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())
            bitmap = adpt.query_lookup_and_lock_result(lookup_task)
            assert bitmap is not None
            assert not bitmap.test(0)
            assert bitmap.test(1)

            load_obj = create_memory_obj(buffer, page_index=2, fill_value=0.0)
            load_task = adpt.submit_load_task([key_b], [load_obj])
            assert wait_for_event_fd(adpt.get_load_event_fd())
            bitmap = adpt.query_load_result(load_task)
            assert bitmap is not None and bitmap.test(0)
            loaded = buffer[2 * PAGE_SIZE : 3 * PAGE_SIZE].view(torch.float32)
            assert torch.all(loaded == 22.0)
            adpt.submit_unlock([key_b])
        finally:
            adpt.close()

    @pytest.mark.parametrize("shard_dirs", [False, True], ids=["flat", "sharded"])
    def test_salted_objects_recover_independently_after_restart(
        self, tmp_path: Path, shard_dirs: bool
    ) -> None:
        """Persisted salted keys must recover with their original payloads."""
        buffer = torch.empty(
            PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8, device="cpu"
        )
        adpt, l1_memory, config = create_adapter_for_path(
            tmp_path,
            buffer,
            persist_enabled=True,
            shard_dirs=shard_dirs,
        )
        key_a = create_object_key(1, cache_salt="tenant-a")
        key_b = create_object_key(1, cache_salt="tenant-b")
        key_c = create_object_key(1, cache_salt="tenant-c")

        try:
            store_and_wait(
                adpt,
                [key_a, key_b],
                [
                    create_memory_obj(buffer, page_index=0, fill_value=31.0),
                    create_memory_obj(buffer, page_index=1, fill_value=47.0),
                ],
            )
        finally:
            adpt.close()

        recovered = DynamicNixlStoreL2Adapter(config, l1_memory)
        try:
            lookup_task = recovered.submit_lookup_and_lock_task(
                [key_a, key_b, key_c], {0: _EMPTY_LAYOUT}
            )
            assert wait_for_event_fd(recovered.get_lookup_and_lock_event_fd())
            bitmap = recovered.query_lookup_and_lock_result(lookup_task)
            assert bitmap is not None
            assert bitmap.test(0)
            assert bitmap.test(1)
            assert not bitmap.test(2)

            load_objects: list[MemoryObj] = [
                create_memory_obj(buffer, page_index=2, fill_value=0.0),
                create_memory_obj(buffer, page_index=3, fill_value=0.0),
            ]
            load_task = recovered.submit_load_task([key_a, key_b], load_objects)
            assert wait_for_event_fd(recovered.get_load_event_fd())
            bitmap = recovered.query_load_result(load_task)
            assert bitmap is not None
            assert bitmap.test(0) and bitmap.test(1)
            assert torch.all(
                buffer[2 * PAGE_SIZE : 3 * PAGE_SIZE].view(torch.float32) == 31.0
            )
            assert torch.all(
                buffer[3 * PAGE_SIZE : 4 * PAGE_SIZE].view(torch.float32) == 47.0
            )
            assert dict(recovered.get_usage().bytes_by_cache_salt) == {
                "tenant-a": PAGE_SIZE,
                "tenant-b": PAGE_SIZE,
            }
            recovered.submit_unlock([key_a, key_b])
        finally:
            recovered.close()

    @pytest.mark.parametrize(
        ("shard_dirs", "path_prefix"),
        [
            (False, ""),
            (True, os.path.join("83", "4e")),
        ],
        ids=["flat", "sharded"],
    )
    def test_filename_contract_preserves_legacy_and_appends_raw_salt(
        self, tmp_path: Path, shard_dirs: bool, path_prefix: str
    ) -> None:
        """Filenames must preserve legacy keys and append raw salts."""
        buffer = torch.empty(
            PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8, device="cpu"
        )
        adpt, _, _ = create_adapter_for_path(tmp_path, buffer, shard_dirs=shard_dirs)
        legacy_key = create_object_key(0x834EBC79)
        salted_key = create_object_key(0x834EBC79, cache_salt="tenant-a")
        missing_key = create_object_key(0x834EBC79, cache_salt="tenant-b")
        legacy_filename = "test_model_00000000_0_834ebc79.bin"
        salted_filename = "test_model_00000000_0_834ebc79@tenant-a.bin"

        try:
            store_and_wait(
                adpt,
                [legacy_key, salted_key],
                [
                    create_memory_obj(buffer, page_index=0, fill_value=17.0),
                    create_memory_obj(buffer, page_index=1, fill_value=23.0),
                ],
            )
            assert list_data_files(tmp_path) == sorted(
                [
                    os.path.join(path_prefix, legacy_filename),
                    os.path.join(path_prefix, salted_filename),
                ]
            )

            lookup_task = adpt.submit_lookup_and_lock_task(
                [missing_key], {0: _EMPTY_LAYOUT}
            )
            assert wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())
            bitmap = adpt.query_lookup_and_lock_result(lookup_task)
            assert bitmap is not None
            assert not bitmap.test(0)
        finally:
            adpt.close()


# =============================================================================
# Eviction / Delete Interface Tests
# =============================================================================


class TestEvictionInterface:
    def test_delete_removes_key(self, adapter):
        adpt, buf, tmp_dir = adapter
        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0)

        adpt.submit_store_task([key], [obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()

        # Delete
        adpt.delete([key])

        # Lookup should miss
        task_id = adpt.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())
        bitmap = adpt.query_lookup_and_lock_result(task_id)
        assert bitmap is not None
        assert not bitmap.test(0)

        # File should be removed from disk
        expected_file = os.path.join(tmp_dir, _object_key_to_filename(key))
        assert not os.path.exists(expected_file)

    def test_delete_skips_pinned_key(self, adapter):
        adpt, buf, _ = adapter
        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0)

        adpt.submit_store_task([key], [obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()

        # Lock
        task_id = adpt.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())
        adpt.query_lookup_and_lock_result(task_id)

        # Delete should skip pinned key
        adpt.delete([key])

        # Should still be found
        task_id = adpt.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())
        bitmap = adpt.query_lookup_and_lock_result(task_id)
        assert bitmap is not None
        assert bitmap.test(0)

        adpt.submit_unlock([key])
        adpt.submit_unlock([key])

        # Drain the event loop so both decrements have applied, then
        # eviction deterministically sees pin_count == 0.
        _drain_scheduled_unlocks(adpt, create_object_key(999999))
        adpt.delete([key])
        assert adpt.report_status()["stored_object_count"] == 0

    def test_listener_notified_on_store(self, adapter):
        adpt, buf, _ = adapter
        listener = _RecordingListener()
        adpt.register_listener(listener)

        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0)

        adpt.submit_store_task([key], [obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()

        assert len(listener.stored) == 1
        assert key in listener.stored[0]

    def test_listener_notified_on_delete(self, adapter):
        adpt, buf, _ = adapter
        listener = _RecordingListener()
        adpt.register_listener(listener)

        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0)

        adpt.submit_store_task([key], [obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()

        adpt.delete([key])

        assert len(listener.deleted) == 1
        assert key in listener.deleted[0]


# =============================================================================
# Capacity / Usage Tests
# =============================================================================


class TestCapacity:
    def test_get_usage_empty_is_zero(self, adapter):
        adpt, _, _ = adapter
        usage = adpt.get_usage()
        assert usage.usage_fraction == 0.0

    def test_get_usage_increases_after_store(self, adapter):
        adpt, buf, _ = adapter
        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0)

        adpt.submit_store_task([key], [obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()

        usage = adpt.get_usage()
        assert usage.usage_fraction > 0.0

    def test_get_usage_decreases_after_delete(self, adapter):
        adpt, buf, _ = adapter
        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0)

        adpt.submit_store_task([key], [obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()

        usage_before = adpt.get_usage().usage_fraction
        adpt.delete([key])
        usage_after = adpt.get_usage().usage_fraction

        assert usage_after < usage_before

    def test_store_rejected_when_capacity_exceeded(self):
        """Store should stop when max capacity is reached."""
        tmp_dir = tempfile.mkdtemp(prefix="nixl_dyn_cap_test_")
        try:
            buffer = torch.empty(
                PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8, device="cpu"
            )
            l1_memory = L1MemoryDesc(
                ptr=buffer.data_ptr(),
                size=buffer.numel(),
                align_bytes=PAGE_SIZE,
            )
            # Very small capacity: 1 page worth of data
            tiny_cap_gb = PAGE_SIZE / (1024**3)
            config = DynamicNixlStoreL2AdapterConfig(
                backend="POSIX",
                backend_params={
                    "file_path": tmp_dir,
                    "use_direct_io": "false",
                    "max_capacity_gb": str(tiny_cap_gb),
                },
            )
            adpt = DynamicNixlStoreL2Adapter(config, l1_memory)

            # Store first object (should succeed)
            key1 = create_object_key(1)
            obj1 = create_memory_obj(buffer, page_index=0)
            adpt.submit_store_task([key1], [obj1])
            wait_for_event_fd(adpt.get_store_event_fd())

            # Store second object (should be rejected due to capacity)
            key2 = create_object_key(2)
            obj2 = create_memory_obj(buffer, page_index=1)
            adpt.submit_store_task([key2], [obj2])
            wait_for_event_fd(adpt.get_store_event_fd())

            # Only first key should be found
            task_id = adpt.submit_lookup_and_lock_task([key1, key2], {0: _EMPTY_LAYOUT})
            wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())
            bitmap = adpt.query_lookup_and_lock_result(task_id)
            assert bitmap is not None
            assert bitmap.test(0)  # key1 found
            assert not bitmap.test(1)  # key2 not found

            adpt.submit_unlock([key1])
            adpt.close()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_batched_store_reports_failure_when_capacity_exceeded(self):
        """A partial batch should preserve completed stores and report failure."""
        tmp_dir = tempfile.mkdtemp(prefix="nixl_dyn_cap_test_")
        try:
            buffer = torch.empty(
                PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8, device="cpu"
            )
            l1_memory = L1MemoryDesc(
                ptr=buffer.data_ptr(),
                size=buffer.numel(),
                align_bytes=PAGE_SIZE,
            )
            tiny_cap_gb = PAGE_SIZE / (1024**3)
            config = DynamicNixlStoreL2AdapterConfig(
                backend="POSIX",
                backend_params={
                    "file_path": tmp_dir,
                    "use_direct_io": "false",
                    "max_capacity_gb": str(tiny_cap_gb),
                },
            )
            adpt = DynamicNixlStoreL2Adapter(config, l1_memory)

            key1 = create_object_key(1)
            key2 = create_object_key(2)
            objects = [
                create_memory_obj(buffer, page_index=0),
                create_memory_obj(buffer, page_index=1),
            ]

            task_id = adpt.submit_store_task([key1, key2], objects)
            wait_for_event_fd(adpt.get_store_event_fd())
            result = adpt.pop_completed_store_tasks()[task_id]

            assert not result.is_successful()
            assert result.bytes_transferred() == 0
            assert adpt.get_usage().total_bytes_used == PAGE_SIZE

            stored_file = os.path.join(tmp_dir, _object_key_to_filename(key1))
            rejected_file = os.path.join(tmp_dir, _object_key_to_filename(key2))
            assert os.path.exists(stored_file)
            assert not os.path.exists(rejected_file)

            lookup_task = adpt.submit_lookup_and_lock_task([key1, key2], _EMPTY_LAYOUT)
            wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())
            bitmap = adpt.query_lookup_and_lock_result(lookup_task)
            assert bitmap is not None
            assert bitmap.test(0)
            assert not bitmap.test(1)

            adpt.submit_unlock([key1])
            adpt.close()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# =============================================================================
# Persist / Secondary Lookup Tests
# =============================================================================


class TestPersistAndSecondaryLookup:
    def test_persist_keeps_files_on_close(self, adapter_with_persist):
        """With persist_enabled=True, data files remain on disk after close."""
        adpt, buf, tmp_dir, _, _ = adapter_with_persist
        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0)

        adpt.submit_store_task([key], [obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()

        data_file = os.path.join(tmp_dir, _object_key_to_filename(key))
        assert os.path.exists(data_file)

        adpt.close()

        assert os.path.exists(data_file)

    def test_secondary_lookup_finds_key(self, adapter_with_persist):
        """Lookup finds keys whose files exist on disk via secondary lookup."""
        adpt, buf, _, l1_memory, config = adapter_with_persist
        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0, fill_value=77.0)

        # Store and close (files are kept)
        adpt.submit_store_task([key], [obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()
        adpt.close()

        # New adapter — secondary lookup discovers the persisted file
        adpt2 = DynamicNixlStoreL2Adapter(config, l1_memory)

        # Lookup should find the key via secondary lookup
        task_id = adpt2.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        wait_for_event_fd(adpt2.get_lookup_and_lock_event_fd())
        bitmap = adpt2.query_lookup_and_lock_result(task_id)
        assert bitmap is not None
        assert bitmap.test(0)

        adpt2.submit_unlock([key])
        adpt2.close()

    def test_secondary_lookup_and_load_data(self, adapter_with_persist):
        """After secondary lookup, load returns the same data that was stored."""
        adpt, buf, _, l1_memory, config = adapter_with_persist
        key = create_object_key(1)
        store_obj = create_memory_obj(buf, page_index=0, fill_value=55.0)

        adpt.submit_store_task([key], [store_obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()
        adpt.close()

        adpt2 = DynamicNixlStoreL2Adapter(config, l1_memory)

        # Lookup (lazy recover) + load
        task_id = adpt2.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        wait_for_event_fd(adpt2.get_lookup_and_lock_event_fd())
        adpt2.query_lookup_and_lock_result(task_id)

        load_obj = create_memory_obj(buf, page_index=2, fill_value=0.0)
        task_id = adpt2.submit_load_task([key], [load_obj])
        wait_for_event_fd(adpt2.get_load_event_fd())
        bitmap = adpt2.query_load_result(task_id)
        assert bitmap is not None
        assert bitmap.test(0)

        loaded = buf[2 * PAGE_SIZE : 3 * PAGE_SIZE].view(torch.float32)
        assert torch.all(loaded == 55.0)

        adpt2.submit_unlock([key])
        adpt2.close()

    def test_secondary_lookup_misses_when_file_deleted(self, adapter_with_persist):
        """Secondary lookup returns miss for keys whose files are absent on disk."""
        adpt, buf, tmp_dir, l1_memory, config = adapter_with_persist
        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0)

        adpt.submit_store_task([key], [obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()
        adpt.close()

        # Delete the data file manually
        data_file = os.path.join(tmp_dir, _object_key_to_filename(key))
        os.unlink(data_file)

        adpt2 = DynamicNixlStoreL2Adapter(config, l1_memory)

        task_id = adpt2.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        wait_for_event_fd(adpt2.get_lookup_and_lock_event_fd())
        bitmap = adpt2.query_lookup_and_lock_result(task_id)
        assert bitmap is not None
        assert not bitmap.test(0)

        adpt2.close()

    def test_secondary_lookup_usage_updates(self, adapter_with_persist):
        """Secondary lookup populates _total_bytes so get_usage reflects disk files."""
        adpt, buf, _, l1_memory, config = adapter_with_persist
        key = create_object_key(1)
        obj = create_memory_obj(buf, page_index=0)

        adpt.submit_store_task([key], [obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()

        usage_before = adpt.get_usage().usage_fraction
        adpt.close()

        # Right after init, usage is zero (no eager recovery)
        adpt2 = DynamicNixlStoreL2Adapter(config, l1_memory)
        usage_initial = adpt2.get_usage().usage_fraction
        assert usage_initial == 0.0

        # After a lookup, the key is populated and usage matches
        task_id = adpt2.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        wait_for_event_fd(adpt2.get_lookup_and_lock_event_fd())
        adpt2.query_lookup_and_lock_result(task_id)

        usage_after = adpt2.get_usage().usage_fraction
        assert usage_after == pytest.approx(usage_before, rel=1e-6)

        adpt2.submit_unlock([key])
        adpt2.close()

    def test_close_without_persist_deletes_files(self):
        """With persist_enabled=False, close() deletes all data files."""
        tmp_dir = tempfile.mkdtemp(prefix="nixl_dyn_cleanup_test_")
        try:
            buffer = torch.empty(
                PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8, device="cpu"
            )
            l1_memory = L1MemoryDesc(
                ptr=buffer.data_ptr(),
                size=buffer.numel(),
                align_bytes=PAGE_SIZE,
            )
            config = DynamicNixlStoreL2AdapterConfig(
                backend="POSIX",
                backend_params={
                    "file_path": tmp_dir,
                    "use_direct_io": "false",
                    "max_capacity_gb": str(MAX_CAPACITY_GB),
                },
            )
            config.persist_config = PersistConfig(persist_enabled=False)
            adpt = DynamicNixlStoreL2Adapter(config, l1_memory)

            key = create_object_key(1)
            obj = create_memory_obj(buffer, page_index=0)
            adpt.submit_store_task([key], [obj])
            wait_for_event_fd(adpt.get_store_event_fd())
            adpt.pop_completed_store_tasks()

            data_file = os.path.join(tmp_dir, _object_key_to_filename(key))
            assert os.path.exists(data_file)

            adpt.close()

            assert not os.path.exists(data_file)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @pytest.mark.parametrize("shared", [False, True], ids=["not_shared", "shared"])
    def test_close_removes_temp_files_only_when_not_shared(
        self, tmp_path: Path, shared: bool
    ):
        """close() deletes leftover temp files only in an unshared directory.

        In a shared directory a ``*.tmp.*`` file may be another server's
        in-flight store, so close() must leave it alone.
        """
        buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
        adpt, _, _ = create_adapter_for_path(
            tmp_path, buffer, persist_enabled=True, shared=shared
        )
        temp_file = tmp_path / f"{_object_key_to_filename(create_object_key(1))}.tmp.0"
        temp_file.write_bytes(b"\0" * PAGE_SIZE)

        adpt.close()

        assert temp_file.exists() == shared

    def test_shared_close_keeps_peer_inflight_store(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Closing one shared adapter does not fail a peer's in-flight store.

        The peer's store is held just before its rename, after the temp file
        is fully written, while the other adapter closes.
        """
        closing_buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
        peer_buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
        closing, _, _ = create_adapter_for_path(
            tmp_path, closing_buffer, persist_enabled=True, shared=True
        )
        peer, _, _ = create_adapter_for_path(
            tmp_path, peer_buffer, persist_enabled=True, shared=True
        )
        reached = threading.Event()
        release = threading.Event()
        real_rename = os.rename

        def held_rename(src: str, dst: str) -> None:
            reached.set()
            assert release.wait(timeout=5.0)
            real_rename(src, dst)

        monkeypatch.setattr(os, "rename", held_rename)
        key = create_object_key(1)
        try:
            task_id = peer.submit_store_task(
                [key], [create_memory_obj(peer_buffer, page_index=0)]
            )
            assert reached.wait(timeout=5.0)
            closing.close()
        finally:
            release.set()

        assert wait_for_event_fd(peer.get_store_event_fd())
        assert peer.pop_completed_store_tasks()[task_id].is_successful()
        assert list_data_files(tmp_path) == [_object_key_to_filename(key)]
        peer.close()

    def test_shared_without_persist_is_rejected(self, tmp_path: Path):
        """``shared`` with ``persist_enabled=False`` raises ValueError.

        Deleting data files at shutdown would remove files that other servers
        sharing the directory still use.
        """
        buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
        with pytest.raises(ValueError, match="persist_enabled"):
            create_adapter_for_path(
                tmp_path, buffer, persist_enabled=False, shared=True
            )


def _lookup_hit(adpt: DynamicNixlStoreL2Adapter, key: ObjectKey) -> bool:
    """Look up one key; unlock it again on a hit."""
    task_id = adpt.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
    assert wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())
    bitmap = adpt.query_lookup_and_lock_result(task_id)
    assert bitmap is not None
    if bitmap.test(0):
        adpt.submit_unlock([key])
        return True
    return False


def _load_ok(
    adpt: DynamicNixlStoreL2Adapter, buffer: torch.Tensor, key: ObjectKey
) -> bool:
    """Load one key into a scratch page and return whether it succeeded."""
    task_id = adpt.submit_load_task(
        [key], [create_memory_obj(buffer, page_index=NUM_BUFFER_PAGES - 1)]
    )
    assert wait_for_event_fd(adpt.get_load_event_fd())
    bitmap = adpt.query_load_result(task_id)
    assert bitmap is not None
    return bitmap.test(0)


def _hold_delete(
    adpt: DynamicNixlStoreL2Adapter, monkeypatch: pytest.MonkeyPatch
) -> tuple[threading.Event, threading.Event]:
    """Hold ``delete()`` after the index update, before the file unlink."""
    reached = threading.Event()
    release = threading.Event()
    real_delete = adpt.nixl_agent.dynamic_delete

    def held_delete(key: ObjectKey) -> None:
        reached.set()
        assert release.wait(timeout=5.0)
        real_delete(key)

    monkeypatch.setattr(adpt.nixl_agent, "dynamic_delete", held_delete)
    return reached, release


class TestIndexConsistency:
    """The in-memory index never keeps an entry whose file is gone."""

    def test_lookup_during_delete_does_not_adopt_the_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """A lookup between the index update and the unlink must miss.

        The file is still on disk in that window; adopting it would leave an
        entry whose file the delete then removes.
        """
        buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
        adpt, _, _ = create_adapter_for_path(tmp_path, buffer)
        key = create_object_key(1)
        store_and_wait(adpt, [key], [create_memory_obj(buffer, page_index=0)])
        reached, release = _hold_delete(adpt, monkeypatch)
        deleter = threading.Thread(target=adpt.delete, args=([key],))
        deleter.start()
        try:
            assert reached.wait(timeout=5.0)
            assert list_data_files(tmp_path) == [_object_key_to_filename(key)]
            assert not _lookup_hit(adpt, key)
        finally:
            release.set()
            deleter.join(timeout=5.0)

        assert list_data_files(tmp_path) == []
        assert not _lookup_hit(adpt, key)
        assert adpt.get_usage().total_bytes_used == 0
        adpt.close()

    def test_store_during_delete_waits_for_the_unlink(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """A store of a key being deleted waits, then stores the key.

        Publishing earlier would let the pending unlink remove the new file;
        skipping the key would report success for a key that is not stored.
        """
        buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
        adpt, _, _ = create_adapter_for_path(tmp_path, buffer)
        events: list[str] = []

        class _OrderListener(_RecordingListener):
            def on_l2_keys_stored(
                self, keys: list[ObjectKey], sizes: list[int]
            ) -> None:
                events.append("stored")

            def on_l2_keys_deleted(self, keys: list[ObjectKey]) -> None:
                # Give a store released too early time to be announced first.
                time.sleep(0.1)
                events.append("deleted")

        adpt.register_listener(_OrderListener())
        key = create_object_key(1)
        store_and_wait(adpt, [key], [create_memory_obj(buffer, page_index=0)])
        reached, release = _hold_delete(adpt, monkeypatch)
        deleter = threading.Thread(target=adpt.delete, args=([key],))
        deleter.start()
        try:
            assert reached.wait(timeout=5.0)
            task_id = adpt.submit_store_task(
                [key], [create_memory_obj(buffer, page_index=1)]
            )
            _submitted_stores_have_started(adpt)
            early = adpt.pop_completed_store_tasks()
        finally:
            release.set()
            deleter.join(timeout=5.0)

        assert not early, "The store must not finish before the unlink"
        result = _collect_store_results(adpt, 1)[task_id]
        assert result.is_successful()
        assert result.bytes_transferred() == PAGE_SIZE
        # The delete is announced first: the other order would make listeners
        # (e.g. the eviction policy) forget a key that is stored.
        assert events == ["stored", "deleted", "stored"]
        assert adpt.get_usage().total_bytes_used == PAGE_SIZE
        assert _lookup_hit(adpt, key)
        assert _load_ok(adpt, buffer, key)
        adpt.close()

    def test_close_with_a_store_waiting_for_a_delete(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """close() cancels a store waiting for a delete that ends later."""
        buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
        adpt, _, _ = create_adapter_for_path(tmp_path, buffer)
        key = create_object_key(1)
        store_and_wait(adpt, [key], [create_memory_obj(buffer, page_index=0)])
        reached, release = _hold_delete(adpt, monkeypatch)
        errors: list[BaseException] = []

        def delete() -> None:
            try:
                adpt.delete([key])
            except BaseException as e:
                errors.append(e)

        deleter = threading.Thread(target=delete)
        deleter.start()
        try:
            assert reached.wait(timeout=5.0)
            adpt.submit_store_task([key], [create_memory_obj(buffer, page_index=1)])
            _submitted_stores_have_started(adpt)
            adpt.close()
        finally:
            release.set()
            deleter.join(timeout=5.0)

        assert not deleter.is_alive()
        assert errors == []
        assert list_data_files(tmp_path) == []

    @pytest.mark.parametrize(
        "error",
        [
            FileNotFoundError(errno.ENOENT, "No such file or directory"),
            OSError(errno.ESTALE, "Stale file handle"),
        ],
        ids=["enoent", "estale"],
    )
    def test_load_of_missing_file_drops_the_entry(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        error: OSError,
    ):
        """A load whose file is gone drops the entry and its bytes.

        Without it every later lookup hits and every load fails.
        """
        buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
        adpt, _, _ = create_adapter_for_path(tmp_path, buffer)
        listener = _RecordingListener()
        adpt.register_listener(listener)
        key, other = create_object_key(1), create_object_key(2)
        store_and_wait(
            adpt,
            [key, other],
            [
                create_memory_obj(buffer, page_index=0),
                create_memory_obj(buffer, page_index=1),
            ],
        )
        real_load = adpt.nixl_agent.dynamic_load

        async def failing_load(mem_indices: list[int], k: ObjectKey) -> None:
            if k == key:
                raise error
            await real_load(mem_indices, k)

        monkeypatch.setattr(adpt.nixl_agent, "dynamic_load", failing_load)

        assert _lookup_hit(adpt, key)
        # The file goes away behind the adapter's back (e.g. another server
        # evicted it); the load reports it with ``error``.
        os.remove(tmp_path / _object_key_to_filename(key))
        assert not _load_ok(adpt, buffer, key)
        assert not _lookup_hit(adpt, key)
        assert listener.deleted == [[key]]
        assert adpt.get_usage().total_bytes_used == PAGE_SIZE
        assert _lookup_hit(adpt, other)
        assert _load_ok(adpt, buffer, other)
        adpt.close()

    def test_other_load_errors_keep_the_entry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Only a missing file drops the entry; other errors may be transient."""
        buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
        adpt, _, _ = create_adapter_for_path(tmp_path, buffer)
        key = create_object_key(1)
        store_and_wait(adpt, [key], [create_memory_obj(buffer, page_index=0)])

        async def failing_load(mem_indices: list[int], k: ObjectKey) -> None:
            raise OSError(errno.EIO, "Input/output error")

        monkeypatch.setattr(adpt.nixl_agent, "dynamic_load", failing_load)

        assert _lookup_hit(adpt, key)
        assert not _load_ok(adpt, buffer, key)
        assert _lookup_hit(adpt, key)
        adpt.close()

    def test_shared_peer_eviction_drops_the_adopted_entry(self, tmp_path: Path):
        """A chunk adopted from a shared directory and evicted by the peer.

        The first load fails and drops the entry; later lookups miss.
        """
        buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
        peer_buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
        adpt, _, _ = create_adapter_for_path(
            tmp_path, buffer, persist_enabled=True, shared=True
        )
        peer, _, _ = create_adapter_for_path(
            tmp_path, peer_buffer, persist_enabled=True, shared=True
        )
        key = create_object_key(1)
        store_and_wait(peer, [key], [create_memory_obj(peer_buffer, page_index=0)])
        assert _lookup_hit(adpt, key)
        assert _load_ok(adpt, buffer, key)

        peer.delete([key])

        assert _lookup_hit(adpt, key)  # still indexed until a load fails
        assert not _load_ok(adpt, buffer, key)
        assert not _lookup_hit(adpt, key)
        assert adpt.get_usage().total_bytes_used == 0
        peer.close()
        adpt.close()

    def test_lookup_stat_error_is_a_miss(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """An OSError while checking the disk completes the lookup as a miss.

        Raising would lose the task's result and leave the caller waiting.
        """
        buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
        adpt, _, _ = create_adapter_for_path(tmp_path, buffer)

        def stale(key: ObjectKey) -> int | None:
            raise OSError(errno.ESTALE, "Stale file handle")

        monkeypatch.setattr(adpt.nixl_agent, "get_stored_size", stale)

        assert not _lookup_hit(adpt, create_object_key(1))
        adpt.close()

    def test_delete_survives_unlink_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """An unlink error must not escape delete() or stop other deletes.

        delete() runs on the eviction thread; raising would end it, and L2
        would stop evicting.
        """
        buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
        adpt, _, _ = create_adapter_for_path(tmp_path, buffer)
        listener = _RecordingListener()
        adpt.register_listener(listener)
        keys = [create_object_key(1), create_object_key(2)]
        store_and_wait(
            adpt,
            keys,
            [
                create_memory_obj(buffer, page_index=0),
                create_memory_obj(buffer, page_index=1),
            ],
        )
        real_delete = adpt.nixl_agent.dynamic_delete

        def failing_delete(key: ObjectKey) -> None:
            if key == keys[0]:
                raise PermissionError(errno.EACCES, "Permission denied")
            real_delete(key)

        monkeypatch.setattr(adpt.nixl_agent, "dynamic_delete", failing_delete)

        adpt.delete(keys)

        assert list_data_files(tmp_path) == [_object_key_to_filename(keys[0])]
        assert listener.deleted == [keys]
        assert adpt.get_usage().total_bytes_used == 0
        adpt.close()

    @pytest.mark.parametrize("shard_dirs", [False, True], ids=["flat", "sharded"])
    def test_store_recreates_removed_directory(self, tmp_path: Path, shard_dirs: bool):
        """Stores work again after the L2 directory is removed."""
        file_path = tmp_path / "l2"
        buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
        adpt, _, _ = create_adapter_for_path(file_path, buffer, shard_dirs=shard_dirs)
        store_and_wait(
            adpt, [create_object_key(1)], [create_memory_obj(buffer, page_index=0)]
        )
        shutil.rmtree(file_path)

        # Key 2 lands in the same flat dir; key 1 in the same (cached) shard dir.
        adpt.delete([create_object_key(1)])
        store_and_wait(
            adpt,
            [create_object_key(1), create_object_key(2)],
            [
                create_memory_obj(buffer, page_index=1),
                create_memory_obj(buffer, page_index=2),
            ],
        )

        assert len(list_data_files(file_path)) == 2
        adpt.close()


# ---- 2-level hex hash-prefix subdir layout (shard_dirs) ----
# base/<hex[:2]>/<hex[2:4]>/filename, used when shard_dirs=true, where hex is
# chunk_hash.hex() (the same value in the filename). create_object_key(n) uses
# IntHash2Bytes(n)=n.to_bytes(4,"big"), so hex is n as 8 zero-padded hex chars.


def test_relpath_is_hex_hash_prefix():
    """Path = <hex[:2]>/<hex[2:4]>/filename, using the chunk-hash hex."""
    key = create_object_key(0x834EBC79)
    h = key.chunk_hash.hex()  # "834ebc79"
    parts = _object_key_to_relpath(key).split(os.sep)
    assert len(parts) == 3
    assert parts[0] == h[:2]  # "83"
    assert parts[1] == h[2:4]  # "4e"
    assert parts[2] == _object_key_to_filename(key)


def test_relpath_subdir_matches_filename_hash_prefix():
    """The two subdir levels are the first four hex chars of the filename hash."""
    for n in (0x834EBC79, 0xABCD1234, 0x00FF10A2):
        key = create_object_key(n)
        h = key.chunk_hash.hex()
        parts = _object_key_to_relpath(key).split(os.sep)
        assert parts[0] == h[:2]
        assert parts[1] == h[2:4]
        # filename embeds the same hex, so the subdir is its leading prefix
        assert parts[2].endswith(f"_{h}.bin")


def test_relpath_spreads_across_all_256_top_dirs():
    """Varying the top hash byte reaches all 256 top-level hex subdirs."""
    tops = {
        _object_key_to_relpath(create_object_key(i << 24)).split(os.sep)[0]
        for i in range(256)
    }
    assert len(tops) == 256  # "00".."ff"


def test_store_uses_hashed_layout_and_loads_back():
    """Integration: a store lands in the 2-level subdir (not flat), and loads back."""
    tmp_dir = tempfile.mkdtemp(prefix="nixl_dyn_hashed_test_")
    buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8, device="cpu")
    l1_memory = L1MemoryDesc(
        ptr=buffer.data_ptr(), size=buffer.numel(), align_bytes=PAGE_SIZE
    )
    config = DynamicNixlStoreL2AdapterConfig(
        backend="POSIX",
        backend_params={
            "file_path": tmp_dir,
            "use_direct_io": "false",
            "max_capacity_gb": str(MAX_CAPACITY_GB),
            "shard_dirs": "true",
        },
    )
    adpt = DynamicNixlStoreL2Adapter(config, l1_memory)
    try:
        key = create_object_key(0xABCD1234)
        store_obj = create_memory_obj(buffer, page_index=0, fill_value=42.0)
        adpt.submit_store_task([key], [store_obj])
        wait_for_event_fd(adpt.get_store_event_fd())
        adpt.pop_completed_store_tasks()

        hashed = os.path.join(tmp_dir, _object_key_to_relpath(key))
        flat = os.path.join(tmp_dir, _object_key_to_filename(key))
        assert os.path.exists(hashed), "store must write to the 2-level subdir"
        assert not os.path.exists(flat), "store must not write to the flat path"

        # Load it back and verify data.
        tid = adpt.submit_lookup_and_lock_task([key], _EMPTY_LAYOUT)
        wait_for_event_fd(adpt.get_lookup_and_lock_event_fd())
        adpt.query_lookup_and_lock_result(tid)
        load_obj = create_memory_obj(buffer, page_index=1, fill_value=0.0)
        tid = adpt.submit_load_task([key], [load_obj])
        wait_for_event_fd(adpt.get_load_event_fd())
        bitmap = adpt.query_load_result(tid)
        assert bitmap is not None and bitmap.test(0)
        loaded = buffer[PAGE_SIZE : 2 * PAGE_SIZE].view(torch.float32)
        assert torch.all(loaded == 42.0)
        adpt.submit_unlock([key])
    finally:
        adpt.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


async def _store_loop_barrier() -> None:
    """Run after the already submitted store has entered its first await."""


def _submitted_stores_have_started(adpt) -> None:
    asyncio.run_coroutine_threadsafe(_store_loop_barrier(), adpt._loop).result(
        timeout=5
    )


def _collect_store_results(adpt, count):
    completed = {}
    while len(completed) < count:
        assert wait_for_event_fd(adpt.get_store_event_fd(), timeout=5)
        completed.update(adpt.pop_completed_store_tasks())
    return completed


@pytest.mark.parametrize("owner_fails", [False, True])
def test_overlap_waits_for_owner_before_reporting_success(adapter, owner_fails):
    """A second public submit waits and either skips a commit or repairs a failure."""
    adpt, buf, _ = adapter
    key = create_object_key(81)
    started = threading.Event()
    release = asyncio.Event()
    real_store = adpt.nixl_agent.dynamic_store
    calls = []

    async def hold_first(mem_indices, store_key):
        calls.append(store_key)
        if len(calls) == 1:
            started.set()
            await release.wait()
            if owner_fails:
                raise RuntimeError("controlled owner failure")
        await real_store(mem_indices, store_key)

    with patch.object(adpt.nixl_agent, "dynamic_store", side_effect=hold_first):
        first = adpt.submit_store_task([key], [create_memory_obj(buf, 0, 11)])
        assert started.wait(timeout=5)
        second = adpt.submit_store_task([key], [create_memory_obj(buf, 1, 22)])
        _submitted_stores_have_started(adpt)
        early = adpt.pop_completed_store_tasks()
        adpt._loop.call_soon_threadsafe(release.set)
        complete = dict(early)
        complete.update(_collect_store_results(adpt, 2 - len(early)))

    assert second not in early, "An overlapping store must not report early success"
    assert complete[first].is_successful() is (not owner_fails)
    assert complete[first].bytes_transferred() == (0 if owner_fails else PAGE_SIZE)
    assert complete[second].is_successful()
    assert complete[second].bytes_transferred() == (PAGE_SIZE if owner_fails else 0)
    assert len(calls) == (2 if owner_fails else 1)
    assert adpt.get_usage().total_bytes_used == PAGE_SIZE


def test_partial_overlap_preserves_committed_and_repaired_keys(adapter):
    """A failed shared key must not hide another owner's successful key."""
    adpt, buf, _ = adapter
    failed, kept, extra = [create_object_key(i) for i in [82, 83, 84]]
    started = threading.Event()
    release = asyncio.Event()
    real_store = adpt.nixl_agent.dynamic_store
    attempts = {}

    async def one_failure(mem_indices, key):
        attempts[key] = attempts.get(key, 0) + 1
        if key == failed and attempts[key] == 1:
            started.set()
            await release.wait()
            raise RuntimeError("controlled partial failure")
        await real_store(mem_indices, key)

    with patch.object(adpt.nixl_agent, "dynamic_store", side_effect=one_failure):
        first = adpt.submit_store_task(
            [failed, kept], [create_memory_obj(buf, 0), create_memory_obj(buf, 1)]
        )
        assert started.wait(timeout=5)
        second = adpt.submit_store_task(
            [failed, extra], [create_memory_obj(buf, 2), create_memory_obj(buf, 3)]
        )
        _submitted_stores_have_started(adpt)
        early = adpt.pop_completed_store_tasks()
        adpt._loop.call_soon_threadsafe(release.set)
        complete = dict(early)
        complete.update(_collect_store_results(adpt, 2 - len(early)))

    assert second not in early
    assert not complete[first].is_successful()
    # L2StoreResult uses a failure sentinel, not a partial byte count.
    assert complete[first].bytes_transferred() == 0
    assert complete[second].is_successful()
    assert complete[second].bytes_transferred() == 2 * PAGE_SIZE
    assert attempts == {failed: 2, kept: 1, extra: 1}
    assert adpt.get_usage().total_bytes_used == 3 * PAGE_SIZE
    lookup = adpt.submit_lookup_and_lock_task([failed, kept, extra], {0: _EMPTY_LAYOUT})
    assert wait_for_event_fd(adpt.get_lookup_and_lock_event_fd(), timeout=5)
    found = adpt.query_lookup_and_lock_result(lookup)
    assert found is not None and all(found.test(i) for i in range(3))
    adpt.submit_unlock([failed, kept, extra])


def test_overlap_stores_other_keys_without_waiting(adapter):
    """Keys no other task is storing are stored before the owner finishes."""
    adpt, buf, _ = adapter
    shared, other = create_object_key(85), create_object_key(86)
    started = threading.Event()
    other_stored = threading.Event()
    release = asyncio.Event()
    real_store = adpt.nixl_agent.dynamic_store

    async def hold_shared(mem_indices, key):
        if key == shared and not started.is_set():
            started.set()
            await release.wait()
        await real_store(mem_indices, key)
        if key == other:
            other_stored.set()

    with patch.object(adpt.nixl_agent, "dynamic_store", side_effect=hold_shared):
        first = adpt.submit_store_task([shared], [create_memory_obj(buf, 0)])
        assert started.wait(timeout=5)
        second = adpt.submit_store_task(
            [shared, other], [create_memory_obj(buf, 1), create_memory_obj(buf, 2)]
        )
        other_stored_early = other_stored.wait(timeout=5)
        adpt._loop.call_soon_threadsafe(release.set)
        complete = _collect_store_results(adpt, 2)

    assert other_stored_early, "A non-overlapping key must not wait for the owner"
    assert complete[first].is_successful()
    assert complete[second].is_successful()
    assert complete[second].bytes_transferred() == PAGE_SIZE
    assert adpt.get_usage().total_bytes_used == 2 * PAGE_SIZE


def test_overlap_announces_other_keys_before_owner_finishes(adapter):
    """A stored key is counted and announced before the owner finishes."""
    adpt, buf, _ = adapter
    shared, other = create_object_key(87), create_object_key(88)
    started = threading.Event()
    other_announced = threading.Event()
    release = asyncio.Event()
    real_store = adpt.nixl_agent.dynamic_store

    class _SignalingListener(_RecordingListener):
        def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
            super().on_l2_keys_stored(keys, sizes)
            if other in keys:
                other_announced.set()

    listener = _SignalingListener()
    adpt.register_listener(listener)

    async def hold_shared(mem_indices, key):
        if key == shared and not started.is_set():
            started.set()
            await release.wait()
        await real_store(mem_indices, key)

    with patch.object(adpt.nixl_agent, "dynamic_store", side_effect=hold_shared):
        first = adpt.submit_store_task([shared], [create_memory_obj(buf, 0)])
        assert started.wait(timeout=5)
        second = adpt.submit_store_task(
            [shared, other], [create_memory_obj(buf, 1), create_memory_obj(buf, 2)]
        )
        announced_early = other_announced.wait(timeout=5)
        usage_early = adpt.get_usage().total_bytes_used
        adpt._loop.call_soon_threadsafe(release.set)
        complete = _collect_store_results(adpt, 2)

    assert announced_early, "A stored key must be announced before the owner finishes"
    assert usage_early == PAGE_SIZE
    assert complete[first].is_successful()
    assert complete[second].is_successful()
    assert complete[second].bytes_transferred() == PAGE_SIZE
    assert listener.stored.count([other]) == 1
    assert adpt.get_usage().total_bytes_used == 2 * PAGE_SIZE


def test_overlap_retries_failed_key_while_another_owner_runs(adapter):
    """A failed owner's key is retried without waiting for other owners."""
    adpt, buf, _ = adapter
    failed, slow = create_object_key(89), create_object_key(90)
    started = {failed: threading.Event(), slow: threading.Event()}
    release = {failed: asyncio.Event(), slow: asyncio.Event()}
    retried = threading.Event()
    real_store = adpt.nixl_agent.dynamic_store
    attempts: dict[ObjectKey, int] = {}

    async def hold_owners(mem_indices, key):
        attempts[key] = attempts.get(key, 0) + 1
        if attempts[key] == 1:
            started[key].set()
            await release[key].wait()
            if key == failed:
                raise RuntimeError("controlled owner failure")
        await real_store(mem_indices, key)
        if key == failed:
            retried.set()

    with patch.object(adpt.nixl_agent, "dynamic_store", side_effect=hold_owners):
        first = adpt.submit_store_task([failed], [create_memory_obj(buf, 0)])
        second = adpt.submit_store_task([slow], [create_memory_obj(buf, 1)])
        assert started[failed].wait(timeout=5)
        assert started[slow].wait(timeout=5)
        third = adpt.submit_store_task(
            [failed, slow], [create_memory_obj(buf, 2), create_memory_obj(buf, 3)]
        )
        _submitted_stores_have_started(adpt)
        adpt._loop.call_soon_threadsafe(release[failed].set)
        retried_early = retried.wait(timeout=5)
        adpt._loop.call_soon_threadsafe(release[slow].set)
        complete = _collect_store_results(adpt, 3)

    assert retried_early, "A failed key must be retried before other owners finish"
    assert not complete[first].is_successful()
    assert complete[second].is_successful()
    assert complete[third].is_successful()
    assert complete[third].bytes_transferred() == PAGE_SIZE
    assert attempts == {failed: 2, slow: 1}
    assert adpt.get_usage().total_bytes_used == 2 * PAGE_SIZE


def test_overlap_retries_key_whose_owner_failed_before_the_wait(adapter):
    """A key whose owner failed before this task waited for it is retried."""
    adpt, buf, _ = adapter
    failed, slow, own = [create_object_key(i) for i in [91, 92, 93]]
    started = {key: threading.Event() for key in [failed, slow, own]}
    release = {key: asyncio.Event() for key in [failed, slow, own]}
    retried = threading.Event()
    real_store = adpt.nixl_agent.dynamic_store
    attempts: dict[ObjectKey, int] = {}

    async def hold_first_attempt(mem_indices, key):
        attempts[key] = attempts.get(key, 0) + 1
        if attempts[key] == 1:
            started[key].set()
            await release[key].wait()
            if key == failed:
                raise RuntimeError("controlled owner failure")
        await real_store(mem_indices, key)
        if key == failed:
            retried.set()

    with patch.object(adpt.nixl_agent, "dynamic_store", side_effect=hold_first_attempt):
        first = adpt.submit_store_task([failed], [create_memory_obj(buf, 0)])
        second = adpt.submit_store_task([slow], [create_memory_obj(buf, 1)])
        assert started[failed].wait(timeout=5)
        assert started[slow].wait(timeout=5)
        third = adpt.submit_store_task(
            [failed, slow, own],
            [create_memory_obj(buf, i) for i in [2, 3, 4]],
        )
        assert started[own].wait(timeout=5)
        # The owner fails while the third task is still writing its own key.
        adpt._loop.call_soon_threadsafe(release[failed].set)
        complete = _collect_store_results(adpt, 1)
        adpt._loop.call_soon_threadsafe(release[own].set)
        retried_early = retried.wait(timeout=5)
        adpt._loop.call_soon_threadsafe(release[slow].set)
        complete.update(_collect_store_results(adpt, 2))

    assert retried_early, "A key whose owner already failed must not wait"
    assert not complete[first].is_successful()
    assert complete[second].is_successful()
    assert complete[third].is_successful()
    assert complete[third].bytes_transferred() == 2 * PAGE_SIZE
    assert attempts == {failed: 2, slow: 1, own: 1}
    assert adpt.get_usage().total_bytes_used == 3 * PAGE_SIZE


def test_failed_key_is_released_before_the_rest_of_its_batch(adapter):
    """A key whose write failed can be retried while its batch still writes."""
    adpt, buf, _ = adapter
    failed, slow = create_object_key(94), create_object_key(95)
    started = {failed: threading.Event(), slow: threading.Event()}
    release = {failed: asyncio.Event(), slow: asyncio.Event()}
    retry_started = threading.Event()
    release_retry = asyncio.Event()
    real_store = adpt.nixl_agent.dynamic_store
    attempts: dict[ObjectKey, int] = {}

    async def hold_writes(mem_indices, key):
        attempts[key] = attempts.get(key, 0) + 1
        if attempts[key] == 1:
            started[key].set()
            await release[key].wait()
            if key == failed:
                raise RuntimeError("controlled write failure")
        else:
            retry_started.set()
            await release_retry.wait()
        await real_store(mem_indices, key)

    with patch.object(adpt.nixl_agent, "dynamic_store", side_effect=hold_writes):
        first = adpt.submit_store_task(
            [failed, slow], [create_memory_obj(buf, 0), create_memory_obj(buf, 1)]
        )
        assert started[failed].wait(timeout=5)
        assert started[slow].wait(timeout=5)
        second = adpt.submit_store_task([failed], [create_memory_obj(buf, 2)])
        _submitted_stores_have_started(adpt)
        adpt._loop.call_soon_threadsafe(release[failed].set)
        retried_early = retry_started.wait(timeout=5)
        # The first task finishes while the second one is retrying the key.
        adpt._loop.call_soon_threadsafe(release[slow].set)
        complete = _collect_store_results(adpt, 1)
        reserved_after_first = adpt._total_bytes
        adpt._loop.call_soon_threadsafe(release_retry.set)
        complete.update(_collect_store_results(adpt, 1))

    assert retried_early, "A failed key must be released before its batch ends"
    assert not complete[first].is_successful()
    assert reserved_after_first == 2 * PAGE_SIZE
    assert complete[second].is_successful()
    assert complete[second].bytes_transferred() == PAGE_SIZE
    assert attempts == {failed: 2, slow: 1}
    assert adpt.get_usage().total_bytes_used == 2 * PAGE_SIZE


def test_stored_key_is_committed_before_the_rest_of_its_batch(adapter):
    """A key whose write succeeded is usable while its batch still writes."""
    adpt, buf, _ = adapter
    fast, slow = create_object_key(96), create_object_key(97)
    started = {fast: threading.Event(), slow: threading.Event()}
    release = {fast: asyncio.Event(), slow: asyncio.Event()}
    real_store = adpt.nixl_agent.dynamic_store
    listener = _RecordingListener()
    adpt.register_listener(listener)

    async def hold_writes(mem_indices, key):
        started[key].set()
        await release[key].wait()
        await real_store(mem_indices, key)

    with patch.object(adpt.nixl_agent, "dynamic_store", side_effect=hold_writes):
        first = adpt.submit_store_task(
            [fast, slow], [create_memory_obj(buf, 0), create_memory_obj(buf, 1)]
        )
        assert started[fast].wait(timeout=5)
        assert started[slow].wait(timeout=5)
        second = adpt.submit_store_task([fast], [create_memory_obj(buf, 2)])
        _submitted_stores_have_started(adpt)
        adpt._loop.call_soon_threadsafe(release[fast].set)
        # The second task only needs ``fast``, so it must finish while the
        # first task is still writing ``slow``.
        wait_for_event_fd(adpt.get_store_event_fd(), timeout=5)
        early = adpt.pop_completed_store_tasks()
        announced_early = list(listener.stored)
        usage_early = adpt.get_usage().total_bytes_used
        adpt._loop.call_soon_threadsafe(release[slow].set)
        complete = dict(early)
        complete.update(_collect_store_results(adpt, 2 - len(early)))

    assert second in early, "A waiter must not wait for the rest of the batch"
    assert first not in early
    assert announced_early == [[fast]]
    assert usage_early == PAGE_SIZE
    assert complete[second].is_successful()
    assert complete[second].bytes_transferred() == 0
    assert complete[first].is_successful()
    assert complete[first].bytes_transferred() == 2 * PAGE_SIZE
    assert listener.stored == [[fast], [slow]]
    assert adpt.get_usage().total_bytes_used == 2 * PAGE_SIZE


def test_overlap_retries_failed_key_while_own_write_runs(adapter):
    """A failed owner's key is retried while this task still writes others."""
    adpt, buf, _ = adapter
    failed, own = create_object_key(98), create_object_key(99)
    started = {failed: threading.Event(), own: threading.Event()}
    release = {failed: asyncio.Event(), own: asyncio.Event()}
    retried = threading.Event()
    real_store = adpt.nixl_agent.dynamic_store
    attempts: dict[ObjectKey, int] = {}

    async def hold_first_attempt(mem_indices, key):
        attempts[key] = attempts.get(key, 0) + 1
        if attempts[key] == 1:
            started[key].set()
            await release[key].wait()
            if key == failed:
                raise RuntimeError("controlled owner failure")
        await real_store(mem_indices, key)
        if key == failed:
            retried.set()

    with patch.object(adpt.nixl_agent, "dynamic_store", side_effect=hold_first_attempt):
        first = adpt.submit_store_task([failed], [create_memory_obj(buf, 0)])
        assert started[failed].wait(timeout=5)
        second = adpt.submit_store_task(
            [failed, own], [create_memory_obj(buf, 1), create_memory_obj(buf, 2)]
        )
        assert started[own].wait(timeout=5)
        # The owner fails while the second task is still writing ``own``.
        adpt._loop.call_soon_threadsafe(release[failed].set)
        retried_early = retried.wait(timeout=5)
        adpt._loop.call_soon_threadsafe(release[own].set)
        complete = _collect_store_results(adpt, 2)

    assert retried_early, "A failed key must be retried while other writes run"
    assert not complete[first].is_successful()
    assert complete[second].is_successful()
    assert complete[second].bytes_transferred() == 2 * PAGE_SIZE
    assert attempts == {failed: 2, own: 1}
    assert adpt.get_usage().total_bytes_used == 2 * PAGE_SIZE
