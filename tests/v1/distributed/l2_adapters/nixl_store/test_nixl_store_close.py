# SPDX-License-Identifier: Apache-2.0
"""Unit tests for in-flight transfer handling in NIXL L2 adapter close()."""

# Standard
from pathlib import Path
import importlib
import os
import sys
import threading
import types

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.l2_adapters.config import PersistConfig
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)

PAGE_SIZE = 4096
NUM_BUFFER_PAGES = 8
POOL_SIZE = 4


class FakeNixlBackendError(Exception):
    """Stand-in for nixlBind.nixlBackendError."""


class FakeNixlRepostActiveError(FakeNixlBackendError):
    """Stand-in for nixlRepostActiveError (NIXL_ERR_REPOST_ACTIVE)."""


class _FakeXferHandle:
    """Transfer handle tracked by _FakeNixlAgent."""

    def __init__(self, handle_id: int) -> None:
        self.handle_id = handle_id
        self.state = "INIT"


class _FakeNixlAgent:
    """Controllable NIXL agent for testing close() with in-flight transfers."""

    instances: list["_FakeNixlAgent"] = []
    start_state: str = "PROC"
    fail_release_with: Exception | None = None

    def __init__(self, agent_name: str, config: object) -> None:
        self.agent_name = agent_name
        self.config = config
        self.transfer_started = threading.Event()
        self.allow_finish = threading.Event()
        self.handles: list[_FakeXferHandle] = []
        self.release_handle_calls: list[tuple[int, str]] = []
        self.repost_active_errors: int = 0
        self.deregister_calls: list[object] = []
        self.release_dlist_calls: list[object] = []
        self.events: list[str] = []
        self._next_handle_id = 1
        self._lock = threading.Lock()
        _FakeNixlAgent.instances.append(self)

    def create_backend(self, backend: str, params: dict[str, str]) -> None:
        return None

    def register_memory(
        self, reg_list: list[tuple[int, int, int, str]], mem_type: str = "DRAM"
    ) -> tuple[str, int]:
        return (mem_type, len(reg_list))

    def get_xfer_descs(
        self, xfer_desc: list[tuple[int, int, int]], mem_type: str = "DRAM"
    ) -> tuple[str, int]:
        return (mem_type, len(xfer_desc))

    def prep_xfer_dlist(
        self, agent: str, descs: object, mem_type: str = "DRAM"
    ) -> tuple[str, object]:
        return (mem_type, descs)

    def make_prepped_xfer(
        self,
        direction: str,
        mem_handler: object,
        mem_indices: list[int],
        storage_handler: object,
        storage_indices: list[int],
    ) -> _FakeXferHandle:
        with self._lock:
            handle = _FakeXferHandle(self._next_handle_id)
            self._next_handle_id += 1
            self.handles.append(handle)
            return handle

    def transfer(self, handle: _FakeXferHandle) -> str:
        handle.state = self.start_state
        self.events.append(f"transfer:{handle.state}")
        self.transfer_started.set()
        return handle.state

    def check_xfer_state(self, handle: _FakeXferHandle) -> str:
        if handle.state == "PROC" and self.allow_finish.is_set():
            handle.state = "DONE"
            self.events.append("state:DONE")
        return handle.state

    def release_xfer_handle(self, handle: _FakeXferHandle) -> None:
        self.release_handle_calls.append((handle.handle_id, handle.state))
        if handle.state == "PROC":
            self.repost_active_errors += 1
            self.events.append("release_xfer_handle:REPOST_ACTIVE")
            raise FakeNixlRepostActiveError("NIXL_ERR_REPOST_ACTIVE")
        if self.fail_release_with is not None:
            self.repost_active_errors += 1
            self.events.append("release_xfer_handle:ERROR")
            raise self.fail_release_with
        self.events.append("release_xfer_handle:OK")

    def release_dlist_handle(self, handler: object) -> None:
        self.release_dlist_calls.append(handler)
        self.events.append(f"release_dlist:{handler}")

    def deregister_memory(self, reg_descs: object) -> None:
        self.deregister_calls.append(reg_descs)
        self.events.append(f"deregister:{reg_descs}")


class _FakeNixlAgentConfig:
    """Stand-in for nixl_agent_config."""

    def __init__(self, backends: list[str]) -> None:
        self.backends = backends


@pytest.fixture(scope="module")
def _loaded_nixl_modules():
    """Import NIXL store adapter modules once, stubbing nixl._api if absent."""
    nixl_installed = importlib.util.find_spec("nixl") is not None
    stubbed = False
    if not nixl_installed and "nixl._api" not in sys.modules:
        fake_bind = types.SimpleNamespace(
            nixlBackendError=FakeNixlBackendError,
            nixlRegDList=object,
        )
        fake_api = types.ModuleType("nixl._api")
        fake_api.nixl_agent = _FakeNixlAgent  # type: ignore[attr-defined]
        fake_api.nixl_agent_config = _FakeNixlAgentConfig  # type: ignore[attr-defined]
        fake_api.nixl_prepped_dlist_handle = object  # type: ignore[attr-defined]
        fake_api.nixl_xfer_handle = _FakeXferHandle  # type: ignore[attr-defined]
        fake_api.nixlBind = fake_bind  # type: ignore[attr-defined]
        fake_nixl = types.ModuleType("nixl")
        fake_nixl._api = fake_api  # type: ignore[attr-defined]
        sys.modules["nixl"] = fake_nixl
        sys.modules["nixl._api"] = fake_api
        stubbed = True

    static_mod = importlib.import_module(
        "lmcache.v1.distributed.l2_adapters.nixl_store_l2_adapter"
    )
    dyn_agent_mod = importlib.import_module(
        "lmcache.v1.distributed.l2_adapters.nixl_store_agents.dynamic_nixl_store_agent"
    )
    dyn_mod = importlib.import_module(
        "lmcache.v1.distributed.l2_adapters.nixl_store_dynamic_l2_adapter"
    )
    yield static_mod, dyn_agent_mod, dyn_mod

    if stubbed:
        sys.modules.pop("nixl._api", None)
        sys.modules.pop("nixl", None)


@pytest.fixture
def nixl_modules(_loaded_nixl_modules, monkeypatch: pytest.MonkeyPatch):
    """Bind NIXL store adapter modules to a fresh _FakeNixlAgent per test."""
    static_mod, dyn_agent_mod, dyn_mod = _loaded_nixl_modules
    _FakeNixlAgent.instances.clear()
    _FakeNixlAgent.start_state = "PROC"
    _FakeNixlAgent.fail_release_with = None

    monkeypatch.setattr(static_mod, "NixlAgent", _FakeNixlAgent)
    monkeypatch.setattr(static_mod, "NixlAgentConfig", _FakeNixlAgentConfig)
    monkeypatch.setattr(dyn_agent_mod, "NixlAgent", _FakeNixlAgent)
    monkeypatch.setattr(dyn_agent_mod, "NixlAgentConfig", _FakeNixlAgentConfig)
    return static_mod, dyn_mod


def _make_key(chunk_id: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="test_model",
        kv_rank=0,
    )


def _make_mem_obj(buffer: torch.Tensor, page_index: int = 0) -> TensorMemoryObj:
    start = page_index * PAGE_SIZE
    raw = buffer[start : start + PAGE_SIZE]
    meta = MemoryObjMetadata(
        shape=torch.Size([PAGE_SIZE // 4]),
        dtype=torch.float32,
        address=start,
        phy_size=PAGE_SIZE,
        ref_count=1,
        fmt=MemoryFormat.KV_2LTD,
    )
    return TensorMemoryObj(raw, meta, parent_allocator=None)


def _make_static_adapter(static_mod, tmp_path: Path):
    buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
    l1_desc = L1MemoryDesc(
        ptr=buffer.data_ptr(), size=buffer.numel(), align_bytes=PAGE_SIZE
    )
    config = static_mod.NixlStoreL2AdapterConfig(
        backend="POSIX",
        backend_params={"file_path": str(tmp_path), "use_direct_io": "false"},
        pool_size=POOL_SIZE,
    )
    adpt = static_mod.NixlStoreL2Adapter(config, l1_desc)
    return adpt, buffer, _FakeNixlAgent.instances[-1]


def _make_dynamic_adapter(dyn_mod, tmp_path: Path, persist_enabled: bool = True):
    buffer = torch.empty(PAGE_SIZE * NUM_BUFFER_PAGES, dtype=torch.uint8)
    l1_desc = L1MemoryDesc(
        ptr=buffer.data_ptr(), size=buffer.numel(), align_bytes=PAGE_SIZE
    )
    config = dyn_mod.DynamicNixlStoreL2AdapterConfig(
        backend="POSIX",
        backend_params={
            "file_path": str(tmp_path),
            "use_direct_io": "false",
            "max_capacity_gb": "1",
        },
    )
    config.persist_config = PersistConfig(persist_enabled=persist_enabled)
    adpt = dyn_mod.DynamicNixlStoreL2Adapter(config, l1_desc)
    return adpt, buffer, _FakeNixlAgent.instances[-1]


def test_nixl_store_close_drains_inflight_store(nixl_modules, tmp_path: Path) -> None:
    """close() waits for an active store transfer to finish before teardown."""
    static_mod, _ = nixl_modules
    adpt, buffer, fake = _make_static_adapter(static_mod, tmp_path)

    adpt.submit_store_task([_make_key(1)], [_make_mem_obj(buffer, 0)])
    assert fake.transfer_started.wait(timeout=2.0)

    timer = threading.Timer(0.05, fake.allow_finish.set)
    timer.start()
    try:
        adpt.close()
    finally:
        timer.cancel()

    assert fake.repost_active_errors == 0
    assert fake.release_handle_calls == [(1, "DONE")]
    assert len(fake.deregister_calls) == 2
    assert fake.events.index("release_xfer_handle:OK") < fake.events.index(
        "deregister:('FILE', 4)"
    )
    assert os.listdir(tmp_path) == []


def test_nixl_store_close_raises_on_inflight_store_timeout(
    nixl_modules, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """close() raises and skips teardown if an in-flight store exceeds drain timeout."""
    static_mod, _ = nixl_modules
    monkeypatch.setattr(static_mod, "_CLOSE_DRAIN_TIMEOUT_S", 0.05, raising=False)
    adpt, buffer, fake = _make_static_adapter(static_mod, tmp_path)

    adpt.submit_store_task([_make_key(1)], [_make_mem_obj(buffer, 0)])
    assert fake.transfer_started.wait(timeout=2.0)

    with pytest.raises(RuntimeError, match="in-flight|active|drain"):
        adpt.close()

    assert fake.release_handle_calls == []
    assert fake.deregister_calls == []
    assert len(os.listdir(tmp_path)) == POOL_SIZE


def test_nixl_store_close_raises_on_inflight_load_timeout(
    nixl_modules, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """close() raises and skips teardown if an in-flight load exceeds drain timeout."""
    static_mod, _ = nixl_modules
    monkeypatch.setattr(static_mod, "_CLOSE_DRAIN_TIMEOUT_S", 0.05, raising=False)
    _FakeNixlAgent.start_state = "DONE"
    adpt, buffer, fake = _make_static_adapter(static_mod, tmp_path)

    key = _make_key(1)
    adpt.submit_store_task([key], [_make_mem_obj(buffer, 0)])
    assert fake.transfer_started.wait(timeout=2.0)
    # Wait for store completion before starting an in-flight load.
    while not adpt.pop_completed_store_tasks():
        threading.Event().wait(0.005)

    fake.transfer_started.clear()
    fake.start_state = "PROC"
    adpt.submit_load_task([key], [_make_mem_obj(buffer, 1)])
    assert fake.transfer_started.wait(timeout=2.0)

    with pytest.raises(RuntimeError, match="in-flight|active|drain"):
        adpt.close()

    assert len(fake.release_handle_calls) == 1  # only the completed store
    assert fake.deregister_calls == []
    assert len(os.listdir(tmp_path)) == POOL_SIZE


def test_nixl_store_close_raises_when_release_handle_fails(
    nixl_modules, tmp_path: Path
) -> None:
    """close() raises and skips teardown when release_xfer_handle raises."""
    static_mod, _ = nixl_modules
    _FakeNixlAgent.start_state = "DONE"
    _FakeNixlAgent.fail_release_with = FakeNixlRepostActiveError(
        "NIXL_ERR_REPOST_ACTIVE"
    )
    adpt, buffer, fake = _make_static_adapter(static_mod, tmp_path)

    adpt.submit_store_task([_make_key(1)], [_make_mem_obj(buffer, 0)])
    assert fake.transfer_started.wait(timeout=2.0)
    while not adpt.pop_completed_store_tasks():
        threading.Event().wait(0.005)

    with pytest.raises(RuntimeError, match="release|unreleased|active"):
        adpt.close()

    assert fake.repost_active_errors == 1
    assert fake.deregister_calls == []
    assert len(os.listdir(tmp_path)) == POOL_SIZE


def test_dynamic_nixl_store_close_drains_inflight_store(
    nixl_modules, tmp_path: Path
) -> None:
    """Dynamic adapter close() drains an in-flight store before teardown."""
    _, dyn_mod = nixl_modules
    adpt, buffer, fake = _make_dynamic_adapter(dyn_mod, tmp_path, persist_enabled=False)

    adpt.submit_store_task([_make_key(1)], [_make_mem_obj(buffer, 0)])
    assert fake.transfer_started.wait(timeout=2.0)

    timer = threading.Timer(0.05, fake.allow_finish.set)
    timer.start()
    try:
        adpt.close()
    finally:
        timer.cancel()

    assert fake.repost_active_errors == 0
    assert fake.release_handle_calls == [(1, "DONE")]
    assert len(fake.deregister_calls) == 2  # per-file FILE + L1 DRAM
    assert fake.events.index("release_xfer_handle:OK") < fake.events.index(
        "deregister:('DRAM', 1)"
    )
    assert os.listdir(tmp_path) == []


def test_dynamic_nixl_store_close_raises_on_inflight_store_timeout(
    nixl_modules, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dynamic adapter close() raises and skips teardown on drain timeout."""
    _, dyn_mod = nixl_modules
    monkeypatch.setattr(dyn_mod, "_CLOSE_DRAIN_TIMEOUT_S", 0.05, raising=False)
    adpt, buffer, fake = _make_dynamic_adapter(dyn_mod, tmp_path)

    adpt.submit_store_task([_make_key(1)], [_make_mem_obj(buffer, 0)])
    assert fake.transfer_started.wait(timeout=2.0)

    with pytest.raises(RuntimeError, match="in-flight|active|drain"):
        adpt.close()

    assert fake.release_handle_calls == []
    assert fake.deregister_calls == []
    # The temp file opened for the active write must not be unlinked.
    assert any(".tmp." in name for name in os.listdir(tmp_path))


def test_dynamic_nixl_store_close_raises_when_release_handle_fails(
    nixl_modules, tmp_path: Path
) -> None:
    """Dynamic adapter close() raises and skips teardown on handle release error."""
    _, dyn_mod = nixl_modules
    _FakeNixlAgent.start_state = "DONE"
    _FakeNixlAgent.fail_release_with = FakeNixlRepostActiveError(
        "NIXL_ERR_REPOST_ACTIVE"
    )
    adpt, buffer, fake = _make_dynamic_adapter(dyn_mod, tmp_path)

    adpt.submit_store_task([_make_key(1)], [_make_mem_obj(buffer, 0)])
    assert fake.transfer_started.wait(timeout=2.0)
    while not adpt.pop_completed_store_tasks():
        threading.Event().wait(0.005)

    with pytest.raises(RuntimeError, match="release|unreleased|active"):
        adpt.close()

    assert fake.repost_active_errors == 1
    assert fake.deregister_calls == []
    assert any(".tmp." in name for name in os.listdir(tmp_path))
