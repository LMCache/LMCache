# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for AzureBlobL2Adapter.

Replaces the async Azure Blob SDK client with an in-memory fake so tests
run offline with no external Azure dependencies required.
"""

# Future
from __future__ import annotations

# Standard
from typing import Any, Optional
import select
import threading
import types

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.l2_adapters import azure_blob_l2_adapter as azmod
from lmcache.v1.distributed.l2_adapters import create_l2_adapter
from lmcache.v1.distributed.l2_adapters.azure_blob_l2_adapter import (
    AzureBlobL2Adapter,
    AzureBlobL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.config import get_l2_adapter_config_class
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from lmcache.v1.platform import consume_fd

_EMPTY_LAYOUT = MemoryLayoutDesc(shapes=[], dtypes=[])


class _FakeHttpError(Exception):
    def __init__(
        self, message: str, status_code: int, error_code: Optional[str] = None
    ):
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


class _FakeAzureBackend:
    def __init__(self):
        self.blobs: dict[str, bytes] = {}
        self.lock = threading.Lock()
        self.inject_error: Optional[Exception] = None
        self.chunk_size: Optional[int] = None


class _FakeDownloader:
    def __init__(self, data: bytes, chunk_size: Optional[int]):
        self._data = data
        self._chunk_size = chunk_size

    async def chunks(self):
        if self._chunk_size is None or self._chunk_size >= len(self._data):
            yield self._data
            return
        for start in range(0, len(self._data), self._chunk_size):
            yield self._data[start : start + self._chunk_size]


class _FakeBlobClient:
    def __init__(self, backend: _FakeAzureBackend, name: str):
        self._backend = backend
        self._name = name

    async def upload_blob(self, data: Any, length: int = 0, overwrite: bool = True):
        assert isinstance(data, bytes)
        with self._backend.lock:
            if self._backend.inject_error is not None:
                raise self._backend.inject_error
            self._backend.blobs[self._name] = data

    async def get_blob_properties(self):
        with self._backend.lock:
            if self._backend.inject_error is not None:
                raise self._backend.inject_error
            data = self._backend.blobs.get(self._name)
            if data is None:
                raise _FakeHttpError("BlobNotFound", 404, "BlobNotFound")
            return types.SimpleNamespace(name=self._name, size=len(data))

    async def download_blob(self):
        with self._backend.lock:
            if self._backend.inject_error is not None:
                raise self._backend.inject_error
            data = self._backend.blobs.get(self._name)
            chunk_size = self._backend.chunk_size
        if data is None:
            raise _FakeHttpError("BlobNotFound", 404, "BlobNotFound")
        return _FakeDownloader(data, chunk_size)

    async def delete_blob(self):
        with self._backend.lock:
            if self._backend.inject_error is not None:
                raise self._backend.inject_error
            if self._name not in self._backend.blobs:
                raise _FakeHttpError("BlobNotFound", 404, "BlobNotFound")
            del self._backend.blobs[self._name]


class _FakeAsyncPageIter:
    def __init__(self, items: list[Any], page_size: int, start: int):
        self._items = items
        self._page_size = page_size
        self._offset = start
        self.continuation_token: Optional[str] = None

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._offset >= len(self._items):
            raise StopAsyncIteration
        end = self._offset + self._page_size
        page_items = self._items[self._offset : end]
        self._offset = end
        self.continuation_token = str(end) if end < len(self._items) else None

        async def _page_gen():
            for item in page_items:
                yield item

        return _page_gen()


class _FakeAsyncPager:
    def __init__(self, items: list[Any], page_size: int):
        self._items = items
        self._page_size = max(1, page_size)

    def by_page(self, continuation_token: Optional[str] = None):
        start = int(continuation_token) if continuation_token else 0
        return _FakeAsyncPageIter(self._items, self._page_size, start)


class _FakeContainerClient:
    def __init__(self, backend: _FakeAzureBackend):
        self._backend = backend

    def get_blob_client(self, blob_name: str) -> _FakeBlobClient:
        return _FakeBlobClient(self._backend, blob_name)

    def list_blobs(
        self,
        name_starts_with: Optional[str] = None,
        results_per_page: int = 5000,
    ):
        prefix = name_starts_with or ""
        with self._backend.lock:
            items = [
                types.SimpleNamespace(name=k, size=len(v))
                for k, v in sorted(self._backend.blobs.items())
                if k.startswith(prefix)
            ]
        return _FakeAsyncPager(items, results_per_page)


class _FakeServiceClient:
    def __init__(self, backend: _FakeAzureBackend):
        self._backend = backend
        self.closed = False

    def get_container_client(self, container_name: str) -> _FakeContainerClient:
        return _FakeContainerClient(self._backend)

    async def close(self):
        self.closed = True


def _make_key(model: str, chunk_id: int, salt: str = "") -> ObjectKey:
    return ObjectKey(
        chunk_hash=chunk_id.to_bytes(8, "big"),
        model_name=model,
        kv_rank=0,
        cache_salt=salt,
    )


def _make_mem_obj(size_bytes: int, fill: int = 0) -> TensorMemoryObj:
    raw = torch.full((size_bytes,), fill, dtype=torch.uint8)
    meta = MemoryObjMetadata(
        shape=torch.Size([size_bytes]),
        dtype=torch.uint8,
        address=0,
        phy_size=size_bytes,
        ref_count=1,
        fmt=MemoryFormat.KV_2LTD,
    )
    return TensorMemoryObj(raw_data=raw, metadata=meta, parent_allocator=None)


def _wait_fd(fd: int, timeout: float = 5.0) -> None:
    r, _, _ = select.select([fd], [], [], timeout)
    assert r, f"Timed out waiting for event fd {fd}"
    consume_fd(fd)


@pytest.fixture
def azure_adapter(monkeypatch):
    backend = _FakeAzureBackend()
    fake_svc = _FakeServiceClient(backend)
    monkeypatch.setattr(
        azmod, "_build_blob_service_client", lambda cfg: (fake_svc, None)
    )
    cfg = AzureBlobL2AdapterConfig.from_dict(
        {
            "container_name": "kv-cache",
            "account_name": "myaccount",
            "prefix": "cluster-a",
            "max_concurrency": 4,
            "max_capacity_gb": 1.0,
        }
    )
    adapter = create_l2_adapter(cfg)
    assert isinstance(adapter, AzureBlobL2Adapter)
    try:
        yield adapter, backend
    finally:
        adapter.close()
    assert fake_svc.closed


def test_config_registration_and_validation():
    cfg_cls = get_l2_adapter_config_class("azure_blob")
    assert cfg_cls is AzureBlobL2AdapterConfig

    cfg = cfg_cls.from_dict({"container_name": "kv", "prefix": "/team-a/"})
    assert isinstance(cfg, AzureBlobL2AdapterConfig)
    assert cfg.prefix == "team-a/"
    assert cfg.max_concurrency == 16

    with pytest.raises(ValueError, match="container_name"):
        cfg_cls.from_dict({})
    with pytest.raises(ValueError, match="max_concurrency"):
        cfg_cls.from_dict({"container_name": "kv", "max_concurrency": 0})


def test_store_lookup_load_chunked_and_size_mismatch(azure_adapter):
    adapter, backend = azure_adapter
    backend.chunk_size = 7

    k1 = _make_key("llama-3", 1)
    k2 = _make_key("llama-3", 2)
    obj1 = _make_mem_obj(32, fill=0x5A)
    obj2 = _make_mem_obj(32, fill=0xA5)

    # Store two keys
    store_tid = adapter.submit_store_task([k1, k2], [obj1, obj2])
    _wait_fd(adapter.get_store_event_fd())
    done = adapter.pop_completed_store_tasks()
    assert done[store_tid].is_successful() is True
    assert done[store_tid].bytes_transferred() == 64
    assert adapter.get_usage().total_bytes_used == 64

    # Lookup existing + missing
    missing = _make_key("llama-3", 99)
    lk_tid = adapter.submit_lookup_and_lock_task([k1, missing, k2], {0: _EMPTY_LAYOUT})
    _wait_fd(adapter.get_lookup_and_lock_event_fd())
    lk_bm = adapter.query_lookup_and_lock_result(lk_tid)
    assert lk_bm is not None
    assert lk_bm.test(0) and not lk_bm.test(1) and lk_bm.test(2)

    # Load into fresh buffers across chunk boundaries
    dst1 = _make_mem_obj(32, fill=0)
    dst2 = _make_mem_obj(32, fill=0)
    ld_tid = adapter.submit_load_task([k1, k2], [dst1, dst2])
    _wait_fd(adapter.get_load_event_fd())
    ld_bm = adapter.query_load_result(ld_tid)
    assert ld_bm is not None and ld_bm.test(0) and ld_bm.test(1)
    assert bytes(dst1.byte_array) == bytes(obj1.byte_array)
    assert bytes(dst2.byte_array) == bytes(obj2.byte_array)

    # Size-mismatch load must report miss and never overflow destination
    wrong_dst = _make_mem_obj(16, fill=0x11)
    bad_tid = adapter.submit_load_task([k1], [wrong_dst])
    _wait_fd(adapter.get_load_event_fd())
    bad_bm = adapter.query_load_result(bad_tid)
    assert bad_bm is not None and not bad_bm.test(0)
    assert bytes(wrong_dst.byte_array) == bytes([0x11] * 16)

    # Locked keys are protected from delete until unlocked
    adapter.delete([k1])
    assert adapter.get_usage().total_bytes_used == 64
    adapter.submit_unlock([k1, k2])
    adapter.delete([k1])
    assert adapter.get_usage().total_bytes_used == 32


def test_list_l2_keys_pagination_and_model_filter(azure_adapter):
    adapter, backend = azure_adapter
    keys = [_make_key("model-a", 1), _make_key("model-a", 2), _make_key("model-b", 3)]
    objs = [_make_mem_obj(16, fill=i + 1) for i in range(3)]
    tid = adapter.submit_store_task(keys, objs)
    _wait_fd(adapter.get_store_event_fd())
    assert adapter.pop_completed_store_tasks()[tid].is_successful()

    # Add an unrelated foreign blob that should be ignored gracefully
    backend.blobs["cluster-a/not-a-valid-lmcache-key"] = b"junk"

    page1 = adapter.list_l2_keys(model_name="model-a", page_size=1)
    assert len(page1.entries) == 1
    assert page1.next_page_token is not None

    page2 = adapter.list_l2_keys(
        model_name="model-a", page_size=1, cursor=page1.next_page_token
    )
    assert len(page2.entries) == 1
    assert page2.next_page_token is None


def test_circuit_breaker_disables_after_consecutive_connection_errors(azure_adapter):
    adapter, backend = azure_adapter
    backend.inject_error = ConnectionError("CONNECTION_REFUSED")

    for i in range(AzureBlobL2Adapter.max_connection_failures):
        tid = adapter.submit_store_task([_make_key("m", i)], [_make_mem_obj(8)])
        _wait_fd(adapter.get_store_event_fd())
        assert adapter.pop_completed_store_tasks()[tid].is_successful() is False

    status = adapter.report_status()
    assert status["connection_disabled"] is True
    assert status["is_healthy"] is False

    with pytest.raises(RuntimeError, match="circuit-broken"):
        adapter.list_l2_keys()
