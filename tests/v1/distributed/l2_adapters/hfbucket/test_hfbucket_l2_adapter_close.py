# SPDX-License-Identifier: Apache-2.0
"""Lifecycle close and post-close delete safety tests for HFBucketL2Adapter."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Iterator, Sequence
from pathlib import Path
import threading
import warnings

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.internal_api import L2AdapterListener
from lmcache.v1.distributed.l2_adapters.hfbucket_l2_adapter import (
    HFBucketL2Adapter,
    HFBucketL2AdapterConfig,
)


class _DummyBucketClient:
    def __init__(self) -> None:
        self.deleted_paths: list[str] = []
        self._lock = threading.Lock()

    def create_bucket(self, bucket_id: str) -> None:
        del bucket_id

    def bucket_info(self, bucket_id: str) -> object:
        return {"bucket_id": bucket_id}

    def get_paths_info(self, bucket_id: str, paths: Sequence[str]) -> list[object]:
        del bucket_id, paths
        return []

    def list_tree(self, bucket_id: str, prefix: str) -> list[object]:
        del bucket_id, prefix
        return []

    def upload_files(self, bucket_id: str, add: Sequence[tuple[bytes, str]]) -> None:
        del bucket_id, add

    def download_files(self, bucket_id: str, files: Sequence[tuple[str, str]]) -> None:
        del bucket_id, files

    def delete_files(self, bucket_id: str, delete: Sequence[str]) -> None:
        del bucket_id
        with self._lock:
            self.deleted_paths.extend(delete)


class _RecordingListener(L2AdapterListener):
    def __init__(self) -> None:
        self.deleted: list[list[ObjectKey]] = []

    def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        pass

    def on_l2_keys_accessed(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l2_keys_deleted(self, keys: list[ObjectKey]) -> None:
        self.deleted.append(list(keys))


@pytest.fixture
def hf_adapter(
    tmp_path: Path,
) -> Iterator[tuple[HFBucketL2Adapter, _DummyBucketClient, _RecordingListener]]:
    client = _DummyBucketClient()
    cfg = HFBucketL2AdapterConfig(
        bucket_handle="hf://buckets/test-org/test-bucket/prod",
        download_tmp_dir=str(tmp_path),
        metadata_cache_ttl_secs=30,
        num_workers=2,
        max_capacity_gb=0.001,
    )
    adp = HFBucketL2Adapter(cfg, bucket_client=client)
    listener = _RecordingListener()
    adp.register_listener(listener)
    try:
        yield adp, client, listener
    finally:
        adp.close()


def _make_key(chunk_id: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="test/model",
        kv_rank=0,
    )


def test_close_is_idempotent(hf_adapter) -> None:
    adp, _, _ = hf_adapter
    adp.close()
    adp.close()


def test_delete_after_close_does_not_raise_or_leak_coroutine(hf_adapter) -> None:
    adp, client, listener = hf_adapter
    key = _make_key(1)
    adp.close()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        adp.delete([key])

    unawaited = [w for w in caught if "never awaited" in str(w.message)]
    assert not unawaited
    assert client.deleted_paths == []
    assert listener.deleted == []


def test_delete_when_loop_stopped_closes_coro_without_warning(
    hf_adapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    adp, client, listener = hf_adapter
    key = _make_key(2)
    monkeypatch.setattr(adp._loop, "is_running", lambda: False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        adp.delete([key])

    unawaited = [w for w in caught if "never awaited" in str(w.message)]
    assert not unawaited
    assert client.deleted_paths == []
    assert listener.deleted == []


def test_delete_when_submit_raises_closes_coro_without_warning(
    hf_adapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    adp, client, listener = hf_adapter
    key = _make_key(3)

    def _boom(_coro, _loop):
        raise RuntimeError("Event loop is closed")

    monkeypatch.setattr("asyncio.run_coroutine_threadsafe", _boom)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        adp.delete([key])

    unawaited = [w for w in caught if "never awaited" in str(w.message)]
    assert not unawaited
    assert client.deleted_paths == []
    assert listener.deleted == []
