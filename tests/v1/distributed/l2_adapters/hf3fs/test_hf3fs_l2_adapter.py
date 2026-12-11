# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText:Copyright (c) 2026 Samsung Electronics Co., Ltd.

"""Tests for Hf3fsL2AdapterConfig and Hf3fs native connector.

This module tests:
1. Hf3fsL2AdapterConfig validation (Python-only, no extension needed)
2. Native C++ 3FS connector I/O operations (requires extension + 3FS cluster)
3. MP mode L2 adapter end-to-end operations (requires extension + 3FS cluster)

Build-time behavior:
- Hf3fs extension is optional — controlled by BUILD_HF3FS or HF3FS_INCLUDE_DIR
- If extension is not built, all hf3fs tests are skipped

Runtime test gating:
- Extension missing → skip all hf3fs tests
- Extension present, cluster unavailable → config tests only
- Extension present, cluster available → full test suite
"""

# Standard
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch
import os
import shutil
import time
import uuid

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.key_codec import encode_fs_filename
from lmcache.v1.distributed.l2_adapters.hf3fs_l2_adapter import Hf3fsL2AdapterConfig
from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
    _object_key_to_string,
)
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)

if TYPE_CHECKING:
    # First Party
    from lmcache.lmcache_hf3fs import LMCacheHf3fsClient

logger = init_logger(__name__)

_MEMORY_TAGS = MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE)

# ---------------------------------------------------------------------------
# Environment / mode detection
# ---------------------------------------------------------------------------

# 3FS cluster params from environment
_HF3FS_MOUNT_POINT = os.environ.get("HF3FS_MOUNT_POINT", "")


def _has_hf3fs_extension() -> bool:
    """Check if lmcache_hf3fs C++ extension is available."""
    try:
        # First Party
        from lmcache.lmcache_hf3fs import LMCacheHf3fsClient  # noqa: F401

        return True
    except ImportError:
        return False


def _has_3fs_cluster() -> bool:
    """Check if 3FS cluster is accessible.

    HF3FS_MOUNT_POINT must be set and contain a 3fs-virt subdirectory.
    """
    mp = os.environ.get("HF3FS_MOUNT_POINT")
    if not mp:
        return False
    return os.path.isdir(os.path.join(mp, "3fs-virt"))


# ---------------------------------------------------------------------------
# Skip markers (mirrors test_mooncake_store_l2_adapter.py pattern)
# ---------------------------------------------------------------------------

requires_hf3fs = pytest.mark.skipif(
    not _has_hf3fs_extension(),
    reason="lmcache_hf3fs C++ extension not available",
)

requires_hf3fs_cluster = pytest.mark.skipif(
    not _has_hf3fs_extension() or not _has_3fs_cluster(),
    reason=("lmcache_hf3fs C++ extension not available or 3FS cluster not accessible"),
)

# Empty layout used for lookup-and-lock calls (no payload, just existence check)
_EMPTY_LAYOUT = MemoryLayoutDesc(shapes=[], dtypes=[])

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def create_object_key(chunk_id: int, model_name: str = "test_model") -> ObjectKey:
    """Create an ObjectKey using LMCache's IntHash2Bytes."""
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name=model_name,
        kv_rank=0,
    )


def create_tagged_object_key(
    chunk_id: int, lora: str, model_name: str = "test_model"
) -> ObjectKey:
    """Create an ObjectKey carrying an identity tag.

    A request config with ``lmcache.tag.*`` produces such a key, and its
    storage name gains a sixth ``@``-separated identity-tags field - the
    shape the startup scan used to reject.
    """
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name=model_name,
        kv_rank=0,
        tags={"lmcache.tag.lora": lora},
    )


def create_memory_obj(size: int = 1024, fill_value: float = 1.0) -> TensorMemoryObj:
    """Create a TensorMemoryObj for testing."""
    raw_data = torch.empty(size, dtype=torch.float32)
    raw_data.fill_(fill_value)
    metadata = MemoryObjMetadata(
        shape=torch.Size([size]),
        dtype=torch.float32,
        address=0,
        phy_size=size * 4,
        fmt=MemoryFormat.KV_2LTD,
        ref_count=1,
    )
    return TensorMemoryObj(raw_data, metadata, parent_allocator=None)


def _wait_for_completions(client, timeout: float = 10.0):
    """Wait for eventfd signal and drain completions.

    Polls the eventfd until completions are available or timeout expires.
    """
    # Standard
    import select

    event_fd = client.event_fd()
    start_time = os.times().elapsed if hasattr(os, "times") else 0

    while True:
        completions = client.drain_completions()
        if completions:
            return completions

        elapsed = os.times().elapsed if hasattr(os, "times") else 0
        if elapsed - start_time > timeout:
            raise TimeoutError(f"Timed out waiting for completions after {timeout}s")

        try:
            select.select([event_fd], [], [], 0.1)
        except (ValueError, OSError):
            break

    return client.drain_completions()


def _wait_for_store(adapter, timeout: float = 10.0):
    """Wait for the L2 adapter's store eventfd to be signaled.

    The NativeConnectorL2Adapter uses a background demux thread that polls
    the native client's eventfd. This helper waits for the demux thread to
    process completions and signal the store eventfd.
    """
    # Standard
    import select

    store_fd = adapter.get_store_event_fd()
    start = os.times().elapsed if hasattr(os, "times") else 0

    while True:
        completed = adapter.pop_completed_store_tasks()
        if completed:
            return completed

        elapsed = os.times().elapsed if hasattr(os, "times") else 0
        if elapsed - start > timeout:
            raise TimeoutError(
                f"Timed out waiting for store completion after {timeout}s"
            )

        try:
            select.select([store_fd], [], [], 0.1)
        except (ValueError, OSError):
            break

    return adapter.pop_completed_store_tasks()


def _wait_for_lookup(adapter, timeout: float = 10.0):
    """Wait for the L2 adapter's lookup to complete.

    Polls the internal _completed_lookups dict directly, which is more
    reliable than waiting on the eventfd since the demux thread may have
    processing delays.
    """
    start = os.times().elapsed if hasattr(os, "times") else 0

    while True:
        elapsed = os.times().elapsed if hasattr(os, "times") else 0
        if elapsed - start > timeout:
            raise TimeoutError(f"Timed out waiting for lookup after {timeout}s")

        with adapter._lock:
            if adapter._completed_lookups:
                return
        time.sleep(0.1)


def _wait_for_load(adapter, timeout: float = 10.0):
    """Wait for the L2 adapter's load to complete."""
    start = os.times().elapsed if hasattr(os, "times") else 0

    while True:
        elapsed = os.times().elapsed if hasattr(os, "times") else 0
        if elapsed - start > timeout:
            raise TimeoutError(f"Timed out waiting for load after {timeout}s")

        with adapter._lock:
            if adapter._completed_loads:
                return
        time.sleep(0.1)


def _sharded_path(base_path: Path, key: ObjectKey) -> Path:
    """Expected on-disk path of ``key`` under the two-level shard layout."""
    chunk_hex = key.chunk_hash.hex()
    return base_path / chunk_hex[:2] / chunk_hex[2:4] / encode_fs_filename(key)


def _make_client(
    mount_point: Path, base_paths: str, shard_dirs: bool
) -> "LMCacheHf3fsClient":
    """Create a small LMCacheHf3fsClient with the key buffer enabled."""
    # First Party
    from lmcache.lmcache_hf3fs import LMCacheHf3fsClient

    return LMCacheHf3fsClient(
        mount_point=str(mount_point),
        base_paths=base_paths,
        num_workers=4,
        ior_entries=128,
        io_depth=0,
        numa_id=-1,
        iov_size=209715200,
        time_out=200,
        enable_key_buffer=True,
        shard_dirs=shard_dirs,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def hf3fs_test_mount_point(tmp_path) -> Path:
    """Create and yield a 3FS mount point directory.

    When 3FS cluster is available, returns the HF3FS_MOUNT_POINT directory.
    Otherwise returns a tmp_path subdirectory for config-only tests.
    """
    if _has_3fs_cluster():
        return Path(_HF3FS_MOUNT_POINT)
    mp = tmp_path / "3fs_mount"
    mp.mkdir()
    return mp


@pytest.fixture
def hf3fs_test_base_path(hf3fs_test_mount_point: Path, tmp_path) -> Iterator[Path]:
    """Create and yield a base path under the mount point.

    When 3FS cluster is available, creates a unique test subdirectory
    and removes it on teardown.
    Otherwise creates a tmp_path subdirectory for config-only tests.
    """
    if _has_3fs_cluster():
        test_dir = hf3fs_test_mount_point / f"test_{uuid.uuid4().hex[:8]}"
        test_dir.mkdir(parents=True, exist_ok=True)
        try:
            yield test_dir
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)
        return
    bp = hf3fs_test_mount_point / "path1"
    bp.mkdir(exist_ok=True)
    yield bp


@pytest.fixture
def hf3fs_test_multi_base_paths(
    hf3fs_test_mount_point: Path, tmp_path
) -> Iterator[tuple[Path, Path]]:
    """Create and yield multiple base paths under the mount point.

    When 3FS cluster is available, creates two unique test subdirectories
    and removes them on teardown.
    Otherwise creates tmp_path subdirectories for config-only tests.
    """
    if _has_3fs_cluster():
        path1 = hf3fs_test_mount_point / f"test_{uuid.uuid4().hex[:8]}_a"
        path2 = hf3fs_test_mount_point / f"test_{uuid.uuid4().hex[:8]}_b"
        try:
            path1.mkdir(parents=True, exist_ok=True)
            path2.mkdir(parents=True, exist_ok=True)
            yield path1, path2
        finally:
            shutil.rmtree(path1, ignore_errors=True)
            shutil.rmtree(path2, ignore_errors=True)
        return
    path1 = hf3fs_test_mount_point / "path1"
    path2 = hf3fs_test_mount_point / "path2"
    path1.mkdir(exist_ok=True)
    path2.mkdir(exist_ok=True)
    yield path1, path2


@pytest.fixture
def hf3fs_native_client(hf3fs_test_base_path):
    """Provide LMCacheHf3fsClient for integration tests.

    Requires both the C++ extension and 3FS cluster.
    """
    test_dir = hf3fs_test_base_path
    mount_point = test_dir.parent
    base_paths = str(test_dir)

    # First Party
    from lmcache.lmcache_hf3fs import LMCacheHf3fsClient

    client = LMCacheHf3fsClient(
        mount_point=str(mount_point),
        base_paths=base_paths,
        num_workers=2,
        ior_entries=128,
        io_depth=0,
        numa_id=-1,
        iov_size=209715200,
        time_out=200,
        enable_key_buffer=True,
    )
    yield client, str(mount_point), base_paths
    # hf3fs_test_base_path removes the test directory after this teardown.
    client.close()


@pytest.fixture
def hf3fs_l2_adapter(hf3fs_native_client):
    """Provide NativeConnectorL2Adapter wrapping LMCacheHf3fsClient."""
    # First Party
    from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
        NativeConnectorL2Adapter,
    )

    client = hf3fs_native_client[0]
    adapter = NativeConnectorL2Adapter(
        client,
        _MEMORY_TAGS,
        type_name="Hf3fsL2Adapter",
    )
    # Closing only the client leaves the demux thread running, and it can
    # abort the interpreter at exit.
    try:
        yield adapter
    finally:
        adapter.close()


# =============================================================================
# Config Unit Tests (no C++ extension needed)
# =============================================================================


class TestHf3fsL2AdapterConfig:
    """Unit tests for Hf3fsL2AdapterConfig validation."""

    def test_valid_config(self, hf3fs_test_mount_point, hf3fs_test_base_path):
        """Test valid config creation."""
        config_dict = {
            "mount_point": str(hf3fs_test_mount_point),
            "base_paths": str(hf3fs_test_base_path),
            "num_workers": 4,
        }
        config = Hf3fsL2AdapterConfig.from_dict(config_dict)
        assert config.mount_point == str(hf3fs_test_mount_point)
        assert config.base_paths == str(hf3fs_test_base_path)
        assert config.num_workers == 4
        assert config.ior_entries == 256  # default
        assert config.io_depth == 0  # default
        assert config.numa_id == -1  # default
        assert config.iov_size == 209715200  # default

    def test_invalid_mount_point_not_exists(self):
        """Test validation fails when mount_point doesn't exist."""
        config_dict = {
            "mount_point": "/nonexistent/path",
            "base_paths": "/some/path",
        }
        with pytest.raises(ValueError, match="does not exist"):
            Hf3fsL2AdapterConfig.from_dict(config_dict)

    def test_invalid_mount_point_not_directory(self, tmp_path):
        """Test validation fails when mount_point is not a directory."""
        mount_point = tmp_path / "file"
        mount_point.touch()

        config_dict = {
            "mount_point": str(mount_point),
            "base_paths": str(tmp_path),
        }
        with pytest.raises(ValueError, match="is not a directory"):
            Hf3fsL2AdapterConfig.from_dict(config_dict)

    def test_invalid_base_path_not_subdirectory(self, hf3fs_test_mount_point, tmp_path):
        """Test validation fails when base_path is not subdirectory."""
        other_path = tmp_path / "other_path"
        other_path.mkdir()

        config_dict = {
            "mount_point": str(hf3fs_test_mount_point),
            "base_paths": str(other_path),
        }
        with pytest.raises(ValueError, match="not a subdirectory"):
            Hf3fsL2AdapterConfig.from_dict(config_dict)

    def test_invalid_base_path_not_exists(self, hf3fs_test_mount_point):
        """Test validation fails when base_path doesn't exist."""
        base_path = hf3fs_test_mount_point / "nonexistent"

        config_dict = {
            "mount_point": str(hf3fs_test_mount_point),
            "base_paths": str(base_path),
        }
        with pytest.raises(ValueError, match="does not exist"):
            Hf3fsL2AdapterConfig.from_dict(config_dict)

    def test_invalid_ior_entries_range(self, hf3fs_test_base_path):
        """Test validation fails for ior_entries outside [128, 1024]."""
        config_dict = {
            "mount_point": str(hf3fs_test_base_path.parent),
            "base_paths": str(hf3fs_test_base_path),
            "ior_entries": 50,
        }
        with pytest.raises(ValueError, match="range"):
            Hf3fsL2AdapterConfig.from_dict(config_dict)

        config_dict["ior_entries"] = 2000
        with pytest.raises(ValueError, match="range"):
            Hf3fsL2AdapterConfig.from_dict(config_dict)

    def test_invalid_io_depth_range(self, hf3fs_test_base_path):
        """Test validation fails for io_depth outside [-128, 128]."""
        config_dict = {
            "mount_point": str(hf3fs_test_base_path.parent),
            "base_paths": str(hf3fs_test_base_path),
            "io_depth": -200,
        }
        with pytest.raises(ValueError, match="range"):
            Hf3fsL2AdapterConfig.from_dict(config_dict)

        config_dict["io_depth"] = 200
        with pytest.raises(ValueError, match="range"):
            Hf3fsL2AdapterConfig.from_dict(config_dict)

    def test_invalid_iov_size_range(self, hf3fs_test_base_path):
        """Test validation fails for iov_size outside [100MB, 2GB]."""
        config_dict = {
            "mount_point": str(hf3fs_test_base_path.parent),
            "base_paths": str(hf3fs_test_base_path),
            "iov_size": 50000000,  # 50MB
        }
        with pytest.raises(ValueError, match="range"):
            Hf3fsL2AdapterConfig.from_dict(config_dict)

        config_dict["iov_size"] = 3000000000  # 3GB
        with pytest.raises(ValueError, match="range"):
            Hf3fsL2AdapterConfig.from_dict(config_dict)

    def test_invalid_num_workers(self, hf3fs_test_base_path):
        """Test validation fails for invalid num_workers."""
        config_dict = {
            "mount_point": str(hf3fs_test_base_path.parent),
            "base_paths": str(hf3fs_test_base_path),
            "num_workers": 0,
        }
        with pytest.raises(ValueError, match="positive"):
            Hf3fsL2AdapterConfig.from_dict(config_dict)

    def test_multi_path_config(self, hf3fs_test_multi_base_paths):
        """Test multi-path configuration."""
        path1, path2 = hf3fs_test_multi_base_paths
        config_dict = {
            "mount_point": str(path1.parent),
            "base_paths": f"{path1},{path2}",
        }
        config = Hf3fsL2AdapterConfig.from_dict(config_dict)
        assert config.base_paths == f"{path1},{path2}"

    def test_help_method(self):
        """Test help method returns documentation."""
        help_text = Hf3fsL2AdapterConfig.help()
        assert "mount_point" in help_text
        assert "base_paths" in help_text
        assert "num_workers" in help_text
        assert "ior_entries" in help_text
        assert "io_depth" in help_text
        assert "numa_id" in help_text
        assert "iov_size" in help_text


# =============================================================================
# Per-Op Workers Config Tests (no C++ extension needed)
# =============================================================================


class TestHf3fsPerOpWorkersConfig:
    """Unit tests for per_op_workers field in Hf3fsL2AdapterConfig."""

    def _make_config_dict(
        self,
        mount_point: Path,
        base_path: Path,
        **overrides: object,
    ) -> dict:
        """Build a base config dict with valid paths and apply overrides."""
        d = {
            "mount_point": str(mount_point),
            "base_paths": str(base_path),
            "num_workers": 4,
        }
        d.update(overrides)
        return d

    def test_default_per_op_workers_is_none(self, tmp_path: Path) -> None:
        """When per_op_workers is absent from dict, config should have None."""
        mp = tmp_path / "mp"
        mp.mkdir()
        bp = mp / "bp"
        bp.mkdir()
        config = Hf3fsL2AdapterConfig.from_dict(
            {
                "mount_point": str(mp),
                "base_paths": str(bp),
                "num_workers": 4,
            }
        )
        assert config.per_op_workers is None

    def test_per_op_workers_with_valid_dict(self, tmp_path: Path) -> None:
        """per_op_workers dict is stored as-is when all values are valid."""
        mp = tmp_path / "mp"
        mp.mkdir()
        bp = mp / "bp"
        bp.mkdir()
        config = Hf3fsL2AdapterConfig.from_dict(
            {
                "mount_point": str(mp),
                "base_paths": str(bp),
                "num_workers": 4,
                "per_op_workers": {"retrieve": 4, "store": 2},
            }
        )
        assert config.per_op_workers == {"retrieve": 4, "store": 2}

    def test_per_op_workers_with_all_lane_keys(self, tmp_path: Path) -> None:
        """All four lane keys are accepted."""
        mp = tmp_path / "mp"
        mp.mkdir()
        bp = mp / "bp"
        bp.mkdir()
        config = Hf3fsL2AdapterConfig.from_dict(
            {
                "mount_point": str(mp),
                "base_paths": str(bp),
                "num_workers": 4,
                "per_op_workers": {
                    "lookup": 2,
                    "retrieve": 4,
                    "store": 4,
                    "delete": 1,
                },
            }
        )
        assert config.per_op_workers == {
            "lookup": 2,
            "retrieve": 4,
            "store": 4,
            "delete": 1,
        }

    def test_per_op_workers_negative_raises_value_error(self, tmp_path: Path) -> None:
        """A negative worker count raises ValueError."""
        mp = tmp_path / "mp"
        mp.mkdir()
        bp = mp / "bp"
        bp.mkdir()
        with pytest.raises(ValueError, match="per_op_workers\\["):
            Hf3fsL2AdapterConfig.from_dict(
                {
                    "mount_point": str(mp),
                    "base_paths": str(bp),
                    "num_workers": 4,
                    "per_op_workers": {"retrieve": -1},
                }
            )

    def test_help_includes_per_op_workers(
        self,
    ) -> None:
        """help() string documents the new field."""
        help_text = Hf3fsL2AdapterConfig.help()
        assert "per_op_workers" in help_text
        assert "retrieve" in help_text
        assert "store" in help_text


# =============================================================================
# Key Buffer Config Tests (no C++ extension)
# =============================================================================


class TestHf3fsKeyBufferConfig:
    """Tests for Hf3fsL2AdapterConfig.enable_key_buffer."""

    def _make_hf3fs_config(
        self,
        tmp_path: Any,
        enable_key_buffer: bool | None = None,
    ) -> Hf3fsL2AdapterConfig:
        """Create an Hf3fsL2AdapterConfig with standard test defaults."""
        bp = tmp_path / "path1"
        bp.mkdir()
        kwargs: dict[str, Any] = {
            "mount_point": str(tmp_path),
            "base_paths": str(bp),
            "num_workers": 4,
        }
        if enable_key_buffer is not None:
            kwargs["enable_key_buffer"] = enable_key_buffer
        return Hf3fsL2AdapterConfig(**kwargs)

    def test_default_is_true(self, tmp_path: Any) -> None:
        """Default enable_key_buffer is True."""
        config = self._make_hf3fs_config(tmp_path)
        assert config.enable_key_buffer is True

    def test_explicitly_disabled(self, tmp_path: Any) -> None:
        """Setting enable_key_buffer=False is stored as False."""
        config = self._make_hf3fs_config(tmp_path, enable_key_buffer=False)
        assert config.enable_key_buffer is False

    def test_from_dict_default(self, tmp_path: Any) -> None:
        """from_dict with no enable_key_buffer key defaults to True."""
        bp = tmp_path / "path1"
        bp.mkdir()
        d: dict[str, Any] = {
            "type": "hf3fs",
            "mount_point": str(tmp_path),
            "base_paths": str(bp),
            "num_workers": 4,
            "ior_entries": 256,
            "io_depth": 0,
            "numa_id": -1,
            "iov_size": 209715200,
        }
        config = Hf3fsL2AdapterConfig.from_dict(d)
        assert config.enable_key_buffer is True

    def test_from_dict_invalid_type(self, tmp_path: Any) -> None:
        """from_dict rejects non-boolean enable_key_buffer."""
        bp = tmp_path / "path1"
        bp.mkdir()
        d: dict[str, Any] = {
            "type": "hf3fs",
            "mount_point": str(tmp_path),
            "base_paths": str(bp),
            "num_workers": 4,
            "ior_entries": 256,
            "io_depth": 0,
            "numa_id": -1,
            "iov_size": 209715200,
            "enable_key_buffer": "yes",
        }
        with pytest.raises(ValueError, match="boolean"):
            Hf3fsL2AdapterConfig.from_dict(d)


# =============================================================================
# Shard Dirs Config Tests (no C++ extension)
# =============================================================================


class TestHf3fsShardDirsConfig:
    """Tests for Hf3fsL2AdapterConfig.shard_dirs."""

    def _config_dict(self, tmp_path: Path, **overrides: object) -> dict:
        """Build a valid config dict and apply overrides."""
        bp = tmp_path / "path1"
        bp.mkdir()
        d: dict[str, Any] = {
            "type": "hf3fs",
            "mount_point": str(tmp_path),
            "base_paths": str(bp),
        }
        d.update(overrides)
        return d

    def test_from_dict_default_is_false(self, tmp_path: Path) -> None:
        """Omitting shard_dirs keeps the flat layout."""
        config = Hf3fsL2AdapterConfig.from_dict(self._config_dict(tmp_path))
        assert config.shard_dirs is False

    def test_from_dict_enabled(self, tmp_path: Path) -> None:
        """shard_dirs=True is stored as True."""
        config = Hf3fsL2AdapterConfig.from_dict(
            self._config_dict(tmp_path, shard_dirs=True)
        )
        assert config.shard_dirs is True

    def test_from_dict_invalid_type(self, tmp_path: Path) -> None:
        """from_dict rejects a non-boolean shard_dirs."""
        with pytest.raises(ValueError, match="shard_dirs must be a boolean"):
            Hf3fsL2AdapterConfig.from_dict(
                self._config_dict(tmp_path, shard_dirs="true")
            )

    def test_help_documents_shard_dirs(self) -> None:
        """help() documents the shard_dirs field."""
        assert "shard_dirs" in Hf3fsL2AdapterConfig.help()


# =============================================================================
# Capacity Config Tests (no C++ extension)
# =============================================================================


class TestHf3fsCapacityConfig:
    """Tests for Hf3fsL2AdapterConfig.max_capacity_gb.

    ``max_capacity_gb`` only declares capacity for usage accounting;
    watermark eviction runs only when the adapter spec also carries an
    ``eviction`` block.
    """

    def _make_config_dict(self, tmp_path: Any, **extra: Any) -> dict[str, Any]:
        """Build a base config dict with valid paths and apply overrides."""
        bp = tmp_path / "path1"
        bp.mkdir()
        d: dict[str, Any] = {
            "mount_point": str(tmp_path),
            "base_paths": str(bp),
            "num_workers": 4,
        }
        d.update(extra)
        return d

    def test_default_capacity_is_zero(self, tmp_path: Any) -> None:
        """Default max_capacity_gb is 0 (capacity accounting disabled)."""
        config = Hf3fsL2AdapterConfig.from_dict(self._make_config_dict(tmp_path))
        assert config.max_capacity_gb == 0

    def test_capacity_without_eviction_warns(self, tmp_path: Any) -> None:
        """Declaring capacity without an eviction block logs a warning."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import hf3fs_l2_adapter

        with patch.object(hf3fs_l2_adapter.logger, "warning") as warn:
            config = Hf3fsL2AdapterConfig.from_dict(
                self._make_config_dict(tmp_path, max_capacity_gb=500)
            )
        assert config.max_capacity_gb == 500
        assert len(warn.call_args_list) == 1
        msg = warn.call_args_list[0][0][0] % warn.call_args_list[0][0][1:]
        assert "eviction" in msg
        assert "500" in msg

    def test_negative_capacity_raises_value_error(self, tmp_path: Any) -> None:
        """A negative max_capacity_gb raises ValueError."""
        with pytest.raises(ValueError, match="max_capacity_gb"):
            Hf3fsL2AdapterConfig.from_dict(
                self._make_config_dict(tmp_path, max_capacity_gb=-1)
            )

    def test_help_includes_capacity(self) -> None:
        """help() documents the max_capacity_gb field."""
        help_text = Hf3fsL2AdapterConfig.help()
        assert "max_capacity_gb" in help_text
        assert "eviction" in help_text


# =============================================================================
# Startup Hydration Unit Tests (no C++ extension / cluster needed)
# =============================================================================


class _MockHf3fsClient:
    """Minimal fake exposing the client contract used for hydration.

    The adapter only touches ``event_fd`` / ``close`` at runtime (the
    scan data comes back from ``get_existing_keys_with_sizes``), so the
    demux thread simply polls an inert pipe, as in the real adapter when
    no operations are submitted.

    Callers describe pre-existing files as ``ObjectKey``s, but the client
    contract returns undecoded storage names, so the fake encodes them with
    the same codec that produced the real filenames. Handing the keys back
    unchanged would keep the fake from ever disagreeing with the codec - and
    such a disagreement is exactly how every tagged key once disappeared from
    the startup scan.
    """

    def __init__(self, existing: list[tuple[ObjectKey, int]] | None = None) -> None:
        # First Party
        from lmcache.v1.distributed.key_codec import encode_storage_key

        self._existing: list[tuple[str, int]] = [
            (encode_storage_key(key), size) for key, size in (existing or [])
        ]
        self._r, self._w = os.pipe()

    def event_fd(self) -> int:
        return self._r

    def get_existing_keys_with_sizes(self) -> list[tuple[str, int]]:
        return list(self._existing)

    def close(self) -> None:
        for fd in (self._r, self._w):
            try:
                os.close(fd)
            except OSError:
                pass


class _RecordingListener:
    """Captures ``on_l2_keys_stored`` notifications for policy-seeding checks."""

    def __init__(self) -> None:
        self.stored: list[list[ObjectKey]] = []
        self.sizes: list[list[int]] = []

    def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        self.stored.append(list(keys))
        self.sizes.append(list(sizes))


class TestHf3fsHydration:
    """Startup usage hydration from pre-existing 3FS files.

    These exercise ``Hf3fsNativeL2Adapter`` against a fake client so the
    recovery path (seed usage from the native startup scan, then seed
    each registered eviction-policy listener) is unit-tested without a
    3FS cluster.
    """

    _CAPACITY_BYTES = 4 * 1024 * 1024  # 4 MiB, power of two for exact GiB math

    def _make_adapter(self, existing):
        # First Party
        from lmcache.v1.distributed.l2_adapters.hf3fs_l2_adapter import (
            Hf3fsNativeL2Adapter,
        )

        client = _MockHf3fsClient(existing)
        adapter = Hf3fsNativeL2Adapter(
            client,
            type_name="Hf3fsL2Adapter",
            max_capacity_gb=self._CAPACITY_BYTES / 1024**3,
        )
        return client, adapter

    def test_scan_seeds_usage_and_listeners_once(self) -> None:
        """The startup scan seeds usage and each listener exactly once.

        Covers, in one adapter lifetime: usage reflecting pre-existing
        bytes, the scanned ``ObjectKey``s matching the ones a store would
        produce (no lossy re-encoding), one listener seed per registered
        listener, and no double-counting under repeated registration.
        """
        keys = [create_object_key(9000 + i) for i in range(4)]
        sizes = [4096 + i * 1024 for i in range(4)]  # 4096, 5120, 6144, 7168
        existing = [(k, s) for k, s in zip(keys, sizes, strict=False)]

        _client, adapter = self._make_adapter(existing)
        try:
            usage = adapter.get_usage()
            expected = sum(sizes)
            assert usage.total_capacity_bytes == self._CAPACITY_BYTES
            assert usage.total_bytes_used == expected
            assert abs(usage.usage_fraction - expected / self._CAPACITY_BYTES) < 1e-9

            listener_a = _RecordingListener()
            listener_b = _RecordingListener()
            adapter.register_listener(listener_a)
            adapter.register_listener(listener_b)

            # Seed keys are exactly the stores' keys, one batch per listener.
            assert listener_a.stored == [keys]
            assert listener_b.stored == [keys]
            assert listener_a.sizes == [sizes]
            assert listener_b.sizes == [sizes]

            # Registering more listeners never re-credits usage.
            assert adapter.get_usage().total_bytes_used == expected
        finally:
            adapter.close()

    def test_empty_scan_seeds_nothing(self) -> None:
        """No existing files (e.g. collect_file_sizes disabled), no seeds."""
        _client, adapter = self._make_adapter([])
        try:
            assert adapter.get_usage().total_bytes_used == 0
            listener = _RecordingListener()
            adapter.register_listener(listener)
            assert listener.stored == []
        finally:
            adapter.close()

    def test_tagged_and_untagged_keys_coexist(self) -> None:
        """Same hash, different identity tags: three keys, never fewer.

        ``lmcache.tag.*`` request configs append an identity-tags field to
        the storage name, so a tagged key and an untagged one can share
        model, rank, group and chunk hash. All three variants here (untagged,
        tagged with an empty salt, tagged with a salt) must be seeded
        separately: collapsing them would under-count usage and leave a
        reclaimable file unknown to the eviction policy.
        """
        plain = create_object_key(9500)
        tagged = ObjectKey(
            chunk_hash=plain.chunk_hash,
            model_name=plain.model_name,
            kv_rank=0,
            tags={"lmcache.tag.lora": "adapter-a"},
        )
        salted_tagged = ObjectKey(
            chunk_hash=plain.chunk_hash,
            model_name=plain.model_name,
            kv_rank=0,
            cache_salt="s1",
            tags={"lmcache.tag.lora": "adapter-b"},
        )
        keys = [plain, tagged, salted_tagged]
        sizes = [4096, 8192, 2048]

        _client, adapter = self._make_adapter(
            list(zip(keys, sizes, strict=True)),
        )
        try:
            assert adapter.get_usage().total_bytes_used == sum(sizes)

            listener = _RecordingListener()
            adapter.register_listener(listener)
            assert len(listener.stored) == 1
            seeded = listener.stored[0]
            assert len(set(seeded)) == 3, "identities collapsed into one another"
            # Tags are a mapping, so compare them as sorted item tuples.
            assert sorted(
                tuple(sorted(key.identity.tags.items())) for key in seeded
            ) == [
                (),
                (("lmcache.tag.lora", "adapter-a"),),
                (("lmcache.tag.lora", "adapter-b"),),
            ]
        finally:
            adapter.close()


# =============================================================================
# Factory Tests
# =============================================================================


class TestHf3fsAdapterFactory:
    """Tests for Hf3fs adapter factory behavior."""

    @requires_hf3fs_cluster
    def test_adapter_creation(self, hf3fs_test_mount_point, hf3fs_test_base_path):
        """Test adapter can be created with LMCacheHf3fsClient."""
        # First Party
        from lmcache.lmcache_hf3fs import LMCacheHf3fsClient
        from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
            NativeConnectorL2Adapter,
        )

        client = LMCacheHf3fsClient(
            mount_point=str(hf3fs_test_mount_point),
            base_paths=str(hf3fs_test_base_path),
            num_workers=2,
            ior_entries=128,
            io_depth=0,
            numa_id=-1,
            iov_size=209715200,
            time_out=200,
            enable_key_buffer=True,
        )
        assert client is not None
        try:
            adapter = NativeConnectorL2Adapter(
                client,
                _MEMORY_TAGS,
                type_name="Hf3fsL2Adapter",
            )
            assert adapter is not None
        finally:
            adapter.close()
            client.close()

    def test_adapter_creation_no_extension(
        self, hf3fs_test_mount_point, hf3fs_test_base_path
    ):
        """Test adapter creation fails when C++ extension is not available."""
        if _has_hf3fs_extension():
            pytest.skip("C++ Hf3fs extension is available")

        config = Hf3fsL2AdapterConfig.from_dict(
            {
                "mount_point": str(hf3fs_test_mount_point),
                "base_paths": str(hf3fs_test_base_path),
                "num_workers": 2,
            }
        )

        # First Party
        from lmcache.v1.distributed.l2_adapters.hf3fs_l2_adapter import (
            _create_hf3fs_l2_adapter,
        )

        with pytest.raises(RuntimeError, match="requires the C\\+\\+ extension"):
            _create_hf3fs_l2_adapter(config)


# =============================================================================
# Integration Tests (require C++ extension + 3FS cluster)
# =============================================================================


@requires_hf3fs_cluster
class TestHf3fsNativeConnector:
    """Test C++ native 3FS connector I/O operations.

    These tests require:
    1. The C++ Hf3fs extension (lmcache_hf3fs) to be built
    2. A running 3FS cluster (HF3FS_MOUNT_POINT + 3fs-virt subdirectory)
    """

    def test_client_creation(self, hf3fs_native_client):
        """Test LMCacheHf3fsClient creation and basic parameters."""
        client = hf3fs_native_client[0]
        assert client is not None
        # Verify the client can be closed without error
        client.close()

    def test_concurrent_same_key_stores_publish_whole_object(
        self, hf3fs_native_client: tuple["LMCacheHf3fsClient", str, str]
    ) -> None:
        """Concurrent writers publish one complete value without leftover files."""
        client, _, base_path = hf3fs_native_client
        object_key = create_object_key(1102)
        key = _object_key_to_string(object_key)
        payloads = [bytes([i]) * (4 * 1024 * 1024) for i in range(8)]
        client.submit_batch_set(
            [key] * len(payloads), [memoryview(data) for data in payloads]
        )
        assert _wait_for_completions(client)[0][1]
        result = bytearray(len(payloads[0]))
        client.submit_batch_get([key], [memoryview(result)])
        assert _wait_for_completions(client)[0][3] == [True]
        assert bytes(result) in payloads
        path = Path(base_path) / encode_fs_filename(object_key)
        assert list(Path(base_path).iterdir()) == [path]

    def test_single_put_get_roundtrip(self, hf3fs_native_client):
        """Test single key write-read cycle with data verification."""
        client = hf3fs_native_client[0]
        key = _object_key_to_string(create_object_key(100))
        memory_obj = create_memory_obj(1024)
        data = bytes(memory_obj.byte_array)

        # Put
        client.submit_batch_set([key], [memoryview(data)])
        _wait_for_completions(client)

        # Get
        buf = bytearray(len(data))
        client.submit_batch_get([key], [memoryview(buf)])
        _wait_for_completions(client)

        assert bytes(buf) == data

    def test_batch_put_get(self, hf3fs_native_client):
        """Test multi-key batch operations."""
        client = hf3fs_native_client[0]
        keys = [_object_key_to_string(create_object_key(i)) for i in range(5)]
        memory_objs = [create_memory_obj(1024) for _ in keys]
        data_list = [bytes(obj.byte_array) for obj in memory_objs]
        memviews = [memoryview(d) for d in data_list]

        # Batch put
        client.submit_batch_set(keys, memviews)
        _wait_for_completions(client)

        # Batch get
        buffers = [bytearray(len(d)) for d in data_list]
        client.submit_batch_get(keys, [memoryview(b) for b in buffers])
        _wait_for_completions(client)

        for i, (expected, buf) in enumerate(zip(data_list, buffers, strict=False)):
            assert bytes(buf) == expected, f"Key {i} mismatch"

    def test_exists_check(self, hf3fs_native_client):
        """Test exists() for existing and non-existing keys."""
        client = hf3fs_native_client[0]
        existing_key = _object_key_to_string(create_object_key(200))
        non_existing_key = _object_key_to_string(create_object_key(999))

        # Check non-existing key
        client.submit_batch_exists([non_existing_key])
        completions = _wait_for_completions(client)
        assert len(completions) == 1
        assert completions[0][3] == [False]

        # Store and check existing key
        memory_obj = create_memory_obj(512)
        data = bytes(memory_obj.byte_array)
        client.submit_batch_set([existing_key], [memoryview(data)])
        _wait_for_completions(client)

        client.submit_batch_exists([existing_key])
        completions = _wait_for_completions(client)
        assert len(completions) == 1
        assert completions[0][3] == [True]

    def test_delete_key(self, hf3fs_native_client):
        """Test write then delete, verify key no longer exists."""
        client = hf3fs_native_client[0]
        key = _object_key_to_string(create_object_key(300))
        memory_obj = create_memory_obj(256)
        data = bytes(memory_obj.byte_array)

        # Store
        client.submit_batch_set([key], [memoryview(data)])
        _wait_for_completions(client)

        # Verify exists
        client.submit_batch_exists([key])
        completions = _wait_for_completions(client)
        assert completions[0][3] == [True]

        # Delete
        if hasattr(client, "submit_batch_delete"):
            client.submit_batch_delete([key])
            _wait_for_completions(client)

        # Verify deleted
        client.submit_batch_exists([key])
        completions = _wait_for_completions(client)
        assert completions[0][3] == [False]

    def test_failed_get_drops_key_deleted_by_another_client(
        self, hf3fs_native_client: tuple["LMCacheHf3fsClient", str, str]
    ) -> None:
        """A get that finds the key's file gone makes lookups report a miss."""
        client, mount_point, base_paths = hf3fs_native_client
        key = _object_key_to_string(create_object_key(530))
        data = bytes(create_memory_obj(512).byte_array)
        client.submit_batch_set([key], [memoryview(data)])
        assert _wait_for_completions(client)[0][1]
        peer = _make_client(Path(mount_point), base_paths, shard_dirs=False)
        try:
            peer.submit_batch_delete([key])
            assert _wait_for_completions(peer)[0][3] == [True]
        finally:
            peer.close()

        buf = bytearray(len(data))
        client.submit_batch_get([key], [memoryview(buf)])
        assert _wait_for_completions(client)[0][3] == [False]

        client.submit_batch_exists([key])
        assert _wait_for_completions(client)[0][3] == [False]

    def test_delete_drops_key_already_deleted_by_another_client(
        self, hf3fs_native_client: tuple["LMCacheHf3fsClient", str, str]
    ) -> None:
        """After delete, lookups report a miss even if the file was already gone."""
        client, mount_point, base_paths = hf3fs_native_client
        key = _object_key_to_string(create_object_key(531))
        data = bytes(create_memory_obj(512).byte_array)
        client.submit_batch_set([key], [memoryview(data)])
        assert _wait_for_completions(client)[0][1]
        peer = _make_client(Path(mount_point), base_paths, shard_dirs=False)
        try:
            peer.submit_batch_delete([key])
            assert _wait_for_completions(peer)[0][3] == [True]
        finally:
            peer.close()

        client.submit_batch_delete([key])
        assert _wait_for_completions(client)[0][3] == [True]

        client.submit_batch_exists([key])
        assert _wait_for_completions(client)[0][3] == [False]

    def test_multi_path_distribution(self):
        """Test that data is distributed across multiple base paths.

        After ``submit_batch_set`` completes, every key must exist, and the
        KV files must be spread across the configured base paths rather than
        all landing in a single directory: each directory holds a non-zero
        number of files and no directory holds the total key count.
        """
        # First Party
        from lmcache.lmcache_hf3fs import LMCacheHf3fsClient

        def _kv_file_count(path: Path) -> int:
            """Number of KV ``.data`` files directly under ``path``."""
            return sum(1 for p in path.iterdir() if p.is_file())

        # Create two subdirectories under the 3FS mount point
        mp = Path(_HF3FS_MOUNT_POINT)
        path1 = mp / f"test_multi_{uuid.uuid4().hex[:8]}_a"
        path2 = mp / f"test_multi_{uuid.uuid4().hex[:8]}_b"
        path1.mkdir(parents=True, exist_ok=True)
        path2.mkdir(parents=True, exist_ok=True)
        base_paths = [path1, path2]
        try:
            client = LMCacheHf3fsClient(
                mount_point=str(mp),
                base_paths=f"{path1},{path2}",
                num_workers=2,
                ior_entries=128,
                io_depth=0,
                numa_id=-1,
                iov_size=209715200,
                time_out=200,
                enable_key_buffer=True,
            )

            # Store keys with different hashes
            keys = [_object_key_to_string(create_object_key(i)) for i in range(10)]
            memory_objs = [create_memory_obj(256) for _ in keys]
            data_list = [bytes(obj.byte_array) for obj in memory_objs]
            client.submit_batch_set(keys, [memoryview(d) for d in data_list])
            _wait_for_completions(client)

            # (1) Verify all keys exist
            client.submit_batch_exists(keys)
            completions = _wait_for_completions(client)
            assert all(completions[0][3])

            # (2) Verify the keys are spread across both base paths: each
            # directory must hold a non-zero number of KV files and none must
            # hold the total key count (i.e. nothing is placed in only one
            # path).
            total = len(keys)
            for path in base_paths:
                count = _kv_file_count(path)
                assert count != 0, f"no KV files found in {path}"
                assert count != total, (
                    f"all {total} KV files landed in {path}; expected a spread "
                    f"across the {len(base_paths)} base paths"
                )

            client.close()
        finally:
            shutil.rmtree(path1, ignore_errors=True)
            shutil.rmtree(path2, ignore_errors=True)

    def test_persistence_across_clients(self, hf3fs_native_client):
        """Test that data persists after client close and can be read by new client."""
        client, mount_point, base_paths = hf3fs_native_client
        key = _object_key_to_string(create_object_key(400))
        memory_obj = create_memory_obj(512)
        data = bytes(memory_obj.byte_array)

        # Store with first client
        client.submit_batch_set([key], [memoryview(data)])
        _wait_for_completions(client)

        # Close first client
        client.close()

        # Create new client and read using the same mount_point and base_paths
        # First Party
        from lmcache.lmcache_hf3fs import LMCacheHf3fsClient

        new_client = LMCacheHf3fsClient(
            mount_point=mount_point,
            base_paths=base_paths,
            num_workers=2,
            ior_entries=128,
            io_depth=0,
            numa_id=-1,
            iov_size=209715200,
            time_out=200,
            enable_key_buffer=True,
        )

        # Read
        buf = bytearray(len(data))
        new_client.submit_batch_get([key], [memoryview(buf)])
        _wait_for_completions(new_client)

        assert bytes(buf) == data
        new_client.close()

    def test_exists_sees_keys_stored_by_another_client(
        self, hf3fs_native_client: tuple["LMCacheHf3fsClient", str, str]
    ) -> None:
        """Keys stored by another instance after startup are found by lookup."""
        reader, mount_point, base_paths = hf3fs_native_client
        key = _object_key_to_string(create_object_key(401))
        own_key = _object_key_to_string(create_object_key(402))
        absent_key = _object_key_to_string(create_object_key(403))
        data = bytes(create_memory_obj(512).byte_array)
        own_data = bytes(create_memory_obj(512, fill_value=2.0).byte_array)
        reader.submit_batch_set([own_key], [memoryview(own_data)])
        assert _wait_for_completions(reader)[0][1]

        # First Party
        from lmcache.lmcache_hf3fs import LMCacheHf3fsClient

        # Created after ``reader`` scanned base_paths, like a peer node.
        writer = LMCacheHf3fsClient(
            mount_point=mount_point,
            base_paths=base_paths,
            num_workers=2,
            ior_entries=128,
            io_depth=0,
            numa_id=-1,
            iov_size=209715200,
            time_out=200,
            enable_key_buffer=True,
        )
        try:
            writer.submit_batch_set([key], [memoryview(data)])
            assert _wait_for_completions(writer)[0][1]
        finally:
            writer.close()

        reader.submit_batch_exists([own_key, key, absent_key])
        assert _wait_for_completions(reader)[0][3] == [True, True, False]

        buf = bytearray(len(data))
        reader.submit_batch_get([key], [memoryview(buf)])
        assert _wait_for_completions(reader)[0][3] == [True]
        assert bytes(buf) == data

    @pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses permissions")
    def test_key_buffer_miss_check_error_is_per_key(
        self, hf3fs_native_client: tuple["LMCacheHf3fsClient", str, str]
    ) -> None:
        """A 3FS check error on a buffer miss is a miss for that key only.

        The batch still succeeds, and buffered keys are still found.
        """
        client, _, base_paths = hf3fs_native_client
        own_key = _object_key_to_string(create_object_key(520))
        absent_key = _object_key_to_string(create_object_key(521))
        data = bytes(create_memory_obj(512).byte_array)
        client.submit_batch_set([own_key], [memoryview(data)])
        assert _wait_for_completions(client)[0][1]

        base_path = Path(base_paths)
        mode = base_path.stat().st_mode
        base_path.chmod(0)
        try:
            client.submit_batch_exists([own_key, absent_key])
            completion = _wait_for_completions(client)[0]
        finally:
            base_path.chmod(mode)
        assert completion[1]
        assert completion[3] == [True, False]

    def test_key_buffer_scan_multipath_no_missing(self):
        """Regression: scan_and_build_buffer_ must scan every base_path even
        when there are more base_paths than worker threads.

        Seed one distinct `.data` file per key into each of 5 base_paths, then
        build a fresh client (2 workers < 5 paths) and require every seeded
        key to be discovered by the constructor scan.
        """
        # First Party
        from lmcache.lmcache_hf3fs import LMCacheHf3fsClient

        def _seed_file(directory: Path, key: ObjectKey) -> None:
            """Write a key's .data file directly using the shared canonical
            filename encoding. Files are written straight into each path
            (bypassing hash-based placement) so the constructor scan must
            discover them in every base_path."""
            (directory / encode_fs_filename(key)).write_bytes(b"\x00")

        mp = Path(_HF3FS_MOUNT_POINT)
        n_paths = 5
        num_workers = 2  # deliberately less than n_paths to force slice scan
        paths = [mp / f"test_scan_{uuid.uuid4().hex[:8]}_{i}" for i in range(n_paths)]
        for p in paths:
            p.mkdir(parents=True, exist_ok=True)
        base_paths = ",".join(str(p) for p in paths)

        # Put two distinct keys in every directory so a skipped path would
        # deterministically leave a seeded key undiscovered.
        keys: list[str] = []
        idx = 0
        for i, p in enumerate(paths):
            for _ in range(2):
                key = create_object_key(1000 + idx)
                _seed_file(p, key)
                keys.append(_object_key_to_string(key))
                idx += 1
        assert len(keys) == 2 * n_paths
        for p in paths:
            assert any(p.iterdir()), f"seed left {p} empty"

        scanner = LMCacheHf3fsClient(
            mount_point=str(mp),
            base_paths=base_paths,
            num_workers=num_workers,
            ior_entries=128,
            io_depth=0,
            numa_id=-1,
            iov_size=209715200,
            time_out=200,
            enable_key_buffer=True,
        )
        try:
            scanner.submit_batch_exists(keys)
            completions = _wait_for_completions(scanner)
            assert all(completions[0][3]), (
                "some preloaded keys were not discovered -> a base_path was skipped"
            )
        finally:
            scanner.close()
            for p in paths:
                shutil.rmtree(p, ignore_errors=True)


@requires_hf3fs_cluster
class TestHf3fsShardDirs:
    """Two-level chunk-hash directory sharding on a real 3FS mount."""

    def test_store_lands_in_shard_dirs_and_round_trips(
        self, hf3fs_test_base_path: Path
    ) -> None:
        """Stored files live under <base>/ab/cd/ and read back intact."""
        base = hf3fs_test_base_path
        object_keys = [create_object_key(0x1000 + i * 0x0101_0101) for i in range(8)]
        keys = [_object_key_to_string(k) for k in object_keys]
        payloads = [bytes([i + 1]) * 4096 for i in range(len(keys))]
        client = _make_client(base.parent, str(base), shard_dirs=True)
        try:
            client.submit_batch_set(keys, [memoryview(p) for p in payloads])
            assert _wait_for_completions(client)[0][1]

            for object_key in object_keys:
                assert _sharded_path(base, object_key).is_file()
            assert not any(p.is_file() for p in base.iterdir())

            buffers = [bytearray(len(p)) for p in payloads]
            client.submit_batch_get(keys, [memoryview(b) for b in buffers])
            assert all(_wait_for_completions(client)[0][3])
            assert [bytes(b) for b in buffers] == payloads

            client.submit_batch_delete(keys)
            _wait_for_completions(client)
            client.submit_batch_exists(keys)
            assert not any(_wait_for_completions(client)[0][3])
        finally:
            client.close()

    def test_concurrent_stores_create_shared_shard_dir(
        self, hf3fs_test_base_path: Path
    ) -> None:
        """Keys sharing a missing shard dir are all stored by parallel workers."""
        base = hf3fs_test_base_path
        # Same first two chunk-hash bytes, so every key needs the same new
        # directory at the same time.
        object_keys = [create_object_key(0xABCD_0000 + i) for i in range(32)]
        keys = [_object_key_to_string(k) for k in object_keys]
        payload = b"\x5a" * 4096
        client = _make_client(base.parent, str(base), shard_dirs=True)
        try:
            client.submit_batch_set(keys, [memoryview(payload)] * len(keys))
            assert _wait_for_completions(client)[0][1]
            shard = base / "ab" / "cd"
            assert sorted(p.name for p in shard.iterdir()) == sorted(
                encode_fs_filename(k) for k in object_keys
            )
        finally:
            client.close()

    def test_key_buffer_scan_finds_sharded_files(
        self, hf3fs_test_base_path: Path
    ) -> None:
        """A new client rebuilds its key buffer from the sharded layout."""
        base = hf3fs_test_base_path
        keys = [
            _object_key_to_string(create_object_key(0x0100_0000 * i + 7))
            for i in range(16)
        ]
        payload = b"\x01" * 1024
        writer = _make_client(base.parent, str(base), shard_dirs=True)
        try:
            writer.submit_batch_set(keys, [memoryview(payload)] * len(keys))
            assert _wait_for_completions(writer)[0][1]
        finally:
            writer.close()

        scanner = _make_client(base.parent, str(base), shard_dirs=True)
        flat_reader = _make_client(base.parent, str(base), shard_dirs=False)
        try:
            scanner.submit_batch_exists(keys)
            assert all(_wait_for_completions(scanner)[0][3])
            # The flat layout does not see sharded files.
            flat_reader.submit_batch_exists(keys)
            assert not any(_wait_for_completions(flat_reader)[0][3])
        finally:
            scanner.close()
            flat_reader.close()

    def test_multi_base_path_with_shard_dirs(self) -> None:
        """Sharding applies inside each base path selected for a key."""
        mp = Path(_HF3FS_MOUNT_POINT)
        paths = [mp / f"test_shard_{uuid.uuid4().hex[:8]}_{i}" for i in range(2)]
        for p in paths:
            p.mkdir(parents=True, exist_ok=True)
        object_keys = [create_object_key(0x0101_0000 * i + i) for i in range(16)]
        keys = [_object_key_to_string(k) for k in object_keys]
        payload = b"\x02" * 1024
        client = _make_client(mp, ",".join(str(p) for p in paths), shard_dirs=True)
        try:
            client.submit_batch_set(keys, [memoryview(payload)] * len(keys))
            assert _wait_for_completions(client)[0][1]
            placements = [
                [p for p in paths if _sharded_path(p, k).is_file()] for k in object_keys
            ]
            assert all(len(found) == 1 for found in placements)
            used = {found[0] for found in placements}
            assert used == set(paths)
        finally:
            client.close()
            for p in paths:
                shutil.rmtree(p, ignore_errors=True)


@requires_hf3fs_cluster
class TestHf3fsL2AdapterIntegration:
    """Test Hf3fs L2 adapter end-to-end operations with 3FS cluster.

    These tests require:
    1. The C++ Hf3fs extension (lmcache_hf3fs) to be built
    2. A running 3FS cluster (HF3FS_MOUNT_POINT + 3fs-virt subdirectory)
    """

    def test_store_and_lookup(self, hf3fs_l2_adapter):
        """Test store and lookup operations."""
        keys = [create_object_key(1), create_object_key(2)]
        memory_objs = [create_memory_obj(1024) for _ in keys]

        task_id = hf3fs_l2_adapter.submit_store_task(keys, memory_objs)
        # Wait for the background demux thread to process completions
        completed = _wait_for_store(hf3fs_l2_adapter)
        assert task_id in completed

        # Lookup - submit and wait for eventfd signal
        lookup_task_id = hf3fs_l2_adapter.submit_lookup_and_lock_task(
            keys, {0: _EMPTY_LAYOUT}
        )
        _wait_for_lookup(hf3fs_l2_adapter)
        result = hf3fs_l2_adapter.query_lookup_and_lock_result(lookup_task_id)
        assert result is not None

    def test_load_data(self, hf3fs_l2_adapter):
        """Test load operation."""
        key = create_object_key(10)
        memory_obj = create_memory_obj(1024)

        # First store some data
        _ = hf3fs_l2_adapter.submit_store_task([key], [memory_obj])
        _wait_for_store(hf3fs_l2_adapter)

        # Create a buffer for loading
        data_size = 1024
        load_memory_obj = create_memory_obj(data_size)
        load_task_id = hf3fs_l2_adapter.submit_load_task([key], [load_memory_obj])
        _wait_for_load(hf3fs_l2_adapter)
        result = hf3fs_l2_adapter.query_load_result(load_task_id)
        assert result is not None

    def test_delete_keys(self, hf3fs_l2_adapter):
        """Test batch delete operation."""
        keys = [create_object_key(20), create_object_key(21)]

        # Delete should not raise even if keys don't exist
        hf3fs_l2_adapter.delete(keys)

    def test_end_to_end_workflow(self, hf3fs_l2_adapter):
        """Test full store -> lookup -> load -> unlock workflow."""
        key = create_object_key(30)
        memory_obj = create_memory_obj(1024)

        # Store
        store_task_id = hf3fs_l2_adapter.submit_store_task([key], [memory_obj])
        completed = _wait_for_store(hf3fs_l2_adapter)
        assert store_task_id in completed

        # Lookup
        lookup_task_id = hf3fs_l2_adapter.submit_lookup_and_lock_task(
            [key], {0: _EMPTY_LAYOUT}
        )
        _wait_for_lookup(hf3fs_l2_adapter)
        result = hf3fs_l2_adapter.query_lookup_and_lock_result(lookup_task_id)
        assert result is not None

        # Unlock
        hf3fs_l2_adapter.submit_unlock([key])

    def test_multi_object_batch(self, hf3fs_l2_adapter):
        """Test multi-object batch operations."""
        keys = [create_object_key(i) for i in range(5)]
        memory_objs = [create_memory_obj(1024) for _ in keys]

        # Batch store
        store_task_id = hf3fs_l2_adapter.submit_store_task(keys, memory_objs)
        completed = _wait_for_store(hf3fs_l2_adapter)
        assert store_task_id in completed

        # Batch lookup
        lookup_task_id = hf3fs_l2_adapter.submit_lookup_and_lock_task(
            keys, {0: _EMPTY_LAYOUT}
        )
        _wait_for_lookup(hf3fs_l2_adapter)
        result = hf3fs_l2_adapter.query_lookup_and_lock_result(lookup_task_id)
        assert result is not None

        # Batch delete
        hf3fs_l2_adapter.delete(keys)


# =============================================================================
# Watermark Eviction Tests (require C++ extension + 3FS cluster)
# =============================================================================

_GIB = 1024**3
_OBJ_BYTES = 4096  # create_memory_obj(1024) -> 1024 float32 values


@requires_hf3fs_cluster
class TestHf3fsEviction:
    """Watermark eviction via declared capacity.

    Covers the contract added by ``max_capacity_gb``: usage accounting
    against the declared capacity, delete-driven usage decay, and the
    ``L2EvictionController`` triggering LRU eviction above the watermark.
    """

    @pytest.fixture
    def make_capacity_adapter(self):
        """Factory fixture: wrap a client in a capacity-declaring adapter.

        Always wraps the client in the ``Hf3fsNativeL2Adapter`` subclass
        (a strict superset of the base ``NativeConnectorL2Adapter``). When
        the client was created with ``collect_file_sizes=True`` the startup
        scan hydrates usage from pre-existing files; otherwise the scan is
        empty and the hydration path is a no-op. ``capacity_bytes`` must be
        a power of two so the GiB round-trip (float division then int
        multiplication) is exact.

        Every adapter built here is closed on teardown (``close`` also
        closes its underlying client, whose ``close`` is idempotent).
        """
        adapters: list[Any] = []
        # First Party
        from lmcache.v1.distributed.l2_adapters.hf3fs_l2_adapter import (
            Hf3fsNativeL2Adapter,
        )

        def _build(client, capacity_bytes: int):
            adapter = Hf3fsNativeL2Adapter(
                client,
                type_name="Hf3fsL2Adapter",
                max_capacity_gb=capacity_bytes / _GIB,
            )
            adapters.append(adapter)
            return adapter

        yield _build
        for adapter in adapters:
            adapter.close()

    @pytest.fixture
    def make_collecting_client(self, hf3fs_test_mount_point, hf3fs_test_base_path):
        """Factory fixture: build a fresh client whose scan records file sizes.

        Returns ``_build(mount_point, base_path)`` rather than the client
        directly so a test can seed ``.data`` files on disk *before* the
        client is constructed — its startup scan must observe them. Uses
        ``enable_key_buffer=False`` to prove the scan runs for eviction
        accounting even when key buffering is disabled.

        Built clients and their ``test_dir`` are closed/removed on teardown.
        """
        clients: list[Any] = []
        # First Party
        from lmcache.lmcache_hf3fs import LMCacheHf3fsClient

        def _build(mount_point, base_path):
            client = LMCacheHf3fsClient(
                mount_point=str(mount_point),
                base_paths=str(base_path),
                num_workers=2,
                ior_entries=128,
                io_depth=0,
                numa_id=-1,
                iov_size=209715200,
                time_out=200,
                enable_key_buffer=False,
                collect_file_sizes=True,
            )
            clients.append(client)
            return client

        yield _build
        for client in clients:
            client.close()
        if _has_3fs_cluster():
            shutil.rmtree(hf3fs_test_base_path, ignore_errors=True)

    @pytest.fixture
    def make_eviction_state(self):
        """Factory fixture: build a controller + per-adapter state.

        The controller is never started: tests drive one synchronous
        eviction pass via ``_check_and_evict`` (the production loop calls
        it from a 1s-periodic thread, which would add timing flakiness).
        """
        # First Party
        from lmcache.v1.distributed.config import EvictionConfig
        from lmcache.v1.distributed.storage_controllers.eviction_controller import (
            L2AdapterEvictionState,
            L2EvictionController,
        )

        def _build(adapter):
            state = L2AdapterEvictionState(
                adapter_id=0,
                adapter=adapter,
                eviction_config=EvictionConfig(
                    eviction_policy="LRU",
                    # 8 objs x 4 KiB = 32 KiB; against 1 MiB capacity that is
                    # 0.03125, which must exceed the watermark to trigger.
                    trigger_watermark=0.01,
                    eviction_ratio=0.5,
                ),
            )
            controller = L2EvictionController([state])
            return state, controller

        return _build

    def _store_one_by_one(self, adapter, keys):
        """Store each key in its own batch so LRU order == store order."""
        for key in keys:
            adapter.submit_store_task([key], [create_memory_obj(1024)])
            _wait_for_store(adapter)

    def _assert_exists_map(self, adapter, keys, expected: list[bool]):
        """Assert each key's existence against the expected lookup bitmap.

        Runs a single lookup-and-lock over ``keys`` and verifies bit ``i``
        equals ``expected[i]``, then unlocks only the keys that were found
        (lookup_and_lock locks its hits).
        """
        lookup_task_id = adapter.submit_lookup_and_lock_task(keys, {0: _EMPTY_LAYOUT})
        _wait_for_lookup(adapter)
        bitmap = adapter.query_lookup_and_lock_result(lookup_task_id)
        assert bitmap is not None
        assert len(expected) == len(keys)
        present = [key for i, key in enumerate(keys) if bitmap.test(i)]
        if present:
            adapter.submit_unlock(present)
        for i in range(len(keys)):
            assert bitmap.test(i) == expected[i]

    def _assert_exists(self, adapter, keys, expected: bool):
        """Assert every key exists (or is absent) on the backend.

        Lookup does not fire the LRU touch notification (only load does),
        so existence checks cannot disturb the policy ordering under test.
        """
        self._assert_exists_map(adapter, keys, [expected] * len(keys))

    def _wait_for_touch(self, state, protected_key, timeout: float = 10.0):
        """Wait until a load-access notification has reached the eviction policy.

        Polls the policy's non-mutating victim pre-selection: after a load
        touches ``protected_key`` it must no longer be the global LRU victim.
        Deterministic — no arbitrary sleep.
        """
        start = os.times().elapsed if hasattr(os, "times") else 0
        while True:
            elapsed = os.times().elapsed if hasattr(os, "times") else 0
            if elapsed - start > timeout:
                raise TimeoutError(
                    f"Timed out waiting for access notification on {protected_key}"
                )
            victims = state.eviction_policy.get_eviction_candidates(1)
            if victims and victims[0] != protected_key:
                return
            time.sleep(0.1)

    def _count_exists(self, adapter, keys) -> int:
        """Return how many of ``keys`` exist on the backend.

        Used when the exact surviving subset is scan-order (LRU) dependent,
        so only the count is a stable assertion. Unlocks every key that was
        found and locked by the lookup.
        """
        lookup_task_id = adapter.submit_lookup_and_lock_task(keys, {0: _EMPTY_LAYOUT})
        _wait_for_lookup(adapter)
        bitmap = adapter.query_lookup_and_lock_result(lookup_task_id)
        assert bitmap is not None
        present = [key for i, key in enumerate(keys) if bitmap.test(i)]
        if present:
            adapter.submit_unlock(present)
        return len(present)

    def test_store_usage_and_delete_reach_zero(
        self, hf3fs_native_client, make_capacity_adapter
    ):
        """Storing drives usage up against capacity; delete returns it to zero."""
        capacity_bytes = 1024 * 1024  # 1 MiB
        adapter = make_capacity_adapter(hf3fs_native_client[0], capacity_bytes)
        assert adapter.supports_global_eviction

        keys = [create_object_key(5000 + i) for i in range(4)]
        self._store_one_by_one(adapter, keys)

        usage = adapter.get_usage()
        expected_used = 4 * _OBJ_BYTES
        assert usage.total_capacity_bytes == capacity_bytes
        assert usage.total_bytes_used == expected_used
        assert abs(usage.usage_fraction - expected_used / capacity_bytes) < 1e-6
        self._assert_exists(adapter, keys, True)

        adapter.delete(keys)

        usage = adapter.get_usage()
        assert usage.total_bytes_used == 0
        assert usage.usage_fraction == 0.0
        self._assert_exists(adapter, keys, False)

    def test_watermark_eviction_via_controller(
        self, hf3fs_native_client, make_capacity_adapter, make_eviction_state
    ):
        """Above the watermark, the controller evicts the oldest half."""
        adapter = make_capacity_adapter(hf3fs_native_client[0], 1024 * 1024)
        state, controller = make_eviction_state(adapter)

        keys = [create_object_key(5200 + i) for i in range(8)]
        self._store_one_by_one(adapter, keys)
        assert adapter.get_usage().usage_fraction > 0.01

        controller._check_and_evict(state)

        # LRU order == store order: the oldest half is evicted, the
        # newest half survives both on the backend and in accounting.
        self._assert_exists_map(adapter, keys, [False] * 4 + [True] * 4)
        assert adapter.get_usage().total_bytes_used == 4 * _OBJ_BYTES

    def test_load_touch_protects_key_from_eviction(
        self, hf3fs_native_client, make_capacity_adapter, make_eviction_state
    ):
        """A loaded (touched) key moves to MRU and survives eviction."""
        adapter = make_capacity_adapter(hf3fs_native_client[0], 1024 * 1024)
        state, controller = make_eviction_state(adapter)

        keys = [create_object_key(5300 + i) for i in range(8)]
        self._store_one_by_one(adapter, keys)

        # Touch the oldest key via a load; the demux thread fires
        # _notify_keys_accessed on load completion, moving the key to the
        # MRU end of the LRU order.
        load_obj = create_memory_obj(1024)
        load_task_id = adapter.submit_load_task([keys[0]], [load_obj])
        _wait_for_load(adapter)
        assert adapter.query_load_result(load_task_id) is not None
        # Wait until the access notification has actually reached the
        # policy (the demux fires it just after recording the load), so
        # eviction runs against the updated LRU order.
        self._wait_for_touch(state, keys[0])

        controller._check_and_evict(state)

        # The touched key survives; the next-oldest four are evicted.
        self._assert_exists_map(adapter, keys, [True] + [False] * 4 + [True] * 3)

    # ------------------------------------------------------------------
    # Startup hydration of pre-existing files
    # ------------------------------------------------------------------

    def _seed_data_files(self, directory: Path, keys: list[ObjectKey], size: int):
        """Write ``.data`` files as if another instance had stored them."""
        for key in keys:
            (directory / encode_fs_filename(key)).write_bytes(b"\x00" * size)

    def test_hydrated_usage_and_delete_debits_real_size(
        self,
        hf3fs_test_mount_point,
        hf3fs_test_base_path,
        make_collecting_client,
        make_capacity_adapter,
    ):
        """Pre-existing files seed usage; delete() debits the real on-disk size."""
        test_dir = hf3fs_test_base_path
        small_key = create_object_key(6000)
        big_key = create_object_key(6001)
        self._seed_data_files(test_dir, [small_key], 4096)
        self._seed_data_files(test_dir, [big_key], 8192)

        client = make_collecting_client(hf3fs_test_mount_point, test_dir)
        adapter = make_capacity_adapter(client, 4 * 1024 * 1024)

        assert adapter.supports_global_eviction
        usage = adapter.get_usage()
        assert usage.total_capacity_bytes == 4 * 1024 * 1024
        assert usage.total_bytes_used == 4096 + 8192

        adapter.delete([big_key])

        usage = adapter.get_usage()
        assert usage.total_bytes_used == 4096
        self._assert_exists(adapter, [big_key], False)
        self._assert_exists(adapter, [small_key], True)

    def test_watermark_eviction_of_preexisting_keys(
        self,
        hf3fs_test_mount_point,
        hf3fs_test_base_path,
        make_collecting_client,
        make_capacity_adapter,
        make_eviction_state,
    ):
        """Pre-existing files participate in watermark eviction."""
        test_dir = hf3fs_test_base_path
        keys = [create_object_key(6100 + i) for i in range(8)]
        self._seed_data_files(test_dir, keys, _OBJ_BYTES)

        client = make_collecting_client(hf3fs_test_mount_point, test_dir)
        adapter = make_capacity_adapter(client, 1024 * 1024)

        # 8 x 4 KiB = 32 KiB against 1 MiB exceeds the 0.01 watermark.
        state, controller = make_eviction_state(adapter)
        assert adapter.get_usage().usage_fraction > 0.01

        controller._check_and_evict(state)

        # Half of the pre-existing keys are evicted from both accounting
        # and the backend. Which half is evicted is scan-order (LRU)
        # dependent, so only the surviving count is asserted.
        assert adapter.get_usage().total_bytes_used == 4 * _OBJ_BYTES
        assert self._count_exists(adapter, keys) == 4

    def test_hydrated_tagged_keys_are_charged_and_reclaimable(
        self,
        hf3fs_test_mount_point,
        hf3fs_test_base_path,
        make_collecting_client,
        make_capacity_adapter,
        make_eviction_state,
    ):
        """Tagged keys are charged at startup and really reclaimable.

        A request carrying an ``lmcache.tag.*`` config stores under a storage
        name with a sixth, identity-tags field. Such a file must (a) be
        charged during the startup scan like any other, and (b) be deletable
        under the key the scan recovered for it. An implementation that keeps
        the file but strips the tags field when rebuilding the key looks
        harmless and is not: the delete is then aimed at a different path, so
        eviction reports success while the volume keeps growing.

        Only tagged keys are seeded, so whichever victims LRU picks are
        tagged victims, and the surviving count pins "the file left 3FS"
        rather than "the policy forgot about it".
        """
        test_dir = hf3fs_test_base_path
        keys = [create_tagged_object_key(6200 + i, f"adapter-{i}") for i in range(4)]
        self._seed_data_files(test_dir, keys, _OBJ_BYTES)

        client = make_collecting_client(hf3fs_test_mount_point, test_dir)
        adapter = make_capacity_adapter(client, 1024 * 1024)

        # (a) every tagged file counts: 4 x 4 KiB, not the zero such a
        # volume used to report.
        assert adapter.get_usage().total_bytes_used == 4 * _OBJ_BYTES

        # (b) they also take part in eviction and leave the backend.
        state, controller = make_eviction_state(adapter)
        assert adapter.get_usage().usage_fraction > 0.01
        controller._check_and_evict(state)

        used_after = adapter.get_usage().total_bytes_used
        surviving = self._count_exists(adapter, keys)
        assert 0 < used_after < 4 * _OBJ_BYTES, "eviction did not reclaim"
        assert surviving < len(keys), "tagged file survived the delete"
        # Accounting and the volume must still agree.
        assert used_after == surviving * _OBJ_BYTES
