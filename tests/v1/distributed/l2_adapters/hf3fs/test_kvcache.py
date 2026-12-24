# SPDX-License-Identifier: Apache-2.0
"""Exercise vnext tables without importing the optional FUSE SDK."""

# Standard
import os

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.distributed.l2_adapters.factory import create_l2_adapter_from_registry
from lmcache.v1.distributed.l2_adapters.native_plugin_l2_adapter import (
    NativePluginL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj
from tests.v1.distributed.l2_adapters.native_connector.test_native_connector_l2_adapter import (  # noqa: E501
    create_memory_obj,
    create_object_key,
    wait_for_event_fd,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("LMCACHE_TEST_HF3FS_KVCACHE") != "1",
    reason="requires the vnext in-memory SDK test plugin",
)


@pytest.fixture
def config() -> NativePluginL2AdapterConfig:
    """Use small slots to exercise splitting without requiring a cluster."""
    return NativePluginL2AdapterConfig(
        module_path="_hf3fs_kvcache_test",
        class_name="_Client",
        adapter_params={"table": "test", "slot_bytes": 4096, "batch_size": 2},
    )


def test_kvcache_client_lifetime(config: NativePluginL2AdapterConfig) -> None:
    """A failed or closed plugin releases ownership, a live one does not."""
    config.adapter_params["batch_size"] = 0
    with pytest.raises(ValueError, match="batch_size"):
        create_l2_adapter_from_registry(config)
    config.adapter_params["batch_size"] = 2
    first = create_l2_adapter_from_registry(config)
    try:
        with pytest.raises(RuntimeError, match="already active"):
            second = create_l2_adapter_from_registry(config)
            second.close()
        key = create_object_key(1)
        value = create_memory_obj()
        store = first.submit_store_task([key], [value])
        assert wait_for_event_fd(first.get_store_event_fd())
        assert first.pop_completed_store_tasks()[store].is_successful()
    finally:
        first.close()
    create_l2_adapter_from_registry(config).close()


def test_kvcache_table_batches(config: NativePluginL2AdapterConfig) -> None:
    """Check native-plugin tiling, key isolation, exact reads and eviction."""
    adapter = create_l2_adapter_from_registry(config)
    keys = [create_object_key(7, model) for model in ("a", "b", "c", "d", "e")]
    values: list[MemoryObj] = [create_memory_obj(1024, i + 1) for i in range(len(keys))]
    try:
        store = adapter.submit_store_task(keys, values)
        assert wait_for_event_fd(adapter.get_store_event_fd())
        result = adapter.pop_completed_store_tasks()[store]
        assert result.bytes_transferred() == len(keys) * 4096
        adapter.delete([keys[1], create_object_key(99)])
        layout = MemoryLayoutDesc(shapes=[], dtypes=[])
        lookup = adapter.submit_lookup_and_lock_task(keys, {0: layout})
        assert wait_for_event_fd(adapter.get_lookup_and_lock_event_fd())
        found = adapter.query_lookup_and_lock_result(lookup)
        assert found is not None
        assert [found.test(i) for i in range(5)] == [True, False, True, True, True]

        # A truncated destination must not be exposed as a successful load.
        dest: list[MemoryObj] = [
            create_memory_obj(n, 0) for n in (1024, 1024, 512, 1024, 1024)
        ]
        load = adapter.submit_load_task(keys, dest)
        assert wait_for_event_fd(adapter.get_load_event_fd())
        loaded = adapter.query_load_result(load)
        assert loaded is not None
        assert [loaded.test(i) for i in range(5)] == [True, False, False, True, True]
        for i in (0, 3, 4):
            assert dest[i].byte_array == values[i].byte_array
        assert bytes(dest[2].byte_array) == bytes(512 * 4)
        adapter.submit_unlock([keys[i] for i in (0, 2, 3, 4)])

        oversized = create_memory_obj(1025)
        store = adapter.submit_store_task([create_object_key(99)], [oversized])
        assert wait_for_event_fd(adapter.get_store_event_fd())
        assert not adapter.pop_completed_store_tasks()[store].is_successful()
    finally:
        adapter.close()
