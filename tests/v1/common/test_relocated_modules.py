# SPDX-License-Identifier: Apache-2.0

# Third Party
import torch

# First Party
from lmcache.v1.common.cache_utils import TTLListCache
from lmcache.v1.common.protocol import DTYPE_TO_INT, INT_TO_DTYPE
from lmcache.v1.common.system_detection import NUMAMapping


def test_ttl_list_cache_reuses_values_until_forced_to_refresh() -> None:
    """A zero TTL override refreshes an otherwise valid cache entry."""
    values = iter(([1], [2]))
    cache = TTLListCache[int](timeout_seconds=float("inf"))

    assert cache.get_cached(lambda: next(values)) == [1]
    assert cache.get_cached(lambda: next(values)) == [1]
    assert cache.get_cached(lambda: next(values), timeout_override=0) == [2]


def test_dtype_wire_ids_are_stable() -> None:
    """Existing encoders and stored headers use these dtype IDs."""
    assert DTYPE_TO_INT[None] == 0
    assert DTYPE_TO_INT[torch.float16] == 2
    assert DTYPE_TO_INT[torch.bfloat16] == 3
    assert INT_TO_DTYPE[0] is None
    assert INT_TO_DTYPE[2] == torch.float16
    assert INT_TO_DTYPE[3] == torch.bfloat16


def test_numa_mapping_accepts_devices_sharing_a_node() -> None:
    """Distinct GPU indices can refer to the same NUMA node."""
    mapping = NUMAMapping(gpu_to_numa_mapping={0: 2, 1: 2, 4: 0})

    assert mapping.gpu_to_numa_mapping == {0: 2, 1: 2, 4: 0}
