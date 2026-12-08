# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace

# Third Party
import pytest
import torch

# First Party
from lmcache.integration.vllm.utils import measured_kv_capacity_bytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA storages")
@pytest.mark.parametrize("schema", ["layers", "shared_by"])
def test_deduplicates_kv_backing_and_rejects_partial_inventory(schema: str) -> None:
    buf = torch.empty(1024, dtype=torch.uint8, device="cuda")
    descriptors = [SimpleNamespace(size=1024, **{schema: ["k", "v"]})]
    config = SimpleNamespace(kv_cache_tensors=descriptors)
    caches = {"k": buf[:512], "v": buf[512:]}
    assert measured_kv_capacity_bytes(config, caches) == 1024
    assert measured_kv_capacity_bytes(config, {"k": buf}) is None
    descriptors[0].size *= 2
    assert measured_kv_capacity_bytes(config, caches) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA storages")
def test_multiple_allocations_only_with_dedicated_legacy_plan() -> None:
    tensors = {k: torch.empty(32, device="cuda") for k in ("a", "b")}
    for field, expected in (("shared_by", 256), ("layers", None)):
        plan = [SimpleNamespace(size=128, **{field: [k]}) for k in tensors]
        config = SimpleNamespace(kv_cache_tensors=plan)
        assert measured_kv_capacity_bytes(config, tensors) == expected


def test_unsupported_or_host_backing() -> None:
    caches = {"k": torch.empty(8)}
    desc = SimpleNamespace(size=32, layers=["k"])
    assert measured_kv_capacity_bytes(None, caches) is None
    assert (
        measured_kv_capacity_bytes(SimpleNamespace(kv_cache_tensors=[desc]), caches)
        is None
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA storages")
def test_storage_introspection_unavailable() -> None:
    class OpaqueTensor(torch.Tensor):
        def untyped_storage(self) -> torch.UntypedStorage:
            raise NotImplementedError("opaque storage")

    buf = torch.empty(32, device="cuda")
    desc = SimpleNamespace(size=128, layers=["k"])
    config = SimpleNamespace(kv_cache_tensors=[desc])
    assert (
        measured_kv_capacity_bytes(config, {"k": buf.as_subclass(OpaqueTensor)}) is None
    )
    del desc.size
    assert measured_kv_capacity_bytes(config, {"k": buf}) is None
