# SPDX-License-Identifier: Apache-2.0
"""Regression tests for GPU transfer layout registration lifetime."""

# Standard
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch
import sys
import types

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.group_view import (
    CacheCategory,
    PartContentDesc,
    StateComponentDesc,
)
from lmcache.v1.platform.base.object_group_transfer import ObjectGroupTransfer

_RECURRENT_CONTENT = PartContentDesc(
    CacheCategory.RECURRENT, (StateComponentDesc(0, 16, "float32", (4,)),), 64
)


class _FakeKVLayerGroupsManager:
    """Minimal manager stub: one object group of one recurrent kernel group."""

    num_object_groups: int = 1

    def get_attn_desc(self) -> Any:
        """One full-attention object group."""
        # First Party
        from lmcache.v1.common.attn_window import AttnWindowDesc

        return AttnWindowDesc(num_chunks_in_sw=[-1])

    @property
    def object_groups(self) -> list[Any]:
        """The single object group, holding kernel group 0."""
        return [SimpleNamespace(kernel_group_indices=[0])]

    @property
    def kernel_groups(self) -> list[Any]:
        """Kernel group 0, describing its content."""
        return [SimpleNamespace(content_desc=lambda: _RECURRENT_CONTENT)]


class _FakeGPUContext:
    """Small stand-in for GPUCacheContext used by registration tests."""

    device: torch.device = torch.device("cpu")
    num_layers: int = 2
    kv_layer_groups_manager: _FakeKVLayerGroupsManager = _FakeKVLayerGroupsManager()

    def close(self) -> None:
        """No-op teardown (real GPUCacheContext.close deregisters its GDS buffer)."""


class _FakeDeviceHostFuncDispatcher:
    """No-op dispatcher to avoid starting native completion threads."""

    def register(self, kind: str, handler: object, payload_type: object) -> None:
        """Record no native callback registration."""

    def start(self) -> None:
        """Start no background thread."""

    def stop(self) -> None:
        """Stop no background thread."""


@pytest.fixture
def stub_lmcache_native() -> Any:
    """Stub native modules so MP server imports work in source-only test runs."""
    module = types.ModuleType("lmcache.lmcache_native")
    module_any = cast(Any, module)
    module_any.PageBufferShapeDesc = type("PageBufferShapeDesc", (), {})
    module_any.KernelGroupSpec = type(
        "KernelGroupSpec",
        (),
        {"__init__": lambda self, *args, **kwargs: None},
    )
    module_any.TTLLock = type("TTLLock", (), {})
    module_any.Bitmap = type("Bitmap", (), {})
    module_any.PeriodicEventNotifier = type("PeriodicEventNotifier", (), {})
    with patch.dict(
        sys.modules,
        {
            "lmcache.lmcache_native": module,
            "cupy": MagicMock(),
        },
    ):
        yield


def test_lmcache_registration_uses_effective_chunk_size_until_last_instance(
    monkeypatch: pytest.MonkeyPatch,
    stub_lmcache_native: Any,
) -> None:
    """Ranks share one effective size, which rejects conflicting re-registration."""
    # First Party
    from lmcache.v1.common.custom_types import EngineType
    from lmcache.v1.common.group_view import EngineGroupInfo
    from lmcache.v1.distributed.api import MemoryLayoutDesc
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry
    from lmcache.v1.multiprocess.modules import (
        lmcache_driven_transfer as lmcache_driven_transfer_mod,
    )

    layout_desc = MemoryLayoutDesc(
        shapes=[torch.Size([2, 16, 32])],
        dtypes=[torch.float32],
    )
    ctx = MagicMock()
    ctx.default_chunk_size = 256
    ctx.hash_algorithm_name = "blake3"
    ctx.layout_desc_registry = LayoutDescRegistry()

    def fake_create_cache_context(
        kv_caches: object,
        lmcache_tokens_per_chunk: int,
        layout_hints: object = None,
        engine_group_infos: object = (),
        engine_type: object = None,
        separate_object_groups: bool = False,
        full_sw_kv: bool = False,
        *,
        object_group_transfer: ObjectGroupTransfer | None = None,
        buffer_registration: object = None,
    ) -> _FakeGPUContext:
        """Return a fake cache context without touching CUDA or wrappers."""
        return _FakeGPUContext()

    def fake_layout_desc(
        gpu_context: _FakeGPUContext,
        num_tokens: int,
        object_group_id: int = 0,
    ) -> MemoryLayoutDesc:
        """Return the shared layout descriptor used by both registrations."""
        return layout_desc

    monkeypatch.setattr(
        lmcache_driven_transfer_mod,
        "DeviceHostFuncDispatcher",
        _FakeDeviceHostFuncDispatcher,
    )
    monkeypatch.setattr(
        lmcache_driven_transfer_mod,
        "create_cache_context",
        fake_create_cache_context,
    )
    # The fake context stages nothing, so it needs no DMA contexts.
    monkeypatch.setattr(
        lmcache_driven_transfer_mod, "build_dma_contexts", lambda *args: None
    )
    monkeypatch.setattr(
        lmcache_driven_transfer_mod,
        "get_layout_desc",
        fake_layout_desc,
    )
    monkeypatch.setattr(
        lmcache_driven_transfer_mod,
        "get_unfull_chunk_layout_desc",
        lambda gpu_context, object_group_id: layout_desc,
    )
    monkeypatch.setattr(
        lmcache_driven_transfer_mod.torch_dev,
        "empty_cache",
        lambda: None,
        raising=False,
    )

    module = lmcache_driven_transfer_mod.LMCacheDrivenTransferModule(ctx)
    module.register_kv_cache(
        1,
        [],
        "shared-model",
        1,
        EngineType.VLLM,
        {},
        [],
        event_profile=None,
        chunk_size=512,
    )
    module.register_kv_cache(
        2,
        [],
        "shared-model",
        1,
        EngineType.VLLM,
        {},
        [],
        event_profile=None,
        chunk_size=512,
    )
    entry = module.get_and_touch_context_entry(1)
    assert entry is not None and entry.chunk_size == 512
    assert ctx.layout_desc_registry.get_chunk_size("shared-model", 1) == 512
    assert ctx.layout_desc_registry.find("shared-model", 1) is layout_desc
    assert (
        ctx.layout_desc_registry.find_part_content("shared-model", 0, 0)
        == _RECURRENT_CONTENT
    )

    with pytest.raises(ValueError, match="already registered"):
        module.register_kv_cache(
            1,
            [],
            "shared-model",
            1,
            EngineType.VLLM,
            {},
            [],
            event_profile=None,
            chunk_size=768,
        )

    with pytest.raises(ValueError, match="Invalid shard geometry"):
        module.register_kv_cache(
            3,
            [],
            "shared-model",
            1,
            EngineType.VLLM,
            {},
            [EngineGroupInfo(engine_group_id=0, tp_replicas=2)],
            event_profile=None,
            chunk_size=512,
        )
    assert module.get_and_touch_context_entry(3) is None

    module.unregister_kv_cache(1)

    assert ctx.layout_desc_registry.find("shared-model", 1) is layout_desc

    module.unregister_kv_cache(2)
    assert ctx.layout_desc_registry.find("shared-model", 1) is None
    assert ctx.layout_desc_registry.find_part_content("shared-model", 0, 0) is None


def _layout() -> Any:
    """A minimal layout descriptor for registry tests."""
    # First Party
    from lmcache.v1.distributed.api import MemoryLayoutDesc

    return MemoryLayoutDesc(shapes=[torch.Size([2, 4])], dtypes=[torch.float16])


def test_registry_attn_desc_roundtrip() -> None:
    """register stores the attention-window descriptor; find_attn_desc reads it."""
    # First Party
    from lmcache.v1.common.attn_window import AttnWindowDesc
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

    registry = LayoutDescRegistry()
    registry.register(
        "m",
        2,
        _layout(),
        chunk_size=256,
        hash_algorithm="blake3",
        attn_desc=AttnWindowDesc(num_chunks_in_sw=[-1, 2]),
    )

    desc = registry.find_attn_desc("m", 2)
    assert desc.num_chunks_in_sw == [-1, 2]
    assert desc.world_size == 2


def test_registry_derives_group_layout_descs_when_not_given() -> None:
    """A registration without group_layout_descs (engine-driven, blend,
    qstore) still yields one shared-layout entry per object group, so
    lookups never hit the missing-group-layouts error path."""
    # First Party
    from lmcache.v1.common.attn_window import AttnWindowDesc
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

    registry = LayoutDescRegistry()
    layout = _layout()
    registry.register("m", 1, layout, chunk_size=256, hash_algorithm="blake3")
    assert registry.find_group_layout_descs("m", 1) == {0: layout}

    registry.register(
        "m2",
        1,
        layout,
        chunk_size=256,
        hash_algorithm="blake3",
        attn_desc=AttnWindowDesc(num_chunks_in_sw=[-1, 2]),
    )
    assert registry.find_group_layout_descs("m2", 1) == {0: layout, 1: layout}


def test_registry_attn_desc_raises_when_unregistered() -> None:
    """find_attn_desc raises for an unknown (model, world_size) pair."""
    # First Party
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

    registry = LayoutDescRegistry()

    with pytest.raises(ValueError, match="No KV cache registered"):
        registry.find_attn_desc("missing", 1)


def test_registry_windows_default_single_group_when_omitted() -> None:
    """A registration without windows resolves to a single full-attention group."""
    # First Party
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

    registry = LayoutDescRegistry()
    registry.register("m", 1, _layout(), chunk_size=256, hash_algorithm="blake3")

    assert registry.find_attn_desc("m", 1).num_chunks_in_sw == [-1]


def test_registry_windows_updated_on_reregister() -> None:
    """Re-registering the same pair refreshes the stored windows."""
    # First Party
    from lmcache.v1.common.attn_window import AttnWindowDesc
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

    registry = LayoutDescRegistry()
    registry.register(
        "m",
        1,
        _layout(),
        chunk_size=256,
        hash_algorithm="blake3",
        attn_desc=AttnWindowDesc(num_chunks_in_sw=[-1]),
    )
    snapshot = registry.require_registration("m", 1)
    registry.register(
        "m",
        1,
        _layout(),
        chunk_size=256,
        hash_algorithm="blake3",
        attn_desc=AttnWindowDesc(num_chunks_in_sw=[-1, 4]),
    )

    assert registry.find_attn_desc("m", 1).num_chunks_in_sw == [-1, 4]
    assert snapshot.attn_desc.num_chunks_in_sw == [-1]


def test_registry_keeps_hashing_metadata_until_last_unregister() -> None:
    """All ranks of one registration key share immutable hashing metadata."""
    # First Party
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

    registry = LayoutDescRegistry()
    registry.register("m", 2, _layout(), chunk_size=256, hash_algorithm="blake3")
    registry.register("m", 2, _layout(), chunk_size=256, hash_algorithm="blake3")

    assert registry.get_chunk_size("m", 2) == 256
    assert registry.get_token_hasher("m", 2).chunk_size == 256
    with pytest.raises(ValueError, match="already uses chunk size 256"):
        registry.register("m", 2, _layout(), chunk_size=512, hash_algorithm="blake3")
    with pytest.raises(ValueError, match="already uses hash algorithm 'blake3'"):
        registry.register(
            "m", 2, _layout(), chunk_size=256, hash_algorithm="sha256_cbor"
        )

    registry.unregister("m", 2)
    assert registry.get_chunk_size("m", 2) == 256
    registry.unregister("m", 2)
    registry.register("m", 2, _layout(), chunk_size=512, hash_algorithm="blake3")
    assert registry.get_chunk_size("m", 2) == 512


def test_registry_shard_replication_roundtrip_and_default() -> None:
    """register stores the shard replication descriptor;
    find_shard_replication_desc reads it, and a registration that replicates
    nothing resolves to the per-rank default."""
    # First Party
    from lmcache.v1.common.attn_window import AttnWindowDesc
    from lmcache.v1.distributed.api import ShardReplicationDesc
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

    registry = LayoutDescRegistry()
    shards = ShardReplicationDesc(group_tp_replicas=(4, 1), group_dcp_shards=(2, 1))
    registry.register(
        "m",
        4,
        _layout(),
        chunk_size=256,
        hash_algorithm="blake3",
        attn_desc=AttnWindowDesc(num_chunks_in_sw=[-1, 2]),
        shard_replication_desc=shards,
    )
    registry.register("plain", 1, _layout(), chunk_size=256, hash_algorithm="blake3")

    assert registry.find_shard_replication_desc("m", 4) == shards
    assert registry.find_shard_replication_desc("plain", 1) == ShardReplicationDesc()
    with pytest.raises(ValueError, match="No KV cache registered"):
        registry.find_shard_replication_desc("missing", 1)


def test_registry_rejects_shard_replication_not_matching_object_groups() -> None:
    """A shard replication descriptor must describe every object group of attn_desc."""
    # First Party
    from lmcache.v1.common.attn_window import AttnWindowDesc
    from lmcache.v1.distributed.api import ShardReplicationDesc
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

    registry = LayoutDescRegistry()
    with pytest.raises(
        ValueError, match="shard_replication_desc describes 1 object groups"
    ):
        registry.register(
            "m",
            4,
            _layout(),
            chunk_size=256,
            hash_algorithm="blake3",
            attn_desc=AttnWindowDesc(num_chunks_in_sw=[-1, 2]),
            shard_replication_desc=ShardReplicationDesc(group_tp_replicas=(4,)),
        )


@pytest.mark.parametrize(("world_size", "replicas", "shards"), [(6, 4, 2), (8, 8, 3)])
def test_registry_requires_even_shard_geometry(
    world_size: int, replicas: int, shards: int
) -> None:
    # First Party
    from lmcache.v1.distributed.api import ShardReplicationDesc
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

    registry = LayoutDescRegistry()
    with pytest.raises(ValueError, match="Invalid shard geometry"):
        registry.register(
            "m",
            world_size,
            _layout(),
            chunk_size=256,
            hash_algorithm="blake3",
            shard_replication_desc=ShardReplicationDesc((replicas,), (shards,)),
        )
    assert registry.find("m", world_size) is None


def test_registry_keeps_shard_geometry_until_last_unregister() -> None:
    # First Party
    from lmcache.v1.distributed.api import ShardReplicationDesc
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

    registry = LayoutDescRegistry()
    layout = _layout()
    registry.register("m", 4, layout, chunk_size=256, hash_algorithm="blake3")
    registry.register(
        "m",
        4,
        layout,
        256,
        "blake3",
        shard_replication_desc=ShardReplicationDesc((1,), (1,)),
    )

    replicated = ShardReplicationDesc((4,), (2,))
    with pytest.raises(ValueError, match="conflicts with the active shard geometry"):
        registry.register(
            "m", 4, _layout(), 256, "blake3", shard_replication_desc=replicated
        )
    assert registry.find("m", 4) is layout
    assert registry.find_shard_replication_desc("m", 4) == ShardReplicationDesc()

    registry.unregister("m", 4)
    assert registry.find("m", 4) is layout
    registry.unregister("m", 4)
    assert registry.find("m", 4) is None
    registry.register("m", 4, layout, 256, "blake3", shard_replication_desc=replicated)
    assert registry.find_shard_replication_desc("m", 4) == replicated


def test_engine_id_owns_one_layout_until_its_last_worker_unregisters() -> None:
    # First Party
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

    registry = LayoutDescRegistry()
    for engine_id in ("a", "a", "b"):
        registry.register("m", 2, _layout(), 256, "blake3", engine_id=engine_id)
    a, b = registry.get_by_engine_id("a"), registry.get_by_engine_id("b")
    assert a is not None and b is not None and a is not b
    assert registry.get_registration("m", 2) is not None
    for model, size in (("other", 2), ("m", 4)):
        with pytest.raises(ValueError, match="already registered"):
            registry.register(model, size, _layout(), 256, "blake3", engine_id="a")
        assert registry.get_registration(model, size, "a") is None
        registry.unregister(model, size, "a")

    registry.unregister("m", 2, "a")
    assert registry.get_by_engine_id("a") is a
    registry.unregister("m", 2, "a")
    assert registry.get_by_engine_id("a") is None
    assert registry.get_registration("m", 2, "a") is None
    assert registry.get_registration("m", 2) is b


def test_registry_part_content_roundtrip_until_last_unregister() -> None:
    """find_part_content returns each part's registered content until the
    last registration of its entry is gone; unknown parts give ``None``."""
    # First Party
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

    registry = LayoutDescRegistry()
    contents = {0: (_RECURRENT_CONTENT, None)}
    for _ in range(2):
        registry.register(
            "m",
            1,
            _layout(),
            chunk_size=256,
            hash_algorithm="blake3",
            group_content_descs=contents,
        )

    assert registry.find_part_content("m", 0, 0) == _RECURRENT_CONTENT
    assert registry.find_part_content("m", 0, 1) is None
    assert registry.find_part_content("m", 0, 2) is None
    assert registry.find_part_content("m", 1, 0) is None
    assert registry.find_part_content("other", 0, 0) is None

    registry.unregister("m", 1)
    assert registry.find_part_content("m", 0, 0) == _RECURRENT_CONTENT
    registry.unregister("m", 1)
    assert registry.find_part_content("m", 0, 0) is None


def test_registry_part_content_disagreeing_registrations_become_unknown() -> None:
    """Registrations sharing an entry that describe a group differently make
    it unknown rather than letting the latest one win."""
    # First Party
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

    other = PartContentDesc(CacheCategory.ATTENTION)
    registry = LayoutDescRegistry()
    registry.register(
        "m",
        1,
        _layout(),
        chunk_size=256,
        hash_algorithm="blake3",
        group_content_descs={0: (_RECURRENT_CONTENT,), 1: (other,)},
    )
    registry.register(
        "m",
        1,
        _layout(),
        chunk_size=256,
        hash_algorithm="blake3",
        group_content_descs={0: (other,), 1: (other,)},
    )

    assert registry.find_part_content("m", 0, 0) is None
    assert registry.find_part_content("m", 1, 0) == other


def test_registry_part_content_requires_world_sizes_to_agree() -> None:
    """Object keys carry no world size, so registrations of one model with
    different world sizes resolve only where they agree."""
    # First Party
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

    other = PartContentDesc(CacheCategory.ATTENTION)
    registry = LayoutDescRegistry()
    for world_size, contents in (
        (1, {0: (_RECURRENT_CONTENT,), 1: (other,)}),
        (2, {0: (other,), 1: (other,)}),
    ):
        registry.register(
            "m",
            world_size,
            _layout(),
            chunk_size=256,
            hash_algorithm="blake3",
            group_content_descs=contents,
        )

    assert registry.find_part_content("m", 0, 0) is None
    assert registry.find_part_content("m", 1, 0) == other


def test_server_context_resolves_part_content_from_its_registrations() -> None:
    """The resolver the server context gives its storage manager answers from
    the context's own registrations."""
    # First Party
    from lmcache.v1.distributed.api import ObjectKey
    from lmcache.v1.multiprocess.engine_context import MPCacheServerContext

    config = MagicMock()
    config.l1_manager_config.gds_l1_config = None
    config.l1_manager_config.memory_config.shm_name = ""
    with (
        patch("lmcache.v1.multiprocess.engine_context.StorageManager") as storage,
        patch("lmcache.v1.multiprocess.engine_context.TokenHasher"),
        patch("lmcache.v1.multiprocess.engine_context.SessionManager"),
        patch("lmcache.v1.multiprocess.engine_context.get_event_bus"),
    ):
        ctx = MPCacheServerContext(config)
    resolver = storage.call_args.kwargs["part_content_resolver"]
    key = ObjectKey(b"chunk", "m", 0, object_group_id=0)
    assert resolver(key, 0) is None

    ctx.layout_desc_registry.register(
        "m",
        1,
        _layout(),
        chunk_size=256,
        hash_algorithm="blake3",
        group_content_descs={0: (_RECURRENT_CONTENT,)},
    )

    assert resolver(key, 0) == _RECURRENT_CONTENT


def test_registry_part_content_across_engine_ids() -> None:
    """Registrations of one model under different engine IDs resolve content
    only where they agree, like registrations with different world sizes."""
    # First Party
    from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

    other = PartContentDesc(CacheCategory.ATTENTION)
    registry = LayoutDescRegistry()
    for engine_id, contents in (
        ("a", {0: (_RECURRENT_CONTENT,), 1: (other,)}),
        ("b", {0: (other,), 1: (other,)}),
    ):
        registry.register(
            "m",
            2,
            _layout(),
            256,
            "blake3",
            engine_id=engine_id,
            group_content_descs=contents,
        )

    assert registry.find_part_content("m", 0, 0) is None
    assert registry.find_part_content("m", 1, 0) == other
