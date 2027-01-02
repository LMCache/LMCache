# SPDX-License-Identifier: Apache-2.0
# Standard
from dataclasses import dataclass, field
from types import SimpleNamespace

# Third Party
import pytest
import torch

# First Party
from lmcache.integration.vllm.kv_cache_groups import (
    VLLM_NULL_BLOCK_ID,
    create_engine_group_infos_from_vllm,
    expand_block_ids_to_kernel_pages,
    get_tokens_per_block,
    is_scratch_spec,
    is_windowed_group,
    vllm_mamba_cache_mode,
)
from lmcache.v1.common.group_view import (
    EXCLUDED_ENGINE_GROUP,
    expand_engine_block_ids,
    get_engine_group_indices,
    num_engine_groups,
)
import lmcache.lmcache_native as lmcache_native

# Test doubles for the vLLM KV cache spec classes. Unit tests must run
# without vLLM installed; sliding-window specs are detected by class name,
# so the doubles share the vLLM class names.


@dataclass
class MockKVCacheSpec:
    block_size: int


@dataclass
class AttentionSpec:
    """Base of the attention-spec doubles: ``get_tokens_per_block`` detects
    attention groups by this class name, so the doubles must inherit it."""

    block_size: int


@dataclass
class SlidingWindowSpec(AttentionSpec):
    sliding_window: int


@dataclass
class SlidingWindowMLASpec(SlidingWindowSpec):
    max_tp_shards: int | None = None


@dataclass
class ChunkedLocalAttentionSpec(AttentionSpec):
    attention_chunk_size: int


@dataclass
class FullAttentionSpec(AttentionSpec):
    sliding_window: "int | None" = None


@dataclass
class MLAAttentionSpec(AttentionSpec):
    """Key-only, one-vector-per-token spec (an MLA index cache); vLLM's
    ``max_tp_shards == 1`` declares it replicated on every TP rank."""

    max_tp_shards: "int | None" = None


@dataclass
class MambaSpec:
    """Align-mode Mamba/linear-attention spec (detected by class name)."""

    block_size: int
    mamba_cache_mode: str = "align"
    tp_replicated: bool = False


@dataclass
class UniformTypeKVCacheSpecs:
    block_size: int
    kv_cache_specs: "dict[str, object]" = field(default_factory=dict)


@dataclass
class MockKVCacheGroup:
    layer_names: list[str]
    kv_cache_spec: object


@dataclass
class MockKVCacheConfig:
    kv_cache_groups: list[MockKVCacheGroup]
    # Block IDs vLLM allocated; matches the page count of _same_shape_caches.
    num_blocks: int = 32


def _same_shape_caches(names: list[str]) -> dict[str, torch.Tensor]:
    return {n: torch.randn(2, 32, 16, 8, 64, dtype=torch.float16) for n in names}


def _paged_cache(num_pages: int, page_tokens: int) -> torch.Tensor:
    """A K/V-first cache of ``num_pages`` pages, ``page_tokens`` slots each.

    The head count equals the page size so the block axis reads the same
    whichever of NHD / HND the detector resolves.
    """
    return torch.randn(2, num_pages, page_tokens, page_tokens, 64, dtype=torch.float16)


def _mla_caches(names: list[str]) -> dict[str, torch.Tensor]:
    """Key-only rank-3 caches (num_blocks, block_size, head_size), MLA layout."""
    return {n: torch.randn(32, 16, 128, dtype=torch.bfloat16) for n in names}


def test_conversion_defaults_to_single_group_without_config():
    """No vLLM KV cache groups -> all layers fall into a single engine group."""
    spec, _ = create_engine_group_infos_from_vllm(
        None, _same_shape_caches(["layer.0", "layer.1"])
    )

    assert num_engine_groups(spec) == 1
    assert [group.engine_group_id for group in spec] == [0]
    assert spec[0].layer_indices == (0, 1)


def test_connector_and_server_agree_on_mixed_stride_groups() -> None:
    # First Party
    from lmcache.v1.common.custom_types import EngineType
    from lmcache.v1.common.kv_layer_groups import KVLayerGroupsManager
    from lmcache.v1.common.utils import normalize_and_discover_per_layer_formats

    caches = {
        f"layer.{idx}": torch.empty_strided(
            (8, 128, 1, 512), (stride, 512, 512, 1), dtype=torch.bfloat16
        )
        for idx, stride in enumerate((65536, 65536, 65536, 73856))
    }
    infos, _ = create_engine_group_infos_from_vllm(None, caches)
    assert [info.layer_indices for info in infos] == [(0, 1, 2), (3,)]
    normalized, formats = normalize_and_discover_per_layer_formats(
        list(caches.values()), [], EngineType.VLLM
    )
    manager = KVLayerGroupsManager(
        normalized, engine_kv_formats=formats, engine_group_infos=infos
    )
    assert [tuple(g.layer_indices) for g in manager.kernel_groups] == [
        info.layer_indices for info in infos
    ]


def test_conversion_preserves_engine_group_layers():
    """Two engine groups with identical tensor shape stay separate by group."""
    spec, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(
                    ["layer.0", "layer.2"], MockKVCacheSpec(block_size=16)
                ),
                MockKVCacheGroup(
                    ["layer.1", "layer.3"], MockKVCacheSpec(block_size=16)
                ),
            ]
        ),
        _same_shape_caches(["layer.0", "layer.1", "layer.2", "layer.3"]),
    )

    assert num_engine_groups(spec) == 2
    assert get_engine_group_indices(spec, 4) == [0, 1, 0, 1]
    assert [group.tokens_per_block for group in spec] == [16, 16]


def test_conversion_splits_by_lmcache_layer_identity():
    """Layers split by both engine group and physical transfer identity."""
    caches = _same_shape_caches(["layer.0", "layer.1", "layer.2", "layer.3"])
    # layer.4 has a different head count -> distinct transfer identity.
    caches["layer.4"] = torch.randn(2, 32, 16, 16, 64, dtype=torch.float16)
    spec, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(
                    ["layer.0", "layer.2", "layer.4"], MockKVCacheSpec(block_size=16)
                ),
                MockKVCacheGroup(
                    ["layer.1", "layer.3"], MockKVCacheSpec(block_size=16)
                ),
            ]
        ),
        caches,
    )

    assert [group.engine_group_id for group in spec] == [0, 1, 0]
    assert [group.layer_indices for group in spec] == [(0, 2), (1, 3), (4,)]
    assert expand_engine_block_ids(spec, [[10], [20]]) == [
        [10],
        [20],
        [10],
    ]


def test_conversion_resolves_sliding_window_size():
    """A SlidingWindowSpec group carries its window size in tokens;
    subclasses count too."""
    spec, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(["layer.0"], FullAttentionSpec(block_size=16)),
                MockKVCacheGroup(
                    ["layer.1"], SlidingWindowSpec(block_size=16, sliding_window=64)
                ),
                MockKVCacheGroup(
                    ["layer.2"],
                    SlidingWindowMLASpec(block_size=16, sliding_window=128),
                ),
            ]
        ),
        _same_shape_caches(["layer.0", "layer.1", "layer.2"]),
    )

    assert [group.sw_size_tokens for group in spec] == [-1, 64, 128]


def test_conversion_ignores_full_attention_sliding_window():
    """SWA layers managed as full attention (hybrid allocator disabled) are
    not sliding window: vLLM allocates blocks for all tokens."""
    spec, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(
                    ["layer.0", "layer.1"],
                    FullAttentionSpec(block_size=16, sliding_window=1024),
                ),
            ]
        ),
        _same_shape_caches(["layer.0", "layer.1"]),
    )

    assert [group.sw_size_tokens for group in spec] == [-1]


def test_conversion_defaults_sliding_window_for_non_sw_spec():
    """Groups whose spec is not a SlidingWindowSpec resolve to
    non-sliding-window."""
    spec, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(["layer.0"], MockKVCacheSpec(block_size=16))
            ]
        ),
        _same_shape_caches(["layer.0"]),
    )

    assert [group.sw_size_tokens for group in spec] == [-1]


def test_conversion_resolves_mamba_align_window():
    """An align-mode Mamba group carries a one-block cross-chunk window
    (sw_size_tokens == block_size), so it becomes a 1-chunk sliding window
    downstream; full attention stays -1."""
    spec, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(["layer.0"], FullAttentionSpec(block_size=16)),
                MockKVCacheGroup(["layer.1"], MambaSpec(block_size=16)),
            ]
        ),
        _same_shape_caches(["layer.0", "layer.1"]),
    )

    assert [group.sw_size_tokens for group in spec] == [-1, 16]


def test_conversion_mamba_non_align_not_windowed():
    """Only align mode keeps a reusable per-block snapshot; other Mamba cache
    modes are not treated as a sliding window."""
    spec, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(
                    ["layer.0"], MambaSpec(block_size=16, mamba_cache_mode="none")
                ),
            ]
        ),
        _same_shape_caches(["layer.0"]),
    )

    assert [group.sw_size_tokens for group in spec] == [-1]


def test_conversion_uniform_type_specs_resolve_per_layer():
    """Inside a UniformTypeKVCacheSpecs group, per-layer specs decide the
    window. SW layers with a distinct transfer identity get their own group
    carrying the window size."""
    caches = _same_shape_caches(["layer.0", "layer.1"])
    # layer.1 has a different head count -> distinct transfer identity.
    caches["layer.1"] = torch.randn(2, 32, 16, 16, 64, dtype=torch.float16)
    uniform_spec = UniformTypeKVCacheSpecs(
        block_size=16,
        kv_cache_specs={
            "layer.0": FullAttentionSpec(block_size=16),
            "layer.1": SlidingWindowSpec(block_size=16, sliding_window=512),
        },
    )
    spec, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[MockKVCacheGroup(["layer.0", "layer.1"], uniform_spec)]
        ),
        caches,
    )

    assert [group.layer_indices for group in spec] == [(0,), (1,)]
    assert [group.sw_size_tokens for group in spec] == [-1, 512]


def test_conversion_mixed_window_layers_in_one_group_rejected():
    """Same-identity layers mixing different windows are inconsistent vLLM
    metadata and fail loudly."""
    uniform_spec = UniformTypeKVCacheSpecs(
        block_size=16,
        kv_cache_specs={
            "layer.0": FullAttentionSpec(block_size=16),
            "layer.1": SlidingWindowSpec(block_size=16, sliding_window=64),
        },
    )
    with pytest.raises(ValueError, match="different sliding window sizes"):
        create_engine_group_infos_from_vllm(
            MockKVCacheConfig(
                kv_cache_groups=[MockKVCacheGroup(["layer.0", "layer.1"], uniform_spec)]
            ),
            _same_shape_caches(["layer.0", "layer.1"]),
        )


def test_conversion_mixed_kv_and_mla_groups():
    """Mixed-format shape: a K+V FullAttentionSpec group plus a key-only MLA index
    group are detected per engine group and kept as separate LMCache groups with
    the correct membership and per-group token packing."""
    caches = {
        **_same_shape_caches(["main.0", "main.1"]),
        **_mla_caches(["idx.0", "idx.1"]),
    }
    spec, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(
                    ["main.0", "main.1"], FullAttentionSpec(block_size=16)
                ),
                MockKVCacheGroup(["idx.0", "idx.1"], MLAAttentionSpec(block_size=128)),
            ]
        ),
        caches,
    )

    assert num_engine_groups(spec) == 2
    assert [group.engine_group_id for group in spec] == [0, 1]
    assert [group.layer_indices for group in spec] == [(0, 1), (2, 3)]
    assert [group.tokens_per_block for group in spec] == [16, 128]


def test_conversion_uniform_group_mixes_kv_and_mla_layouts():
    """vLLM can coalesce a rank-5 K+V group and a rank-3 key-only indexer group
    into ONE ``UniformTypeKVCacheSpecs`` group, not two. Detection must split it
    by layout so the indexer gets the rank-3 format instead of inheriting the
    K/V format; the two land in separate LMCache groups sharing one block-id
    space."""
    caches = {
        **_same_shape_caches(["main.0", "main.1"]),  # rank-5 K+V
        **_mla_caches(["idx.0", "idx.1"]),  # rank-3 indexer (key-only)
    }
    uniform_spec = UniformTypeKVCacheSpecs(
        block_size=128,
        kv_cache_specs={
            "main.0": FullAttentionSpec(block_size=128),
            "main.1": FullAttentionSpec(block_size=128),
            "idx.0": MLAAttentionSpec(block_size=128),
            "idx.1": MLAAttentionSpec(block_size=128),
        },
    )
    spec, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(["main.0", "main.1", "idx.0", "idx.1"], uniform_spec)
            ]
        ),
        caches,
    )

    # One vLLM engine group, but two LMCache groups split by per-layer format.
    assert num_engine_groups(spec) == 1
    assert [group.engine_group_id for group in spec] == [0, 0]
    assert [group.layer_indices for group in spec] == [(0, 1), (2, 3)]
    # Both LMCache groups share the unified block-id space (tokens_per_block).
    assert [group.tokens_per_block for group in spec] == [128, 128]


def test_group_layers_by_identity_uses_per_layer_format():
    """A per-layer Engine KV format gives the K+V layer kv_size=2 and the MLA
    layer kv_size=1, splitting them into separate identities -- the per-group
    distinction the single global format cannot express."""
    # First Party
    from lmcache.v1.common.kv_layer_groups import group_layers_by_identity

    kv_caches = [
        torch.randn(2, 32, 16, 8, 64, dtype=torch.bfloat16),  # K+V (rank-5)
        torch.randn(32, 16, 128, dtype=torch.bfloat16),  # MLA key-only (rank-3)
    ]
    per_layer_format = [
        lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS,
        lmcache_native.EngineKVFormat.NL_X_NB_BS_HS,
    ]
    groups = group_layers_by_identity(
        kv_caches,
        per_layer_format,
        per_layer_engine_group_idx=[0, 1],
    )

    kv_size_by_group = {
        identity.engine_group_idx: identity.kv_size for identity, _ in groups
    }
    num_heads_by_group = {
        identity.engine_group_idx: identity.num_heads for identity, _ in groups
    }
    assert kv_size_by_group == {0: 2, 1: 1}
    # The MLA group collapses heads to 1; the K+V group keeps its head count.
    assert num_heads_by_group == {0: 8, 1: 1}


def test_group_layers_by_identity_rejects_group_idx_length_mismatch():
    """per_layer_engine_group_idx must hold one entry per layer."""
    # First Party
    from lmcache.v1.common.kv_layer_groups import group_layers_by_identity

    kv_caches = [torch.randn(2, 32, 16, 8, 64, dtype=torch.bfloat16)]
    # One layer (one format) but two engine-group ids.
    with pytest.raises(ValueError, match="per_layer_engine_group_idx"):
        group_layers_by_identity(
            kv_caches,
            [lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS],
            per_layer_engine_group_idx=[0, 1],
        )


def test_aux_pools_with_one_block_size_share_engine_and_kernel_group():
    """Same-shape pools sharing a block size fold into ONE group.

    The block-size bucket puts them in one engine group; identity grouping
    then merges the shape-identical tensors into one kernel group.
    """
    caches = _same_shape_caches(["layer.0", "layer.1"])
    caches["cb.aux_pool.16"] = torch.randn(4, 16, 8, dtype=torch.float16)
    caches["cb.aux_pool.16.b"] = torch.randn(4, 16, 8, dtype=torch.float16)

    spec, _ = create_engine_group_infos_from_vllm(None, caches)

    aux = [g for g in spec if g.extra_object_group_tag]
    assert len(aux) == 1
    assert aux[0].layer_indices == (2, 3)
    assert aux[0].tokens_per_block == 16
    assert aux[0].extra_object_group_tag == 1
    # The regular layers keep engine group 0; the pool group comes after.
    assert aux[0].engine_group_id > max(
        g.engine_group_id for g in spec if not g.extra_object_group_tag
    )


def test_aux_pools_with_distinct_block_sizes_get_distinct_groups():
    """Different block sizes are different paged address spaces: no sharing."""
    caches = _same_shape_caches(["layer.0"])
    caches["cb.aux_pool.16"] = torch.randn(4, 16, 8, dtype=torch.float16)
    caches["cb.aux_pool.32"] = torch.randn(4, 16, 8, dtype=torch.float16)

    spec, _ = create_engine_group_infos_from_vllm(None, caches)

    aux = sorted(
        (g for g in spec if g.extra_object_group_tag),
        key=lambda g: g.engine_group_id,
    )
    assert len(aux) == 2
    assert aux[0].engine_group_id != aux[1].engine_group_id
    assert {g.tokens_per_block for g in aux} == {16, 32}
    assert {g.extra_object_group_tag for g in aux} == {1, 2}


def test_conversion_scales_attention_tokens_per_block_under_dcp():
    """tokens_per_block sizes each rank's memory object; unscaled it would
    be dcp times too large."""
    spec, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(["layer.0"], FullAttentionSpec(block_size=16)),
                MockKVCacheGroup(["layer.1"], MambaSpec(block_size=16)),
            ]
        ),
        _same_shape_caches(["layer.0", "layer.1"]),
        dcp_size=2,
    )

    # Attention scaled, Mamba (replicated state) untouched.
    assert [group.tokens_per_block for group in spec] == [32, 16]


def test_conversion_tokens_per_block_unscaled_without_dcp():
    """dcp_size defaults to 1, leaving every group exactly as before."""
    groups = MockKVCacheConfig(
        kv_cache_groups=[
            MockKVCacheGroup(["layer.0"], FullAttentionSpec(block_size=16)),
            MockKVCacheGroup(["layer.1"], MambaSpec(block_size=16)),
        ]
    )
    caches = ["layer.0", "layer.1"]

    default, _ = create_engine_group_infos_from_vllm(groups, _same_shape_caches(caches))
    explicit, _ = create_engine_group_infos_from_vllm(
        groups, _same_shape_caches(caches), dcp_size=1
    )

    assert [g.tokens_per_block for g in default] == [16, 16]
    assert [g.tokens_per_block for g in explicit] == [16, 16]


class FullAttentionManager:
    pass


class SlidingWindowManager:
    pass


class MambaManager:
    pass


class ChunkedLocalAttentionManager:
    pass


class CircularBufferManager:
    pass


@dataclass
class KVCacheGroup:
    """Double of vLLM's ``KVCacheGroup`` after vllm-project/vllm#61452: layers
    keep their own specs, and the policy lives on ``manager_config``."""

    kv_cache_specs: "dict[str, object]"
    manager_cls: type
    block_size: int
    params: object = field(default_factory=SimpleNamespace)
    dcp_sharded: bool = True
    prefix_cacheable: bool = True

    @property
    def manager_config(self) -> SimpleNamespace:
        return SimpleNamespace(manager_cls=self.manager_cls, params=self.params)

    @property
    def layer_names(self) -> list[str]:
        return list(self.kv_cache_specs)

    @property
    def distinct_specs(self) -> tuple[object, ...]:
        return tuple(self.kv_cache_specs.values())


def test_conversion_reads_kv_cache_group_manager_config() -> None:
    """The window, the Mamba mode and scratch groups come from the manager
    config; the spec's own Mamba mode is ignored."""
    groups = [
        KVCacheGroup({"layer.0": AttentionSpec(16)}, FullAttentionManager, 16),
        KVCacheGroup(
            {"layer.1": AttentionSpec(16)},
            SlidingWindowManager,
            16,
            SimpleNamespace(sliding_window=64),
        ),
        KVCacheGroup(
            {"layer.2": MambaSpec(16, mamba_cache_mode="none")},
            MambaManager,
            16,
            SimpleNamespace(mamba_cache_mode="align"),
            dcp_sharded=False,
        ),
        KVCacheGroup(
            {"layer.3": AttentionSpec(16)},
            CircularBufferManager,
            16,
            prefix_cacheable=False,
        ),
    ]
    names = ["layer.0", "layer.1", "layer.2", "layer.3"]

    spec, _ = create_engine_group_infos_from_vllm(
        SimpleNamespace(kv_cache_groups=groups, num_blocks=32),
        _same_shape_caches(names),
        dcp_size=2,
    )

    assert [g.engine_group_id for g in spec] == [0, 1, 2]
    assert [g.sw_size_tokens for g in spec] == [-1, 64, 16]
    assert [g.tokens_per_block for g in spec] == [32, 32, 16]
    assert [g.recurrent_state for g in spec] == [False, False, True]


@pytest.mark.parametrize("prefix_caching", [True, False], ids=["on", "off"])
def test_conversion_reads_mamba_prefix_caching_without_cache_mode(
    prefix_caching: bool,
) -> None:
    """vLLM after vllm-project/vllm#63830 has no ``mamba_cache_mode``; a Mamba
    group snapshots its state exactly when prefix caching is on."""
    groups = [
        KVCacheGroup({"layer.0": AttentionSpec(16)}, FullAttentionManager, 16),
        KVCacheGroup(
            {"layer.1": MambaSpec(16, mamba_cache_mode="none")},
            MambaManager,
            16,
            SimpleNamespace(enable_prefix_caching=prefix_caching),
            dcp_sharded=False,
        ),
    ]

    spec, _ = create_engine_group_infos_from_vllm(
        SimpleNamespace(kv_cache_groups=groups, num_blocks=32),
        _same_shape_caches(["layer.0", "layer.1"]),
    )

    assert [g.recurrent_state for g in spec] == [False, prefix_caching]
    assert spec[1].sw_size_tokens == (16 if prefix_caching else -1)


_ATTENTION_ONLY = SimpleNamespace(
    kv_cache_groups=[
        KVCacheGroup({"layer.0": AttentionSpec(16)}, FullAttentionManager, 16)
    ]
)
_WITH_MAMBA = SimpleNamespace(
    kv_cache_groups=[
        KVCacheGroup({"layer.0": AttentionSpec(16)}, FullAttentionManager, 16),
        KVCacheGroup({"layer.1": MambaSpec(16)}, MambaManager, 16),
    ]
)


@pytest.mark.parametrize(
    "cache_config,kv_cache_config,expected",
    [
        pytest.param(
            SimpleNamespace(mamba_cache_mode="align", enable_prefix_caching=False),
            _WITH_MAMBA,
            "align",
            id="legacy-field-wins",
        ),
        pytest.param(
            SimpleNamespace(mamba_cache_mode="none", enable_prefix_caching=True),
            _WITH_MAMBA,
            "none",
            id="legacy-none",
        ),
        pytest.param(
            SimpleNamespace(enable_prefix_caching=True),
            _WITH_MAMBA,
            "align",
            id="mamba-on",
        ),
        pytest.param(
            SimpleNamespace(enable_prefix_caching=False),
            _WITH_MAMBA,
            "none",
            id="mamba-off",
        ),
        pytest.param(
            SimpleNamespace(enable_prefix_caching=True),
            _ATTENTION_ONLY,
            "none",
            id="attention-only-on",
        ),
        pytest.param(
            SimpleNamespace(enable_prefix_caching=True), None, "none", id="no-groups"
        ),
    ],
)
def test_vllm_mamba_cache_mode(
    cache_config: SimpleNamespace, kv_cache_config: object, expected: str
) -> None:
    """Older vLLM reports the mode; newer vLLM implies align from prefix
    caching when a KV cache group holds Mamba layers, and ``"none"``
    otherwise."""
    vllm_config = SimpleNamespace(cache_config=cache_config)

    assert vllm_mamba_cache_mode(vllm_config, kv_cache_config) == expected


@pytest.mark.parametrize("project_worker_groups", [False, True], ids=["pp1", "pp2"])
def test_vllm_mamba_cache_mode_with_global_groups(
    project_worker_groups: bool,
) -> None:
    """Mamba detection includes layers on other pipeline stages."""
    attention = SimpleNamespace(kv_cache_specs={"layer.0": AttentionSpec(16)})
    mamba = SimpleNamespace(kv_cache_specs={"layer.1": MambaSpec(16)})
    global_groups = (attention, mamba)
    worker_groups = (
        [attention, SimpleNamespace(kv_cache_specs={})]
        if project_worker_groups
        else list(global_groups)
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=worker_groups, global_kv_cache_groups=global_groups
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True)
    )

    assert vllm_mamba_cache_mode(vllm_config, kv_cache_config) == "align"


@dataclass
class CircularBufferSpec(AttentionSpec):
    """Per-request scratch ring (QSA compressor state); opts out of caching."""

    @property
    def prefix_cacheable(self) -> bool:
        return False


@dataclass
class KpoolTailSpec(AttentionSpec):
    """Scratch tail double using the older vLLM prefix-caching marker."""

    @property
    def participates_in_prefix_caching(self) -> bool:
        return False


@pytest.mark.parametrize(
    "markers,expected",
    [
        pytest.param({}, False, id="no-marker"),
        pytest.param({"prefix_cacheable": True}, False, id="new-cacheable"),
        pytest.param({"prefix_cacheable": False}, True, id="new-scratch"),
        pytest.param(
            {"participates_in_prefix_caching": True}, False, id="legacy-cacheable"
        ),
        pytest.param(
            {"participates_in_prefix_caching": False}, True, id="legacy-scratch"
        ),
        pytest.param(
            {"prefix_cacheable": True, "participates_in_prefix_caching": False},
            False,
            id="new-cacheable-wins",
        ),
        pytest.param(
            {"prefix_cacheable": False, "participates_in_prefix_caching": True},
            True,
            id="new-scratch-wins",
        ),
    ],
)
@pytest.mark.parametrize("wrapped", [False, True], ids=["leaf", "uniform"])
def test_scratch_spec_prefix_caching_markers(
    markers: dict[str, bool], expected: bool, wrapped: bool
) -> None:
    """Scratch detection honors both marker versions, with the new one first."""
    spec: SimpleNamespace | UniformTypeKVCacheSpecs = SimpleNamespace(
        block_size=8, **markers
    )
    if wrapped:
        spec = UniformTypeKVCacheSpecs(block_size=8, kv_cache_specs={"layer.0": spec})

    assert is_scratch_spec(spec) is expected
    assert get_tokens_per_block(spec, dcp_size=1) == (0 if expected else 8)


@pytest.mark.parametrize("ring_type", [CircularBufferSpec, KpoolTailSpec])
def test_conversion_excludes_scratch_group_layers(
    ring_type: type[CircularBufferSpec] | type[KpoolTailSpec],
) -> None:
    """Scratch groups cover no tokens: their layers form no info."""
    ring = ring_type(block_size=8)
    assert get_tokens_per_block(ring, 1) == 0
    assert get_tokens_per_block(MockKVCacheSpec(block_size=8), 1) == 8

    spec, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(["layer.0"], FullAttentionSpec(block_size=1600)),
                MockKVCacheGroup(["layer.1"], ring),
                MockKVCacheGroup(["layer.2"], MambaSpec(block_size=1600)),
            ]
        ),
        _same_shape_caches(["layer.0", "layer.1", "layer.2"]),
    )

    assert [g.engine_group_id for g in spec] == [0, 2]
    assert get_engine_group_indices(spec, 3) == [0, EXCLUDED_ENGINE_GROUP, 2]


@pytest.mark.parametrize("ring_type", [CircularBufferSpec, KpoolTailSpec])
def test_conversion_skips_format_discovery_for_scratch_layers(
    ring_type: type[CircularBufferSpec] | type[KpoolTailSpec],
) -> None:
    """A scratch ring whose layout format discovery would reject must not block
    registration: its layers skip discovery and stay excluded."""
    # Interior padding between the two heads (dim-1 stride 700 != tight 560):
    # a layout format discovery rejects outright.
    num_blocks, capacity, head_size, block_step = 3, 4, 140, 1400
    storage = torch.zeros(num_blocks * block_step, dtype=torch.bfloat16)
    ring_cache = storage.as_strided(
        (num_blocks, 2, capacity, head_size), (block_step, 700, head_size, 1)
    )
    kv_caches = _same_shape_caches(["layer.0"])
    kv_caches["layer.1"] = ring_cache

    spec, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(["layer.0"], FullAttentionSpec(block_size=16)),
                MockKVCacheGroup(["layer.1"], ring_type(block_size=capacity)),
            ]
        ),
        kv_caches,
    )

    assert [g.engine_group_id for g in spec] == [0]
    assert get_engine_group_indices(spec, 2) == [0, EXCLUDED_ENGINE_GROUP]


def test_conversion_marks_tp_replicated_groups():
    """A group whose spec declares full tensor-parallel replication
    (``max_tp_shards == 1``) carries the caller's replica count; any other
    group carries 1."""
    infos, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(
                    ["mla.0"], MLAAttentionSpec(block_size=16, max_tp_shards=1)
                ),
                MockKVCacheGroup(["kda.0"], MambaSpec(block_size=16)),
                MockKVCacheGroup(
                    ["ple.0"], MambaSpec(block_size=16, tp_replicated=True)
                ),
            ]
        ),
        _same_shape_caches(["mla.0", "kda.0", "ple.0"]),
        dcp_size=2,
        kv_tp_size=8,
    )

    assert [group.tp_replicas for group in infos] == [8, 1, 1]
    assert [group.dcp_shards for group in infos] == [2, 1, 1]


def test_conversion_mixed_uniform_group_replicates_only_its_mla_layers():
    """vLLM may put a sharded K+V layer and an MLA layer in one
    ``UniformTypeKVCacheSpecs`` group. They split into separate kernel groups
    by tensor shape, and only the MLA kernel group is replicated."""
    kv_caches = {**_same_shape_caches(["attn.0"]), **_mla_caches(["mla.0"])}
    infos, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(
                    ["attn.0", "mla.0"],
                    UniformTypeKVCacheSpecs(
                        block_size=16,
                        kv_cache_specs={
                            "attn.0": FullAttentionSpec(block_size=16),
                            "mla.0": MLAAttentionSpec(block_size=16, max_tp_shards=1),
                        },
                    ),
                ),
            ]
        ),
        kv_caches,
        dcp_size=2,
        kv_tp_size=8,
    )

    assert {info.engine_group_id for info in infos} == {0}
    assert {
        info.layer_indices: (info.tp_replicas, info.dcp_shards) for info in infos
    } == {
        (0,): (1, 1),
        (1,): (8, 2),
    }


@pytest.mark.parametrize(
    ("spec", "expected_window"),
    [
        (MLAAttentionSpec(block_size=16), -1),
        (SlidingWindowMLASpec(block_size=16, sliding_window=64), 64),
    ],
    ids=["full-mla", "sliding-window-mla"],
)
def test_conversion_mla_spec_without_max_tp_shards_is_replicated(
    spec: AttentionSpec, expected_window: int
) -> None:
    """An implicit MLA replica keeps its window and DCP token shards."""
    infos, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(["mla.0"], spec),
                MockKVCacheGroup(["swa.0"], SlidingWindowSpec(16, 64)),
            ]
        ),
        {**_mla_caches(["mla.0"]), **_same_shape_caches(["swa.0"])},
        dcp_size=2,
        kv_tp_size=8,
    )

    assert [
        (group.tp_replicas, group.dcp_shards, group.sw_size_tokens) for group in infos
    ] == [(8, 2, expected_window), (1, 1, 64)]


@pytest.mark.parametrize(
    "spec",
    [
        MLAAttentionSpec(block_size=16, max_tp_shards=2),
        SlidingWindowMLASpec(block_size=16, sliding_window=64, max_tp_shards=2),
    ],
    ids=["full-mla", "sliding-window-mla"],
)
def test_conversion_partial_tp_sharding_is_not_replicated(spec: AttentionSpec) -> None:
    """An explicit sharding declaration takes precedence over the MLA fallback."""
    infos, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(kv_cache_groups=[MockKVCacheGroup(["mla.0"], spec)]),
        _mla_caches(["mla.0"]),
        dcp_size=2,
        kv_tp_size=8,
    )

    assert [(group.tp_replicas, group.dcp_shards) for group in infos] == [(1, 1)]


def test_conversion_pure_mla_model_replicates_every_group():
    """A model whose every layer is MLA has no sharded group: all of its KV is
    keyed once per TP group, sharded only by DCP."""
    infos, _ = create_engine_group_infos_from_vllm(
        MockKVCacheConfig(
            kv_cache_groups=[
                MockKVCacheGroup(
                    ["mla.0", "mla.1"],
                    MLAAttentionSpec(block_size=16, max_tp_shards=1),
                ),
            ]
        ),
        _same_shape_caches(["mla.0", "mla.1"]),
        dcp_size=2,
        kv_tp_size=8,
    )

    assert [(group.tp_replicas, group.dcp_shards) for group in infos] == [(8, 2)]


def test_conversion_reports_kernel_paged_group_per_page():
    """A group whose tensor holds two pages per vLLM block ID (the backend
    paged it below the block size) is reported per page, so LMCache sees an
    ordinary group; the full-attention group keeps its block size."""
    caches = {
        "full.0": _paged_cache(num_pages=32, page_tokens=16),
        "swa.0": _paged_cache(num_pages=64, page_tokens=8),
    }
    config = MockKVCacheConfig(
        kv_cache_groups=[
            MockKVCacheGroup(["full.0"], FullAttentionSpec(block_size=16)),
            MockKVCacheGroup(
                ["swa.0"], SlidingWindowSpec(block_size=16, sliding_window=64)
            ),
        ],
        num_blocks=32,
    )

    infos, pages_per_block = create_engine_group_infos_from_vllm(config, caches)

    assert [info.tokens_per_block for info in infos] == [16, 8]
    assert [info.sw_size_tokens for info in infos] == [-1, 64]
    assert pages_per_block == [1, 2]


def test_conversion_reports_kernel_paged_manager_config_group_per_page():
    """A KVCacheGroup with a manager config carries its block size on the
    group instead of a spec; kernel pages are still detected against it."""
    config = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroup({"layer.0": AttentionSpec(16)}, FullAttentionManager, 16)
        ],
        num_blocks=32,
    )
    caches = {"layer.0": _paged_cache(num_pages=64, page_tokens=8)}

    infos, pages_per_block = create_engine_group_infos_from_vllm(config, caches)

    assert [info.tokens_per_block for info in infos] == [8]
    assert pages_per_block == [2]


def test_conversion_keeps_slot_compressed_group_per_block():
    """One page per block ID with fewer slots than tokens is slot compression,
    not kernel paging, so tokens_per_block stays at the block size."""
    config = MockKVCacheConfig(
        kv_cache_groups=[
            MockKVCacheGroup(["layer.0"], FullAttentionSpec(block_size=16)),
        ],
        num_blocks=32,
    )
    caches = {"layer.0": _paged_cache(num_pages=32, page_tokens=8)}

    infos, pages_per_block = create_engine_group_infos_from_vllm(config, caches)

    assert [info.tokens_per_block for info in infos] == [16]
    assert pages_per_block == [1]


@pytest.mark.parametrize(
    ("num_pages", "page_tokens"),
    [
        # Two pages per block ID that do not tile its 16 tokens.
        (64, 4),
        # A page count that is not a multiple of the block-ID count.
        (48, 8),
    ],
)
def test_conversion_rejects_unmappable_page_count(num_pages, page_tokens):
    """A tensor that holds neither one page per block ID nor whole pages tiling
    each block cannot be addressed by the IDs vLLM sends; registration fails
    rather than storing or restoring the wrong KV."""
    config = MockKVCacheConfig(
        kv_cache_groups=[
            MockKVCacheGroup(["layer.0"], FullAttentionSpec(block_size=16)),
        ],
        num_blocks=32,
    )
    caches = {"layer.0": _paged_cache(num_pages, page_tokens)}

    with pytest.raises(ValueError, match="tensor pages"):
        create_engine_group_infos_from_vllm(config, caches)


def test_conversion_kernel_paged_group_under_dcp():
    """Under DCP a block ID spans block_size * dcp_size tokens; a kernel-paged
    group divides that span by its page count."""
    config = MockKVCacheConfig(
        kv_cache_groups=[
            MockKVCacheGroup(["layer.0"], FullAttentionSpec(block_size=16)),
        ],
        num_blocks=32,
    )
    caches = {"layer.0": _paged_cache(num_pages=64, page_tokens=8)}

    infos, pages_per_block = create_engine_group_infos_from_vllm(
        config, caches, dcp_size=2
    )

    assert [info.tokens_per_block for info in infos] == [16]
    assert pages_per_block == [2]


def test_kernel_pages_per_block_without_config_is_one():
    """Without a vLLM config every group has one page per block ID."""
    _, pages_per_block = create_engine_group_infos_from_vllm(
        None, _same_shape_caches(["layer.0", "layer.1"])
    )

    assert pages_per_block == [1]


def test_expand_block_ids_to_kernel_pages():
    """Block b covers pages b*k .. b*k+k-1, as vLLM's block table maps it."""
    assert expand_block_ids_to_kernel_pages([3, 7], 2) == [6, 7, 14, 15]
    assert expand_block_ids_to_kernel_pages([1, 2], 4) == [4, 5, 6, 7, 8, 9, 10, 11]


def test_expand_block_ids_to_kernel_pages_keeps_null_block_null():
    """The null block expands to null page IDs only, so a chunk of dropped
    blocks still reads as all-null."""
    assert expand_block_ids_to_kernel_pages([0, 0, 3], 2) == [0, 0, 0, 0, 6, 7]


def test_expand_block_ids_to_kernel_pages_one_page_is_identity():
    """With one page per block ID the IDs pass through as a new list."""
    block_ids = [0, 5, 9]

    pages = expand_block_ids_to_kernel_pages(block_ids, 1)

    assert pages == block_ids
    assert pages is not block_ids


def test_null_block_id_matches_vllm():
    """The connector's null block ID mirrors vLLM's; skipped without vLLM."""
    backends_utils = pytest.importorskip("vllm.v1.attention.backends.utils")

    assert VLLM_NULL_BLOCK_ID == backends_utils.NULL_BLOCK_ID


@dataclass
class BoundedReplaySlidingWindowSpec(SlidingWindowSpec):
    """DeepSeek-V4.1 bounded-replay SWA: vLLM does not prefix-cache it."""

    @property
    def prefix_cacheable(self) -> bool:
        return False


@pytest.mark.parametrize(
    "group,expected",
    [
        (MockKVCacheGroup(["l"], FullAttentionSpec(16)), False),
        (MockKVCacheGroup(["l"], SlidingWindowSpec(16, 64)), True),
        (MockKVCacheGroup(["l"], SlidingWindowMLASpec(16, 64)), True),
        (MockKVCacheGroup(["l"], ChunkedLocalAttentionSpec(16, 64)), True),
        (MockKVCacheGroup(["l"], MambaSpec(16)), True),
        (
            MockKVCacheGroup(
                ["l"], UniformTypeKVCacheSpecs(16, {"l": SlidingWindowSpec(16, 64)})
            ),
            True,
        ),
        (MockKVCacheGroup(["l"], BoundedReplaySlidingWindowSpec(16, 64)), False),
        (KVCacheGroup({"l": AttentionSpec(16)}, FullAttentionManager, 16), False),
        (KVCacheGroup({"l": AttentionSpec(16)}, SlidingWindowManager, 16), True),
        (
            KVCacheGroup(
                {"l": ChunkedLocalAttentionSpec(16, 64)},
                ChunkedLocalAttentionManager,
                16,
            ),
            True,
        ),
        (KVCacheGroup({"l": MambaSpec(16)}, MambaManager, 16), True),
        (
            KVCacheGroup(
                {"l": AttentionSpec(16)},
                SlidingWindowManager,
                16,
                prefix_cacheable=False,
            ),
            False,
        ),
    ],
)
def test_windowed_group_matches_vllm_offloading_sliding_window_groups(
    group: object, expected: bool
) -> None:
    """Prefix-cacheable sliding-window, chunked-local and Mamba groups are
    windowed, in both vLLM group forms; full attention and scratch are not."""
    assert is_windowed_group(group) is expected
