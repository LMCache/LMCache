# SPDX-License-Identifier: Apache-2.0
"""Server-free contract tests for the SGLang unified KV adapter."""

# Future
from __future__ import annotations

# Standard
from enum import Enum, auto
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import Mock, patch
import importlib.util
import sys
import unittest

# Third Party
import torch

# First Party
from tests.import_utils import lmcache_path


class _ComponentType(Enum):
    """Minimal SGLang component enum used by adapter contract tests."""

    FULL = auto()
    SWA = auto()
    MAMBA = auto()
    C128 = auto()


class _AttentionArch(Enum):
    """Minimal SGLang attention architecture enum."""

    MHA = auto()
    MLA = auto()


class _DeepSeekV4TokenToKVPool:
    """Test double used to exercise DeepSeek V4 public dispatch."""

    _unified_kv: bool
    full_size: int
    kv_pools: dict[int, Any]
    index_pools: dict[int, Any]
    swa_kv_pool: Any
    compress_state_pools: tuple[Any, ...]
    indexer_compress_state_pools: tuple[Any, ...]


class _IndexerPool:
    """Expose page-native indexer buffers like SGLang's index pools."""

    def __init__(self, page_size: int, buffers: list[torch.Tensor]) -> None:
        self.page_size = page_size
        self._buffers = buffers

    def contiguous_page_row_buffers(self) -> list[torch.Tensor]:
        """Return contiguous physical page rows."""
        return self._buffers


def _is_deepseek_v4(hf_config: object) -> bool:
    """Return the synthetic DeepSeek V4 marker from a test config."""
    return bool(getattr(hf_config, "is_deepseek_v4", False))


def _fake_sglang_modules() -> dict[str, ModuleType]:
    """Build the small SGLang module surface imported by the adapter."""
    package_names = (
        "sglang",
        "sglang.srt",
        "sglang.srt.configs",
        "sglang.srt.mem_cache",
        "sglang.srt.mem_cache.unified_cache",
    )
    modules: dict[str, ModuleType] = {}
    for name in package_names:
        module = ModuleType(name)
        module.__path__ = []  # type: ignore[attr-defined]
        modules[name] = module

    model_config = ModuleType("sglang.srt.configs.model_config")
    model_config.AttentionArch = _AttentionArch  # type: ignore[attr-defined]
    model_config.is_deepseek_v4 = _is_deepseek_v4  # type: ignore[attr-defined]
    modules[model_config.__name__] = model_config

    components = ModuleType("sglang.srt.mem_cache.unified_cache.components")
    components.ComponentType = _ComponentType  # type: ignore[attr-defined]
    modules[components.__name__] = components

    dsv4_pool = ModuleType("sglang.srt.mem_cache.deepseek_v4_memory_pool")
    dsv4_pool.DeepSeekV4TokenToKVPool = (  # type: ignore[attr-defined]
        _DeepSeekV4TokenToKVPool
    )
    modules[dsv4_pool.__name__] = dsv4_pool
    return modules


def _load_adapter_type() -> type[Any]:
    """Load the adapter against the synthetic SGLang module surface."""
    module_path = lmcache_path("integration", "sglang", "unified_kv_adapter.py")
    spec = importlib.util.spec_from_file_location(
        "_lmcache_test_unified_kv_adapter", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load SGLang adapter from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SGLangUnifiedKVAdapter


class TestSGLangUnifiedKVAdapter(unittest.TestCase):
    """Verify SGLang layout translation without requiring SGLang installation."""

    adapter_type: ClassVar[type[Any]]
    sglang_modules_patch: ClassVar[Any]

    @classmethod
    def setUpClass(cls) -> None:
        """Load the adapter while its third-party type surface is available."""
        super().setUpClass()
        cls.sglang_modules_patch = patch.dict(sys.modules, _fake_sglang_modules())
        cls.sglang_modules_patch.start()
        cls.adapter_type = _load_adapter_type()

    @classmethod
    def tearDownClass(cls) -> None:
        """Restore the process module table after the adapter tests."""
        cls.sglang_modules_patch.stop()
        super().tearDownClass()

    def _make_adapter(
        self,
        *,
        kv_pool: object,
        tree_components: tuple[_ComponentType, ...],
        page_size: int = 4,
        sliding_window_size: int | None = None,
        mamba_pool: object | None = None,
        mamba_checkpoint_grid: int = 4,
        allocator: object | None = None,
        req_to_token_pool: object | None = None,
    ) -> Any:
        """Construct an adapter with small public-behavior collaborators."""
        if allocator is None:
            allocator = SimpleNamespace(get_kvcache=lambda: kv_pool)
        if req_to_token_pool is None:
            req_to_token_pool = SimpleNamespace(mamba_pool=mamba_pool)
        return self.adapter_type(
            token_to_kv_pool_allocator=allocator,
            req_to_token_pool=req_to_token_pool,
            tree_components=tree_components,
            mamba_component=SimpleNamespace(
                mamba_checkpoint_grid=mamba_checkpoint_grid
            ),
            page_size=page_size,
            sliding_window_size=sliding_window_size,
        )

    def test_constructor_rejects_unsupported_component_sequences(self) -> None:
        """Component groups must be nonempty, FULL-first, and exclude C128."""
        cases: tuple[tuple[tuple[_ComponentType, ...], type[Exception], str], ...] = (
            ((), ValueError, "must not be empty"),
            ((_ComponentType.SWA,), ValueError, "must start with FULL"),
            (
                (_ComponentType.FULL, _ComponentType.C128),
                NotImplementedError,
                "C128 is not supported",
            ),
        )
        for components, exception_type, message in cases:
            with self.subTest(components=components):
                with self.assertRaisesRegex(exception_type, message):
                    self._make_adapter(
                        kv_pool=object(),
                        tree_components=components,
                    )

    def test_resolve_registered_groups_maps_mha_full_and_swa_pools(self) -> None:
        """FULL and SWA groups preserve their independent address spaces."""
        full_k = torch.arange(8 * 2).reshape(8, 2)
        full_v = torch.arange(8 * 3).reshape(8, 3)
        swa_k = torch.arange(12 * 2).reshape(12, 2)
        swa_v = torch.arange(12 * 3).reshape(12, 3)
        kv_pool = SimpleNamespace(
            full_kv_pool=SimpleNamespace(
                k_buffer=[full_k],
                v_buffer=[full_v],
                kv_cache_layout="nhd",
            ),
            swa_kv_pool=SimpleNamespace(
                k_buffer=[swa_k],
                v_buffer=[swa_v],
                kv_cache_layout="nhd",
            ),
        )
        adapter = self._make_adapter(
            kv_pool=kv_pool,
            tree_components=(_ComponentType.FULL, _ComponentType.SWA),
            sliding_window_size=6,
        )

        groups = adapter.resolve_registered_groups()

        self.assertEqual([group.name for group in groups], ["full", "swa"])
        self.assertIs(groups[0].kv_tensors[0], full_k)
        self.assertIs(groups[0].kv_tensors[1], full_v)
        self.assertIs(groups[1].kv_tensors[0], swa_k)
        self.assertIs(groups[1].kv_tensors[1], swa_v)
        self.assertEqual(groups[0].tensor_rows_per_block, (4, 4))
        self.assertEqual(groups[1].sliding_window_size, 8)

    def test_resolve_registered_groups_keeps_dsa_in_full_group(self) -> None:
        """A DSA indexer remains a sidecar in FULL's block-ID space."""
        full = torch.arange(8 * 4).reshape(8, 4)
        indexer = torch.arange(2 * 6).reshape(2, 6)
        kv_pool = SimpleNamespace(
            kv_buffer=[full],
            use_dsa=True,
            index_k_with_scale_buffer=[indexer],
        )
        adapter = self._make_adapter(
            kv_pool=kv_pool,
            tree_components=(_ComponentType.FULL,),
        )

        groups = adapter.resolve_registered_groups()

        self.assertEqual(len(groups), 1)
        self.assertIs(groups[0].kv_tensors[0], full)
        self.assertIs(groups[0].kv_tensors[1], indexer)
        self.assertEqual(groups[0].tensor_rows_per_block, (4, 1))

    def test_resolve_registered_groups_accepts_kimi_conv_slice_axis(self) -> None:
        """Kimi conv state uses one complete slot despite TP slice_axis=1."""
        full = torch.empty(8, 1, 4)
        conv = torch.arange(5 * 3 * 7).reshape(5, 3, 7)
        mamba_pool = SimpleNamespace(
            _unified_buffer=None,
            _sub_pool_name=None,
            _iter_transfer_state_entries=lambda: iter([("conv", conv, 1, 0)]),
        )
        adapter = self._make_adapter(
            kv_pool=SimpleNamespace(kv_buffer=[full]),
            tree_components=(_ComponentType.FULL, _ComponentType.MAMBA),
            mamba_pool=mamba_pool,
        )

        groups = adapter.resolve_registered_groups()

        self.assertEqual([group.name for group in groups], ["full", "mamba"])
        self.assertEqual(tuple(groups[1].kv_tensors[0].shape), (5, 1, 21))
        self.assertEqual(groups[1].kv_tensors[0].data_ptr(), conv.data_ptr())
        self.assertTrue(groups[1].recurrent_state)

    def test_resolve_registered_groups_maps_unified_mamba_buffer(self) -> None:
        """Unified Mamba storage is exposed as a zero-copy slot tensor."""
        # First Party
        from lmcache.integration.sglang.unified_lmcache_mp_connector import (
            _groups_kv_dtype_tag,
        )

        full = torch.empty(8, 1, 4, dtype=torch.bfloat16)
        raw = torch.arange(5 * 12, dtype=torch.uint8)
        unified_buffer = SimpleNamespace(
            _raw=raw,
            anchor_bytes=lambda name: 0,
            mamba_spec=lambda name: SimpleNamespace(
                entry_bytes=lambda: 12,
                conv_state_shapes=((2,),),
                conv_dtype=torch.bfloat16,
                temporal_state_shape=(2,),
                temporal_dtype=torch.float32,
                extra_parts=(),
            ),
        )
        mamba_pool = SimpleNamespace(
            _unified_buffer=unified_buffer,
            _sub_pool_name="linear",
            _max_size=4,
        )
        adapter = self._make_adapter(
            kv_pool=SimpleNamespace(kv_buffer=[full]),
            tree_components=(_ComponentType.FULL, _ComponentType.MAMBA),
            mamba_pool=mamba_pool,
        )

        groups = adapter.resolve_registered_groups()

        mamba_tensor = groups[1].kv_tensors[0]
        self.assertEqual(tuple(mamba_tensor.shape), (5, 1, 12))
        self.assertEqual(mamba_tensor.data_ptr(), raw.data_ptr())

        self.assertEqual(
            _groups_kv_dtype_tag(groups),
            "bf16|mamba:bf16|ssm:f32",
        )

    def test_device_indices_by_group_translates_mamba_checkpoints(self) -> None:
        """Physical block IDs are generated in each component address space."""
        full_translation = Mock(return_value=torch.arange(10, 18))
        swa_translation = Mock(return_value=torch.arange(20, 28))
        allocator = SimpleNamespace(
            get_kvcache=lambda: object(),
            translate_kv_indices_for_transfer=full_translation,
            translate_loc_from_full_to_swa=swa_translation,
        )
        mamba_translation = Mock(return_value=torch.tensor([7]))
        req_to_token_pool = SimpleNamespace(
            mamba_pool=object(),
            translate_mamba_indices=mamba_translation,
        )
        adapter = self._make_adapter(
            kv_pool=object(),
            tree_components=(
                _ComponentType.FULL,
                _ComponentType.SWA,
                _ComponentType.MAMBA,
            ),
            allocator=allocator,
            req_to_token_pool=req_to_token_pool,
        )
        full_indices = torch.arange(8)
        mamba_value = torch.tensor([[42]])

        indices = adapter.device_indices_by_group(
            full_indices,
            mamba_value=mamba_value,
            mamba_transfer_tokens=8,
        )

        self.assertTrue(torch.equal(indices[0], torch.arange(10, 18)))
        self.assertTrue(torch.equal(indices[1], torch.arange(20, 28)))
        self.assertTrue(torch.equal(indices[2], torch.tensor([0, 7])))
        full_translation.assert_called_once_with(full_indices)
        swa_translation.assert_called_once_with(full_indices)
        self.assertTrue(
            torch.equal(mamba_translation.call_args_list[0].args[0], torch.tensor([42]))
        )

    def test_device_indices_by_group_validates_mamba_geometry(self) -> None:
        """Mamba ranges and translated state slots must match checkpoint geometry."""
        allocator = SimpleNamespace(
            get_kvcache=lambda: object(),
            translate_kv_indices_for_transfer=lambda indices: indices,
        )
        req_to_token_pool = SimpleNamespace(
            mamba_pool=object(),
            translate_mamba_indices=lambda value: torch.tensor([3, 4]),
        )
        adapter = self._make_adapter(
            kv_pool=object(),
            tree_components=(_ComponentType.FULL, _ComponentType.MAMBA),
            allocator=allocator,
            req_to_token_pool=req_to_token_pool,
        )

        with self.assertRaisesRegex(ValueError, "align to checkpoint grid"):
            adapter.device_indices_by_group(torch.arange(6), mamba_transfer_tokens=6)
        with self.assertRaisesRegex(ValueError, "exactly one state slot"):
            adapter.device_indices_by_group(
                torch.arange(8),
                mamba_value=torch.tensor([1]),
                mamba_transfer_tokens=8,
            )

    def test_reset_mamba_checkpoint_metadata_clears_present_fields(self) -> None:
        """ReplaySSM cursors are cleared only for the released request rows."""
        write_pos = torch.ones(4, 2, dtype=torch.int64)
        cache_base = torch.ones(4, 2, dtype=torch.int64)
        mamba_pool = SimpleNamespace(
            replayssm_write_pos=write_pos,
            replayssm_cache_base=cache_base,
        )
        adapter = self._make_adapter(
            kv_pool=object(),
            tree_components=(_ComponentType.FULL,),
            mamba_pool=mamba_pool,
        )

        adapter.reset_mamba_checkpoint_metadata(torch.tensor([1, 3]))

        self.assertTrue(
            torch.equal(write_pos[[1, 3]], torch.zeros_like(write_pos[[1, 3]]))
        )
        self.assertTrue(
            torch.equal(cache_base[[1, 3]], torch.zeros_like(cache_base[[1, 3]]))
        )
        self.assertTrue(
            torch.equal(write_pos[[0, 2]], torch.ones_like(write_pos[[0, 2]]))
        )

    def test_resolve_registered_groups_maps_dsv4_full_and_swa(self) -> None:
        """DeepSeek V4.1 sidecars share FULL pages while SWA stays separate."""
        c4 = torch.arange(4 * 2, dtype=torch.uint8).reshape(4, 2)
        c4_index = torch.arange(4 * 3, dtype=torch.uint8).reshape(4, 3)
        c128 = torch.zeros(130, 4, dtype=torch.uint8)
        c1 = torch.arange(3 * 5, dtype=torch.uint8).reshape(3, 5)
        c1_index = torch.arange(13 * 7, dtype=torch.uint8).reshape(13, 7)
        c2 = torch.arange(4 * 6, dtype=torch.uint8).reshape(4, 6)
        c2_index = torch.arange(7 * 8, dtype=torch.uint8).reshape(7, 8)
        swa = torch.arange(3 * 9, dtype=torch.uint8).reshape(3, 9)
        kv_pool = _DeepSeekV4TokenToKVPool()
        kv_pool._unified_kv = False
        kv_pool.full_size = 512
        kv_pool.kv_pools = {
            4: SimpleNamespace(kv_buffer=[c4]),
            128: SimpleNamespace(kv_buffer=[c128]),
            1: SimpleNamespace(kv_buffer=[c1]),
            2: SimpleNamespace(kv_buffer=[c2]),
        }
        kv_pool.index_pools = {
            4: _IndexerPool(64, [c4_index]),
            1: _IndexerPool(64, [c1_index]),
            2: _IndexerPool(64, [c2_index]),
        }
        kv_pool.swa_kv_pool = SimpleNamespace(kv_buffer=[swa])
        kv_pool.compress_state_pools = ()
        kv_pool.indexer_compress_state_pools = ()
        adapter = self._make_adapter(
            kv_pool=kv_pool,
            tree_components=(_ComponentType.FULL, _ComponentType.SWA),
            page_size=256,
            sliding_window_size=300,
        )

        groups = adapter.resolve_registered_groups()

        self.assertEqual([group.name for group in groups], ["full", "swa"])
        self.assertEqual(
            [tuple(tensor.shape) for tensor in groups[0].kv_tensors],
            [(3, 2), (3, 3), (3, 4), (3, 5), (3, 28), (3, 6), (3, 16)],
        )
        self.assertEqual(groups[0].tensor_rows_per_block, (1,) * 7)
        self.assertIs(groups[1].kv_tensors[0], swa)
        self.assertEqual(groups[1].sliding_window_size, 512)

    def test_is_mla_enabled_accepts_mla_and_deepseek_v4(self) -> None:
        """Both MLA architecture and DeepSeek V4 select replicated-KV mode."""
        adapter = self._make_adapter(
            kv_pool=object(),
            tree_components=(_ComponentType.FULL,),
        )

        self.assertTrue(
            adapter.is_mla_enabled(
                SimpleNamespace(
                    attention_arch=_AttentionArch.MLA,
                    hf_config=SimpleNamespace(is_deepseek_v4=False),
                )
            )
        )
        self.assertTrue(
            adapter.is_mla_enabled(
                SimpleNamespace(
                    attention_arch=_AttentionArch.MHA,
                    hf_config=SimpleNamespace(is_deepseek_v4=True),
                )
            )
        )
        self.assertFalse(
            adapter.is_mla_enabled(
                SimpleNamespace(
                    attention_arch=_AttentionArch.MHA,
                    hf_config=SimpleNamespace(is_deepseek_v4=False),
                )
            )
        )

    def test_resolve_registered_groups_keeps_qsa_indexer_in_full_group(self) -> None:
        """QSA compressed-K indexers stay in FULL with compressed row geometry."""
        # First Party
        from lmcache.integration.sglang.unified_lmcache_mp_connector import (
            _groups_kv_dtype_tag,
        )

        for indexer_dtype in (torch.bfloat16, torch.float8_e4m3fn):
            with self.subTest(indexer_dtype=indexer_dtype):
                full_k = [
                    torch.zeros((32, 2, 16), dtype=torch.bfloat16) for _ in range(2)
                ]
                full_v = [
                    torch.zeros((32, 2, 16), dtype=torch.bfloat16) for _ in range(2)
                ]
                qsa_k = [torch.zeros((8, 1, 16), dtype=indexer_dtype) for _ in range(2)]
                conv = torch.zeros((5, 4, 8), dtype=torch.bfloat16)
                temporal = torch.zeros((5, 2, 4, 4), dtype=torch.float32)
                kv_pool = SimpleNamespace(
                    full_kv_pool=SimpleNamespace(
                        k_buffer=full_k,
                        v_buffer=full_v,
                        kv_cache_layout="nhd",
                    ),
                    qsa_compressed_k_buffer_pool=qsa_k,
                    qsa_compress_ratio=4,
                    qsa_compressed_page_size=4,
                )
                mamba_pool = SimpleNamespace(
                    _unified_buffer=None,
                    _sub_pool_name=None,
                    _iter_transfer_state_entries=lambda conv=conv,
                    temporal=temporal: iter(
                        [("conv", conv, 1, 0), ("temporal", temporal, 0, 0)]
                    ),
                )
                adapter = self._make_adapter(
                    kv_pool=kv_pool,
                    tree_components=(_ComponentType.FULL, _ComponentType.MAMBA),
                    page_size=16,
                    mamba_pool=mamba_pool,
                    mamba_checkpoint_grid=16,
                )

                groups = adapter.resolve_registered_groups()

                self.assertEqual([group.name for group in groups], ["full", "mamba"])
                expected = (*full_k, *full_v, *qsa_k)
                self.assertEqual(len(groups[0].kv_tensors), len(expected))
                for actual, target in zip(groups[0].kv_tensors, expected, strict=True):
                    self.assertIs(actual, target)
                self.assertEqual(
                    groups[0].tensor_rows_per_block, (16, 16, 16, 16, 4, 4)
                )

                indexer = "bf16" if indexer_dtype == torch.bfloat16 else "f8e4m3"
                self.assertEqual(
                    _groups_kv_dtype_tag(groups),
                    f"bf16|mamba:bf16|ssm:f32|indexer:{indexer}",
                )

    def test_tag_keeps_ple_state_separate_from_gdn(self) -> None:
        # First Party
        from lmcache.integration.sglang.unified_lmcache_mp_connector import (
            _groups_kv_dtype_tag,
        )

        entries = [
            ("conv", torch.empty(8, 4, dtype=torch.bfloat16), 1, 0),
            ("temporal", torch.empty(8, 4, dtype=torch.float32), 0, 0),
            ("ple_short_conv", torch.empty(8, 2, dtype=torch.bfloat16), None, 0),
            ("ple_ngram", torch.empty(8, 2, dtype=torch.int64), None, -1),
        ]
        adapter = self._make_adapter(
            kv_pool=SimpleNamespace(
                kv_buffer=[torch.empty(32, 1, 16, dtype=torch.bfloat16)]
            ),
            tree_components=(_ComponentType.FULL, _ComponentType.MAMBA),
            mamba_pool=SimpleNamespace(
                _iter_transfer_state_entries=lambda: iter(entries)
            ),
        )
        self.assertEqual(
            _groups_kv_dtype_tag(adapter.resolve_registered_groups()),
            "bf16|mamba:bf16|ssm:f32|ple.conv:bf16|ple.ngram:int64",
        )

    def test_attention_tag_uses_fp8_dtype_for_plain_byte_views(self) -> None:
        """SGLang uses uint8 backing for FP8 even when the KV is not packed."""
        # First Party
        from lmcache.integration.sglang.unified_lmcache_mp_connector import (
            _groups_kv_dtype_tag,
        )

        kv = torch.empty(32, 2, 16, dtype=torch.uint8)
        for dtype, expected in (
            (torch.float8_e4m3fn, "f8e4m3"),
            (torch.float8_e5m2, "f8e5m2"),
        ):
            with self.subTest(dtype=dtype):
                pool = SimpleNamespace(
                    k_buffer=[kv], v_buffer=[kv], dtype=dtype, store_dtype=torch.uint8
                )
                adapter = self._make_adapter(
                    kv_pool=pool, tree_components=(_ComponentType.FULL,), page_size=16
                )
                groups = adapter.resolve_registered_groups()
                self.assertEqual(groups[0].kv_tensors[0].dtype, torch.uint8)
                self.assertEqual(_groups_kv_dtype_tag(groups), expected)

    def test_resolve_registered_groups_registers_mha_scale_buffers(self) -> None:
        """FP4, NVFP4, and MXFP8 scale buffers fold into zero-copy page-native uint8."""
        page_size = 16
        token_rows = 32
        num_blocks = token_rows // page_size

        k_fp4 = [torch.zeros((token_rows, 2, 16), dtype=torch.uint8)]
        v_fp4 = [torch.zeros((token_rows, 2, 16), dtype=torch.uint8)]
        linear_3d_k = [torch.zeros((token_rows, 2, 2), dtype=torch.uint8)]
        linear_3d_v = [torch.zeros((token_rows, 2, 2), dtype=torch.uint8)]
        linear_2d_k = [torch.zeros((token_rows, 4), dtype=torch.uint8)]
        linear_2d_v = [torch.zeros((token_rows, 4), dtype=torch.uint8)]
        native_4d_k = [torch.zeros((num_blocks, 2, page_size, 2), dtype=torch.uint8)]
        native_4d_v = [torch.zeros((num_blocks, 2, page_size, 2), dtype=torch.uint8)]
        qsa_k = [torch.zeros((8, 1, 16), dtype=torch.bfloat16)]

        cases: list[
            tuple[
                str,
                object,
                tuple[torch.Tensor, ...],
                tuple[int, ...],
                set[int],
            ]
        ] = [
            (
                "fp4_e4m3_block16",
                SimpleNamespace(
                    k_buffer=k_fp4,
                    v_buffer=v_fp4,
                    k_scale_buffer=linear_3d_k,
                    v_scale_buffer=linear_3d_v,
                    native_k_scale_buffer=None,
                    native_v_scale_buffer=None,
                    kv_cache_layout="nhd",
                ),
                (*k_fp4, *v_fp4, *linear_3d_k, *linear_3d_v),
                (page_size, page_size, 1, 1),
                {2, 3},
            ),
            (
                "fp4_mx_block16",
                SimpleNamespace(
                    k_buffer=k_fp4,
                    v_buffer=v_fp4,
                    k_scale_buffer=linear_2d_k,
                    v_scale_buffer=linear_2d_v,
                    kv_cache_layout="nhd",
                ),
                (*k_fp4, *v_fp4, *linear_2d_k, *linear_2d_v),
                (page_size, page_size, 1, 1),
                {2, 3},
            ),
            (
                "nvfp4_native_only",
                SimpleNamespace(
                    k_buffer=k_fp4,
                    v_buffer=v_fp4,
                    k_scale_buffer=None,
                    v_scale_buffer=None,
                    native_k_scale_buffer=native_4d_k,
                    native_v_scale_buffer=native_4d_v,
                    kv_cache_layout="nhd",
                ),
                (*k_fp4, *v_fp4, *native_4d_k, *native_4d_v),
                (page_size, page_size, 1, 1),
                {2, 3},
            ),
            (
                "nvfp4_mixed",
                SimpleNamespace(
                    k_buffer=k_fp4,
                    v_buffer=v_fp4,
                    k_scale_buffer=linear_3d_k,
                    v_scale_buffer=linear_3d_v,
                    native_k_scale_buffer=native_4d_k,
                    native_v_scale_buffer=native_4d_v,
                    kv_cache_layout="nhd",
                ),
                (
                    *k_fp4,
                    *v_fp4,
                    *linear_3d_k,
                    *linear_3d_v,
                    *native_4d_k,
                    *native_4d_v,
                ),
                (page_size, page_size, 1, 1, 1, 1),
                {2, 3, 4, 5},
            ),
            (
                "qsa_with_fp4_e4m3_block16",
                SimpleNamespace(
                    full_kv_pool=SimpleNamespace(
                        k_buffer=k_fp4,
                        v_buffer=v_fp4,
                        k_scale_buffer=linear_3d_k,
                        v_scale_buffer=linear_3d_v,
                        kv_cache_layout="nhd",
                    ),
                    qsa_compressed_k_buffer_pool=qsa_k,
                    qsa_compress_ratio=4,
                    qsa_compressed_page_size=4,
                ),
                (*k_fp4, *v_fp4, *linear_3d_k, *linear_3d_v, *qsa_k),
                (page_size, page_size, 1, 1, 4),
                {2, 3},
            ),
        ]
        if hasattr(torch, "float8_e8m0fnu"):
            k_fp8 = [torch.zeros((token_rows, 2, 32), dtype=torch.float8_e4m3fn)]
            v_fp8 = [torch.zeros((token_rows, 2, 32), dtype=torch.float8_e4m3fn)]
            mxfp8_interleaved_k = [
                torch.zeros((num_blocks, 2, 4, 4, 1), dtype=torch.float8_e8m0fnu)
            ]
            mxfp8_interleaved_v = [
                torch.zeros((num_blocks, 2, 4, 4, 1), dtype=torch.float8_e8m0fnu)
            ]
            k_fp8_d96 = [torch.zeros((token_rows, 1, 96), dtype=torch.float8_e4m3fn)]
            v_fp8_d96 = [torch.zeros((token_rows, 1, 96), dtype=torch.float8_e4m3fn)]
            mxfp8_odd_k = [torch.zeros((token_rows, 1, 3), dtype=torch.float8_e8m0fnu)]
            mxfp8_odd_v = [torch.zeros((token_rows, 1, 3), dtype=torch.float8_e8m0fnu)]
            cases.extend(
                [
                    (
                        "mxfp8_interleaved",
                        SimpleNamespace(
                            k_buffer=k_fp8,
                            v_buffer=v_fp8,
                            k_scale_buffer=mxfp8_interleaved_k,
                            v_scale_buffer=mxfp8_interleaved_v,
                            mxfp8_sf_interleaved=True,
                            kv_cache_layout="nhd",
                        ),
                        (*k_fp8, *v_fp8, *mxfp8_interleaved_k, *mxfp8_interleaved_v),
                        (page_size, page_size, 1, 1),
                        {2, 3},
                    ),
                    (
                        "mxfp8_odd_scale_dim_head_dim_96",
                        SimpleNamespace(
                            k_buffer=k_fp8_d96,
                            v_buffer=v_fp8_d96,
                            k_scale_buffer=mxfp8_odd_k,
                            v_scale_buffer=mxfp8_odd_v,
                            mxfp8_sf_interleaved=False,
                            kv_cache_layout="nhd",
                        ),
                        (*k_fp8_d96, *v_fp8_d96, *mxfp8_odd_k, *mxfp8_odd_v),
                        (page_size, page_size, 1, 1),
                        {2, 3},
                    ),
                ]
            )

        for name, kv_pool, expected_tensors, expected_rows, folded_indices in cases:
            with self.subTest(case=name):
                adapter = self._make_adapter(
                    kv_pool=kv_pool,
                    tree_components=(_ComponentType.FULL,),
                    page_size=page_size,
                )
                groups = adapter.resolve_registered_groups()
                self.assertEqual(len(groups), 1)
                self.assertEqual(len(groups[0].kv_tensors), len(expected_tensors))
                for idx, (actual, target) in enumerate(
                    zip(groups[0].kv_tensors, expected_tensors, strict=True)
                ):
                    if idx in folded_indices:
                        self.assertEqual(actual.dtype, torch.uint8)
                        self.assertEqual(
                            tuple(actual.shape),
                            (num_blocks, target.nbytes // num_blocks),
                        )
                        self.assertEqual(actual.data_ptr(), target.data_ptr())
                    else:
                        self.assertIs(actual, target)
                self.assertEqual(groups[0].tensor_rows_per_block, expected_rows)

        with self.subTest(case="swa_with_native_and_linear_scales"):
            swa_pool = SimpleNamespace(
                k_buffer=k_fp4,
                v_buffer=v_fp4,
                k_scale_buffer=linear_3d_k,
                v_scale_buffer=linear_3d_v,
                native_k_scale_buffer=native_4d_k,
                native_v_scale_buffer=native_4d_v,
                kv_cache_layout="nhd",
            )
            kv_pool = SimpleNamespace(
                full_kv_pool=SimpleNamespace(
                    k_buffer=k_fp4,
                    v_buffer=v_fp4,
                    kv_cache_layout="nhd",
                ),
                swa_kv_pool=swa_pool,
            )
            adapter = self._make_adapter(
                kv_pool=kv_pool,
                tree_components=(_ComponentType.FULL, _ComponentType.SWA),
                page_size=page_size,
                sliding_window_size=20,
            )
            groups = adapter.resolve_registered_groups()
            self.assertEqual([group.name for group in groups], ["full", "swa"])
            self.assertEqual(
                groups[1].tensor_rows_per_block,
                (page_size, page_size, 1, 1, 1, 1),
            )
            self.assertEqual(len(groups[1].kv_tensors), 6)

    def test_resolve_registered_groups_rejects_invalid_qsa_and_sharded_pools(
        self,
    ) -> None:
        """Sharded pools and malformed QSA indexers fail closed."""
        full_k = [torch.zeros((32, 2, 16), dtype=torch.bfloat16)]
        full_v = [torch.zeros((32, 2, 16), dtype=torch.bfloat16)]
        non_contig_qsa = torch.zeros((16, 1, 16), dtype=torch.bfloat16)[::2]

        cases: tuple[tuple[str, object, int, type[Exception], str], ...] = (
            (
                "sharded_full_pool",
                SimpleNamespace(
                    full_kv_pool=SimpleNamespace(
                        k_buffer=full_k,
                        v_buffer=full_v,
                        kv_cache_layout="nhd",
                        shard_size=2,
                    ),
                    qsa_compressed_k_buffer_pool=[
                        torch.zeros((16, 1, 16), dtype=torch.bfloat16)
                    ],
                    qsa_compress_ratio=4,
                    qsa_compressed_page_size=4,
                ),
                16,
                NotImplementedError,
                "page-interleaved sharded",
            ),
            (
                "empty_qsa_buffers",
                SimpleNamespace(
                    full_kv_pool=SimpleNamespace(
                        k_buffer=full_k,
                        v_buffer=full_v,
                        kv_cache_layout="nhd",
                    ),
                    qsa_compressed_k_buffer_pool=[],
                    qsa_compress_ratio=4,
                ),
                16,
                NotImplementedError,
                "no compressed indexer buffers",
            ),
            (
                "indivisible_compress_ratio",
                SimpleNamespace(
                    full_kv_pool=SimpleNamespace(
                        k_buffer=[torch.zeros((12, 2, 16), dtype=torch.bfloat16)],
                        v_buffer=[torch.zeros((12, 2, 16), dtype=torch.bfloat16)],
                        kv_cache_layout="nhd",
                    ),
                    qsa_compressed_k_buffer_pool=[
                        torch.zeros((3, 1, 16), dtype=torch.bfloat16)
                    ],
                    qsa_compress_ratio=4,
                ),
                6,
                ValueError,
                "multiple of qsa_compress_ratio",
            ),
            (
                "mismatched_compressed_page_size",
                SimpleNamespace(
                    full_kv_pool=SimpleNamespace(
                        k_buffer=full_k,
                        v_buffer=full_v,
                        kv_cache_layout="nhd",
                    ),
                    qsa_compressed_k_buffer_pool=[
                        torch.zeros((8, 1, 16), dtype=torch.bfloat16)
                    ],
                    qsa_compress_ratio=4,
                    qsa_compressed_page_size=8,
                ),
                16,
                ValueError,
                "qsa_compressed_page_size",
            ),
            (
                "wrong_qsa_dim",
                SimpleNamespace(
                    full_kv_pool=SimpleNamespace(
                        k_buffer=full_k,
                        v_buffer=full_v,
                        kv_cache_layout="nhd",
                    ),
                    qsa_compressed_k_buffer_pool=[
                        torch.zeros((8, 16), dtype=torch.bfloat16)
                    ],
                    qsa_compress_ratio=4,
                ),
                16,
                NotImplementedError,
                "3-D QSA compressed indexer",
            ),
            (
                "non_contiguous_qsa",
                SimpleNamespace(
                    full_kv_pool=SimpleNamespace(
                        k_buffer=full_k,
                        v_buffer=full_v,
                        kv_cache_layout="nhd",
                    ),
                    qsa_compressed_k_buffer_pool=[non_contig_qsa],
                    qsa_compress_ratio=4,
                ),
                16,
                NotImplementedError,
                "contiguous QSA compressed indexer",
            ),
            (
                "mismatched_qsa_capacity",
                SimpleNamespace(
                    full_kv_pool=SimpleNamespace(
                        k_buffer=full_k,
                        v_buffer=full_v,
                        kv_cache_layout="nhd",
                    ),
                    qsa_compressed_k_buffer_pool=[
                        torch.zeros((12, 1, 16), dtype=torch.bfloat16)
                    ],
                    qsa_compress_ratio=4,
                ),
                16,
                ValueError,
                "capacity does not match FULL block count",
            ),
        )
        for name, kv_pool, page_size, exc_type, message in cases:
            with self.subTest(case=name):
                adapter = self._make_adapter(
                    kv_pool=kv_pool,
                    tree_components=(_ComponentType.FULL,),
                    page_size=page_size,
                )
                with self.assertRaisesRegex(exc_type, message):
                    adapter.resolve_registered_groups()

    def test_resolve_registered_groups_rejects_invalid_mha_scale_buffers(self) -> None:
        """Malformed or unrecognized MHA scale buffer layouts fail closed."""
        k_fp4 = [torch.zeros((32, 2, 16), dtype=torch.uint8)]
        v_fp4 = [torch.zeros((32, 2, 16), dtype=torch.uint8)]
        non_contig_scale = torch.zeros((64, 2, 2), dtype=torch.uint8)[::2]

        cases: tuple[tuple[str, object, int, type[Exception], str], ...] = (
            (
                "unpaired_linear_scales",
                SimpleNamespace(
                    k_buffer=k_fp4,
                    v_buffer=v_fp4,
                    k_scale_buffer=[torch.zeros((32, 2, 2), dtype=torch.uint8)],
                    v_scale_buffer=None,
                    kv_cache_layout="nhd",
                ),
                16,
                NotImplementedError,
                "k_scale_buffer and v_scale_buffer together",
            ),
            (
                "unpaired_native_scales",
                SimpleNamespace(
                    k_buffer=k_fp4,
                    v_buffer=v_fp4,
                    native_k_scale_buffer=[
                        torch.zeros((2, 2, 16, 2), dtype=torch.uint8)
                    ],
                    native_v_scale_buffer=None,
                    kv_cache_layout="nhd",
                ),
                16,
                NotImplementedError,
                "native_k_scale_buffer and native_v_scale_buffer together",
            ),
            (
                "layer_count_mismatch",
                SimpleNamespace(
                    k_buffer=k_fp4,
                    v_buffer=v_fp4,
                    k_scale_buffer=[],
                    v_scale_buffer=[],
                    kv_cache_layout="nhd",
                ),
                16,
                ValueError,
                "must match layer count",
            ),
            (
                "non_contiguous_linear_scale",
                SimpleNamespace(
                    k_buffer=k_fp4,
                    v_buffer=v_fp4,
                    k_scale_buffer=[non_contig_scale],
                    v_scale_buffer=[torch.zeros((32, 2, 2), dtype=torch.uint8)],
                    kv_cache_layout="nhd",
                ),
                16,
                NotImplementedError,
                "contiguous MHA KV scale",
            ),
            (
                "unexpected_linear_scale_rank",
                SimpleNamespace(
                    k_buffer=k_fp4,
                    v_buffer=v_fp4,
                    k_scale_buffer=[torch.zeros((2, 2, 16, 2), dtype=torch.uint8)],
                    v_scale_buffer=[torch.zeros((2, 2, 16, 2), dtype=torch.uint8)],
                    kv_cache_layout="nhd",
                ),
                16,
                NotImplementedError,
                "2-D or 3-D token-row MHA scale",
            ),
            (
                "wrong_native_scale_page_count",
                SimpleNamespace(
                    k_buffer=k_fp4,
                    v_buffer=v_fp4,
                    native_k_scale_buffer=[
                        torch.zeros((3, 2, 16, 2), dtype=torch.uint8)
                    ],
                    native_v_scale_buffer=[
                        torch.zeros((3, 2, 16, 2), dtype=torch.uint8)
                    ],
                    kv_cache_layout="nhd",
                ),
                16,
                NotImplementedError,
                "4-D page-native FP4 scale",
            ),
            (
                "wrong_interleaved_mxfp8_rank",
                SimpleNamespace(
                    k_buffer=k_fp4,
                    v_buffer=v_fp4,
                    k_scale_buffer=[torch.zeros((2, 2, 16), dtype=torch.uint8)],
                    v_scale_buffer=[torch.zeros((2, 2, 16), dtype=torch.uint8)],
                    mxfp8_sf_interleaved=True,
                    kv_cache_layout="nhd",
                ),
                16,
                NotImplementedError,
                "5-D page-native interleaved MXFP8",
            ),
            (
                "unaligned_token_rows",
                SimpleNamespace(
                    k_buffer=[torch.zeros((10, 2, 16), dtype=torch.uint8)],
                    v_buffer=[torch.zeros((10, 2, 16), dtype=torch.uint8)],
                    k_scale_buffer=[torch.zeros((10, 2, 2), dtype=torch.uint8)],
                    v_scale_buffer=[torch.zeros((10, 2, 2), dtype=torch.uint8)],
                    kv_cache_layout="nhd",
                ),
                4,
                ValueError,
                "page-aligned",
            ),
            (
                "odd_per_page_scale_bytes",
                SimpleNamespace(
                    k_buffer=[torch.zeros((4, 1, 48), dtype=torch.uint8)],
                    v_buffer=[torch.zeros((4, 1, 48), dtype=torch.uint8)],
                    k_scale_buffer=[torch.zeros((4, 1, 3), dtype=torch.uint8)],
                    v_scale_buffer=[torch.zeros((4, 1, 3), dtype=torch.uint8)],
                    kv_cache_layout="nhd",
                ),
                1,
                NotImplementedError,
                "even, non-empty per-page MHA scale byte widths",
            ),
            (
                "scaled_mla_pool",
                SimpleNamespace(
                    kv_buffer=[torch.zeros((32, 1, 64), dtype=torch.uint8)],
                    kv_scale_buffer=[torch.zeros((32, 1, 4), dtype=torch.uint8)],
                ),
                16,
                NotImplementedError,
                "scaled MLA pool",
            ),
        )
        for name, kv_pool, page_size, exc_type, message in cases:
            with self.subTest(case=name):
                adapter = self._make_adapter(
                    kv_pool=kv_pool,
                    tree_components=(_ComponentType.FULL,),
                    page_size=page_size,
                )
                with self.assertRaisesRegex(exc_type, message):
                    adapter.resolve_registered_groups()
