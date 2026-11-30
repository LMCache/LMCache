# SPDX-License-Identifier: Apache-2.0
"""Unit tests for vLLM KV-cache layout discovery and normalization.

Covers the post-vllm#51718 world (layout resolved once onto ``CacheConfig``),
the legacy attention-backend query, and the fail-loud contract for
standardized layouts LMCache cannot transfer yet. vLLM is stubbed through
``sys.modules``; no GPU or vLLM install needed.
"""

# Standard
from types import ModuleType, SimpleNamespace
import sys

# Third Party
import pytest
import torch

# First Party
from lmcache.integration.vllm.utils import (
    translate_vllm_kv_cache_layout,
    try_get_vllm_kv_cache_layout,
    vllm_cpu_head_packing,
    vllm_layout_hints,
)

UNSUPPORTED_LAYOUTS = ("LHBNC", "BHLNC")


def make_vllm_config(resolved_layout_name: str) -> SimpleNamespace:
    """Fake config whose accessor returns a resolved layout member name."""
    member = SimpleNamespace(name=resolved_layout_name)
    cache_config = SimpleNamespace(get_resolved_kv_cache_layout=lambda: member)
    return SimpleNamespace(cache_config=cache_config)


def make_unresolved_vllm_config() -> SimpleNamespace:
    def _raise() -> SimpleNamespace:
        raise ValueError("KV cache layout has not been resolved yet")

    return SimpleNamespace(
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=_raise)
    )


class LegacyCacheConfig:
    """Cache config without the resolved-layout accessor (pre-vllm#51718)."""


def stub_module(
    monkeypatch: pytest.MonkeyPatch, name: str, **attrs: object
) -> ModuleType:
    """Install a fake module (and empty parent packages) into ``sys.modules``."""
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        monkeypatch.setitem(sys.modules, parent, ModuleType(parent))
    monkeypatch.setitem(sys.modules, name, module)
    return module


class TestTranslateVllmKVCacheLayout:
    def test_standardized_names_map_to_lmcache_names(self):
        assert translate_vllm_kv_cache_layout("LBNHC") == "NHD"
        assert translate_vllm_kv_cache_layout("LBHNC") == "HND"

    def test_lmcache_names_pass_through(self):
        for name in ("NHD", "HND", "BLHNC", "BLNHC"):
            assert translate_vllm_kv_cache_layout(name) == name

    @pytest.mark.parametrize("name", UNSUPPORTED_LAYOUTS)
    def test_unsupported_layouts_fail_loudly(self, name):
        with pytest.raises(NotImplementedError, match=name):
            translate_vllm_kv_cache_layout(name)

    def test_unknown_name_raises(self):
        with pytest.raises(NotImplementedError, match="XYZ"):
            translate_vllm_kv_cache_layout("XYZ")


class TestTryGetVllmKVCacheLayout:
    @pytest.mark.parametrize("reported_layout", ("NHD", "HND"))
    def test_legacy_mlu_uses_physical_hnd_layout(
        self, monkeypatch: pytest.MonkeyPatch, reported_layout: str
    ) -> None:
        """Cambricon's legacy V1 backend allocates [2, NB, NH, BS, HS]."""
        monkeypatch.setattr("lmcache.integration.vllm.utils.torch_device_type", "mlu")
        stub_module(
            monkeypatch,
            "vllm.v1.attention.backends.utils",
            get_kv_cache_layout=lambda: reported_layout,
        )
        config = SimpleNamespace(cache_config=LegacyCacheConfig())
        assert try_get_vllm_kv_cache_layout(config) == "HND"
        assert vllm_layout_hints(config) == {"kv_layout": "HND"}

    @pytest.mark.parametrize("resolved_layout", ("NHD", "HND", "BLNHC", "BLHNC"))
    def test_mlu_preserves_resolved_layout(
        self, monkeypatch: pytest.MonkeyPatch, resolved_layout: str
    ) -> None:
        """An explicit resolved layout takes precedence over legacy defaults."""
        monkeypatch.setattr("lmcache.integration.vllm.utils.torch_device_type", "mlu")
        config = make_vllm_config(resolved_layout)
        assert try_get_vllm_kv_cache_layout(config) == resolved_layout

    def test_resolved_layout_from_explicit_config(self):
        config = make_vllm_config("LBNHC")
        assert try_get_vllm_kv_cache_layout(config) == "NHD"

    def test_unresolved_layout_error_passes_through(self):
        with pytest.raises(ValueError, match="resolved"):
            try_get_vllm_kv_cache_layout(make_unresolved_vllm_config())

    @pytest.mark.parametrize("name", UNSUPPORTED_LAYOUTS)
    def test_unsupported_resolved_layout_raises(self, name):
        config = make_vllm_config(name)
        with pytest.raises(NotImplementedError, match=name):
            try_get_vllm_kv_cache_layout(config)

    def test_ambient_config_is_used_when_not_passed(self, monkeypatch):
        config = make_vllm_config("LBHNC")
        stub_module(monkeypatch, "vllm.config", get_current_vllm_config=lambda: config)
        assert try_get_vllm_kv_cache_layout() == "HND"

    def test_legacy_vllm_falls_back_to_backend_query(self, monkeypatch):
        monkeypatch.setattr("lmcache.integration.vllm.utils.torch_device_type", "cuda")
        stub_module(
            monkeypatch,
            "vllm.v1.attention.backends.utils",
            get_kv_cache_layout=lambda: "HND",
        )
        config = SimpleNamespace(cache_config=LegacyCacheConfig())
        assert try_get_vllm_kv_cache_layout(config) == "HND"

    def test_legacy_cpu_nhd_is_normalized_at_vllm_boundary(self, monkeypatch):
        monkeypatch.setattr("lmcache.integration.vllm.utils.torch_device_type", "cpu")
        stub_module(
            monkeypatch,
            "vllm.v1.attention.backends.utils",
            get_kv_cache_layout=lambda: "NHD",
        )
        config = SimpleNamespace(cache_config=LegacyCacheConfig())
        assert try_get_vllm_kv_cache_layout(config) == "HND"

    def test_legacy_neuron_nhd_is_normalized_at_vllm_boundary(self, monkeypatch):
        """vllm-neuron reports NHD but allocates [2, NB, NH, BS, HS]."""
        monkeypatch.setattr(
            "lmcache.integration.vllm.utils.torch_device_type", "neuron"
        )
        stub_module(
            monkeypatch,
            "vllm.v1.attention.backends.utils",
            get_kv_cache_layout=lambda: "NHD",
        )
        config = SimpleNamespace(cache_config=LegacyCacheConfig())
        assert try_get_vllm_kv_cache_layout(config) == "HND"

    def test_vllm_absent_returns_none(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "vllm", None)
        monkeypatch.setitem(sys.modules, "vllm.config", None)
        assert try_get_vllm_kv_cache_layout() is None


class TestVllmLayoutHints:
    def test_hint_present_and_translated(self):
        config = make_vllm_config("LBHNC")
        assert vllm_layout_hints(config) == {"kv_layout": "HND"}

    def test_legacy_cpu_hint_is_normalized(self, monkeypatch):
        monkeypatch.setattr("lmcache.integration.vllm.utils.torch_device_type", "cpu")
        stub_module(
            monkeypatch,
            "vllm.v1.attention.backends.utils",
            get_kv_cache_layout=lambda: "NHD",
        )
        config = SimpleNamespace(cache_config=LegacyCacheConfig())
        assert vllm_layout_hints(config) == {"kv_layout": "HND"}

    @pytest.mark.parametrize(
        ("device_type", "expected"),
        [("cpu", {"kv_layout": "HND"}), ("cuda", {})],
    )
    def test_unknown_layout_falls_back_by_device(
        self, monkeypatch, device_type, expected
    ):
        monkeypatch.setattr(
            "lmcache.integration.vllm.utils.torch_device_type", device_type
        )
        monkeypatch.setitem(sys.modules, "vllm", None)
        monkeypatch.setitem(sys.modules, "vllm.config", None)
        assert vllm_layout_hints() == expected

    def test_unresolved_layout_raises_through_hints(self):
        with pytest.raises(ValueError, match="resolved"):
            vllm_layout_hints(make_unresolved_vllm_config())


class TestResolveVllmKVLayout:
    @pytest.fixture
    def resolve(self):
        detectors_vllm = pytest.importorskip(
            "lmcache.v1.common.kv_format.detectors.vllm"
        )
        return detectors_vllm.resolve_vllm_kv_layout

    def test_missing_hint_defaults_to_nhd(self, resolve):
        assert resolve({}) == "NHD"

    def test_hint_passes_through(self, resolve):
        assert resolve({"kv_layout": "HND"}) == "HND"
        assert resolve({"kv_layout": "NHD"}) == "NHD"

    def test_unsupported_hint_rejected(self, resolve):
        with pytest.raises(ValueError, match="LHBNC"):
            resolve({"kv_layout": "LHBNC"})


def make_cpu_vllm_config(cache_dtype: str = "auto") -> SimpleNamespace:
    """Fake CPU-engine config: resolved HND layout, bf16 model."""
    config = make_vllm_config("LBHNC")
    config.cache_config.cache_dtype = cache_dtype
    config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    return config


# What vLLM's _get_attn_isa is asked: (dtype, block_size, head_size, kv_cache_dtype).
IsaQuery = tuple[torch.dtype, int, int | None, str | None]


def cpu_kv_caches(block_size: int = 32, head_size: int = 64) -> dict[str, torch.Tensor]:
    """vLLM CPU attention caches as registered: ``[NB, NH, BS, 2 * HS]``."""
    shape = (4, 2, block_size, 2 * head_size)
    return {f"model.layers.{i}.self_attn.attn": torch.zeros(shape) for i in range(2)}


def _unset_config() -> SimpleNamespace:
    raise AssertionError("Current vLLM config is not set.")


def stub_cpu_attention(
    monkeypatch: pytest.MonkeyPatch, isa: str, calls: list[IsaQuery] | None = None
) -> None:
    """Fake vLLM's CPU kernel choice; record what it was asked."""

    def get_attn_isa(
        dtype: torch.dtype,
        block_size: int,
        head_size: int | None = None,
        kv_cache_dtype: str | None = None,
    ) -> str:
        if calls is not None:
            calls.append((dtype, block_size, head_size, kv_cache_dtype))
        return isa

    stub_module(
        monkeypatch, "vllm.v1.attention.backends.cpu_attn", _get_attn_isa=get_attn_isa
    )
    stub_module(
        monkeypatch,
        "vllm.v1.kv_cache_interface",
        is_quantized_kv_cache=lambda d: d.startswith("fp8"),
    )
    monkeypatch.setattr("lmcache.integration.vllm.utils.torch_device_type", "cpu")


class TestVllmCpuHeadPacking:
    @pytest.mark.parametrize("isa", ("vec", "vec16"))
    def test_converted_kernels_declare_kt_v(
        self, monkeypatch: pytest.MonkeyPatch, isa: str
    ) -> None:
        stub_cpu_attention(monkeypatch, isa)
        hints = vllm_layout_hints(make_cpu_vllm_config(), cpu_kv_caches())
        assert hints == {"kv_layout": "HND", "head_packing": "kt_v"}

    def test_asks_vllm_with_the_registered_geometry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Block and head size come from the caches, as vLLM's kernel sees them."""
        calls: list[IsaQuery] = []
        stub_cpu_attention(monkeypatch, "vec16", calls)
        vllm_cpu_head_packing(make_cpu_vllm_config(), cpu_kv_caches(16, 80))
        assert set(calls) == {(torch.bfloat16, 16, 80, "auto")}

    @pytest.mark.parametrize("isa", ("amx", "neon", "rvv", "vxe", "vsx"))
    def test_other_kernels_are_refused(
        self, monkeypatch: pytest.MonkeyPatch, isa: str
    ) -> None:
        stub_cpu_attention(monkeypatch, isa)
        with pytest.raises(NotImplementedError, match=isa):
            vllm_layout_hints(make_cpu_vllm_config(), cpu_kv_caches())

    def test_every_layer_is_checked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Layers with different head sizes can get different kernels; one
        unconvertible layer refuses the engine, even if it is not the first."""

        def isa_by_head_size(
            dtype: torch.dtype,
            block_size: int,
            head_size: int | None = None,
            kv_cache_dtype: str | None = None,
        ) -> str:
            return "vec" if head_size == 64 else "amx"

        stub_cpu_attention(monkeypatch, "vec")
        stub_module(
            monkeypatch,
            "vllm.v1.attention.backends.cpu_attn",
            _get_attn_isa=isa_by_head_size,
        )
        caches = {
            "model.layers.0.self_attn.attn": torch.zeros(4, 2, 32, 2 * 64),
            "model.layers.1.self_attn.attn": torch.zeros(4, 2, 32, 2 * 128),
        }
        with pytest.raises(
            NotImplementedError, match=r"'amx' \(layer model\.layers\.1"
        ):
            vllm_layout_hints(make_cpu_vllm_config(), caches)

    def test_quantized_kv_cache_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub_cpu_attention(monkeypatch, "vec")
        with pytest.raises(NotImplementedError, match="fp8"):
            vllm_layout_hints(make_cpu_vllm_config("fp8"), cpu_kv_caches())

    def test_unaskable_vllm_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("lmcache.integration.vllm.utils.torch_device_type", "cpu")
        monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.cpu_attn", None)
        with pytest.raises(NotImplementedError, match="without LMCache"):
            vllm_layout_hints(make_cpu_vllm_config(), cpu_kv_caches())

    def test_non_attention_entries_are_skipped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only 4-D fused caches are CPU attention; nothing else is asked about."""
        calls: list[IsaQuery] = []
        stub_cpu_attention(monkeypatch, "amx", calls)
        caches = {"state": (torch.zeros(2, 3),), "other": torch.zeros(4, 32, 128)}
        assert vllm_cpu_head_packing(make_cpu_vllm_config(), caches) is None
        assert calls == []

    def test_non_attention_layers_are_not_asked_about(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A hybrid model's Mamba state can be 4-D too. vLLM's kernel choice
        for it (here one LMCache refuses) says nothing about the attention
        layers, so it must neither refuse the engine nor set the packing."""

        def isa_by_head_size(
            dtype: torch.dtype,
            block_size: int,
            head_size: int | None = None,
            kv_cache_dtype: str | None = None,
        ) -> str:
            return "vec" if head_size == 64 else "amx"

        stub_cpu_attention(monkeypatch, "vec")
        stub_module(
            monkeypatch,
            "vllm.v1.attention.backends.cpu_attn",
            _get_attn_isa=isa_by_head_size,
        )
        caches = {
            "model.layers.0.self_attn.attn": torch.zeros(4, 2, 32, 2 * 64),
            "model.layers.1.mixer": torch.zeros(4, 1, 1, 2 * 1000),
        }
        hints = vllm_layout_hints(
            make_cpu_vllm_config(),
            caches,
            non_attention_layers={"model.layers.1.mixer"},
        )
        assert hints == {"kv_layout": "HND", "head_packing": "kt_v"}

    def test_no_attention_caches_need_no_vllm_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without a 4-D attention cache there is nothing to ask vLLM, so the
        (possibly unset) ambient config is not read."""
        monkeypatch.setattr("lmcache.integration.vllm.utils.torch_device_type", "cpu")
        stub_module(monkeypatch, "vllm.config", get_current_vllm_config=_unset_config)
        assert vllm_cpu_head_packing(None, {"x": torch.zeros(2, 8, 4, 2, 8)}) is None

    def test_gpu_declares_no_packing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("lmcache.integration.vllm.utils.torch_device_type", "cuda")
        hints = vllm_layout_hints(make_vllm_config("LBHNC"), cpu_kv_caches())
        assert hints == {"kv_layout": "HND"}
