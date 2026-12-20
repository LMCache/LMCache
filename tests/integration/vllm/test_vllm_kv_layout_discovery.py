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
        hints = vllm_layout_hints(config)
        assert hints["kv_layout"] == "HND"
        assert hints.get("kv_layout_is_fallback", False) == (reported_layout == "NHD")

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

    def test_legacy_utils_without_layout_getter_returns_none(self, monkeypatch):
        stub_module(
            monkeypatch,
            "vllm.v1.attention.backends",
            utils=ModuleType("vllm.v1.attention.backends.utils"),
        )
        config = SimpleNamespace(cache_config=LegacyCacheConfig())
        assert try_get_vllm_kv_cache_layout(config) is None


class TestVllmLayoutHints:
    def test_hint_present_and_translated(self):
        config = make_vllm_config("LBHNC")
        assert vllm_layout_hints(config) == {"kv_layout": "HND"}

    def test_legacy_cpu_hint_is_normalized(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        monkeypatch.setattr("lmcache.integration.vllm.utils.torch_device_type", "cpu")
        stub_module(
            monkeypatch,
            "vllm.v1.attention.backends.utils",
            get_kv_cache_layout=lambda: "NHD",
        )
        config = SimpleNamespace(cache_config=LegacyCacheConfig())
        assert vllm_layout_hints(config) == {
            "kv_layout": "HND",
            "kv_layout_is_fallback": True,
        }

    @pytest.mark.parametrize(
        ("device_type", "expected"),
        [("cpu", {"kv_layout": "HND", "kv_layout_is_fallback": True}), ("cuda", {})],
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

    @pytest.mark.parametrize("explicit_nhd", (False, True))
    def test_legacy_cuda_nhd_hint_tracks_override(self, monkeypatch, explicit_nhd):
        monkeypatch.setattr("lmcache.integration.vllm.utils.torch_device_type", "cuda")
        if explicit_nhd:
            monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "NHD")
        else:
            monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        stub_module(
            monkeypatch,
            "vllm.v1.attention.backends.utils",
            get_kv_cache_layout=lambda: "NHD",
        )
        config = SimpleNamespace(cache_config=LegacyCacheConfig())
        hints = vllm_layout_hints(config)
        assert hints["kv_layout"] == "NHD"
        assert hints.get("kv_layout_is_fallback", False) == (not explicit_nhd)

    @pytest.mark.parametrize("device_type", ("cuda", "cpu", "npu"))
    def test_legacy_split_nhd_registration(
        self, monkeypatch: pytest.MonkeyPatch, device_type: str
    ) -> None:
        """Explicit NHD and the legacy Ascend default both identify split NHD."""
        # First Party
        from lmcache.v1.common.kv_format.detectors.vllm import VLLM_Detector
        import lmcache.lmcache_native as lmcache_native

        monkeypatch.setattr(
            "lmcache.integration.vllm.utils.torch_device_type", device_type
        )
        monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        if device_type == "cpu":
            monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "NHD")
        stub_module(
            monkeypatch,
            "vllm.v1.attention.backends.utils",
            get_kv_cache_layout=lambda: "NHD",
            _KV_CACHE_LAYOUT_OVERRIDE="NHD" if device_type == "cuda" else None,
        )
        config = SimpleNamespace(cache_config=LegacyCacheConfig())
        k = torch.empty(2, 4, 8, 16)
        v = torch.empty_like(k)
        engine_format, _ = VLLM_Detector().discover([[k, v]], vllm_layout_hints(config))
        assert engine_format == lmcache_native.EngineKVFormat.NL_X_TWO_X_NB_BS_NH_HS

    def test_unresolved_layout_raises_through_hints(self):
        with pytest.raises(ValueError, match="resolved"):
            vllm_layout_hints(make_unresolved_vllm_config())


def test_split_kv_pair_requires_explicit_layout_with_empty_hints():
    # First Party
    from lmcache.v1.common.kv_format.detectors.vllm import VLLM_Detector

    k = torch.empty(2, 4, 8, 16)
    v = torch.empty_like(k)
    with pytest.raises(ValueError, match="require an explicit KV layout"):
        VLLM_Detector().discover([[k, v]], {})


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
