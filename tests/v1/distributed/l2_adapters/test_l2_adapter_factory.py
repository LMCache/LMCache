# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for the L2 adapter factory registry and
PluginL2AdapterConfig.
"""

# Standard
from unittest.mock import Mock
import argparse
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import logging
import os
import pathlib
import pkgutil
import sys
import tempfile
import types

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    get_type_name_for_config,
)
from lmcache.v1.distributed.l2_adapters.factory import (
    add_pending_module,
    create_l2_adapter_from_registry,
    ensure_adapter_loaded,
    get_all_registered_names,
    register_l2_adapter_factory,
)
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.l2_adapters.plugin_l2_adapter import PluginL2AdapterConfig
from lmcache.v1.distributed.l2_adapters.raw_block_l2_adapter import (
    RawBlockL2AdapterConfig,
)
from lmcache.v1.platform import create_event_notifier

_MEMORY_TAGS = MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE)


def _has_raw_block_ext() -> bool:
    try:
        # Third Party
        import lmcache_rust_raw_block_io  # noqa: F401

        return True
    except Exception:
        return False


# =========================================================
# Helpers
# =========================================================


class _FakeL2Adapter:
    """Minimal stub that passes issubclass check."""

    def __init__(self, params=None, **kwargs):
        self.params = params
        self.kwargs = kwargs


class _NotAnAdapter:
    """Class that does NOT subclass L2AdapterInterface."""

    pass


def _make_fake_module(
    adapter_cls: type,
    class_name: str = "FakeL2Adapter",
) -> types.ModuleType:
    """Create a fake Python module containing *adapter_cls*."""
    mod = types.ModuleType("fake_l2_module")
    setattr(mod, class_name, adapter_cls)
    return mod


# =========================================================
# Tests: factory registry basics
# =========================================================


class TestFactoryRegistry:
    """Tests for register/create via factory registry."""

    def test_mock_factory_is_registered(self):
        """Mock adapter factory should be auto-registered
        on import."""
        config = MockL2AdapterConfig(
            max_size_gb=0.001,
            mock_bandwidth_gb=10.0,
        )
        name = get_type_name_for_config(config)
        assert name == "mock"

    def test_raw_block_factory_is_registered(self):
        config = RawBlockL2AdapterConfig(
            device_path="/tmp/raw-block-dev",
            slot_bytes=64 * 1024,
            use_odirect=False,
            meta_enable_periodic=False,
        )
        name = get_type_name_for_config(config)
        assert name == "raw_block"

    def test_create_mock_via_registry(self):
        """create_l2_adapter_from_registry creates a
        MockL2Adapter."""
        # First Party
        from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
            MockL2Adapter,
        )

        config = MockL2AdapterConfig(
            max_size_gb=0.001,
            mock_bandwidth_gb=10.0,
        )
        adapter = create_l2_adapter_from_registry(config)
        assert isinstance(adapter, MockL2Adapter)
        adapter.close()

    @pytest.mark.skipif(
        not _has_raw_block_ext(),
        reason="lmcache_rust_raw_block_io extension not installed",
    )
    def test_create_raw_block_via_registry(self):
        # First Party
        from lmcache.v1.distributed.l2_adapters.raw_block_l2_adapter import (
            RawBlockL2Adapter,
        )

        with tempfile.TemporaryDirectory() as td:
            dev_path = os.path.join(td, "dev.bin")
            with open(dev_path, "wb") as f:
                f.truncate(8 * 1024 * 1024)

            config = RawBlockL2AdapterConfig(
                device_path=dev_path,
                slot_bytes=64 * 1024,
                use_odirect=False,
                meta_total_bytes=1 * 1024 * 1024,
                meta_enable_periodic=False,
            )
            adapter = create_l2_adapter_from_registry(config)
            assert isinstance(adapter, RawBlockL2Adapter)
            adapter.close()

    def test_duplicate_factory_raises(self):
        """Registering the same factory name twice should
        raise ValueError."""
        with pytest.raises(ValueError, match="already registered"):
            register_l2_adapter_factory("mock", lambda c, **kw: None)

    def test_unknown_config_raises(self):
        """Config class not in the registry should fail."""

        class _UnknownConfig:
            pass

        with pytest.raises(ValueError, match="Unregistered"):
            get_type_name_for_config(_UnknownConfig())


# =========================================================
# Tests: PluginL2AdapterConfig parsing
# =========================================================


class TestPluginL2AdapterConfig:
    """Tests for PluginL2AdapterConfig.from_dict."""

    def test_valid_config(self):
        d = {
            "type": "plugin",
            "module_path": "my.module",
            "class_name": "MyAdapter",
            "adapter_params": {"host": "localhost"},
        }
        cfg = PluginL2AdapterConfig.from_dict(d)
        assert cfg.module_path == "my.module"
        assert cfg.class_name == "MyAdapter"
        assert cfg.adapter_params == {"host": "localhost"}

    def test_default_adapter_params(self):
        d = {
            "type": "plugin",
            "module_path": "my.module",
            "class_name": "MyAdapter",
        }
        cfg = PluginL2AdapterConfig.from_dict(d)
        assert cfg.adapter_params == {}

    def test_missing_module_path_raises(self):
        d = {"type": "plugin", "class_name": "X"}
        with pytest.raises(ValueError, match="module_path"):
            PluginL2AdapterConfig.from_dict(d)

    def test_missing_class_name_raises(self):
        d = {"type": "plugin", "module_path": "x"}
        with pytest.raises(ValueError, match="class_name"):
            PluginL2AdapterConfig.from_dict(d)

    def test_invalid_adapter_params_raises(self):
        d = {
            "type": "plugin",
            "module_path": "x",
            "class_name": "X",
            "adapter_params": "not_a_dict",
        }
        with pytest.raises(ValueError, match="adapter_params"):
            PluginL2AdapterConfig.from_dict(d)


# =========================================================
# Tests: plugin adapter factory dynamic loading
# =========================================================


class TestPluginAdapterFactory:
    """Tests for the plugin adapter factory using monkeypatch
    to mock importlib.import_module."""

    def test_load_external_adapter(self, monkeypatch):
        """Successfully load an external adapter class."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import plugin_l2_adapter as plugin_mod

        # Make _FakeL2Adapter pass issubclass check
        monkeypatch.setattr(
            plugin_mod,
            "_L2AI",
            _FakeL2Adapter,
        )

        fake_mod = _make_fake_module(_FakeL2Adapter)
        monkeypatch.setattr(
            "importlib.import_module",
            lambda path: fake_mod,
        )

        config = PluginL2AdapterConfig(
            module_path="fake_l2_module",
            class_name="FakeL2Adapter",
            adapter_params={"host": "localhost"},
        )
        adapter = create_l2_adapter_from_registry(config)
        assert isinstance(adapter, _FakeL2Adapter)
        assert adapter.params["host"] == "localhost"

    def test_import_error_raises(self, monkeypatch):
        """ImportError propagates when module not found."""
        monkeypatch.setattr(
            "importlib.import_module",
            lambda p: (_ for _ in ()).throw(ImportError("no such module")),
        )
        config = PluginL2AdapterConfig(
            module_path="nonexistent",
            class_name="X",
        )
        with pytest.raises(ImportError, match="nonexistent"):
            create_l2_adapter_from_registry(config)

    def test_missing_class_raises(self, monkeypatch):
        """AttributeError when class not in module."""
        fake_mod = types.ModuleType("empty_mod")
        monkeypatch.setattr(
            "importlib.import_module",
            lambda p: fake_mod,
        )
        config = PluginL2AdapterConfig(
            module_path="empty_mod",
            class_name="NoSuchClass",
        )
        with pytest.raises(AttributeError, match="NoSuchClass"):
            create_l2_adapter_from_registry(config)

    def test_not_subclass_raises(self, monkeypatch):
        """TypeError when class is not an L2AdapterInterface
        subclass."""
        fake_mod = _make_fake_module(_NotAnAdapter, "BadAdapter")
        monkeypatch.setattr(
            "importlib.import_module",
            lambda p: fake_mod,
        )
        config = PluginL2AdapterConfig(
            module_path="fake_mod",
            class_name="BadAdapter",
        )
        with pytest.raises(TypeError, match="not a subclass"):
            create_l2_adapter_from_registry(config)


# =========================================================
# Tests: plugin registration and initialization
# =========================================================


class _FakeL2AdapterWithDesc:
    """Stub that records l1_memory_desc."""

    def __init__(self, config, **kwargs):
        self.config = config
        self.l1_memory_desc = kwargs.get("l1_memory_desc")


class _FakeConfig(L2AdapterConfigBase):
    """Minimal config subclass for discovery tests."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    @classmethod
    def from_dict(cls, d: dict) -> "_FakeConfig":
        return cls(**d)

    @classmethod
    def help(cls) -> str:
        return "fake"


class TestPluginRegistration:
    """Verify plugin self-registration on import."""

    def test_plugin_type_registered(self):
        """'plugin' config type should be registered."""
        cfg = PluginL2AdapterConfig(module_path="x", class_name="X")
        name = get_type_name_for_config(cfg)
        assert name == "plugin"

    def test_plugin_factory_registered(self):
        """'plugin' factory should be callable via
        create_l2_adapter_from_registry (smoke test
        with ImportError)."""
        cfg = PluginL2AdapterConfig(
            module_path="nonexistent.module",
            class_name="X",
        )
        with pytest.raises(ImportError):
            create_l2_adapter_from_registry(cfg)


class TestPluginInitialization:
    """Verify config-class discovery and l1_memory_desc
    forwarding during plugin initialization."""

    def _patch_base(self, monkeypatch, adapter_cls):
        """Make *adapter_cls* pass issubclass check."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import plugin_l2_adapter as plugin_mod

        monkeypatch.setattr(
            plugin_mod,
            "_L2AI",
            adapter_cls,
        )

    # -- l1_memory_desc forwarding --

    def test_l1_memory_desc_forwarded(self, monkeypatch):
        """l1_memory_desc should reach the adapter
        constructor when provided."""
        self._patch_base(monkeypatch, _FakeL2AdapterWithDesc)
        fake_mod = _make_fake_module(
            _FakeL2AdapterWithDesc,
            "Adapter",
        )
        monkeypatch.setattr(
            "importlib.import_module",
            lambda _: fake_mod,
        )
        cfg = PluginL2AdapterConfig(
            module_path="m",
            class_name="Adapter",
            adapter_params={"k": "v"},
        )
        sentinel = object()
        adapter = create_l2_adapter_from_registry(cfg, l1_memory_desc=sentinel)
        assert adapter.l1_memory_desc is sentinel

    def test_l1_memory_desc_omitted(self, monkeypatch):
        """l1_memory_desc should be None when not
        provided."""
        self._patch_base(monkeypatch, _FakeL2AdapterWithDesc)
        fake_mod = _make_fake_module(
            _FakeL2AdapterWithDesc,
            "Adapter",
        )
        monkeypatch.setattr(
            "importlib.import_module",
            lambda _: fake_mod,
        )
        cfg = PluginL2AdapterConfig(
            module_path="m",
            class_name="Adapter",
        )
        adapter = create_l2_adapter_from_registry(cfg)
        assert adapter.l1_memory_desc is None

    # -- config class discovery --

    def test_init_with_explicit_config_class(self, monkeypatch):
        """Explicit config_class_name should be used."""
        self._patch_base(monkeypatch, _FakeL2AdapterWithDesc)
        fake_mod = _make_fake_module(
            _FakeL2AdapterWithDesc,
            "Adapter",
        )
        fake_mod.MyCfg = _FakeConfig  # type: ignore[attr-defined]
        monkeypatch.setattr(
            "importlib.import_module",
            lambda _: fake_mod,
        )
        cfg = PluginL2AdapterConfig(
            module_path="m",
            class_name="Adapter",
            config_class_name="MyCfg",
            adapter_params={"x": 1},
        )
        adapter = create_l2_adapter_from_registry(cfg)
        assert isinstance(adapter.config, _FakeConfig)
        assert adapter.config.kwargs == {"x": 1}

    def test_init_with_convention_config_class(self, monkeypatch):
        """Config class discovered via ClassName+'Config'
        convention."""
        self._patch_base(monkeypatch, _FakeL2AdapterWithDesc)
        fake_mod = _make_fake_module(
            _FakeL2AdapterWithDesc,
            "Adapter",
        )
        # Convention: "Adapter" + "Config"
        fake_mod.AdapterConfig = _FakeConfig  # type: ignore[attr-defined]
        monkeypatch.setattr(
            "importlib.import_module",
            lambda _: fake_mod,
        )
        cfg = PluginL2AdapterConfig(
            module_path="m",
            class_name="Adapter",
            adapter_params={"y": 2},
        )
        adapter = create_l2_adapter_from_registry(cfg)
        assert isinstance(adapter.config, _FakeConfig)

    def test_init_fallback_raw_dict(self, monkeypatch):
        """When no config class is found, adapter receives
        a raw dict."""
        self._patch_base(monkeypatch, _FakeL2AdapterWithDesc)
        fake_mod = _make_fake_module(
            _FakeL2AdapterWithDesc,
            "Adapter",
        )
        monkeypatch.setattr(
            "importlib.import_module",
            lambda _: fake_mod,
        )
        cfg = PluginL2AdapterConfig(
            module_path="m",
            class_name="Adapter",
            adapter_params={"z": 3},
        )
        adapter = create_l2_adapter_from_registry(cfg)
        assert isinstance(adapter.config, dict)
        assert adapter.config == {"z": 3}


# =========================================================
# Tests: lazy loading (add_pending_module,
# ensure_adapter_loaded, load_all_adapters,
# get_all_registered_names)
# =========================================================


class TestLazyLoading:
    """Tests for the deferred module import mechanism."""

    @pytest.fixture(autouse=True)
    def _isolate_registry(self, monkeypatch):
        """Snapshot and restore the factory registry and
        pending-module list around each test."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        orig_reg = fmod._L2_ADAPTER_FACTORY_REGISTRY.copy()
        orig_pending = list(fmod._PENDING_MODULES)
        orig_skipped = dict(fmod._SKIPPED_IMPORTS)
        orig_declared = dict(fmod._DECLARED_TYPES_CACHE)
        # Start each test with a clean slate
        fmod._PENDING_MODULES.clear()
        fmod._SKIPPED_IMPORTS.clear()
        fmod._DECLARED_TYPES_CACHE.clear()
        yield
        fmod._L2_ADAPTER_FACTORY_REGISTRY.clear()
        fmod._L2_ADAPTER_FACTORY_REGISTRY.update(orig_reg)
        fmod._PENDING_MODULES.clear()
        fmod._PENDING_MODULES.extend(orig_pending)
        fmod._SKIPPED_IMPORTS.clear()
        fmod._SKIPPED_IMPORTS.update(orig_skipped)
        fmod._DECLARED_TYPES_CACHE.clear()
        fmod._DECLARED_TYPES_CACHE.update(orig_declared)

    # -- add_pending_module --

    def test_add_pending_module_appends(self):
        """Module path is appended to the pending list."""
        # First Party
        from lmcache.v1.distributed.l2_adapters.factory import (
            _PENDING_MODULES,
            add_pending_module,
        )

        add_pending_module("fake.mod.a")
        assert "fake.mod.a" in _PENDING_MODULES

    def test_add_pending_module_dedup(self):
        """Duplicate paths are not added twice."""
        # First Party
        from lmcache.v1.distributed.l2_adapters.factory import (
            _PENDING_MODULES,
            add_pending_module,
        )

        add_pending_module("fake.mod.b")
        add_pending_module("fake.mod.b")
        assert _PENDING_MODULES.count("fake.mod.b") == 1

    # -- ensure_adapter_loaded --

    def test_ensure_already_registered(self):
        """No import happens when name is already in the
        registry."""
        # First Party
        from lmcache.v1.distributed.l2_adapters.factory import (
            _L2_ADAPTER_FACTORY_REGISTRY,
            _PENDING_MODULES,
            ensure_adapter_loaded,
        )

        _L2_ADAPTER_FACTORY_REGISTRY["pre"] = lambda c, d: None
        _PENDING_MODULES.append("should.not.import")
        ensure_adapter_loaded("pre")
        # Pending list untouched
        assert "should.not.import" in _PENDING_MODULES

    def test_ensure_imports_until_found(self, monkeypatch):
        """Modules are imported one-by-one until the
        requested name appears in the registry."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        imported: list[str] = []

        def _fake_import(path):
            imported.append(path)
            if path == "mod_b":
                fmod._L2_ADAPTER_FACTORY_REGISTRY["lazy_b"] = lambda c, d: None

        monkeypatch.setattr("importlib.import_module", _fake_import)
        fmod._PENDING_MODULES.extend(["mod_a", "mod_b", "mod_c"])
        fmod.ensure_adapter_loaded("lazy_b")

        assert imported == ["mod_a", "mod_b"]
        # mod_c should remain pending
        assert "mod_c" in fmod._PENDING_MODULES

    def test_ensure_raises_last_import_error(self, monkeypatch):
        """When all pending modules fail, the last
        ImportError is raised."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        def _fail_import(path):
            raise ImportError(path)

        monkeypatch.setattr("importlib.import_module", _fail_import)
        fmod._PENDING_MODULES.extend(["bad_a", "bad_b"])

        with pytest.raises(ImportError, match="bad_b"):
            fmod.ensure_adapter_loaded("missing")

    def test_ensure_no_error_when_not_found_silently(self, monkeypatch):
        """When pending modules import OK but name is
        still missing, no error is raised (no last_err).
        """
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        monkeypatch.setattr("importlib.import_module", lambda p: None)
        fmod._PENDING_MODULES.extend(["ok_a", "ok_b"])

        # Should not raise
        fmod.ensure_adapter_loaded("nonexistent")

    # -- load_all_adapters --

    def test_load_all_adapters_imports_everything(self, monkeypatch):
        """All pending modules are imported."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        imported: list[str] = []
        monkeypatch.setattr(
            "importlib.import_module",
            lambda p: imported.append(p),
        )
        fmod._PENDING_MODULES.extend(["m1", "m2", "m3"])
        fmod.load_all_adapters()

        assert imported == ["m1", "m2", "m3"]
        assert len(fmod._PENDING_MODULES) == 0

    def test_load_all_adapters_skips_failures(self, monkeypatch):
        """Modules that fail to import are silently
        skipped."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        imported: list[str] = []

        def _selective_import(path):
            if path == "bad":
                raise ImportError(path)
            imported.append(path)

        monkeypatch.setattr("importlib.import_module", _selective_import)
        fmod._PENDING_MODULES.extend(["good1", "bad", "good2"])
        fmod.load_all_adapters()

        assert imported == ["good1", "good2"]
        assert len(fmod._PENDING_MODULES) == 0

    def test_listing_preserves_incompatible_adapter_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Selecting an adapter after help enumeration still exposes its error."""
        add_pending_module("broken_optional_adapter")
        monkeypatch.setattr(
            importlib,
            "import_module",
            Mock(side_effect=TypeError("Descriptors cannot be created directly")),
        )

        assert "mock" in get_all_registered_names()
        ensure_adapter_loaded("mock")
        with pytest.raises(TypeError, match="Descriptors cannot be created directly"):
            ensure_adapter_loaded("broken_optional_adapter")

    def test_listing_continues_after_incompatible_adapter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failed import does not hide later adapters on repeated enumeration."""
        add_pending_module("incompatible_adapter")
        add_pending_module("available_adapter")

        def import_adapter(name: str) -> types.ModuleType:
            if name == "incompatible_adapter":
                raise TypeError("incompatible protobuf")
            register_l2_adapter_factory("available_adapter", Mock())
            return types.ModuleType(name)

        monkeypatch.setattr(importlib, "import_module", import_adapter)

        names = get_all_registered_names()

        assert "available_adapter" in names
        assert names == sorted(names)
        assert get_all_registered_names() == names

    @pytest.mark.parametrize(
        "error_type", [RuntimeError, KeyboardInterrupt, SystemExit]
    )
    def test_listing_propagates_other_failures(
        self, monkeypatch: pytest.MonkeyPatch, error_type: type[BaseException]
    ) -> None:
        """Discovery does not suppress unrelated errors or process termination."""
        add_pending_module("failing_adapter")
        monkeypatch.setattr(
            importlib, "import_module", Mock(side_effect=error_type("import failed"))
        )

        with pytest.raises(error_type, match="import failed"):
            get_all_registered_names()

    # -- get_all_registered_names --

    def test_get_all_registered_names_sorted(self, monkeypatch):
        """Returns sorted list after loading all pending
        modules."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        def _register_import(path):
            fmod._L2_ADAPTER_FACTORY_REGISTRY[path] = lambda c, d: None

        monkeypatch.setattr("importlib.import_module", _register_import)
        fmod._PENDING_MODULES.extend(["z_mod", "a_mod"])

        names = fmod.get_all_registered_names()
        # Should contain at least the two we just added
        assert "z_mod" in names
        assert "a_mod" in names
        # Must be sorted
        assert names == sorted(names)

    def test_lazy_module_not_in_sys_modules(self, monkeypatch):
        """Pending modules are NOT in sys.modules until
        ensure_adapter_loaded triggers the import."""
        # Standard
        import sys

        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        sentinel = "test.lazy.sentinel.module"
        fmod._PENDING_MODULES.append(sentinel)
        assert sentinel not in sys.modules

        def _fake_import(path):
            mod = types.ModuleType(path)
            sys.modules[path] = mod
            fmod._L2_ADAPTER_FACTORY_REGISTRY["sentinel"] = lambda c, d: None

        monkeypatch.setattr("importlib.import_module", _fake_import)
        fmod.ensure_adapter_loaded("sentinel")
        assert sentinel in sys.modules
        # Cleanup
        sys.modules.pop(sentinel, None)


# =========================================================
# Tests: create_l2_adapter public API
# =========================================================


class TestCreateL2Adapter:
    """Tests for the public create_l2_adapter function."""

    def test_create_mock_adapter(self):
        """create_l2_adapter dispatches to MockL2Adapter."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import (
            create_l2_adapter,
        )
        from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
            MockL2Adapter,
        )

        config = MockL2AdapterConfig(
            max_size_gb=0.001,
            mock_bandwidth_gb=10.0,
        )
        adapter = create_l2_adapter(config)
        assert isinstance(adapter, MockL2Adapter)
        adapter.close()


# =========================================================
# Tests: NativePluginL2AdapterConfig factory
# =========================================================


class _FakeNativeConnector:
    """Minimal mock that satisfies the native connector
    interface check."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def event_fd(self):
        return -1

    def submit_batch_get(self, keys, memoryviews):
        return 0

    def submit_batch_set(self, keys, memoryviews):
        return 0

    def submit_batch_exists(self, keys):
        return 0

    def drain_completions(self):
        return []

    def close(self):
        pass


class _MissingMethodConnector:
    """Connector missing the 'close' method."""

    def event_fd(self):
        return -1

    def submit_batch_get(self, keys, memoryviews):
        return 0

    def submit_batch_set(self, keys, memoryviews):
        return 0

    def submit_batch_exists(self, keys):
        return 0

    def drain_completions(self):
        return []


class TestNativePluginFactory:
    """Tests for the native_plugin adapter factory."""

    def test_load_native_connector(self, monkeypatch):
        """Successfully load a native connector."""
        # First Party
        from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
            NativeConnectorL2Adapter,
        )
        from lmcache.v1.distributed.l2_adapters.native_plugin_l2_adapter import (
            NativePluginL2AdapterConfig,
        )

        fake_mod = types.ModuleType("fake_native_mod")
        fake_mod.FakeClient = _FakeNativeConnector  # type: ignore[attr-defined]
        monkeypatch.setattr(
            "importlib.import_module",
            lambda p: fake_mod,
        )

        cfg = NativePluginL2AdapterConfig(
            module_path="fake_native_mod",
            class_name="FakeClient",
            adapter_params={"host": "localhost"},
        )
        adapter = create_l2_adapter_from_registry(cfg)
        assert isinstance(adapter, NativeConnectorL2Adapter)
        adapter.close()

    def test_import_error_raises(self, monkeypatch):
        """ImportError propagates when module not found."""
        # First Party
        from lmcache.v1.distributed.l2_adapters.native_plugin_l2_adapter import (
            NativePluginL2AdapterConfig,
        )

        monkeypatch.setattr(
            "importlib.import_module",
            lambda p: (_ for _ in ()).throw(ImportError("no such module")),
        )
        cfg = NativePluginL2AdapterConfig(
            module_path="nonexistent",
            class_name="X",
        )
        with pytest.raises(ImportError, match="nonexistent"):
            create_l2_adapter_from_registry(cfg)

    def test_missing_class_raises(self, monkeypatch):
        """AttributeError when class not in module."""
        # First Party
        from lmcache.v1.distributed.l2_adapters.native_plugin_l2_adapter import (
            NativePluginL2AdapterConfig,
        )

        fake_mod = types.ModuleType("empty_mod")
        monkeypatch.setattr(
            "importlib.import_module",
            lambda p: fake_mod,
        )
        cfg = NativePluginL2AdapterConfig(
            module_path="empty_mod",
            class_name="NoSuchClass",
        )
        with pytest.raises(AttributeError, match="NoSuchClass"):
            create_l2_adapter_from_registry(cfg)

    def test_missing_method_raises(self, monkeypatch):
        """TypeError when connector is missing a required
        method."""
        # First Party
        from lmcache.v1.distributed.l2_adapters.native_plugin_l2_adapter import (
            NativePluginL2AdapterConfig,
        )

        fake_mod = types.ModuleType("incomplete_mod")
        fake_mod.Bad = _MissingMethodConnector  # type: ignore[attr-defined]
        monkeypatch.setattr(
            "importlib.import_module",
            lambda p: fake_mod,
        )
        cfg = NativePluginL2AdapterConfig(
            module_path="incomplete_mod",
            class_name="Bad",
        )
        with pytest.raises(TypeError, match="close"):
            create_l2_adapter_from_registry(cfg)

    def test_adapter_params_forwarded(self, monkeypatch):
        """adapter_params are forwarded as kwargs to the
        connector class."""
        # First Party
        from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
            NativeConnectorL2Adapter,
        )
        from lmcache.v1.distributed.l2_adapters.native_plugin_l2_adapter import (
            NativePluginL2AdapterConfig,
        )

        fake_mod = types.ModuleType("param_mod")
        fake_mod.Client = _FakeNativeConnector  # type: ignore[attr-defined]
        monkeypatch.setattr(
            "importlib.import_module",
            lambda p: fake_mod,
        )

        cfg = NativePluginL2AdapterConfig(
            module_path="param_mod",
            class_name="Client",
            adapter_params={"host": "myhost", "port": 42},
        )
        adapter = create_l2_adapter_from_registry(cfg)
        assert isinstance(adapter, NativeConnectorL2Adapter)
        adapter.close()

    def test_native_plugin_type_registered(self):
        """'native_plugin' config type should be
        registered."""
        # First Party
        from lmcache.v1.distributed.l2_adapters.native_plugin_l2_adapter import (
            NativePluginL2AdapterConfig,
        )

        cfg = NativePluginL2AdapterConfig(
            module_path="x",
            class_name="X",
        )
        name = get_type_name_for_config(cfg)
        assert name == "native_plugin"


# =========================================================
# Tests: FSNativeL2AdapterConfig factory
# =========================================================


class _FakeLMCacheFSClient:
    """Mock for lmcache.lmcache_fs.LMCacheFSClient."""

    def __init__(
        self,
        base_path,
        num_workers,
        relative_tmp_dir="",
        use_odirect=False,
        read_ahead_size=0,
    ):
        self.base_path = base_path
        self.num_workers = num_workers
        self.relative_tmp_dir = relative_tmp_dir
        self.use_odirect = use_odirect
        self.read_ahead_size = read_ahead_size
        self._efd = create_event_notifier()
        self._closed = False

    def event_fd(self):
        return self._efd.fileno()

    def submit_batch_get(self, keys, memoryviews):
        return 0

    def submit_batch_set(self, keys, memoryviews):
        return 0

    def submit_batch_exists(self, keys):
        return 0

    def drain_completions(self):
        return []

    def close(self):
        if not self._closed:
            self._closed = True
            self._efd.close()


class TestFSNativeAdapterFactory:
    """Tests for the fs_native adapter factory."""

    def test_factory_creates_adapter(self, monkeypatch):
        """Factory creates a NativeConnectorL2Adapter
        wrapping the FS client."""
        # First Party
        # Re-register so registry points to patched fn
        from lmcache.v1.distributed.l2_adapters.factory import (
            _L2_ADAPTER_FACTORY_REGISTRY,
        )
        from lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter import (
            FSNativeL2AdapterConfig,
        )
        from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
            NativeConnectorL2Adapter,
        )

        old = _L2_ADAPTER_FACTORY_REGISTRY["fs_native"]
        _L2_ADAPTER_FACTORY_REGISTRY["fs_native"] = _patched_fs_factory

        try:
            cfg = FSNativeL2AdapterConfig(
                base_path="/tmp/lmcache_test_factory",
                num_workers=2,
            )
            adapter = create_l2_adapter_from_registry(cfg)
            assert isinstance(adapter, NativeConnectorL2Adapter)
            adapter.close()
        finally:
            _L2_ADAPTER_FACTORY_REGISTRY["fs_native"] = old

    def test_factory_forwards_all_params(self, monkeypatch):
        """All config params are forwarded to the
        FS client constructor."""
        # First Party
        from lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter import (
            FSNativeL2AdapterConfig,
        )

        captured: dict = {}

        class _CaptureFSClient(_FakeLMCacheFSClient):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                captured["args"] = args
                captured["kwargs"] = kwargs

        # First Party
        from lmcache.v1.distributed.l2_adapters.factory import (
            _L2_ADAPTER_FACTORY_REGISTRY,
        )

        def _capture_factory(config, l1_memory_desc=None):
            assert isinstance(config, FSNativeL2AdapterConfig)
            client = _CaptureFSClient(
                config.base_path,
                config.num_workers,
                config.relative_tmp_dir,
                config.use_odirect,
                config.read_ahead_size or 0,
            )
            # First Party
            from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
                NativeConnectorL2Adapter,
            )

            return NativeConnectorL2Adapter(client, _MEMORY_TAGS)

        old = _L2_ADAPTER_FACTORY_REGISTRY["fs_native"]
        _L2_ADAPTER_FACTORY_REGISTRY["fs_native"] = _capture_factory

        try:
            cfg = FSNativeL2AdapterConfig(
                base_path="/data/kv",
                num_workers=8,
                relative_tmp_dir=".tmp",
                use_odirect=True,
                read_ahead_size=4096,
            )
            adapter = create_l2_adapter_from_registry(cfg)
            assert captured["args"] == (
                "/data/kv",
                8,
                ".tmp",
                True,
                4096,
            )
            adapter.close()
        finally:
            _L2_ADAPTER_FACTORY_REGISTRY["fs_native"] = old

    def test_factory_import_error_raises(self, monkeypatch):
        """RuntimeError raised when C++ FS extension is
        not available."""
        # First Party
        from lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter import (
            FSNativeL2AdapterConfig,
        )

        # Patch the actual factory to simulate missing
        # C++ extension
        def _broken_import(name, *args, **kwargs):
            if name == "lmcache.lmcache_fs":
                raise ImportError("no C++ FS extension")
            return _original_import(name, *args, **kwargs)

        # Standard
        import builtins

        _original_import = builtins.__import__
        monkeypatch.setattr(builtins, "__import__", _broken_import)

        cfg = FSNativeL2AdapterConfig(
            base_path="/tmp/test",
        )
        with pytest.raises(RuntimeError, match="C\\+\\+ FS"):
            create_l2_adapter_from_registry(cfg)

    def test_fs_native_type_registered(self):
        """'fs_native' config type should be
        registered."""
        # First Party
        from lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter import (
            FSNativeL2AdapterConfig,
        )

        cfg = FSNativeL2AdapterConfig(
            base_path="/tmp/test",
        )
        name = get_type_name_for_config(cfg)
        assert name == "fs_native"

    def test_fs_native_factory_registered(self):
        """'fs_native' factory should be callable via
        create_l2_adapter_from_registry (smoke test
        with RuntimeError from missing C++ ext)."""
        # First Party
        from lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter import (
            FSNativeL2AdapterConfig,
        )

        cfg = FSNativeL2AdapterConfig(
            base_path="/tmp/test_smoke",
        )
        # Without the C++ extension built, expect
        # RuntimeError
        try:
            adapter = create_l2_adapter_from_registry(cfg)
            adapter.close()
        except RuntimeError:
            pass  # Expected when C++ ext not built

    def test_read_ahead_size_none_becomes_zero(self, monkeypatch):
        """read_ahead_size=None should be passed as 0
        to the native client."""
        # First Party
        from lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter import (
            FSNativeL2AdapterConfig,
        )

        captured: dict = {}

        class _CaptureFSClient2(_FakeLMCacheFSClient):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                captured["read_ahead"] = args[4]

        # First Party
        from lmcache.v1.distributed.l2_adapters.factory import (
            _L2_ADAPTER_FACTORY_REGISTRY,
        )

        def _capture_factory2(config, l1_memory_desc=None):
            assert isinstance(config, FSNativeL2AdapterConfig)
            client = _CaptureFSClient2(
                config.base_path,
                config.num_workers,
                config.relative_tmp_dir,
                config.use_odirect,
                config.read_ahead_size or 0,
            )
            # First Party
            from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
                NativeConnectorL2Adapter,
            )

            return NativeConnectorL2Adapter(client, _MEMORY_TAGS)

        old = _L2_ADAPTER_FACTORY_REGISTRY["fs_native"]
        _L2_ADAPTER_FACTORY_REGISTRY["fs_native"] = _capture_factory2

        try:
            cfg = FSNativeL2AdapterConfig(
                base_path="/tmp/test_ra",
            )
            assert cfg.read_ahead_size is None
            adapter = create_l2_adapter_from_registry(cfg)
            assert captured["read_ahead"] == 0
            adapter.close()
        finally:
            _L2_ADAPTER_FACTORY_REGISTRY["fs_native"] = old


def _patched_fs_factory(config, l1_memory_desc=None):
    """Factory that uses _FakeLMCacheFSClient instead
    of the real C++ extension."""
    # First Party
    from lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter import (
        FSNativeL2AdapterConfig,
    )
    from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
        NativeConnectorL2Adapter,
    )

    assert isinstance(config, FSNativeL2AdapterConfig)
    client = _FakeLMCacheFSClient(
        config.base_path,
        config.num_workers,
        config.relative_tmp_dir,
        config.use_odirect,
        config.read_ahead_size or 0,
    )
    return NativeConnectorL2Adapter(client, _MEMORY_TAGS)


# =========================================================
# Tests: missing-dependency diagnostics
# (silent enumeration + unavailable_dependency_note)
# =========================================================

_ADAPTER_PKG = "lmcache.v1.distributed.l2_adapters"
_FS_MOD = _ADAPTER_PKG + ".fs_l2_adapter"
_S3_MOD = _ADAPTER_PKG + ".s3_l2_adapter"
_GDR_MOD = _ADAPTER_PKG + ".gdr_peer_l2_adapter"
_SAGEMAKER_MOD = _ADAPTER_PKG + ".sagemaker_hyperpod_l2_adapter"
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]


class _BlockDeps(importlib.abc.MetaPathFinder):
    """Pretend the given import roots are not installed."""

    def __init__(self, *roots: str) -> None:
        self._roots = roots

    def find_spec(self, fullname, path=None, target=None):
        for root in self._roots:
            if fullname == root or fullname.startswith(root + "."):
                raise ModuleNotFoundError(
                    "No module named %r" % fullname, name=fullname
                )
        return None


def _block_deps(monkeypatch, *roots: str) -> None:
    """Hide *roots* from the import system, cached modules included."""
    for root in roots:
        for cached in [m for m in sys.modules if m == root or m.startswith(root + ".")]:
            monkeypatch.delitem(sys.modules, cached)
    monkeypatch.setattr(sys, "meta_path", [_BlockDeps(*roots), *sys.meta_path])


def _rediscover_pending() -> None:
    """Re-run the package's pkgutil discovery (fills _PENDING_MODULES)."""
    # First Party
    from lmcache.v1.distributed.l2_adapters import factory as fmod

    pkg = importlib.import_module(_ADAPTER_PKG)
    for _finder, name, _ispkg in pkgutil.iter_modules(pkg.__path__):
        if name.endswith("_l2_adapter"):
            fmod.add_pending_module("%s.%s" % (_ADAPTER_PKG, name))


def _warning_records(caplog) -> list:
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


def _capture_factory_logs(monkeypatch, caplog, fmod) -> None:
    # The lmcache logger does not propagate, so caplog would see nothing.
    monkeypatch.setattr(fmod.logger, "handlers", [caplog.handler])
    caplog.set_level(logging.DEBUG, logger=fmod.logger.name)


def _missing(dep: str) -> ModuleNotFoundError:
    return ModuleNotFoundError("No module named %r" % dep, name=dep)


class TestUnavailableDependencyDiagnostics:
    """A skipped adapter import must explain itself on every CLI path,
    stay quiet during routine enumeration, and never misdiagnose a
    genuine typo as a missing dependency."""

    @pytest.fixture(autouse=True)
    def _isolate_diagnostics(self):
        """Snapshot/restore registries, pending list and both diagnostic
        globals around each test."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import config as cmod
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        orig_reg = fmod._L2_ADAPTER_FACTORY_REGISTRY.copy()
        orig_cfg = cmod._L2_ADAPTER_CONFIG_REGISTRY.copy()
        orig_pending = list(fmod._PENDING_MODULES)
        orig_skipped = dict(fmod._SKIPPED_IMPORTS)
        orig_declared = dict(fmod._DECLARED_TYPES_CACHE)
        fmod._PENDING_MODULES.clear()
        fmod._SKIPPED_IMPORTS.clear()
        fmod._DECLARED_TYPES_CACHE.clear()
        yield
        fmod._L2_ADAPTER_FACTORY_REGISTRY.clear()
        fmod._L2_ADAPTER_FACTORY_REGISTRY.update(orig_reg)
        cmod._L2_ADAPTER_CONFIG_REGISTRY.clear()
        cmod._L2_ADAPTER_CONFIG_REGISTRY.update(orig_cfg)
        fmod._PENDING_MODULES.clear()
        fmod._PENDING_MODULES.extend(orig_pending)
        fmod._SKIPPED_IMPORTS.clear()
        fmod._SKIPPED_IMPORTS.update(orig_skipped)
        fmod._DECLARED_TYPES_CACHE.clear()
        fmod._DECLARED_TYPES_CACHE.update(orig_declared)

    @staticmethod
    def _forget(monkeypatch, basename: str, type_name: str) -> None:
        """Make the next import of *basename* really re-execute."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import config as cmod
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        monkeypatch.delitem(
            sys.modules, "%s.%s" % (_ADAPTER_PKG, basename), raising=False
        )
        monkeypatch.delitem(fmod._L2_ADAPTER_FACTORY_REGISTRY, type_name, raising=False)
        monkeypatch.delitem(cmod._L2_ADAPTER_CONFIG_REGISTRY, type_name, raising=False)

    # -- T1: enumeration (--help / parser construction) is silent --

    def test_bulk_load_is_silent_for_missing_dep_and_typeerror(
        self, monkeypatch, caplog
    ):
        """Neither a missing dependency nor an incompatible module warns
        during bulk enumeration; TypeError stays pending."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        _capture_factory_logs(monkeypatch, caplog, fmod)
        # An already imported root is not a missing package: make sure the
        # dependency really looks absent, whatever earlier tests imported.
        monkeypatch.delitem(sys.modules, "aiofiles", raising=False)

        def _import(path):
            if path == "missing_dep_adapter":
                raise _missing("aiofiles")
            if path == "incompatible_adapter":
                raise TypeError("Descriptors cannot be created directly")
            return types.ModuleType(path)

        monkeypatch.setattr(importlib, "import_module", _import)
        fmod._PENDING_MODULES.extend(["missing_dep_adapter", "incompatible_adapter"])

        fmod.load_all_adapters()

        assert _warning_records(caplog) == []
        # re-append semantics preserved: explicit loading still raises it
        assert "incompatible_adapter" in fmod._PENDING_MODULES
        assert "missing_dep_adapter" in fmod._SKIPPED_IMPORTS
        assert "incompatible_adapter" not in fmod._SKIPPED_IMPORTS
        assert "pip install aiofiles" in fmod._SKIPPED_IMPORTS["missing_dep_adapter"]

    def test_parser_construction_with_missing_dep_emits_no_warning(
        self, monkeypatch, caplog
    ):
        """Real ``add_l2_adapters_args`` (what ``--help`` renders) stays
        quiet when an optional backend's dependency is absent."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod
        from lmcache.v1.distributed.l2_adapters.config import add_l2_adapters_args

        _capture_factory_logs(monkeypatch, caplog, fmod)
        self._forget(monkeypatch, "fs_l2_adapter", "fs")
        _block_deps(monkeypatch, "aiofiles")
        _rediscover_pending()

        parser = argparse.ArgumentParser(prog="lmcache_server")
        add_l2_adapters_args(parser)
        help_text = parser.format_help()

        assert "Supported adapters are:" in help_text
        assert _warning_records(caplog) == []
        assert _FS_MOD in fmod._SKIPPED_IMPORTS
        assert "fs" not in fmod._L2_ADAPTER_FACTORY_REGISTRY

    # -- T2: a genuine typo gets no note, text unchanged --

    def test_typo_gets_no_note_and_cli_text_is_unchanged(self):
        """An unrelated skipped module must not 'explain' a typo."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import config as cmod
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        fmod._record_skip(_FS_MOD, _missing("aiofiles"))
        args = argparse.Namespace(l2_adapter=['{"type": "fsss"}'])

        with pytest.raises(ValueError) as excinfo:
            cmod.parse_args_to_l2_adapters_config(args)

        known = ", ".join(sorted(cmod._L2_ADAPTER_CONFIG_REGISTRY)) or "(none)"
        assert str(excinfo.value) == (
            "--l2-adapter #1: unknown adapter type 'fsss'. Known: %s" % known
        )
        assert "Note:" not in str(excinfo.value)
        assert "aiofiles" not in str(excinfo.value)

    # -- T3: server path (pending drained) -> ValueError carries note --

    def test_server_path_valueerror_names_type_and_dependency(
        self, monkeypatch, caplog
    ):
        """``add_l2_adapters_args`` drains pending, so the note must ride
        on the ValueError the CLI raises afterwards."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import config as cmod
        from lmcache.v1.distributed.l2_adapters import factory as fmod
        from lmcache.v1.distributed.l2_adapters.config import add_l2_adapters_args

        _capture_factory_logs(monkeypatch, caplog, fmod)
        self._forget(monkeypatch, "fs_l2_adapter", "fs")
        _block_deps(monkeypatch, "aiofiles")
        _rediscover_pending()

        parser = argparse.ArgumentParser(prog="lmcache_server")
        add_l2_adapters_args(parser)
        args = parser.parse_args(
            ["--l2-adapter", '{"type":"fs","base_path":"/tmp/n8-l2"}']
        )

        with pytest.raises(ValueError) as excinfo:
            cmod.parse_args_to_l2_adapters_config(args)

        msg = str(excinfo.value)
        assert msg.startswith("--l2-adapter #1: unknown adapter type 'fs'. Known: ")
        assert "'fs'" in msg
        assert "fs_l2_adapter" in msg
        assert "aiofiles" in msg
        assert "pip install aiofiles" in msg
        assert "restart the process" in msg
        # only the associated module is listed, not every skipped module
        assert msg.count("failed to import") == 1
        assert msg.count(": No module named") == 1
        assert _warning_records(caplog) == []

    # -- T4: bench path (bare Namespace) -> ImportError enriched in place --

    def test_bench_path_importerror_is_enriched_in_place(self, monkeypatch):
        """``lmcache bench`` builds a bare Namespace, so pending is not
        drained and ``raise last_err`` is the exit: the note must be on
        that very exception, whose type/identity/.name are unchanged."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import config as cmod
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        self._forget(monkeypatch, "fs_l2_adapter", "fs")
        self._forget(monkeypatch, "s3_l2_adapter", "s3")
        _block_deps(monkeypatch, "aiofiles", "awscrt")
        # fs first, s3 last: last_err comes from an *unrelated* module
        fmod.add_pending_module(_FS_MOD)
        fmod.add_pending_module(_S3_MOD)

        ns = argparse.Namespace(l2_adapter=['{"type":"fs","base_path":"/tmp/n8-l2"}'])

        with pytest.raises(ImportError) as excinfo:
            cmod.parse_args_to_l2_adapters_config(ns)

        exc = excinfo.value
        assert not isinstance(exc, ValueError)
        # same object semantics: original message kept as prefix, .name kept
        assert exc.name == "awscrt"
        assert str(exc).startswith("No module named 'awscrt'")
        # CPython renders ImportError.msg when .name is set: both must agree,
        # otherwise the enriched text would never reach the user.
        assert exc.msg == exc.args[0]
        assert "'fs'" in str(exc)
        assert "fs_l2_adapter" in str(exc)
        assert "aiofiles" in str(exc)
        assert "restart the process" in str(exc)
        assert "s3_l2_adapter" not in str(exc)
        assert str(exc).count("Note: L2 adapter type") == 1

    # -- T5: at most one note per raise, no WARNING spam --

    def test_note_attached_once_per_raise_without_warning_spam(
        self, monkeypatch, caplog
    ):
        """Repeated lookups neither duplicate the note nor warn."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        _capture_factory_logs(monkeypatch, caplog, fmod)
        self._forget(monkeypatch, "fs_l2_adapter", "fs")
        _block_deps(monkeypatch, "aiofiles")
        fmod.add_pending_module(_FS_MOD)

        with pytest.raises(ImportError) as first:
            fmod.ensure_adapter_loaded("fs")
        assert str(first.value).count("Note: L2 adapter type") == 1

        # pending is drained now: no raise, no warning
        fmod.ensure_adapter_loaded("fs")

        # a re-added pending module (plugin / reconfiguration) raises again
        fmod.add_pending_module(_FS_MOD)
        with pytest.raises(ImportError) as second:
            fmod.ensure_adapter_loaded("fs")
        assert second.value is not first.value
        assert str(second.value).count("Note: L2 adapter type") == 1
        assert _warning_records(caplog) == []

    # -- T6: state hygiene, pop-on-success --

    def test_skip_record_dropped_when_module_later_imports(self, monkeypatch):
        """A module that failed and later imports must not keep reporting
        a stale missing dependency."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        attempts = []

        def _import(path):
            attempts.append(path)
            if len(attempts) == 1:
                raise _missing("aiofiles")
            fmod._L2_ADAPTER_FACTORY_REGISTRY["late"] = lambda c, d: None
            return types.ModuleType(path)

        monkeypatch.setattr(importlib, "import_module", _import)
        fmod.add_pending_module("late_adapter")

        with pytest.raises(ImportError):
            fmod.ensure_adapter_loaded("late")
        assert "late_adapter" in fmod._SKIPPED_IMPORTS

        fmod.add_pending_module("late_adapter")
        fmod.ensure_adapter_loaded("late")
        assert "late_adapter" not in fmod._SKIPPED_IMPORTS

    def test_bulk_success_drops_stale_skip(self, monkeypatch):
        """``load_all_adapters`` clears the record of a module that now
        imports successfully."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        fmod._SKIPPED_IMPORTS["ok_adapter"] = "No module named 'x'."
        monkeypatch.setattr(importlib, "import_module", lambda p: types.ModuleType(p))
        fmod.add_pending_module("ok_adapter")

        fmod.load_all_adapters()

        assert "ok_adapter" not in fmod._SKIPPED_IMPORTS

    # -- T7: non-str names are guarded --

    @pytest.mark.parametrize("bad", [5, True, 5.0, None, ["fs"], {"a": 1}])
    def test_non_str_name_yields_empty_note(self, bad):
        """The CLI only rejects None, so other non-str types reach the
        note helper and must not raise AttributeError."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        fmod._record_skip(_FS_MOD, _missing("aiofiles"))
        assert fmod.unavailable_dependency_note(bad) == ""

    def test_non_str_type_still_raises_plain_valueerror(self):
        """A non-str 'type' keeps the original ValueError, without note."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import config as cmod
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        fmod._record_skip(_FS_MOD, _missing("aiofiles"))
        args = argparse.Namespace(l2_adapter=['{"type": 5}'])

        with pytest.raises(ValueError) as excinfo:
            cmod.parse_args_to_l2_adapters_config(args)

        assert "unknown adapter type 5" in str(excinfo.value)
        assert "Note:" not in str(excinfo.value)

    # -- T8: install hints use repo facts, never invented pip targets --

    @pytest.mark.parametrize(
        "name,expected,forbidden",
        [
            (
                "google.cloud.bigtable",
                "google-cloud-bigtable",
                "pip install google",
            ),
            ("google", "google-cloud-bigtable", "pip install google"),
            ("nixl", "pip install lmcache[nixl]", "lmcache[valkey]"),
            (
                "glide_sync",
                "Install the distribution providing 'glide_sync'",
                "pip install glide_sync",
            ),
            (
                "lmcache.lmcache_native",
                "rebuild/reinstall LMCache",
                "pip install lmcache.lmcache_native",
            ),
            ("aiofiles", "pip install aiofiles", ""),
            ("awscrt", "core LMCache requirement", ""),
        ],
    )
    def test_install_hint_uses_repo_facts(self, monkeypatch, name, expected, forbidden):
        """Hints name real distributions/extras; a namespace package is
        never turned into ``pip install google``."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        # "already imported" would mean "not a missing package"
        monkeypatch.delitem(sys.modules, name.split(".")[0], raising=False)
        hint = fmod._classify_and_hint(_missing(name))
        assert expected in hint
        if forbidden:
            assert forbidden not in hint

    def test_hint_tables_match_repo_requirements(self):
        """Drift watchdog: every named distribution/extra really exists in
        this repository's requirements."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        common = (_REPO_ROOT / "requirements" / "common.txt").read_text()
        core_lines = {
            line.split("#")[0].strip() for line in common.splitlines() if line.strip()
        }
        for dist in fmod._CORE_DEP_ROOTS.values():
            assert dist in core_lines
        for root, extra in fmod._EXTRA_ROOTS.items():
            assert extra.startswith("lmcache[") and extra.endswith("]")
            extra_name = extra[len("lmcache[") : -1]
            req = _REPO_ROOT / "requirements" / ("%s.txt" % extra_name)
            assert req.is_file(), "invented extra: %s" % extra
            assert root in req.read_text()

    # -- T9: not every ImportError is a missing package --

    @pytest.mark.parametrize(
        "exc",
        [
            ImportError("cannot import name 'X' from 'json'", name="json"),
            ImportError("backend explicitly disabled"),
            ModuleNotFoundError("No module named 'pytest'", name="pytest"),
        ],
    )
    def test_non_missing_importerror_gets_no_install_hint(self, exc):
        """Circular/from-import failures, explicit raises and already
        imported roots are not 'missing package' cases."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        assert "json" in sys.modules and "pytest" in sys.modules
        assert fmod._classify_and_hint(exc) == ""

    def test_recorded_skip_claims_nothing_for_import_failure(self):
        """The recorded text of a non-missing ImportError carries no pip
        advice and no 'missing dependency' claim."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        fmod._record_skip(
            "circular_adapter",
            ImportError("cannot import name 'X' from 'json'", name="json"),
        )
        text = fmod._SKIPPED_IMPORTS["circular_adapter"]
        assert text.startswith("cannot import name 'X' from 'json'")
        assert "pip install" not in text
        assert "missing dependency" not in text

    # -- T10: AST association is exact (no basename false positives) --

    @pytest.mark.parametrize(
        "name,has_note",
        [
            ("fs", True),
            ("p2p_gdr", True),
            ("sagemaker-hyperpod", True),
            ("gdr_peer", False),
            ("sagemaker_hyperpod", False),
            ("fsss", False),
            ("FSS", False),
            ("disk", False),
            ("redis", False),
        ],
    )
    def test_note_only_for_declared_type_names(self, name, has_note):
        """Module basenames (``gdr_peer``, ``sagemaker_hyperpod``) are not
        type names and must not be 'explained' by a missing dependency."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        for mod, dep in (
            (_FS_MOD, "aiofiles"),
            (_GDR_MOD, "nixl"),
            (_SAGEMAKER_MOD, "boto3"),
        ):
            fmod._record_skip(mod, _missing(dep))

        note = fmod.unavailable_dependency_note(name)

        assert bool(note) is has_note
        if has_note:
            assert repr(name) in note
            assert "restart the process" in note
            assert note.count("failed to import") == 1

    def test_ast_extracts_literal_declarations(self):
        """The declared names come from the source, not from the module
        basename (``gdr_peer_l2_adapter`` registers ``p2p_gdr``)."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        assert fmod._declared_types(_FS_MOD) == ("fs",)
        assert fmod._declared_types(_GDR_MOD) == ("p2p_gdr",)
        assert fmod._declared_types(_SAGEMAKER_MOD) == ("sagemaker-hyperpod",)

    @pytest.mark.parametrize(
        "basename,type_name",
        [
            ("mock_l2_adapter", "mock"),
            ("plugin_l2_adapter", "plugin"),
            ("native_plugin_l2_adapter", "native_plugin"),
        ],
    )
    def test_ast_matches_real_registrations(self, monkeypatch, basename, type_name):
        """Drift watchdog: for importable built-ins the AST-extracted names
        must match what the module really registers.  A move to dynamic
        registration turns this red instead of silently losing notes."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        mod_path = "%s.%s" % (_ADAPTER_PKG, basename)
        # Drop the cached module and its registrations so the import really
        # re-executes (register_* rejects duplicate names).
        self._forget(monkeypatch, basename, type_name)
        importlib.import_module(mod_path)

        declared = fmod._declared_types(mod_path)
        assert type_name in declared
        assert type_name in fmod._L2_ADAPTER_FACTORY_REGISTRY

    # -- T11: unknowable source -> no note, no new exception --

    def test_unknowable_source_yields_no_note(self, monkeypatch, tmp_path):
        """No .py origin, failing find_spec, unparsable source or dynamic
        registration all yield an empty note (never a guess)."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        fmod._record_skip(_FS_MOD, _missing("aiofiles"))

        # (a) frozen / zipapp / .pyc-only module: no source origin
        no_origin = importlib.machinery.ModuleSpec(_FS_MOD, None, origin=None)
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: no_origin)
        assert fmod.unavailable_dependency_note("fs") == ""
        fmod._DECLARED_TYPES_CACHE.clear()

        # (b) find_spec itself fails
        def _boom(name):
            raise _missing("parent_pkg")

        monkeypatch.setattr(importlib.util, "find_spec", _boom)
        assert fmod.unavailable_dependency_note("fs") == ""
        fmod._DECLARED_TYPES_CACHE.clear()

        # (c) source exists but does not parse
        bad = tmp_path / "bad_l2_adapter.py"
        bad.write_text("def broken(:\n")
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name: importlib.util.spec_from_file_location(name, str(bad)),
        )
        assert fmod.unavailable_dependency_note("fs") == ""
        fmod._DECLARED_TYPES_CACHE.clear()

        # (d) registration with a non-literal name (dynamic/plugin style)
        dyn = tmp_path / "dyn_l2_adapter.py"
        dyn.write_text("name = 'fs'\nregister_l2_adapter_type(name, object)\n")
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name: importlib.util.spec_from_file_location(name, str(dyn)),
        )
        assert fmod.unavailable_dependency_note("fs") == ""

    def test_note_is_diagnostics_only(self):
        """The helper never logs and never touches the registries."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import factory as fmod

        fmod._record_skip(_FS_MOD, _missing("aiofiles"))
        reg_before = dict(fmod._L2_ADAPTER_FACTORY_REGISTRY)
        pending_before = list(fmod._PENDING_MODULES)

        note = fmod.unavailable_dependency_note("fs")

        assert note
        assert dict(fmod._L2_ADAPTER_FACTORY_REGISTRY) == reg_before
        assert list(fmod._PENDING_MODULES) == pending_before
