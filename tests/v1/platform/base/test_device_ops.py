# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the unified ``DeviceOps`` abstraction and spec-based resolution.

These tests are the acceptance gate for the DeviceOps hierarchy.  They stay
platform-agnostic by exercising the torch baseline, the ``DeviceSpec``
dispatch, the package-level ``device_ops`` singleton, and instance-level ``bind_native``
while using the device-independent native module for shared enums.
"""

# Standard
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock
import importlib
import inspect

# Third Party
import pytest
import torch

# First Party
from lmcache import device_ops, torch_dev, torch_device_type
from lmcache.v1.common.ops_types import (
    BatchStep,
    KernelGroupSpec,
    LaunchVar,
    PageBufferShapeDesc,
    StagingCopy,
)
from lmcache.v1.platform import resolve_device_ops
from lmcache.v1.platform.base.device_ops import DeviceOps
from lmcache.v1.platform.base.device_spec import DeviceSpec
from lmcache.v1.platform.devices.cpu.device_ops import CpuDeviceOps
import lmcache.lmcache_native as lmcache_native
import lmcache.v1.platform as platform_pkg

# Derive op names from the class body: regular instance-method functions,
# excluding infrastructure helpers.
_OP_NAMES: tuple[str, ...] = tuple(
    sorted(
        name
        for name, member in vars(DeviceOps).items()
        if not name.startswith("_")
        and name not in ("ensure_native", "bind_native")
        and inspect.isfunction(member)
    )
)


@pytest.fixture
def isolated_registry() -> Any:
    """Snapshot the device-spec table so tests can install fakes safely."""
    saved_backends = dict(platform_pkg._DEVICE_REGISTRY)
    saved_device_types = dict(platform_pkg._DEVICE_TYPE_REGISTRY)
    # Resolution is cached per device type, so fakes need a cold cache and
    # must not leak their specs into later tests.
    platform_pkg._resolve_device_spec.cache_clear()
    try:
        yield saved_backends, saved_device_types
    finally:
        platform_pkg._DEVICE_REGISTRY.clear()
        platform_pkg._DEVICE_REGISTRY.update(saved_backends)
        platform_pkg._DEVICE_TYPE_REGISTRY.clear()
        platform_pkg._DEVICE_TYPE_REGISTRY.update(saved_device_types)
        platform_pkg._resolve_device_spec.cache_clear()


# -- Contract --------------------------------------------------------------


def test_synchronize_follows_tensor_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU skips synchronization; CUDA uses the tensor's device index."""
    synchronize = MagicMock()
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    for device in ("cpu", "cuda:1", "cpu"):
        platform_pkg.synchronize_device(torch.device(device))
    synchronize.assert_called_once_with(torch.device("cuda:1"))


def test_base_class_declares_every_op_as_instance_method() -> None:
    """DeviceOps declares every op as a real instance method."""
    ops = DeviceOps()
    for name in _OP_NAMES:
        bound = getattr(ops, name)
        assert callable(bound), name
        # Must be declared on the class body
        assert name in vars(DeviceOps), (
            f"{name} is not declared on the DeviceOps class body"
        )


def test_preopen_ipc_mapping_defaults_to_storage_import() -> None:
    """A backend without native preopen lets PyTorch import storage directly."""
    assert DeviceOps().preopen_ipc_mapping(0, b"handle") is None


def test_base_class_has_python_fallback_types() -> None:
    """DeviceOps exposes the shared/native types it owns."""
    assert DeviceOps.PageBufferShapeDesc is PageBufferShapeDesc
    assert DeviceOps.StagingCopy is StagingCopy
    assert DeviceOps.LaunchVar is LaunchVar
    assert DeviceOps.BatchStep is BatchStep
    assert DeviceOps.KernelGroupSpec is KernelGroupSpec


def test_shape_desc_accepts_dynamic_dtype_attr() -> None:
    """The shared shape descriptor accepts the dtype side-channel."""
    # Third Party
    import torch

    shape_desc = DeviceOps.PageBufferShapeDesc()
    shape_desc.dtype = torch.bfloat16

    assert getattr(shape_desc, "dtype", None) == torch.bfloat16


def test_every_registered_device_has_all_ops(isolated_registry: Any) -> None:
    """Each discovered DeviceSpec resolves an ops instance with all ops."""
    backend_registry, _ = isolated_registry
    for backend_name, spec in backend_registry.items():
        ops = spec.ops_cls()
        for name in _OP_NAMES:
            assert callable(getattr(ops, name)), (backend_name, name)


# -- Dispatch (MRO) --------------------------------------------------------


# -- bind_native -----------------------------------------------------------


class _FakeNativeModule:
    """Stand-in compiled module: a couple of real ops + a non-OPS symbol."""

    @staticmethod
    def multi_layer_kv_transfer(*a: Any, **k: Any) -> str:
        return "native-mlt"

    @staticmethod
    def calculate_cdf(*a: Any, **k: Any) -> str:
        return "native-cdf"

    @staticmethod
    def not_in_ops(*a: Any, **k: Any) -> str:
        return "ignored"


def test_bind_native_shadows_baseline_for_present_ops() -> None:
    """bind_native rebinds ops found in the module on that instance only."""
    ops = DeviceOps()
    ops.bind_native(_FakeNativeModule())

    assert ops.multi_layer_kv_transfer() == "native-mlt"  # type: ignore[call-arg]
    assert ops.calculate_cdf(None, 0) == "native-cdf"  # type: ignore[call-arg]

    # Other instances still see the torch baseline.
    other = DeviceOps()
    assert other.multi_layer_kv_transfer is not ops.multi_layer_kv_transfer  # type: ignore[attr-defined]


def test_bind_native_discovers_all_public_symbols() -> None:
    """bind_native auto-discovers all public symbols from the native module."""
    ops = DeviceOps()
    ops.bind_native(_FakeNativeModule())
    # Extra symbols on the module are now bound (auto-discovery).
    assert "not_in_ops" in vars(ops)


def test_bind_native_rebinds_types() -> None:
    """bind_native updates type instance attributes from the module."""

    class FakeTypes:
        class TransferDirection:
            pass

        class EngineKVFormat:
            pass

    ops = DeviceOps()
    ops.bind_native(FakeTypes())

    assert ops.TransferDirection is FakeTypes.TransferDirection
    assert ops.EngineKVFormat is FakeTypes.EngineKVFormat
    assert ops.GPUKVFormat is FakeTypes.EngineKVFormat  # alias


# -- Package export --------------------------------------------------------


def test_package_exports_resolved_device_ops() -> None:
    """The package exports the resolved DeviceOps singleton directly."""
    assert device_ops is resolve_device_ops(torch_device_type)
    for name in _OP_NAMES:
        assert hasattr(device_ops, name), f"device_ops missing {name}"
        assert callable(getattr(device_ops, name))
    assert hasattr(device_ops, "PageBufferShapeDesc")

    native_only_names = (
        "TransferDirection",
        "EngineKVFormat",
        "GPUKVFormat",
        "is_cross_layer",
        "is_kv_list",
        "is_layer_list",
        "is_mla",
    )
    for name in native_only_names:
        assert not hasattr(device_ops, name)


def test_legacy_ops_module_is_absent() -> None:
    """The removed generic native-module name is no longer importable."""
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("lmcache." + "c" + "_ops")


# -- DeviceSpec resolution -------------------------------------------------


def test_cpu_and_empty_string_resolve_to_expected_ops_classes() -> None:
    """``cpu`` resolves via CpuDeviceSpec; ``""`` uses the bare fallback."""
    assert type(resolve_device_ops("cpu")) is CpuDeviceOps
    assert type(resolve_device_ops("")) is DeviceOps


def test_resolve_device_ops_returns_cached_singleton() -> None:
    """Two lookups for the same device_type return the same instance."""
    a = resolve_device_ops("cpu")
    b = resolve_device_ops("cpu")
    assert a is b
    assert isinstance(a, CpuDeviceOps)


def test_cpu_without_registered_spec_falls_back_to_base_device_ops(
    isolated_registry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend_registry, device_type_registry = isolated_registry
    backend_table = {k: v for k, v in backend_registry.items() if k != "cpu"}
    device_type_table = {k: v for k, v in device_type_registry.items() if k != "cpu"}
    monkeypatch.setattr(platform_pkg, "_DEVICE_REGISTRY", backend_table)
    monkeypatch.setattr(platform_pkg, "_DEVICE_TYPE_REGISTRY", device_type_table)
    assert type(resolve_device_ops("cpu")) is DeviceOps


@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"Requires available {torch_device_type} runtime",
)
def test_unregistered_accelerator_fails_fast(
    isolated_registry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A requested accelerator with no registered class is a hard error."""
    backend_registry, device_type_registry = isolated_registry
    backend_table = {
        k: v for k, v in backend_registry.items() if k != torch_device_type
    }
    device_type_table = {
        k: v for k, v in device_type_registry.items() if k != torch_device_type
    }
    monkeypatch.setattr(platform_pkg, "_DEVICE_REGISTRY", backend_table)
    monkeypatch.setattr(platform_pkg, "_DEVICE_TYPE_REGISTRY", device_type_table)
    with pytest.raises(
        RuntimeError,
        match="refusing to silently fall back to the torch baseline",
    ):
        resolve_device_ops(torch_device_type)


def test_unknown_accelerator_fails_fast_without_registry_edits() -> None:
    with pytest.raises(
        RuntimeError,
        match="refusing to silently fall back to the torch baseline",
    ):
        resolve_device_ops("definitely-not-a-real-device")


def test_new_device_needs_zero_resolver_edits(
    isolated_registry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scalability: a fresh DeviceSpec resolves with no resolver change."""

    class DummyDeviceOps(DeviceOps):
        device_type = "dummy"

    class DummyDeviceSpec(DeviceSpec):
        @property
        def device_type(self) -> str:
            return "dummy"

        @property
        def ops_cls(self) -> "type[DeviceOps]":
            return DummyDeviceOps

    backend_registry, device_type_registry = isolated_registry
    dummy_spec = DummyDeviceSpec()
    monkeypatch.setattr(
        platform_pkg,
        "_DEVICE_REGISTRY",
        {**backend_registry, "dummy": dummy_spec},
    )
    monkeypatch.setattr(
        platform_pkg,
        "_DEVICE_TYPE_REGISTRY",
        {**device_type_registry, "dummy": (dummy_spec,)},
    )
    assert type(resolve_device_ops("dummy")) is DummyDeviceOps


def test_shared_device_type_auto_selects_once(
    isolated_registry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Backends sharing a device type are probed once, not on every lookup."""
    probed: list[str] = []

    class SharedDeviceOps(DeviceOps):
        device_type = "shared"

    class SharedDeviceSpec(DeviceSpec):
        def __init__(self, backend_name: str, available: bool) -> None:
            self._backend_name = backend_name
            self._available = available

        @property
        def device_type(self) -> str:
            return "shared"

        @property
        def backend_name(self) -> str:
            return self._backend_name

        @property
        def ops_cls(self) -> "type[DeviceOps]":
            return SharedDeviceOps

        def is_available(self) -> bool:
            probed.append(self._backend_name)
            return self._available

    backend_registry, device_type_registry = isolated_registry
    vendor_a = SharedDeviceSpec("vendor-a", available=True)
    vendor_b = SharedDeviceSpec("vendor-b", available=False)
    monkeypatch.delenv("LMCACHE_DEVICE_BACKEND", raising=False)
    monkeypatch.setattr(
        platform_pkg,
        "_DEVICE_REGISTRY",
        {**backend_registry, "vendor-a": vendor_a, "vendor-b": vendor_b},
    )
    monkeypatch.setattr(
        platform_pkg,
        "_DEVICE_TYPE_REGISTRY",
        {**device_type_registry, "shared": (vendor_a, vendor_b)},
    )

    ops = resolve_device_ops("shared")
    for _ in range(3):
        assert resolve_device_ops("shared") is ops
    assert ops is vendor_a.get_ops()
    assert sorted(probed) == ["vendor-a", "vendor-b"]


def test_portable_2d_copy_moves_rows_that_straddle_a_host_boundary() -> None:
    """The portable strided copy moves ``width`` bytes of every row, also of
    rows that straddle a ``host_buffer_alignment`` boundary of the host side,
    and leaves the bytes between rows alone."""
    rows, src_pitch, dst_pitch, width = 16, 24, 40, 20
    src = torch.arange(rows * src_pitch, dtype=torch.uint8)
    dst = torch.zeros(rows * dst_pitch, dtype=torch.uint8)

    DeviceOps().lmcache_memcpy_2d_async(
        dst.data_ptr() + 8,
        dst_pitch,
        src.data_ptr() + 2,
        src_pitch,
        width,
        rows,
        lmcache_native.TransferDirection.H2D,
        2,
        32,
    )

    out = dst.view(rows, dst_pitch)
    assert torch.equal(
        out[:, 8 : 8 + width], src.view(rows, src_pitch)[:, 2 : 2 + width]
    )
    assert not out[:, :8].any() and not out[:, 8 + width :].any()


def test_strided_copy_is_reported_only_when_a_backend_provides_one() -> None:
    """The portable row-by-row 2-D copy is not a strided copy; a backend's
    own version, or one bound from its native module, is."""

    class WithOwnCopy(DeviceOps):
        def lmcache_memcpy_2d_async(self, *args: Any, **kwargs: Any) -> None:
            return None

    native = ModuleType("fake_native")
    native.lmcache_memcpy_2d_async = lambda *args: None  # type: ignore[attr-defined]
    bound = DeviceOps()
    bound.bind_native(native)

    assert not DeviceOps().has_strided_copy()
    assert WithOwnCopy().has_strided_copy()
    assert bound.has_strided_copy()
