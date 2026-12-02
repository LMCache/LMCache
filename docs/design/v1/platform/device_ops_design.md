# Design: Unified Device Ops via `DeviceOps` Abstraction

---

## 1. Goal

Unify the per-device **ops** (callable ops plus shared types, exposed through
`lmcache.device_ops`) behind a single `DeviceOps` abstraction in
`lmcache/v1/platform/`, alongside the existing device abstractions
(`DeviceIPCWrapper`, `PinMemoryBackend`, `BaseCacheContext`).

**The torch reference implementation moves *into* `DeviceOps`.** The base class
*is* the CPU/torch backend — `python_ops_fallback.py` is
**deprecated entirely**, its logic migrated into the platform package. Every
device (CUDA, XPU, MUSA, HPU) is a `DeviceOps` subclass that overrides only
what it accelerates and inherits the torch baseline for everything else.

---

## 2. What exists today

| Concern | Mechanism | Location |
|---------|-----------|----------|
| Compiled CUDA ops | `PYBIND11_MODULE(cuda_ops)` — CUDA/HIP native kernels loaded only by `CudaDeviceOps` | `csrc/cuda/pybind.cpp` |
| Compiled SYCL ops | `PYBIND11_MODULE(xpu_ops)` — 12 ops + 2 enums (+`GPUKVFormat`); **24 ops fall back to torch** | `csrc/sycl/pybind_sycl.cpp` |
| Compiled Ascend ops | `PYBIND11_MODULE(npu_ops)` — MP block-transfer host layer, stream recorders and pinned allocation, loaded only by `NpuDeviceOps`; takes the plan types `lmcache_native` registers instead of defining copies | `csrc/ascend/pybind.cpp` |
| Torch/CPU reference | `torch_ops.py` — 36 ops (migrated from former `python_ops_fallback.py`) | `lmcache/v1/platform/torch_ops.py` |
| Shared types | `lmcache_native` owns `TransferDirection`, `EngineKVFormat`, `PageBufferShapeDesc`, `StagingCopy`, `LaunchVar`, `BatchStep`, `KernelGroupSpec`; `ops_types.py` re-exports them and adds `set_shape_desc_dtype` fallback glue | `csrc/lmcache_native/pybind.cpp`, `lmcache/v1/common/ops_types.py` |
| MUSA ops | Python override: 1 native op, rest inherited | `lmcache/v1/platform/devices/musa/device_ops.py` |
| Ascend NPU ops | Binds `lmcache.npu_ops` and initializes the NPU runtime on demand before Host allocation | `lmcache/v1/platform/devices/npu/device_ops.py` |
| HPU ops | None — uses torch baseline entirely | (via `DeviceOps` inheritance) |
| Runtime selection | `device_ops = resolve_device_ops(torch_device_type)` | `lmcache/__init__.py` |
| Device detection | `_device_detect.py`: registry, torch device probe, `current_device_spec` | `lmcache/v1/platform/_device_detect.py` |
| Build selection | `BuildProfile` subclasses auto-discovered | `setup_extensions/build_profiles/` |
| Device services registry | `DeviceIPCWrapper`/`PinMemoryBackend`/`BaseCacheContext` auto-discovered by `device_type` | `lmcache/v1/platform/` |

---

## 3. The `DeviceOps` Abstraction

### 3.1 The dispatch model

Plain instance methods + inheritance:

- The base defines every op as an **explicit instance method**. Portable ops
  delegate to `torch_ops`; device-only capabilities fail explicitly in the
  base class.
- A subclass overrides only what it accelerates with a normal method; everything
  else inherits the baseline via MRO.
- Whole-module backends (CUDA, XPU) call `self.bind_native(module)` in
  `ensure_native()` — native callables shadow the baseline as instance attrs.
  Partial backends (XPU: 12 SYCL + 24 torch) shadow only what they ship.
  Focused backends (MUSA) override individual methods directly.
- Raw-pointer tensor construction is resolved through
  `DeviceOps.tensor_from_ptr()`. CPU, CUDA, MUSA, and NPU override that method,
  so adding another pointer-capable device does not change the central
  `_tensor_from_ptr()` entry point.

The one-line base methods are intentional boilerplate: they keep the contract
visible to type-checkers and IDEs, and `bind_native` shadows them at instance
level when a native op exists.

Wrappers that rebuild storage from a byte handle can use
`platform.torch_ops.ipc.preopen_ipc_mapping(device_type, device_index, handle)`
to hold a mapping through storage reconstruction. The helper resolves the
device's `DeviceOps` and calls its `preopen_ipc_mapping()` method. The method
defaults to `None`, and a backend may override it with a native implementation.
The wrapper parses its own handle, rebuilds its storage, and closes the temporary
mapping on success or failure.

NPU Host allocation needs runtime initialization before the native call, even
when L1 is allocated before a transfer channel is created. `NpuDeviceOps`
therefore installs its allocation wrapper **after** `bind_native`, without
changing the caller's selected device. It forwards `size` and `flags` unchanged
and propagates initialization and native allocation errors. The in-tree
Ascend extension allocates pure ACL Host memory; the communication backend
owns its registration. No initialization is performed merely by binding the ops.

The NPU platform also provides `acl_context.py` for borrowed thread-context
scopes. It lazily loads CANN's official `acl` Python package, checks return
codes and preserves the calling thread's context without owning it. The
scope and its tests live in LMCache and have no HIXL binding dependency.
See [the NPU backend design](devices/npu/README.md).


Note: LMCache DeviceOps is currently stateless and follows a strict one-device-per-process model—making classmethod/staticmethod a natural fit—but instancemethod is selected instead for now. This design choice balances two objectives: aligning with the current LMCache coding style and ensuring architectural flexibility for potential stateful operations in the future.

### 3.2 Base class — contract + torch baseline

`lmcache/v1/platform/base_device_ops.py`:

```python
from __future__ import annotations
from typing import TYPE_CHECKING, ClassVar
import inspect

from lmcache.v1.common import ops_types
from lmcache.v1.platform import torch_ops
from lmcache.v1.common.ops_types import (
    BatchStep, EngineKVFormat, KernelGroupSpec, LaunchVar,
    PageBufferShapeDesc, StagingCopy, TransferDirection, set_shape_desc_dtype,
)

class DeviceOps:
    """Strategy base: per-device ops resolved via normal instance MRO."""

    device_type: ClassVar[str] = ""        # base is unregistered

    # Shared types as class attributes for package-level access.
    TransferDirection = TransferDirection
    EngineKVFormat = EngineKVFormat
    GPUKVFormat = EngineKVFormat            # back-compat alias
    PageBufferShapeDesc = PageBufferShapeDesc
    StagingCopy = StagingCopy
    LaunchVar = LaunchVar
    BatchStep = BatchStep
    KernelGroupSpec = KernelGroupSpec
    set_shape_desc_dtype = staticmethod(set_shape_desc_dtype)

    def __init__(self) -> None:
        self._native_bound: bool = False

    def ensure_native(self) -> None:
        """Subclasses override to import compiled module + call bind_native.
        Base is a no-op (pure torch). Guarded by _native_bound."""

    def bind_native(self, module: object) -> None:
        """Rebind ops and types on *self* from a compiled native module.
        Walks vars(DeviceOps): functions -> instance callables,
        types -> instance type aliases. Class body is the SSOT."""
        for name, member in vars(DeviceOps).items():
            if name.startswith("_") or name == "ensure_native":
                continue
            native_sym = getattr(module, name, None)
            if native_sym is None:
                continue
            if isinstance(member, type):
                setattr(self, name, native_sym)
            elif callable(member):
                setattr(self, name, native_sym)
        ekf = getattr(module, "EngineKVFormat", None)
        if ekf is not None:
            self.GPUKVFormat = ekf  # alias -> native EngineKVFormat

    # --- 36 instance methods delegating to the torch baseline ---
    def multi_layer_kv_transfer(self, *a, **k):
        return torch_ops.multi_layer_kv_transfer(*a, **k)
    def alloc_pinned_ptr(self, size, device_id=0):
        return torch_ops.alloc_pinned_ptr(size, device_id)
    # ... (one per op, 36 total)
```

### 3.3 Key design decisions

- **No `OPS` constant.** Op names are derived dynamically from the class body
  via `inspect.isfunction(member)`, excluding `_`-prefixed names and
  infrastructure methods (`ensure_native`, `bind_native`). This keeps the class
  body as the single source of truth — add a method and it is automatically
  part of the contract and eligible for native rebinding.

- **`bind_native` is public** so subclasses call `self.bind_native(module)` in
  their `ensure_native()` override. It sets native callables and types as
  instance attributes, shadowing the class methods for that instance only.

- **`ensure_native` is lazy**, called once by `DeviceSpec.get_ops()` when the
  singleton is first created. The `_native_bound` guard prevents repeated
  import attempts.

- **Pointer reconstruction uses the existing device registry.** The generic
  torch entry point normalizes the device and calls
  `resolve_device_ops(device.type).tensor_from_ptr(...)`. There is no second
  device-name registry or `if/elif` dispatch table to keep synchronized.

- **Tensor-to-pointer conversion lives in the platform.** The CUDA/ROCm, XPU
  and Ascend block kernels take addresses: a device tensor of per-layer base
  addresses, chunk addresses as `list[int]` and a device block-ID tensor, at
  most four chunks per launch, with host chunks pinned. Engine-driven
  `gather_paged_kv_to_cpu` / `scatter_cpu_to_paged_kv` keep tensors and call
  `transfer_with_address_kernel` (`platform/native_block_transfer.py`) for
  those kernels. It builds the operands, splits the launches, pins or stages
  unpinned chunks, and synchronizes only when it had to pin or stage.

### 3.4 What got migrated

| Old | New |
|-----|-----|
| `lmcache/python_ops_fallback.py` — 36 ops | `platform/torch_ops.py` (module functions) |
| — private helpers (`_transfer_*`, `_tensor_from_ptr`, ...) | `platform/torch_ops.py` (private) |
| — types (`TransferDirection`, `EngineKVFormat`, ...) | `common/ops_types.py` |
| `import lmcache.python_ops_fallback` (call sites) | `from lmcache.v1.common.ops_types import ...` |

---

## 4. Per-Device `DeviceOps` Subclasses

### 4.0 Class hierarchy

```mermaid
classDiagram
    DeviceOps <|-- CpuDeviceOps
    DeviceOps <|-- XpuDeviceOps
    DeviceOps <|-- MusaDeviceOps
    DeviceOps <|-- HpuDeviceOps
    DeviceOps <|-- CudaDeviceOps
    DeviceOps <|-- NpuDeviceOps
    class DeviceOps {
      +device_type = "" (unregistered)
      torch/CPU baseline (36 ops)
      +ensure_native()
      +bind_native(module)
    }
    class CpuDeviceOps { "cpu"; +tensor_from_ptr() }
    class CudaDeviceOps { "cuda"; +tensor_from_ptr(); bind_native(cuda_ops) }
    class XpuDeviceOps { "xpu"; bind_native(xpu_ops): 12 SYCL + 24 torch }
    class MusaDeviceOps { "musa"; +tensor_from_ptr(); transfer overrides }
    class NpuDeviceOps { "npu"; +tensor_from_ptr(); bind_native(npu_ops) }
    class HpuDeviceOps { "hpu"; pure inherit }
```

### 4.1 CPU — torch baseline plus host-pointer construction

```python
# platform/devices/cpu/device_ops.py
class CpuDeviceOps(DeviceOps):
    device_type: ClassVar[str] = "cpu"

    def tensor_from_ptr(self, ptr, shape, dtype, device):
        buffer_type = ctypes.c_uint8 * (math.prod(shape) * dtype.itemsize)
        return torch.frombuffer(buffer_type.from_address(ptr), dtype=dtype).view(*shape)
```

### 4.2 CUDA (& ROCm) — bulk-bind the whole module

```python
# platform/devices/cuda/device_ops.py
class CudaDeviceOps(DeviceOps):
    device_type: ClassVar[str] = "cuda"

    def tensor_from_ptr(self, ptr, shape, dtype, device):
        try:
            return _from_cuda_array_interface(ptr, shape, dtype, device)
        except (RuntimeError, TypeError, ValueError):
            return _copy_from_device_pointer(ptr, shape, dtype, device)

    def ensure_native(self) -> None:
        if self._native_bound:
            return
        self._native_bound = True
        try:
            import lmcache.cuda_ops as native
        except ImportError:
            logger.warning("lmcache.cuda_ops not found; staying on torch baseline.")
            return
        self.bind_native(native)      # all CUDA/HIP native ops
```

> ROCm also builds `lmcache.cuda_ops` (via hipify) and PyTorch ROCm masquerades
> as `torch.cuda`, so `CudaDeviceOps` handles ROCm automatically.

### 4.3 XPU — 12 SYCL + 24 torch

```python
# platform/devices/xpu/device_ops.py
class XpuDeviceOps(DeviceOps):
    device_type: ClassVar[str] = "xpu"

    def ensure_native(self) -> None:
        if self._native_bound:
            return
        self._native_bound = True
        try:
            import lmcache.xpu_ops as sycl
        except ImportError:
            logger.warning("lmcache.xpu_ops not built; staying on torch baseline.")
            return
        self.bind_native(sycl)        # 12 SYCL ops shadow base; 24 inherit
```

### 4.4 MUSA — pointer construction and transfer overrides

```python
# platform/devices/musa/device_ops.py
def _musa_multi_layer_block_kv_transfer(...) -> None:
    """Native MUSA block transfer when tensor-backed; else torch baseline."""
    from lmcache.v1.platform.devices.musa.native_kv_transfer import (
        try_native_multi_layer_block_kv_transfer,
    )
    object_tensors = _tensor_list(lmcache_objects_ptrs)
    if object_tensors is not None and try_native_multi_layer_block_kv_transfer(
        ...
    ):
        return
    torch_ops.multi_layer_block_kv_transfer(...)

class MusaDeviceOps(DeviceOps):
    device_type: ClassVar[str] = "musa"

    def tensor_from_ptr(self, ptr, shape, dtype, device):
        return construct_musa_tensor_from_data_pointer(ptr, shape, dtype, device)

    def multi_layer_block_kv_transfer(self, *args, **kwargs) -> None:
        _musa_multi_layer_block_kv_transfer(*args, **kwargs)
```

> The implementation is extracted as a module-level function for testability
> and to keep the class body short. The function-call overhead is negligible
> on a path that does heavy tensor I/O.

### 4.5 HPU — inherit the baseline

```python
# platform/devices/hpu/device_ops.py
class HpuDeviceOps(DeviceOps):
    device_type: ClassVar[str] = "hpu"
    # All 36 inherited from the torch baseline.
```

### 4.6 Ascend NPU — bind the in-tree MP module after the plugin hook

```python
# platform/devices/npu/device_ops.py
class NpuDeviceOps(DeviceOps):
    device_type: ClassVar[str] = "npu"

    def ensure_native(self) -> None:
        if self._native_bound:
            return
        self._native_bound = True
        try:
            import lmcache_ascend  # noqa: F401  (activation hook, patches only)
        except ModuleNotFoundError as exc:
            if exc.name != "lmcache_ascend":
                raise
        try:
            import lmcache.npu_ops as native
        except ImportError as exc:
            raise ImportError("NPU MP ops require the in-tree lmcache.npu_ops ...") from exc
        self.bind_native(native)   # recorders, memcpy, pinned alloc, block transfer

        def alloc_pinned_ptr(size: int, flags: int) -> int:
            torch.npu.init()
            return native.alloc_pinned_ptr(size, flags)

        self.alloc_pinned_ptr = alloc_pinned_ptr
```

> A missing extension is fatal, unlike CUDA and XPU: the torch baseline
> reconstructs pointer-mode staging buffers as CPU tensors and would transfer
> in the wrong address space. Until the module is bound, the class overrides
> `record_completion_on_stream` and `record_event_on_stream` to synchronize
> the stream first, because torch_npu exposes no host callback; the native
> module supplies `aclrtLaunchHostFunc`-based recorders. The out-of-tree
> `lmcache_ascend` plugin is imported first only as an activation hook for
> hardware-specific patches: absent is skipped, installed-but-broken raises.

---

## 5. Registration & Discovery

`DeviceOps` resolution reuses the existing `DeviceSpec` discovery in
`lmcache.v1.platform._DEVICE_REGISTRY`; there is no separate ops registry.

### 5.1 `DeviceSpec.ops_cls` and `DeviceSpec.get_ops()`

```python
# platform/base_device_spec.py
class DeviceSpec:
    _ops_cache: DeviceOps | None = None

    @property
    def ops_cls(self) -> type[DeviceOps]:
        """Lazy import to avoid pulling torch_ops into the import graph."""
        from lmcache.v1.platform.base_device_ops import DeviceOps
        return DeviceOps

    def get_ops(self) -> DeviceOps:
        """Cached singleton: create instance, call ensure_native(), cache."""
        ops = self._ops_cache
        if ops is None:
            ops = self.ops_cls()
            ops.ensure_native()
            self._ops_cache = ops
        return ops

# platform/devices/cuda/__init__.py
class CudaDeviceSpec(DeviceSpec):
    @property
    def ops_cls(self) -> type[DeviceOps]:
        from lmcache.v1.platform.devices.cuda.device_ops import CudaDeviceOps
        return CudaDeviceOps
```

The `ops_cls` import lives inside the property body to avoid reintroducing
the `lmcache` / `lmcache.v1.platform` import cycle.

### 5.2 Resolution helpers

```python
# platform/__init__.py
_FALLBACK_CPU_SPEC: DeviceSpec = DeviceSpec()

@lru_cache(maxsize=None)
def _resolve_device_spec(device_type: str) -> DeviceSpec:
    spec = _DEVICE_REGISTRY.get(device_type)
    if spec is not None:
        return spec
    if device_type in ("", "cpu"):
        return _FALLBACK_CPU_SPEC
    raise RuntimeError(
        f"No DeviceSpec registered for accelerator {device_type!r}; "
        "refusing to silently fall back to the torch baseline."
    )

def resolve_device_ops(device_type: str) -> DeviceOps:
    return _resolve_device_spec(device_type).get_ops()
```

Resolution is **fail-fast for accelerators**: if `"cuda"` / `"xpu"` / `"musa"` /
`"hpu"` has no registered `DeviceSpec`, it raises instead of silently falling
back. The CPU path resolves through `CpuDeviceSpec -> CpuDeviceOps`; only `""`
(and a deliberately cleared CPU registry in tests) uses the bare fallback.

`_resolve_device_spec` is `lru_cache`d per `device_type`. It runs on every
transfer and once per layer during KV-cache registration. When several backends
share a `device_type` (CUDA and ROCm both use `"cuda"`), an uncached lookup
re-probes `is_available()` and re-logs the auto-selection on each call, which
prints TP × num_layers lines at registration. Failures raise and are not cached.

### 5.3 Import cycle: `_device_detect.py`

`_device_detect.py` exists as a separate module to break an import cycle:

```
platform/__init__.py → base_device_ops → torch_ops → needs get_torch_device()
```

If `get_torch_device()` and `current_device_spec()` lived in
`platform/__init__.py`, `torch_ops.py` importing them would create a
circular import. `_device_detect.py` sits outside that chain.

### 5.4 `platform/` tree

```text
lmcache/v1/platform/
  __init__.py                 # resolve_device_ops, _resolve_device_spec
  _device_detect.py           # get_torch_device, current_device_spec, registry
  base_device_ops.py          # DeviceOps base + bind_native
  base_device_spec.py         # DeviceSpec + ops_cls + get_ops
  torch_ops.py                # migrated torch/CPU impl (was python_ops_fallback)
  ops_types.py                # TransferDirection, EngineKVFormat, etc.
  base_cache_context.py       # (unchanged) sibling abstractions
  base_ipc_wrapper.py
  base_pin_memory.py
  cache_context.py
  device_ext.py
  event_notifier.py
  _registry.py
  cpu/
    __init__.py               # CpuDeviceSpec.ops_cls -> CpuDeviceOps
    device_ops.py             # CpuDeviceOps + host-pointer tensor view
    cache_context.py
    shm.py
    stub_cpu_device.py
  cuda/
    __init__.py               # CudaDeviceSpec.ops_cls -> CudaDeviceOps
    device_ops.py             # CudaDeviceOps + pointer construction
    cache_context.py
    ipc_wrapper.py
    pin_memory.py
  xpu/
    __init__.py               # XpuDeviceSpec.ops_cls -> XpuDeviceOps
    device_ops.py             # XpuDeviceOps (12 SYCL + 24 torch)
    torch_kv_transfer.py      # XPU-tuned fast paths
  musa/
    __init__.py               # MusaDeviceSpec.ops_cls -> MusaDeviceOps
    device_ops.py             # MusaDeviceOps transfer + pointer overrides
    tensor_from_ptr.py        # TorchMUSA external-storage view
    native_kv_transfer.py
  hpu/
    __init__.py               # HpuDeviceSpec.ops_cls -> HpuDeviceOps
    device_ops.py             # HpuDeviceOps (inherits baseline)
  npu/
    __init__.py               # NpuDeviceSpec.ops_cls -> NpuDeviceOps
    device_ops.py             # NpuDeviceOps + bind_native(lmcache.npu_ops)
    cache_context.py          # device pointer tables, staging buffers, transfer stream
    ipc_wrapper.py            # per-layer KV IPC wrapper over torch_npu storage IPC
    event_ipc.py              # CUDA-style event ABI adapter
    pin_memory.py             # host-memory pinning via CANN acl
```

---

## 6. Runtime Resolution — `lmcache.device_ops`

The package exports the resolved `DeviceOps` singleton directly. Call sites
import the object rather than a synthetic module, so platform dispatch is
explicit and the native extension names remain platform-specific.

```python
try:
    from lmcache.v1.platform import resolve_device_ops

    device_ops = resolve_device_ops(torch_device_type)
    __all__.append("device_ops")
except Exception as exc:
    logger.warning("No compute backend loaded; CLI-only mode. Reason: %s", exc)
```

`DeviceSpec.get_ops()` caches the instance, so `lmcache.device_ops` and
`resolve_device_ops(torch_device_type)` return the same object. Runtime native
bindings and test patches are therefore immediately visible to all call sites.

---

## 7. Native Compiled Modules

Device-independent native code stays directly under `csrc/`, while each
accelerator owns a dedicated subdirectory. CUDA sources live in `csrc/cuda/`
and build as the private `lmcache.cuda_ops` extension. Device-agnostic callers
use the resolved `lmcache.device_ops` object instead of a compiled module name.

Ascend keeps the same layout with `csrc/ascend/`, but only the MP core lives
there: the block-transfer host layer, the stream recorders, pinned allocation
and the Ascend C block-transfer kernel (its contract is
`docs/design/v1/platform/devices/npu/block_transfer_contract.md`). The
HCCL bindings and additional plugin patches stay in LMCache-Ascend. The
HIXL P2P backend consumes CANN's official `hixl` and `acl` Python packages
without compiling a custom HIXL binding. `lmcache.npu_ops` registers no plan type of its own
beyond the staged-plan structs (`StagingCopy`, `LaunchVar`, `BatchStep`); it
takes `PageBufferShapeDesc`, `KernelGroupSpec` and the format enums from the
registry of `lmcache_native`, which is why it is compiled against torch's
bundled pybind11 rather than a separately installed one.

---

## 8. Build System

setuptools auto-discovers `BuildProfile`s in
`setup_extensions/build_profiles/`. The CUDA profile compiles
`csrc/cuda/` into `lmcache.cuda_ops`; the ROCm profile hipifies that same
directory and emits the same module name. Other devices keep their own native
module names and directories.

The Ascend C kernels and the CANN host toolchain do not fit the
setuptools/torch `Extension` flow, so `ascend.py` drives an out-of-line CMake
project for `lmcache.npu_ops` and `libcache_kernels.so` and leaves the common
C++ extensions on torch's `BuildExtension`. The profile is auto-detected from
the CANN toolkit directory, an installed `torch_npu`, and a device signal —
a board reported by `npu-smi`, else `SOC_VERSION`, else an available
`torch.npu` — because installing LMCache on Ascend runs with
`TORCH_DEVICE_BACKEND_AUTOLOAD=0`, where `torch.npu` does not exist. Profiles
are discovered in name order, so `ascend` is checked before `cuda`; a host
with both picks Ascend unless `BUILD_WITH_CUDA=1` is set.

---

## 9. Per-Device Effort Matrix

| Device | DeviceOps subclass | Overrides | Native work | Effort |
|--------|-------------------|-----------|-------------|--------|
| CPU | `CpuDeviceOps` | host-pointer tensors | none | migrate `python_ops_fallback` -> `torch_ops` |
| CUDA | `CudaDeviceOps` | pointer tensors + native ops via `bind_native(cuda_ops)` | `csrc/cuda/` | **low** |
| HIP/ROCm | handled by `CudaDeviceOps` | same; ROCm builds `cuda_ops` via hipify | `csrc/cuda/` | N/A |
| XPU | `XpuDeviceOps` | 12 via `bind_native(xpu_ops)` + 24 torch | existing SYCL | **low** |
| MUSA | `MusaDeviceOps` | pointer tensors + transfer overrides | none | **low** |
| NPU | `NpuDeviceOps` | pointer tensors + MP ops via `bind_native(npu_ops)` | `csrc/ascend/` (CMake, CANN) | in-tree |
| HPU | `HpuDeviceOps` | none (inherits baseline) | none | **trivial** |
| Neuron | `NeuronDeviceOps` | none (inherits baseline) | none | **trivial** |
