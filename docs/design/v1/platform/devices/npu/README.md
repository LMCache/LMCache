# Ascend NPU Device Backend

`lmcache/v1/platform/devices/npu/` wires Ascend NPU (`torch.npu` from
`torch_npu`) into the platform device registry. The MP native core (host
bindings, recorders, NUMA pinned allocation and the Ascend C block-transfer
kernel) lives in `csrc/ascend/` and is built in-tree as `lmcache.npu_ops`.
`NpuDeviceOps` imports `lmcache_ascend`, when installed, to activate its
patches. The NPU backend initializes runtime before Host allocation and
provides helpers for borrowing, switching and restoring ACL contexts.

| Module | Responsibility |
|---|---|
| `__init__.py` | `NpuDeviceSpec` registry entry |
| `ipc_wrapper.py` | `NpuIPCWrapper`: plane-aggregating KV IPC wrapper over torch_npu storage IPC (`_share_npu_` / `_new_shared_npu`); one wrapper per layer, registered form preserved across the wire |
| `event_ipc.py` | `NpuEventIPCBackend`: CUDA-style event ABI adapter with a runtime constructor check and device-pinned export |
| `cache_context.py` | `NpuCacheContext`: device pointer tables, `_TempNpuBuffer` staging, transfer stream |
| `device_ops.py` | `NpuDeviceOps`: imports `lmcache_ascend` as an optional activation hook, then binds `lmcache.npu_ops`; initializes runtime before Host allocation; stream-ordered completion/event recording; torch `copy_`-based memcpy |
| `acl_runtime.py` | Select ACL bindings for Host allocation and registration. Borrow, switch and restore thread contexts for HIXL via the official `acl.rt` Python API. |
| `pin_memory.py` | Host-memory pinning via CANN `acl` / `libascendcl` |

`NpuEventIPCBackend.check_event_support(device)` checks the Python event ABI,
then attempts `Event(interprocess=True)` with the target device current.
torch_npu can expose the IPC API while its constructor rejects the installed
runtime. Construction failures retain the native exception as their cause and
include the target device. The temporary event is released without recording
or exporting it; the check does not test cross-process import or synchronization.
Callers validate during initialization or KV-cache registration and reuse the
backend for transfers. The check does not substitute ordinary events or cache
success across devices.

## Native module

`setup_extensions/build_profiles/ascend.py` builds `lmcache.npu_ops` from
`csrc/ascend/` with CMake and the CANN toolchain. The module registers only its
own ops and the staged-plan types (`StagingCopy`, `LaunchVar`, `BatchStep`).
`PageBufferShapeDesc` and `KernelGroupSpec` come from `csrc/kv_transfer_plan_types.h`
and are registered by `lmcache_native`, which the server uses to build its
plans; the module is therefore compiled against torch's bundled pybind11, the
headers `lmcache_native` is built with, so both share one pybind11 type
registry.

The block-transfer kernel's contract -- supported formats, the host-side
launch gate, the UB budget -- is [`block_transfer_contract.md`](block_transfer_contract.md).

## Host allocation and ACL context lifetime

`NpuDeviceOps.alloc_pinned_ptr()` calls `torch.npu.init()` on demand before
allocating Host memory. The backend uses the official `acl.rt.malloc_host`
and `free_host` pair when available, or binds the same two operations in
`libascendcl` via ctypes. Allocation preserves the caller's device selection.
The allocator owns the bytes;
HIXL or Mooncake TE owns its communication registration. Release registrations
before freeing the original Host pointer, with runtime still alive.

To exercise ordinary Mixed L1 allocation and release on an Ascend host, run
the existing allocator test with the NPU backend selected:

```bash
LMCACHE_DEVICE_BACKEND=npu python -m pytest -q tests/v1/test_memory_management.py::test_mixed_allocator_owns_returned_tensor_object
```

The ACL context helpers borrow handles without owning runtime lifetime.
`prepare_acl_context` selects and checks the logical device and requires a
nonempty context. `use_acl_context` restores a nonempty previous context even
when it originally matched the target; if none existed, it leaves the target
installed. Entry failures propagate. Restoration `RuntimeError`s are logged
without replacing the call's result or exception. Neither helper resets the
device or destroys a context. Only helper calls load `acl`; this module has
no HIXL binding dependency. It checks ACL return codes and maps
`ACL_ERROR_RT_CONTEXT_NULL` (`107002`) from `get_context()` to an absent
context, while other errors raise ordinary `RuntimeError`s.
