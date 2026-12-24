# Platform Event IPC Abstraction

## Motivation

The `lmcache_driven` multiprocess handle path uses device events to order
cross-process KV-cache transfers:

1. The worker records an event after producing or reserving KV-cache blocks.
2. The server imports that event and waits before reading or writing shared
   KV-cache memory.
3. The server records a completion event after transfer work is queued.
4. The worker future imports, polls, and waits for that completion event.

CUDA-style backends expose this through `Event(interprocess=True)`,
`Event.ipc_handle()`, and `Event.from_ipc_handle(...)`. MUSA has its own
capability gate and TorchMUSA event module. If generic multiprocess modules
import MUSA code or branch on `device.type == "musa"`, every new accelerator
must add another special case to the same logic layer.

The platform event IPC abstraction keeps that decision in
`lmcache/v1/platform/`. Generic multiprocess code calls one backend-neutral
interface; `DeviceSpec` selects the implementation for the requested device.

## Goals

- Keep the `lmcache_driven` handle path free of backend-specific imports and
  device-type branches.
- Preserve `CUDAMessagingFuture` and `to_cuda_future` compatibility aliases.
- Provide CUDA-style/default and MUSA event backends behind one interface.
- Fail before cross-process memory access when event IPC is unavailable.
- Require each concrete `DeviceSpec` to declare its event IPC capability; do
  not select an unrelated backend through an implicit fallback.

## Non-Goals

- The `STORE` and `RETRIEVE` wire formats do not change; event handles remain
  serialized `bytes` values.
- Tensor memory IPC remains owned by `DeviceIPCWrapper` implementations.
- CacheBlend modules are not migrated in this change; they remain a separate
  CUDA-only integration until a follow-up adopts the same interface.
- Worker adapters continue to construct and initially record their producer
  events. The abstraction covers export from the worker and all server/future
  event operations.

## API

`lmcache/v1/platform/base/event_ipc.py` defines the runtime-checkable protocol:

```python
class EventIPCBackend(Protocol):
    device_type: str

    def check_event_support(self, device: object) -> None: ...
    def create_event(self, device: object) -> object: ...
    def export_event(self, event: object, device: object) -> bytes: ...
    def import_event(self, handle: bytes, device: object) -> object: ...
    def record_event(self, event: object, stream: object) -> None: ...
    def wait_event(self, event: object, stream: object) -> None: ...
    def query_event(self, event: object) -> bool: ...
    def synchronize_event(self, event: object, device: object) -> None: ...
```

### Ordering contract

`import_event` must return an event that represents the *producer's* work, on
the producer's stream, in the producer's process. The imported event is the
only thing ordering the two processes: the producer records it and ships the
handle without synchronizing, and the consumer's `wait_event` before touching
shared KV-cache memory is what keeps it from reading blocks the producer has
not finished writing.

A backend must therefore not fabricate the event. Concretely, if
`import_event` cannot open the handle and instead returns an event it created
locally, or one it has already recorded and synchronized, then that event is
complete the moment the consumer receives it. The subsequent `wait_event`
returns immediately, the consumer's transfer kernel runs alongside the
producer's writes, and it can read partially written KV-cache blocks.

Substituting host-side synchronization does not work either. Draining the
importing process's own streams says nothing about the exporting process --
they are separate contexts, and without MPS-style serialization their kernels
are interleaved rather than ordered.

The failure is silent: no error is raised, and it only shows up as wrong cache
contents under load. See LMCache/LMCache#4422 for a concrete case.

If a device cannot support cross-process event import, it must fail
`check_event_support` so the caller falls back to a transfer mode that does not
depend on cross-process ordering, rather than silently degrading correctness.

The lookup entry point is:

```python
def get_event_ipc_backend(device: object) -> EventIPCBackend: ...
```

`device` may be a `torch.device`-like object, a device-type string, or an
integer device index. The lookup resolves a `DeviceSpec` and returns its
`event_ipc_backend`. A missing `DeviceSpec` is a platform registration error,
and a registered spec without an event backend is an unsupported-capability
error. Both cases raise `RuntimeError` instead of selecting a fallback.

All event, device, and stream values are opaque `object` handles at this layer.
The concrete backend owns their types and ABI details.

## Backend Implementations

```text
lmcache/v1/platform/base/event_ipc.py     # protocol, lookup, default backend
lmcache/v1/platform/base/event_reuse.py   # opt-in event pool and reusable handles
lmcache/v1/platform/base/device_spec.py  # optional DeviceSpec capability
lmcache/v1/platform/devices/cpu/__init__.py      # CPU stub backend registration
lmcache/v1/platform/devices/cuda/__init__.py     # CUDA backend registration
lmcache/v1/platform/devices/rocm/event_ipc.py    # ROCm event reuse gate, opt-in host event wait
lmcache/v1/platform/devices/musa/event_ipc.py    # MUSA capability gate and adapter
lmcache/v1/platform/devices/musa/ipc_wrapper.py  # MUSA availability and torch.musa loader
```

### Default backend

`DefaultEventIPCBackend` adapts an event module with the CUDA-style API:

```python
event = event_module.Event(interprocess=True)
handle = event.ipc_handle()
remote_event = event_module.Event.from_ipc_handle(device, handle)
event.record(stream)
remote_event.wait(stream)
remote_event.query()
remote_event.synchronize()
```

The base `DeviceSpec.event_ipc_backend` returns `None`. `CpuDeviceSpec`
explicitly binds this adapter to `StubCPUDevice`, while `CudaDeviceSpec` binds
it to `torch.cuda`. Other accelerators must explicitly register a compatible
backend before the multiprocess handle path can use them. This prevents an
unsupported or misspelled device type from silently selecting the active
accelerator's event implementation.

`export_event` keeps the last 2048 exported events alive, so that a peer can
still import a handle after the exporter dropped its own reference. An event
that leaves this ring is dropped on a background thread
(`lmcache-event-release`), not on the thread that exports the next event:
destroying an interprocess event can block until all of the process's work on
the device has drained (ROCm 7.2, `~IPCEvent` -> `ihipHostUnregister` ->
`SyncAllStreams`, ROCm/rocm-systems#7520), and that thread is the engine's
forward thread on the worker and a transfer thread on the server. The destroy
still waits for the device, and other threads' HIP calls can wait behind it, so
this removes the stall only where the device has idle gaps. With reuse on
(`event_reuse.py`), a pooled event that leaves the ring is not destroyed,
because the pool still holds it. At interpreter exit the release thread drops what it holds
and is joined, so no event is destroyed on it while the device runtime shuts
down.

### ROCm backend

ROCm uses `RocmEventIPCBackend` by default, which reuses events where the
runtime and the peer allow it (see [Event reuse](#event-reuse)), and the CUDA
selection under isolated IPC. With `LMCACHE_ROCM_HOST_EVENT_WAIT`
set, `RocmDeviceSpec` selects `RocmHostWaitEventIPCBackend`, whose `wait_event`
waits for the event on the host instead of queueing a stream wait, and falls
back to the stream wait after a timeout. Before ROCm 7.14 that stream wait is
a kernel that holds a compute unit; from 7.14 on it is a command-processor
barrier. See `../devices/rocm/host_event_wait.md`.

### MUSA backend

`MusaEventIPCBackend` lives under `lmcache/v1/platform/devices/musa/`. It first checks
`is_musa_event_ipc_available()` from `musa/ipc_wrapper.py`, then adapts the
current TorchMUSA event API through `DefaultEventIPCBackend`:

```python
torch_musa = get_torch_musa_module()
event = torch_musa.Event(interprocess=True)
handle = event.ipc_handle()
remote_event = torch_musa.Event.from_ipc_handle(device, handle)
```

The generic layer does not import `platform.devices.musa`; only the MUSA `DeviceSpec`
and backend do. If the opt-in MUSA event API is unavailable,
`check_event_support()` raises a device-named `RuntimeError`. Memory IPC and
server-side block transfer are separate capabilities and are not required to
validate the standalone event backend.

### Event reuse

`ReusingEventIPCBackend` (`lmcache/v1/platform/base/event_reuse.py`) lets an
engine record its transfers on a small pool of long-lived events, so that the
server opens each IPC handle once instead of once per transfer. A device opts
in by returning it from `DeviceSpec.event_ipc_backend`. ROCm does, with and
without the host event wait. Other devices keep one event per transfer.

Reuse needs both processes, so it is agreed at registration:

- The server advertises `REUSABLE_EVENT_HANDLES` through `get_experimental`
  when its event backend keeps the events it imports.
- The engine asks at `register()`. For such a server
  `peer_event_ipc_backend(backend)` returns the backend of that registration,
  which pools its events. For any other server the engine keeps one event per
  transfer.
- Reusable handle: `export_event` appends a trailer to the handle of a pooled
  event, a mark and a tag unique to the event. The event keeps that handle
  for its lifetime, also when the engine registers again.
- Consumer: `import_event` keeps the import of a reusable handle, one per
  process, and serves it for every later transfer. Any other handle is opened
  for one transfer, as without reuse. The cache is bounded
  (`IMPORTED_EVENT_CACHE_SIZE`, least recently used first out) and holds the
  full pools of 32 registrations. An import that is evicted while its event is
  still pooled is opened again by the event's next transfer. A runtime that
  refuses that open (HIP 7.16) fails the transfer, and the engine then stops
  reusing the event.
- Pool: after it submits a transfer, the engine calls
  `reuse_event_after(backend, event, future.query)`. `create_event` hands the
  event out again once every transfer that carried it has completed and its
  record has finished. An event that no transfer carried, or whose transfer
  failed, is never handed out again. Past `MAX_POOLED_EVENTS` pooled events
  per registration, new events are per transfer.

The server's completion events, the events of the SDK ring and the events an
engine creates without its transfer context stay one per transfer.
The vLLM and SGLang connectors take their events from the transfer context,
and so can ATOM through `AtomMPWorkerAdapter.create_recorded_event()`.

Invariants:

- An event takes a new record only when no wait for its previous record is
  queued. A stream wait on an imported event waits for the event's latest
  record when the stream reaches it, not for the record it was queued for. The
  server queues that wait on the stream on which it later records the
  transfer's completion event, so a completed transfer means the wait was
  consumed.
- A kept import is served only for the event it was opened for. A tag is
  never issued for a second event, so a new event that gets the handle bytes
  of a destroyed one (HIP 7.14 and 7.16 issue them again) still has a
  different handle. The consumer drops the import of the destroyed event
  before it opens the new one.
- The handle of a live event is opened once per process while its import is
  kept.

Requirement on the runtime: an import follows every later record of the
event. `ReusingEventIPCBackend.reuse_supported` decides it once per process
and `handle_reusable` for each pooled event when it is first exported.
`RocmEventIPCBackend` reads the type field of the HIP handle: events backed by
a ROCr signal qualify, emulated events do not. HIP chooses the kind per
event, so one event can be emulated on a runtime that shares the others; it
is then exported and used as a per-transfer event.

Measured on MI355X (two processes, raw `torch.cuda.Event`):

| HIP runtime | Interprocess event | Kept import follows re-records | Same handle opened again | Handle bytes after destroy | Reuse |
| --- | --- | --- | --- | --- | --- |
| 7.2 | emulated | stream wait fails at the 33rd record | opens, misses the pending record | not issued again | off |
| 7.14 | ROCr signal | yes | fails while the first import is alive | issued again | on |
| 7.15 | ROCr signal | yes | yes | not issued again | on |
| 7.16 | ROCr signal | yes | fails | issued again | on |

## Registration

Event backends are properties of `DeviceSpec`, alongside device detection and
memory IPC wrapper selection:

```python
class DeviceSpec:
    @property
    def event_ipc_backend(self) -> EventIPCBackend | None:
        return None

class CudaDeviceSpec(DeviceSpec):
    @property
    def event_ipc_backend(self) -> EventIPCBackend:
        # TimelineSemaphoreEventIPCBackend when isolated IPC is enabled
        # (the default), else DefaultEventIPCBackend(event_module=torch.cuda)
        return _select_event_ipc_backend(self.device_type)

class MusaDeviceSpec(DeviceSpec):
    @property
    def event_ipc_backend(self) -> EventIPCBackend:
        return MusaEventIPCBackend()
```

This keeps platform capabilities together. Adding another backend requires a
new platform package/spec, not an edit to the multiprocess transfer modules.

CUDA selects between two backends via the process-global isolated-IPC switch
(`lmcache.v1.platform.ipc_policy`, default off): the timeline-semaphore
backend works across containers that share no host IPC namespace or
`/dev/shm` (see `../cuda/timeline_semaphore_event_ipc.md`), while
`DefaultEventIPCBackend` uses CUDA interprocess event handles. The switch is
set at process initialization from `lmcache.mp.isolated_ipc` (vLLM connector
extra_config), `--isolated-ipc` (MP server CLI) and `lmcache bench server
--isolated-ipc`, before the first backend
resolution; the selection is module-level, not spec-instance state, so every
`DeviceSpec` instance in the process resolves identically.

## Generic Multiprocess Flow

```text
Worker adapter
  after mode/config selection: resolve and validate event_backend once
  event_backend.create_event / record_event / export_event
  send event handle in STORE/RETRIEVE

Server: lmcache_driven_transfer.py
  at KV registration: resolve, validate, and cache event_backend in ContextEntry
  event_backend.import_event / wait_event
  enqueue KV transfer
  event_backend.create_event / record_event / export_event

Worker: futures.py
  reuse the transfer context's cached event_backend
  event_backend.import_event / query_event / wait_event / synchronize_event
```

Backend lookup and capability validation belong to initialization or cache
registration, after process-wide IPC configuration is finalized. Request hot
paths call the cached backend directly; they do not repeat platform discovery
or support probing for each event operation.

The following generic modules use only the platform API:

- `lmcache/v1/multiprocess/modules/lmcache_driven_transfer.py`
- `lmcache/v1/transport/futures.py`
- `lmcache/v1/client/worker_transfer.py`

`DeviceMessagingFuture` is the device-neutral implementation. The old
`CUDAMessagingFuture` name remains an alias, and `to_cuda_future()` remains an
alias for `to_device_future()`.

## Error Contract

`event_backend.check_event_support(device)` runs once during initialization or
registration, before any cross-process memory transfer.
The default backend rejects missing `Event`, missing `interprocess` support, or
missing `Event.from_ipc_handle`. The MUSA backend additionally rejects a
disabled/unavailable MUSA event API, a missing TorchMUSA module, or an event
module without the required interprocess API. For opaque C/pybind event
bindings, capability detection may probe `Event(interprocess=True)` when a
Python signature is unavailable.

Errors include the backend name and missing capability. They must not claim
that CUDA is required when a non-CUDA backend has its own implementation.

## Migration Plan

1. Define `EventIPCBackend`, the default adapter, and lookup in
   `platform/base/event_ipc.py`.
2. Add the optional `DeviceSpec.event_ipc_backend` capability and explicit
   CPU, CUDA, and MUSA registrations.
3. Replace direct event creation/import/wait/record/export/query calls in the
   `lmcache_driven` server path with the platform API.
4. Route `DeviceMessagingFuture` import/query/wait/synchronize through the
   platform API while preserving the CUDA aliases.
5. Route worker-side producer-event export through the platform API.
6. Keep CacheBlend and other out-of-scope CUDA-only integrations unchanged.

## Testing

Tests cover:

- default event creation, export, import, record, wait, query, synchronize;
- CPU backend selection while another accelerator is active;
- strict failures for unregistered devices and unsupported event IPC;
- MUSA capability failure and missing-module failure;
- MUSA delegation to the TorchMUSA event API using a fake module;
- future compatibility aliases and device-aware event behavior;
- structural absence of direct MUSA imports in the generic handle-path modules.

Real MUSA hardware tests remain capability-gated. The platform tests do not
need MUSA hardware because they validate the public backend contract using
injected event modules.

## Review Checklist

- [ ] Generic handle-path modules do not import `platform.devices.musa`.
- [ ] Generic handle-path modules do not branch on a concrete device type.
- [ ] `CUDAMessagingFuture` and `to_cuda_future` remain compatible aliases.
- [ ] Concrete device specs explicitly register their event IPC backends.
- [ ] Missing specs and unsupported event IPC fail without fallback.
- [ ] MUSA event behavior is isolated under `platform/devices/musa`.
- [ ] Unsupported event IPC fails before unsafe memory access.
- [ ] Platform and future tests cover import/export and stream ordering.
