# ROCm Host Event Wait

`RocmHostWaitEventIPCBackend` is an opt-in ROCm event IPC backend whose
`wait_event` waits for the event on the host instead of queueing a wait on the
stream. It is a workaround for a MEC pipe collision in the GPU's command
processor (CP) that slows down the serving engine's kernels, and is meant to be
removed once the CP is fixed.

## Problem

On AMD Instinct MI3xx the hardware queues of all processes share the CP's four
compute pipes (MEC pipes). In `lmcache_driven` multiprocess mode the server's
per-GPU transfer stream waits on an event the engine recorded on its compute
stream (`import_event`, then `wait_event`). The two streams belong to two
processes, so they are on two hardware queues, and those can land on the same
pipe. While the server's wait is pending on that pipe, the engine's kernels
run slower.

Measured on Kimi-K3, vLLM, TP8, 8x MI355X: 15-21 % lower output throughput and
16-29 % higher ITL p50 at concurrency 24-128. Two streams of one process do not
show it.

## Behavior

```text
default (CUDA-style backend)            host event wait
----------------------------            ---------------
event = import_event(handle)            event = import_event(handle)
wait_event(event, stream)               wait_event(event, stream)
  -> stream wait queued, pending          -> host polls query_event(event)
     on the server's hardware queue          until it completes; nothing is
enqueue copies                               queued on the stream
                                        enqueue copies
```

- `wait_event` returns once the event has completed. Work queued on `stream`
  afterwards therefore still runs after the event, which is the ordering
  `EventIPCBackend.wait_event` promises.
- The host polls the *imported* event, which reports the producer's progress
  on ROCm. This is not the host-side substitution that
  `../../base/event_ipc_abstraction.md` rules out: that one drains the
  importing process's own streams, which says nothing about the producer.
- Polling starts at 50 us and backs off to 1 ms, so a transfer starts at most
  1 ms after its event completes.
- If the event is still pending after 10 s, the wait times out; see
  [Timeout](#timeout). 10 s is far above an engine step (well under a second),
  so reaching it means the producer is stuck or gone.

Every other operation is inherited from `DefaultEventIPCBackend` over
`torch.cuda`.

## Timeout

What a timed-out wait does depends on how the loaded HIP runtime implements a
stream wait on an imported event:

| HIP runtime | HIP stream wait on an imported event | LMCache operation at the timeout |
|---|---|---|
| 7.14 and newer | A barrier in the command processor ([rocm-systems#5575](https://github.com/ROCm/rocm-systems/pull/5575)) | A warning is logged and the stream wait is queued, as the default backend does. Ordering is kept; only that transfer loses the workaround. |
| Before 7.14 | A kernel that polls the event and holds a compute unit until the event completes | `wait_event` raises `LMCacheTimeoutError` and queues nothing. |

Before 7.14 the fallback would bring back the problem the host wait avoids
for kernels that need every compute unit at once (a persistent kernel with one
workgroup per unit): such a kernel cannot start while the polling kernel holds
a unit, and the polling kernel waits for an event recorded after it.

The version is read when a wait times out, by calling `hipRuntimeGetVersion`
through `ctypes` in the `libamdhip64` that `/proc/self/maps` lists for the
process.

### A failed wait fails only its operation

Every server operation that waits for an engine event (LMCache-driven store and
retrieve, CacheBlend retrieve, Q store, SDK store and retrieve) handles a
`wait_event` that raises by failing only that operation. It queues no copy and
returns `False` with a recorded completion event, as for a failed copy:

- a retrieve waits inside the block that cleans up after a failure, so it
  releases the read locks its lookup took and closes its span;
- the LMCache-driven store and `store_q` wait before they announce the store,
  and return there like their block-ID underflow check: nothing is reserved
  and no store event is published;
- the SDK store waits inside its cleanup block before it reserves anything.

The engine sees a failed transfer for that request. Other requests are not
affected beyond the 10 s the poll held the worker thread (see [Cost](#cost)).

Releasing an imported event that is still pending also blocks the releasing
thread until the event completes on these runtimes, which is never if the
producer died. The backend therefore keeps every timed-out event for the life
of the process, so that the operation's thread is free when it returns. The
event is kept before the runtime version is read, so it is kept even if that
read fails, and released only on the 7.14+ fallback. An
engine step that has not completed after 10 s is taken to have a dead
producer, so these events are not expected to complete; each costs one small
object. The timeout error reports how many are kept, so a growing count is
visible in the server log.

## Selection

`RocmDeviceSpec.event_ipc_backend` returns this backend when both hold:

- `LMCACHE_ROCM_HOST_EVENT_WAIT` is `1`, `true`, `yes` or `on` in the
  process's environment, and
- isolated IPC is off. With isolated IPC the timeline-semaphore backend is
  selected as on CUDA, and the variable is ignored with a warning.

Otherwise the CUDA selection applies unchanged. The choice is made on the first
read and cached, like the CUDA one.

Set the variable for the **LMCache server process only**. The engine's
`DeviceMessagingFuture.wait_on_stream` goes through the same `wait_event` and
expects it not to block the host.

## Cost

`wait_event` blocks the calling thread, which on the server is the GPU
affinity worker of that client. Clients that share a worker wait behind it,
and `--max-gpu-workers` defaults to 1.

We recommend a worker per client connection: `--max-gpu-workers` at least the
number of engine worker processes connected to the server. A wait then only
delays that client's own later transfers, which the stream wait would have
delayed on the GPU anyway.

What a shared worker costs depends on how the clients' events line up, and we
measured one case only: one engine with tensor parallelism (Kimi-K3, vLLM, TP8,
8x MI355X, concurrency 24-128). There one worker and eight workers gave the
same output throughput (within 1.3 %) and TTFT p50. The ranks of a
tensor-parallel engine run each step together. Data-parallel replicas and
separate engines sharing one server run independent steps, so there a transfer
can wait behind another client's pending event. Neither was measured.

## Removal

Delete `devices/rocm/event_ipc.py`, the `event_ipc_backend` override in
`devices/rocm/__init__.py`, and this document once a ROCm release no longer
slows the producer while a peer process waits on its pending event.
