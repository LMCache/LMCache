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
- If the event is still pending after 10 s, `wait_event` logs a warning and
  queues the stream wait, as the default backend does. Ordering is kept; only
  that transfer loses the workaround. 10 s is far above an engine step (well
  under a second), so reaching it means the producer is stuck or gone. See
  [Limitation](#limitation-rocm-before-714) for ROCm before 7.14.

Every other operation is inherited from `DefaultEventIPCBackend` over
`torch.cuda`.

## Limitation: ROCm before 7.14

Before ROCm 7.14 a stream wait on an imported event is a kernel that holds a
compute unit. After the fallback at the timeout, a producer kernel that needs
every compute unit still cannot run.

From ROCm 7.14 on the stream wait is a barrier in the command processor
([rocm-systems#5575](https://github.com/ROCm/rocm-systems/pull/5575)) instead
of a kernel, so the fallback does not block such a kernel.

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

## Event reuse

The backend takes `max_event_records` from `RocmDeviceSpec` (31), like the
default ROCm backend, so a server with the host wait still reuses events with
workers that agreed to it (see "Event reuse" in
`../../base/event_ipc_abstraction.md`). The host poll is as safe with reused
events as the stream wait:

- An event is recorded again only towards a peer that keeps its import of it.
  Querying a kept import reports the event's latest record, and recording
  again only moves the event later on the same stream, so the poll may wait
  for a later record, never return before the one the handle was sent for.
- On ROCm 7.2, importing a handle anew after its event was recorded again can
  report an older record as complete, for a query as for a stream wait. That
  case does not arise: a peer that did not agree gets a new event per
  operation.
- The stream wait the poll falls back to at the timeout stays within the 31
  records the HIP stream wait allows.

## Removal

Delete `devices/rocm/event_ipc.py`, the `event_ipc_backend` override in
`devices/rocm/__init__.py` (keep `ipc_event_max_records`), and this document once a ROCm release no longer
slows the producer while a peer process waits on its pending event.
