# XPU Host Event Wait

`XpuHostWaitEventIPCBackend` is an opt-in XPU event IPC backend whose
`wait_event` waits for the event on the host instead of queueing a wait on the
stream.

## Problem

In `lmcache_driven` multiprocess mode the server's per-device transfer stream
waits on an event the engine recorded on its compute stream (`import_event`,
then `wait_event`). On XPU that pending stream wait measurably slows the
serving engine.

## Behavior

```text
default backend                         host event wait
---------------                         ---------------
event = import_event(handle)            event = import_event(handle)
wait_event(event, stream)               wait_event(event, stream)
  -> stream wait queued, pending          -> host polls query_event(event)
     on the server's queue                   until it completes; nothing is
enqueue copies                               queued on the stream
                                        enqueue copies
```

- `wait_event` returns once the event has completed. Work queued on `stream`
  afterwards therefore still runs after the event, which is the ordering
  `EventIPCBackend.wait_event` promises.
- The host polls the *imported* event, which reports the producer's progress
  on XPU (`tests/v1/platform/devices/xpu/test_xpu_host_wait_ordering.py`).
  This is not the host-side substitution that
  `../../base/event_ipc_abstraction.md` rules out: that one drains the
  importing process's own streams, which says nothing about the producer.
- Polling starts at 50 us and backs off to 1 ms, so a transfer starts at most
  1 ms after its event completes.
- If the event is still pending after 10 s, `wait_event` logs a warning and
  queues the stream wait, as the default backend does. Ordering is kept; only
  that transfer loses the workaround. 10 s is far above an engine step (well
  under a second), so reaching it means the producer is stuck or gone.

Every other operation is inherited from `DefaultEventIPCBackend` over
`torch.xpu`.

## Selection

`XpuDeviceSpec.event_ipc_backend` returns this backend when
`LMCACHE_XPU_HOST_EVENT_WAIT` is `1`, `true`, `yes` or `on` in the process's
environment, and `DefaultEventIPCBackend` otherwise. The choice is made on the
first read and cached. There is no isolated-IPC case: XPU rejects
isolated IPC when it registers the KV cache.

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
delayed on the device anyway.

## Removal

Delete `devices/xpu/event_ipc.py`, the host-wait selection in
`XpuDeviceSpec.event_ipc_backend`, and this document once a driver release no
longer slows the engine while the server's stream waits on its pending event.
