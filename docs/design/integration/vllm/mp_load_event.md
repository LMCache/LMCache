# MP mode: where a load's ordering event is recorded

On the LMCache-driven path the server copies KV into vLLM's blocks on its own
stream. The worker orders that copy after its own work with one interprocess
event per step: it records the event on the engine's stream, sends the handle
with the retrieve, and the server's stream waits for it before the first copy
(`LMCacheDrivenTransferContext.create_recorded_event`, `submit_retrieve`).

This note is about *where* in a step the worker records that event.

## What the load has to wait for

Only the engine's own writes into the blocks the load fills. vLLM queues them
before it hands the step to the connector:

- zeroing of newly allocated blocks,
- block copies (copy-on-write, state pre-copies).

A request whose prefix is loaded asynchronously is not in the step's forward
pass: it waits until vLLM has seen the load finish. So the forward of the step
neither reads nor writes the blocks the load fills. (A synchronous load is
started right after the bind, before the forward, and is not affected by the
rule below.)

## Where vLLM calls the connector

| Call | When |
|---|---|
| `bind_connector_metadata` | before the step's forward is launched, after the writes above are queued |
| `start_load_kv`, sync load | right after the bind |
| `start_load_kv`, async load | after the forward has been launched (newer runners keep the submission "off the critical path"), in some runners after sampling as well |

An event recorded in `start_load_kv` therefore sits behind the whole forward
for an async load. The copy then starts a forward pass later than it could,
although nothing in that forward matters to it.

## The rule

`LMCacheMPConnector.bind_connector_metadata` records the event when the step's
metadata holds at least one retrieve, and keeps it. `start_load_kv` submits the
step's retrieves with that event.

- The submission stays where vLLM calls it. Only the point on the stream the
  server waits for moves.
- One event per step with a load, as before.
- A step without a retrieve records nothing at the bind. Stores are not
  affected: `wait_for_save` records its own event after the forward, which a
  store does depend on.
- The kept event is single-use. It is dropped at the next bind and when the
  metadata is cleared, so an event of one step never orders a load of another.
  A second `start_load_kv` in one step records its own event.
- If no event can be recorded at the bind (the adapter is unhealthy and returns
  none, or the transfer context is not registered and raises), `start_load_kv`
  records one itself, exactly as it did before, and a failure surfaces there.

## What it does not change

- When vLLM learns that a load has finished: it polls once per step.
- The engine may have queued more than one step ahead of the GPU. The event
  then still waits for the rest of the earlier work on the stream; only the
  submitting step's forward is taken out of the wait.

## Tests

`tests/integration/vllm/test_mp_connector_kv_roles.py`: one event at the bind and the load
uses it; none without a retrieve; an unused event is released and never reaches
a later step; a second load in a step records its own; the fallback when the
bind has no event. One GPU test queues slow writes around the bind and reads
from a second stream behind the submitted event: with the event of the bind the
reader sees the write queued before the bind and returns while the later one is
still running; with the event recorded at the load it sees the later write.
