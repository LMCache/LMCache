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

## When there is nothing to wait for

With async scheduling the engine queues a step while the previous one is still
running, so an event on its stream also waits for that previous step, often for
most of a decode step. The load does not need it:

- vLLM keeps a block out of its pool until every step that may write it has
  finished (`Scheduler.defer_block_free`). It does this for consumers because
  a connector's load may not be ordered after those steps. Draft forwards are
  the exception, see the table.
- What is left is the step's own zeroing and block copies.

The scheduler side therefore sets `loads_follow_engine` in the step's metadata.
It is false only when all of these hold:

| Condition | Why |
|---|---|
| `new_block_ids_to_zero` is empty | no zeroing to follow |
| `kv_cache_block_copies` is empty | no copies to follow |
| the connector's role includes consumer | vLLM defers the free only then |
| vLLM sees consumers inside a `MultiConnector` (0.34 and later) | the documented PD prefill setup is a producer `MultiConnector` around a `kv_both` LMCache connector; older versions look only at the outer role and do not defer the free |
| no speculative decoding | vLLM 0.34 and later take a step as finished once its sampled tokens are copied, but queue the draft forward after that, so a block can be reused while the drafter still writes it |
| every load's local prefix hit is on the alignment grid | otherwise the load also writes shared prefix blocks, which a running step may still compute |

When it is false, the worker records the event on a stream it queues no work
on. The event is complete at once, and the wire format and the server stay as
they are. A device without a stream API keeps the event where it was.

Only the LMCache-driven transfer gains. An engine-driven retrieve copies on the
engine's own stream, whatever the event says.

## What it does not change

- When vLLM learns that a load has finished: it polls once per step.

## Tests

`tests/integration/vllm/test_mp_connector_kv_roles.py`: one event at the bind and the load
uses it; none without a retrieve; an unused event is released and never reaches
a later step; a second load in a step records its own; the fallback when the
bind has no event. One GPU test queues slow writes around the bind and reads
from a second stream behind the submitted event: with the event of the bind the
reader sees the write queued before the bind and returns while the later one is
still running; with the event recorded at the load it sees the later write; for
a step that prepares no blocks it returns before even the first write. A
parametrized test covers which steps and roles keep the order.
