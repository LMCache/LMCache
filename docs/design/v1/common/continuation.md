# Resume at one verified boundary

Treat global attention, local windows, recurrent tensors and any other
state needed for the next token as a single checkpoint. The engine
defines the complete inventory independently of storage. A component
names a group, rank, absolute half-open range and layout. Include
positions, padding, scale format and sharding in the contract. A
component may be optional for finding a hit and required for using it.

Keep the immutable producer manifest in a trusted index. Bind it to
the namespace, execution fingerprint, token prefix, absolute hit and
generation. Capture bytes only from a known exact parent. A cache key
includes the manifest identity and its component. Publish a generation
only after all parts are available. Never reuse another generation's
index entry or publish a partial checkpoint.

On a hit, supply the independently expected boundary. Restore checks
all lengths and fingerprints before returning any bytes. Verify again
after staging at the destination, while its blocks remain private.
A miss requires recomputation. A successful check verifies transport,
not the producer claim or the model's interpretation of the bytes.
Storage placement, locking and atomic publication belong to the caller.

## Choosing whether to restore

The synchronous, single-rank connector uses a local operator-pinned
`lmcache.pia.v4` report. Keep the v2 continuation action set to
`recompute`. Add a calibration array. Each row identifies the execution
and layout by SHA-256, the exact hit length and the number of bytes to
fetch. Include at least three pairs of end-to-end restore and recompute
times in microseconds. Restore includes checking, staging, installation
and the warm suffix. Use identical inputs and compare against warm
scores before admitting an observation.

For example, these illustrative measurements cover an 8,192-token
prefix produced in two scheduler steps.

```json
{
  "execution": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
  "layout": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "tokens": 8192,
  "prefill": [[4096, 6144], [4096, 4096]],
  "warm_match": true,
  "fetch_bytes": 65536,
  "pairs_us": [[410, 830], [420, 825], [405, 810]]
}
```

Record each executed step as the request token count and the total
scheduled batch token count. Here another request consumed 2,048 tokens
in the first step. Preserve the entire step containing the hit, even if
it also processed suffix tokens. Stop there. For a resumed prefix, carry
forward the verified producer history. Decline adaptive reuse if that
history cannot be reconstructed exactly.

Pass the immutable tuple of pairs as `Boundary.prefill` at capture and
derive it independently for the expected boundary from trusted scheduler
records and the required execution policy. Never copy the value from
the fetched checkpoint or infer it from the configured token limit.
A single step of 8,192 tokens has a different key and needs its own
measurements. The execution fingerprint must still distinguish padding,
batch composition, sparse selection and tie rules, and suffix processing
when they affect the result.

Set `warm_match` only if every measured restore reproduced the verified
warm reference for its input. A false value excludes that row. A true
value is an operator assertion covered by the independent pin. It cannot
establish equivalence to a fresh prefill with a different schedule.
Version 3 files still load for diagnostics. Collect the history and
compare warm outputs again before pinning a version 4 replacement.

A row pays for a restore only when even its slowest restore plus the
current queue delay beats 90% of its fastest recomputation. Missing
measurements, changed residency, contention, cancellation or an invalid
checkpoint mean a miss. Never extrapolate a crossover between lengths.
Bind the runtime identity to the model revision, precision, engine,
device, storage path and workload class. Rotate the profile when any
of these change. A request cannot supply a report, pin or execution ID.

One connector owns a block pool. Run it on the scheduler thread before
prefix lookup. Reserve the retained blocks and the empty destinations
for the duration of the transaction. Stage and read back detached blocks.
Publish only if the same generation still owns the operation. Roll back
all staged blocks on a miss. Cancellation is linearized with publication.
Do not route a hybrid hit through ordinary multi-process dense transfer.

### Binding a scheduler

Load the report once from configuration. Pass the actual parallel world
size. Share the connector across requests on that pool. The default MP
integration continues to recompute even when the report is pinned.

```python
from lmcache.integration.vllm.experimental.adaptive_restore import (
    BlockReservation,
    _bind_lookup,
    _Plan,
)
from lmcache.integration.vllm.experimental.prefix_integrity import PIAReport

report = PIAReport.load(path, model, restore_sha256=operator_digest)


def select(request):
    # Application callbacks consult the trusted producer index.
    entry = index.lookup(request)
    if entry is None:  # unrelated traffic only
        return None
    expected = index.expected_boundary(request, entry)
    reservation = BlockReservation(
        pool, request, expected.tokens, entry.live_blocks, entry.ranges,
        entry.read, entry.stage,
    )
    return _Plan(
        expected, entry.checkpoint, entry.resident_components,
        reservation.reserve, queue_us=queue_delay_us(),
    )


with _bind_lookup(
    manager, report, select, world_size=parallel_config.world_size
) as connector:
    run_scheduler()
```

The private binding targets the three-result vLLM 0.35 local lookup.
The application supplies the index, delay estimate and scheduler loop.
The index must also identify hybrid requests whose required state is
unavailable. Raise `RestoreMiss` for those. Returning `None` delegates to
native prefix caching.

Derive `expected` from the request and the trusted generation index.
Include adapters, cache namespace, positional settings and all inputs
that can change prefix state. Skip unsupported requests before lookup.
Keep the pool private to the engine and disallow external cache events
during staging. Supply only missing groups in `ranges`, keyed by group
ID with values `(first_token, block_size)`. The reader returns fetched
bytes by checkpoint key and immutable host views by resident component.
The writer takes verified bytes and destination blocks by group. It must
synchronize device work and return readbacks of those blocks, including
on a reused allocation. Neither callback may reenter the scheduler.

After publication the binding checks the original local lookup before
yielding ownership. A different hit length forces a cold prefill.
On a miss return the empty block table, zero cached tokens and zero
shared-prefix boundary. This API targets the three-result vLLM local
lookup. A partial hybrid entry can still report a nonzero boundary
even when the common hit is zero. That boundary can change prefill
chunking. Preserve unrelated requests and avoid a pool-wide reset.
Do not send this local tuple through the four-result connector API.

A second caller cannot enter a pending restore. Call `cancel()` to fence
a pending publication, then wait for the owner to finish before resetting
the pool. Errors during publication or cleanup must stop the request.

Capture `execution`, `layout` (from `layout_digest`), `tokens`,
`fetch_bytes` and `pairs_us` for each bucket. Each pair is
`[restore_us, recompute_us]`. A new report needs a new operator pin.
Keep the source observations and validate the policy on separate
requests before enabling it. The default path installs no scheduler hooks.

## Controlled scheduler integration

The experimental engine harness binds the three-result lookup for the
lifetime of one scheduler. The scheduler owns the block pool exclusively.
Only bind an in-process engine without an external connector. Reject a
parallel engine before installing anything. A trusted selector returns
no plan for unrelated traffic, or a plan for the current request and
its independently expected checkpoint. On any selected miss, including a
hit shorter or longer than expected, schedule a cold prefill. Respect the
engine's own lookup limit and skip flags. Restore the original method
on scope exit. The harness does not change MP connector configuration.

## Local process publication test

Use a private SQLite file on a local filesystem to exercise publication
across independent processes. The reference implementation lives with
the tests. One slot has a committed ticket and an optional pending
ticket. The writer compares both before replacing pending work.
A new ticket fences late writers even when retrying the same manifest.
Each process contributes exactly one rank. The last rank replaces the
committed ticket and retires the old data in the same transaction.
A reader takes one snapshot and checks all shards against its trusted
manifest. Kill a writer between the switch and commit. Readers must
still see the previous generation and a retry must be able to finish.

This tests storage visibility and process failure on one machine. It
does not coordinate live GPU block pools or require SQLite in LMCache.
