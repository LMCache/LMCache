# Private token selection with a dense prefix

Two requests can have the same document and need different KV rows. A
document hash cannot identify the private choice. The serving invariant is
that **only an ordinary, dense request can populate the shared namespace**.
An opt-in MP scheduler guard enforces this even if a selector gets a passing
metadata verdict. See [token dropping](../token-dropping-kv-compaction.md)
for the separate worker and allocator contracts.

## Operator interface

The MP connector reads `lmcache.mp.pia_manifest` (local JSON path) once at
scheduler initialization. Omit it to keep existing behavior. Enable the
guard with vLLM automatic prefix caching disabled. The scheduler rejects
APC and lazy offload in this mode. Local APC can hand out a shared block
before the external connector runs. The tensor dispatcher runs too late to
decide who may write. Do not combine with other connectors or unguarded
writers in the same storage domain.

* Ordinary requests use the existing MP lookup and save flow. The scheduler
  overrides `lmcache.tag.pia_base` with the policy digest on every request.
  This starts a new namespace and leaves model revision, KV dtype, LoRA,
  salt and tenant isolation intact.
* Requests carrying `lmcache.token_drop` or the legacy
  `lmcache.mp.rkv_budget` cannot publish any chunk. Keep this restriction
  through decode, preemption and retries. Even later, full-looking KV can
  reflect attention to the selected history. Do not collect private Q.
* Default to private recomputation. Skip eager and regular external lookup.
  An operator may pin the exact file bytes with
  `lmcache.mp.pia_restore_sha256` to exercise **read-only** restore into
  private blocks for an exactly matching, repeatable selection. A failed
  sharing test can still motivate that experiment. It never permits writing
  selected KV. Missing rules, unknown options, legacy requests and
  nonrepeatable selections stay private. An invalid file, wrong model or
  mismatched operator pin stops startup. Request fields cannot opt in.
* A dense producer must prefill and finish its save before testing a hit.
  On miss the isolated request computes locally. The connector does not
  run an algorithm, reconstruct omitted Q scores, or turn a sparse prefill
  into a dense one. Use only algorithms independently verified to accept
  restored dense input. The pin means operator approval of that experiment,
  not proof of a matching binary or of model quality.

## Interchange

`lmcache.pia.v1` contains a model identifier and a list of rules. A rule
records algorithm, adapter version, registration digest, request config
digest, block budget, run ID, result digest, evidence kind, classification,
status and repeatability. Request config is the evaluated adapter config
including defaults plus the integer `budget_k` in fixture blocks. Hash its
sorted, compact ASCII JSON (finite numbers only) with SHA-256. A differently
shaped plugin needs an explicit adapter. Reject ambiguous rules. The
operator controls the policy file and installed plugin versions. Pin model,
plugin, engine and adapter revisions separately for deployment.

## Private copies

`DenseSnapshot` is an offline CPU reference for the SDK shape
`[2, layers, tokens, flattened KV heads]`. Publish a fully written file
once with no overwrite. Fork with an OS private file mapping, check its
digest and retain the logical length. The digest scan touches the full
snapshot. This is a correctness test, not a selective I/O benchmark.
`select_private_kv` uses separate storage for the selected rows and
per-head positions. It also accepts device tensors outside the scheduler.
Retain the original logical positions for the model. No branch writeback
API exists. The disk fixture is separate from the MP backend.

## Tests

Run the experimental policy, tensor and MP scheduler tests. The scheduler
test uses the real connector with stubbed transport. The critical sequence
is dense population, two independent selections, and a fresh second
selection. Compare keys, values, positions and base bytes. Force failed
restore, preemption, mixed batches and cold/warm storage before production
use. A true allocator-level GPU fork, GPU event fencing during mutation
and selective storage reads remain separate from this experiment.

## Offline SDK bridge

`retrieve_private_kv` takes a live, idle dense KV SDK context, exact
chunk-aligned token IDs, cache salt, trusted identity tags, request
configuration, report and selected positions. It reuses the same admission
decision. A private-only request, cache miss or short read returns no
branch. Reject recurrent state and wrong cache kinds. On success expose
owned KV with the original positions and length, without a STORE. Callers
must pass the same model, revision, dtype, LoRA and isolation tags as the
writer. The helper never mutates the server.

## Paged worker primitive

`copy_selected_pages` copies only retained NHD rows from one layer's
read-only paged sequence to allocator-supplied private blocks. Reject
aliased source and destination blocks even if the slots do not intersect.
The caller must own the destination and hold the source for the duration
of the operation. No automatic allocator integration is implied. Keep
source blocks pinned until the issuing stream completes, and make all
layers visible together after successful copies. On failure discard the
unpublished allocation. This checked reference synchronizes for index
validation and should be benchmarked separately from a fused kernel.

## Preflight before model loading

Run the report reader directly with the standard library. It has the same
file, model and optional digest checks as the scheduler. Keep the file
read-only from preflight through service startup. The direct command loads
no model and opens no connection.

```sh
reader=lmcache/integration/vllm/experimental/prefix_integrity.py
config=$(python -I -S "$reader" /srv/pia.json --model "$MODEL") || exit 1
vllm serve "$MODEL" --host 127.0.0.1 --no-enable-prefix-caching \
  --kv-transfer-config "$config"
```

On success stdout contains one vLLM transfer config. Stderr shows the
digest and number of read-only candidates. Bad input exits 2 without
printing any config. The default is a local gRPC MP server on port 5555.
Use `--port` to change it and `--cpu` for a CPU engine without CUDA VMM.
For the vLLM 0.25.1 CPU engine, start the MP server with
`--supported-transfer-mode engine_driven --no-l1-use-lazy`. The default
server rejects the CPU worker's engine-driven registration before serving
its first request. The reader configures the client only.

For a reviewed read-only trial supply `--restore-sha256` explicitly.
Preflight does not grant permission based on a file it just read. Keep
ordinary producers and selected consumers on the same report bytes.

## Hybrid continuation

A complete dense prefix may outlive a sliding window, convolution
buffer or recurrent state. Until a consumer can attest to all of
them at the same hit, the PIA guard keeps the entire request private.
This applies before eager lookup, including ordinary requests. A dense
read pin never overrides this restriction.

The existing preflight command also accepts `lmcache.pia.v2`. It adds
one top-level `continuation` object. Its required fields are
`action: recompute`, a sorted nonempty list of `components`, and a
list of `observations` with the probe SHA-256, checkpoint, replay and
serving results. It reports the action, replay drift, checkpoint mismatches and
exact sample counts on stderr. It emits the same
connector configuration on stdout. Invalid reports exit 2. An old
reader rejects v2. A new scheduler also checks the resolved cache
groups and text configuration independently of the report. If they
indicate hybrid state, even v1 restricts the request to recomputation.

An offline checkpoint test uses a trusted, immutable boundary with
the execution, namespace, prefix, generation and complete inventory.
Each tensor declares its group, rank, absolute token interval and
layout. Keep the manifest outside the tested tier. Capture only a
known exact parent. Restore all components and verify the destination
before resuming. On missing, stale or damaged data recompute.
The checkpoint API alone cannot enable remote hits on a running server.

### Measuring a local restore

The optional `pia.json` can also carry measured restore costs. Version
`lmcache.pia.v4` qualifies each calibration by the executed prefill
steps and agreement with warm outputs. Older v3 measurements lack
these checks and grant no restore. The MP scheduler still recomputes
hybrid requests.
The local experiment runs in a separate engine with automatic prefix
caching enabled and no external connector.

For the [calibration format and scheduler contract](../../../v1/common/continuation.md),
compare repeated cold prefills with verified restores of the same
prefix. Pin the approved file independently. Use held-out requests to
check the choice. A stale layout, a busy queue or a failed verification
costs a cold prefill. The local controller never enables MP writes.
