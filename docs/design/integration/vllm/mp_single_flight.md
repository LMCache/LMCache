# MP-mode single flight for KV loads

`InflightLoads` (`lmcache/integration/vllm/single_flight.py`) keeps the
scheduler-side `LMCacheMPConnector` from loading the same KV into one engine
more than once at a time.

## The problem

vLLM loads KV from a connector asynchronously. The request that loads sits in
`WAITING_FOR_REMOTE_KVS`, and its blocks enter vLLM's prefix cache only when
the whole load has landed and the scheduler next reaches that request. Until
then every other request with the same prefix sees a local miss, gets a hit
from LMCache, and loads its own copy into its own GPU blocks.

When N requests branch from one context that is in LMCache and not on the GPU,
the context is therefore moved to the GPU up to N times and held up to N times
in GPU memory. The copies are freed when their requests finish, but while they
live they can push the engine into preemption.

## The rule

A request that shares its prefix with a load in flight waits for that load.
`get_num_new_matched_tokens` returns `(None, False)` for it ("ask again
later"), so it sends no lookup and allocates no blocks. Once the load is
published, vLLM reports the shared part as a local hit and the request looks
up only what is left.

| Connector call | `InflightLoads` call |
|---|---|
| `update_state_after_alloc`, for a request that will load | `started()` |
| `get_num_new_matched_tokens` | `should_wait()` |
| `update_connector_output`, for `finished_recving` | `landed()` |
| `build_connector_meta` | `sweep()` |
| request cleanup | `forget()` |

Every call runs on the scheduler thread.

Prefixes are compared through `Request.block_hashes`. The hashes are chained
and cover cache salt and LoRA, so equal hashes at index `i` mean the two
prompts are interchangeable through block `i`, and the shared length is found
by binary search.

## Why the rules are what they are

**A load is recorded when blocks are allocated for it, not when the lookup
answers.** Between the two, vLLM may still decline the request (no free
blocks), and then nothing is loading.

**A landed load stays recorded until the scheduling pass ends.** vLLM
publishes the blocks when the pass reaches the loading request. A request
examined earlier in that pass still sees a local miss; without the record it
would start a second load one step before the first becomes usable.

**The loader's own local part must be shared too.** A load of tokens
`[start, end)` means the loader already held `[0, start)` in local blocks. A
request waits only if it holds at least `start` tokens locally, otherwise it
would still miss after the load lands.

**A request waits only if it gains at least half of the load**
(`MIN_SHARED_FRACTION`). Two prompts that share a system prompt and then
diverge would otherwise wait for each other's long, unshared tails.

**Short loads are ignored** (`MIN_LOAD_TOKENS`, 256). Waiting costs at least
one scheduler pass, more than loading a chunk twice.

**No request waits forever.** A waiting request is released when

- the load lands and the pass that publishes it ends,
- the loading request finishes or is aborted (`forget()`),
- the load fails: the worker reports it as finished with invalid blocks, so it
  lands and is swept like any other, and vLLM publishes nothing,
- it has waited `WAIT_TIMEOUT_S` (10 s). A request that timed out never waits
  again.

In the last three cases the request falls back to today's behavior: it looks
up and loads for itself.

## Scope

Single flight is on by default (`lmcache.mp.single_flight`) for models with
one KV cache group. There the block-hash unit equals the scheduler block, and
a prefix-cache hit reaches as far as the loaded blocks do. With several groups
(hybrid models) vLLM may hash at a finer unit and the hit depends on each
group's manager, so a load does not tell what a follower will find; those
models keep loading per request.

## Cost

A follower that arrives while a load is in flight starts one scheduling pass
later than it would with its own copy, because the blocks are published one
pass after they land.

## Measurements

One RTX PRO 6000 Blackwell (96 GB), Qwen3-8B (bf16), vLLM 0.35.0rc1,
`lmcache server --l1-size-gb 64 --eviction-policy LRU` from the same tree,
256-token chunks. Each run starts with the contexts in L1 and an empty GPU
prefix cache. Loaded volume is vLLM's `external_prefix_cache_hits` counter
times 147,456 bytes per token.

100 requests sent at once, each a 32,768-token context plus 64 own tokens,
128 output tokens; three bursts on three contexts:

| | `dev` | single flight |
|---|---|---|
| Contexts loaded | 45 (217.4 GB) | 3 (14.5 GB) |
| Preemptions | 49 | 0 |
| Burst completion | 6.9–7.0 s | 5.8–5.9 s |
| TTFT p50 / p90 | 1.75–1.87 / 2.95–2.99 s | 1.92–2.06 / 2.01–2.15 s |

TTFT p50 is higher because the followers wait for the first load instead of
starting their own; the tail is lower because nothing is preempted.

Steady arrivals: a new 32,768-token context every 20 s, its branches (context
plus 64 own tokens, 128 output tokens) arriving evenly; 7 contexts, three runs
of each version:

| Branches per second | | `dev` | single flight |
|---|---|---|---|
| 3 | Contexts loaded | 11, 11, 14 | 7, 7, 7 |
| 3 | Mean inter-token latency, p95 | 33.6–34.6 ms | 32.1 ms |
| 3.5 | Contexts loaded | 10, 13, 15 | 7, 7, 7 |
| 3.5 | Completed requests per second | 3.27, 2.32, 2.20 | 3.32, 3.32, 3.32 |
| 3.5 | Mean inter-token latency, p95 | 63.8, 341.7, 399.1 ms | 48.6, 48.7, 49.5 ms |

At 3.5 branches per second the engine is close to its limit. The extra loads
are then enough to make requests queue, queued requests overlap the next load
more often, and two of the three `dev` runs did not recover.

## Known gaps

- Hybrid models are out of scope (see Scope).
- A landed load is forgotten when the pass ends even if that pass stopped
  before it reached the loading request. vLLM examines waiting requests in
  queue order, so with first-come-first-served scheduling the loader is
  reached before its followers in a later pass. With priority scheduling a
  follower can be examined first; it then loads its own copy.
- Requests on different engines are independent: each engine loads its own
  copy.
- The wait is not reported as a metric.
