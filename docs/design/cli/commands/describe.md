# `lmcache describe` — Design & Implementation Plan

**Status:** Proposal  |  **Date:** 2026-03-19

## Context

The CLI framework (Phase 0) is complete — `BaseCommand`, `Metrics`, `MockCommand`,
and entry point are all working. The next step (Phase 1 per
[commands.md](../commands.md)) is to implement `lmcache describe kvcache`, which
provides a rich status dashboard of a running LMCache KV cache service.

`describe engine` (Phase 2) is now implemented — see the
[`describe engine`](#lmcache-describe-engine) section below.

---

## Command UX

```bash
$ lmcache describe kvcache --url http://localhost:8000

============ LMCache KV Cache Service ============
Health:                                  OK
gRPC endpoint:                           grpc://localhost:5555
HTTP endpoint:                           http://localhost:8000
Engine type:                             blend
Chunk size:                              256
L1 capacity (GB):                        60.00
L1 used (GB):                            42.30 (70.5%)
Eviction policy:                         LRU
Cached objects:                          1024
Active sessions:                         3
Uptime:                                  2h 14m 32s
------ Model: meta-llama/Llama-3.1-70B-Instruct ---
World size:                              4
GPU IDs:                                 0, 1, 2, 3
Num layers:                              80
Num blocks:                              2048
Cache size per token (bytes):            327680
--- Kernel group 0 (meta-llama/Llama-3.1-70B-Instruct) ---
Kernel group index:                      0
Engine group index:                      0
Object group index:                      0
Num layers:                              80
Slots per block:                         128
Dtype:                                   torch.float16
MLA:                                     False
Attention backend:         vLLM non-MLA flash attention
Engine KV shape:           NL x [2, NB, BS, NH, HS]
Engine KV tensor shape:    80 x [2, 2048, 128, 8, 128]
----------- L2: NixlStoreL2Adapter ------------
Type:                          NixlStoreL2Adapter
Health:                                  OK
Backend:                                 nixl_rdma
Stored objects:                          512
Pool used:                     480 / 512 (93.8%)
==================================================
```

JSON output collects model and L2 adapter sections into lists for easier
programmatic access:

```json
{
  "title": "LMCache KV Cache Service",
  "metrics": {
    "health": "OK",
    "url": "http://localhost:8000",
    "engine_type": "blend",
    ...
    "models": [
      {
        "model": "meta-llama/Llama-3.1-70B-Instruct",
        "world_size": 4,
        "gpu_ids": "0, 1, 2, 3",
        "num_layers": 80,
        "num_blocks": 2048,
        "cache_size_per_token": 327680
      }
    ],
    "kernel_groups": [
      {
        "model": "meta-llama/Llama-3.1-70B-Instruct",
        "kernel_group_idx": 0,
        "engine_group_idx": 0,
        "object_group_idx": 0,
        "num_layers": 80,
        "slots_per_block": 128,
        "dtype": "torch.float16",
        "is_mla": false,
        "attention_backend": "vLLM non-MLA flash attention",
        "engine_kv_shape": "NL x [2, NB, BS, NH, HS]",
        "engine_kv_concrete_shape": "80 x [2, 2048, 128, 8, 128]"
      }
    ],
    "l2_adapters": [
      {
        "type": "NixlStoreL2Adapter",
        "health": "OK",
        "backend": "nixl_rdma",
        "stored_object_count": 512,
        "pool_used": "480 / 512 (93.8%)"
      }
    ]
  }
}
```

The optional `shared_dram_budget` section requires all active registrations to
confirm a shared host DRAM pool on the same indexed CUDA device and at least
one local DRAM L1. When all L1s are local DRAM, reuse the daemon's configured
DRAM size and the overview's capacity and usage. Otherwise read the local
manager's counters directly, summing only if several managers contribute.
The daemon supplies the node memory estimate and its source. The terminal labels
the section **Shared DRAM** and formats sizes in GB using the overview's binary
conversion. It adds local allocator capacity and usage when other L1 tiers
are present. JSON retains the byte fields for every qualifying topology.

Per-model sections are generated for each unique `(model_name, world_size)` pair
registered with the engine. The model section carries the context-wide fields —
`num_layers`, `num_blocks`, and `cache_size_per_token` — and is followed by one
**kernel group** section per kernel group, since a hybrid model's groups can
differ in geometry.

Each kernel group section includes:

- **Kernel / engine / object group index** — the group's identity:
  `kernel_group_idx` enumerates the manager's kernel groups, `engine_group_idx`
  is the paged-block address space (0 for non-hybrid), and `object_group_idx` is
  the owning object group.
- **Num layers** and **Slots per block** — the group's layer count and
  `shape_desc.bs`.
- **Dtype** and **MLA** — the group's torch dtype and MLA flag.
- **Attention backend** — which attention implementation is active (e.g.,
  `vLLM non-MLA flash attention`, `vLLM MLA`, `SGLang MHA`), derived from the
  `EngineKVFormat` enum.
- **Engine KV shape** — the symbolic tensor layout using short names matching the
  `EngineKVFormat` enum (NB=num_blocks, NL=num_layers, BS=block_size, NH=num_heads,
  HS=head_size, PBS=page_buffer_size). E.g., `NL x [2, NB, BS, NH, HS]`.
- **Engine KV tensor shape** — the same layout with actual numeric values substituted
  from the group's `shape_desc` (e.g., `80 x [2, 2048, 128, 8, 128]`), so it is
  group-accurate.

L2 adapter sections are generated for each adapter in
`storage_manager.l2_adapters`. Fields shown depend on the adapter type:

- **Type** and **Health** — always shown.
- **Backend** — Nixl adapter backend (e.g., `nixl_rdma`).
- **Base path** — filesystem adapter storage directory.
- **Stored objects** — number of cached objects (Mock, Nixl).
- **Used** — size used vs capacity with percentage (Mock).
- **Pool used** — pool slots used vs total with percentage (Nixl).

---

## `lmcache describe engine`

`describe engine` is the engine-side counterpart to `describe kvcache`. Where
`kvcache` inspects the LMCache service, `engine` inspects the **inference
engine** (vLLM) that LMCache is paired with, reading only the engine's own HTTP
surface.

```bash
$ lmcache describe engine --url http://localhost:8000

================ Inference Engine ================
Model:                  meta-llama/Llama-3.1-8B-Instruct
Max context (tokens):   131072
Status:                 OK
Running requests:       3
-------- Cache hits (since engine start) ---------
Prefix cache queries (tokens):                1088
Prefix cache hits (tokens):                    512
Prefix cache hit rate (%):                   47.10
External cache queries (tokens):               576
External cache hits (tokens):                  544
External cache hit rate (%):                 94.40
==================================================
```

```json
{
  "title": "Inference Engine",
  "metrics": {
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "max_context": 131072,
    "status": "OK",
    "running_requests": 3,
    "cache_hits": {
      "prefix_cache_query_tokens": 1088,
      "prefix_cache_hit_tokens": 512,
      "prefix_cache_hit_rate": 47.1,
      "external_cache_query_tokens": 576,
      "external_cache_hit_tokens": 544,
      "external_cache_hit_rate": 94.4
    }
  }
}
```

### Data sources

Unlike `kvcache` (a single `/status` call), `engine` composes three vLLM
endpoints, so no LMCache-server cooperation is required:

| Display label | Machine key | Source |
|---|---|---|
| Model | `model` | `/v1/models` → `data[0].id` |
| Max context (tokens) | `max_context` | `/v1/models` → `data[0].max_model_len` |
| Status | `status` | `/health` HTTP 200 → `"OK"` / `"UNHEALTHY"` |
| Running requests | `running_requests` | `/metrics` → sum of `vllm:num_requests_running` series |
| Prefix cache queries (tokens) | `cache_hits.prefix_cache_query_tokens` | `/metrics` → sum of `vllm:prefix_cache_queries_total` |
| Prefix cache hits (tokens) | `cache_hits.prefix_cache_hit_tokens` | `/metrics` → sum of `vllm:prefix_cache_hits_total` |
| Prefix cache hit rate (%) | `cache_hits.prefix_cache_hit_rate` | hits / queries × 100, one decimal |
| External cache queries (tokens) | `cache_hits.external_cache_query_tokens` | `/metrics` → sum of `vllm:external_prefix_cache_queries_total` |
| External cache hits (tokens) | `cache_hits.external_cache_hit_tokens` | `/metrics` → sum of `vllm:external_prefix_cache_hits_total` |
| External cache hit rate (%) | `cache_hits.external_cache_hit_rate` | hits / queries × 100, one decimal |

All `/metrics` rows come from **one** fetch, summed over the `model_name` and
`engine` series:

- **Prefix cache** is vLLM's own GPU prefix cache.
- **External cache** is the KV connector (LMCache). vLLM queries it only for the
  tokens its prefix cache missed, so its queries are usually fewer than the
  prefix cache's. vLLM registers these counters even without a KV connector
  (verified on vLLM 0.32), where they stay at 0 and the external hit rate is
  `N/A`. An engine that does not export them (older vLLM) gets `N/A` rows.
- **"Since engine start".** Both are cumulative vLLM counters.

`--url` defaults to `http://localhost:8000` (the engine default; `kvcache`
defaults to `http://localhost:8080`).

### Error handling

| Condition | Behavior |
|---|---|
| `/v1/models` unreachable / errors | Print error to stderr, exit 1 (same as `kvcache`) |
| `/health` not reachable or non-200 | `Status: UNHEALTHY` (does not fail the command) |
| `/metrics` unreachable, silent for 2 s, or a metric absent | Affected rows (`Running requests`, `cache_hits.*`) are `N/A` (best-effort; metrics are informational) |
| A hit counter is 0 queries (no traffic yet) | That hit rate is `N/A`; token counts show `0` |
| Empty model list | `Model` / `Max context` render as `N/A` |

The `/health` and `/metrics` lookups are intentionally non-fatal: an engine that
is up but has metrics disabled, or is momentarily unhealthy, still yields a
useful report rather than a hard failure. Only the primary `/v1/models` fetch
exits non-zero on failure.

Because `/metrics` is optional, it is fetched with a 2 s timeout instead of the
10 s used for `/v1/models` and `/status`. `describe kvcache` uses the same short
timeout. It is a socket timeout, so it bounds **inactivity** (connecting and
each read), not the whole fetch:

- A `/metrics` that hangs is cut off after about 2 s, and its rows are `N/A`.
- A `/metrics` that keeps trickling bytes can take longer, because each read
  resets the timeout. A hard deadline on the whole fetch would need a worker
  thread (or a chunked read that can still overshoot by one timeout); a real
  metrics page is a few KB served in milliseconds, so that machinery is not
  worth it for this case.

---

## Design Decisions

### 1. Sub-target as positional argument

```
lmcache describe kvcache --url http://localhost:8000
lmcache describe engine  --url http://localhost:8000
```

Uses a positional `target` argument with `choices=["kvcache", "engine"]`,
matching the `describe {kvcache,engine}` pattern in
[commands.md](../commands.md). Each target resolves its own default `--url`
(`8080` for `kvcache`, `8000` for `engine`) via the `DEFAULT_URLS` map.

### 2. `--url` points to the HTTP endpoint

The original design doc example shows `--url localhost:5555` (gRPC port), but also
states that `describe kvcache` "gathers data from ... `/status` (HTTP)". The
HTTP `/status` endpoint already exposes **all** data needed (engine type, chunk
size, L1 memory, eviction policy, cached objects, health, sessions, etc.). Using
HTTP as the sole data source keeps the CLI simple — no request client needed.

`--url` accepts the HTTP base URL (e.g., `http://localhost:8000`). The command
normalizes it (adds `http://` if missing) and appends `/status`.

### 3. Output fields mapped from `/status`

| Display label | Machine key | Source in `/status` response |
|---|---|---|
| Health | `health` | `is_healthy` → `"OK"` / `"UNHEALTHY"` |
| gRPC endpoint | `grpc_endpoint` | `grpc_endpoint` **(new — see Server-Side Changes)** |
| HTTP endpoint | `http_endpoint` | `http_endpoint` **(new — see Server-Side Changes)** |
| Engine type | `engine_type` | `engine_type` |
| Chunk size | `chunk_size` | `chunk_size` |
| L1 capacity (GB) | `l1_capacity_gb` | Sum of `storage_manager.l1_managers.<tag>.memory_total_bytes` / 1024^3 |
| L1 used (GB) | `l1_used_gb` | Sum of `storage_manager.l1_managers.<tag>.memory_used_bytes` / 1024^3, with used / total × 100 for % |
| Eviction policy | `eviction_policy` | Distinct `storage_manager.l1_eviction_controllers.<tag>.eviction_policy` values, comma-separated |
| Cached objects | `cached_objects` | Sum of `storage_manager.l1_managers.<tag>.total_object_count` |
| Per-L1 sections (only with more than one L1) | `l1_managers` (list) | One entry per tag: `tag`, `backend`, `capacity_gb`, `used_gb`, `cached_objects`, `eviction_policy` |

The per-tag maps are read because `/status` sends them for any number of L1s,
while the single-L1 keys (`l1_manager`, `l1_eviction_controller`) are omitted
when several L1s are configured.
| Active sessions | `active_sessions` | `active_sessions` |
| Uptime | `uptime` | `uptime_seconds` **(new — see Server-Side Changes)**, formatted as `Xh Ym Zs` |

#### Cache hits from `/metrics`

`/status` has no hit counts, but the server's lookup metrics subscriber
(`lmcache/v1/mp_observability/subscribers/metrics/lookup.py`) already exports
them as Prometheus counters on `GET /metrics`, on the same HTTP port. The CLI
reads that page and adds a `cache_hits` section, so answering "is LMCache
hitting?" needs no new server field and no second source of truth
([#6871](https://github.com/LMCache/LMCache/issues/6871)).

```text
-------- Cache hits (since server start) ---------
Lookup requested (tokens):                    1024
Lookup hits (tokens):                          768
Lookup hit rate (%):                         75.00
L1 hits (tokens):                              512
L2 hits (tokens):                              256
Request hit rate (%):                        77.70
```

| Display label | Machine key (`cache_hits.*`) | Source counter on `/metrics` |
|---|---|---|
| Lookup requested (tokens) | `lookup_requested_tokens` | `lmcache_mp_lookup_requested_tokens_total` |
| Lookup hits (tokens) | `lookup_hit_tokens` | `lmcache_mp_lookup_hit_tokens_total` |
| Lookup hit rate (%) | `lookup_hit_rate` | hits / requested × 100, one decimal |
| L1 hits (tokens) | `l1_hit_tokens` | `lmcache_mp_lookup_hit_l1_tokens_total` |
| L2 hits (tokens) | `l2_hit_tokens` | `lmcache_mp_lookup_hit_l2_tokens_total` |
| Request hit rate (%) | `request_hit_rate` | `lmcache_mp_lookup_request_hit_tokens_total` / `lmcache_mp_lookup_prompt_tokens_total` × 100 |

- **Aggregation.** Each counter is summed across its `model_name` and
  `cache_salt` series, so the section describes the whole server.
- **Two rates.** The lookup rate counts only chunk-aligned tokens, which is what
  LMCache can serve. The request rate divides by the whole prompt and includes
  the engine's own prefix-cache hits, so it is the closer match to the prefill
  work the user actually skipped.
- **"Since server start".** The counters are cumulative OpenTelemetry
  instruments and `POST /metrics/reset` is a no-op, so the section label states
  the window rather than implying a recent rate.
- **Degradation.** Hit data is informational. If `/metrics` is unreachable or
  unparsable, or a counter is absent (metrics disabled, older server), the
  affected rows are `N/A` and `describe` still succeeds. A rate is `N/A` when
  its denominator is 0, i.e. before the first lookup.

### 4. HTTP client: stdlib `urllib`

No new dependencies. Uses `urllib.request` following the same pattern as the
existing `lmcache/tools/mp_status_viewer/__main__.py`.

### 5. Error handling

| Condition | Behavior |
|---|---|
| Connection refused / timeout | Print error to stderr, exit 1 |
| HTTP 503 (engine not initialized) | Print "Server unhealthy: engine not initialized", exit 1 |
| Missing fields in response | Display as `N/A` (Metrics default for `None` values) |
| `/metrics` unreachable, silent for 2 s, truncated, unparsable, missing a hit counter, or reporting `NaN`/`Inf` | Affected `cache_hits` rows are `N/A`; exit code unchanged |

---

## Server-Side Changes

Three fields in the design doc's `describe kvcache` output are **not currently
available** from `/status`. The following changes surface them.

### 1. Add `start_time` to `MPCacheServer` → expose `uptime_seconds`

**File:** `lmcache/v1/multiprocess/server.py`

`MPCacheServer.__init__()` (line 147) records `self._start_time = time.monotonic()`
at construction. `report_status()` (line 696) includes a new field:

```python
"uptime_seconds": time.monotonic() - self._start_time,
```

The CLI formats this as a human-readable string (e.g., `2h 14m 32s`).

### 2. Pass endpoint addresses into `MPCacheServer` → expose in status

**File:** `lmcache/v1/multiprocess/server.py`

Currently `MPCacheServer` does not know the gRPC or HTTP addresses — those live in
`MPServerConfig` and `HTTPFrontendConfig`, which are only available in
`run_cache_server()` / `run_http_server()`.

**Option A — engine constructor params:** Add optional `grpc_endpoint: str | None`
and `http_endpoint: str | None` kwargs to `MPCacheServer.__init__()`. Callers
(`run_cache_server` at line 787, and the blend variant) pass these when available.
`report_status()` includes them.

**Option B — set after construction:** Add setter methods or attrs that
`run_cache_server()` / `run_http_server()` set after creating the engine, before
returning it. This avoids changing the constructor signature.

**Recommendation:** Option A is simpler and more explicit.

```python
# In run_cache_server() (line 787):
engine = MPCacheServer(
    storage_manager_config=storage_manager_config,
    chunk_size=mp_config.chunk_size,
    hash_algorithm=mp_config.hash_algorithm,
    grpc_endpoint=f"grpc://{mp_config.host}:{mp_config.port}",
)

# In run_http_server() lifespan (line 77):
# After engine is created, set http_endpoint:
engine.http_endpoint = f"http://{http_config.http_host}:{http_config.http_port}"
```

Note: The gRPC endpoint is known at `run_cache_server()` time, but the HTTP
endpoint is only known in `run_http_server()`. Since `run_http_server()` calls
`run_cache_server(return_engine=True)` and gets back the engine, it can set
`http_endpoint` after construction. So a hybrid approach works:
- `grpc_endpoint` passed via constructor (always available)
- `http_endpoint` set as an attribute after construction (only when HTTP frontend
  is enabled)

`report_status()` returns both:

```python
"grpc_endpoint": self.grpc_endpoint,
"http_endpoint": getattr(self, "http_endpoint", None),
```

### 3. Blend server

The blend server is not a separate server: `--engine-type blend` composes
`BlendModule` (`lmcache/v1/multiprocess/modules/blend.py`) into the same
`MPCacheServer`, so the `start_time`, `grpc_endpoint`, and `http_endpoint`
additions above cover it. `BlendModule.report_status()` only contributes the
module's own fields.

### Summary of server-side changes

| Field | Where | Change |
|---|---|---|
| `uptime_seconds` | `MPCacheServer.__init__` + `report_status()` | Record `time.monotonic()` at init, compute delta in status |
| `grpc_endpoint` | `MPCacheServer.__init__` + `run_cache_server()` | New constructor kwarg, passed from `MPServerConfig` |
| `http_endpoint` | `run_http_server()` lifespan + `report_status()` | Set on engine after construction when HTTP is enabled |

### 4. Expose engine KV format, shape, and attention backend in `kv_cache_layout`

**Files:** `lmcache/v1/common/utils.py`, `lmcache/v1/platform/devices/cuda/cache_context.py`, `lmcache/v1/multiprocess/server.py`

Helper functions in `utils.py` (derived from `legible_print_engine_kv_format()`):
- `get_engine_kv_shape_description(engine_kv_format)` — symbolic shape (e.g., `NL x [2, NB, BS, NH, HS]`)
- `get_attention_backend(engine_kv_format)` — backend name (e.g., `vLLM non-MLA flash attention`)
- `get_concrete_engine_kv_shape(kv_caches, engine_kv_format)` — whole-context shape with actual values
- `get_concrete_engine_kv_shape_from_shape_desc(shape_desc, engine_kv_format)` — **group-accurate** shape with actual values, read from a single kernel group's `PageBufferShapeDesc` (used by `report_status`)

`report_status()` is organised **per kernel group**: a small set of context-wide
fields at the top level, plus a `kernel_groups` list where each entry is
self-describing. The format-derived fields (`engine_kv_format`, `engine_kv_shape`,
`attention_backend`, `is_mla`) and the group-accurate `engine_kv_concrete_shape`
live inside each group:

```python
"kv_cache_layout": {
    "num_layers": 80,
    "num_blocks": 2048,
    "cache_size_per_token": 327680,
    "kernel_groups": [
        {
            "kernel_group_idx": 0,
            "engine_group_idx": 0,
            "object_group_idx": 0,
            "num_layers": 80,
            "layer_indices": [0, 1, ...],
            "tokens_per_block": 128,
            "slots_per_block": 128,
            "dtype": "torch.float16",
            "engine_kv_concrete_shape": "80 x [2, 2048, 128, 8, 128]",
            "is_mla": false,
            "engine_kv_format": "NL_X_TWO_NB_BS_NH_HS",
            "engine_kv_shape": "NL x [2, NB, BS, NH, HS]",
            "attention_backend": "vLLM non-MLA flash attention",
        },
    ],
}
```

---

## CLI Implementation

### New file: `lmcache/cli/commands/describe.py`

```python
class DescribeCommand(BaseCommand):
    name() → "describe"
    help() → "Show detailed status of a running LMCache service."

    add_arguments(parser):
        parser.add_argument("target", choices=["kvcache", "engine"],
                            help="What to describe.")
        parser.add_argument("--url", default=None,
                            help="Server URL (per-target default applied)")

    execute(args):
        if args.url is None:
            args.url = DEFAULT_URLS[args.target]
        if args.target == "kvcache":
            self._describe_kvcache(args)
        elif args.target == "engine":
            self._describe_engine(args)

    _describe_kvcache(args):
        1. Normalize URL (ensure http:// prefix)
        2. Fetch JSON from {url}/status (timeout=10s)
        3. On error: print to stderr, sys.exit(1)
        4. Extract fields from nested response dict
        5. Format uptime_seconds → "Xh Ym Zs"
        6. Format L1 used bytes → "XX.XX (YY.Y%)"
        7. Build flat Metrics via self.create_metrics() (width=48)
        8. metrics.emit()
```

Module-level helpers:

```python
def _fetch_json(url: str, timeout: int = 10) -> dict:
    """GET *url*, return parsed JSON. Raises on HTTP/network errors."""

def _normalize_url(url: str) -> str:
    """Ensure URL has http:// scheme, strip trailing slash."""

def _fmt_uptime(seconds: float) -> str:
    """Format seconds as 'Xh Ym Zs'."""

def _fmt_used_gb(used_bytes: int, ratio: float) -> str:
    """Format as 'XX.XX (YY.Y%)'."""
```

### Modify: `lmcache/cli/commands/__init__.py`

Add import and registry entry:

```python
from lmcache.cli.commands.describe import DescribeCommand

ALL_COMMANDS: list[BaseCommand] = [
    MockCommand(),
    DescribeCommand(),
]
```

### Patterns to follow

- **Reuse `BaseCommand.create_metrics()`** — auto-handles `--format` and `--output`
  flags (see `base.py`).
- **Flat metrics, no sections** — all fields at top level, matching the design doc
  output style. Use `metrics.add(key, label, value)` directly.
- **Width = 48** — matches the divider width in `commands.md` examples.

---

## Verification

1. **Unit test:** Test `_normalize_url()`, `_fmt_uptime()`, `_fmt_used_gb()`, and
   field extraction logic with a synthetic `/status` response dict (no live
   server needed).
2. **Manual test against running server:**
   ```bash
   lmcache describe kvcache --url http://localhost:8000
   lmcache describe kvcache --url http://localhost:8000 --format json
   lmcache describe kvcache --url localhost:8000          # auto-prefix http://
   lmcache describe kvcache --url http://localhost:8000 --output status.json
   lmcache describe kvcache --url http://localhost:9999   # connection refused → exit 1
   ```
3. **JSON output:** Verify machine keys are snake_case and values are raw types
   (not display-formatted strings), except `l1_used_gb` and `uptime` which include
   human-readable formatting.
