# Worker Liveness Tracking and Reaping (Multiprocess Mode)

Covers the MP server (`lmcache/v1/multiprocess/`) and the shared client
heartbeat used by the vLLM, SGLang, and ATOM multiprocess adapters.

## 1. Problem

When an engine worker dies without sending `UNREGISTER_KV_CACHE` (SIGKILL,
OOM-kill, node loss), its per-instance state leaks on the MP server forever: the
LMCache-driven `ContextEntry` (a `GPUCacheContext` holding CUDA IPC handles), the
`EngineDrivenContextEntry` + `TransferStrategy` pair, and any blend-mode
per-instance state (e.g. CB rope caches). Nothing observes worker death; on a
shared server, leaked contexts accumulate until device memory is exhausted.

Worse, `instance_id` is `os.getpid()`: containerized pods reuse small PIDs, so a
new worker can register with a dead worker's id, and the idempotent register
silently binds it to the stale context — wrong IPC handles, corrupted transfers.

## 2. Design Overview

The server already receives a periodic signal from every actively serving worker:
the heartbeat PING. The design adds the worker's `instance_id` to that message,
stamps `last_seen` on the per-instance entries that already exist, and runs one
periodic scan that reaps entries silent longer than a timeout via the same cleanup
as a client unregister. `HeartbeatThread` centralizes the probe, health-edge,
recovery-before-healthy, and stop-race behavior; each adapter still chooses when
to start it and how to recover. A live worker pings every interval, refreshing its
`last_seen`, so it is never reaped while alive. Entries that never produced a
liveness signal fall under a generous registration grace. On a genuine outage
the heartbeat's pings fail, clearing `health_event`; when the server returns the
unhealthy-to-healthy edge fires the adapter's recover callback, which re-registers
— a noop when the entry survived.

```
engine worker adapter                            MP server
+---------------------------+                   +--------------------------------------+
| HeartbeatThread           |   PING [id]       | ManagementModule                     |
|  (instance_id, 10s)  -----+------------------>|  ping(id) -> touch_instance(id)      |
|  adapter-owned start,     |   (NORMAL pool)   |  reaper thread (scan = timeout/4)    |
|   (starts healthy)        |                   |   -> reap_stale_instances(           |
|  unhealthy->healthy edge  |                   |        timeout, registration_grace)  |
|   -> re-register callback |   REGISTER        |   -> drop_instance_state(id) fan-out |
|                           +------------------>|        |                |            |
| register_kv_caches        |   STORE/RETRIEVE  |        v                v            |
|  (no pings until traffic) |   (refresh too)   | LMCacheDriven/          Blend        |
|                           |                   |  EngineDriven           (CB rope     |
|                           |                   |  TransferModule          dropped)    |
|                           |                   |  Entry{.., last_seen,               |
|                           |                   |   has_liveness_signal}               |
+---------------------------+                   |  _lock (leaf); pop -> cleanup        |
                                                +--------------------------------------+
```

## 3. Protocol Change

The PING payload changes in place from `[]` to `[int | None]`; the response stays
`bool`, always `True`. `None` marks an untracked prober, including schedulers
with KV events disabled. Event-enabled schedulers pass their UUID-derived
subscription identity; the event module refreshes the subscription without
creating a transfer registration. PING keeps its BLOCKING
dispatch on the NORMAL thread pool. SERIALIZED dispatch was considered but rejected:
SERIALIZED runs on the MQ main loop, where a slow `REGISTER_KV_CACHE` (also SERIALIZED) would
block PING and make a live worker look dead. Sharing the NORMAL pool is in fact
desirable — if the pool cannot answer PING within the heartbeat timeout, the
worker *should* enter degraded mode (the same back-pressure signal). The payload
change is wire-visible, so both sides upgrade together (Section 7).

## 4. Instance ID Generation

The worker adapter replaces `os.getpid()` with
`uuid.uuid4().int & ((1 << 63) - 1)`, INFO-logged at construction so operators can
correlate reap warnings with a specific pod. `uuid4` reads OS entropy (identically
seeded processes cannot collide); the 63-bit mask keeps the value int64-safe.
Every id-carrying request reads the same field, so no other payloads change.

## 5. Server Side

### 5.1 Liveness state and two-tier windows

`ContextEntry` (LMCache-driven) and `EngineDrivenContextEntry` gain
`last_seen: float` (`time.monotonic()`) and `has_liveness_signal: bool`, latched
only by PING. The flag selects the staleness window: an entry that has pinged
provably runs the heartbeat protocol and is judged on the reap timeout; one that
never pinged (e.g. still warming under lazy start) is judged on the generous
registration grace. `last_seen` is refreshed by PING (`touch_instance`: refresh
if present, never insert), register (create and NOOP paths), and every transfer
path, so a worker mid-transfer is never reaped; traffic never latches the flag.

### 5.2 Locking

The reaper runs on its own thread, so the per-instance dicts are now mutated off
the MQ handler threads. Each transfer module gains one `threading.Lock` so the
reaper's scan-and-pop cannot race a concurrent register/unregister/transfer (which
would otherwise corrupt the dict or hand out a half-removed entry). In
`EngineDrivenTransferModule` the context and strategy dicts mutate as a pair under
that lock, so a reap racing a re-register can never strand a fresh context without its
strategy. It is a leaf lock — never held across context construction, storage
calls, or any other component — so no thread ever holds two locks. External
readers use the locked accessors `get_and_touch_context_entry` (get-and-refresh) and
`context_entries_snapshot` instead of touching the dict directly.

### 5.3 Reaper

`ManagementModule` (the PING owner) owns the reaper thread, scanning every
`reap_timeout / 4`. Each scan calls `reap_stale_instances` on every target: under
the module lock, collect ids whose staleness exceeds their window and pop them;
outside the lock, run the same cleanup as a client unregister and log a WARNING
per instance (repeated reaps of one id signal a too-small timeout). Reaped ids are
then passed to `drop_instance_state(id)` on every target; `BlendModule` drops
the reaped instance's per-instance CB state (e.g. rope state) there. (It no longer
mirrors the GPU cache context — that mirror was removed upstream, so reaping the
GPU entry now frees the context directly.) Collect+pop shares the module lock with
register's refresh, serializing every register-vs-reap race; on close, the reaper
is stopped and joined before any module clears state.

### 5.4 Public protocol and config

```python
class InstanceLivenessTarget(Protocol):
    # All methods default to a no-op; an implementer overrides only its role.
    def touch_instance(self, instance_id: int) -> None: ...
    def reap_stale_instances(
        self, reap_timeout_s: float, registration_grace_s: float
    ) -> list[int]: ...
    def tracked_instance_count(self) -> int: ...
    def drop_instance_state(self, instance_id: int) -> None: ...
```

One protocol covers both reaper-driven roles. The transfer modules override the
liveness methods (`touch`/`reap`/`count`); `BlendModule` overrides only
`drop_instance_state` to drop its mirrored CB state. `ManagementModule` receives
all targets in a single injected list. (Earlier a separate one-method
`InstanceReapListener` held `drop_instance_state`; it was folded in since only
`BlendModule` ever implemented it.)

Config: `worker_reap_timeout_seconds` (default `120.0`; `0` disables, otherwise
`>= 30.0`) and `worker_registration_grace_seconds` (default `3600.0`; `>=` the
reap timeout — a tighter grace would reap warming workers faster than crashed
ones), with matching CLI flags. Keep the timeout `>= 3 x` the client's
`lmcache.mp.heartbeat_interval` so a few missed pings never reap a live worker;
the worker adapter warns at startup when `3 x interval` exceeds the 30 s floor.

## 6. Adapter Side

### 6.1 Start policy

The shared heartbeat does not choose its start time. vLLM with the readiness hook
defers GPU KV registration until its startup-ready callback and starts the
heartbeat after successful registration, before accepting requests. Older vLLM
warns, registers immediately, and retains lazy heartbeat startup on the first
cache operation.
SGLang and ATOM start after successful KV-cache registration. SGLang constructs
its connector after model warmup and final KV sizing, so no first cache operation
is required to keep an idle worker live. The registration grace still covers
clients that start heartbeats lazily and interrupted registration/ACK exchanges.
Each adapter starts
its heartbeat healthy, so initial work is not gated.
A live worker then pings every interval, refreshing its server-side `last_seen`,
so it is never reaped while alive. The recover callback re-registers after an
outage or, for vLLM, a missing registration (Section 6.2). vLLM and SGLang report
or return failed placeholders for cache work dropped while unhealthy, so their schedulers can
recompute instead of hanging.

### 6.2 Recovery after a reap

vLLM workers use `ping_registered(instance_id, registration_type)` after
registration. It refreshes the same liveness targets as PING, but reports
whether the selected primary KV registration exists. Transfer-module factories
contribute registration RPC names and owners through `ModuleBuildContext`.
The check and refresh share the owner's registry lock. Ordinary PING and
other adapters keep their existing behavior.

| Probe result | Worker behavior |
|---|---|
| `True` | Registration exists. Recover first if the worker was unhealthy. |
| `False` | Server answered but registration is missing. Clear health, then recover. |
| No response / RPC failure | Keep health cleared and retry on a later heartbeat. |

Recovery reuses the existing chunk-size check and ACK-before-publish context
replacement. Failure leaves the worker unhealthy and retries on the next
reachable probe. During sleep, the worker uses ordinary PING and recovery
respects `unregister_kv_caches()` until `restore_kv_caches()` re-backs the KV.
The primary probe does not detect independent loss of optional QStore state.
After a registration probe RPC failure, the worker checks `get_experimental`.
If the server responds without advertising `ping_registered`, the worker uses
ordinary PING for that heartbeat. This lets an upgraded worker use a server
that still supports the ordinary PING payload. Ordinary PING refreshes
liveness without checking for a missing registration.

```
T0        outage begins; pings time out -> health_event cleared, traffic stops
T0+120s   server: entry stale -> reap pops it, frees GPUCacheContext/IPC,
          layout-desc refcount; blend rope state dropped via listener <- leak fixed
T1        connectivity back; next ping succeeds -> unhealthy->healthy edge
T1        recover callback re-registers (id absent -> fresh context) before
          health_event is set; traffic resumes             <- exactly one context
```

A shorter outage hits the NOOP register path, which refreshes `last_seen` and
builds nothing — the server never asks a worker to re-register.

A paused worker can also miss its reap window without observing a failed PING.
After it resumes, ordinary PING still succeeds, and the worker may send cache
requests before its next heartbeat. Once the registration-aware probe returns
`False`, the heartbeat clears health and gates new cache work until
re-registration succeeds.

### 6.3 Shutdown

Adapter shutdown stops the heartbeat before sending UNREGISTER, so no stray ping
lands on a closing client. The heartbeat cycle skips the recover callback and
`health_event.set()` once stopped, and the callback skips re-registration when a
stop is already requested — a straggling cycle cannot re-create a ghost context.

## 7. Failure Modes

| Scenario | Behavior |
|---|---|
| Worker crash (SIGKILL, no UNREGISTER) after serving | Pings stop; reaped within ~`timeout + timeout/4`. Context, IPC handles, layout-desc refcount, and non-GPU strategy released via the same cleanup as a clean unregister; blend rope state dropped via the reap listener. The bug being fixed. |
| Worker crash during warmup (registered, never pinged) | Reaped on the registration grace. Bounded leak instead of a permanent one. |
| Worker alive but never pinged, idle past the grace | Reaped while alive only if it never pinged (heartbeat never started). Once the heartbeat is running, pings refresh `last_seen` every interval, so a live worker is never reaped regardless of traffic. |
| Heartbeat thread starved, worker transferring | Store/retrieve/prepare/commit refresh `last_seen`; never reaped. |
| Partition shorter than the reap window | No reap. On heal, the recover callback re-registers; the NOOP path refreshes `last_seen`; zero context churn. |
| Worker crash + restart | The new process gets a fresh uuid-derived id and a fresh entry; the dead id is reaped independently. No PID-reuse aliasing. |
| Mixed client/server versions | Every PING fails the payload-count check; the client sits permanently unhealthy. Loud, never silent corruption; upgrade both sides together. |

## 8. External worker-set cleanup

Workers may set `LMCACHE_WORKER_SET_ID` to an opaque execution-unit ID. The
transfer context reads it once and sends `worker_set_id` on every primary KV
registration, including recovery. It is not part of model identity or cache keys.
An unset/empty value preserves existing behavior.

`ListWorkerSets()` returns sorted, unique non-empty IDs from live primary
registrations in both transfer modes. Discovery does not refresh liveness.
Each existing unregister RPC accepts exactly one target: `instance_id` or a
non-empty `worker_set_id`. Set cleanup removes a matching snapshot under the
registry lock and releases it through the same path as individual unregister.
Missing targets are harmless; changing the set on an existing instance is
rejected before refreshing liveness. No separate index or retained set history
is needed. A registration arriving after cleanup is a new live entry and will
appear in discovery; callers must reconcile again rather than treating this as
permanent fencing.

The external lifecycle manager owns identity discovery and proof that the whole
execution unit has stopped. Kubernetes can supply a Pod UID through the Downward
API, but core code has no Kubernetes dependency. A Pod deletion request, force
removal from the API, or an unreachable node does not prove process exit.
Container restarts in a surviving Pod continue to use heartbeat reaping. This
API does not gate GPU scheduling or promise zero server CUDA memory usage.

Upgrade clients and servers before enabling external set cleanup. Set registration
metadata and discovery are new protocol features; older servers cannot provide
them. Calls use the existing authenticated request transport when configured.
