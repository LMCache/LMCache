Private DAX memory pooling
==========================

``MemoryPoolController`` in ``lmcache.v1.memory_orchestrator.pooling`` coordinates
a memory-pool provider with an existing MP worker's private L1 or L2 DAX
hotplug API. Each worker keeps its existing allocator and KV index. No shared
mapping, shared-object service, tenant budgets, or new gRPC messages are needed.

The deployment supplies a ``MemoryPoolProvider`` adapter. Its
``acquire(consumer_id, request_id, size_bytes)`` returns a ``MemoryAllocation``
with an allocation ID, worker-local device path, byte offset and byte size.
``release(allocation_id)`` returns that exclusive range to the physical pool.
The provider owns physical provisioning and placement; LMCache owns its mappings.
The provider must retain grants across failures, make exact requests idempotent,
reject reuse of released request IDs, and never revoke mapped memory on a TTL.
No vendor SDK is bundled.

Call the controller from the deployment's orchestration loop:

.. code-block:: python

   import httpx
   from deployment.memory_pool import create_pool  # Your provider adapter.
   from lmcache.v1.distributed.api import Tier
   from lmcache.v1.memory_orchestrator.pooling import MemoryPoolController, ShrinkResult

   pool = create_pool()
   with httpx.Client(base_url="http://mp-worker:8080", timeout=30) as worker:
       controller = MemoryPoolController(pool, worker, "node-a/mp-a", Tier.L1)
       allocation = controller.grow("request-001", 1 << 30)
       # Later, retry DRAINING; only RELEASED confirms return to the provider.
       outcome = controller.shrink("request-001")
       released = outcome is ShrinkResult.RELEASED

The HTTP client belongs to the caller; configure its credentials using the
worker's existing authentication scheme. Use ``Tier.L2`` and ``adapter_index=N``
to select the Nth DAX L2 adapter. Its ``hotplug_enabled`` setting must be true.
Grow provisions first, then calls the existing hotplug-add endpoint. Shrink
waits for confirmed backend removal before calling the provider's release.
L1 drains added arenas and cannot return its initial primary arena. L2 uses
``evict`` with ``force=False``; this discards cached KV after locks and borrows
permit removal. Capacity reporting already follows these backend operations.

For GPU KV requests, start the MP server with ``--transport grpc`` and connect
using an explicit endpoint such as ``grpc://172.16.18.190:5555``. The pooling
management client above continues to use the worker's HTTP port.
Compare shrink results explicitly with ``ShrinkResult.DRAINING`` or
``ShrinkResult.RELEASED``; enum values must not be used as boolean results.

Safety and recovery
-------------------

Workers advertise ``X-LMCache-Instance`` on reconfiguration responses. The
controller sends ``X-LMCache-Expected-Instance`` on subsequent requests; a
replacement worker rejects the old incarnation before touching its backend.
Legacy hotplug callers may omit the header, but pool controllers require it.
Unhandled reconfiguration errors return a generic 500 with the worker identity;
authentication failures are reported as authentication errors before identity
validation. Only the explicit L2 locked/borrowed-slot rejection permits a retry.
Use one controller per worker/backend and do not concurrently reconfigure its
owned ranges through another caller.

An uncertain HTTP operation retains the provider lease and blocks automatic
reuse of that request. Never release backing as rollback for a failed add,
timeout, worker restart, or merely ``draining`` response. Provider release may
be retried after confirmed detach without calling the backend again.
An add rejection such as an overlap error is not an unmapping acknowledgement:
the same range may already be live. Its lease remains held for reconciliation.
An L2 unmap failure keeps the device ``removing`` and its range owned, while
excluding it from usable capacity. Adapter shutdown still cleans up other
devices and event notifiers; explicit cleanup retries retain the failed mapping.
Controller state is in memory: after controller loss, stop/fence the original
worker and reconcile its provider grants offline before releasing anything.
This API starts no background loop or persistent recovery service.
It is separate from the shared-region ``lmcache memory``
object service. Provider and hardware qualification remain deployment-specific.

Opt-in L1 pressure policy
-------------------------

The experimental Python helper below manages one extra private DAX range
across a fixed set of workers. Run it from one deployment loop. Give it
exclusive control of the workers' L1 hotplug operations and keep the HTTP
clients open. No server flag or background task enables it.

.. code-block:: python

   from lmcache.v1.memory_orchestrator._pressure import _L1PressurePolicy

   # pool and the two authenticated httpx clients belong to the deployment.
   poll = _L1PressurePolicy(pool, {"a": client_a, "b": client_b}, 1 << 30)
   for counts in failure_samples:  # e.g. {"a": 12, "b": 0}
       poll(counts)

Supply cumulative integer allocation-failure counts at regular intervals.
For DAX-only L1 workers, sum
``lmcache_mp_l1_allocation_failure_chunks_total{during="l1_store"}`` over
models per worker. This counter has no L1 tag. For mixed L1s supply
DAX-specific counts. A missing worker breaks the streak and raises
``ValueError``. The first sample establishes a baseline.

Two full observations with increasing counts trigger growth. Three quiet
observations with usage fitting the original capacity trigger drain.
Continue polling while draining. Live keys can delay removal indefinitely.
The helper propagates errors and retains ownership across retries. Follow
the recovery rules above on uncertain hotplug or controller loss.

Online workload-pressure test
-----------------------------

The opt-in ``tests/v1/memory_orchestrator/test_pooling_pressure.py`` runs a
continuous private L1 DAX workload against real file-backed mappings while a
test policy samples occupancy through production HTTP routes using FastAPI's
in-process test client. Full capacity and
failed workload allocations trigger growth; sustained low occupancy after the
burst retires triggers shrink. Payload reads continue across both transitions,
and provider release checks that the borrowed file has been unmapped.

.. code-block:: bash

   CUDA_VISIBLE_DEVICES='' RUN_DEVDAX_L1_INTEGRATION=1 \
     python -m pytest --noconftest -q \
     tests/v1/memory_orchestrator/test_pooling_pressure.py

The policy belongs to the test: production scheduling remains deployment-owned.
This qualifies the online L1 control workflow, not L2 pressure scaling, model
serving, real CXL hardware, or a deployment's provider adapter.
