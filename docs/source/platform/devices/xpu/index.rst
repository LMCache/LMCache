XPU
===

vLLM on Intel XPU
-----------------

LMCache supports vLLM on Intel XPU devices. The multiprocess XPU path ships KV
tensors to the LMCache server through PyTorch storage IPC
(``UntypedStorage._share_device_`` / ``_new_shared_device``) together with
``torch.xpu.Event`` interprocess handles. The handle path is opt-in
and fail-closed; set this variable in both the vLLM worker and the LMCache
server environments:

.. code-block:: bash

   export LMCACHE_XPU_HANDLE_TRANSFER=1

With the variable set and a torch build that provides the XPU storage IPC
methods and an interprocess-capable ``torch.xpu.Event``, the ``auto`` mode
selects ``lmcache_driven`` for XPU. Otherwise ``auto`` stays on
``engine_driven``. To require the handle path rather than fall back, request
it explicitly:

.. code-block:: bash

   export LMCACHE_MP_TRANSFER_MODE=lmcache_driven

With ``lmcache_driven`` requested explicitly, startup fails with a capability
error when the installed torch build lacks those APIs. It also fails when the
LMCache server environment does not set ``LMCACHE_XPU_HANDLE_TRANSFER=1``.
Use the engine-driven compatibility path instead:

.. code-block:: bash

   unset LMCACHE_XPU_HANDLE_TRANSFER
   export LMCACHE_MP_TRANSFER_MODE=engine_driven

Deployment precondition
-----------------------

SYCL IPC on Level Zero imports the worker's allocation with ``pidfd_getfd(2)``,
which the kernel gates on ptrace access. Both processes must therefore run as
the same user on one Linux host (5.6 or newer) in the same PID namespace.
Under the default Yama ``ptrace_scope=1`` the worker must nominate the
server as its permitted tracer, because the server is never the worker's
ancestor, not even when vLLM auto-starts it. Level Zero drivers from NEO
25.35 do this themselves: when the vLLM XPU worker creates a context, the
driver calls ``prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY)``, so the LMCache
server, external or auto-started, may call ``pidfd_getfd`` on the worker
with no setting. ``PR_SET_PTRACER_ANY`` lets any process of the same user
ptrace the worker, not only the LMCache server.

To narrow that grant to the server alone, or on older drivers, start the
standalone server first and pass its PID to vLLM; the worker then issues
``prctl(PR_SET_PTRACER, <pid>)`` before it exports any handle, replacing the
driver's grant:

.. code-block:: bash

   lmcache_server ... &
   export LMCACHE_MP_SERVER_PID=$!

On older drivers, set ``LMCACHE_MP_SERVER_PID=any`` when the PID is not
knowable. That maps to ``PR_SET_PTRACER_ANY``, with the same exposure as
above: any process of the same user may ptrace this worker. Unlike lowering
the host-wide ``ptrace_scope``, other processes stay protected. Two caveats:
the PID is interpreted in the worker's PID namespace, and restarting the
server invalidates the grant.

For the same reason ``isolated_ipc`` is not supported on XPU, and LMCache
rejects that combination at registration time rather than failing later
during a transfer.

Host event wait
---------------

In multiprocess mode with LMCache-driven transfer, the LMCache server makes
its transfer stream wait on an event recorded by the serving engine before it
copies KV cache. On XPU this pending wait can slow the engine.

To avoid it, enable the host event wait for the LMCache server process only:

.. code-block:: bash

   LMCACHE_XPU_HOST_EVENT_WAIT=1 lmcache server ...

The server then waits for the engine's event on the host and queues its copies
only once the event has completed, so no wait is pending on the device. The
variable accepts ``1``, ``true``, ``yes`` or ``on``, is off by default, and has
no effect on other platforms.

- **The wait blocks the server thread that handles the request.** Connections
  that share a thread wait for each other's events, and ``--max-gpu-workers``
  defaults to 1. We recommend ``--max-gpu-workers`` equal to the number of
  engine worker processes connected to the server, so that each connection
  waits only for its own events.
- **Do not set the variable for the serving engine.** Its stream waits would
  block the engine's host thread. An engine started from the same shell or
  container as the server inherits the server's environment, so set the
  variable inline on the ``lmcache server`` command as shown above. Do not
  ``export`` it, and do not set it for a whole container that also runs the
  engine.
