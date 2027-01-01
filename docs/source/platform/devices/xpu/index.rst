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

When the LMCache server imports a worker's KV cache, ``lmcache.xpu_ops``
first opens the memory mapping with the GIL released, through the XPU device
allocator that ``_new_shared_device`` uses, so that call finds the mapping in
the allocator's IPC cache. PyTorch still constructs the storage and owns its
IPC reference counting. Without the native helper, or with a torch build whose
device allocator lacks ``getIpcDevPtr``, ``_new_shared_device`` opens the
mapping itself.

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
