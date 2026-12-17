Multiple L1 Managers
====================

The MP server can serve KV objects from independently configured DRAM,
Device-DAX, and GDS L1 managers. Each manager has its own capacity, eviction
controller, and store controller. Each L2 adapter is bound to one L1 chosen
automatically from the managers' memory types.

Configuration
-------------

Repeat ``--l1-manager`` in write-placement order. Give each manager a unique
non-empty ``tag`` and a ``size_gb`` (GiB), except for ``SHADOW``, which takes
no size. Specify either a built-in ``type`` (``DRAM``, ``DEVDAX``, ``GDS``,
``SHADOW``) or both ``module_path`` and ``class_name`` for a config class.
The ``_default`` tag is reserved for DRAM in this interface.

For example, use a dedicated Device-DAX device and a GDS-capable directory:

.. code-block:: bash

   lmcache server --chunk-size 256 --eviction-policy LRU \
       --l1-manager '{"type":"DRAM","tag":"_default","size_gb":8}' \
       --l1-manager '{"type":"DEVDAX","tag":"dax","size_gb":16,"path":"/dev/dax0.0"}' \
       --l1-manager '{"type":"GDS","tag":"gds","size_gb":32,"path":"/mnt/nvme/lmcache"}' \
       --l2-adapter '{"type":"fs","base_path":"/mnt/archive/lmcache"}'

For an end-to-end CXL / Device-DAX deployment walkthrough see
:ref:`mp-devdax-l1`.
A Device-DAX L1 in this interface has no implicit DRAM pool. Its size applies
to the mapped device. Use dedicated, physically disjoint regions: different
Device-DAX paths can alias the same CXL memory. Independent managers must not
write those aliases concurrently. GDS uses
an ephemeral slab that is cleared at initialization; it does not restore
cached objects after a server restart.

Use these combinations of ``--l1-manager`` arguments for the six profiles:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Profile
     - Managers in placement order
   * - DRAM only
     - ``DRAM``
   * - GDS only
     - ``GDS``
   * - Device-DAX only
     - ``DEVDAX``
   * - DRAM + GDS
     - ``DRAM``, ``GDS``
   * - DRAM + Device-DAX
     - ``DRAM``, ``DEVDAX``
   * - DRAM + Device-DAX + GDS
     - ``DRAM``, ``DEVDAX``, ``GDS``

Common optional JSON fields are ``align_bytes`` (4096),
``read_ttl_seconds`` (300), ``write_ttl_seconds`` (600), and ``eviction``.
Alignment must be a positive power of two; GDS requires at least 4096 bytes.
TTLs must be positive integers. Unknown fields are rejected.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Type
     - Backend fields
   * - ``DRAM``
     - ``use_lazy`` (true), ``init_size_gb`` (20, capped at capacity),
       ``shm_name`` (empty), ``use_hugepages`` (false), ``mlock`` (false,
       see :doc:`configuration`). Shared memory and
       hugepages require eager allocation. Shared-memory names must be unique.
   * - ``DEVDAX``
     - Required ``path``; optional ``offset_gb`` (0), the offset into the
       device where the mapping starts, so several servers can share one
       device with disjoint ranges. The allocator checks that the range fits
       the device and that the offset is page aligned.
   * - ``GDS``
     - Required ``path``; ``backend`` (``auto``), ``direct_io`` (true).
       See :doc:`configuration` for backend requirements and location semantics.
   * - ``SHADOW``
     - Required ``segment`` (``dram``, ``cxl`` or ``gds``): an index of a
       peer's KV bytes served in place by a borrowing L2 adapter, such as
       GPU-direct P2P (see :doc:`p2p`). It owns no memory, so it takes no
       ``size_gb`` or ``eviction``, costs nothing while no borrower is
       attached, and cannot be the first manager, which receives the
       engine's writes.

For an optional index of borrowed CXL bytes, add a ``SHADOW`` entry after
an L1 that owns memory:

.. code-block:: bash

   lmcache server --chunk-size 256 --eviction-policy LRU \
       --l1-manager '{"type":"DRAM","tag":"_default","size_gb":8}' \
       --l1-manager '{"type":"SHADOW","tag":"cxl-views","segment":"cxl"}'

This configures the index only. It does not map a Device-DAX region or discover
peer objects; a borrowing L2 adapter must bind views and leases through the
``(CXL, SHADOW)`` affinity. A ``DEVDAX`` entry remains a separate owner.
Shadow entries report zero local memory usage and capacity, so they do not
double-count the borrowed bytes in status or Prometheus metrics.

The global eviction flags supply defaults. Override them per manager with,
for example, ``"eviction":{"eviction_policy":"LRU","trigger_watermark":0.9,
"eviction_ratio":0.1}``. Without global defaults each manager must specify
an eviction policy. ``noop`` is useful for controlled placement tests; an LRU
manager may free space before a later write would otherwise fail.

Legacy single-L1 flags, including ``--l1-size-gb``, remain supported. Do not
combine ``--l1-manager`` with legacy capacity or backend-selection flags.
In Python, replace direct calls to the now abstract ``L1ManagerConfig``
with ``DRAML1ManagerConfig``, ``DevDaxL1ManagerConfig``,
``GDSL1ManagerConfig`` or ``ShadowL1ManagerConfig``. Import concrete
managers from their implementation modules, as shown below.

Custom L1 managers
------------------

Use ``module_path`` and ``class_name`` to select an ``L1ManagerConfig``
subclass. Only use trusted modules. The server imports the class while
parsing its arguments. For example, the following entries are equivalent.

.. code-block:: json

   {"type":"DRAM","tag":"hot","size_gb":1}

.. code-block:: json

   {"module_path":"lmcache.v1.distributed.config","class_name":"DRAML1ManagerConfig","tag":"hot","size_gb":1}

To add a manager, put its config in any module the server can import.
For example, save this as ``custom_l1.py`` in an empty directory.

.. code-block:: python

   from lmcache.v1.distributed.config import DRAML1ManagerConfig
   from lmcache.v1.distributed.l1_manager.dram import DramL1Manager


   class CustomManager(DramL1Manager):
       def report_status(self) -> dict[str, object]:
           return {**super().report_status(), "implementation": "custom"}


   class CustomConfig(DRAML1ManagerConfig):
       def create_manager(self) -> CustomManager:
           return CustomManager(self)

Run the following command from that directory. The server can also import
the class from an installed package, such as ``vendor.l1``, without setting
``PYTHONPATH``.

.. code-block:: bash

   PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" lmcache server --eviction-policy LRU \
       --l1-manager '{"module_path":"custom_l1","class_name":"CustomConfig","tag":"hot","size_gb":1}'

Check ``storage_manager.l1_managers.hot.implementation`` in ``GET /status``.
Both forms call ``from_dict()`` with the fields left after selecting the
class, the eviction defaults and the read and write TTLs. To add options,
override ``from_dict()`` and handle your fields before passing the rest to
``super().from_dict()``. The server calls ``create_manager()`` after storage
validation. The returned manager must implement ``L1ManagerInterface`` and
honor the capacity and memory registration rules of the selected config.
Managers inheriting the interface get a default ``device_control()`` that
returns ``None``. Override it to expose device range and arena operations.

To add a built-in, define an ``L1ManagerConfig`` subclass in
``lmcache/v1/distributed/config.py``. Give it a unique class constant such
as ``TYPE: ClassVar[str] = "CUSTOM"`` and implement ``create_manager()``.
Load the manager inside that method so other configurations do not import
it. The CLI discovers the new type and includes it in its help. External
configs use the module and class selectors and need no ``TYPE`` constant.

Placement, affinity, and reads
------------------------------

A write policy (``StorageManagerConfig.write_policy``, default ``default``;
there is no CLI flag yet) picks one manager per key before any allocation.
The default policy sends every key to the first manager in argument order. An ``OUT_OF_MEMORY`` from
the selected manager is the key's result; nothing is retried on another
manager. Allocation remains atomic within each batch. This does not add
cross-L1 deduplication or migration.

Each L2 adapter stores from and reloads into one L1, chosen at startup:
the first ``DRAM`` manager in argument order, or the first ``DEVDAX`` manager
when there is no ``DRAM`` manager. An adapter sees completed stores from that
manager only, so objects a write policy places in Device-DAX are not
archived to ``fs``. A server whose only L1 is ``GDS`` cannot use the
existing L2 adapters and fails at startup. Runtime adapter additions follow
the same rule. The ``affinity_tag`` field of earlier releases is rejected; each
adapter's chosen L1 is logged at startup.

Lookups visit L1 managers synchronously. Prefetch selects one owner per key
and keeps that selection in the request's result. GPU completion releases
locks on those exact owners, including when another request finds a different
copy of the same key. A read or release that arrives without owners is
served by the first manager, in argument order, that holds the key
read-locked (logged as a warning). Every manager has independent read and
write locks.

Status and Prometheus
---------------------

``GET /status`` includes these fields under ``storage_manager``:

- ``l1_managers``: status keyed by L1 tag, including object/lock counts,
  staging bytes, used/allocated/configured memory, and the manager's
  ``backend`` (``dram``, ``devdax`` or ``gds``).
- ``store_controllers`` and ``l1_eviction_controllers``: controller health
  and progress keyed by tag.
- ``l1_usage``: aggregate ``[used_bytes, allocated_bytes]``. For lazy DRAM,
  allocated bytes can be below configured capacity.
- ``l1_capacity_bytes_by_backend``: configured/live capacity summed by
  ``dram``, ``devdax``, and ``gds``. Draining Device-DAX arenas are excluded.

The legacy singular status fields remain available when there is one manager.
``GET /config`` includes every L1 configuration.

Prometheus exports ``lmcache_mp_l1_memory_usage_bytes``,
``lmcache_mp_l1_usage_ratio``, and ``lmcache_mp_l1_staging_bytes`` with
``l1_tag`` and ``backend`` labels. L1 read, write, and eviction counters carry
``l1_tag`` alongside existing cache-salt labels. Optional lifecycle histograms
also use ``l1_tag`` and track each manager's copy independently. Sum across
``l1_tag`` for server totals; do not sum usage ratios. Each manager has one
medium, so ``backend`` is ``dram``, ``devdax`` or ``gds``.

Limits and serving validation
-----------------------------

Only **one GDS slab per process** is supported. The native GDS libraries
register CUDA streams process-wide; adding a second slab currently conflicts
with that registration. This limit permits every profile listed above.
A successful cuFile compatibility-mode transfer does not establish native
GPUDirect DMA support; check the deployment's driver and filesystem.

L1 topology is fixed at startup. The legacy single-region descriptor,
shared-memory transfer channel, P2P registration, and Device-DAX hotplug API
require a single compatible L1. Multi-L1 GPU serving uses the existing
LMCache-driven IPC transfer path. Hybrid models additionally require their
engine's supported recurrent-state connector and matching block/chunk
geometry; see :doc:`hybrid_models`.

Storage profiles alone do not qualify an engine/model/TP combination. Validate
external-cache hits after clearing engine-local prefix state, token outputs,
per-tag writes and reads, and zero remaining locks. Exercise every configured
backend under pressure, and restart the engine and server for a second run.
