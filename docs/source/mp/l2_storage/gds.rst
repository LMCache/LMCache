GDS
===

Keeps KV cache in one slab file on NVMe and reads it straight into GPU
memory with GPUDirect Storage. Stores still land in the DRAM L1 first and are
written to the slab in the background, so a store never waits for the disk. A
hit that is only in the slab is not copied to DRAM: it is read from NVMe into
the GPU at retrieve time.

A slab takes two ``gds`` entries, the store entry first: an L2 adapter is
bound to one L1, and the slab stores from the DRAM L1 but loads into a
``SHADOW`` L1 of segment ``gds`` (see :doc:`../multi_l1`), which indexes the
slab's objects without holding bytes:

.. code-block:: bash

    lmcache server \
        --l1-manager '{"type":"DRAM","tag":"dram","size_gb":32}' \
        --l1-manager '{"type":"SHADOW","tag":"gds-views","segment":"gds"}' \
        --l2-adapter '{"type":"gds","file_location":"/mnt/nvme/lmcache","size_gb":64,"io_concurrency":4}' \
        --l2-adapter '{"type":"gds","file_location":"/mnt/nvme/lmcache","load_mode":"borrow"}'

The store entry takes its objects from the first ``DRAM`` L1 (or the first
``DEVDAX`` L1 when there is no DRAM L1). With the default policies an object stays in DRAM after
it is written to the slab, and is read from the slab once DRAM evicted it. To
use DRAM only as a write buffer and read every full chunk from the slab, add
``--l2-store-policy skip_l1 --l2-prefetch-policy skip_l1``.

**Fields:**

- ``file_location``: Directory of the slab file (required); the same in
  both entries.
- ``load_mode``: ``none`` (default) for the store entry, ``borrow`` for the
  entry that serves hits. The borrow entry takes no other field.
- ``size_gb``: Slab capacity in GiB (store entry, required, > 0).
- ``use_direct_io``: Open the slab with ``O_DIRECT`` (store entry, default
  ``true``).
- ``io_concurrency``: Aligned reads overlapped per KV cache, 0 to 4 (store
  entry, default ``0``). Needs cuFile and direct IO.

**Limits:**

- The slab is cleared at startup; nothing survives a restart.
- Both entries must be configured at startup, not added at runtime.
- One GDS slab per process: it cannot be combined with a ``GDS`` L1.
- ``serde`` is not supported.
- Size the DRAM L1 for the largest burst of stores: a store that finds DRAM
  full is dropped before it reaches the slab.
