FS (multi-disk)
===============

A multi-disk filesystem L2 adapter: aggregates several independently
mounted disk directories into one logical adapter.  Objects are spread
across the disks with a configurable placement algorithm, and **each disk
enforces its own capacity limit with its own LRU eviction**.  The on-disk
layout is identical to the ``fs`` adapter's, so ``lmcache tool fsck``
works per disk unchanged.

**Required fields:**

- ``paths``: Mount directories of the disks — a JSON list, or one
  comma-separated string.  At least one; duplicates are rejected.

**Optional fields:**

- ``per_disk_capacity_gb`` (float, default ``0``): Per-disk byte limit
  (GiB).  Once a disk exceeds it, that disk evicts its least recently
  used entries until it is back at or under the limit.  ``0`` disables
  eviction.  The limit bounds **that disk only** — aggregate capacity
  cannot stop one disk filling while others stay empty.
- ``selection_algo`` (str, default ``"uniform_random"``): Placement
  algorithm for new keys.
- ``random_seed`` (int, optional): Seed the placement rng for
  reproducible key -> disk assignment (deterministic tests,
  reproducible deployments).  Default draws OS entropy.

**Restart recovery:** at startup the adapter scans every disk once and
rebuilds its key -> disk index plus per-disk usage and LRU state (seeded
by file mtime, oldest first).  Keys not in the index — files written by
another process after the scan — are found by probing all disks.

.. important::

   Two common keys are rejected:

   - ``eviction`` — each disk already runs its own LRU inside this
     adapter; a global eviction controller would delete the same keys
     twice.  Set ``per_disk_capacity_gb`` instead.
   - ``shared`` — with several instances mounting the same disks, each
     instance's per-disk usage and LRU would see only its own writes,
     so the capacity accounting would be wrong.  One owning instance
     per disk set is the supported deployment.

   ``serde`` and ``persist_enabled`` are honored.  With
   ``persist_enabled: false``, shutdown removes only the files this
   process wrote; files adopted from a previous run always survive.

**Configuration examples:**

.. code-block:: bash

    # Four data disks, unlimited
    --l2-adapter '{"type": "fs_multi", "paths": ["/mnt/nvme0/lmc", "/mnt/nvme1/lmc", "/mnt/nvme2/lmc", "/mnt/nvme3/lmc"]}'

    # Comma-separated form, 100 GiB per disk with per-disk LRU eviction
    --l2-adapter '{"type": "fs_multi", "paths": "/mnt/nvme0/lmc,/mnt/nvme1/lmc", "per_disk_capacity_gb": 100}'

    # Reproducible placement
    --l2-adapter '{"type": "fs_multi", "paths": ["/mnt/nvme0/lmc", "/mnt/nvme1/lmc"], "random_seed": 42}'
