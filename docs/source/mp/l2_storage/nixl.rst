NIXL
====

NIXL-based persistent storage — the primary production L2 backend, using NIXL
(NVIDIA Interconnect Library) for high-performance storage I/O. Three adapter
types share this backend:

- ``nixl_store`` — a fixed pool of storage descriptors pre-allocated at init.
- ``nixl_store_dynamic`` — opens and registers files per operation, adding
  persist/recover across restarts and removing the open-file-descriptor limit.
- :doc:`nixl_native` — an optional C++20 connector that registers the L1 arena
  once per worker and supports both generic ``FILE_SEG`` and ``OBJ_SEG``
  strategies.

.. note::

   Both adapters require the NIXL runtime, which ships as the optional
   ``lmcache[nixl]`` extra:

   .. code-block:: bash

       uv pip install lmcache[nixl]

   ``nixl_native`` additionally requires NIXL 1.3 or newer development headers
   and a build with ``BUILD_WITH_NIXL=1``. See :doc:`nixl_native` for complete
   build and operational instructions.

Static pool — ``nixl_store``
----------------------------

The primary production adapter. Pre-allocates a pool of storage descriptors at
initialization.

**Required fields:**

- ``backend``: Storage backend -- one of ``POSIX``, ``GDS``, ``GDS_MT``,
  ``HF3FS``, ``OBJ``, ``AZURE_BLOB``.
- ``pool_size``: Number of storage descriptors to pre-allocate (must be > 0).

**Backend-specific parameters (``backend_params``):**

File-based backends (``GDS``, ``GDS_MT``, ``POSIX``, ``HF3FS``) require:

- ``file_path``: Directory path for storing L2 data.
- ``use_direct_io``: ``"true"`` or ``"false"`` -- whether to use direct I/O.

The ``OBJ`` and ``AZURE_BLOB`` backends (object stores) do not require ``file_path``.

**Backend descriptions:**

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Backend
     - Description
   * - ``POSIX``
     - Standard POSIX file I/O.  Works on any file system.  No direct I/O.
   * - ``GDS``
     - NVIDIA GPU Direct Storage.  Enables direct GPU-to-storage transfers
       bypassing the CPU.  Requires NVMe SSDs with GDS support.
   * - ``GDS_MT``
     - Multi-threaded variant of GDS for higher throughput.
   * - ``HF3FS``
     - Shared file system backend (e.g., for distributed/networked storage).
   * - ``OBJ``
     - Object store backend.  No local file path required.
   * - ``AZURE_BLOB``
     - Object store backend for Azure Blob Storage.  No local file path required.

.. note::

   In MP mode the L2 adapters move data between the L1 pool, which is pinned
   host memory, and storage. With ``GDS`` and ``GDS_MT`` the cuFile calls
   therefore operate on host buffers, not on GPU memory. GPU-direct I/O is
   provided by the GDS L1 tier (:ref:`mp/configuration:GDS L1 Tier`).

**Configuration examples:**

.. code-block:: bash

    # POSIX backend
    --l2-adapter '{"type": "nixl_store", "backend": "POSIX", "backend_params": {"file_path": "/data/lmcache/l2", "use_direct_io": "false"}, "pool_size": 64}'

    # GDS backend
    --l2-adapter '{"type": "nixl_store", "backend": "GDS", "backend_params": {"file_path": "/data/nvme/lmcache", "use_direct_io": "true"}, "pool_size": 128}'

    # GDS_MT backend
    --l2-adapter '{"type": "nixl_store", "backend": "GDS_MT", "backend_params": {"file_path": "/data/nvme/lmcache", "use_direct_io": "true"}, "pool_size": 128}'

    # HF3FS backend
    --l2-adapter '{"type": "nixl_store", "backend": "HF3FS", "backend_params": {"file_path": "/mnt/hf3fs/lmcache", "use_direct_io": "false"}, "pool_size": 64}'

    # OBJ backend
    --l2-adapter '{"type": "nixl_store", "backend": "OBJ", "backend_params": {}, "pool_size": 32}'

    # AZURE_BLOB backend
    --l2-adapter '{"type": "nixl_store", "backend": "AZURE_BLOB", "backend_params": {"account_url": "https://<account_name>.blob.core.windows.net", "container_name": "<container_name>"}, "pool_size": 32}'

Dynamic (persist / recover) — ``nixl_store_dynamic``
----------------------------------------------------

A dynamic variant of the NIXL adapter that opens and registers files
per-operation instead of pre-allocating them at init. This enables:

- **Persist/recover** -- cached KV metadata survives restarts.
- **No fd limits** -- files are opened and closed per transfer, so the
  cache can grow beyond OS open-file-descriptor limits.

.. note::

   Only file-based backends are supported (``POSIX``, ``GDS``, ``GDS_MT``,
   ``HF3FS``). The ``OBJ`` and ``AZURE_BLOB`` backends are not supported yet.

**Required fields:**

- ``backend``: Storage backend -- one of ``POSIX``, ``GDS``, ``GDS_MT``,
  ``HF3FS``.

**Backend-specific parameters (``backend_params``):**

- ``file_path``: Directory path for storing L2 data files.
- ``use_direct_io``: ``"true"`` or ``"false"``.
- ``max_capacity_gb``: Maximum storage capacity in GB. The adapter
  rejects stores when this limit is reached. Required for the eviction
  controller to compute usage.
- ``shard_dirs``: ``"true"`` or ``"false"`` (default ``"false"``). When
  ``"true"``, data files are spread across a two-level subdirectory tree
  under ``file_path`` instead of all living in one flat directory. The two
  levels use the first four hex characters of the chunk hash for both salted
  and unsalted keys, providing up to 256 × 256 subdirectories. Leaving
  ``shard_dirs`` unset preserves the flat layout.

  Large flat directories slow down metadata operations on many filesystems,
  so sharding helps once a single cache directory holds a large number of
  files. Subdirectories are created lazily on first use and cached in
  memory, so the store hot path issues at most one ``makedirs`` per bucket.

  .. note::

     ``shard_dirs`` changes where files are located, and lookup does not
     fall back to the other layout. Toggling it against an existing cache
     directory makes previously written files unreachable (they are not
     deleted, just no longer found). Choose the layout when the cache
     directory is first created, or clear it when changing the setting.

     Releases that predate salted dynamic-NIXL filenames wrote salted traffic
     to salt-blind legacy paths. Those files cannot be safely attributed to a
     salt and are not used as a fallback. Clear or quarantine that cache
     directory when upgrading a deployment that used non-empty salts.

For both flat and sharded layouts, a non-empty ``cache_salt`` is appended to
the filename as ``@<cache_salt>`` before ``.bin``. An empty salt retains the
legacy filename. Salt characters outside ``[A-Za-z0-9._-]`` are
percent-encoded (``dynamo-cache-salt:t1`` becomes ``dynamo-cache-salt%3At1``),
because some NAS exports reject characters such as ``:`` and ``?`` in file
names; a salt made only of those characters keeps its name. A name too long
for the filesystem (255 bytes, including the ``.tmp.<32 hex>`` suffix of an
in-flight store) is stored as ``l-<sha256>.bin`` instead.

.. note::

   Releases before the encoding wrote non-portable salts verbatim. On a
   filesystem that accepted those names, their files are no longer found
   after an upgrade (a one-time cache miss) and stay on disk until the cache
   directory is cleared.

**Optional fields (for persist):**

- ``persist_enabled`` (bool, default ``true``): If ``true``, data files
  are kept on disk at shutdown. If ``false``, the data files this adapter
  has indexed are deleted on shutdown, including files written by an
  earlier run that a lookup found.
- ``shared`` (bool, default ``false``): Set to ``true`` when several
  LMCache servers use the same ``file_path``, for example on a shared
  filesystem. Shutdown then deletes no files: a ``*.tmp.*`` file may be
  another server's store in progress, and data files are used by every
  server. ``shared: true`` requires ``persist_enabled: true``; the adapter
  rejects the combination with ``persist_enabled: false``.

Lookup always checks secondary storage (disk) on miss and lazily
populates the in-memory index when a file is found.

**Configuration examples:**

.. code-block:: bash

    # Basic dynamic POSIX backend (persist enabled by default)
    --l2-adapter '{"type": "nixl_store_dynamic", "backend": "POSIX", "backend_params": {"file_path": "/data/lmcache/l2", "use_direct_io": "false", "max_capacity_gb": "10"}}'

    # Explicitly disable persist
    --l2-adapter '{"type": "nixl_store_dynamic", "backend": "POSIX", "backend_params": {"file_path": "/data/lmcache/l2", "use_direct_io": "false", "max_capacity_gb": "10"}, "persist_enabled": false}'

    # With eviction
    --l2-adapter '{"type": "nixl_store_dynamic", "backend": "GDS", "backend_params": {"file_path": "/data/nvme/l2", "use_direct_io": "true", "max_capacity_gb": "50"}, "eviction": {"eviction_policy": "LRU", "trigger_watermark": 0.9, "eviction_ratio": 0.1}}'

    # Directory shared by several LMCache servers
    --l2-adapter '{"type": "nixl_store_dynamic", "backend": "HF3FS", "backend_params": {"file_path": "/3fs/stage/lmcache/l2", "use_direct_io": "false", "max_capacity_gb": "100"}, "shared": true}'

    # Shard data files across a two-level subdirectory tree
    --l2-adapter '{"type": "nixl_store_dynamic", "backend": "POSIX", "backend_params": {"file_path": "/data/lmcache/l2", "use_direct_io": "false", "max_capacity_gb": "10", "shard_dirs": "true"}}'

**Persist / secondary lookup behaviour:**

- On **shutdown**, the adapter keeps data files on disk by default
  (``persist_enabled`` defaults to ``true``). If explicitly set to
  ``false``, indexed data files are deleted to avoid orphaned storage.
  Unless ``shared`` is set, shutdown also deletes leftover ``*.tmp.*``
  files from stores that crashed before their rename.
- On **startup**, the in-memory index is empty. Every lookup miss falls
  through to a secondary lookup on disk: if the deterministic file
  exists, it is treated as a hit and the in-memory index is populated
  lazily from the file size.
