.. _l2-hf3fs:

Hf3fs
======================

An L2 adapter backed by the native C++ 3FS connector. Uses the 3FS Usrbio
API for high-performance distributed KV cache storage.

**Prerequisites**

- **3FS Usrbio**
  3FS Usrbio header (``hf3fs_usrbio.h``) and lib (``libhf3fs_api_shared.so``)
  are required when compiling the LMCache hf3fs extension.  We recommend
  installing them from source:

  .. code-block:: bash

      git clone https://github.com/deepseek-ai/3fs
      cd 3fs
      git submodule update --init --recursive
      ./patches/apply.sh
      Install dependencies
      cmake --build build -j 32
      cmake --install build

  See `3FS Build <https://github.com/deepseek-ai/3FS/blob/main/README.md#build-3fs>`_
  for the full build instructions.

  If 3FS Usrbio header or lib are not installed in the system path (e.g.,
  ``/usr/local/include``, ``/usr/local/lib``), you must set
  ``HF3FS_INCLUDE_DIR`` and ``HF3FS_LIB_DIR`` to point to them explicitly:

  .. code-block:: bash

      HF3FS_INCLUDE_DIR=/path/to/usrbio/include \
      HF3FS_LIB_DIR=/path/to/usrbio/lib \

- **libabsl-dev**

  The connector uses Abseil containers (``sharded_flat_hash_map``,
  ``flat_hash_map``) from the system library.  On Debian/Ubuntu:

  .. code-block:: bash

      sudo apt-get update
      sudo apt-get install -y libabsl-dev

**Build**

The LMCache 3FS extension is **not** built by default.  You must explicitly enable it:

.. code-block:: bash

    BUILD_HF3FS=1 \
    pip install -e . --verbose

The **BUILD_HF3FS** environment variable controls compilation:

- ``BUILD_HF3FS=1``: Enable build 3FS C++ extension.
- ``BUILD_HF3FS=0``: Force disable (highest priority), even if
  ``HF3FS_INCLUDE_DIR`` is set.
- **Not set**: Falls back to checking ``HF3FS_INCLUDE_DIR``. If
  ``HF3FS_INCLUDE_DIR`` is also unset, the 3FS extension is skipped.

**LMCache-Specific Fields**

- ``num_workers`` (int, default ``4``): C++ worker threads for I/O.
- ``per_op_workers`` (``dict[str, int]``, optional): A dict mapping lane keys
  to dedicated worker thread counts.  Supported keys:

  - ``"lookup"`` — threads for ``EXISTS`` operations.
  - ``"retrieve"`` — threads for ``GET``/load operations.
  - ``"store"`` — threads for ``SET``/put operations.
  - ``"delete"`` — threads for ``DELETE`` operations.

  Operations whose lane key is **not** present in the dict use the
  shared ``num_workers`` pool.  There is no requirement to set all
  keys — you can configure only the lanes that need dedicated pools.
- ``max_capacity_gb`` (float, default ``0``): Declared L2 capacity in GiB
  across all ``base_paths``, used for usage accounting.  ``0`` disables
  capacity accounting.

  - A value ``> 0`` does **not** bound 3FS usage on its own — watermark eviction
    runs only when the adapter spec also carries an ``eviction`` block; see
    :ref:`L2 Eviction <l2-eviction-adapter-support>` in the L2 storage overview
    for the supported policies and configuration.

  - Restarting LMCache instance will **not** silently under-count usage. HF3FS
    adapter performs a startup scan of every ``base_paths`` directory and pre-seeds
    usage accounting with the real on-disk byte size of every existing KVCache
    file whose name still encodes its key. Two cases cannot be attributed to any
    key and stay uncounted; both are reported on stderr at startup: the
    ``base_paths`` directories that cannot be opened, and a file whose name was
    replaced by the irreversible ``l-<sha256>.data`` digest because it exceeded
    ``NAME_MAX``. Usage is therefore a lower bound, so a miss under-evicts instead
    of over-evicting.

  - Multiple instances sharing the same ``base_paths`` are **prohibited** when
    watermark eviction is enabled, as this can lead to confusion in
    L2 usage calculations and incorrect eviction actions.

**HF3FS Fields**

- ``mount_point`` (str, required): 3FS mount point directory.
- ``base_paths`` (str, required): Comma-separated subdirectories under
  ``mount_point``.
- ``ior_entries`` (int, default ``256``, range ``[128, 1024]``): Max
  concurrent requests per Ior.
- ``io_depth`` (int, default ``0``, range ``[-128, 128]``): Batch control
  parameter.
- ``numa_id`` (int, default ``-1``): NUMA node ID (``-1`` = current node).
- ``iov_size`` (int, default ``209715200`` (200 MB), range
  ``[104857600, 2147483648]``): Per-thread I/O buffer in bytes.
- ``enable_key_buffer`` (bool, default ``True``): Enable the in-memory
  key buffer for accelerated exists lookups.  When enabled, lookups of
  known keys respond from a hash set instead of issuing remote 3FS metadata
  calls.  This dramatically reduces lookup latency.  It also performs a
  startup scan of every ``base_paths`` directory and loads the keys of
  existing KVCache files into the buffer.
- ``shard_dirs`` (bool, default ``False``): Store each file under two
  chunk-hash prefix subdirectories instead of directly in its base path.
  See *Directory Sharding* below.

**Configuration Example**

.. code-block:: bash

    --l2-adapter '{
      "type": "hf3fs",
      "mount_point": "/3fs/stage",
      "base_paths": "/3fs/stage/path1,/3fs/stage/path2",
      "ior_entries": 256,
      "io_depth": 0,
      "numa_id": -1,
      "iov_size": 209715200,
      "enable_key_buffer": true,
      "num_workers": 4,
      "per_op_workers": {
        "lookup": 2,
        "retrieve": 16,
        "store": 4
      },
      "max_capacity_gb": 1000
    }'


**In-Memory Key Buffer**

When ``enable_key_buffer`` is ``True`` (the default), the connector maintains an
in-memory cache of key filenames. Lookups of cached keys respond without issuing
remote 3FS metadata calls. This dramatically reduces lookup latency.

The cache is built by scanning ``base_paths`` at startup and grows with every
store. A key that is not in the cache costs one 3FS metadata call, and is added
to the cache if its file exists. This keeps chunks written by other LMCache
instances that share the same ``base_paths`` visible after startup.

A key deleted by another instance stays in the cache until this instance loads
it, deletes it, or restarts. Until then a lookup can report it as present; the
first load drops the key and fails, so that chunk is recomputed.

- **Trade-offs**
   - **Enable** for workloads with many concurrent lookups of stored keys
     (prefetch, batch exists). Lookups of keys not in the cache cost the same
     3FS metadata call as with the buffer disabled.
   - **Disable**  when memory is constrained.

To disable the buffer cache:

.. code-block:: bash

    --l2-adapter '{
      "type": "hf3fs",
      "mount_point": "/3fs/stage",
      "base_paths": "/3fs/stage/path1",
      "ior_entries": 256,
      "io_depth": 0,
      "numa_id": -1,
      "iov_size": 209715200,
      "enable_key_buffer": false,
    }'


**Directory Sharding**

Each store creates a temporary file and renames it into place in the same
directory. On each client host, Linux holds the parent directory's lock
exclusively for the whole create and rename, including the round trips to the
3FS meta service, so all stores into one flat base path from one host run one
at a time, whatever the worker count. With
``"shard_dirs": true``, files are spread across a two-level subdirectory tree
named after the first four hex characters of the chunk hash, the same layout
the NIXL ``shard_dirs`` option uses:

.. code-block:: text

    shard_dirs: false   <base_path>/<model>@0x<rank>@<group>@3fa2...e1.data
    shard_dirs: true    <base_path>/3f/a2/<model>@0x<rank>@<group>@3fa2...e1.data

Each subdirectory has its own lock, so stores into different subdirectories
proceed in parallel. Subdirectories are created on first use. Choose the layout
before populating a cache: a connector only finds files written in its own
layout.


**Unit Tests**

The hf3fs tests are gated on 3FS extension availability and 3FS storage
cluster accessibility:
- 3FS C++ extension missing → config tests only
- 3FS C++ extension present and 3FS storage cluster available → full test suite

To run the full test suite, set the **HF3FS_MOUNT_POINT** environment
variable to the mount point directory of a real 3FS storage cluster:

.. code-block:: bash

    HF3FS_MOUNT_POINT=/3fs/stage \
    pytest tests/v1/distributed/l2_adapters/hf3fs/test_hf3fs_l2_adapter.py -v