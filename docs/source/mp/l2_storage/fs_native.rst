FS (native)
===========

A file-system L2 adapter backed by the native C++ ``LMCacheFSClient``
wrapped with ``NativeConnectorL2Adapter``.  I/O is dispatched through a
C++ worker-thread pool with eventfd-driven completions, giving a true
I/O queue depth on a single Python thread.

**Required fields:**

- ``base_path``: Directory for storing KV cache files.

**Optional fields:**

- ``num_workers`` (int, default ``4``, > 0): Number of C++ worker threads
  inside the connector.  With ``num_read_workers`` at ``0`` this is also the
  read queue depth against the device, since each worker reads one object
  at a time.
- ``relative_tmp_dir`` (str, default ``""``): Relative sub-directory for
  temporary files during writes (atomic rename on completion).
- ``use_odirect`` (bool, default ``false``): Bypass the page cache via
  ``O_DIRECT``.  Required to measure real disk bandwidth.  See alignment
  caveat below.
- ``read_ahead_size`` (int, optional): Trigger filesystem readahead by
  issuing a warm-up read of this many bytes at open time.  This is skipped
  for reads that use ``O_DIRECT`` because direct I/O bypasses the page cache.
- ``max_capacity_gb`` (float, default ``0``): Maximum L2 capacity in GB
  for client-side usage tracking.  Default ``0`` disables tracking.
- ``num_read_workers`` (int, default ``256``): Threads that run lookups
  and reads, and so the maximum reads in flight.  Lookups and reads go
  straight to these threads, so they do not queue behind writes on the
  ``num_workers`` threads.  ``0`` keeps the legacy path, where both run on
  the ``num_workers`` threads and the read depth equals ``num_workers``,
  usually far below what an array of several devices needs.  Each reader
  thread holds one file open at a time.
- ``read_max_bytes_in_flight`` (int, default ``0``): With ``num_read_workers``
  positive, the bytes kept outstanding against the device.  ``0``
  selects 1536 MiB, chosen for its worst
  case across local and network-latency storage; a single slow device
  does better with a smaller value.  Bytes in flight also never exceed
  ``num_read_workers`` x object size, so ``num_read_workers`` must be
  large enough for the budget to bind.  Sizing notes:
  ``docs/design/v1/distributed/l2_adapters/fs_native_read_depth.md``.

.. important::

   ``O_DIRECT`` has two independent alignment requirements:

   1. **Length alignment.**  The transfer length must be a multiple of
      the filesystem's block size.  With ``use_odirect: true`` the adapter
      automatically transfers each object's full alignment-padded L1 slot
      (logical bytes plus padding up to ``--l1-align-bytes``), so this
      requirement holds even when KV chunk byte sizes are not multiples of
      the block size; on-disk files are correspondingly padded, and loads
      must run with the same ``use_odirect`` and ``--l1-align-bytes``
      settings as the stores.  Raise ``--l1-align-bytes`` to match the
      block size on filesystems with large blocks (GPFS and similar
      parallel filesystems often use several MiB).

   2. **Memory-buffer alignment.**  The I/O buffer pointer itself must
      also be aligned (typically to 4096 bytes on local disks, or to the
      FS block size on parallel filesystems).  This is controlled by
      ``--l1-align-bytes`` (default ``4096``) -- raise it to match the
      FS block size when running on a filesystem with larger blocks.  If
      the buffer is misaligned, the connector reports a runtime error instead
      of silently falling back to buffered I/O.  This protects real-disk
      benchmark runs from accidentally measuring the page cache.

   The block size here is ``statvfs().f_bsize`` of ``base_path``; on NFS,
   mounting with ``bsize=4096`` sets it to 4096.  With ``use_odirect: true``
   the adapter logs a warning at startup unless both ``--l1-align-bytes``
   and the L1 base address are multiples of it.  Only the lazy L1 allocator
   (``--l1-use-lazy``, the default) aligns its base to ``--l1-align-bytes``;
   the others guarantee page alignment only.  ``lmcache bench l2-adapter``
   defaults to ``--l1-align-bytes 1``, so pass a multiple of the block size
   when benchmarking with ``use_odirect: true``.

   If unsure, start with ``use_odirect: false`` and confirm correctness
   before enabling ``O_DIRECT``.

**Configuration examples:**

.. code-block:: bash

    # Basic native FS adapter
    --l2-adapter '{"type": "fs_native", "base_path": "/data/lmcache/l2"}'

    # Many worker threads for a parallel filesystem (e.g. GPFS, Lustre)
    --l2-adapter '{"type": "fs_native", "base_path": "/data/lmcache/l2", "num_workers": 32}'

    # O_DIRECT for real-disk benchmarking
    --l2-adapter '{"type": "fs_native", "base_path": "/data/lmcache/l2", "num_workers": 32, "use_odirect": true}'

**Buffer-only mode example.**  L1 acts as a pure write buffer that
absorbs the peak burst of in-flight chunks while the C++ worker pool
drains them to disk; nothing is retained in L1 once a store completes:

.. code-block:: bash

    lmcache server \
        --host 0.0.0.0 --port 5555 \
        --max-workers 32 \
        --l1-size-gb 32 --l1-use-lazy \
        --eviction-policy noop \
        --l2-store-policy skip_l1 \
        --l2-adapter '{"type": "fs_native", "base_path": "/data/lmcache/l2", "num_workers": 32, "use_odirect": true}'

Cache reset
~~~~~~~~~~~

When the serving engine resets its cache (for example vLLM ``sleep()`` or
``reset_prefix_cache(reset_connector=True)`` after an RL weight update), the
LMCache MP server deletes **every KV file under** ``base_path``, including
files from earlier runs, then lists the directory again to check that none
remain. Other clears keep L1-only behavior and leave the files in place:
SGLang's storage-backend clear and ``POST /cache/clear``.

.. note::

   A clear treats ``base_path`` as one cache namespace. Give each server its
   own ``base_path``. Set ``"shared": true`` only when the mount really is
   shared by the fleet (it also changes how the coordinator and KV events
   identify the store; see :doc:`index`): clears then skip it with a warning,
   so one server cannot delete the KV of the others, and its stale KV stays
   until removed by other means (for example a per-run cache salt).

If the delete fails, times out, or files remain afterwards, the server logs
an error naming the adapter. The reset itself still completes and is not
reported as failed to the engine, because vLLM's ``sleep()`` and
``pause_generation(clear_cache=True)`` raise on a failed reset; check the
server log after a weight update.

The delete blocks the reset. On a local NVMe ext4 disk it took about 0.8 s for
5,000 files of 24 MiB each (about 150 µs per file), so a 1 TB L2 adds several
seconds to every reset. Files are deleted in batches of 1024, each bounded by
30 s. The bound is per batch, not for the whole reset: if the total exceeds the
engine's reset budget (``lmcache.mp.mq_timeout``, 300 s by default) the engine
reports the reset as failed while the server keeps deleting, so slow network
filesystems may need a smaller L2.

The delete also occupies a thread of the server's CPU worker pool, which
``clear``, worker pings and lookups share (``--max-cpu-workers``, default
``--max-workers``, which defaults to 1). Pings queue behind it, so a delete
longer than ``--worker-reap-timeout-seconds`` (120 s by default) can get live
workers reaped before the engine's 300 s timeout. Raise ``--max-cpu-workers``
for a large L2 on slow storage.
