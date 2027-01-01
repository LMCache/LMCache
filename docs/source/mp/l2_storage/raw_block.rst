Raw Block (Rust)
================

A built-in L2 adapter that stores KV objects in fixed-size slots on a raw block
device or pre-sized file using the Rust raw-device I/O bindings. It reuses the
existing raw-block metadata checkpoint model and writes directly into the
caller-provided load buffers during prefetch.

**Installation:** the Rust bindings ship as a separate wheel,
``lmcache-rust-raw-block-io``, released at the same version as ``lmcache``.
Install both together through the ``raw-block`` extra. The extra does not pin
the Rust wheel's version, so pin it yourself to guarantee a matching pair:

.. code-block:: bash

    pip install 'lmcache[raw-block]'
    # exact match, e.g. for 0.5.7:
    pip install lmcache==0.5.7 lmcache-rust-raw-block-io==0.5.7

**Required fields:**

- ``slot_bytes``: Fixed slot size in bytes. Must be aligned to ``block_align``.

``device_path`` is required for ``io_engine="posix"`` and
``io_engine="io_uring"`` (raw device path or pre-sized file path). It is optional
for ``io_engine="spdk"``, where SPDK connects the NVMe target from
``spdk_transport_type`` / ``spdk_target_ip`` / ``spdk_target_port`` /
``spdk_target_nqn`` (or the PCIe address) instead of a host path.

**Optional fields:**

- ``capacity_bytes``: Optional cap on the usable device bytes. Default ``0``
  means use the full device/file size.
- ``use_odirect``: ``true`` or ``false`` (default ``true``).
- ``block_align``: Device alignment in bytes (default ``4096``). Must be a
  power of two.
- ``header_bytes``: Per-slot header reservation (default ``4096``).
- ``meta_total_bytes``: Reserved metadata checkpoint region (default ``256MiB``).
  The region holds two checkpoint copies, and each copy must fit the whole
  index. A checkpoint larger than one copy is skipped, so newer entries are
  lost on restart; the core logs a warning when a checkpoint passes 80% of a
  copy. ``report_status()`` shows how many checkpoints were skipped
  (``metadata_checkpoint_skipped_count``), so this can be alerted on. Changing
  this value changes the device layout, so the existing cache is not
  recovered.
- ``meta_magic`` / ``meta_version``: Metadata checkpoint identity/version knobs.
- ``meta_checkpoint_interval_sec`` / ``meta_idle_quiet_ms`` /
  ``meta_enable_periodic`` / ``meta_verify_on_load``: Checkpoint and recovery
  controls carried over from the legacy raw-block backend. A periodic
  checkpoint waits for ``meta_idle_quiet_ms`` without I/O, but not for more
  than one extra interval, so steady traffic cannot hold it off.
- ``load_checkpoint_on_init``: Load an existing on-device metadata checkpoint
  during startup (default ``true``). Set to ``false`` to start with an empty
  in-memory index instead.
- ``enable_zero_copy``: Try aligned direct-buffer I/O when possible. With
  ``io_engine="io_uring"``, also try to register eligible L1 memory as fixed
  buffers.
- ``io_engine``: Raw-block I/O engine. Valid values are ``"posix"``
  (default synchronous ``pread``/``pwrite`` path), ``"io_uring"`` (direct Rust
  io_uring syscall path), ``"libblkio"`` (synchronous I/O through
  `libblkio <https://gitlab.com/libblkio/libblkio>`_; requires the Rust
  extension built with ``--features blkio``, see :doc:`raw_block_libblkio`),
  and ``"spdk"`` (SPDK/DPDK-based NVMe-oF or PCIe NVMe with DMA-safe hugepage
  memory; see the notes below).
- ``blkio_driver``: libblkio driver used when ``io_engine="libblkio"``
  (default ``"io_uring"``; e.g. ``"virtio-blk-vhost-user"``). Ignored by other
  engines.
- ``use_uring_cmd``: Enable NVMe passthrough via io_uring command interface
  for direct device access. Requires ``io_engine="io_uring"`` and NVMe
  character device node (e.g., ``/dev/ng0n1``).
- ``iouring_queue_depth``: Queue depth for ``io_engine="io_uring"``.
- ``max_data_transfer_size``: Maximum data transfer size for
  ``use_uring_cmd=true``. Large transfers are split into smaller chunks
  that fit within device limits. When left unset (or ``<= 0``), it is
  auto-detected from the device's sysfs queue limits, bounded by both
  ``max_hw_sectors_kb`` and ``max_segments * page_size`` (the NVMe passthrough
  path uses one scatter-gather segment per page).
- ``fdp_enabled``: Enables NVMe Flexible Data Placement (FDP) discovery
  and non-zero placement identifier registration. ``cache_salt`` values with
  ``":"`` bucket prefixes use FDP placement by default. Requires
  ``io_engine="io_uring"`` and ``use_uring_cmd=true``.
- ``fdp_placement_ids``: Optional non-zero placement identifier list for KV
  data placement. If omitted, the adapter uses all device-reported non-zero
  identifiers except ``meta_checkpoint_placement_id``.
- ``fdp_data_placement_policy``: KV data placement policy. ``"none"`` omits
  FDP directives for KV data writes. ``"cache_salt_prefix"`` assigns
  case-insensitive ``cache_salt`` prefixes to FDP placement identifiers.
  ``"cache_salt_rank"`` keeps that bucket isolation and further separates
  rank-local write streams within each bucket when identifiers are available.
  The default is ``"cache_salt_prefix"`` when ``fdp_enabled=true``.
- ``fdp_slot_reuse_policy``: Free-slot reuse policy. ``"pid_affinity"``
  prefers a free slot last assigned to the same FDP placement identifier before
  falling back to any free slot. ``"none"`` disables affinity-based reuse. The
  default is ``"pid_affinity"`` when ``fdp_enabled=true`` and ``"none"``
  otherwise.
- ``meta_checkpoint_placement_id``: Optional non-zero placement identifier for
  metadata checkpoint payload/header writes. Omit it to keep checkpoint writes
  on default NVMe placement.
- ``num_store_workers`` / ``num_lookup_workers`` / ``num_load_workers``:
   Worker-thread counts for each operation type.
- ``spdk_transport_type``: SPDK NVMe transport type. ``"pcie"`` for local
  NVMe devices, ``"tcp"`` for NVMe-oF over TCP, ``"rdma"`` for NVMe-oF over
  RDMA (default ``"tcp"``).
- ``spdk_target_ip``: SPDK target address. The TCP IP for ``"tcp"``, or the
  PCIe address (e.g., ``"0000:01:00.0"``) for ``"pcie"`` (default
  ``"127.0.0.1"``).
- ``spdk_target_port``: SPDK target port for NVMe-oF transports (TCP and RDMA,
  default ``"4420"``). Not used for local PCIe devices.
- ``spdk_target_nqn``: SPDK NVMe Qualified Name for the target subsystem
  (default ``"nqn.2016-06.io.spdk:cnode1"``).
- ``spdk_core_mask``: Hex core mask for SPDK poller cores (e.g., ``"0x3f"``;
  an empty value is rejected). Worker cores are derived from this mask only.

 **Notes:**

- ``raw_block`` is a server-owned MP adapter. It does **not** support
  per-TP device-path mappings in MP mode.
- ``raw_block`` remains ``"type": "raw_block"`` for all supported engines.
- ``raw_block`` owns on-device slot allocation, checkpointing, and recovery
  through ``RawBlockCore``. Slot reclamation is driven by the shared/global
  L2 eviction controller or explicit ``delete()`` calls.
- header recovery dispatches by the engine's ``max_batch_size``. Engines with
  ``max_batch_size == 1`` (such as posix) validate per-slot headers with an
  internal pool of 8 reader threads, while engines with ``max_batch_size > 1``
  (such as io_uring including ``io_uring_cmd``, and spdk) read the same headers
  through the shared batched path in ``max_batch_size``-sized chunks.
- ``slot_bytes``, ``header_bytes``, and ``meta_total_bytes`` must be multiples
  of ``block_align``.
- If ``use_odirect`` or ``use_uring_cmd`` is enabled, the server's
  ``--l1-align-bytes`` must be at least ``block_align``.
- With ``O_DIRECT``, raw-block I/O rejects offsets and total I/O lengths that
  are not multiples of ``block_align``. Misaligned write buffers use an aligned
  bounce buffer.
- ``persist_enabled`` must remain ``true`` for this adapter.
- For ``use_uring_cmd=true``, ``device_path`` must use the NVMe character
  device node (e.g., ``/dev/ng0n1``) instead of the block device node
  (``/dev/nvme0n1``). The character device provides direct NVMe
  command passthrough.
- For ``use_uring_cmd=true``, ``block_align`` must be a multiple of the NVMe
  namespace LBA size. An incompatible value is rejected when the device opens.
- ``use_uring_cmd`` requires ``io_engine="io_uring"`` to be set.
- When ``use_uring_cmd=true``, ``use_odirect`` is ignored for NVMe namespace
  character devices. FDP examples set ``use_odirect=false`` because
  ``io_uring_cmd`` uses NVMe passthrough rather than the POSIX write path.
- FDP registers only non-zero placement identifiers. ``fdp_placement_ids`` is
  the KV data placement pool: if omitted, all discovered non-zero identifiers
  except ``meta_checkpoint_placement_id`` are used; if provided, every
  identifier must be reported by the device and must not contain 0.
- ``meta_checkpoint_placement_id`` must not overlap with ``fdp_placement_ids``.
  Keeping metadata checkpoints and KV data on separate placement identifiers
  avoids mixing long-lived raw-block metadata with cache data buckets.
- With ``fdp_data_placement_policy="cache_salt_prefix"``, ``cache_salt`` values
  containing ``":"`` are bucketed by the prefix before ``":"``. The bucket name
  is case-insensitive, so ``RAG:app1``, ``rag:app2``, and ``rag:`` share the
  same bucket. Values without ``":"`` and values with an empty prefix use no
  FDP directive. Buckets are assigned exclusive FDP placement identifiers in
  first-seen order while identifiers are available.
- If the number of discovered cache-salt buckets exceeds the number of
  registered FDP placement identifiers, additional buckets continue to store
  with no FDP directive and the adapter emits one warning. ``report_status()``
  exposes a fallback count and a bounded bucket sample instead of retaining the
  complete fallback bucket set. Empty ``cache_salt`` values also use default
  NVMe placement with no directive.
- With ``fdp_data_placement_policy="cache_salt_rank"``, placement is keyed by
  the case-insensitive ``cache_salt`` bucket prefix and the local rank encoded
  in ``kv_rank``. The suffix after ``":"`` remains part of the object key but
  does not affect FDP placement. For example, ``batch:app-a`` and
  ``batch:app-b`` share the ``batch`` bucket: local rank 0 from both
  applications shares one placement identifier, local rank 1 shares another,
  and so on. Each bucket can use at most the detected visible GPU count worth
  of placement identifiers. Extra ranks, or buckets that cannot obtain an
  identifier, store with no FDP directive.
- Sharing placement identifiers within a bucket can be intentional because the
  available FDP placement-identifier pool is finite. Operators can assign the
  same prefix to applications with similar cache lifetimes, or use a distinct
  prefix for each application when placement isolation is required. For
  example, ``app01:<suffix>`` through ``app16:<suffix>`` can provide 16
  application buckets with eight rank streams each, consuming up to 128
  placement identifiers when at least 128 identifiers are available and the
  adapter detects at least eight visible GPUs. Applications using the same
  prefix share the placement identifiers for equal local ranks instead of
  receiving separate sets.
- Bucket-to-placement assignments are process-local. Restart recovery does not
  need them for correctness because ``cache_salt`` is part of the object key,
  but first-seen FDP placement assignments may change after adapter restart.
- Slot affinity is process-local and is not stored in metadata checkpoints.
  After recovery, free slots have no recorded affinity until they are reused.
- Store and retrieve requests must use the same ``cache_salt`` to address the
  same object. This is the normal LMCache key identity rule; FDP placement is a
  write directive and is not used to locate data on reads.
- Metadata checkpoint writes use ``meta_checkpoint_placement_id`` when
   configured, otherwise they use default NVMe placement with no directive.
- For ``io_engine="spdk"``, ``device_path`` is optional: NVMe-oF targets are
  connected by SPDK using ``spdk_transport_type`` / ``spdk_target_ip`` /
  ``spdk_target_nqn``; local PCIe devices are addressed by PCIe address.
- ``io_engine="spdk"`` requires the SPDK/DPDK shared library and **hugepages**.
  The storage manager forces ``use_hugepages=True`` for the L1 buffer and aligns
  it to 2 MiB boundaries so it can be registered for zero-copy PCIe DMA.
- SPDK reserves **4096 MB (2048 × 2 MiB hugepages)** from the same OS hugepage
  pool that backs the L1 buffer. Size the 2 MiB hugepage pool for the L1 payload
  **plus** this reservation; the storage manager validates the combined demand
  at startup and fails fast with a clear error (naming the required
  ``vm.nr_hugepages``) if the free pool is short.
- ``LMCACHE_SPDK_IO_CONCURRENCY_FACTOR`` tunes SPDK submit chunk sizing. It is
  the divisor applied to the device-reported queue depth when computing the
  largest chunk a single submit may carry (default ``2``); raise it for smaller,
  numerous chunks that spread I/O over more concurrent submissions, or lower it
  for larger chunks. The value is read once at import time, so set it before
  starting the server.

**Fixed-buffer registration and memlock:**

With ``io_engine="io_uring"`` and ``enable_zero_copy=true``, the adapter
registers the stable L1 memory range during initialization. An anonymous pinned
``MixedMemoryAllocator`` exposes its full arena; ``LazyMemoryAllocator``
exposes only the currently pinned prefix. POSIX shared-memory arenas do not
expose an eligible range. Registration uses regions no larger than 1 GiB and
does not grow when the lazy allocator expands. Managed DRAM
(:ref:`mp-uvm-l1`) also exposes no eligible range.

The kernel charges registered buffers against ``RLIMIT_MEMLOCK`` unless the
process has ``CAP_IPC_LOCK``. The default lazy initial prefix is 20 GiB, so
allow at least that much locked memory, plus headroom for other registrations
and locked memory. Splitting the prefix into 1 GiB regions does not reduce
the total memlock requirement. See the Linux
`io_uring_register(2) manual <https://man7.org/linux/man-pages/man2/io_uring_register.2.html>`_.

For a Bash-launched server, inspect the soft and hard limits in KiB and set
the soft limit before starting the server from the same shell:

.. code-block:: bash

    ulimit -Sl
    ulimit -Hl
    # 20 GiB in KiB; requires a hard limit of at least this value.
    ulimit -Sl 20971520

If the hard limit is too low, raise it through the service, container, or
login configuration. A systemd service can use ``LimitMEMLOCK=infinity``;
a Docker container can use ``--ulimit memlock=-1:-1``. Apply the setting to
the process running the LMCache server, then restart it. Registration is
attempted once during adapter initialization.

If registration fails, the adapter logs a warning and continues with ordinary
io_uring. The adapter can therefore remain healthy even when fixed buffers
are inactive. Check ``RawBlockL2Adapter.report_status()["core"]`` for:

- ``fixed_buffers_registered``: ``true`` only after successful kernel
  registration.
- ``fixed_buffer_registered_bytes``: Total bytes in the registered regions;
  ``0`` when no buffers are registered. This is the registered range size,
  not the final L1 capacity or the number of bytes transferred.

Both fields also appear under each raw-block adapter in
:doc:`GET /status <../http_api>`:

.. code-block:: bash

    curl -fsS http://localhost:8080/status | jq '
      .storage_manager.l2_adapters[]
      | select(.type == "RawBlockL2Adapter")
      | .core
      | {fixed_buffers_registered, fixed_buffer_registered_bytes}'

For a successfully registered 20 GiB prefix, the result is:

.. code-block:: json

    {
      "fixed_buffers_registered": true,
      "fixed_buffer_registered_bytes": 21474836480
    }

Failed or skipped registration reports ``false`` and ``0``, as does a closed
adapter. Successful registration does not mean every request uses fixed I/O:
requests outside the registered prefix or crossing a region boundary still
use ordinary io_uring. When comparing performance, verify these fields and
keep ``enable_zero_copy`` enabled in both cases to isolate registration from
direct-buffer I/O.

**Configuration examples:**

Pass these L2 options to ``lmcache server``. For a server on
``127.0.0.1:5555``, use the MP client endpoint ``grpc://127.0.0.1:5555``.
A bare ``127.0.0.1:5555`` also selects the default gRPC request transport.

.. code-block:: bash

    # Basic raw_block with posix I/O
    --l2-adapter '{"type": "raw_block", "device_path": "/dev/nvme0n1", "slot_bytes": 1048576, "block_align": 4096, "header_bytes": 4096, "meta_total_bytes": 268435456, "use_odirect": true, "num_store_workers": 2, "num_lookup_workers": 1, "num_load_workers": 4}'

    # With io_uring
    --l2-adapter '{"type": "raw_block", "device_path": "/dev/nvme0n1", "slot_bytes": 1048576, "io_engine": "io_uring", "iouring_queue_depth": 256, "use_odirect": true}'

    # With libblkio (Rust extension built with --features blkio)
    --l2-adapter '{"type": "raw_block", "device_path": "/dev/nvme0n1", "slot_bytes": 1048576, "io_engine": "libblkio", "blkio_driver": "io_uring", "use_odirect": true}'

    # With io_uring_cmd (NVMe passthrough)
    --l2-adapter '{"type": "raw_block", "device_path": "/dev/ng0n1", "slot_bytes": 1048576, "io_engine": "io_uring", "use_uring_cmd": true, "iouring_queue_depth": 256, "max_data_transfer_size": 131072, "use_odirect": false}'

    # With FDP discovery and cache_salt prefix placement enabled
    --l2-adapter '{"type": "raw_block", "device_path": "/dev/ng0n1", "slot_bytes": 1048576, "io_engine": "io_uring", "use_uring_cmd": true, "fdp_enabled": true, "use_odirect": false}'

    # With FDP discovery and cache_salt/rank placement enabled
    --l2-adapter '{"type": "raw_block", "device_path": "/dev/ng0n1", "slot_bytes": 1048576, "io_engine": "io_uring", "use_uring_cmd": true, "fdp_enabled": true, "fdp_data_placement_policy": "cache_salt_rank", "use_odirect": false}'

    # With FDP discovery only, keeping KV data writes on default NVMe placement
    --l2-adapter '{"type": "raw_block", "device_path": "/dev/ng0n1", "slot_bytes": 1048576, "io_engine": "io_uring", "use_uring_cmd": true, "fdp_enabled": true, "fdp_data_placement_policy": "none", "use_odirect": false}'

    # With the SPDK I/O engine over NVMe-oF (TCP); the device_path is optional
    --l2-adapter '{"type": "raw_block", "slot_bytes": 1048576, "io_engine": "spdk", "spdk_transport_type": "tcp", "spdk_target_ip": "192.168.1.1", "spdk_target_port": "4420", "spdk_target_nqn": "nqn.2016-06.io.spdk:cnode1"}'

    # With the SPDK I/O engine for a local PCIe NVMe device
    --l2-adapter '{"type": "raw_block", "slot_bytes": 1048576, "io_engine": "spdk", "spdk_transport_type": "pcie", "spdk_target_ip": "0000:01:00.0"}'

    # With eviction
    --l2-adapter '{"type": "raw_block", "device_path": "/dev/nvme0n1", "slot_bytes": 1048576, "load_checkpoint_on_init": false, "eviction": {"eviction_policy": "LRU", "trigger_watermark": 0.9, "eviction_ratio": 0.1}}'

**Failure handling and shutdown:**

Recoverable ``io_uring`` submission errors (``EAGAIN``, ``EINTR``, ``EBUSY``)
retry after completion progress or 1–100 ms exponential backoff. Permanent
errors, or 30 seconds without submission or completion progress, mark the
worker unhealthy and stop new native I/O. The core status exposes the failure
reason as ``worker_error``.

This submit-worker retry and worker-error model is a property of the Linux
``io_uring`` submission/completion queues and their polling worker, so it applies
to ``posix``/``io_uring``/``io_uring_cmd``. The ``spdk`` engine instead drives
I/O synchronously through the C++/SPDK workers it launches at init
(``launch_spdk_workers``); it reports no terminal worker error (its
``worker_error`` is always empty), so the core stays healthy until close, and a
per-request SPDK I/O failure surfaces as an exception from the blocking
write/read call that the task's finish callback catches and reports as a failed
store/load result for that task only — without marking the engine failed or
triggering the known-worker-failure path (all-zero lookup/load bitmaps).

On an initialized MP adapter with ``io_engine="io_uring"`` and
``use_uring_cmd=true``, a read completion with NVMe SCT 2 / SC 0x81
confirms an Unrecovered Read Error (UECC). The status mask ignores CRD,
More and DNR. POSIX and ordinary ``io_uring`` surface Linux errors and
retain per-request handling.

Slot quarantine requires a matching raw-block wheel with typed completion
errors. Older wheels report failed reads as per-request misses.

On a confirmed UECC while loading a cached payload, the core quarantines
the affected data slot until the handle closes. Lookup and load miss for
the slot's key. The worker keeps serving other slots, including successful
keys in the same load. A later store can cache the recomputed key in a
different slot. Each quarantined slot reduces usable capacity by one slot.

For a full-attention prefix request for A, B and C, if B fails and no
other tier supplies B, the serving caller gets only A. If A fails, the
prefix is empty. The prefetch controller applies this rule after combining
the available tiers. A separate request can still use healthy C.

The core logs the failed byte range and raw NVMe status. The adapter's core
status exposes ``quarantined_slot_count``, ``last_payload_uecc`` and the
remaining ``usable_capacity_bytes``. A payload UECC alone leaves the worker
healthy. Checkpointing continues and records the remaining indexed keys.
The quarantine set is local to the open handle. After restart the allocator
can reuse the slot, and an unreadable range can trigger quarantine again.
Checkpoint and slot-header recovery reads retain their per-request handling.

After a known worker failure, new prefetch tasks report failure through their
normal task results and new stores are skipped. The adapter still publishes
completion results and notifications so controllers can release locks and
buffers; the serving engine can recompute missing data instead of receiving a
synchronous storage exception. Valid hits from L1 or other L2 adapters remain
usable. The legacy non-MP raw-block backend also skips new stores after worker
failure.

Already-accepted I/O retains its buffers until completion or successful
cancellation. Close and destructor cleanup release the Python GIL while
waiting, but can still block indefinitely if accepted I/O cannot finish or be
cancelled. The 30-second submission retry budget is not a shutdown timeout.

**Hardware-gated FDP status validation:**

FDP live-device validation is opt-in because it requires an FDP-capable NVMe
namespace character device. The status probe opens the character device through
the Rust raw-block binding and calls ``fetch_fdp_status()`` with a read-only file
descriptor. It does not issue writes, initialize the MP adapter layout, write KV
data, or verify the MP adapter's cache-salt placement policy.

.. code-block:: bash

    LMCACHE_TEST_FDP_CHAR_DEVICE=/dev/ng0n1 \
      pytest -q tests/v1/distributed/l2_adapters/raw_block/test_fdp_status_probe.py

When the variable is not set, the test skips. If the configured device, kernel,
or controller does not support the FDP status query, the test skips with the
underlying capability error. A passing status probe only confirms that the live
device can answer the FDP status query; full adapter initialization and KV write
placement on hardware are separate validations.
