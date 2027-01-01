Mooncake Store
==============

An L2 adapter backed by the native C++ Mooncake Store connector.  Uses
`Mooncake <https://github.com/kvcache-ai/Mooncake>`_ for high-performance
distributed KV cache storage with RDMA support.

When the client uses RDMA or requests NVMe-oF replicas, LMCache requires
a contiguous L1 memory region for registration.  The distributed storage
manager passes this L1 memory descriptor to the adapter factory automatically
in MP mode.  If the descriptor is missing or invalid, adapter creation fails
with ``ValueError``.

**Prerequisites -- Building with Mooncake support:**

The Mooncake extension is **not** built by default.  You must explicitly
enable it:

.. code-block:: bash

    BUILD_MOONCAKE=1 python -m pip install -e . --no-build-isolation --verbose

Install PyTorch and ``requirements/build.txt`` in the active environment first.
The native adapter also needs Mooncake Store's C++ headers and shared library
(``libmooncake_store.so`` on Linux); installing a Python Mooncake package alone
does not establish that these build artifacts are available. Use headers and
libraries from the same Mooncake build.

The ``BUILD_MOONCAKE`` environment variable controls compilation:

- ``BUILD_MOONCAKE=1``: Enable the Mooncake C++ extension.
- ``BUILD_MOONCAKE=0``: Force disable (highest priority), even if
  ``MOONCAKE_INCLUDE_DIR`` is set.
- **Not set**: Falls back to checking ``MOONCAKE_INCLUDE_DIR`` for
  backward compatibility.  If ``MOONCAKE_INCLUDE_DIR`` is also unset,
  the extension is skipped.

For a shared SDK built with CMake, point ``MOONCAKE_LIB_DIR`` at the directory
containing ``libmooncake_store.so`` in that build tree:

.. code-block:: bash

    BUILD_MOONCAKE=1 \
    MOONCAKE_LIB_DIR=/path/to/mooncake/build/mooncake-store/src \
    python -m pip install -e . --no-build-isolation --verbose

LMCache finds ``compile_commands.json`` beside ``CMakeCache.txt`` in the library
directory or an ancestor. It reads the ``real_client.cpp`` compile context to
reuse that SDK's include directories and ``-D``/``-U`` definitions. No command
from the database is executed. SDK export definitions ending in ``_EXPORTS``
are excluded because LMCache is a consumer of the SDK. Conflicting contexts
fail the build with the metadata filename instead of selecting an arbitrary ABI.
Configure the SDK with ``-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`` if needed.

For an installed SDK without CMake compilation metadata, retain the explicit
header and library paths:

.. code-block:: bash

    BUILD_MOONCAKE=1 \
    MOONCAKE_INCLUDE_DIR=/path/to/mooncake/include \
    MOONCAKE_LIB_DIR=/path/to/mooncake/lib \
    python -m pip install -e . --no-build-isolation --verbose

Both path variables accept semicolon-separated directories. Quote the value so
the shell passes it as one argument. A Mooncake source build may require headers
from both its source tree and generated build tree, as well as dependency headers;
use the include paths for your SDK build rather than copying a version-specific
list:

.. code-block:: bash

    BUILD_MOONCAKE=1 \
    MOONCAKE_INCLUDE_DIR="/path/to/mooncake/include;/path/to/generated/include" \
    MOONCAKE_LIB_DIR="/path/to/mooncake/lib;/path/to/dependency/lib" \
    python -m pip install -e . --no-build-isolation --verbose

Without metadata, inspect the SDK's build configuration and pass matching
``-D`` definitions through ``CPPFLAGS``. Options such as ``WITH_METRICS`` and
``USE_URING`` can affect types exposed by the headers. The legacy build retains
``-DYLT_ENABLE_IBV``; metadata-based builds use the SDK's setting instead.
The SDK's own runtime dependencies must still be discoverable by the dynamic
linker, particularly when installed in a custom prefix.

**Troubleshooting extension loading:**

Before starting a server, check the extension in the same Python environment:

.. code-block:: bash

    python -c 'import torch; import lmcache.lmcache_mooncake as mc; print(mc.__file__)'

- ``No module named 'lmcache.lmcache_mooncake'``: the extension is unavailable in
  this environment. Check the verbose build output to confirm that the Mooncake
  extension was enabled and compiled, then reinstall with the paths above.
- ``libmooncake_store.so: cannot open shared object file`` (or another missing
  library): check the extension's runtime dependencies with ``ldd`` on Linux.
  ``MOONCAKE_LIB_DIR`` supplies library search paths and runtime paths when building
  the extension; its dependent shared libraries must also be discoverable by the
  dynamic linker at runtime.
- ``undefined symbol``: check that the loaded Mooncake libraries match the headers,
  ABI-affecting compiler definitions and dependency versions used to build the
  extension. Rebuild against the matching SDK; adding include paths alone does not
  repair a binary mismatch. Also check that the SDK's shared libraries link their
  own dependencies: unresolved symbols from a static dependency can survive the
  SDK build and only surface when Python imports the extension.

The adapter's startup error includes the original import failure and preserves it
as the chained exception, so a missing module can be distinguished from a dynamic
linker failure.

**LMCache-specific fields:**

- ``num_workers``: Number of C++ worker threads for the shared pool
  (default ``4``, must be > 0).

- ``per_op_workers`` (``dict[str, int]``, optional): A dict mapping lane keys
  to dedicated worker thread counts.  Supported keys:

  - ``"lookup"`` — threads for ``EXISTS`` operations.
  - ``"retrieve"`` — threads for ``GET`` / load operations.
  - ``"store"`` — threads for ``SET`` / put operations.
  - ``"delete"`` — threads for ``DELETE`` operations.

  Operations whose lane key is **not** present in the dict use the
  shared ``num_workers`` pool.  There is no requirement to set all
  keys — you can configure only the lanes that need dedicated pools.

**Mooncake fields:**

Set ``replica_num`` for memory replicas and ``nof_replica_num`` for NVMe-oF
SSD replicas. These non-negative integer counts apply to both individual and
batch writes. Omitted counts use the SDK defaults (one memory replica and zero
SSD replicas). At least one count must be positive. Positive NoF counts
require a configured NoF pool and a Mooncake SDK built with NoF.
Compile the LMCache native Mooncake extension with the matching
``-DUSE_NOF`` compiler flag.

The connector forwards the remaining SDK settings to Mooncake's
``setup_internal(ConfigDict)``. Refer to the
`Mooncake documentation <https://github.com/kvcache-ai/Mooncake>`_
for available setup keys (e.g., ``local_hostname``,
``metadata_server``, ``master_server_addr``, ``protocol``,
``rdma_devices``, ``global_segment_size``).

**Configuration example:**

.. code-block:: bash

    # Shared pool (default)
    --l2-adapter '{
      "type": "mooncake_store",
      "num_workers": 4,
      "local_hostname": "node01",
      "metadata_server": "http://localhost:8080/metadata",
      "master_server_addr": "localhost:50051",
      "protocol": "tcp",
      "local_buffer_size": "3221225472",
      "global_segment_size": "3221225472"
    }'

    # Per-operation pools (GET-heavy workload)
    --l2-adapter '{
      "type": "mooncake_store",
      "per_op_workers": {
        "lookup": 2,
        "retrieve": 16,
        "store": 4
      },
      "local_hostname": "node01",
      "metadata_server": "http://localhost:8080/metadata",
      "master_server_addr": "localhost:50051",
      "protocol": "tcp"
    }'

**SSD-only example (NVMe-oF over RDMA):**

Reserve at least 1 GiB of free 2 MiB HugeTLB pages on the client for this
example. Replace the client IP, master and metadata addresses, and RDMA
device with those of your deployment. The server allocates a private L1 at
startup and registers it before the first write. Leave ``--shm-name`` empty
when using this configuration.

.. code-block:: bash

    lmcache server \
      --supported-transfer-mode lmcache_driven \
      --l1-size-gb 1 --no-l1-use-lazy --l1-use-hugepages \
      --eviction-policy LRU \
      --l2-adapter '{
        "type": "mooncake_store",
        "local_hostname": "192.0.2.10",
        "metadata_server": "http://192.0.2.20:8080/metadata",
        "master_server_addr": "192.0.2.20:50051",
        "protocol": "rdma",
        "rdma_devices": "mlx5_0",
        "global_segment_size": "0",
        "local_buffer_size": "0",
        "replica_num": 0,
        "nof_replica_num": 1
      }'

To use TCP for the Mooncake Transfer Engine, change ``"protocol": "rdma"`` to
``"protocol": "tcp"`` and omit ``rdma_devices``. Omitting ``protocol`` also
selects TCP. In both cases LMCache still registers L1 for the SPDK initiator.
The NVMe-oF target address and transport are configured separately. An SSD
exported over NVMe/RDMA continues to use RDMA for SSD reads and writes.

When the adapter starts, it queries the logical sector size of each mounted
NoF namespace. Mooncake chooses the SSD after LMCache submits the buffer, so
LMCache rounds writes to the largest sector size in the pool. For example,
an 8 MiB KV chunk encrypted with ``aesgcm`` has an 8,388,637-byte frame.
It occupies 8,389,120 bytes on a 512-byte-sector pool and 8,392,704 bytes
on a pool containing a 4 KiB-sector SSD. Padding is zeroed before the write.

Set ``--l1-align-bytes`` (default 4096) to a multiple of every target's
logical sector size. If the namespace list or sector sizes are unavailable
(including when the master address is an HA discovery URI), LMCache logs
a warning and writes the full aligned L1 slot. Recreate the adapter after
adding a target with a larger sector size. Reads expose the full destination
slot. For records written by older clients, the destination slot must be
at least as large as the original padded record. Decryption uses the
original frame length.

For full Mooncake setup instructions (master service, metadata server,
etc.), see `Mooncake <https://github.com/kvcache-ai/Mooncake>`_ .

**RDMA notes:**

- ``protocol: "rdma"`` requires a valid LMCache L1 memory descriptor.
- When using ``protocol: "rdma"``, it is recommended to disable lazy L1
  allocation with ``--no-l1-use-lazy`` so the L1 buffer is fully allocated
  before Mooncake registers it.
- TCP with only memory replicas does not require L1 preregistration.
- If Mooncake RDMA initialization fails at adapter creation time, verify that
  LMCache L1 memory is enabled and that the descriptor has a non-zero pointer
  and size.
