Native NIXL
===========

``nixl_native`` is LMCache's optional C++ NIXL L2 adapter. It registers the
complete L1 DRAM arena once per worker and submits each LMCache tile as one
NIXL descriptor-list transfer.

The backend is the single storage selector:

.. code-block:: text

   nixl_native
     -> backend selects a NIXL plugin
     -> the plugin's FILE_SEG or OBJ_SEG capability selects storage semantics
     -> backend_params are passed to that plugin

``POSIX`` advertising ``FILE_SEG`` and ``OBJ`` advertising ``OBJ_SEG`` are the
reference configurations below. Another plugin can be substituted only when it
supports ``DRAM_SEG`` and exactly one of those storage segments. The connector
checks those capabilities when it starts and rejects ambiguous plugins.

Build and runtime requirements
------------------------------

The ``lmcache/vllm-openai`` release and nightly images include the connector.
Elsewhere, install LMCache with the ``nixl`` extra (Python 3.10 to 3.14):

.. code-block:: bash

   pip install "lmcache[nixl]"

For a release, the extra installs the connector, published as the
``lmcache-nixl`` package at the same version as ``lmcache``, and the ``nixl``
runtime. To add it to an existing installation, pin the installed version:
``pip install "lmcache[nixl]==<installed version>"``. The adapter refuses an
``lmcache-nixl`` built for a different connector API, for example after
upgrading ``lmcache`` without the extra, and prints that command.

``lmcache-nixl`` is compiled against NIXL 1.3.1, tested with that and the newest
NIXL release, and depends on ``nixl>=1.3.0,<2``. The ``nixl`` package bundles
``libnixl`` and its plugins for CUDA 12 and CUDA 13; the adapter
loads the one matching torch's CUDA build, so no build flags or environment
variables are needed. The ``nixl`` wheel requires the system OpenSSL 3
libraries (``libssl.so.3``), present on Ubuntu 22.04+ and RHEL 9; on
RHEL/Alma/Rocky 8 install ``openssl3-libs`` from EPEL.

A source installation can build the connector into LMCache instead. The minimum
supported NIXL version is 1.3.0, and the NIXL installation must provide the
public C++ headers as well as ``libnixl``. Build LMCache with:

.. code-block:: bash

   export BUILD_WITH_NIXL=1
   export NIXL_INCLUDE_DIR=/opt/nixl/include
   export NIXL_LIBRARY_DIR=/opt/nixl/lib
   uv pip install -r requirements/build.txt
   uv pip install -e . --no-build-isolation

``NIXL_PREFIX=/opt/nixl`` can replace the two directory variables when the
installation uses conventional ``include`` and ``lib`` directories. The build
produces ``lmcache.lmcache_nixl`` as an isolated C++20 extension. A normal build
without NIXL headers and libraries does not build or import this extension.

At runtime, the dynamic NIXL plugins must be discoverable. NIXL normally looks
in the ``plugins`` directory next to ``libnixl``. Set ``NIXL_PLUGIN_DIR`` when
the plugins are installed elsewhere, and ensure the dynamic linker can find
``libnixl`` (for example with the system linker cache or ``LD_LIBRARY_PATH``).

Configuration reference
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 24 18 58

   * - Field
     - Default
     - Meaning
   * - ``type``
     - required
     - Must be ``"nixl_native"``.
   * - ``backend``
     - required
     - Uppercase NIXL plugin identifier, such as ``POSIX`` or ``OBJ``. Its
       advertised ``FILE_SEG`` or ``OBJ_SEG`` capability selects the strategy.
   * - ``backend_params``
     - ``{}``
     - String-to-string map passed to NIXL. A ``FILE_SEG`` backend also requires
       ``file_path`` and accepts ``use_direct_io`` and ``shard_dirs``.
   * - ``endpoints``
     - unset
     - ``OBJ`` only. List of object-store frontends; worker ``i`` uses entry
       ``i % len(endpoints)`` as its ``endpoint_override``. Mutually exclusive
       with ``backend_params.endpoint_override`` and limited to ``num_workers``
       entries. See :ref:`nixl-native-multi-endpoint`.
   * - ``num_workers``
     - ``4``
     - Positive worker count. Each worker owns one NIXL agent, backend handle,
       and registration of the full L1 arena.
   * - ``max_capacity_gb``
     - ``0``
     - Non-negative capacity for LMCache byte accounting. Zero disables the
       aggregate capacity signal.

The adapter rejects missing L1 memory, invalid backend names, backends that
advertise neither or both storage segments, non-string backend parameters, and
non-positive worker counts during startup. An inferred object strategy rejects
eviction configuration because NIXL 1.3 does not expose object deletion.

POSIX FILE example
------------------

Create a writable directory and start the MP server:

.. code-block:: bash

   install -d -m 0750 /data/lmcache/l2

   lmcache server \
       --host 0.0.0.0 --port 5555 \
       --l1-size-gb 32 \
       --l2-adapter '{
         "type": "nixl_native",
         "backend": "POSIX",
         "backend_params": {
           "file_path": "/data/lmcache/l2",
           "use_direct_io": "false"
         },
         "num_workers": 4,
         "max_capacity_gb": 100
       }'

POSIX transfers use path-mode registration. For example, a buffered store and
load can register these metadata strings (the path after the first colon is an
absolute cache path):

.. code-block:: text

   rw,create,sync:/data/lmcache/l2/model@0x00000000@0@00000001.data.tmp.42
   ro:/data/lmcache/l2/model@0x00000000@0@00000001.data

Each file in a batch receives a distinct synthetic device ID. NIXL opens a
registered path, owns its file descriptor through the transfer, and closes it
during deregistration. For stores, ``sync`` asks NIXL to preserve the durable
completion boundary. After deregistration closes the files, LMCache publishes
the completed temporary paths with an atomic no-replace operation in the same
filesystem; LMCache does not reopen transfer files or call ``fsync`` on
NIXL-owned descriptors.

The store path does not perform an existence query; the caller is expected to
query first. If another worker thread wins the publication race, an existing
file of the expected size is accepted, while a different size is an error. A
failed batch removes its unpublished temporary files and rolls back files
published by that batch. Concurrent workers are supported within one LMCache
process, but a ``file_path`` namespace must not be written by multiple LMCache
processes.

The submission path also performs no duplicate-key scan. Duplicate serialized
keys in one batch violate the caller contract and must be removed upstream.

Files persist when the connector closes. Lookup calls NIXL ``queryMem`` with
the complete deterministic path, not a mode-prefixed string. Load performs no
filesystem open, existence check, or size preflight in LMCache. The caller must
query first and provide the correct destination length; NIXL registers every
``ro:<absolute-path>`` descriptor and executes the tile as one batch. A
registration or transfer error fails that load batch. Delete removes the
deterministic file.

Set ``use_direct_io`` to ``"true"`` to request direct I/O for eligible FILE
buffers. The connector reads the target filesystem's direct-I/O alignment
from ``statvfs(file_path).f_bsize`` and decides eligibility per buffer: a
buffer uses direct I/O only when both its address and its byte length are
exact multiples of that alignment. An address- or length-misaligned buffer
automatically falls back to buffered I/O for that descriptor instead of
failing, so one batched request can mix both descriptor forms:

.. code-block:: text

   rw,create,sync,direct:<tmp>    (eligible store buffer)
   rw,create,sync:<tmp>           (misaligned store buffer, buffered fallback)
   ro,direct:<path>               (eligible load buffer)
   ro:<path>                      (misaligned load buffer, buffered fallback)

The fallback exists because unaligned buffers previously failed; selecting
the I/O mode per descriptor keeps the direct-I/O benefit for every eligible
buffer instead of rejecting the whole batch. This filesystem alignment is
independent of the L1 allocator alignment (``--l1-align-bytes``): L1 layout
is enforced by the allocator and adapter and is never validated by the
connector as a FILE I/O constraint. As an adapter-level optimization (not a
connector requirement), direct-I/O transfers still cover each object's full
alignment-padded L1 slot — logical bytes plus padding up to
``--l1-align-bytes`` — so padded buffers stay eligible for direct I/O.
On-disk files are therefore alignment-sized multiples, and loading them
requires the same ``--l1-align-bytes`` and direct-I/O setting as the store.
Buffered transfers (direct I/O off) and OBJECT storage are never padded.
The fallback covers only this deterministic alignment preflight: NIXL
registration, ``open()``, and transfer failures still fail the batch, and
the separate ``fs`` connector keeps its own behavior. ``shard_dirs: "true"``
stores files under two hash-prefix directories; choose that layout before
populating a cache.

OBJ OBJECT example
------------------

Inject credentials through the AWS environment or another credential provider
supported by the AWS SDK. Do not put credentials in ``backend_params`` because
configuration can be displayed by operational tooling.

.. code-block:: bash

   export AWS_ACCESS_KEY_ID='<access-key-from-secret-store>'
   export AWS_SECRET_ACCESS_KEY='<secret-key-from-secret-store>'

   lmcache server \
       --host 0.0.0.0 --port 5555 \
       --l1-size-gb 32 \
       --l2-adapter '{
         "type": "nixl_native",
         "backend": "OBJ",
         "backend_params": {
           "bucket": "example-lmcache-bucket",
           "endpoint_override": "s3.example.com:9000",
           "scheme": "https",
           "region": "us-east-1",
           "use_virtual_addressing": "false"
         },
         "num_workers": 4
       }'

.. _nixl-native-multi-endpoint:

Multiple object-store endpoints
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To spread workers over several frontends of one object store without a
separate load balancer, replace ``endpoint_override`` with ``endpoints``:

.. code-block:: json

   {
     "type": "nixl_native",
     "backend": "OBJ",
     "backend_params": {"bucket": "example-lmcache-bucket", "scheme": "http"},
     "endpoints": ["10.0.0.1:9020", "10.0.0.2:9020"],
     "num_workers": 4
   }

Each entry is used as that worker's ``endpoint_override`` and accepts the same
forms: ``host:port`` takes its scheme from ``backend_params.scheme`` (default
``https``), and a full URL such as ``http://10.0.0.1:9020`` sets its own scheme.
Worker ``i`` connects to ``endpoints[i % 2]``, so workers 0 and 2 use the first
endpoint and workers 1 and 3 the second. All endpoints must serve the same
bucket, because any worker may read an object another worker wrote. Startup
rejects an empty list, blank entries, more endpoints than ``num_workers``, and
combining ``endpoints`` with ``backend_params.endpoint_override``. If
``num_workers`` is not a multiple of the number of endpoints, the split is
uneven (for example 2 and 1 for 3 workers over 2 endpoints).

.. warning::

   This is load spreading, **not high availability**. Each worker stays on its
   endpoint for the life of the server and any worker can serve any request.
   If one of ``n`` endpoints goes down, about ``1/n`` of stores and loads fail
   until it is back; there is no failover. Provide HA in the object-store
   service itself (for example a load balancer or virtual IP) and use a single
   ``endpoint_override`` to point at it.

The tested NIXL 1.3 OBJ parameters are ``bucket``, ``endpoint_override``,
``scheme``, ``region``, ``use_virtual_addressing``, ``req_checksum``, and
``resp_checksum``. Consult the selected plugin's documentation before adding
other parameters.

OBJECT stores are unconditional whole-object writes. Store completion means
the NIXL request reached its terminal success state; the connector does not
perform an existence preflight. Query uses the plugin's object query API.
NIXL 1.3 returns existence but not object length, so the connector cannot reject
an oversized object before issuing a ranged read. Partial writes are impossible
through this adapter because every descriptor starts at object offset zero and
covers the complete LMCache object.

.. warning::

   NIXL 1.3 has no supported object-deletion API. ``nixl_native`` therefore
   reports ``supports_delete: false`` and rejects eviction configuration for
   ``OBJECT``. Objects remain until external bucket lifecycle or administrative
   tooling removes them.

Persistent identities
---------------------

Names follow ``nixl_store_dynamic``. A model slash becomes ``--`` and all
``ObjectKey`` identity fields are retained:

.. code-block:: text

   <safe-model>@0x<kv-rank-8hex>@<object-group-hex>@<chunk-hash-hex>[@salt].data

For example, model ``org/model``, rank 42, object group 7, hash ``00112233``,
and salt ``tenant`` becomes:

.. code-block:: text

   org-SEP-model@0x0000002a@7@00112233@tenant.data

This is the same persistent filename format used by ``fs_native``. With
``shard_dirs: "true"``, the example lives below
``00/11/``. For object storage those separators form an object-key prefix; for
file storage they are directories beneath ``file_path``.

Benchmarking
------------

Use the public L2 benchmark so all adapters receive equivalent arena-backed
buffers. The following command verifies a POSIX round trip:

.. code-block:: bash

   lmcache bench l2 \
       --l2-adapter '{"type":"nixl_native","backend":"POSIX","backend_params":{"file_path":"/data/lmcache/bench","use_direct_io":"false"},"num_workers":4}' \
       --num-keys 32 --in-flight 4 --data-size-kb 256 \
       --l1-align-bytes 4096 --warmup-rounds 2 --rounds 10 \
       --no-skip-verify

Run the same command with ``fs_native`` on the same filesystem, payload size,
worker count, and cache state. The existing Python ``nixl_store`` and
``nixl_store_dynamic`` adapters should also be compared after confirming that
their prepared-descriptor index contract is compatible with the benchmark's
arena offsets. On the current development tree with NIXL 1.3.1, both Python
adapters reject this harness with ``makeXferReq local index out of range``; do
not report their failed runs as performance results.

Record the NIXL version, filesystem/device, direct-I/O setting, CPU allocation,
and whether the page cache was warm. OBJ results must also record the
object-store implementation, network topology, request size, and non-secret
endpoint settings.

Troubleshooting
---------------

``lmcache_nixl`` cannot be imported
   Install ``lmcache[nixl]`` at the installed ``lmcache`` version. For a source
   build, rebuild with ``BUILD_WITH_NIXL=1`` and verify that
   ``NIXL_INCLUDE_DIR`` contains ``nixl.h`` and ``NIXL_LIBRARY_DIR`` contains
   ``libnixl.so``.

``import nixl`` fails with ``libssl.so.3: cannot open shared object file``
   The host lacks OpenSSL 3, which the ``nixl`` wheel links but does not
   bundle. Install it (``openssl3-libs`` from EPEL on RHEL-family 8) or use a
   newer base OS.

Plugin discovery or backend creation fails
   Verify NIXL 1.3 or newer, set ``NIXL_PLUGIN_DIR`` to the installed plugin
   directory, and confirm that the requested plugin supports ``DRAM_SEG`` and
   exactly one of ``FILE_SEG`` or ``OBJ_SEG``.

Buffer is outside the registered L1 arena
   The factory must receive the same L1 arena that owns every submitted
   ``MemoryObj``. The connector deliberately does not register arbitrary
   process memory.

Direct I/O is not used for some buffers
   Eligibility is per buffer: the buffer address and byte length must both be
   exact multiples of the filesystem's direct-I/O alignment, read from
   ``statvfs(file_path).f_bsize``. Misaligned buffers fall back to buffered
   I/O for that descriptor instead of failing, so this is a performance
   observation, not an error. Keep ``--l1-align-bytes`` at or above the
   filesystem block size so the adapter's padded L1 slots stay eligible.

OBJ authentication or lookup fails
   Check the credential provider, bucket, endpoint, scheme, region, and path
   versus virtual addressing choice. Status output includes backend and storage
   type but never includes ``backend_params`` or credential values.
