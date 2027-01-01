Raw Block with libblkio
=======================

.. _blkio-overview:

Overview
--------

``io_engine="libblkio"`` is an I/O engine option of the :doc:`raw_block`
L2 adapter. Instead of issuing ``pread``/``pwrite`` itself, the Rust
``RawBlockDevice`` hands every read and write to
`libblkio <https://gitlab.com/libblkio/libblkio>`_, which reaches the device
through a selectable driver (``blkio_driver``). The slot layout, metadata
checkpoints, and recovery are the same as with the other engines; only the
I/O path changes.

Use it when the device is only reachable through a libblkio driver (for
example a vhost-user or vDPA virtio-blk device in a VM or disaggregated
setup), or when the deployment already standardizes on libblkio (e.g. NIXL).
For plain local NVMe, ``io_engine="io_uring"`` is usually faster because it
batches submissions.

.. code-block:: text

   RawBlockL2Adapter -> RawBlockCore -> LibblkioBlockIO (Python)
                                             |
                          RawBlockDevice(io_engine="libblkio") (Rust, PyO3)
                                             |
                          libblkio -> blkio_driver -> block device

Key characteristics:

- **Selectable driver**: ``blkio_driver`` picks the libblkio driver
  (default ``"io_uring"``; also ``"virtio-blk-vhost-user"``,
  ``"virtio-blk-vhost-vdpa"``, ``"virtio-blk-vfio-pci"``).
- **Map/IO/Unmap per operation**: each read or write maps the host buffer,
  submits one request, waits for completion, then unmaps. This matches the
  NIXL ``registerBlkioBuf`` pattern.
- **Serialized I/O per device**: libblkio queues are not thread-safe, so the
  Rust layer holds a per-device lock across each map/submit/wait/unmap
  sequence. Concurrent adapter workers are safe but do not overlap I/O on the
  same device.
- **O_DIRECT**: controlled by the adapter's ``use_odirect`` option, which
  defaults to ``true``. Unaligned buffers are handled with the same
  aligned-prefix + bounce-tail path as the posix engine.


Prerequisites
-------------

- ``libblkio`` library and headers (see `Installing libblkio`_)
- The ``lmcache_rust_raw_block_io`` extension built with ``--features blkio``
  (see `Building`_). Released wheels do not enable this feature.
- A block device, or a pre-sized file for testing without O_DIRECT
- Root access when using O_DIRECT with a real block device


Installing libblkio
-------------------

**From package manager:**

.. code-block:: bash

    # Ubuntu/Debian
    sudo apt-get install libblkio-dev

    # RHEL/CentOS/Fedora
    sudo dnf install libblkio-devel

**From source:**

.. code-block:: bash

    git clone https://gitlab.com/libblkio/libblkio.git
    cd libblkio
    meson setup build
    ninja -C build
    sudo ninja -C build install
    sudo ldconfig

**Verify the install:**

.. code-block:: bash

    pkg-config --cflags --libs blkio
    # Expected: -I/usr/local/include -lblkio  (paths may vary)


Building
--------

.. code-block:: bash

    cd rust/raw_block
    pip install maturin
    # If libblkio is installed under /usr/local:
    export LIBRARY_PATH=/usr/local/lib:$LIBRARY_PATH
    maturin develop --release --features blkio

Without ``--features blkio`` the extension rejects ``io_engine="libblkio"``
with ``ValueError``.


Configuration
-------------

Select the engine in the ``raw_block`` adapter JSON:

.. code-block:: bash

    # Default libblkio driver (io_uring)
    --l2-adapter '{"type": "raw_block", "device_path": "/dev/nvme0n1", "slot_bytes": 1048576, "io_engine": "libblkio", "use_odirect": true}'

    # vhost-user virtio-blk device
    --l2-adapter '{"type": "raw_block", "device_path": "/var/run/vhost-blk.sock", "slot_bytes": 1048576, "io_engine": "libblkio", "blkio_driver": "virtio-blk-vhost-user", "use_odirect": false}'

.. list-table::
   :header-rows: 1
   :widths: 25 10 15 50

   * - Field
     - Type
     - Default
     - Description
   * - ``io_engine``
     - str
     - ``"posix"``
     - Set to ``"libblkio"`` to use this engine.
   * - ``blkio_driver``
     - str
     - ``"io_uring"``
     - libblkio driver name. Ignored unless ``io_engine="libblkio"``.
   * - ``use_odirect``
     - bool
     - ``true``
     - Open the device with O_DIRECT, bypassing the page cache.

All other ``raw_block`` fields (``slot_bytes``, ``block_align``,
``meta_total_bytes``, worker counts, ...) apply unchanged; see
:doc:`raw_block`. ``use_uring_cmd``, FDP options, and fixed-buffer
registration require ``io_engine="io_uring"`` and are not available with
libblkio.


Direct Usage
------------

.. code-block:: python

    from lmcache_rust_raw_block_io import RawBlockDevice

    dev = RawBlockDevice(
        "/dev/nvme0n1",
        writable=True,
        use_odirect=True,
        alignment=4096,
        io_engine="libblkio",
        blkio_driver="io_uring",  # optional
    )
    print(dev.size_bytes())

    data = bytearray(4096)
    dev.pwrite_from_buffer(offset=0, data=data, payload_len=100, total_len=4096)

    out = bytearray(4096)
    dev.pread_into(offset=0, out=out, payload_len=100, total_len=4096)
    dev.close()


Testing
-------

.. code-block:: bash

    # Config plumbing (always runs), device + RawBlockCore tests on a temp file
    pytest -xvs tests/v1/distributed/l2_adapters/raw_block/test_libblkio.py

    # Also run O_DIRECT tests on a real block device or loopback
    sudo LMCACHE_BLKIO_TEST_DEVICE=/dev/loop0 \
        python -m pytest -xvs tests/v1/distributed/l2_adapters/raw_block/test_libblkio.py

Tests other than the config-plumbing tests are skipped when the extension
was built without ``--features blkio``.

Setting Up a Loopback Device
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

    sudo dd if=/dev/zero of=/tmp/blkio_test.img bs=1M count=64
    LOOP_DEV=$(sudo losetup -f --show /tmp/blkio_test.img)

    sudo LMCACHE_BLKIO_TEST_DEVICE=$LOOP_DEV \
        python -m pytest -xvs tests/v1/distributed/l2_adapters/raw_block/test_libblkio.py

    sudo losetup -d $LOOP_DEV
    rm /tmp/blkio_test.img


Docker Considerations
~~~~~~~~~~~~~~~~~~~~~

Docker's default seccomp profile blocks ``io_uring`` syscalls, which the
default ``io_uring`` libblkio driver needs. Allow them with a custom profile:

.. code-block:: bash

    wget -O seccomp.json \
        https://raw.githubusercontent.com/moby/moby/master/profiles/seccomp/default.json
    # Add "io_uring_setup", "io_uring_enter", "io_uring_register"
    # to the "syscalls"[...]."names" array, then:
    docker run --security-opt seccomp=seccomp.json \
        --device /dev/loop0:/dev/loop0 -it <image>


Current Limitations
-------------------

1. **Single queue, serialized I/O** -- one libblkio queue per device, with
   I/O serialized by a lock. Use ``io_engine="io_uring"`` for parallel,
   batched submission.
2. **No batching or fixed buffers** -- the engine issues one request per
   buffer (``max_batch_size == 1``) and does not register L1 memory.
3. **No NVMe passthrough / FDP** -- ``use_uring_cmd`` and FDP placement
   require ``io_engine="io_uring"``.
4. **Opt-in build** -- requires building the Rust extension with
   ``--features blkio``.
