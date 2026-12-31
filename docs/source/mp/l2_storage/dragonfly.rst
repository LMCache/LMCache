Dragonfly
=========

`Dragonfly <https://github.com/dragonflydb/dragonfly>`_ is a Redis-compatible
in-memory data store. LMCache uses it as an L2 tier through the :doc:`RESP <resp>`
adapter, so there is no separate adapter type: set ``"type": "resp"`` and point
it at a Dragonfly server. Several LMCache servers that share one Dragonfly can
load KV cache chunks that another server computed.

Starting Dragonfly
------------------

For a shared cache, run Dragonfly in cache mode with a memory limit.
For a single writer that relies on prefix hits, see
:ref:`dragonfly-single-writer`.

.. code-block:: bash

    dragonfly --bind=127.0.0.1 --port=6379 --cache_mode=true --maxmemory=8gb

Or with Docker:

.. code-block:: bash

    docker run -p 127.0.0.1:6379:6379 --ulimit memlock=-1 \
        docker.dragonflydb.io/dragonflydb/dragonfly \
        --cache_mode=true --maxmemory=8gb

.. warning::

   With ``--cache_mode=true`` and the RESP default ``max_capacity_gb=0``,
   Dragonfly decides what to evict under memory pressure. It can evict by
   hash table slot without considering prompt order. For a full-attention
   prompt with chunks ``A B C D``, if Dragonfly evicts ``B`` and L1 cannot
   supply it, prefix prefetch can reuse only ``A`` even if ``C`` and ``D``
   remain cached. See `LMCache issue #7927
   <https://github.com/LMCache/LMCache/issues/7927>`_.

Size ``--maxmemory`` for the KV cache you want to keep warm. KV state takes
``2 x layers x KV heads x head dimension x bytes per value`` per token. For
Llama 3.1 8B in fp16 that is 128 KiB per token, so a 64K-token context takes
8 GiB.

Configuring the adapter
-----------------------

The adapter takes the same fields as :doc:`RESP <resp>`. ``host`` and ``port``
are required; ``username``, ``password``, ``num_workers`` and
``max_capacity_gb`` are optional.

.. _dragonfly-single-writer:

LMCache-managed eviction for a single writer
--------------------------------------------

For prefix-sensitive workloads with one writer, use LMCache's L2 LRU.
It favors keeping earlier chunks in each batch. Start with an empty,
dedicated Dragonfly instance and disable server-side eviction. Each LMCache
process tracks the sizes of its own writes locally. Keys from other writers
or previous runs go uncounted, and server-side evictions leave the local
byte count too high.

.. code-block:: bash

    dragonfly --bind=127.0.0.1 --port=6379 --cache_mode=false --maxmemory=8gb

In another terminal, set ``max_capacity_gb`` below ``--maxmemory`` to leave
room for overhead and writes between eviction cycles. Enable L2 LRU in the
adapter's ``eviction`` block. The server flag ``--eviction-policy`` controls L1.

.. code-block:: bash

    lmcache server --host localhost --port 5555 \
        --chunk-size 256 --l1-size-gb 2 --eviction-policy LRU \
        --l2-adapter '{
            "type": "resp", "host": "127.0.0.1", "port": 6379,
            "max_capacity_gb": 6,
            "eviction": {"eviction_policy": "LRU"}
        }'

Sharing one Dragonfly across LMCache servers
--------------------------------------------

Use ``--cache_mode=true`` and leave ``max_capacity_gb`` at ``0`` for each writer.
Start one LMCache server per vLLM instance and point every ``--l2-adapter`` at
the same Dragonfly. Servers on the same machine need their own ``--port``,
``--http-port`` and ``--prometheus-port``, and every server needs the same
``--chunk-size``.

.. code-block:: bash

    lmcache server --host localhost --port 5555 \
        --http-port 8090 --prometheus-port 9090 \
        --chunk-size 256 --l1-size-gb 2 --eviction-policy LRU \
        --l2-adapter '{"type": "resp", "host": "127.0.0.1", "port": 6379}'

    lmcache server --host localhost --port 5556 \
        --http-port 8091 --prometheus-port 9091 \
        --chunk-size 256 --l1-size-gb 2 --eviction-policy LRU \
        --l2-adapter '{"type": "resp", "host": "127.0.0.1", "port": 6379}'

Launch each vLLM instance with the ``LMCacheMPConnector`` and set
``lmcache.mp.port`` to the port of its own LMCache server, as described in
:doc:`../deployment`. If you use the coordinator, see the ``shared`` option in
:doc:`index`.

Checking that it works
----------------------

Send the same long prompt to two vLLM instances, one after the other. On the
second instance's LMCache server, the prefetch line shows where the chunks
came from. ``(0 L1, 21 L2)`` means none were in that server's L1 and all 21
were loaded from Dragonfly:

.. code-block:: text

    Prefetch request completed (L1+L2): 21/21 retained keys (0 L1, 21 L2) in 73.7 ms
    Retrieved 5376 tokens in 0.014 seconds

The counts depend on the prompt length and ``--chunk-size``.

Tested configuration
--------------------

Verified with LMCache 0.5.8, vLLM 0.33.0 and Dragonfly v2.1 on a single
NVIDIA T4: two vLLM instances, each with its own LMCache server, sharing one
Dragonfly over plain TCP without authentication or TLS. This test did not
cover eviction under memory pressure, replication or Dragonfly clusters.
