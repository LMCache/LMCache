Dragonfly
=========

`Dragonfly <https://github.com/dragonflydb/dragonfly>`_ is a Redis-compatible
in-memory data store. LMCache uses it as an L2 tier through the :doc:`RESP <resp>`
adapter, so there is no separate adapter type: set ``"type": "resp"`` and point
it at a Dragonfly server. Several LMCache servers that share one Dragonfly can
load KV cache chunks that another server computed.

Starting Dragonfly
------------------

Run Dragonfly in cache mode with a memory limit:

.. code-block:: bash

    dragonfly --bind=127.0.0.1 --port=6379 --cache_mode=true --maxmemory=8gb

Or with Docker:

.. code-block:: bash

    docker run -p 127.0.0.1:6379:6379 --ulimit memlock=-1 \
        docker.dragonflydb.io/dragonflydb/dragonfly \
        --cache_mode=true --maxmemory=8gb

``--cache_mode=true`` makes Dragonfly evict entries when it gets close to
``--maxmemory``. With the default ``max_capacity_gb`` of ``0``, LMCache does not
track L2 usage, so Dragonfly's own eviction decides what to drop.

Size ``--maxmemory`` for the KV cache you want to keep warm. KV state takes
``2 x layers x KV heads x head dimension x bytes per value`` per token. For
Llama 3.1 8B in fp16 that is 128 KiB per token, so a 64K-token context takes
8 GiB.

Configuring the adapter
-----------------------

The adapter takes the same fields as :doc:`RESP <resp>`. ``host`` and ``port``
are required; ``username``, ``password``, ``num_workers`` and
``max_capacity_gb`` are optional.

**Configuration example:**

.. code-block:: bash

    lmcache server --host localhost --port 5555 \
        --chunk-size 256 --l1-size-gb 2 --eviction-policy LRU \
        --l2-adapter '{"type": "resp", "host": "127.0.0.1", "port": 6379}'

Sharing one Dragonfly across LMCache servers
--------------------------------------------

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
Dragonfly over plain TCP without authentication or TLS. Eviction under memory
pressure, replication and Dragonfly clusters are untested.
