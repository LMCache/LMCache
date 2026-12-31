CLI Reference
=============

The ``lmcache`` command-line interface provides tools for launching,
managing, inspecting, and benchmarking LMCache servers and the inference
engines in front of them.

.. code-block:: bash

   lmcache <command> [options]

After installing LMCache, the ``lmcache`` command is available globally.
Run ``lmcache -h`` to see all commands, or ``lmcache <command> -h`` for a
specific command.

Installation
------------

The ``lmcache`` CLI ships in two packages:

.. list-table::
   :header-rows: 1
   :widths: 25 30 45

   * - Package
     - Install
     - When to use
   * - ``lmcache``
     - ``pip install lmcache``
     - Full install: server, CLI, and CUDA extensions. Required for
       ``server``, ``memory``, ``bench server``, ``bench l2``, and
       ``trace``. Linux + GPU.
   * - ``lmcache-cli``
     - ``pip install lmcache-cli``
     - CLI only: ``ping``, ``query``, ``describe``, ``kvcache``,
       ``quota``, ``bench engine``, ``bench quality`` (``run`` also needs
       ``pip install transformers``). No GPU required, any OS.

.. note::

   Do not install both packages in the same environment — they both provide
   the ``lmcache`` entry point.

Available Commands
------------------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Command
     - Description
   * - :doc:`server`
     - Launch the LMCache MP server (gRPC plus HTTP).
       Requires the full install.
   * - :doc:`coordinator`
     - Launch the LMCache MP coordinator (HTTP instance registry).
   * - ``memory``
     - Launch the memory orchestrator: the allocation and readiness
       authority for one shared memory region (Device-DAX / CXL or a
       file several servers map). Requires the full install. Design
       and flags: ``lmcache memory --help`` and
       ``docs/design/v1/memory_orchestrator/memory_orchestrator.md``.
   * - :doc:`describe`
     - Show detailed status of a running LMCache service.
   * - :doc:`ping`
     - Liveness check for LMCache or vLLM servers.
   * - :doc:`query`
     - Single-shot queries: one inference request to a serving engine
       (``engine``), or a read of the MP coordinator's read-only HTTP APIs
       (``coordinator``).
   * - :doc:`bench`
     - Run sustained benchmarks against an inference engine
       (``engine``), an LMCache MP server (``server``), or an L2 cache
       adapter (``l2``), compare a candidate serving stack's answer
       quality with a reference (``quality``), or analyze a recorded
       request trace offline (``trace-analyze``).
   * - :doc:`kvcache`
     - Manage KV cache state (e.g. clear L1 cache) on a running server.
   * - :doc:`quota`
     - Manage per-salt cache quotas (set, get, list, delete).
   * - :doc:`trace`
     - Inspect and replay storage-level trace files.
   * - :doc:`tool`
     - Run offline analysis tools (e.g. the cache simulator).

Output Formats
--------------

Commands that produce metrics share three common flags:

* ``--format {terminal,json}`` — stdout format (default: ``terminal``).
* ``--output PATH`` — also write metrics to a file (uses ``--format``).
* ``-q`` / ``--quiet`` — suppress stdout; rely on the exit code.

The terminal output uses human-readable labels (e.g. ``"Round trip time
(ms)"``), while JSON uses machine-readable keys (e.g.
``"round_trip_time_ms"``).

.. _cli-authentication:

Authentication
--------------

When the MP server or coordinator is started with an API key, every route
except its liveness check answers ``401`` without one. Every command that
calls those services sends the key: as ``Authorization: Bearer <key>`` on
HTTP requests, and as request-transport credentials on RPCs:

* ``describe kvcache``, ``kvcache``, ``quota``, and ``query coordinator``;
* ``bench engine`` and ``bench quality run``, on their requests to
  ``--lmcache-url`` and ``--capture-blend-metrics``;
* ``bench server``, on its RPCs to ``--rpc-url`` and its checksum queries
  to ``--url``;
* ``trace replay-events``, to ``--coordinator-url``.

The key is read from, in order:

1. ``--api-key-file PATH`` — a file holding one key.
2. ``LMCACHE_API_KEY_FILE`` or ``LMCACHE_API_KEY`` — the same variables the
   server and coordinator read, so one exported key serves both.

.. code-block:: bash

   export LMCACHE_API_KEY_FILE=/etc/lmcache/api-key
   lmcache describe kvcache --url http://localhost:8080
   lmcache quota list --url http://localhost:8080 --api-key-file ./api-key

There is no flag that takes the key itself, so it stays out of shell history
and process listings. Without a key, nothing is sent and an unauthenticated
server works as before. A ``401`` names both ways to supply the key; an
unreadable key file exits ``2`` before any request is sent.

The key is never sent to an inference engine. ``describe engine``,
``query engine``, and ``ping`` do not take ``--api-key-file``;
``bench engine`` and ``bench quality run`` send it only to the LMCache URL
above (``bench engine`` reads ``OPENAI_API_KEY`` for vLLM).

Adding New Commands
-------------------

New CLI subcommands are added by creating a ``BaseCommand`` subclass under
``lmcache/cli/commands/``; they are discovered and registered automatically.
See :doc:`/developer_guide/cli` for details.

.. toctree::
   :maxdepth: 1

   server
   coordinator
   describe
   ping
   query
   bench
   kvcache
   quota
   trace
   tool
