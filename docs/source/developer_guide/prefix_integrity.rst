Experimental prefix integrity
=============================

Enable this opt-in scheduler guard on a dedicated vLLM MP connector to
keep a query's token selection and all its continuations out of shared KV.
Use a fresh storage domain with trusted, dense writers. Turn off vLLM
automatic prefix caching and lazy offload. The connector rejects local
prefix caching at startup because a local hit can precede the MP hook.

A minimal local report for the model called ``test-model`` isolates every
token-dropping request. Save this as ``/srv/pia.json`` on the scheduler.

.. code-block:: json

   {"schema":"lmcache.pia.v1","model":"test-model","rules":[]}

Add this setting to ``kv_connector_extra_config`` and restart the engine.

.. code-block:: json

   {"lmcache.mp.pia_manifest":"/srv/pia.json"}

Ordinary dense requests retain MP lookup and storage. The scheduler owns
the ``lmcache.tag.pia_base`` cache identity tag. Its value is the SHA-256
digest of the report. Even a formatting change creates a cold namespace.
Preserve the usual model revision, dtype, tenant salt and adapter identity.

For a read-only trial, first check the installed plugin, model revision,
selector budget and the ability to select from restored KV. Some methods
also require query scores skipped by a prefix hit. Use a report containing
the tested rules and set ``lmcache.mp.pia_restore_sha256`` to the reviewed
file's digest. An exact algorithm and config match can read dense KV into
private blocks. Every other selection recomputes privately. A selection
request never publishes KV, even after a passing screen. Its configuration
travels in ``kv_transfer_params``, for example

.. code-block:: json

   {"lmcache.token_drop":{"algorithm":"query_aware","config":{"budget_k":8}}}

The example name denotes a test selector. This switch does not install or
execute a selector. The scheduler controls external KV traffic. The
separate offline SDK helper ``retrieve_private_kv`` reads a complete dense
prefix and uses caller-supplied per-head indices. It never calls STORE.
The file-backed ``DenseSnapshot`` helper demonstrates CPU page isolation.
For a paged layer, ``copy_selected_pages`` copies only retained rows into
caller-owned disjoint blocks. It rejects source page overlap before any
write. The caller still owns GPU allocation, fencing and publication.

To roll back, remove both settings and restart. Keep any previously
untrusted namespace isolated. See
``docs/design/integration/vllm/experimental/prefix-integrity.md`` for the
interchange, offline tests and limits.

Run a preflight
---------------

From the source checkout, validate the report before starting vLLM. The
reader runs with the Python standard library alone. Set ``MODEL`` to the
model identifier in the report. The generated config uses a local gRPC
MP server on port 5555. Specify ``--port`` to change the MP port and
``--cpu`` on a CPU engine. Use ``--restore-sha256`` only with a previously
reviewed digest for an isolated dense read experiment.

.. code-block:: sh

   reader=lmcache/integration/vllm/experimental/prefix_integrity.py
   config=$(python -I -S "$reader" /srv/pia.json --model "$MODEL") || exit 1
   vllm serve "$MODEL" --host 127.0.0.1 --no-enable-prefix-caching \
       --kv-transfer-config "$config"

The reader sends diagnostics to stderr and writes only the transfer
configuration to stdout. It starts no processes. The scheduler checks
the policy again at startup. Keep the report read-only.

Qualify a hybrid prefix
-------------------------

Two requests can share the same text and still produce different cached
state if prefill ran in different chunks. The experimental local restore
controller requires a pinned ``lmcache.pia.v4`` calibration. Record
``prefill`` as pairs of request and total batch token counts for each
executed step through the hit. For example, ``[[512, 768]]`` means the
request contributed 512 of the 768 tokens scheduled in one step.

Compare each restore with the verified warm hit for the same input.
Set ``warm_match`` to true only if all pairs agree. Collect fresh
measurements when the history changes. A configured batch limit alone
cannot identify the work the engine executed.

Version 3 reports remain readable for diagnostics. They can no longer
authorize local restore. The multi-process connector recomputes hybrid
requests with either version. The application must explicitly bind the
local controller in an isolated single-rank engine.
