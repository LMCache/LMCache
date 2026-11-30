.. _mp_kv_cache_management:

KV Cache Management
===================

.. note::

   The multiprocess (MP) cache-management surface (operations such as
   ``move``, ``pin``, and ``compress``) is **coming soon**.

   Until it lands, the legacy management commands remain available from
   `LMCache_inprocess <https://github.com/LMCache/LMCache_inprocess>`_.

Recomputed missing blocks
-------------------------

The full-attention vLLM and single-GPU SGLang adapters track failed delivery
ranges independently of the normal stored-prefix cursor. After the engine
commits recomputation, those ranges become eligible for ordinary asynchronous
``STORE``. Healthy suffix chunks are not resubmitted solely because an earlier
chunk failed.

This bookkeeping correction adds no storage policy or retry loop. GPU source
ownership follows the existing transfer pins; L1 admission, deduplication and
L2 offload use the same path as any newly computed block. A successful ordinary
``STORE`` acknowledgment covers L1 admission, not completion of a CMX PUT.
External write completion can be verified with existing L2 tracing.

A request-scoped delivery failure does not prove external-object loss. The
adapter conservatively removes its already-stored assumption for the failed
range; lower cache layers retain their normal miss and deduplication behavior.

Tensor-parallel vLLM repair
---------------------------

With the companion vLLM TP repair implementation, eligible attention-only
models can retain healthy shards across a rank-local external-cache failure.
This path uses the existing ``kv_load_failure_policy=repair`` setting and
requires one MP server, PP=1, no context parallelism, and non-replicated KV
heads. Suffix recompute retains normal contiguous-prefix lookup; selective
repair alone opts into coverage-aware lookup.

The adapter records the failed engine ranks for each missing range. After
the engine commits regeneration, only those ranks submit the existing normal
``STORE`` operation. Rank-specific acknowledgments accumulate across scheduler
steps; a missing or duplicate rank result cannot release another rank's source
pin. Failure keeps the range eligible under existing STORE behavior. The
ordinary packed KV-rank key already includes world size, so this does not add
a storage-key format or storage-protocol version.

Selective repair currently accepts one logical missing span per request. If
different TP ranks lose different block positions, coverage-aware lookup returns
the ordinary contiguous prefix and the engine recomputes the suffix from the
earliest missing position. Same-position loss on multiple ranks remains eligible
for selective repair.

Hybrid TP, replicated-head layouts, multiple MP servers and PP repair are not
enabled by this change. Same-topology numerical and CMX traces are required
before treating a new TP configuration as qualified.
