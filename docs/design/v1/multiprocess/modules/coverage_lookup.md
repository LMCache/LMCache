# Coverage-aware full-attention lookup

A consumer that supplies `holemiss_coverage: true` already understands terminal
RETRIEVE coverage. For a single complete full-attention object group, lookup
uses the existing `full` prefetch policy instead of stopping at the first miss.
Healthy objects beyond one missing chunk stay read-locked in their owning L1.

```
EXISTS:       present  missing  present
prefetch:     retained         retained
status:       recovery extent spanning all three chunks
RETRIEVE:     loaded   failed   loaded
engine:       selective repair or ordinary suffix recompute
STORE:                regenerated block, through the ordinary path
```

The status extent reserves engine space; it does not certify missing KV as
usable. The consumer must wait for terminal transfer evidence before normal
execution. Empty caches and more than one missing column fall back to the
contiguous prefix and release unused suffix locks. Windowed/recurrent layouts,
unfull chunks and consumers without the capability keep legacy prefix semantics.

`MPCacheServerContext.get_read_owners` exposes the lookup's actual owners even
with a single L1 for these consumers. RETRIEVE reads and completes only keys in
that map; missing positions remain `None` and become ordinary failed-chunk
coverage. Abandoned-range cleanup likewise filters by actual ownership, so it
cannot decrement a nonexistent hole's anonymous read lock. Hit metrics count
present chunks rather than the recovery extent.

The vLLM adapter enables this contract for TP=1, one full-attention group,
without speculative decoding or unfull-chunk saving, under the repair policy.
Suffix recompute keeps normal contiguous-prefix lookup; both policies can still
consume real terminal delivery failures. It emits existing native
load attestations/failure reports and suppresses duplicate flat errors owned by
a structured repair. Suffix recompute still receives the ordinary flat failure.
Terminal delivery failures retain healthy external-store frontiers through the
existing dirty-range bookkeeping and normal MP STORE path. An earlier lookup
miss under suffix recompute instead advances only the ordinary prefix frontier;
its recomputed suffix follows normal STORE and layer deduplication.

Tests: `tests/v1/multiprocess/test_lookup_coverage.py` covers first/middle/last
holes, empty/multiple-hole fallback, exact owner cleanup and legacy behavior.
`tests/v1/test_mp_connector_unfull_chunk.py` exercises attention-only evidence
and write-back frontiers for both engine policies through public connector hooks.
