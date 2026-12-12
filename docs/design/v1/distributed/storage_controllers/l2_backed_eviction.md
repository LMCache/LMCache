# L2-backed L1 eviction

When the L2 writer is congested, the L1 LRU can discard a KV object that is
still waiting for a store reservation. The MP server's optional
`--l1-evict-l2-backed-first` prioritizes LRU entries whose configured L2
adapter has reported a successful store.

A startup-local listener receives exact stored/deleted keys. The LRU retains
only hints for keys it already tracks, never a catalog of L2. Removing an L1
entry drops its hint. Detaching or reconfiguring the backing adapter clears
the hints and disables its listener until the server restarts. The opt-in requires one L1 manager using LRU and one
non-shared L2 adapter so an adapter notification has an unambiguous owner.

The existing eligibility check applies to both groups. The policy uses LRU
order within each group and fills the original batch size from the ordinary
group if there are too few backed candidates. The hint affects victim choice
only. The L1 manager still rechecks eligibility on deletion and the L2 read
path still validates cache hits.

With no confirmed copy (including after startup), the policy uses ordinary
LRU ordering. No disk lookup, read reservation, or pinning is added to
eviction. A runnable configuration adds the flag to a server using
`--eviction-policy LRU` and one `--l2-adapter`. GPU throughput remains to be
validated for this option.
