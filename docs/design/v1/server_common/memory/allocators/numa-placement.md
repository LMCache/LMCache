# NUMA placement for lazy DRAM L1

A standalone MP server can outlive its workers. Choose the placement of each
tagged DRAM pool once at creation. Keep one tensor and one address manager so
that transfer code can continue to use a base pointer plus offsets.

* Omitted `numa_sizes_gb` leaves the existing allocation path unchanged.
* `"auto"` counts visible devices by PCI node within the thread's allowed
  memory set. Ascend may also use a CPU affinity that resolves to one node.
  If any device has unknown or ambiguous locality, or no mapping survives
  filtering, start with equal shares across allowed online memory nodes.
* An object maps decimal node IDs to exact positive GiB quotas, in 64 MiB
  units. Validate the sum, allowed nodes and per-node free memory before
  mapping. Never redistribute explicit quotas.

For automatic placement, split 64 MiB chunks by device count (equal weights
for uniform affinity) using largest remainders and stable node-ID ties.
Round each node's current `MemFree` down to whole 64 MiB chunks.
Protect all feasible local shares first. Redistribute
only shortfalls, exhausting same-socket options before crossing sockets.
Within each tier prefer shorter Linux NUMA distances. Split a shortfall among
equally distant nodes in proportion to their spare budgets after preserving
their own shares. Nodes without devices may take overflow.
Reject an unsatisfied request before mapping. These per-pool snapshots
cannot reserve memory against other processes, pools or cgroup limits.

Python plans the ordered (node, byte length) runs. Both CUDA and Ascend use
`lmcache_native.alloc_numa_ptr_multi(runs, alignment)`. Its buffer owns the
entire anonymous mapping, including the alignment padding. It never registers,
zeroes or otherwise touches the pages. Only the device backend registers them.

The device backend must support registering anonymous host memory. The lazy
allocator uses its existing pin and unpin operations for each range. The
mapping stays owned by the native buffer for the lifetime of the pool and
any outstanding views.

The Linux platform reserves one aligned anonymous range and calls native
`mbind(MPOL_BIND)` on successive subranges before touching pages. Cycle over
nodes in bounded runs so the initial prefix can cover multiple nodes. The
layout sets capacity by node, not the destination of a particular worker's KV.
It does not reserve physical memory in advance.

Keep the existing initial pin, background registration loop, publication
schedule and failure handling. A placement plan does not guarantee successful
registration. Stop and join the worker before releasing the mapped pool's
registrations. Tensor views retain the mapping until their last reference
is dropped.
