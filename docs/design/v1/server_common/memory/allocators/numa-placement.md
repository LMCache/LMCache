# NUMA placement for lazy DRAM L1

A standalone MP server can outlive its workers. Choose the placement of each
tagged DRAM pool once at creation. Keep one tensor and one address manager so
that transfer code can continue to use a base pointer plus offsets.

* Omitted `numa_sizes_gb` leaves the existing allocation path unchanged.
* `"auto"` starts with equal shares across allowed online memory nodes on
  recognized uniform-affinity A3 systems. It skips per-device PCI discovery
  on those hosts. Otherwise, count visible devices by PCI NUMA node within
  the thread's allowed memory set. For unknown PCI locality, Ascend can use
  an unambiguous CPU affinity from the device topology. Missing or ambiguous
  topology elsewhere requires explicit quotas.
* An object maps decimal node IDs to exact positive GiB quotas, in 64 MiB
  units. Validate the sum and allowed nodes before mapping. This lets a
  deployment account for other host allocations without probing any GPU.

For automatic placement, split 64 MiB chunks by device count (equal weights
for uniform affinity) using largest remainders and stable node-ID ties.
Budget each node's MemFree less 5% of MemTotal (up to 8 GiB).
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

Reuse lazy registration and publish only a successfully registered prefix.
An initial failure aborts pool creation. A background failure stops growth at
the first gap. Stop and join the worker before releasing registrations in
reverse order on the owning device. Tensor views retain the mapping until
their last reference is dropped.
