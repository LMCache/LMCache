# CPU-preferred managed DRAM

Large registered host pools consume GPU page tables on every GPU that maps
them. A CPU-backed CUDA managed allocation gives the driver the opportunity
to use a single GPU mapping for each aligned 2 MiB span. CUDA determines
the actual page sizes and can migrate pages under pressure.

## Interface and ownership

* `MixedMemoryAllocator(size, use_uvm=True)` selects a managed DRAM arena.
  The default remains pinned memory. The request is incompatible with
  explicit HugeTLB pages, shared memory and explicit NUMA mappings.
* `lmcache server --eviction-policy LRU --l1-size-gb 16 --l1-use-uvm` selects eager DRAM in the MP
  server. A tagged DRAM L1 can set `"use_uvm": true`. A configuration
  requiring a different backing store fails at startup. The normal server
  output and success behavior are unchanged.
* The device backend provides an owned host tensor and release operation.
  Unsupported devices fail before allocating the pool. CUDA requires
  concurrent managed access on every visible GPU. Limit visible devices
  to the GPUs that use the cache.
* CUDA owns the original allocation. Align the view to 2 MiB and round the
  advised span up to cover the last partial page. Prefer and prefetch to
  the CPU before setting GPU access advice. Publish only the requested
  capacity. The pool is one continuous region with no host registration
  boundaries. On setup failure or close, release the original pointer.
* The CPU tensor can report `is_pinned() == False`. Its addresses are valid
  for the MP CUDA transfer path. Callers must finish outstanding work
  before closing the pool. The arena cannot promise fixed-buffer
  registration or file-backed sharing. Do not register managed tensor pages
  returned by the Python paged allocator as fixed I/O buffers.
* The native CacheBlend retrieve plan requires a lazy host pool. As with
  other eager pools, that plan is unavailable and the client recomputes.

## Asynchronous staging

A managed arena is addressable from the GPU even when PyTorch reports the
host tensor as unpinned. The allocating process marks its tensor objects
with `MemoryObj.is_managed`. Both the single-copy helper and native
`StagingCopy` carry this bit to the CUDA platform. For managed objects,
`lmcache_memcpy_async` requests device access on both sides of the copy on
the current stream. A host copy hint can otherwise block the calling thread
and stage data through the CPU. This leaves ordinary pinned transfers,
registration splits and direct planner eligibility unchanged. Rebuild
the CUDA extension alongside the Python package.

With CUDA 12.8 or later and batch-copy support, a stream-ordered batch
requests overlap with compute, even for a single staging copy. Older
runtimes use the GPU mapping with a device-to-device copy. This fallback
can compete for compute resources. The direct planner supplies the host
location hint for the DRAM operand to avoid unnecessary location discovery.
