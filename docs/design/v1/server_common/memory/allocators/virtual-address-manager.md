# Virtual address manager for L1 fragmentation

With a hybrid model and a high eviction watermark, L1 allocations can fail
while enough bytes are free, because fragmentation scatters them over blocks
too small for the object. `AddressManager` needs one contiguous block, so
`allocate()` raises `RuntimeError`. `_VirtualAddressManager` instead scatters
the object over several free blocks.

Set `LMCACHE_FIRST_FIT_VIRTUAL=1` in the server environment to opt in. It needs
Linux, CUDA and the lazy L1 pool (`--l1-use-lazy`, the default), without a NUMA
mapping or `--l1-mlock`. If unset, the lazy allocator is the existing first-fit.

Placement stays first-fit. When no free block holds an object, the object takes
several free blocks, largest first. In this mode the pool is a memfd, so those
blocks are mapped a second time, side by side, into a free slot of a range
reserved after the pool, and that slot is registered with
`current_device_spec.pin_memory`. The allocator's flat
tensor covers the pool and the reservation, so every object keeps
`data_ptr == buffer base + meta.address`, with virtual mappings past the pool.
Transfers split copies at `PIN_CHUNK_SIZE` boundaries of `meta.address`; those
pieces stay inside one mapping's registration. Freeing a virtual mapping
unregisters it before its range is unmapped. Only pool bytes count as used.

Each scattered object pays one registration and one unregistration of its
bytes, under the L1 manager's lock (0.4–0.55 ms per MiB on H200). Only
objects that no free block holds are scattered; the others are placed as
before and pay nothing extra, though they wait while a registration holds
the lock.

`get_l1_memory_desc()` returns `None`, because no single registered range
covers the virtual mappings. Features that register L1 with a transport
therefore refuse to start: P2P (and the `p2p_gdr` adapter, which needs its
transfer channel), `nixl_store`, `nixl_store_dynamic`, `nixl_native`,
`mooncake_store` with L1 registration, and `valkey` with `transport=rdma`.
`raw_block`'s io_uring zero-copy falls back to ordinary I/O.

Test with `python -m pytest -q tests/v1/test_registered_virtual.py`.
