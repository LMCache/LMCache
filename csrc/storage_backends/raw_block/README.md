# LMCache SPDK I/O Engine

This directory contains the C++ implementation of the SPDK-based I/O engine for LMCache raw block storage. It provides zero-copy DMA read/write operations over NVMe-oF (NVMe over Fabrics) and local PCIe NVMe devices using the [SPDK](https://spdk.io/) and [DPDK](https://dpdk.org/) frameworks.

## Overview

The SPDK I/O engine (`liblmcache_spdk.so`) wraps the `SpdkIoEngineCore` C++ class and exposes a C-compatible ABI for Python FFI via [`spdk_ffi.py`](../../../lmcache/v1/distributed/l2_adapters/raw_block/spdk_ffi.py). It is one of the supported `io_engine` values for `RawBlockCore`:

- `posix` — synchronous `pread`/`pwrite` through the Rust raw block layer
- `io_uring` — direct io_uring path with optional NVMe passthrough
- **`spdk`** — SPDK/DPDK-based NVMe-oF or PCIe NVMe with DMA-safe memory

When `io_engine="spdk"` is set in the config, `RawBlockCore` routes all I/O through SPDK instead of the Rust `RawBlockDevice`.

## Architecture

```text
RawBlockCore (io_engine="spdk")
                |
                v
    SpdkIoEngineFFI (ctypes)
                |
                v
    liblmcache_spdk.so (C++ SpdkIoEngineCore)
                |
                v
    ┌───────────┴───────────┐
    v                       v
    NVMe-oF(TCP / RDMA) PCIe (local NVMe)
        |                       |
        v                       v
    NVMe-oF target      PCIe device (e.g., 0000:01:00.0)
```

### Thread Model

SPDK runs with **two pinned worker threads**:

| Thread | Purpose | Core Affinity |
|--------|---------|---------------|
| `io_worker` | Connects to the NVMe device and processes I/O operations via `rte_ring` | Derived from `spdk_core_mask` |
| `admin_worker` | Processes admin command completions (NVMe-oF only) | Derived from `spdk_core_mask` |

The worker cores are resolved **only** from the DPDK core mask (`spdk_core_mask`).
The mask is parsed as a hex bitmask and each set bit selects a CPU core: when a
single core is set, both workers pin to it; when two or more cores are set, the
I/O worker takes the highest core and the admin worker takes the second-highest.
An empty mask is rejected.

## I/O Engines

### NVMe-oF (TCP)

Connects to a remote NVMe-over-Fabrics target over TCP:

```python
ffi.launch_spdk_workers(
    transport_type="tcp",
    addr="192.168.1.1",
    port="1100",
    nqn="nqn.2016-06.io.spdk:cnode1"
)
```

### Local PCIe NVMe

Connects directly to a local NVMe device:

```python
ffi.launch_spdk_workers(
    transport_type="pcie",
    addr="0000:01:00.0"
)
```

PCIe mode does **not** launch the admin worker thread; device attach is completed
inside the I/O worker's setup handshake, so `launch_spdk_workers` reports attach
failure before any I/O is submitted.

## Zero-Copy Data Path

```text
L1 buffer (hugepage-backed pinned memory)
                  |
                  |  memoryview (no payload memcpy)
                  v
     RawBlockCore._write_buffers()        # batched across keys
                  |
                  |  delegates to the engine through the RawBlockIO interface
                  v
     SpdkBlockIO (SPDK I/O engine interface, a RawBlockIO)
                  |
                  |  pointers collected; registered buffers are
                  |  used zero-copy and headers are written into
                  |  the HeaderBufferPool DMA pool
                  v
     SpdkIoEngineFFI.batch_io_submit (op=IO_WRITE; returns (rc, batch_id))
                  |
                  |  batch submitted to the SPDK io_worker thread
                  v
     SpdkIoEngineFFI.wait_batch (calls core_spdk_wait_batch)
                  |
                  |  overall batch status (0 = success, -1 = failure)
                  v
     NVMe device (via SPDK)
```

The main data path (writes and reads) submits operations as a batch through
the public `batch_io_submit` wrapper (which forwards to `core_spdk_batch_io_submit`).
`core_spdk_batch_io_submit` returns `0` on success and `-1` on failure, with the
assigned `batch_id` written through an out-parameter; `batch_io_submit` surfaces this
as a `(rc, batch_id)` tuple. The batch is then awaited via the public
`wait_batch` wrapper (which forwards to `core_spdk_wait_batch`), returning an
overall status: `0` if every I/O succeeded, `-1` if any I/O failed. A
single-entry path (`spdk_io`, which forwards to `core_spdk_io`) is also exposed
by the FFI, but the engine currently routes all reads, writes, and checkpoint
I/O through the batched path.

### External Memory Registration

For zero-copy writes, the L1 buffer (the hugepage-backed pinned pool, or an
aligned tensor in the bench CLI) must be registered with SPDK:

```python
# In RawBlockCore
core.register_io_buffer_range(ptr, size)

# In RawBlockL2Adapter (MP mode)
core.register_io_buffer_range(
    l1_memory_desc.ptr,
    l1_memory_desc.size,
)
```

SPDK mode is zero-copy: writes DMA against the registered arena, and unregistered
buffers are rejected with a ``RuntimeError`` (there is no temporary DMA copy and
no fallback to ordinary I/O). The caller treats a failed registration as fatal.

## DMA Buffer Pools

SPDK mode uses one persistent pre-allocated DMA buffer pool to avoid per-operation allocations on the hot path:

| Pool | Purpose | Size |
|------|---------|------|
| `HeaderBufferPool` | Metadata header writes (and payloads that fit) | `header_pool_size` buffers (default 256), each `max(round_up(header_bytes, 4096), block_align)` bytes |

Checkpoint payload writes are leased through the engine buffer-lease helper. When a payload is larger than the pooled header size, it is allocated as a single `spdk_dma_zmalloc` buffer on demand and freed after the write, rather than kept in the persistent pool. Checkpoints are infrequent and serialized under the core lock, so allocating on demand avoids wasting hugepage memory while idle.

The `HeaderBufferPool` uses `spdk_dma_zmalloc` for 4 KiB-aligned, DMA-safe memory.

### SPDK Submit Concurrency Factor

Each SPDK submit splits a batch into chunks no larger than the device-reported queue depth divided by the concurrency factor, times the device-reported maximum data transfer size. `LMCACHE_SPDK_IO_CONCURRENCY_FACTOR` sets that divisor (default `2`): raise it to submit smaller, more numerous chunks that spread I/O across more concurrent submissions, or lower it for larger chunks. The value is read once at import time, so set it before starting the server. Non-positive or invalid values are ignored and fall back to the default of `2`.

## Build

### Prerequisites

- SPDK built and installed (default: `/opt/spdk`)
- DPDK built and installed (default: `$SPDK_ROOT/dpdk`)
- CMake >= 3.14
- C++17 compiler (gcc/clang)
- isa-l and isa-l-crypto libraries (inside the SPDK tree; optional — CMake warns and builds without them when absent)

### Quick Build

`SPDK_ROOT` and `DPDK_ROOT` are mandatory. Pass them as positional arguments or
set them in the environment:

```bash
cd csrc/storage_backends/raw_block
./build_spdk.sh /path/to/spdk /path/to/dpdk
# or: SPDK_ROOT=/path/to/spdk DPDK_ROOT=/path/to/dpdk ./build_spdk.sh
```

This builds `liblmcache_spdk.so` and copies it to `lmcache/v1/distributed/l2_adapters/raw_block/`.

### Manual Build

```bash
cd csrc/storage_backends/raw_block
mkdir -p build_spdk && cd build_spdk
cmake .. \
    -DSPDK_ROOT=/path/to/spdk \
    -DDPDK_ROOT=/path/to/dpdk \
    -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### Build Script Options

```bash
# Specify paths as arguments
./build_spdk.sh /home/user/spdk /home/user/dpdk
```

### CMake Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `SPDK_ROOT` | `/opt/spdk` | SPDK installation directory |
| `DPDK_ROOT` | `$SPDK_ROOT/dpdk` | DPDK build directory |
| `CMAKE_INSTALL_PREFIX` | `/usr/local` | Install destination (library installs to `<prefix>/lib`) |
| `CMAKE_BUILD_TYPE` | `Release` | Build type |

## Python Configuration

SPDK mode is enabled via `io_engine="spdk"` in the config:

```python
config = RawBlockCoreConfig(
    device_path="",  # Not required for SPDK (device_path is optional when io_engine="spdk")
    slot_bytes=1048576,
    block_align=4096,
    header_bytes=4096,
    meta_total_bytes=268435456,
    io_engine="spdk",
    # SPDK-specific options
    spdk_transport_type="tcp",      # "pcie", "tcp", or "rdma"
    spdk_target_ip="127.0.0.1",     # IP for TCP, PCIe addr for PCIe
    spdk_target_port="4420",        # Port (ignored for PCIe)
    spdk_target_nqn="nqn.2016-06.io.spdk:cnode1",  # NQN (ignored for PCIe)
    spdk_core_mask="0x3f",          # Hex core mask (e.g., "0x3f"; must be non-empty)
)
```

### Config Keys Reference

`io_engine` and the `spdk_*` keys below are `--l2-adapter` JSON keys. The
adapter forwards them to `RawBlockCoreConfig` and `SpdkBlockIOConfig` as
`transport_type`, `target_ip`, `target_port`, `target_nqn`, and `core_mask`:

| Key | Default | Description |
|-----|---------|-------------|
| `io_engine` | `"posix"` | I/O engine: `"posix"`, `"io_uring"`, or `"spdk"` |
| `spdk_transport_type` | `"tcp"` | `"pcie"` for local NVMe or `"tcp"` (also `"rdma"`) for NVMe-oF |
| `spdk_target_ip` | `"127.0.0.1"` | TCP IP or PCIe address |
| `spdk_target_port` | `"4420"` | NVMe-oF target port (ignored for PCIe) |
| `spdk_target_nqn` | `"nqn.2016-06.io.spdk:cnode1"` | NVMe Qualified Name (ignored for PCIe) |
| `spdk_core_mask` | `""` | DPDK core mask (hex, e.g., `"0x3f"`). Must be non-empty; an empty value raises ``RuntimeError``. |

`spdk_mem_size_mb` (default `4096`) is **not** an adapter key: the adapter
leaves it at the default. Set it on `RawBlockCoreConfig` or `SpdkBlockIOConfig`
when embedding `RawBlockCore` directly; it controls the hugepage reservation
passed to `spdk_env_init`.

## Limitations

- Linux only (SPDK/DPDK requirement).
- Requires NVMe device (local PCIe or remote NVMe-oF target).
- For zero-copy registration the L1 buffer must be DMA-mappable, so SPDK mode requires a hugepage-backed L1 pool. Selecting `io_engine="spdk"` forces `use_hugepages=True` and disables lazy allocation in both the server config builder and the bench CLI, so no separate operator flag is needed.
- SPDK reserves **4096 MB (2048 × 2 MiB hugepages)** from the same OS hugepage pool that backs the L1 buffer (via `spdk_env_init` with `mem_size=4096`). The pool must be sized for the L1 payload **plus** this reservation; the storage manager validates the combined demand at startup and fails fast with a clear error (naming the required `vm.nr_hugepages`) if the free 2 MiB pool is short.
- `spdk_core_mask` controls which CPU cores SPDK pollers run on.
- I/O worker and admin worker thread affinity are derived from ``spdk_core_mask``.
- The SPDK library is loaded from `lmcache/v1/distributed/l2_adapters/raw_block/liblmcache_spdk.so` by default.
- NVMe-oF TCP mode requires network connectivity to the target.
- PCIe mode requires the device to be detached from the kernel driver (e.g., `vfio-pci`).

## Build Dependencies

The CMake build links the following libraries:

- SPDK static libraries (`libspdk_*.a`) with `--whole-archive`
- DPDK static libraries (`librte_*.a`) with `--whole-archive`
- isa-l (`libisal.a`) and isa-l-crypto (`libisal_crypto.a`) — optional; skipped with a CMake warning when absent
- System libraries: `pthread`, `dl`, `rt`, `numa`, `keyutils`, `aio`, `uuid`, `fuse3`, `gcc_s`, `crypto`, `ssl`
- `rdmacm` and `ibverbs` — linked automatically when the RDMA dev packages are found; without them the build still succeeds but the `"rdma"` transport is unavailable

Excluded SPDK libraries:
- `libspdk_ut.a` — Unit test framework
- `libspdk_ut_mock.a` — Unit test mocks
- `libspdk_fuse_dispatcher.a` — FUSE dispatcher (incompatible with FUSE 3)
