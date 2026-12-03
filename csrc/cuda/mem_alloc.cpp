// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <cassert>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <linux/mman.h>
#include <unistd.h>
#include <errno.h>
#include <fcntl.h>
#include <cstring>            // for strerror
#include <linux/mempolicy.h>  // for MPOL_BIND, MPOL_MF_MOVE, MPOL_MF_STRICT
#include "mem_alloc.h"

static constexpr size_t HUGEPAGE_SIZE = 2UL * 1024 * 1024;  // MAP_HUGE_2MB

static inline size_t _align_hugepage(size_t size) {
  return (size + HUGEPAGE_SIZE - 1) & ~(HUGEPAGE_SIZE - 1);
}

// NVIDIA r580+ kernel drivers build one flat 16-byte-per-4KiB-page
// bookkeeping table per host registration via kvzalloc(), which Linux caps
// at INT_MAX bytes.  A single cudaHostRegister (or cudaHostAlloc) covering
// 2^27 pages or more (above 512 GiB - 4 KiB) therefore fails with
// cudaErrorMemoryAllocation ("NVRM: failed to allocate page table").  The cap
// is per call, not cumulative, so such ranges are registered in chunks.
// https://github.com/NVIDIA/open-gpu-kernel-modules/pull/1234
static constexpr size_t PIN_PAGE = 4096;
static constexpr size_t PIN_MAX_PAGES = INT_MAX / 16;
static constexpr size_t PIN_CHUNK_MAX = 1ULL << 36;  // 64 GiB per call

// Length of each registration of a `size`-byte range.  A range the driver
// accepts in one call keeps a single registration: the runtime rejects a
// host<->device copy that spans two, so boundaries are added only when the
// alternative is not registering at all.
static size_t _registration_span(size_t size) {
  const size_t pages = size / PIN_PAGE + (size % PIN_PAGE != 0);
  return pages > PIN_MAX_PAGES ? PIN_CHUNK_MAX : size;
}

size_t pinned_registration_span(size_t size) {
  // Hugepage pools are rounded up before they are registered.  Answering for
  // the rounded size can only report boundaries a pool does not have.
  return _registration_span(_align_hugepage(size)) == PIN_CHUNK_MAX
             ? PIN_CHUNK_MAX
             : size;
}

// A failed CUDA runtime call latches a per-thread sticky error that the
// next error-checked CUDA call (typically an unrelated kernel launch)
// would report as its own.  Consume it before throwing.
static void _clear_cuda_error() { (void)cudaGetLastError(); }

struct ReleaseResult {
  cudaError_t unregister_error = cudaSuccess;
  int munmap_errno = 0;
  size_t still_registered = 0;  // chunks left registered and mapped
};

// Give back a `size`-byte mapping whose first `registered` bytes are
// registered: unregister chunk by chunk, newest first, and unmap what was
// released.  A chunk whose unregister fails stays mapped, because the driver
// may still hold its pages and unmapping would leave that registration over
// addresses the process can map again.  Every chunk is attempted.
static ReleaseResult _release_mapping(void* ptr, size_t size,
                                      size_t registered) {
  ReleaseResult result;
  char* base = static_cast<char*>(ptr);
  const size_t span = _registration_span(size);
  auto unmap = [&](size_t off, size_t n) {
    if (n > 0 && munmap(base + off, n) != 0 && result.munmap_errno == 0) {
      result.munmap_errno = errno;
    }
  };
  unmap(registered, size - registered);
  for (size_t end = registered; end > 0;) {
    const size_t off = ((end - 1) / span) * span;
    cudaError_t st = cudaHostUnregister(base + off);
    if (st == cudaSuccess) {
      unmap(off, end - off);
    } else {
      _clear_cuda_error();
      if (result.unregister_error == cudaSuccess) {
        result.unregister_error = st;
      }
      ++result.still_registered;
    }
    end = off;
  }
  return result;
}

static void _throw_on_release_failure(const ReleaseResult& result) {
  if (result.munmap_errno != 0) {
    throw std::runtime_error(std::string("munmap failed: ") +
                             strerror(result.munmap_errno));
  }
  if (result.unregister_error != cudaSuccess) {
    throw std::runtime_error(std::string("cudaHostUnregister failed: ") +
                             cudaGetErrorString(result.unregister_error) +
                             "; " + std::to_string(result.still_registered) +
                             " registered range(s) left mapped");
  }
}

// Register the mapping [ptr, ptr+size).  On failure the mapping is released
// (see _release_mapping) and the registration error is thrown.
static void _register_or_release(void* ptr, size_t size, unsigned int flags) {
  char* base = static_cast<char*>(ptr);
  const size_t span = _registration_span(size);
  for (size_t off = 0; off < size;) {
    const size_t n = std::min(span, size - off);
    cudaError_t st = cudaHostRegister(base + off, n, flags);
    if (st != cudaSuccess) {
      _clear_cuda_error();
      const ReleaseResult rollback = _release_mapping(ptr, size, off);
      std::string message =
          std::string("cudaHostRegister failed: ") + cudaGetErrorString(st);
      if (rollback.still_registered > 0) {
        message += "; rollback left " +
                   std::to_string(rollback.still_registered) +
                   " registered range(s) mapped";
      }
      throw std::runtime_error(message);
    }
    off += n;
  }
}

// mmap-backed allocations made by alloc_pinned_ptr past the driver cap.
// free_pinned_ptr only receives the pointer, so remember which pointers
// must be unregistered+munmap'ed instead of cudaFreeHost'ed.
static std::mutex g_mmap_pinned_mu;
static std::unordered_map<uintptr_t, size_t> g_mmap_pinned;

static void* _mmap_anon(size_t size, bool hugepages) {
  int flags = MAP_PRIVATE | MAP_ANONYMOUS;
  if (hugepages) {
    flags |= MAP_HUGETLB | MAP_HUGE_2MB;
  }
  void* ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, flags, -1, 0);
  if (ptr == MAP_FAILED) {
    throw std::runtime_error(std::string("mmap failed: ") + strerror(errno));
  }
  return ptr;
}

uintptr_t alloc_pinned_ptr(size_t size, unsigned int flags) {
  constexpr unsigned int registerable_flags =
      cudaHostAllocPortable | cudaHostAllocMapped;
  // WriteCombined has no cudaHostRegister equivalent. Preserve CUDA's
  // semantics (including validation of unknown flags) on that path.
  if (_registration_span(size) == size || (flags & ~registerable_flags) != 0) {
    void* ptr = nullptr;
    cudaError_t err = cudaHostAlloc(&ptr, size, flags);
    if (err != cudaSuccess) {
      _clear_cuda_error();
      throw std::runtime_error("cudaHostAlloc failed: " + std::to_string(err));
    }
    return reinterpret_cast<uintptr_t>(ptr);
  }

  // One cudaHostAlloc would hit the driver's per-registration page-table
  // cap.  mmap the range and register it in chunks instead.
  unsigned int register_flags = 0;
  if (flags & cudaHostAllocPortable) register_flags |= cudaHostRegisterPortable;
  if (flags & cudaHostAllocMapped) register_flags |= cudaHostRegisterMapped;
  void* ptr = _mmap_anon(size, false);
  // Record ownership before pinning so a map allocation failure cannot leak
  // registered memory. The pointer is not published to the caller yet.
  try {
    std::lock_guard<std::mutex> lk(g_mmap_pinned_mu);
    g_mmap_pinned.emplace(reinterpret_cast<uintptr_t>(ptr), size);
  } catch (...) {
    munmap(ptr, size);
    throw;
  }
  try {
    _register_or_release(ptr, size, register_flags);
  } catch (...) {
    std::lock_guard<std::mutex> lk(g_mmap_pinned_mu);
    g_mmap_pinned.erase(reinterpret_cast<uintptr_t>(ptr));
    throw;
  }
  return reinterpret_cast<uintptr_t>(ptr);
}

void free_pinned_ptr(uintptr_t ptr) {
  size_t mmap_size = 0;
  {
    std::lock_guard<std::mutex> lk(g_mmap_pinned_mu);
    auto it = g_mmap_pinned.find(ptr);
    if (it != g_mmap_pinned.end()) {
      mmap_size = it->second;
      g_mmap_pinned.erase(it);
    }
  }
  if (mmap_size > 0) {
    // mmap-backed allocation: unregister chunks, then unmap.
    _throw_on_release_failure(
        _release_mapping(reinterpret_cast<void*>(ptr), mmap_size, mmap_size));
    return;
  }
  cudaError_t err = cudaFreeHost(reinterpret_cast<void*>(ptr));
  if (err != cudaSuccess) {
    _clear_cuda_error();
    throw std::runtime_error("cudaFreeHost failed: " + std::to_string(err));
  }
}

uintptr_t alloc_hugepage_pinned_ptr(size_t size, unsigned int flags) {
  size = _align_hugepage(size);
  void* ptr = _mmap_anon(size, true);
  _register_or_release(ptr, size, flags);
  return reinterpret_cast<uintptr_t>(ptr);
}

void free_hugepage_pinned_ptr(uintptr_t ptr, size_t size) {
  size = _align_hugepage(size);
  // Unpin first, then unmap.
  _throw_on_release_failure(
      _release_mapping(reinterpret_cast<void*>(ptr), size, size));
}

void batched_memcpy(const std::vector<uintptr_t>& src_ptrs,
                    const std::vector<uintptr_t>& dst_ptrs,
                    const std::vector<size_t>& sizes) {
  if (src_ptrs.size() != dst_ptrs.size() || src_ptrs.size() != sizes.size()) {
    throw std::invalid_argument(
        "batched_memcpy expects equally sized src_ptrs, dst_ptrs, and sizes");
  }

  for (size_t i = 0; i < src_ptrs.size(); ++i) {
    if (sizes[i] == 0) {
      continue;
    }
    std::memmove(reinterpret_cast<void*>(dst_ptrs[i]),
                 reinterpret_cast<const void*>(src_ptrs[i]), sizes[i]);
  }
}

static void first_touch(void* p, size_t size, bool hugepages) {
  const size_t ps =
      hugepages ? HUGEPAGE_SIZE : static_cast<size_t>(sysconf(_SC_PAGESIZE));
  for (size_t off = 0; off < size; off += ps) {
    volatile char* c = static_cast<volatile char*>(p) + off;
    *c = 0;
  }
}

static inline int mbind_sys(void* addr, unsigned long len, int mode,
                            const unsigned long* nodemask,
                            unsigned long maxnode, unsigned int flags) {
  long rc = syscall(SYS_mbind, addr, len, mode, nodemask, maxnode, flags);
  return (rc == -1) ? -errno : 0;
}

static uintptr_t _alloc_numa_impl(size_t size, int node, bool hugepages) {
  if (hugepages) {
    assert(size % HUGEPAGE_SIZE == 0);
  }

  void* ptr = _mmap_anon(size, hugepages);

  // Maximum of 64 numa nodes
  unsigned long mask = 1UL << node;
  long maxnode = 8 * sizeof(mask);
  if (mbind_sys(ptr, size, MPOL_BIND, &mask, maxnode,
                MPOL_MF_MOVE | MPOL_MF_STRICT) != 0) {
    int err = errno;
    munmap(ptr, size);
    throw std::runtime_error(std::string("mbind failed: ") + strerror(err));
  }

  first_touch(ptr, size, hugepages);

  return reinterpret_cast<uintptr_t>(ptr);
}

uintptr_t alloc_numa_ptr(size_t size, int node) {
  return _alloc_numa_impl(size, node, false);
}

void free_numa_ptr(uintptr_t ptr, size_t size) {
  void* p = reinterpret_cast<void*>(ptr);
  if (munmap(p, size) != 0) {
    throw std::runtime_error(std::string("munmap failed: ") + strerror(errno));
  }
}

static uintptr_t _alloc_pinned_numa_impl(size_t size, int node,
                                         bool hugepages) {
  void* ptr = reinterpret_cast<void*>(_alloc_numa_impl(size, node, hugepages));
  _register_or_release(ptr, size, 0);
  return reinterpret_cast<uintptr_t>(ptr);
}

uintptr_t alloc_pinned_numa_ptr(size_t size, int node) {
  return _alloc_pinned_numa_impl(size, node, false);
}

uintptr_t alloc_hugepage_pinned_numa_ptr(size_t size, int node) {
  size = _align_hugepage(size);
  return _alloc_pinned_numa_impl(size, node, true);
}

void free_pinned_numa_ptr(uintptr_t ptr, size_t size) {
  // Unpin first, then unmap.
  _throw_on_release_failure(
      _release_mapping(reinterpret_cast<void*>(ptr), size, size));
}

void free_hugepage_pinned_numa_ptr(uintptr_t ptr, size_t size) {
  size = _align_hugepage(size);
  free_pinned_numa_ptr(ptr, size);
}

uintptr_t alloc_shm_pinned_ptr(size_t size, const std::string& shm_name) {
  int fd = shm_open(shm_name.c_str(), O_CREAT | O_RDWR, 0600);
  if (fd < 0)
    throw std::runtime_error(std::string("shm_open failed: ") +
                             strerror(errno));

  if (ftruncate(fd, size) != 0) {
    int err = errno;
    close(fd);
    shm_unlink(shm_name.c_str());
    throw std::runtime_error(std::string("ftruncate failed: ") + strerror(err));
  }

  void* ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (ptr == MAP_FAILED) {
    shm_unlink(shm_name.c_str());
    throw std::runtime_error(std::string("mmap failed: ") + strerror(errno));
  }

  first_touch(ptr, size, false);

  try {
    _register_or_release(ptr, size, 0);
  } catch (...) {
    shm_unlink(shm_name.c_str());
    throw;
  }

  return reinterpret_cast<uintptr_t>(ptr);
}

void free_shm_pinned_ptr(uintptr_t ptr, size_t size,
                         const std::string& shm_name) {
  const ReleaseResult result =
      _release_mapping(reinterpret_cast<void*>(ptr), size, size);
  shm_unlink(shm_name.c_str());
  _throw_on_release_failure(result);
}
