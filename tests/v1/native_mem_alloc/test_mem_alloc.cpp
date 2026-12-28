// SPDX-License-Identifier: Apache-2.0
// Link the production allocator against a fake CUDA runtime. Large mmap calls
// reserve virtual addresses only; no CUDA driver or large physical RAM is used.
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdlib>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "mem_alloc.h"

constexpr size_t MiB = 1ULL << 20;
constexpr size_t GiB = 1ULL << 30;
struct Registration {
  uintptr_t ptr;
  size_t size;
  unsigned int flags;
};
std::vector<Registration> registrations;
std::vector<uintptr_t> unregistrations;
std::map<uintptr_t, size_t> mappings;
std::map<uintptr_t, size_t> pinned;
int fail_register = -1;
int fail_unregister = -1;
cudaError_t pending_error = cudaSuccess;
size_t alloc_size = 0;
unsigned int alloc_flags = 0;
int free_calls = 0;

extern "C" void* __real_mmap(void*, size_t, int, int, int, off_t);
extern "C" int __real_munmap(void*, size_t);

extern "C" void* __wrap_mmap(void* addr, size_t size, int prot, int flags,
                             int fd, off_t offset) {
  // Exercise the hugepage API without requiring a configured hugepage pool.
  flags &= ~MAP_HUGETLB;
  void* ptr = __real_mmap(addr, size, prot, flags | MAP_NORESERVE, fd, offset);
  assert(ptr != MAP_FAILED);
  mappings.emplace(reinterpret_cast<uintptr_t>(ptr), size);
  return ptr;
}

// A range may be unmapped in pieces, but never while the driver still holds a
// registration inside it: that would leave the registration pointing at
// addresses the process can map again.
extern "C" int __wrap_munmap(void* ptr, size_t size) {
  const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
  auto mapping = mappings.upper_bound(start);
  assert(mapping != mappings.begin());
  --mapping;
  const uintptr_t map_start = mapping->first;
  const uintptr_t map_end = map_start + mapping->second;
  assert(size > 0 && start + size <= map_end);
  for (const auto& [reg_start, reg_size] : pinned)
    assert(reg_start + reg_size <= start || start + size <= reg_start);
  mappings.erase(mapping);
  if (map_start < start) mappings.emplace(map_start, start - map_start);
  if (start + size < map_end)
    mappings.emplace(start + size, map_end - start - size);
  return __real_munmap(ptr, size);
}

extern "C" long __wrap_syscall(long number, ...) {
  // NUMA placement is outside this test's contract and may be denied in CI.
  assert(number == SYS_mbind);
  return 0;
}

// The driver limit this allocator works around: one 16-byte entry per 4 KiB
// page of a registration, in a table that may not exceed INT_MAX bytes.
bool exceeds_driver_limit(size_t size) {
  return (size / 4096 + (size % 4096 != 0)) * 16 > size_t(INT_MAX);
}

cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned int flags) {
  alloc_size = size;
  alloc_flags = flags;
  if (exceeds_driver_limit(size))
    return pending_error = cudaErrorMemoryAllocation;
  *ptr = std::malloc(1);
  assert(*ptr != nullptr);
  return cudaSuccess;
}

cudaError_t cudaFreeHost(void* ptr) {
  ++free_calls;
  std::free(ptr);
  return cudaSuccess;
}

cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
  assert(pending_error == cudaSuccess);
  registrations.push_back({reinterpret_cast<uintptr_t>(ptr), size, flags});
  if (static_cast<int>(registrations.size()) - 1 == fail_register ||
      exceeds_driver_limit(size))
    return pending_error = cudaErrorMemoryAllocation;
  assert(size > 0);
  assert(reinterpret_cast<uintptr_t>(ptr) % 4096 == 0);
  assert(pinned.emplace(reinterpret_cast<uintptr_t>(ptr), size).second);
  return cudaSuccess;
}

// An injected failure leaves the range registered, as a real one may.
cudaError_t cudaHostUnregister(void* ptr) {
  unregistrations.push_back(reinterpret_cast<uintptr_t>(ptr));
  assert(pinned.count(reinterpret_cast<uintptr_t>(ptr)) == 1);
  if (static_cast<int>(unregistrations.size()) - 1 == fail_unregister)
    return pending_error = cudaErrorMemoryAllocation;
  pinned.erase(reinterpret_cast<uintptr_t>(ptr));
  return cudaSuccess;
}

cudaError_t cudaGetLastError() {
  cudaError_t result = pending_error;
  pending_error = cudaSuccess;
  return result;
}

const char* cudaGetErrorString(cudaError_t) { return "injected CUDA failure"; }

void reset() {
  assert(mappings.empty());
  assert(pinned.empty());
  assert(pending_error == cudaSuccess);
  registrations.clear();
  unregistrations.clear();
  fail_register = fail_unregister = -1;
  alloc_size = 0;
  free_calls = 0;
}

template <typename F>
void expect_failure(F action, const std::string& message) {
  bool caught = false;
  try {
    action();
  } catch (const std::runtime_error& error) {
    caught = true;
    assert(std::string(error.what()).find(message) != std::string::npos);
  }
  assert(caught);
  assert(pending_error == cudaSuccess);
}

void check_reverse_cleanup(size_t count) {
  assert(unregistrations.size() == count);
  for (size_t i = 0; i < count; ++i)
    assert(unregistrations[i] == registrations[count - i - 1].ptr);
}

// The registrations tile [base, base + size) and each fits the driver limit.
// Callers may rely on pinned_registration_span(): a transfer that stays
// between two multiples of it never leaves one registration.
void check_registered_pool(uintptr_t base, size_t size, unsigned int flags) {
  const size_t span = pinned_registration_span(size);
  assert(span > 0);
  size_t covered = 0;
  for (const auto& registration : registrations) {
    assert(registration.ptr == base + covered);
    assert(registration.flags == flags);
    assert(covered % span == 0);
    covered += registration.size;
  }
  assert(covered == size);
  assert(pinned.size() == registrations.size());
}

// The one range whose unregister was made to fail must stay mapped and is the
// only thing left behind. Release it so the next case starts clean.
void expect_only_stale_range(uintptr_t ptr) {
  assert(pinned.size() == 1 && pinned.count(ptr) == 1);
  const size_t size = pinned.at(ptr);
  assert(mappings.size() == 1 && mappings.at(ptr) == size);
  pinned.clear();
  assert(__wrap_munmap(reinterpret_cast<void*>(ptr), size) == 0);
}

int main() {
  const size_t limit = 512 * GiB - 4096;  // largest single registration
  // Up to the limit, including zero and all allocation flags, keep CUDA's API.
  for (size_t size : {size_t(0), size_t(4096), limit}) {
    for (unsigned int flags : {0u, 1u, 2u, 3u, 4u, 7u}) {
      reset();
      auto ptr = alloc_pinned_ptr(size, flags);
      assert(alloc_size == size && alloc_flags == flags);
      assert(registrations.empty());
      free_pinned_ptr(ptr);
      assert(free_calls == 1);
    }
  }
  // Past the limit by one byte, exact chunks, and a tail that is not
  // page-sized: the pool is registered in pieces the driver accepts.
  for (size_t size :
       {limit + 1, 512 * GiB - 1, 512 * GiB, 520 * GiB, 512 * GiB + 17}) {
    for (unsigned int flags : {0u, 1u, 2u, 3u}) {
      reset();
      auto ptr = alloc_pinned_ptr(size, flags);
      assert(alloc_size == 0);
      assert(registrations.size() > 1);
      check_registered_pool(ptr, size, flags);
      free_pinned_ptr(ptr);
      assert(free_calls == 0);
      check_reverse_cleanup(registrations.size());
    }
  }
  // Do not silently discard WriteCombined or unknown flags past the limit.
  for (unsigned int flags : {4u, 7u, 8u}) {
    reset();
    expect_failure([&] { alloc_pinned_ptr(512 * GiB, flags); },
                   "cudaHostAlloc");
    assert(alloc_flags == flags && registrations.empty());
  }
  // Fail each of nine registrations, then verify rollback and retry.
  for (int failure = 0; failure < 9; ++failure) {
    reset();
    fail_register = failure;
    expect_failure([] { alloc_pinned_ptr(520 * GiB, 0); }, "cudaHostRegister");
    check_reverse_cleanup(failure);
    reset();
    auto ptr = alloc_pinned_ptr(520 * GiB, 0);
    free_pinned_ptr(ptr);
  }
  // An unregister error must not prevent cleanup of the other chunks, and the
  // range that may still be registered stays mapped.
  reset();
  auto ptr = alloc_pinned_ptr(520 * GiB, 0);
  fail_unregister = 0;
  expect_failure([&] { free_pinned_ptr(ptr); }, "cudaHostUnregister");
  check_reverse_cleanup(9);
  expect_only_stale_range(unregistrations[0]);
  // The same holds when rolling back a failed registration.
  reset();
  fail_register = 3;
  fail_unregister = 0;
  expect_failure([] { alloc_pinned_ptr(520 * GiB, 0); }, "cudaHostRegister");
  check_reverse_cleanup(3);
  expect_only_stale_range(unregistrations[0]);

  // A pool the driver accepts whole keeps its single registration, however
  // large, so it has no internal boundary for a transfer to cross.
  for (size_t size : {size_t(4096), 100 * GiB, 512 * GiB - 2 * MiB}) {
    reset();
    auto pool = alloc_hugepage_pinned_ptr(size, 3);
    const size_t mapped = mappings.at(pool);
    assert(registrations.size() == 1 && registrations[0].size == mapped);
    assert(pinned_registration_span(mapped) == mapped);
    check_registered_pool(pool, mapped, 3);
    free_hugepage_pinned_ptr(pool, size);
    check_reverse_cleanup(1);
  }
  // Past the limit, the mmap-backed pools are registered in pieces as well.
  // (The NUMA and shm variants touch every page, so they stay small below.)
  for (int failure : {-1, 5}) {
    reset();
    fail_register = failure;
    if (failure >= 0) {
      expect_failure([] { alloc_hugepage_pinned_ptr(520 * GiB, 0); },
                     "cudaHostRegister");
      check_reverse_cleanup(failure);
      continue;
    }
    auto pool = alloc_hugepage_pinned_ptr(520 * GiB, 0);
    assert(registrations.size() > 1);
    check_registered_pool(pool, 520 * GiB, 0);
    free_hugepage_pinned_ptr(pool, 520 * GiB);
    check_reverse_cleanup(registrations.size());
  }
  reset();
  auto pool = alloc_hugepage_pinned_ptr(520 * GiB, 0);
  fail_unregister = 2;
  expect_failure([&] { free_hugepage_pinned_ptr(pool, 520 * GiB); },
                 "cudaHostUnregister");
  expect_only_stale_range(unregistrations[2]);

  // Small NUMA, hugepage and shm pools use matching register/unregister paths.
  for (bool fail : {false, true}) {
    for (int kind = 0; kind < 4; ++kind) {
      reset();
      fail_register = fail ? 0 : -1;
      const std::string name = "/lmcache-pin-test-" + std::to_string(getpid());
      auto allocate = [&]() {
        switch (kind) {
          case 0:
            return alloc_pinned_numa_ptr(4096, 0);
          case 1:
            return alloc_hugepage_pinned_ptr(4096, 3);
          case 2:
            return alloc_hugepage_pinned_numa_ptr(4096, 0);
          default:
            return alloc_shm_pinned_ptr(4096, name);
        }
      };
      if (fail) {
        expect_failure(allocate, "cudaHostRegister");
      } else {
        auto small = allocate();
        assert(registrations.size() == 1);
        switch (kind) {
          case 0:
            free_pinned_numa_ptr(small, 4096);
            break;
          case 1:
            free_hugepage_pinned_ptr(small, 4096);
            break;
          case 2:
            free_hugepage_pinned_numa_ptr(small, 4096);
            break;
          default:
            free_shm_pinned_ptr(small, 4096, name);
            break;
        }
        check_reverse_cleanup(1);
      }
    }
  }
  reset();
  std::cout
      << "Host allocator limit, flags, rollback and cleanup checks passed\n";
}
