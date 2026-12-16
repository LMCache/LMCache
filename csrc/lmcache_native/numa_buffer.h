// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#ifdef __linux__
  #include <linux/mempolicy.h>
  #include <sys/mman.h>
  #include <sys/syscall.h>
  #include <unistd.h>
#endif

namespace lmcache::lmcache_native {

// Own the entire mapping, including the padding outside the aligned view.
// Binding sets a policy only. The lazy pin worker controls first touch.
class NumaBuffer {
 public:
  using Runs = std::vector<std::pair<int, size_t>>;

  NumaBuffer(const Runs& runs, size_t alignment) {
#ifdef __linux__
    if (runs.empty() || !alignment || (alignment & (alignment - 1))) {
      throw std::invalid_argument("Expected runs and power-of-two alignment");
    }
    const size_t page = getpagesize();
    const size_t pad = alignment > page ? alignment - page : 0;
    constexpr size_t max_size = std::numeric_limits<ptrdiff_t>::max();
    for (const auto& [node, length] : runs) {
      // Linux accepts at most one page of nodemask bits.
      if (node < 0 || static_cast<size_t>(node) >= page * 8 || !length ||
          length % page) {
        throw std::invalid_argument("Invalid NUMA node or run size");
      }
      if (length > max_size - pad - size_) {
        throw std::overflow_error("NUMA mapping too large");
      }
      size_ += length;
    }

    const size_t bytes = size_ + pad;
    void* base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) {
      throw std::system_error(errno, std::generic_category(), "NUMA mmap");
    }
    mapping_ = Mapping(static_cast<unsigned char*>(base), Unmap{bytes});
    const auto offset = -reinterpret_cast<uintptr_t>(base) & (alignment - 1);
    data_ = mapping_.get() + offset;

    constexpr size_t bits = 8 * sizeof(unsigned long);
    auto* ptr = data_;
    for (const auto& [node, length] : runs) {
      std::vector<unsigned long> mask(node / bits + 1);
      mask[node / bits] = 1UL << (node % bits);
      if (syscall(SYS_mbind, ptr, length, MPOL_BIND, mask.data(),
                  mask.size() * bits, 0UL) != 0) {
        const int error = errno;
        throw std::system_error(error, std::generic_category(),
                                "mbind node " + std::to_string(node));
      }
      ptr += length;
    }
#else
    throw std::runtime_error("NUMA placement requires Linux");
#endif
  }

  unsigned char* data() const { return data_; }
  size_t size() const { return size_; }

 private:
  struct Unmap {
    size_t bytes;
    void operator()(unsigned char* base) const noexcept {
#ifdef __linux__
      munmap(base, bytes);
#endif
    }
  };
  using Mapping = std::unique_ptr<unsigned char, Unmap>;
  Mapping mapping_{nullptr, Unmap{0}};
  unsigned char* data_ = nullptr;
  size_t size_ = 0;
};

}  // namespace lmcache::lmcache_native
