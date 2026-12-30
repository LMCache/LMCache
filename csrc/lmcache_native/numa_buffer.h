// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace lmcache::lmcache_native {

// Own the entire mapping, including the padding outside the aligned view.
// Binding sets a policy only. The lazy pin worker controls first touch.
class NumaBuffer {
 public:
  using Runs = std::vector<std::pair<int, size_t>>;

  NumaBuffer(const Runs& runs, size_t alignment);

  unsigned char* data() const;
  size_t size() const;

 private:
  struct Unmap {
    size_t bytes;
    void operator()(unsigned char* base) const noexcept;
  };
  using Mapping = std::unique_ptr<unsigned char, Unmap>;

  Mapping mapping_;
  unsigned char* data_;
  size_t size_;
};

}  // namespace lmcache::lmcache_native
