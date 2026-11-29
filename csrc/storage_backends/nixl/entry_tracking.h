// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <nixl.h>
#include <algorithm>
#include <cstdint>
#include <vector>

namespace lmcache::connector {

// The build probes NIXL PR #1274's API. Older SDKs compile only the aggregate
// path. A new SDK can also return NOT_SUPPORTED for a backend at runtime.
class NixlEntryTracking {
 public:
  NixlEntryTracking(size_t count, bool read) : results_(count, 0) {
#ifdef LMCACHE_NIXL_HAS_XFER_EVENTS
    enabled_ = read;
#else
    (void)read;
#endif
  }

  static bool pending(nixl_status_t status) {
#ifdef LMCACHE_NIXL_HAS_XFER_EVENTS
    return status == NIXL_IN_PROG || status == NIXL_IN_PROG_WITH_ERR;
#else
    return status == NIXL_IN_PROG;
#endif
  }

  void configure(nixl_opt_args_t& options) const {
#ifdef LMCACHE_NIXL_HAS_XFER_EVENTS
    if (enabled_)
      options.trackFlags = NIXL_XFER_TRACK_ERRORS | NIXL_XFER_TRACK_SUCCESSES;
#else
    (void)options;
#endif
  }

  nixl_status_t poll(nixlAgent& agent, nixlXferReqH* handle) {
#ifdef LMCACHE_NIXL_HAS_XFER_EVENTS
    if (enabled_) {
      nixl_xfer_entry_events_t events;
      auto status = agent.getXferStatus(handle, events);
      if (status != NIXL_ERR_NOT_SUPPORTED) {
        for (const auto& event : events) {
          if (event.index < results_.size()) {
            results_[event.index] = event.status == NIXL_SUCCESS;
          }
        }
        return status;
      }
      enabled_ = false;
      // Do not retain intermediate successes from an unsupported backend.
      std::fill(results_.begin(), results_.end(), 0);
    }
#endif
    return agent.getXferStatus(handle);
  }

  std::vector<uint8_t> results(nixl_status_t terminal) const {
#ifdef LMCACHE_NIXL_HAS_XFER_EVENTS
    if (enabled_) return results_;
#endif
    if (terminal == NIXL_SUCCESS)
      return std::vector<uint8_t>(results_.size(), 1);
    return results_;
  }

 private:
  std::vector<uint8_t> results_;
#ifdef LMCACHE_NIXL_HAS_XFER_EVENTS
  bool enabled_ = false;
#endif
};

}  // namespace lmcache::connector
