// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <utility>

enum nixl_status_t {
  NIXL_SUCCESS = 0,
  NIXL_IN_PROG = 1,
  NIXL_ERR_BACKEND = -1,
  NIXL_ERR_NOT_SUPPORTED = -2,
#ifndef TEST_LEGACY_NIXL
  NIXL_IN_PROG_WITH_ERR = -13
#endif
};
struct nixlXferReqH {};
#ifndef TEST_LEGACY_NIXL
  #define NIXL_BIT(n) (1u << (n))
constexpr uint32_t NIXL_XFER_TRACK_ERRORS = NIXL_BIT(0);
constexpr uint32_t NIXL_XFER_TRACK_SUCCESSES = NIXL_BIT(1);
struct nixl_xfer_entry_event_t {
  size_t index;
  nixl_status_t status;
};
using nixl_xfer_entry_events_t = std::deque<nixl_xfer_entry_event_t>;
#endif
struct nixl_opt_args_t {
#ifndef TEST_LEGACY_NIXL
  uint32_t trackFlags = 0;
#endif
};
class nixlAgent {
 public:
  nixl_status_t scalar_status = NIXL_SUCCESS;
  nixl_status_t getXferStatus(nixlXferReqH*) { return scalar_status; }
#ifndef TEST_LEGACY_NIXL
  nixl_xfer_entry_events_t events;
  nixl_status_t status = NIXL_IN_PROG;
  nixl_status_t getXferStatus(nixlXferReqH*, nixl_xfer_entry_events_t& out) {
    out.swap(events);
    return status;
  }
#endif
};
