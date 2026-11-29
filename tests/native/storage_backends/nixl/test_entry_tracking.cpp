// SPDX-License-Identifier: Apache-2.0
#include "entry_tracking.h"
#include <cassert>

int main() {
  using lmcache::connector::NixlEntryTracking;
  NixlEntryTracking entries(3, true);
  nixl_opt_args_t options;
  entries.configure(options);
#ifdef LMCACHE_NIXL_HAS_XFER_EVENTS
  assert(options.trackFlags ==
         (NIXL_XFER_TRACK_ERRORS | NIXL_XFER_TRACK_SUCCESSES));
  nixlAgent agent;
  nixlXferReqH handle;
  // Error arrives before healthy neighbors finish. Never release on -13.
  agent.events = {{1, NIXL_ERR_BACKEND}};
  agent.status = NIXL_IN_PROG_WITH_ERR;
  assert(NixlEntryTracking::pending(entries.poll(agent, &handle)));
  agent.events = {{0, NIXL_SUCCESS}, {2, NIXL_SUCCESS}};
  agent.status = NIXL_ERR_BACKEND;
  assert(!NixlEntryTracking::pending(entries.poll(agent, &handle)));
  assert(entries.results(NIXL_ERR_BACKEND) == std::vector<uint8_t>({1, 0, 1}));
  // Unknown descriptors stay false even when some events are successful.
  NixlEntryTracking incomplete(3, true);
  agent.events = {{0, NIXL_SUCCESS}};
  incomplete.poll(agent, &handle);
  assert(incomplete.results(NIXL_ERR_BACKEND) ==
         std::vector<uint8_t>({1, 0, 0}));
  // A backend may decline tracking even though the SDK supports it.
  NixlEntryTracking unsupported(3, true);
  agent.status = NIXL_ERR_NOT_SUPPORTED;
  agent.scalar_status = NIXL_IN_PROG;
  assert(NixlEntryTracking::pending(unsupported.poll(agent, &handle)));
  agent.scalar_status = NIXL_ERR_BACKEND;
  assert(unsupported.poll(agent, &handle) == NIXL_ERR_BACKEND);
  assert(unsupported.results(NIXL_ERR_BACKEND) ==
         std::vector<uint8_t>({0, 0, 0}));
#else
  nixlAgent agent;
  nixlXferReqH handle;
  agent.scalar_status = NIXL_IN_PROG;
  assert(NixlEntryTracking::pending(entries.poll(agent, &handle)));
#endif
#ifdef LMCACHE_NIXL_HAS_XFER_EVENTS
  assert(entries.results(NIXL_SUCCESS) == std::vector<uint8_t>({1, 0, 1}));
  assert(incomplete.results(NIXL_SUCCESS) == std::vector<uint8_t>({1, 0, 0}));
  assert(unsupported.results(NIXL_SUCCESS) == std::vector<uint8_t>({1, 1, 1}));
#else
  assert(entries.results(NIXL_SUCCESS) == std::vector<uint8_t>({1, 1, 1}));
#endif
}
