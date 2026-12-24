// SPDX-License-Identifier: Apache-2.0
#include "csrc/storage_backends/connector_base.h"
#include <poll.h>
#include <cassert>
#include <future>

using namespace lmcache::connector;

class Probe : public ConnectorBase<int> {
 public:
  Probe() : ConnectorBase(2) { start_workers(); }
  ~Probe() override { close(); }
  std::promise<void> release;
  std::promise<void> entered;
  std::atomic<int> arrivals{0};

  int create_connection() override { return 0; }
  void do_single_get(int&, const std::string&, void*, size_t, size_t) override {}
  void do_single_set(int&, const std::string&, const void*, size_t,
                     size_t) override {}
  bool do_single_exists(int&, const std::string& key) override {
    if (key == "slow") {
      entered.set_value();
      release.get_future().wait();
      throw std::runtime_error("late");
    }
    if (key == "fast") {
      entered.get_future().wait();
      throw std::runtime_error("first");
    }
    // Force both workers to finish the previous batch before returning.
    ++arrivals;
    while (arrivals.load() < 2) std::this_thread::yield();
    return key == "hit";
  }

  Completion next(uint64_t id) {
    pollfd fd{event_fd(), POLLIN, 0};
    int ready = poll(&fd, 1, 2000);
    assert(ready == 1);
    auto results = drain_completions();
    assert(results.size() == 1 && results.front().future_id == id);
    return results.front();
  }
};

int main() {
  Probe probe;
  auto error = probe.next(probe.submit_batch_exists({"fast", "slow"}));
  assert(!error.ok && error.error == "first");
  probe.release.set_value();
  auto normal = probe.next(probe.submit_batch_exists({"miss", "hit"}));
  assert(normal.ok && normal.result_bytes == std::vector<uint8_t>({0, 1}));
  pollfd fd{probe.event_fd(), POLLIN, 0};
  int ready = poll(&fd, 1, 0);
  assert(ready == 0);
}
