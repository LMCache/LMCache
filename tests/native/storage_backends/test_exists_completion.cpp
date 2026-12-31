// SPDX-License-Identifier: Apache-2.0
// From the repository root, compile with clang++ -std=c++17 -pthread -I.
#include "csrc/storage_backends/connector_base.h"
#include <poll.h>
#include <chrono>
#include <condition_variable>
#include <future>
#include <mutex>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

// Each gate is used once. A timeout also bounds shutdown on a failed test.
class Gate {
 public:
  void arrive(int count) {
    std::unique_lock<std::mutex> lock(mu_);
    ++arrivals_;
    cv_.notify_all();
    require(cv_.wait_for(lock, std::chrono::seconds(5),
                         [&] { return arrivals_ >= count; }),
            "workers did not rendezvous");
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  int arrivals_ = 0;
};

class Probe : public lmcache::connector::ConnectorBase<int> {
 public:
  explicit Probe(int workers)
      : lmcache::connector::ConnectorBase<int>(workers), worker_count_(workers) {
    start_workers();
  }
  ~Probe() override { close(); }
  std::promise<void> release_;

  lmcache::connector::Completion next(uint64_t id) {
    pollfd fd{event_fd(), POLLIN, 0};
    require(poll(&fd, 1, 2000) == 1, "timed out waiting for completion");
    auto results = drain_completions();
    require(results.size() == 1, "expected exactly one completion");
    require(results.front().future_id == id, "unexpected future ID");
    return results.front();
  }

  void check_drained() {
    // All workers must leave the preceding batch to pass this gate.
    auto result = next(submit_batch_exists(
        std::vector<std::string>(worker_count_, "fence")));
    require(result.ok &&
                result.result_bytes == std::vector<uint8_t>(worker_count_, 1),
            "incorrect final batch");
    pollfd fd{event_fd(), POLLIN, 0};
    require(poll(&fd, 1, 0) == 0, "unexpected trailing notification");
    require(drain_completions().empty(), "duplicate completion");
  }

 private:
  int worker_count_;
  Gate start_;
  Gate fence_;

  int create_connection() override { return 0; }
  void do_single_get(int&, const std::string&, void*, size_t, size_t) override {}
  void do_single_set(int&, const std::string&, const void*, size_t,
                     size_t) override {}
  bool do_single_exists(int&, const std::string& key) override {
    if (key == "fence") {
      fence_.arrive(worker_count_);
      return true;
    }
    if (key == "hit" || key == "miss") return key == "hit";
    start_.arrive(worker_count_);
    if (key == "slow") {
      require(release_.get_future().wait_for(std::chrono::seconds(5)) ==
                  std::future_status::ready,
              "slow worker timed out");
      throw std::runtime_error("late");
    }
    throw std::runtime_error(key);
  }
};

void test_racing_errors_and_overlapping_lookup() {
  Probe probe(3);
  auto error = probe.next(probe.submit_batch_exists({"a", "b", "slow"}));
  require(!error.ok && (error.error == "a" || error.error == "b"),
          "expected one of the racing failures");

  // The third worker is still blocked on the original lookup.
  auto normal = probe.next(probe.submit_batch_exists({"miss", "hit"}));
  require(normal.ok && normal.result_bytes == std::vector<uint8_t>({0, 1}),
          "an overlapping lookup lost its per-key results");
  probe.release_.set_value();
  probe.check_drained();
}

void test_exists_failure_after_hit() {
  Probe probe(2);
  // Tile 0 records the hit before throwing. Tile 1 waits for release.
  auto error = probe.next(probe.submit_batch_exists({"hit", "error", "slow"}));
  require(!error.ok && error.error == "error", "expected failure after hit");
  require(error.result_bytes == std::vector<uint8_t>({0, 0, 0}),
          "failed EXISTS exposed a partial hit");
  probe.release_.set_value();
  probe.check_drained();
}

void test_first_error_before_late_failure() {
  Probe probe(2);
  auto error = probe.next(probe.submit_batch_exists({"first", "slow"}));
  require(!error.ok && error.error == "first", "wrong first error");
  probe.release_.set_value();
  probe.check_drained();
}
}  // namespace

int main() {
  test_exists_failure_after_hit();
  test_racing_errors_and_overlapping_lookup();
  test_first_error_before_late_failure();
}
