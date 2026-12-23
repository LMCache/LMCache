// SPDX-License-Identifier: Apache-2.0
// Exercises the ConnectorBase worker-death completion contract without a real
// storage backend: every submitted future_id receives a completion, exit drain
// fails queued tiles, drained queues fail new submissions, unknown per-tile
// exceptions do not kill the worker, and submitting after close() throws.

#include "connector_base.h"

#include <poll.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using lmcache::connector::Completion;
using lmcache::connector::ConnectorBase;
using lmcache::connector::WorkerPoolConfig;

struct FakeConn {
  int id = 0;
};

struct ConnectControl {
  std::mutex mu;
  std::condition_variable cv;
  int entered = 0;
  bool release = false;
  bool block = true;
  int fail_before = 1000000;
  bool throw_unknown = false;
  std::string error = "connect failed";
};

class TestConnector : public ConnectorBase<FakeConn> {
 public:
  TestConnector(int num_workers, ConnectControl* control)
      : ConnectorBase<FakeConn>(num_workers), control_(control) {
    start_workers();
  }

  TestConnector(int num_workers, WorkerPoolConfig pool, ConnectControl* control)
      : ConnectorBase<FakeConn>(num_workers, std::move(pool)),
        control_(control) {
    start_workers();
  }

  // behavior: 0 = succeed, 1 = throw std::runtime_error, 2 = throw non-std
  void set_set_behavior(const std::string& key, int behavior) {
    std::lock_guard<std::mutex> lk(data_mu_);
    set_behavior_[key] = behavior;
  }

  bool saw_set(const std::string& key) {
    std::lock_guard<std::mutex> lk(data_mu_);
    return seen_keys_.count(key) != 0;
  }

  FakeConn create_connection() override {
    int idx;
    {
      std::unique_lock<std::mutex> lk(control_->mu);
      idx = control_->entered++;
      control_->cv.notify_all();
      if (control_->block) {
        control_->cv.wait(lk, [&] { return control_->release; });
      }
    }
    if (control_->throw_unknown) {
      throw 42;
    }
    if (idx < control_->fail_before) {
      throw std::runtime_error(control_->error);
    }
    return FakeConn{idx};
  }

  void do_single_get(FakeConn&, const std::string&, void*, size_t,
                     size_t) override {}

  void do_single_set(FakeConn&, const std::string& key, const void*, size_t,
                     size_t) override {
    int behavior;
    {
      std::lock_guard<std::mutex> lk(data_mu_);
      behavior = set_behavior_[key];
      if (behavior == 0) {
        seen_keys_.insert(key);
      }
    }
    if (behavior == 1) {
      throw std::runtime_error("set failed");
    }
    if (behavior == 2) {
      throw 42;
    }
  }

  bool do_single_exists(FakeConn&, const std::string&) override { return true; }

 private:
  ConnectControl* control_;
  std::mutex data_mu_;
  std::unordered_map<std::string, int> set_behavior_;
  std::unordered_set<std::string> seen_keys_;
};

void wait_for_connect_attempts(ConnectControl& control, int count) {
  std::unique_lock<std::mutex> lk(control.mu);
  const bool ok = control.cv.wait_for(lk, std::chrono::seconds(5),
                                      [&] { return control.entered >= count; });
  assert(ok);
}

void release_connects(ConnectControl& control) {
  {
    std::lock_guard<std::mutex> lk(control.mu);
    control.release = true;
  }
  control.cv.notify_all();
}

uint64_t submit_store(TestConnector& connector,
                      const std::vector<std::string>& keys) {
  std::vector<uint8_t> buffer(8, 0);
  std::vector<void*> bufs(keys.size(), buffer.data());
  std::vector<size_t> lens(keys.size(), buffer.size());
  return connector.submit_batch_set(keys, bufs, lens, buffer.size());
}

std::vector<Completion> wait_for_completions(
    TestConnector& connector, size_t count,
    std::chrono::milliseconds timeout = std::chrono::milliseconds(5000)) {
  std::vector<Completion> result;
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (result.size() < count) {
    const auto remaining = deadline - std::chrono::steady_clock::now();
    if (remaining <= std::chrono::milliseconds::zero()) {
      break;
    }
    struct pollfd pfd = {connector.event_fd(), POLLIN, 0};
    const int timeout_ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(remaining)
            .count());
    const int rc = ::poll(&pfd, 1, timeout_ms);
    if (rc < 0) {
      if (errno == EINTR) {
        continue;
      }
      assert(false && "poll failed");
    }
    if (rc == 0) {
      break;
    }
    auto batch = connector.drain_completions();
    for (auto& completion : batch) {
      result.push_back(std::move(completion));
    }
  }
  return result;
}

void test_shared_connect_failure_drains_queue_and_fast_fails() {
  ConnectControl control;
  TestConnector connector(4, &control);
  wait_for_connect_attempts(control, 4);

  const uint64_t future_id = submit_store(connector, {"k0", "k1", "k2"});
  release_connects(control);

  auto completions = wait_for_completions(connector, 1);
  assert(completions.size() == 1);
  assert(completions[0].future_id == future_id);
  assert(!completions[0].ok);
  assert(completions[0].error == "connect failed");

  const uint64_t second = submit_store(connector, {"k3"});
  auto second_completions = wait_for_completions(connector, 1);
  assert(second_completions.size() == 1);
  assert(second_completions[0].future_id == second);
  assert(!second_completions[0].ok);
  assert(second_completions[0].error.find("no live worker") !=
         std::string::npos);
  connector.close();
}

void test_lane_connect_failure_drains_queue() {
  WorkerPoolConfig pool;
  pool.per_op_workers = {
      {"store", 2}, {"lookup", 1}, {"retrieve", 1}, {"delete", 1}};
  ConnectControl control;
  TestConnector connector(1, pool, &control);
  wait_for_connect_attempts(control, 5);

  const uint64_t future_id = submit_store(connector, {"lane0", "lane1"});
  release_connects(control);

  auto completions = wait_for_completions(connector, 1);
  assert(completions.size() == 1);
  assert(completions[0].future_id == future_id);
  assert(!completions[0].ok);
  assert(completions[0].error == "connect failed");

  const uint64_t second = submit_store(connector, {"lane2"});
  auto second_completions = wait_for_completions(connector, 1);
  assert(second_completions.size() == 1);
  assert(second_completions[0].future_id == second);
  assert(!second_completions[0].ok);
  assert(second_completions[0].error.find("no live worker") !=
         std::string::npos);
  connector.close();
}

void test_partial_shared_worker_death_still_serves() {
  ConnectControl control;
  control.fail_before = 1;
  TestConnector connector(2, &control);
  wait_for_connect_attempts(control, 2);

  const uint64_t first = submit_store(connector, {"survivor"});
  release_connects(control);

  auto completions = wait_for_completions(connector, 1);
  assert(completions.size() == 1);
  assert(completions[0].future_id == first);
  assert(completions[0].ok);
  assert(connector.saw_set("survivor"));

  const uint64_t second = submit_store(connector, {"survivor2"});
  auto second_completions = wait_for_completions(connector, 1);
  assert(second_completions.size() == 1);
  assert(second_completions[0].future_id == second);
  assert(second_completions[0].ok);
  assert(connector.saw_set("survivor2"));
  connector.close();
}

void test_unknown_tile_exception_fails_only_that_tile() {
  ConnectControl control;
  control.block = false;
  control.fail_before = 0;
  TestConnector connector(1, &control);
  connector.set_set_behavior("boom", 2);

  const uint64_t bad = submit_store(connector, {"boom"});
  auto bad_completions = wait_for_completions(connector, 1);
  assert(bad_completions.size() == 1);
  assert(bad_completions[0].future_id == bad);
  assert(!bad_completions[0].ok);
  assert(bad_completions[0].error == "Unknown exception");

  const uint64_t good = submit_store(connector, {"good"});
  auto good_completions = wait_for_completions(connector, 1);
  assert(good_completions.size() == 1);
  assert(good_completions[0].future_id == good);
  assert(good_completions[0].ok);
  assert(connector.saw_set("good"));
  connector.close();
}

void test_unknown_connect_exception_drains_queue() {
  ConnectControl control;
  control.throw_unknown = true;
  TestConnector connector(1, &control);
  wait_for_connect_attempts(control, 1);

  const uint64_t future_id = submit_store(connector, {"k"});
  release_connects(control);

  auto completions = wait_for_completions(connector, 1);
  assert(completions.size() == 1);
  assert(completions[0].future_id == future_id);
  assert(!completions[0].ok);
  assert(completions[0].error == "Unknown exception");
  connector.close();
}

void test_submit_after_close_throws() {
  ConnectControl control;
  control.block = false;
  control.fail_before = 0;
  TestConnector connector(1, &control);
  connector.close();

  bool threw = false;
  std::string message;
  try {
    submit_store(connector, {"after-close"});
  } catch (const std::runtime_error& e) {
    threw = true;
    message = e.what();
  }
  assert(threw);
  assert(message == "connector is closed");
  connector.close();  // idempotent
}

}  // namespace

int main() {
  test_shared_connect_failure_drains_queue_and_fast_fails();
  test_lane_connect_failure_drains_queue();
  test_partial_shared_worker_death_still_serves();
  test_unknown_tile_exception_fails_only_that_tile();
  test_unknown_connect_exception_drains_queue();
  test_submit_after_close_throws();
  std::printf("PASS connector_base worker contract\n");
  return 0;
}
