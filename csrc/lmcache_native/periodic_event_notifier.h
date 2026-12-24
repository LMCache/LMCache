// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <unistd.h>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

namespace lmcache {
namespace lmcache_native {

class PeriodicEventNotifier {
 public:
  static void create(int interval_ms, bool use_eventfd);
  static std::shared_ptr<PeriodicEventNotifier> get();
  static void shutdown();

  void register_fd(int fd);
  void unregister_fd(int fd);
  void set_interval_ms(int interval_ms);

  ~PeriodicEventNotifier();

  PeriodicEventNotifier(const PeriodicEventNotifier&) = delete;
  PeriodicEventNotifier& operator=(const PeriodicEventNotifier&) = delete;

 private:
  PeriodicEventNotifier(int interval_ms, bool use_eventfd);

  void stop();
  void thread_func();
  void signal_fd(int fd);

  static std::mutex create_mutex_;
  static std::shared_ptr<PeriodicEventNotifier> instance_;

  std::thread thread_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool stop_{false};

  int interval_ms_;
  uint64_t interval_epoch_{0};
  bool use_eventfd_;

  std::unordered_set<int> fds_;
  int signaling_fd_{-1};
  uint64_t signal_seq_{0};
  size_t unregister_waiters_{0};
};

}  // namespace lmcache_native
}  // namespace lmcache
