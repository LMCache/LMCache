// SPDX-License-Identifier: Apache-2.0

#include "periodic_event_notifier.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>

namespace lmcache {
namespace lmcache_native {

std::mutex PeriodicEventNotifier::create_mutex_;
std::shared_ptr<PeriodicEventNotifier> PeriodicEventNotifier::instance_;

PeriodicEventNotifier::PeriodicEventNotifier(int interval_ms, bool use_eventfd)
    : interval_ms_(std::max(1, interval_ms)), use_eventfd_(use_eventfd) {
  thread_ = std::thread(&PeriodicEventNotifier::thread_func, this);
}

PeriodicEventNotifier::~PeriodicEventNotifier() { stop(); }

void PeriodicEventNotifier::stop() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) {
    thread_.join();
  }
}

void PeriodicEventNotifier::create(int interval_ms, bool use_eventfd) {
  std::lock_guard<std::mutex> lock(create_mutex_);
  if (instance_) {
    return;
  }
  instance_ = std::shared_ptr<PeriodicEventNotifier>(
      new PeriodicEventNotifier(interval_ms, use_eventfd));
}

std::shared_ptr<PeriodicEventNotifier> PeriodicEventNotifier::get() {
  std::lock_guard<std::mutex> lock(create_mutex_);
  return instance_;
}

void PeriodicEventNotifier::shutdown() {
  std::lock_guard<std::mutex> lock(create_mutex_);
  if (!instance_) {
    return;
  }
  instance_->stop();
  instance_.reset();
}

void PeriodicEventNotifier::register_fd(int fd) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    fds_.insert(fd);
  }
  cv_.notify_all();
}

void PeriodicEventNotifier::unregister_fd(int fd) {
  std::unique_lock<std::mutex> lock(mutex_);
  fds_.erase(fd);
  if (fd >= 0 && signaling_fd_ == fd) {
    const uint64_t seq = signal_seq_;
    ++unregister_waiters_;
    cv_.wait(lock, [this, fd, seq] {
      return signaling_fd_ != fd || signal_seq_ != seq;
    });
    --unregister_waiters_;
  }
}

void PeriodicEventNotifier::set_interval_ms(int interval_ms) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    interval_ms_ = std::max(1, interval_ms);
    ++interval_epoch_;
  }
  cv_.notify_all();
}

void PeriodicEventNotifier::signal_fd(int fd) {
  if (use_eventfd_) {
    uint64_t one = 1;
    for (;;) {
      ssize_t w = ::write(fd, &one, sizeof(one));
      if (w == static_cast<ssize_t>(sizeof(one))) return;
      if (w < 0) {
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) return;
        return;
      }
    }
  } else {
    uint8_t one = 1;
    for (;;) {
      ssize_t w = ::write(fd, &one, sizeof(one));
      if (w == 1) return;
      if (w < 0) {
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) return;
        return;
      }
    }
  }
}

void PeriodicEventNotifier::thread_func() {
  while (true) {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [this] { return stop_ || !fds_.empty(); });
      if (stop_) {
        return;
      }
    }

    while (true) {
      std::vector<int> snapshot;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_) {
          return;
        }
        if (fds_.empty()) {
          break;
        }
        snapshot.assign(fds_.begin(), fds_.end());
      }

      for (int fd : snapshot) {
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (stop_) {
            return;
          }
          if (fds_.find(fd) == fds_.end()) {
            continue;
          }
          signaling_fd_ = fd;
          ++signal_seq_;
        }

        signal_fd(fd);

        bool notify = false;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          signaling_fd_ = -1;
          notify = unregister_waiters_ > 0;
        }
        if (notify) {
          cv_.notify_all();
        }
      }

      {
        std::unique_lock<std::mutex> lock(mutex_);
        if (stop_) {
          return;
        }
        const uint64_t epoch = interval_epoch_;
        const int wait_ms = interval_ms_;
        cv_.wait_for(lock, std::chrono::milliseconds(wait_ms), [this, epoch] {
          return stop_ || interval_epoch_ != epoch;
        });
        if (stop_) {
          return;
        }
      }
    }
  }
}

}  // namespace lmcache_native
}  // namespace lmcache
