// SPDX-License-Identifier: Apache-2.0

#include "ttl_lock.h"

namespace lmcache {
namespace lmcache_native {

TTLLock::TTLLock(uint32_t ttl_sec)
    : counter_(0),
      expiration_ms_(0),
      generation_(0),
      ttl_ms_(static_cast<int64_t>(ttl_sec) * 1000) {}

uint64_t TTLLock::lock() {
  std::lock_guard<std::mutex> guard(mutex_);
  int64_t current_time = now_ms();
  int64_t new_expiration = current_time + ttl_ms_;
  if (counter_ <= 0 || current_time >= expiration_ms_) {
    // New lock epoch (from unlocked or expired state): bump generation and
    // reset counter to 1 so stale holders from prior epochs cannot unlock.
    ++generation_;
    counter_ = 1;
  } else {
    ++counter_;
  }
  expiration_ms_ = new_expiration;
  return generation_;
}

bool TTLLock::unlock(std::optional<uint64_t> generation) {
  std::lock_guard<std::mutex> guard(mutex_);
  if (generation.has_value() && *generation != generation_) {
    return false;
  }
  if (counter_ <= 0) {
    return false;
  }
  if (generation.has_value() && now_ms() >= expiration_ms_) {
    // Lock already lapsed; clear counter and bump generation so no later
    // holder shares this generation, and report stale to the caller.
    counter_ = 0;
    ++generation_;
    return false;
  }
  --counter_;
  return true;
}

bool TTLLock::is_locked() const {
  std::lock_guard<std::mutex> guard(mutex_);
  return (counter_ > 0) && (now_ms() < expiration_ms_);
}

void TTLLock::reset() {
  std::lock_guard<std::mutex> guard(mutex_);
  counter_ = 0;
  expiration_ms_ = 0;
  ++generation_;
}

int64_t TTLLock::now_ms() {
  auto now = Clock::now();
  return to_ms(now);
}

int64_t TTLLock::to_ms(const TimePoint& tp) {
  return static_cast<int64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          tp.time_since_epoch())
          .count());
}

}  // namespace lmcache_native
}  // namespace lmcache
