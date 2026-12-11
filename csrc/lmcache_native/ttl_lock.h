// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>

namespace lmcache {
namespace lmcache_native {

/**
 * @brief A thread-safe lock with TTL (Time-To-Live) and generation tracking.
 *
 * This lock maintains a counter that can be incremented (lock) and decremented
 * (unlock). If the TTL expires, the lock is considered unlocked regardless of
 * the counter value.
 *
 * Each active lock epoch has a monotonically increasing generation returned by
 * lock(). The generation advances whenever a new lock epoch starts (from an
 * unlocked or expired state) or on reset(). Callers that pass their generation
 * token to unlock(generation) are safely ignored if the lock has since expired
 * or been re-acquired under a newer generation.
 */
class TTLLock {
 public:
  /**
   * @brief Construct a new TTLLock with the specified TTL duration.
   *
   * @param ttl_second The TTL duration in seconds. Default is 300 seconds.
   */
  explicit TTLLock(uint32_t ttl_second = 300);

  /**
   * @brief Increment the lock counter by 1, refresh the TTL, and return the
   * active generation token.
   *
   * If the lock is currently unlocked (counter == 0) or the previous TTL has
   * expired, the generation is incremented and the counter is reset to 1.
   * Otherwise, the counter is incremented by 1 within the same generation.
   * The TTL is always refreshed to the current time + TTL duration.
   *
   * @return The generation token for this lock acquisition.
   */
  uint64_t lock();

  /**
   * @brief Decrement the lock counter by 1.
   *
   * When @p generation is provided, the unlock only succeeds if it matches the
   * current generation and the lock has not expired; stale generations are
   * ignored and return false without modifying a newer holder's lock.
   *
   * When @p generation is std::nullopt, preserves legacy unconditional unlock
   * behavior (decrementing down to 0).
   *
   * @param generation Optional generation token returned by lock().
   * @return true if a lock count was decremented, false if ignored or already
   *         at 0 / expired.
   */
  bool unlock(std::optional<uint64_t> generation = std::nullopt);

  /**
   * @brief Check if the lock is currently held.
   *
   * The lock is considered held if:
   * 1. The counter is greater than 0, AND
   * 2. The TTL has not expired.
   *
   * @return true if the lock is held, false otherwise.
   */
  bool is_locked() const;

  /**
   * @brief Reset the lock to initial state (counter = 0, TTL expired) and
   * advance the generation so prior holders cannot unlock subsequent locks.
   */
  void reset();

 private:
  using Clock = std::chrono::steady_clock;
  using TimePoint = std::chrono::time_point<Clock>;

  /**
   * @brief Get the current timestamp in milliseconds since epoch.
   */
  static int64_t now_ms();

  /**
   * @brief Convert TimePoint to milliseconds since epoch.
   */
  static int64_t to_ms(const TimePoint& tp);

  mutable std::mutex mutex_;

  // The lock counter
  int64_t counter_;

  // The expiration time in milliseconds since steady_clock epoch
  int64_t expiration_ms_;

  // Monotonically increasing generation bumped on each new/reset lock epoch
  uint64_t generation_;

  // The TTL duration in milliseconds
  const int64_t ttl_ms_;
};

}  // namespace lmcache_native
}  // namespace lmcache
