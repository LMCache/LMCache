// SPDX-License-Identifier: Apache-2.0

#include "completion_recorder.h"

#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>

CompletionRecorder& CompletionRecorder::instance() {
  static CompletionRecorder recorder;
  return recorder;
}

void CompletionRecorder::push(std::unique_ptr<PendingCompletion> completion) {
  std::lock_guard<std::mutex> lock(mutex_);
  buffer_.push_back(std::move(completion));
}

std::vector<std::unique_ptr<PendingCompletion>> CompletionRecorder::drain() {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<std::unique_ptr<PendingCompletion>> result;
  result.swap(buffer_);
  return result;
}

void CompletionRecorder::push_token(uint64_t token) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    token_buffer_.push_back(token);
  }
  cv_.notify_one();
}

std::vector<uint64_t> CompletionRecorder::wait_and_drain_tokens(
    int64_t timeout_us) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (token_buffer_.empty() && timeout_us > 0) {
    const uint64_t epoch = wake_epoch_;
    cv_.wait_for(lock, std::chrono::microseconds(timeout_us), [&] {
      return !token_buffer_.empty() || wake_epoch_ != epoch;
    });
  }
  std::vector<uint64_t> result;
  result.swap(token_buffer_);
  return result;
}

void CompletionRecorder::wake() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ++wake_epoch_;
  }
  cv_.notify_all();
}

static void
#ifndef USE_ROCM
    CUDART_CB
#endif
    completion_host_callback(void* data) {
  // Adopt the raw pointer back into a unique_ptr.
  std::unique_ptr<PendingCompletion> completion(
      static_cast<PendingCompletion*>(data));
  CompletionRecorder::instance().push(std::move(completion));
}

void record_completion_on_stream(int64_t cuda_stream_ptr,
                                 const std::string& kind, std::string payload) {
  auto completion = std::make_unique<PendingCompletion>(
      PendingCompletion{kind, std::move(payload)});
  auto stream = reinterpret_cast<lmcache_completion_stream_t>(
      static_cast<uintptr_t>(cuda_stream_ptr));
  // Pass ownership through the driver as a raw pointer; the host callback
  // re-adopts it. Reclaim if the launch itself fails.
  PendingCompletion* raw = completion.release();
  auto err = LMCACHE_COMPLETION_LAUNCH_HOST_FUNC(stream,
                                                 completion_host_callback, raw);
  if (err != 0) {
    delete raw;
  }
}

CompletionDrainResult drain_recorded_completions() {
  auto completions = CompletionRecorder::instance().drain();
  CompletionDrainResult result;
  result.reserve(completions.size());
  for (auto& c : completions) {
    result.emplace_back(std::move(c->kind), std::move(c->payload));
  }
  return result;
}

static void
#ifndef USE_ROCM
    CUDART_CB
#endif
    completion_token_host_callback(void* data) {
  static_assert(
      sizeof(uintptr_t) >= sizeof(uint64_t),
      "uintptr_t must be at least 64 bits to carry completion tokens");
  const uint64_t token =
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(data));
  CompletionRecorder::instance().push_token(token);
}

void record_completion_token_on_stream(int64_t cuda_stream_ptr,
                                       uint64_t token) {
  static_assert(
      sizeof(uintptr_t) >= sizeof(uint64_t),
      "uintptr_t must be at least 64 bits to carry completion tokens");
  auto stream = reinterpret_cast<lmcache_completion_stream_t>(
      static_cast<uintptr_t>(cuda_stream_ptr));
  void* user_data = reinterpret_cast<void*>(static_cast<uintptr_t>(token));
  auto err = LMCACHE_COMPLETION_LAUNCH_HOST_FUNC(
      stream, completion_token_host_callback, user_data);
  if (err != 0) {
    throw std::runtime_error(
        "LMCACHE_COMPLETION_LAUNCH_HOST_FUNC failed with error code " +
        std::to_string(static_cast<int>(err)));
  }
}

std::vector<uint64_t> wait_recorded_completion_tokens(int64_t timeout_us) {
  return CompletionRecorder::instance().wait_and_drain_tokens(timeout_us);
}

void wake_recorded_completions() { CompletionRecorder::instance().wake(); }
