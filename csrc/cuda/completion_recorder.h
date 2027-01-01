// SPDX-License-Identifier: Apache-2.0
//
// CUDA/HIP host-callback buffer for stream-completion records.
// Mirrors event_recorder.h but carries an opaque bytes payload instead
// of timestamped metadata. The callback runs without the GIL; Python
// drains the buffer and dispatches to a handler keyed by ``kind``.

#pragma once

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifdef USE_ROCM
  #include <hip/hip_runtime.h>
using lmcache_completion_stream_t = hipStream_t;
  #define LMCACHE_COMPLETION_LAUNCH_HOST_FUNC hipLaunchHostFunc
#else
  #include <cuda_runtime.h>
using lmcache_completion_stream_t = cudaStream_t;
  #define LMCACHE_COMPLETION_LAUNCH_HOST_FUNC cudaLaunchHostFunc
#endif

struct PendingCompletion {
  std::string kind;     // dispatch key, e.g. "finish_write"
  std::string payload;  // opaque encoded bytes (e.g. msgpack)
};

class CompletionRecorder {
 public:
  static CompletionRecorder& instance();
  // Takes ownership of the heap-allocated PendingCompletion.
  void push(std::unique_ptr<PendingCompletion> completion);
  std::vector<std::unique_ptr<PendingCompletion>> drain();

  // Zero-serde token path with condition-variable wakeup.
  void push_token(uint64_t token);
  std::vector<uint64_t> wait_and_drain_tokens(int64_t timeout_us);
  void wake();

 private:
  CompletionRecorder() = default;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<std::unique_ptr<PendingCompletion>> buffer_;
  std::vector<uint64_t> token_buffer_;
  uint64_t wake_epoch_ = 0;
};

// Schedule a completion record. Called WITHOUT the GIL.
void record_completion_on_stream(int64_t cuda_stream_ptr,
                                 const std::string& kind, std::string payload);

using CompletionDrainResult = std::vector<std::pair<std::string, std::string>>;

CompletionDrainResult drain_recorded_completions();

// Schedule a zero-serde uint64 completion token. Called WITHOUT the GIL.
void record_completion_token_on_stream(int64_t cuda_stream_ptr, uint64_t token);

std::vector<uint64_t> wait_recorded_completion_tokens(int64_t timeout_us);

void wake_recorded_completions();
