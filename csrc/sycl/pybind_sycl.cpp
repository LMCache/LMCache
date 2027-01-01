// SPDX-License-Identifier: Apache-2.0

//
// Python bindings for the SYCL/XPU memory and CacheGen kernels.
// Exposed as `lmcache.xpu_ops`.
//
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>
#include <torch/version.h>

#include <memory>
#include <string>

#include "../kv_transfer_types.h"
#include "cachegen_kernels_sycl.h"
#include "host_register.h"
#include "mem_kernels_sycl.h"
#include "stream_recorders_sycl.h"

namespace py = pybind11;

// c10::getDeviceAllocator appeared in torch 2.8. Its getIpcDevPtr, which
// _new_shared_device calls, is newer and detected below.
#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 8)
  #define LMCACHE_XPU_IPC_PREOPEN 1
  #include <c10/core/CachingDeviceAllocator.h>
  #include <c10/core/DeviceGuard.h>

  #include <type_traits>
  #include <utility>

namespace {

template <typename Allocator, typename = void>
struct HasIpcDevPtr : std::false_type {};

template <typename Allocator>
struct HasIpcDevPtr<
    Allocator, std::void_t<decltype(std::declval<Allocator&>().getIpcDevPtr(
                   std::declval<std::string>()))>> : std::true_type {};

struct XpuIpcMapping {
  std::shared_ptr<void> mapping;
};

template <typename Allocator>
std::shared_ptr<void> open_ipc_mapping(Allocator* allocator,
                                       const std::string& handle) {
  if constexpr (HasIpcDevPtr<Allocator>::value) {
    return allocator->getIpcDevPtr(handle);
  } else {
    return nullptr;
  }
}

XpuIpcMapping preopen_xpu_ipc_mapping(c10::DeviceIndex device_index,
                                      const std::string& handle) {
  const c10::DeviceGuard device_guard(c10::Device(c10::kXPU, device_index));
  // Use the allocator that _new_shared_device uses, so its IPC cache finds
  // this mapping. The cache holds a weak reference; keep the mapping alive
  // until Torch's storage takes its own reference.
  return {open_ipc_mapping(c10::getDeviceAllocator(c10::kXPU), handle)};
}

}  // namespace
#endif

// TransferDirection / EngineKVFormat enums are owned and registered exclusively
// by the `lmcache_native` module (csrc/lmcache_native/pybind.cpp).
// Re-registering them here under a different module triggers pybind11's "type
// already registered" error, so xpu_ops accepts them as plain ints and casts.
// Same convention as csrc/cuda/pybind.cpp (cuda_ops).
PYBIND11_MODULE(xpu_ops, m) {
#ifdef LMCACHE_XPU_IPC_PREOPEN
  py::class_<XpuIpcMapping>(m, "_XpuIpcMapping")
      .def(
          "close", [](XpuIpcMapping& mapping) { mapping.mapping.reset(); },
          py::call_guard<py::gil_scoped_release>());
  m.def("preopen_ipc_mapping", &preopen_xpu_ipc_mapping,
        py::arg("device_index"), py::arg("handle"),
        py::call_guard<py::gil_scoped_release>());
#endif

  m.def(
      "multi_layer_block_kv_transfer",
      [](const torch::Tensor& paged_buffer_ptrs_tensor,
         const std::vector<uintptr_t>& lmcache_objects_ptrs,
         const torch::Tensor& block_ids, const torch::Device& device,
         int direction, PageBufferShapeDesc shape_desc, int lmcache_chunk_size,
         int engine_kv_format, int skip_prefix_n_blocks) {
        multi_layer_block_kv_transfer(
            paged_buffer_ptrs_tensor, lmcache_objects_ptrs, block_ids, device,
            static_cast<TransferDirection>(direction), shape_desc,
            lmcache_chunk_size, static_cast<EngineKVFormat>(engine_kv_format),
            skip_prefix_n_blocks);
      });
  // Object-group transfer plan types (transfer_plan_types_sycl.h), built by
  // the Python planner and consumed by execute_object_group_transfer. The
  // shared KernelGroupSpec / PageBufferShapeDesc come from lmcache_native.
  py::class_<StagingCopy>(m, "StagingCopy")
      .def(py::init([](uintptr_t dest, uintptr_t src, size_t nbytes,
                       size_t host_offset) {
             return StagingCopy{dest, src, nbytes, host_offset};
           }),
           py::arg("dest"), py::arg("src"), py::arg("nbytes"),
           py::arg("host_offset"));
  py::class_<LaunchVar>(m, "LaunchVar")
      .def(
          py::init([](int group_idx, int64_t block_ids_offset, int total_blocks,
                      int num_objects, int skip_prefix_n_blocks) {
            return LaunchVar{group_idx, block_ids_offset, total_blocks,
                             num_objects, skip_prefix_n_blocks};
          }),
          py::arg("group_idx"), py::arg("block_ids_offset"),
          py::arg("total_blocks"), py::arg("num_objects"),
          py::arg("skip_prefix_n_blocks"));
  py::class_<BatchStep>(m, "BatchStep")
      .def(py::init([](std::vector<StagingCopy> staging,
                       std::vector<LaunchVar> launches) {
             return BatchStep{std::move(staging), std::move(launches)};
           }),
           py::arg("staging"), py::arg("launches"));
  // No phase-timing keywords: without pop_completed_phase_timings the Python
  // planner calls the untimed signature.
  m.def(
      "execute_object_group_transfer",
      [](int direction, const torch::Device& device,
         size_t host_buffer_alignment,
         const std::vector<KernelGroupSpec>& kernel_group_specs,
         const std::vector<BatchStep>& batch_steps) {
        execute_object_group_transfer(static_cast<TransferDirection>(direction),
                                      device, host_buffer_alignment,
                                      kernel_group_specs, batch_steps);
      },
      py::arg("direction"), py::arg("device"), py::arg("host_buffer_alignment"),
      py::arg("kernel_group_specs"), py::arg("batch_steps"),
      py::call_guard<py::gil_scoped_release>());
  m.def(
      "multi_layer_kv_transfer",
      [](torch::Tensor& key_value, const torch::Tensor& key_value_ptrs,
         const torch::Tensor& slot_mapping,
         const torch::Device& paged_memory_device, const int page_buffer_size,
         const int direction, const int engine_kv_format, const int block_size,
         const int head_size, const int skip_prefix_n_tokens) {
        return multi_layer_kv_transfer(
            key_value, key_value_ptrs, slot_mapping, paged_memory_device,
            page_buffer_size, static_cast<TransferDirection>(direction),
            static_cast<EngineKVFormat>(engine_kv_format), block_size,
            head_size, skip_prefix_n_tokens);
      },
      py::arg("key_value"), py::arg("key_value_ptrs"), py::arg("slot_mapping"),
      py::arg("paged_memory_device"), py::arg("page_buffer_size"),
      py::arg("direction"), py::arg("engine_kv_format"),
      py::arg("block_size") = 0, py::arg("head_size") = 0,
      py::arg("skip_prefix_n_tokens") = 0,
      py::call_guard<py::gil_scoped_release>());
  m.def(
      "single_layer_kv_transfer",
      [](torch::Tensor& lmc_key_value_cache,
         torch::Tensor& vllm_key_value_cache, torch::Tensor& slot_mapping,
         const int direction, const int engine_kv_format,
         const bool token_major) {
        return single_layer_kv_transfer(
            lmc_key_value_cache, vllm_key_value_cache, slot_mapping,
            static_cast<TransferDirection>(direction),
            static_cast<EngineKVFormat>(engine_kv_format), token_major);
      },
      py::arg("lmc_key_value_cache"), py::arg("vllm_key_value_cache"),
      py::arg("slot_mapping"), py::arg("direction"),
      py::arg("engine_kv_format"), py::arg("token_major") = false,
      py::call_guard<py::gil_scoped_release>());
  m.def(
      "lmcache_memcpy_async",
      [](uintptr_t dest, uintptr_t src, size_t nbytes, int direction,
         size_t host_buffer_offset, size_t host_buffer_alignment) {
        return lmcache_memcpy_async(dest, src, nbytes,
                                    static_cast<TransferDirection>(direction),
                                    host_buffer_offset, host_buffer_alignment);
      },
      py::call_guard<py::gil_scoped_release>());

  // Pinned (USM host) allocation -- SYCL analog of the CUDA alloc_pinned_ptr.
  // Bound under the same names as csrc/cuda/pybind.cpp / torch_ops so
  // lmcache._get_backend() overrides them by name on XPU.
  m.def("alloc_pinned_ptr", &alloc_pinned_ptr, py::arg("size"),
        py::arg("flags") = 0);
  m.def("free_pinned_ptr", &free_pinned_ptr, py::arg("ptr"));

  // Register externally allocated host memory (such as a shared mmap region)
  // with the active XPU context so transfers can use direct DMA.
  m.def("xpu_host_register", &xpu_host_register, py::arg("ptr"),
        py::arg("n_bytes"), py::call_guard<py::gil_scoped_release>());
  m.def("xpu_host_unregister", &xpu_host_unregister, py::arg("ptr"),
        py::call_guard<py::gil_scoped_release>());

  // CacheGen / RoPE kernels (Intel XPU).  Names match the
  // lmcache.v1.platform.torch_ops baseline so the backend selection in
  // lmcache.v1.platform can transparently override.
  m.def("calculate_cdf", &calculate_cdf_xpu, py::arg("input"),
        py::arg("max_bins"));
  m.def("rotary_embedding_k_fused", &rotary_embedding_k_fused_xpu,
        py::arg("old_positions"), py::arg("new_positions"), py::arg("key"),
        py::arg("head_size"), py::arg("cos_sin_cache"), py::arg("is_neox"));
  m.def("encode_fast_new", &encode_fast_new_xpu, py::arg("cdf"),
        py::arg("input_sym"), py::arg("output_buffer"),
        py::arg("output_lengths"));
  m.def("decode_fast_new", &decode_fast_new_xpu, py::arg("cdf"),
        py::arg("bytestreams"), py::arg("lengths"), py::arg("output"));
  m.def("decode_fast_prefsum", &decode_fast_prefsum_xpu, py::arg("cdf"),
        py::arg("bytestreams"), py::arg("lengths_prefsum"), py::arg("output"));

  // Stream-ordered host records (SYCL queue barriers). Names match csrc/cuda
  // so bind_native replaces the unordered torch_ops fallbacks; record and
  // drain must come from the same module because they share a buffer.
  m.def("record_completion_on_stream", &record_completion_on_stream,
        py::arg("stream_ptr"), py::arg("kind"), py::arg("payload"),
        py::call_guard<py::gil_scoped_release>());
  // Return payloads as py::bytes; std::string would be utf-8 decoded and
  // corrupt msgpack payloads.
  m.def("drain_recorded_completions", []() {
    auto items = drain_recorded_completions();
    py::list out;
    for (auto& item : items) {
      out.append(py::make_tuple(py::str(item.first), py::bytes(item.second)));
    }
    return out;
  });
  m.def("record_event_on_stream", &record_event_on_stream,
        py::arg("stream_ptr"), py::arg("event_type_name"),
        py::arg("session_id"), py::arg("str_metadata"), py::arg("int_metadata"),
        py::call_guard<py::gil_scoped_release>());
  m.def("drain_recorded_events", &drain_recorded_events);
  m.def("shutdown_stream_recorders", &shutdown_stream_recorders,
        py::call_guard<py::gil_scoped_release>());
  py::module_::import("atexit").attr("register")(
      m.attr("shutdown_stream_recorders"));
}
