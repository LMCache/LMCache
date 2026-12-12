// SPDX-License-Identifier: Apache-2.0
//
// The multi-layer block KV transfer kernel and its launcher, used by
// mp_mem_kernels.cu.
//
// Header-only templates with no out-of-line dependencies, so another launcher
// can reuse them unchanged. The kernel is templated on two policies, both
// defaulting to today's behaviour:
//
//   ObjectPtrs    where the kernel finds each LMCache object's base pointer
//                 (lmcache_object_at). MemoryObj4 by value (<= 4 objects, no
//                 device allocation) or a device array of object pointers.
//   ObjectOffset  where (k_or_v, layer, token) starts inside an object
//                 (TwoLTDObjectOffset, the 2LTD layout).

#pragma once

#include <c10/cuda/CUDAException.h>
#include <c10/util/Exception.h>
#include <cuda_runtime.h>

#include "kv_transfer_plan_types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace lmcache_mp {

// Up to four LMCache objects passed to the kernel by value (no device
// allocation).
template <typename ScalarType>
struct MemoryObj4 {
  ScalarType* objects[4];
  int num_objects;  // 0 - 4
};

/**
 * Kernel layout & scheduling:
 * 1. Flat 1D CTA of kCtaThreads (256) threads: packs small blocks (up to
 *    kMaxBlocksPerCta) per CTA and splits large blocks (> kTileBytes) into
 *    32 KiB tiles across grid.x.
 * 2. Contiguous NHD / MLA / single-head HND stream linearly; multi-head HND
 *    uses sub-warp token-major (token, head) slices; blocked-scale copies
 *    values per warp and coalesces scales across all 256 threads.
 * 3. LMCache objects default to 2LTD via the ObjectOffset policy.
 */

constexpr int kCtaThreads = 256;
constexpr int kMaxBlocksPerCta = 32;
constexpr size_t kTargetScalarsPerCta = 4 * kCtaThreads;
constexpr size_t kTileBytes = 32 << 10;  // 32 KiB per large-block tile

__host__ __device__ inline int compute_hnd_sub_width(size_t scalars_per_head) {
  int sub_width = 1;
  while (sub_width < 32 && static_cast<size_t>(sub_width) < scalars_per_head) {
    sub_width <<= 1;
  }
  return sub_width;
}

/**
 * Calculate the offset for the current block in the paged buffer
 */
template <typename ScalarType, EngineKVFormat format>
__device__ inline size_t calculate_engine_global_offset(
    const int k_or_v, const int engine_block_idx, const int layer_idx,
    const PageBufferShapeDesc shape_desc) {
  size_t scalars_per_block = shape_desc.scalars_per_block<ScalarType>();
  if constexpr (format == EngineKVFormat::NB_NL_TWO_BS_NH_HS) {
    // Cross-layer: single tensor [NB, NL, 2, BS, NH, HS]
    return k_or_v * scalars_per_block +
           layer_idx * shape_desc.kv_size * scalars_per_block +
           engine_block_idx * shape_desc.kv_size * scalars_per_block *
               shape_desc.nl;
  } else if constexpr (format == EngineKVFormat::NL_X_TWO_NB_BS_NH_HS) {
    // Normal: L tensors [2, NB, BS, NH, HS]
    return engine_block_idx * scalars_per_block +
           k_or_v * shape_desc.nb * scalars_per_block;
  } else if constexpr (format == EngineKVFormat::NL_X_TWO_NB_NH_BS_HS) {
    // Normal HND: L tensors [2, NB, NH, BS, HS]
    return engine_block_idx * scalars_per_block +
           k_or_v * shape_desc.nb * scalars_per_block;
  } else if constexpr (format == EngineKVFormat::NL_X_NB_TWO_BS_NH_HS) {
    // Flash Infer: L tensors [NB, 2, BS, NH, HS]
    return engine_block_idx * shape_desc.kv_size * scalars_per_block +
           k_or_v * scalars_per_block;
  } else if constexpr (format == EngineKVFormat::NL_X_NB_TWO_NH_BS_HS) {
    // Flash Infer HND: L tensors [NB, 2, NH, BS, HS]
    return engine_block_idx * shape_desc.kv_size * scalars_per_block +
           k_or_v * scalars_per_block;
  } else if constexpr (format == EngineKVFormat::NL_X_NB_BS_HS ||
                       format == EngineKVFormat::NL_X_NB_BSV_BSS) {
    // MLA: L tensors [NB, BS, HS]; blocked-scale shares the block base,
    // only its within-block layout differs (handled in the transfer body).
    return engine_block_idx * scalars_per_block;
  } else if constexpr (format == EngineKVFormat::NL_X_NB_NH_BS_TWO_HS) {
    // Fused-K/V HND: L tensors [NB, NH, BS, 2*HS], handled like
    // NL_X_TWO_NB_NH_BS_HS but with an empty K/V axis: the desc carries
    // kv_size == 1 and hs == 2 * head_size, so k_or_v is always 0 and each
    // head copy moves the packed K+V pair.
    return engine_block_idx * scalars_per_block;
  } else if constexpr (format == EngineKVFormat::NL_X_NB_BS_NH_TWO_HS) {
    // Fused-K/V NHD: L tensors [NB, BS, NH, 2*HS]; same empty K/V axis as
    // NL_X_NB_NH_BS_TWO_HS (kv_size == 1, hs == 2 * head_size), tokens
    // before heads within a block.
    return engine_block_idx * scalars_per_block;
  } else if constexpr (format == EngineKVFormat::NL_X_NB_NH_BS_CS) {
    // Content-size HND: L tensors [NB, NH, BS, CS]; same empty K/V axis as
    // NL_X_NB_NH_BS_TWO_HS (kv_size == 1, hs == content_size).
    return engine_block_idx * scalars_per_block;
  } else if constexpr (format == EngineKVFormat::NL_X_NB_BS_NH_CS ||
                       format == EngineKVFormat::NL_X_NB_BS_NH_HS) {
    // Content-size NHD: L tensors [NB, BS, NH, CS]; same empty K/V axis as
    // NL_X_NB_NH_BS_CS, tokens before heads within a block. Independent
    // SGLang components share the same addressing with HS as the content.
    return engine_block_idx * scalars_per_block;
  } else if constexpr (format == EngineKVFormat::NB_NL_TWO_NH_BS_HS) {
    // TRT-LLM cross-layer HND: single tensor [NB, NL, 2, NH, BS, HS]
    // same block-level strides as NB_NL_TWO_BS_NH_HS
    return k_or_v * scalars_per_block +
           layer_idx * shape_desc.kv_size * scalars_per_block +
           engine_block_idx * shape_desc.kv_size * scalars_per_block *
               shape_desc.nl;
  }
}

/**
 * Calculate the global offset for the current `block` in the LMCache object.
 */
template <typename ScalarType, EngineKVFormat format>
__device__ inline size_t calculate_lmcache_global_offset(
    const int k_or_v,
    const int
        token_offset_in_lmcache_object,  // 0~255 if LMCache chunk size is 256
    const int layer_idx,
    const int lmcache_chunk_size,  // e.g., 256
    const PageBufferShapeDesc shape_desc) {
  size_t scalars_per_token = shape_desc.scalars_per_token<ScalarType>();
  // LMCache is using 2LTD all the times
  return token_offset_in_lmcache_object * scalars_per_token +
         layer_idx * lmcache_chunk_size * scalars_per_token +
         k_or_v * shape_desc.nl * lmcache_chunk_size * scalars_per_token;
}

/**
 * Default object-side offset policy: 2LTD [2, L, T, D].
 *
 * An ObjectOffset policy is a trivially copyable struct passed to the kernel
 * by value, so it may carry host-set state (for example a layer stride). It
 * must provide
 *
 *   template <typename ScalarType, EngineKVFormat format>
 *   __device__ size_t offset(int k_or_v, int token_offset_in_lmcache_object,
 *                            int layer_idx, int lmcache_chunk_size,
 *                            const PageBufferShapeDesc& shape_desc) const;
 *
 * returning the start of (k_or_v, layer_idx, token) in ScalarType units.
 */
struct TwoLTDObjectOffset {
  template <typename ScalarType, EngineKVFormat format>
  __device__ inline size_t offset(const int k_or_v,
                                  const int token_offset_in_lmcache_object,
                                  const int layer_idx,
                                  const int lmcache_chunk_size,
                                  const PageBufferShapeDesc& shape_desc) const {
    return calculate_lmcache_global_offset<ScalarType, format>(
        k_or_v, token_offset_in_lmcache_object, layer_idx, lmcache_chunk_size,
        shape_desc);
  }
};

__device__ inline uint4 ld_cs(const uint4* addr) {
#if defined(__CUDA_ARCH__) && !defined(LMCACHE_DISABLE_STREAMING_IO)
  // Cache-streaming load: some compilers (e.g. MetaX's) don't support this
  // raw PTX asm; define LMCACHE_DISABLE_STREAMING_IO to fall through to the
  // plain deref below.
  uint4 val;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(addr));
  return val;
#else
  return *addr;
#endif
}

__device__ inline void st_cs(uint4* addr, uint4 val) {
#if defined(__CUDA_ARCH__) && !defined(LMCACHE_DISABLE_STREAMING_IO)
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w));
#else
  *addr = val;
#endif
}

__device__ inline uint2 ld_cs(const uint2* addr) {
#if defined(__CUDA_ARCH__) && !defined(LMCACHE_DISABLE_STREAMING_IO)
  uint2 val;
  asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
               : "=r"(val.x), "=r"(val.y)
               : "l"(addr));
  return val;
#else
  return *addr;
#endif
}

__device__ inline void st_cs(uint2* addr, uint2 val) {
#if defined(__CUDA_ARCH__) && !defined(LMCACHE_DISABLE_STREAMING_IO)
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
               :
               : "l"(addr), "r"(val.x), "r"(val.y));
#else
  *addr = val;
#endif
}

template <typename ScalarType>
__device__ inline void copy_unit(ScalarType* __restrict__ dst,
                                 const ScalarType* __restrict__ src) {
  if constexpr (std::is_same_v<ScalarType, uint4> ||
                std::is_same_v<ScalarType, uint2>) {
    st_cs(dst, ld_cs(src));
  } else {
    *dst = *src;
  }
}

template <typename ScalarType, bool lmcache_to_engine>
__device__ inline void copy_pair(ScalarType* __restrict__ eng,
                                 ScalarType* __restrict__ lmc) {
  if constexpr (lmcache_to_engine) {
    copy_unit(eng, lmc);
  } else {
    copy_unit(lmc, eng);
  }
}

template <typename ScalarType, bool lmcache_to_engine>
__device__ inline void strided_copy(ScalarType* __restrict__ eng,
                                    ScalarType* __restrict__ lmc, size_t start,
                                    size_t step, size_t count) {
  for (size_t i = start; i < count; i += step) {
    copy_pair<ScalarType, lmcache_to_engine>(eng + i, lmc + i);
  }
}

/**
 * Base pointer of LMCache object `idx`. The kernel's ObjectPtrs argument may
 * be a MemoryObj4 passed by value or a device array of object pointers.
 */
template <typename ScalarType>
__device__ inline ScalarType* lmcache_object_at(
    const MemoryObj4<ScalarType>& lmcache_objects, const int idx) {
  return lmcache_objects.objects[idx];
}

template <typename ScalarType>
__device__ inline ScalarType* lmcache_object_at(
    ScalarType* const* lmcache_objects, const int idx) {
  return lmcache_objects[idx];
}

template <typename ScalarType, bool lmcache_to_engine, EngineKVFormat format,
          typename ObjectPtrs, typename ObjectOffset>
__global__ void multi_layer_block_transfer_kernel(
    ObjectPtrs lmcache_objects, const ObjectOffset object_offset,
    ScalarType** __restrict__ paged_buffer_ptrs,
    const int64_t* engine_block_ids, const int num_blocks_per_object,
    const PageBufferShapeDesc shape_desc, const int lmcache_chunk_size,
    const int skip_prefix_n_blocks, const int total_blocks,
    const int blocks_per_cta, const int tiles_per_block,
    const size_t work_per_tile) {
  if constexpr (format == EngineKVFormat::NL_X_NB_BSV_BSS &&
                sizeof(ScalarType) > 4) {
    return;
  }

  const int k_or_v = (tiles_per_block == 1)
                         ? static_cast<int>(blockIdx.x)
                         : static_cast<int>(blockIdx.x) / tiles_per_block;
  const int layer_idx = static_cast<int>(blockIdx.z);

  const int cta_begin = static_cast<int>(blockIdx.y) * blocks_per_cta;
  const int end_block = (cta_begin + blocks_per_cta < total_blocks)
                            ? (cta_begin + blocks_per_cta)
                            : total_blocks;
  const int first_block =
      (cta_begin > skip_prefix_n_blocks) ? cta_begin : skip_prefix_n_blocks;
  if (first_block >= end_block) {
    return;
  }
  const int n_blk = end_block - first_block;

  ScalarType* paged_buffer_layer_ptr;
  if constexpr (format == EngineKVFormat::NB_NL_TWO_BS_NH_HS ||
                format == EngineKVFormat::NB_NL_TWO_NH_BS_HS) {
    paged_buffer_layer_ptr = paged_buffer_ptrs[0];
  } else {
    paged_buffer_layer_ptr = paged_buffer_ptrs[layer_idx];
  }

  __shared__ ScalarType* s_eng[kMaxBlocksPerCta];
  __shared__ ScalarType* s_lmc[kMaxBlocksPerCta];
  ScalarType* eng_base0 = nullptr;
  ScalarType* lmc_base0 = nullptr;

  auto resolve_ptrs = [&](int flat_b, ScalarType*& eng_out,
                          ScalarType*& lmc_out) {
    const int obj_idx = flat_b / num_blocks_per_object;
    const int block_idx_in_object = flat_b % num_blocks_per_object;
    const int engine_block_idx = static_cast<int>(engine_block_ids[flat_b]);
    eng_out = paged_buffer_layer_ptr +
              calculate_engine_global_offset<ScalarType, format>(
                  k_or_v, engine_block_idx, layer_idx, shape_desc);
    lmc_out = lmcache_object_at<ScalarType>(lmcache_objects, obj_idx) +
              object_offset.template offset<ScalarType, format>(
                  k_or_v, block_idx_in_object * shape_desc.bs, layer_idx,
                  lmcache_chunk_size, shape_desc);
  };

  if (blocks_per_cta == 1) {
    resolve_ptrs(first_block, eng_base0, lmc_base0);
  } else {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < n_blk) {
      resolve_ptrs(first_block + tid, s_eng[tid], s_lmc[tid]);
    }
    __syncthreads();
  }

  // Branch A: Blocked-scale DSA indexer format [BSxvals][BSxscales].
  if constexpr (format == EngineKVFormat::NL_X_NB_BSV_BSS) {
    if constexpr (sizeof(ScalarType) <= 4) {
      const size_t spt = shape_desc.scalars_per_token<ScalarType>();
      constexpr size_t scale_units = 4 / sizeof(ScalarType);
      const size_t val_units = spt - scale_units;
      const int bs = shape_desc.bs;
      const int warp_id = static_cast<int>(threadIdx.x) >> 5;
      const int lane = static_cast<int>(threadIdx.x) & 31;
      for (int t = warp_id; t < bs; t += (kCtaThreads >> 5)) {
        strided_copy<ScalarType, lmcache_to_engine>(
            eng_base0 + static_cast<size_t>(t) * val_units,
            lmc_base0 + static_cast<size_t>(t) * spt, lane, 32, val_units);
      }
      const size_t total_scales = static_cast<size_t>(bs) * scale_units;
      ScalarType* eng_scales = eng_base0 + static_cast<size_t>(bs) * val_units;
      for (size_t s = threadIdx.x; s < total_scales; s += kCtaThreads) {
        const size_t t = s / scale_units;
        const size_t u = s % scale_units;
        copy_pair<ScalarType, lmcache_to_engine>(
            eng_scales + s, lmc_base0 + t * spt + val_units + u);
      }
    }
    return;
  }

  const int tile_idx = (tiles_per_block == 1)
                           ? 0
                           : static_cast<int>(blockIdx.x) % tiles_per_block;
  const size_t sph = shape_desc.scalars_per_head<ScalarType>();
  const size_t spt = shape_desc.scalars_per_token<ScalarType>();
  const size_t block_scalars = static_cast<size_t>(shape_desc.bs) * spt;
  constexpr bool kIsHnd = format_facts(format).is_hnd;

  // Branch B: Contiguous NHD / MLA / single-head HND blocks.
  if (!kIsHnd || shape_desc.nh == 1) {
    if (blocks_per_cta == 1) {
      const size_t tile_start = static_cast<size_t>(tile_idx) * work_per_tile;
      const size_t tile_end = (tile_start + work_per_tile < block_scalars)
                                  ? (tile_start + work_per_tile)
                                  : block_scalars;
      const size_t tile_count =
          (tile_end > tile_start) ? (tile_end - tile_start) : 0;
      strided_copy<ScalarType, lmcache_to_engine>(
          eng_base0 + tile_start, lmc_base0 + tile_start, threadIdx.x,
          kCtaThreads, tile_count);
    } else {
      const uint32_t bs_u32 = static_cast<uint32_t>(block_scalars);
      const uint32_t total_elems = static_cast<uint32_t>(n_blk) * bs_u32;
      for (uint32_t idx = threadIdx.x; idx < total_elems; idx += kCtaThreads) {
        const uint32_t lb = idx / bs_u32;
        const uint32_t el = idx - lb * bs_u32;
        copy_pair<ScalarType, lmcache_to_engine>(s_eng[lb] + el,
                                                 s_lmc[lb] + el);
      }
    }
    return;
  }

  // Branch C: Multi-head HND ([NH, BS, HS] engine vs [BS, NH, HS] LMCache).
  if constexpr (kIsHnd) {
    const int sub_width = compute_hnd_sub_width(sph);
    const int num_groups = kCtaThreads / sub_width;
    const int group_id = static_cast<int>(threadIdx.x) / sub_width;
    const int lane = static_cast<int>(threadIdx.x) & (sub_width - 1);
    const size_t nh = static_cast<size_t>(shape_desc.nh);
    const size_t slices_per_block = static_cast<size_t>(shape_desc.bs) * nh;
    const size_t scalars_per_head_block =
        static_cast<size_t>(shape_desc.bs) * sph;
    auto copy_hnd_slice = [&](ScalarType* eng_b, ScalarType* lmc_b,
                              size_t token_offset, size_t head_idx) {
      strided_copy<ScalarType, lmcache_to_engine>(
          eng_b + head_idx * scalars_per_head_block + token_offset * sph,
          lmc_b + token_offset * spt + head_idx * sph, lane, sub_width, sph);
    };

    if (blocks_per_cta == 1) {
      const size_t slice_start = static_cast<size_t>(tile_idx) * work_per_tile;
      const size_t slice_end = (slice_start + work_per_tile < slices_per_block)
                                   ? (slice_start + work_per_tile)
                                   : slices_per_block;
      for (size_t slice = slice_start + static_cast<size_t>(group_id);
           slice < slice_end; slice += static_cast<size_t>(num_groups)) {
        const size_t token_offset = slice / nh;
        copy_hnd_slice(eng_base0, lmc_base0, token_offset,
                       slice - token_offset * nh);
      }
    } else {
      const uint32_t spb_u32 = static_cast<uint32_t>(slices_per_block);
      const uint32_t nh_u32 = static_cast<uint32_t>(shape_desc.nh);
      const uint32_t total_slices = static_cast<uint32_t>(n_blk) * spb_u32;
      for (uint32_t idx = static_cast<uint32_t>(group_id); idx < total_slices;
           idx += static_cast<uint32_t>(num_groups)) {
        const uint32_t lb = idx / spb_u32;
        const uint32_t slice = idx - lb * spb_u32;
        const uint32_t token_offset = slice / nh_u32;
        copy_hnd_slice(s_eng[lb], s_lmc[lb], token_offset,
                       slice - token_offset * nh_u32);
      }
    }
  }
}

#define LAUNCH_KERNEL(DIRECTION, FORMAT)                                       \
  multi_layer_block_transfer_kernel<ScalarType, DIRECTION, FORMAT>             \
      <<<grid, block, 0, stream>>>(                                            \
          lmcache_objects, object_offset, paged_buffer_ptrs, block_ids_ptr,    \
          num_blocks_per_object, shape_desc, lmcache_chunk_size,               \
          skip_prefix_n_blocks, total_blocks, blocks_per_cta, tiles_per_block, \
          work_per_tile);                                                      \
  C10_CUDA_KERNEL_LAUNCH_CHECK();

#define DISPATCH_FORMAT(DIRECTION)                                    \
  switch (engine_kv_format) {                                         \
    case EngineKVFormat::NB_NL_TWO_BS_NH_HS:                          \
      LAUNCH_KERNEL(DIRECTION, EngineKVFormat::NB_NL_TWO_BS_NH_HS);   \
      break;                                                          \
    case EngineKVFormat::NL_X_TWO_NB_BS_NH_HS:                        \
      LAUNCH_KERNEL(DIRECTION, EngineKVFormat::NL_X_TWO_NB_BS_NH_HS); \
      break;                                                          \
    case EngineKVFormat::NL_X_TWO_NB_NH_BS_HS:                        \
      LAUNCH_KERNEL(DIRECTION, EngineKVFormat::NL_X_TWO_NB_NH_BS_HS); \
      break;                                                          \
    case EngineKVFormat::NL_X_NB_TWO_BS_NH_HS:                        \
      LAUNCH_KERNEL(DIRECTION, EngineKVFormat::NL_X_NB_TWO_BS_NH_HS); \
      break;                                                          \
    case EngineKVFormat::NL_X_NB_TWO_NH_BS_HS:                        \
      LAUNCH_KERNEL(DIRECTION, EngineKVFormat::NL_X_NB_TWO_NH_BS_HS); \
      break;                                                          \
    case EngineKVFormat::NL_X_NB_BS_HS:                               \
      LAUNCH_KERNEL(DIRECTION, EngineKVFormat::NL_X_NB_BS_HS);        \
      break;                                                          \
    case EngineKVFormat::NB_NL_TWO_NH_BS_HS:                          \
      LAUNCH_KERNEL(DIRECTION, EngineKVFormat::NB_NL_TWO_NH_BS_HS);   \
      break;                                                          \
    case EngineKVFormat::NL_X_NB_NH_BS_TWO_HS:                        \
      LAUNCH_KERNEL(DIRECTION, EngineKVFormat::NL_X_NB_NH_BS_TWO_HS); \
      break;                                                          \
    case EngineKVFormat::NL_X_NB_BS_NH_TWO_HS:                        \
      LAUNCH_KERNEL(DIRECTION, EngineKVFormat::NL_X_NB_BS_NH_TWO_HS); \
      break;                                                          \
    case EngineKVFormat::NL_X_NB_NH_BS_CS:                            \
      LAUNCH_KERNEL(DIRECTION, EngineKVFormat::NL_X_NB_NH_BS_CS);     \
      break;                                                          \
    case EngineKVFormat::NL_X_NB_BS_NH_CS:                            \
      LAUNCH_KERNEL(DIRECTION, EngineKVFormat::NL_X_NB_BS_NH_CS);     \
      break;                                                          \
    case EngineKVFormat::NL_X_NB_BS_NH_HS:                            \
      LAUNCH_KERNEL(DIRECTION, EngineKVFormat::NL_X_NB_BS_NH_HS);     \
      break;                                                          \
    case EngineKVFormat::NL_X_NB_BSV_BSS:                             \
      LAUNCH_KERNEL(DIRECTION, EngineKVFormat::NL_X_NB_BSV_BSS);      \
      break;                                                          \
    default:                                                          \
      TORCH_CHECK(false, "Unsupported EngineKVFormat: ",              \
                  static_cast<int>(engine_kv_format));                \
  }

/**
 * Launch the multi-layer block transfer kernel on `stream` for
 * `num_objects` LMCache objects.
 *
 * The caller sets the device guard and resolves `lmcache_objects`. The block
 * count, chunk-size and thread-geometry rules are enforced here, so every
 * launcher shares them.
 */
template <typename ScalarType, typename ObjectPtrs,
          typename ObjectOffset = TwoLTDObjectOffset>
void launch_multi_layer_block_transfer(
    ObjectPtrs lmcache_objects, int num_objects, ScalarType** paged_buffer_ptrs,
    const int64_t* block_ids_ptr, int total_blocks, TransferDirection direction,
    const PageBufferShapeDesc& shape_desc, int lmcache_chunk_size,
    EngineKVFormat engine_kv_format, int skip_prefix_n_blocks,
    cudaStream_t stream, const ObjectOffset object_offset = ObjectOffset{}) {
  // --- Validation ---
  TORCH_CHECK(num_objects >= 1, "Expected at least 1 LMCache object, got ",
              num_objects);
  TORCH_CHECK(total_blocks % num_objects == 0, "block_ids length (",
              total_blocks, ") must be divisible by num_objects (", num_objects,
              ")");
  int num_blocks_per_object = total_blocks / num_objects;

  TORCH_CHECK(num_blocks_per_object * shape_desc.bs == lmcache_chunk_size,
              "blocks_per_object * block_size (",
              num_blocks_per_object * shape_desc.bs,
              ") must equal lmcache_chunk_size (", lmcache_chunk_size, ")");

  // --- Grid and block dimensions ---
  const size_t sph = shape_desc.scalars_per_head<ScalarType>();
  const size_t spt = shape_desc.scalars_per_token<ScalarType>();
  const size_t block_scalars = static_cast<size_t>(shape_desc.bs) * spt;
  const size_t kTileScalars = kTileBytes / sizeof(ScalarType);
  const bool multi_head_hnd =
      format_facts(engine_kv_format).is_hnd && shape_desc.nh > 1;
  const bool blocked_scale =
      (engine_kv_format == EngineKVFormat::NL_X_NB_BSV_BSS);

  int blocks_per_cta = 1;
  int tiles_per_block = 1;
  size_t work_per_tile = block_scalars;

  if (!blocked_scale) {
    size_t total_work = block_scalars;
    size_t pack_unit = block_scalars;
    size_t tile_unit = kTileScalars;
    if (multi_head_hnd) {
      total_work = static_cast<size_t>(shape_desc.bs) * shape_desc.nh;
      pack_unit = total_work * compute_hnd_sub_width(sph);
      tile_unit = std::max<size_t>(1, kTileScalars / std::max<size_t>(sph, 1));
    }
    work_per_tile = total_work;
    if (pack_unit > 0 && pack_unit < static_cast<size_t>(kCtaThreads) &&
        block_scalars < static_cast<size_t>(kCtaThreads)) {
      const int target = static_cast<int>(kTargetScalarsPerCta / pack_unit);
      blocks_per_cta =
          std::min(kMaxBlocksPerCta,
                   std::min(std::max(1, total_blocks), std::max(1, target)));
    } else if (block_scalars > kTileScalars) {
      tiles_per_block =
          static_cast<int>((total_work + tile_unit - 1) / tile_unit);
      work_per_tile = tile_unit;
    }
  }

  dim3 block(kCtaThreads, 1, 1);
  dim3 grid(shape_desc.kv_size * tiles_per_block,
            (total_blocks + blocks_per_cta - 1) / blocks_per_cta,
            shape_desc.nl);

  if (direction == TransferDirection::H2D) {
    DISPATCH_FORMAT(true);
  } else {
    DISPATCH_FORMAT(false);
  }
}

#undef DISPATCH_FORMAT
#undef LAUNCH_KERNEL

/**
 * Transfer-unit (vectorisation width) selection. Calls
 * `fn(TransferUnit<T>{})` with the widest unit T the head row and block stride
 * allow; the callback recovers it with
 * `using ScalarType = typename decltype(transfer_unit)::type;`.
 */
template <typename T>
struct TransferUnit {
  using type = T;
};

template <typename Fn>
void dispatch_by_transfer_unit(const PageBufferShapeDesc& shape_desc,
                               EngineKVFormat engine_kv_format, const Fn& fn) {
  const size_t head_bytes =
      static_cast<size_t>(shape_desc.hs) * shape_desc.element_size;
  const size_t stride_elems =
      shape_desc.block_stride_elems > 0
          ? static_cast<size_t>(shape_desc.block_stride_elems)
          : static_cast<size_t>(shape_desc.bs) * shape_desc.nh * shape_desc.hs;
  const size_t stride_bytes = stride_elems * shape_desc.element_size;

  auto aligned = [&](size_t n) {
    return head_bytes % n == 0 && stride_bytes % n == 0;
  };
  TORCH_CHECK(aligned(sizeof(uint16_t)), "head_bytes (", head_bytes,
              ") and stride_bytes (", stride_bytes, ") must be divisible by 2");

  if (engine_kv_format == EngineKVFormat::NL_X_NB_BSV_BSS) {
    // Per-token fp32 scale requires >= 4-byte transfer units.
    TORCH_CHECK(aligned(sizeof(uint32_t)), "NL_X_NB_BSV_BSS row bytes (",
                head_bytes, ") and stride (", stride_bytes,
                ") must be divisible by 4");
    fn(TransferUnit<uint32_t>{});
    return;
  }

  if (aligned(sizeof(uint4))) {
    fn(TransferUnit<uint4>{});  // 16 bytes per copy
  } else if (aligned(sizeof(uint2))) {
    fn(TransferUnit<uint2>{});  // 8 bytes per copy
  } else if (aligned(sizeof(uint32_t))) {
    fn(TransferUnit<uint32_t>{});  // 4 bytes per copy
  } else {
    fn(TransferUnit<uint16_t>{});  // 2 bytes per copy
  }
}

}  // namespace lmcache_mp
