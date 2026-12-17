#pragma once

#include "kernels/moe/cache.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe::handoff {

inline constexpr int k_ctl_words = 4;
inline constexpr int k_max_tokens = 8;
inline constexpr int k_max_gpu_fills = 4;
inline constexpr uint32_t k_error_timeout = 1u;
inline constexpr uint32_t k_error_status = 2u;
inline constexpr int k_error_flags = 0;
inline constexpr int k_error_timeouts = 1;
inline constexpr int k_error_bad_status = 2;
inline constexpr int k_error_first_layer = 3;
inline constexpr int k_error_words = 4;

inline constexpr uint32_t k_admit_window = 64;

struct Channel {
    std::byte* mailbox = nullptr;
    uint32_t* ctl = nullptr;
    uint32_t* miss_stamp = nullptr;
    uint32_t* error = nullptr;
    int hidden = 0;
    int experts = 0;
    bool promote = true;
    int gpu_fills = 0;
    int prefetch = 0;
    long long timeout_ns = 2000000000LL;

    bool active() const noexcept { return mailbox != nullptr && ctl != nullptr; }
};

std::size_t miss_stamp_bytes(int layers, int experts) noexcept;

void publish(const cache::Table& t, int layer, const int32_t* top_idx, const float* top_wts,
             const uint16_t* x_bf16, int tokens, int top_k, int32_t* gpu_idx, float* gpu_wts,
             int32_t* split_idx, const Channel& ch, cudaStream_t stream,
             bool defer_prefetched = false);

void prefetch(const cache::Table& t, const int32_t* pred_idx, const float* pred_wts, int tokens,
              int top_k, int max_fills, cudaStream_t stream);

void collect(const Channel& ch, int tokens, float* rows, std::size_t row_stride_elems,
             cudaStream_t stream);

}  // namespace seppia::kernels::moe::handoff
