#pragma once

#include "kernels/common/expert_types.h"
#include "kernels/cpu/mailbox.h"

#include <cstddef>

namespace seppia::kernels::cpu {

bool supports(ExpertFormat fmt) noexcept;
std::size_t row_bytes(ExpertFormat fmt, int cols) noexcept;
bool has_avx2() noexcept;

void quantize(const float* x, int n, BlockQ8K* out) noexcept;
void dot(ExpertFormat fmt, const std::byte* row, int cols, const BlockQ8K* const* act, int tokens,
         float* out) noexcept;

inline constexpr int k_tile_rows = 16;
inline constexpr std::size_t k_tile_q4k_bytes = 2304;
bool supports_tiled(ExpertFormat fmt) noexcept;
bool supports_tiled_cols(int cols) noexcept;
void dot_tile(ExpertFormat fmt, const std::byte* strip, int cols, const BlockQ8K* const* act,
              int tokens, float* out) noexcept;

namespace detail {

void quantize_scalar(const float* x, int n, BlockQ8K* out) noexcept;
void dot_scalar(ExpertFormat fmt, const std::byte* row, int cols, const BlockQ8K* const* act,
                int tokens, float* out) noexcept;
void quantize_avx2(const float* x, int n, BlockQ8K* out) noexcept;
void dot_avx2(ExpertFormat fmt, const std::byte* row, int cols, const BlockQ8K* const* act,
              int tokens, float* out) noexcept;
void dot_tile_scalar(const std::byte* strip, int cols, const BlockQ8K* const* act, int tokens,
                     float* out) noexcept;
void dot_tile_avx2(const std::byte* strip, int cols, const BlockQ8K* const* act, int tokens,
                   float* out) noexcept;

}  // namespace detail

}  // namespace seppia::kernels::cpu
