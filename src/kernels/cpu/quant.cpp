#include "kernels/cpu/quant.h"

#include "core/convert.h"
#include "core/os.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace seppia::kernels::cpu {
namespace {

constexpr int k_q4k_bytes = 144;
constexpr int k_q5k_bytes = 176;
constexpr int k_q6k_bytes = 210;
constexpr int k_iq4xs_bytes = 136;

uint16_t load_u16(const std::byte* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

void unpack_scale_min(const std::byte* q, uint8_t* scale, uint8_t* min) noexcept {
    const auto* b = reinterpret_cast<const uint8_t*>(q);
    for (int j = 0; j < 4; ++j) {
        scale[j] = b[j] & 63u;
        min[j] = b[j + 4] & 63u;
    }
    for (int j = 4; j < 8; ++j) {
        scale[j] = static_cast<uint8_t>((b[j + 4] & 0xFu) | ((b[j - 4] >> 6) << 4));
        min[j] = static_cast<uint8_t>((b[j + 4] >> 4) | ((b[j] >> 6) << 4));
    }
}

int sum_codes(const BlockQ8K& y, const int* q, int sub) noexcept {
    int s = 0;
    for (int l = 0; l < 32; ++l) s += q[l] * y.qs[32 * sub + l];
    return s;
}

float dot_block_q45k(const std::byte* xb, bool has_high, const BlockQ8K& y) noexcept {
    uint8_t scale[8];
    uint8_t min[8];
    unpack_scale_min(xb + 4, scale, min);
    const float d = f16_to_f32(load_u16(xb)) * y.d;
    const float dmin = f16_to_f32(load_u16(xb + 2)) * y.d;
    const auto* qh = reinterpret_cast<const uint8_t*>(xb + 16);
    const auto* qs = reinterpret_cast<const uint8_t*>(xb + (has_high ? 48 : 16));
    int32_t body = 0;
    int32_t mins = 0;
    for (int sub = 0; sub < 8; ++sub) {
        int q[32];
        for (int l = 0; l < 32; ++l) {
            const uint8_t byte = qs[32 * (sub / 2) + l];
            q[l] = (sub & 1) ? (byte >> 4) : (byte & 0xF);
            if (has_high) q[l] |= ((qh[l] >> sub) & 1) << 4;
        }
        body += scale[sub] * sum_codes(y, q, sub);
        mins += min[sub] * (y.bsums[2 * sub] + y.bsums[2 * sub + 1]);
    }
    return d * static_cast<float>(body) - dmin * static_cast<float>(mins);
}

float dot_block_iq4xs(const std::byte* xb, const BlockQ8K& y) noexcept {
    const auto* b = reinterpret_cast<const uint8_t*>(xb);
    const uint16_t sh = load_u16(xb + 2);
    int32_t sum = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        int32_t s = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = b[8 + 16 * ib + j];
            s += k_iq4nl_values[q & 0xF] * y.qs[32 * ib + j] + k_iq4nl_values[q >> 4] * y.qs[32 * ib + 16 + j];
        }
        sum += (ls - 32) * s;
    }
    return f16_to_f32(load_u16(xb)) * y.d * static_cast<float>(sum);
}

float dot_block_q6k(const std::byte* xb, const BlockQ8K& y) noexcept {
    const auto* ql = reinterpret_cast<const uint8_t*>(xb);
    const auto* qh = reinterpret_cast<const uint8_t*>(xb + 128);
    const auto* sc = reinterpret_cast<const int8_t*>(xb + 192);
    const float d = f16_to_f32(load_u16(xb + 208)) * y.d;
    int32_t sum = 0;
    for (int n = 0; n < 2; ++n) {
        for (int l = 0; l < 32; ++l) {
            const int h = qh[32 * n + l];
            const int q0 = ((ql[64 * n + l] & 0xF) | ((h & 3) << 4)) - 32;
            const int q1 = ((ql[64 * n + l + 32] & 0xF) | (((h >> 2) & 3) << 4)) - 32;
            const int q2 = ((ql[64 * n + l] >> 4) | (((h >> 4) & 3) << 4)) - 32;
            const int q3 = ((ql[64 * n + l + 32] >> 4) | (((h >> 6) & 3) << 4)) - 32;
            const int is = 8 * n + l / 16;
            const int8_t* a = y.qs + 128 * n + l;
            sum += sc[is] * q0 * a[0] + sc[is + 2] * q1 * a[32] + sc[is + 4] * q2 * a[64] +
                   sc[is + 6] * q3 * a[96];
        }
    }
    return d * static_cast<float>(sum);
}

}  // namespace

bool supports(ExpertFormat fmt) noexcept {
    return fmt == ExpertFormat::q4_k || fmt == ExpertFormat::q5_k || fmt == ExpertFormat::q6_k ||
           fmt == ExpertFormat::iq4_xs;
}

std::size_t row_bytes(ExpertFormat fmt, int cols) noexcept {
    const auto blocks = static_cast<std::size_t>(cols / k_block_elems);
    switch (fmt) {
        case ExpertFormat::q4_k: return blocks * k_q4k_bytes;
        case ExpertFormat::q5_k: return blocks * k_q5k_bytes;
        case ExpertFormat::q6_k: return blocks * k_q6k_bytes;
        case ExpertFormat::iq4_xs: return blocks * k_iq4xs_bytes;
        default: return 0;
    }
}

bool has_avx2() noexcept {
    static const bool ok = os::cpu_has_avx2_fma();
    return ok;
}

void quantize(const float* x, int n, BlockQ8K* out) noexcept {
    if (has_avx2()) {
        detail::quantize_avx2(x, n, out);
    } else {
        detail::quantize_scalar(x, n, out);
    }
}

void dot(ExpertFormat fmt, const std::byte* row, int cols, const BlockQ8K* const* act, int tokens,
         float* out) noexcept {
    if (has_avx2()) {
        detail::dot_avx2(fmt, row, cols, act, tokens, out);
    } else {
        detail::dot_scalar(fmt, row, cols, act, tokens, out);
    }
}

void dot_group(ExpertFormat fmt, const std::byte* rows, std::size_t row_stride, int cols,
               const BlockQ8K* const* act, int tokens, float* out) noexcept {
    if (has_avx2()) {
        detail::dot_group_avx2(fmt, rows, row_stride, cols, act, tokens, out);
    } else {
        detail::dot_group_scalar(fmt, rows, row_stride, cols, act, tokens, out);
    }
}

bool supports_tiled(ExpertFormat fmt) noexcept {
    return fmt == ExpertFormat::q4_k || fmt == ExpertFormat::iq4_xs;
}

std::size_t tile_bytes(ExpertFormat fmt) noexcept {
    return fmt == ExpertFormat::iq4_xs ? k_tile_iq4xs_bytes : k_tile_q4k_bytes;
}

bool supports_tiled_cols(int cols) noexcept { return cols > 0 && cols % k_block_elems == 0 && cols <= 16 * k_block_elems; }

void dot_tile(ExpertFormat fmt, const std::byte* strip, int cols, const BlockQ8K* const* act,
              int tokens, float* out) noexcept {
    if (!supports_tiled(fmt)) return;
    if (has_avx2()) {
        detail::dot_tile_avx2(fmt, strip, cols, act, tokens, out);
    } else {
        detail::dot_tile_scalar(fmt, strip, cols, act, tokens, out);
    }
}

namespace detail {

void dot_tile_scalar(ExpertFormat fmt, const std::byte* strip, int cols, const BlockQ8K* const* act,
                     int tokens, float* out) noexcept {
    const int blocks = cols / k_block_elems;
    for (int r = 0; r < k_tile_rows; ++r) {
        for (int t = 0; t < tokens; ++t) out[r * tokens + t] = 0.0f;
    }
    const bool iq4 = fmt == ExpertFormat::iq4_xs;
    std::byte block[k_q4k_bytes];
    for (int sb = 0; sb < blocks; ++sb) {
        const std::byte* tile = strip + static_cast<std::size_t>(sb) * tile_bytes(fmt);
        for (int r = 0; r < k_tile_rows; ++r) {
            if (iq4) {
                std::memcpy(block, tile + 2048 + 8 * r, 8);
                const int gid = r & 7;
                const int word_row = r >> 3;
                for (int sub = 0; sub < 8; ++sub) {
                    for (int j = 0; j < 16; ++j) {
                        const std::size_t word = static_cast<std::size_t>(
                            (sub >> 1) * 512 + (gid * 4 + (j >> 2)) * 16 + ((sub & 1) * 2 + word_row) * 4);
                        block[8 + 16 * sub + j] = tile[word + static_cast<std::size_t>(j & 3)];
                    }
                }
                for (int t = 0; t < tokens; ++t) out[r * tokens + t] += dot_block_iq4xs(block, act[t][sb]);
                continue;
            }
            std::memcpy(block, tile + 2048 + 16 * r, 16);
            const int gid = r & 7;
            const int word_row = r >> 3;
            for (int sub = 0; sub < 8; ++sub) {
                for (int e = 0; e < 32; ++e) {
                    const int j = e & 15;
                    const int gth = j >> 2;
                    const std::size_t word = static_cast<std::size_t>((sub >> 1) * 512 + (gid * 4 + gth) * 16 +
                                                                      ((sub & 1) * 2 + word_row) * 4);
                    const auto byte = static_cast<uint8_t>(tile[word + static_cast<std::size_t>(j & 3)]);
                    const uint8_t nib = e < 16 ? (byte & 0xF) : (byte >> 4);
                    auto& dst = reinterpret_cast<uint8_t&>(block[16 + 32 * (sub >> 1) + e]);
                    dst = (sub & 1) ? static_cast<uint8_t>((dst & 0x0F) | (nib << 4))
                                    : static_cast<uint8_t>((dst & 0xF0) | nib);
                }
            }
            for (int t = 0; t < tokens; ++t) {
                out[r * tokens + t] += dot_block_q45k(block, false, act[t][sb]);
            }
        }
    }
}

void quantize_scalar(const float* x, int n, BlockQ8K* out) noexcept {
    for (int b = 0; b < n / k_block_elems; ++b) {
        const float* xb = x + static_cast<std::size_t>(b) * k_block_elems;
        BlockQ8K& y = out[b];
        float amax = 0.0f;
        for (int j = 0; j < k_block_elems; ++j) amax = std::max(amax, std::fabs(xb[j]));
        if (amax == 0.0f) {
            std::memset(&y, 0, sizeof(y));
            continue;
        }
        const float iscale = 127.0f / amax;
        for (int j = 0; j < k_block_elems; ++j) {
            const int v = static_cast<int>(std::nearbyint(iscale * xb[j]));
            y.qs[j] = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
        for (int g = 0; g < k_block_elems / 16; ++g) {
            int s = 0;
            for (int i = 0; i < 16; ++i) s += y.qs[16 * g + i];
            y.bsums[g] = static_cast<int16_t>(s);
        }
        y.d = amax / 127.0f;
    }
}

void dot_scalar(ExpertFormat fmt, const std::byte* row, int cols, const BlockQ8K* const* act,
                int tokens, float* out) noexcept {
    const int blocks = cols / k_block_elems;
    const std::size_t bb = row_bytes(fmt, k_block_elems);
    for (int t = 0; t < tokens; ++t) {
        float acc = 0.0f;
        for (int i = 0; i < blocks; ++i) {
            const std::byte* xb = row + static_cast<std::size_t>(i) * bb;
            acc += fmt == ExpertFormat::q6_k     ? dot_block_q6k(xb, act[t][i])
                   : fmt == ExpertFormat::iq4_xs ? dot_block_iq4xs(xb, act[t][i])
                                                 : dot_block_q45k(xb, fmt == ExpertFormat::q5_k, act[t][i]);
        }
        out[t] = acc;
    }
}

void dot_group_scalar(ExpertFormat fmt, const std::byte* rows, std::size_t row_stride, int cols,
                      const BlockQ8K* const* act, int tokens, float* out) noexcept {
    for (int r = 0; r < k_row_group; ++r) {
        dot_scalar(fmt, rows + static_cast<std::size_t>(r) * row_stride, cols, act, tokens,
                   out + static_cast<std::ptrdiff_t>(r) * tokens);
    }
}

}  // namespace detail

}  // namespace seppia::kernels::cpu
