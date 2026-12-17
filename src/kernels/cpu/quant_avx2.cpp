#include "kernels/cpu/quant.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)

#include <immintrin.h>

#include <cstdint>
#include <cstring>

namespace seppia::kernels::cpu::detail {
namespace {

constexpr int k_pass_tokens = 4;

alignas(32) constexpr uint8_t k_q6_scale_pick[4][32] = {
    {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3},
    {4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7},
    {8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11,
     10, 11, 10, 11},
    {12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15,
     14, 15, 14, 15, 14, 15, 14, 15},
};

inline __m256i load256(const void* p) noexcept {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}

inline float half(const std::byte* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return _cvtsh_ss(v);
}

inline float hsum_ps(__m256 v) noexcept {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

inline int hsum_epi32(__m256i v) noexcept {
    __m128i r = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4E));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xB1));
    return _mm_cvtsi128_si32(r);
}

inline __m128i unpack_scale_min(const std::byte* q) noexcept {
    uint32_t u[4];
    std::memcpy(u, q, 12);
    constexpr uint32_t k_low6 = 0x3F3F3F3Fu;
    constexpr uint32_t k_low4 = 0x0F0F0F0Fu;
    constexpr uint32_t k_low2 = 0x03030303u;
    u[3] = ((u[2] >> 4) & k_low4) | (((u[1] >> 6) & k_low2) << 4);
    const uint32_t min_lo = u[1] & k_low6;
    u[1] = (u[2] & k_low4) | (((u[0] >> 6) & k_low2) << 4);
    u[2] = min_lo;
    u[0] &= k_low6;
    return _mm_set_epi32(static_cast<int>(u[3]), static_cast<int>(u[2]), static_cast<int>(u[1]),
                         static_cast<int>(u[0]));
}

template <bool k_high>
struct BlockQ45 {
    static constexpr std::size_t k_bytes = k_high ? 176 : 144;

    template <int NT>
    static void accumulate(const std::byte* xb, const BlockQ8K* const* act, int i,
                           __m256 (&acc)[NT]) noexcept {
        constexpr std::size_t k_qs = k_high ? 48 : 16;
        const __m256i m4 = _mm256_set1_epi8(0x0F);
        const __m256i sm16 = _mm256_cvtepu8_epi16(unpack_scale_min(xb + 4));
        alignas(32) int16_t sm[16];
        _mm256_store_si256(reinterpret_cast<__m256i*>(sm), sm16);
        const __m128i min16 = _mm256_extracti128_si256(sm16, 1);
        const float dx = half(xb);
        const float mx = half(xb + 2);
        __m256i hb = _mm256_setzero_si256();
        if constexpr (k_high) hb = load256(xb + 16);
        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();
        for (int g = 0; g < 4; ++g) {
            const __m256i q = load256(xb + k_qs + 32 * g);
            for (int h = 0; h < 2; ++h) {
                const int k = 2 * g + h;
                __m256i w = _mm256_and_si256(h ? _mm256_srli_epi16(q, 4) : q, m4);
                if constexpr (k_high) {
                    const __m256i bit = _mm256_set1_epi8(static_cast<char>(1u << k));
                    const __m256i set = _mm256_cmpeq_epi8(_mm256_and_si256(hb, bit), bit);
                    w = _mm256_or_si256(w, _mm256_and_si256(set, _mm256_set1_epi8(16)));
                }
                const __m256i scale = _mm256_set1_epi16(sm[k]);
                for (int t = 0; t < NT; ++t) {
                    const __m256i p = _mm256_maddubs_epi16(w, load256(act[t][i].qs + 32 * k));
                    s[t] = _mm256_add_epi32(s[t], _mm256_madd_epi16(p, scale));
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            const BlockQ8K& y = act[t][i];
            const __m128i bs = _mm_hadd_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y.bsums)),
                                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(y.bsums + 8)));
            const __m256 mins = _mm256_cvtepi32_ps(_mm256_zextsi128_si256(_mm_madd_epi16(bs, min16)));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y.d), _mm256_cvtepi32_ps(s[t]), acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(-mx * y.d), mins, acc[t]);
        }
    }
};

struct BlockQ6 {
    static constexpr std::size_t k_bytes = 210;

    template <int NT>
    static void accumulate(const std::byte* xb, const BlockQ8K* const* act, int i,
                           __m256 (&acc)[NT]) noexcept {
        const __m256i m4 = _mm256_set1_epi8(0x0F);
        const __m256i m2 = _mm256_set1_epi8(0x03);
        const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 192)));
        const __m256i sc_pair[2] = {_mm256_permute2x128_si256(sc16, sc16, 0x00),
                                    _mm256_permute2x128_si256(sc16, sc16, 0x11)};
        const float dx = half(xb + 208);
        __m256i s[NT];
        for (int t = 0; t < NT; ++t) {
            const __m256i corr = _mm256_madd_epi16(load256(act[t][i].bsums), sc16);
            s[t] = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(corr, 5));
        }
        for (int n = 0; n < 2; ++n) {
            const __m256i h = load256(xb + 128 + 32 * n);
            const __m256i l1 = load256(xb + 64 * n);
            const __m256i l2 = load256(xb + 64 * n + 32);
            for (int j = 0; j < 4; ++j) {
                const int k = 4 * n + j;
                const __m256i lo = (j & 1) ? l2 : l1;
                const __m256i nib = _mm256_and_si256(j >= 2 ? _mm256_srli_epi16(lo, 4) : lo, m4);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(h, 2 * j), m2);
                const __m256i w = _mm256_or_si256(nib, _mm256_slli_epi16(hi, 4));
                const __m256i scale = _mm256_shuffle_epi8(
                    sc_pair[k >> 2], load256(k_q6_scale_pick[k & 3]));
                for (int t = 0; t < NT; ++t) {
                    const __m256i p = _mm256_maddubs_epi16(w, load256(act[t][i].qs + 32 * k));
                    s[t] = _mm256_add_epi32(s[t], _mm256_madd_epi16(p, scale));
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * act[t][i].d), _mm256_cvtepi32_ps(s[t]), acc[t]);
        }
    }
};

inline __m256i iq4nl_lut() noexcept {
    return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_iq4nl_values)));
}

inline __m128i iq4xs_scales16(const std::byte* hdr) noexcept {
    uint16_t sh = 0;
    uint32_t sl = 0;
    std::memcpy(&sh, hdr + 2, 2);
    std::memcpy(&sl, hdr + 4, 4);
    const __m256i lo = _mm256_and_si256(
        _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(sl)), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)),
        _mm256_set1_epi32(0xF));
    const __m256i hi = _mm256_and_si256(
        _mm256_srlv_epi32(_mm256_set1_epi32(sh), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
        _mm256_set1_epi32(3));
    const __m256i ls = _mm256_sub_epi32(_mm256_or_si256(lo, _mm256_slli_epi32(hi, 4)), _mm256_set1_epi32(32));
    return _mm_packs_epi32(_mm256_castsi256_si128(ls), _mm256_extracti128_si256(ls, 1));
}

inline __m256i dot_i8_pairs(__m256i w, __m256i a) noexcept {
    return _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(a, w));
}

struct BlockIq4xs {
    static constexpr std::size_t k_bytes = 136;

    template <int NT>
    static void accumulate(const std::byte* xb, const BlockQ8K* const* act, int i,
                           __m256 (&acc)[NT]) noexcept {
        const __m128i m4 = _mm_set1_epi8(0x0F);
        const __m256i lut = iq4nl_lut();
        alignas(16) int16_t ls[8];
        _mm_store_si128(reinterpret_cast<__m128i*>(ls), iq4xs_scales16(xb));
        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();
        for (int ib = 0; ib < 8; ++ib) {
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 8 + 16 * ib));
            const __m256i nib = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q, 4), m4), _mm_and_si128(q, m4));
            const __m256i w = _mm256_shuffle_epi8(lut, nib);
            const __m256i scale = _mm256_set1_epi16(ls[ib]);
            for (int t = 0; t < NT; ++t) {
                const __m256i p = dot_i8_pairs(w, load256(act[t][i].qs + 32 * ib));
                s[t] = _mm256_add_epi32(s[t], _mm256_madd_epi16(p, scale));
            }
        }
        const float dx = half(xb);
        for (int t = 0; t < NT; ++t) {
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * act[t][i].d), _mm256_cvtepi32_ps(s[t]), acc[t]);
        }
    }
};

inline __m128 hsum4_ps(__m256 a, __m256 b, __m256 c, __m256 d) noexcept {
    const __m256 abcd = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d));
    return _mm_add_ps(_mm256_castps256_ps128(abcd), _mm256_extractf128_ps(abcd, 1));
}

template <class Block, int NR, int NT>
void dot_rows_pass(const std::byte* rows, std::size_t row_stride, int blocks,
                   const BlockQ8K* const* act, float* out, int out_stride) noexcept {
    __m256 acc[NR][NT];
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) acc[r][t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < blocks; ++i) {
        for (int r = 0; r < NR; ++r) {
            Block::template accumulate<NT>(rows + static_cast<std::size_t>(r) * row_stride +
                                               static_cast<std::size_t>(i) * Block::k_bytes,
                                           act, i, acc[r]);
        }
    }
    if constexpr (NR == k_row_group) {
        for (int t = 0; t < NT; ++t) {
            alignas(16) float sums[k_row_group];
            _mm_store_ps(sums, hsum4_ps(acc[0][t], acc[1][t], acc[2][t], acc[3][t]));
            for (int r = 0; r < NR; ++r) out[r * out_stride + t] = sums[r];
        }
    } else {
        for (int r = 0; r < NR; ++r) {
            for (int t = 0; t < NT; ++t) out[r * out_stride + t] = hsum_ps(acc[r][t]);
        }
    }
}

constexpr int k_max_tile_blocks = 16;

template <int NT>
void fill_lane_act(const BlockQ8K* const* act, int blocks,
                   int8_t (&lane_act)[NT][k_max_tile_blocks][4][2][2][32]) noexcept {
    for (int t = 0; t < NT; ++t) {
        for (int i = 0; i < blocks; ++i) {
            for (int g = 0; g < 4; ++g) {
                const __m256i x0 = load256(act[t][i].qs + 64 * g);
                const __m256i x1 = load256(act[t][i].qs + 64 * g + 32);
                const __m256i lo = _mm256_permute2x128_si256(x0, x1, 0x20);
                const __m256i hi = _mm256_permute2x128_si256(x0, x1, 0x31);
                _mm256_store_si256(reinterpret_cast<__m256i*>(lane_act[t][i][g][0][0]), lo);
                _mm256_store_si256(reinterpret_cast<__m256i*>(lane_act[t][i][g][0][1]), _mm256_abs_epi8(lo));
                _mm256_store_si256(reinterpret_cast<__m256i*>(lane_act[t][i][g][1][0]), hi);
                _mm256_store_si256(reinterpret_cast<__m256i*>(lane_act[t][i][g][1][1]), _mm256_abs_epi8(hi));
            }
        }
    }
}

inline __m256i dot_i8_abs(__m256i w, const int8_t (&a)[2][32]) noexcept {
    return _mm256_maddubs_epi16(load256(a[1]), _mm256_sign_epi8(w, load256(a[0])));
}

template <int NT>
void dot_tile_iq4xs(const std::byte* strip, int blocks, const BlockQ8K* const* act, float* out) noexcept {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i lut = iq4nl_lut();
    alignas(32) int8_t lane_act[NT][k_max_tile_blocks][4][2][2][32];
    fill_lane_act<NT>(act, blocks, lane_act);
    __m256 acc[k_tile_rows][NT];
    for (int r = 0; r < k_tile_rows; ++r) {
        for (int t = 0; t < NT; ++t) acc[r][t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < blocks; ++i) {
        const std::byte* tile = strip + static_cast<std::size_t>(i) * k_tile_iq4xs_bytes;
        for (int p = 0; p < k_tile_rows / 2; ++p) {
            __m256i scales[2];
            float dx[2];
            for (int r = 0; r < 2; ++r) {
                const std::byte* hdr = tile + 2048 + 8 * (p + 8 * r);
                scales[r] = _mm256_broadcastsi128_si256(iq4xs_scales16(hdr));
                dx[r] = half(hdr);
            }
            __m256i s[2][NT];
            for (int r = 0; r < 2; ++r) {
                for (int t = 0; t < NT; ++t) s[r][t] = _mm256_setzero_si256();
            }
            for (int g = 0; g < 4; ++g) {
                const std::byte* q = tile + 512 * g + 64 * p;
                const __m256i a = _mm256_permutevar8x32_epi32(load256(q), order);
                const __m256i b = _mm256_permutevar8x32_epi32(load256(q + 32), order);
                const __m256i rows[2] = {_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b)};
                const __m256i pick = load256(k_q6_scale_pick[g]);
                for (int r = 0; r < 2; ++r) {
                    const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(rows[r], m4));
                    const __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(rows[r], 4), m4));
                    const __m256i scale = _mm256_shuffle_epi8(scales[r], pick);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i plo = dot_i8_abs(lo, lane_act[t][i][g][0]);
                        const __m256i phi = dot_i8_abs(hi, lane_act[t][i][g][1]);
                        s[r][t] = _mm256_add_epi32(s[r][t], _mm256_add_epi32(_mm256_madd_epi16(plo, scale),
                                                                             _mm256_madd_epi16(phi, scale)));
                    }
                }
            }
            for (int r = 0; r < 2; ++r) {
                const int row = p + 8 * r;
                for (int t = 0; t < NT; ++t) {
                    acc[row][t] = _mm256_fmadd_ps(_mm256_set1_ps(dx[r] * act[t][i].d),
                                                  _mm256_cvtepi32_ps(s[r][t]), acc[row][t]);
                }
            }
        }
    }
    for (int r = 0; r < k_tile_rows; ++r) {
        for (int t = 0; t < NT; ++t) out[r * NT + t] = hsum_ps(acc[r][t]);
    }
}

template <int NT>
void dot_tile_q4k(const std::byte* strip, int blocks, const BlockQ8K* const* act, float* out) noexcept {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    alignas(32) int8_t lane_act[NT][k_max_tile_blocks][4][2][32];
    for (int t = 0; t < NT; ++t) {
        for (int i = 0; i < blocks; ++i) {
            for (int g = 0; g < 4; ++g) {
                const __m256i x0 = load256(act[t][i].qs + 64 * g);
                const __m256i x1 = load256(act[t][i].qs + 64 * g + 32);
                _mm256_store_si256(reinterpret_cast<__m256i*>(lane_act[t][i][g][0]),
                                   _mm256_permute2x128_si256(x0, x1, 0x20));
                _mm256_store_si256(reinterpret_cast<__m256i*>(lane_act[t][i][g][1]),
                                   _mm256_permute2x128_si256(x0, x1, 0x31));
            }
        }
    }
    __m256 acc[k_tile_rows][NT];
    for (int r = 0; r < k_tile_rows; ++r) {
        for (int t = 0; t < NT; ++t) acc[r][t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < blocks; ++i) {
        const std::byte* tile = strip + static_cast<std::size_t>(i) * k_tile_q4k_bytes;
        __m128i bs[NT];
        for (int t = 0; t < NT; ++t) {
            const BlockQ8K& y = act[t][i];
            bs[t] = _mm_hadd_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y.bsums)),
                                   _mm_loadu_si128(reinterpret_cast<const __m128i*>(y.bsums + 8)));
        }
        for (int p = 0; p < k_tile_rows / 2; ++p) {
            __m256i scales[2];
            __m128i min16[2];
            float dx[2];
            float mx[2];
            for (int r = 0; r < 2; ++r) {
                const std::byte* hdr = tile + 2048 + 16 * (p + 8 * r);
                const __m256i sm16 = _mm256_cvtepu8_epi16(unpack_scale_min(hdr + 4));
                scales[r] = _mm256_permute2x128_si256(sm16, sm16, 0x00);
                min16[r] = _mm256_extracti128_si256(sm16, 1);
                dx[r] = half(hdr);
                mx[r] = half(hdr + 2);
            }
            __m256i s[2][NT];
            for (int r = 0; r < 2; ++r) {
                for (int t = 0; t < NT; ++t) s[r][t] = _mm256_setzero_si256();
            }
            for (int g = 0; g < 4; ++g) {
                const std::byte* q = tile + 512 * g + 64 * p;
                const __m256i a = _mm256_permutevar8x32_epi32(load256(q), order);
                const __m256i b = _mm256_permutevar8x32_epi32(load256(q + 32), order);
                const __m256i rows[2] = {_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b)};
                const __m256i pick = load256(k_q6_scale_pick[g]);
                for (int r = 0; r < 2; ++r) {
                    const __m256i lo = _mm256_and_si256(rows[r], m4);
                    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(rows[r], 4), m4);
                    const __m256i scale = _mm256_shuffle_epi8(scales[r], pick);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i p16 = _mm256_add_epi16(
                            _mm256_maddubs_epi16(lo, load256(lane_act[t][i][g][0])),
                            _mm256_maddubs_epi16(hi, load256(lane_act[t][i][g][1])));
                        s[r][t] = _mm256_add_epi32(s[r][t], _mm256_madd_epi16(p16, scale));
                    }
                }
            }
            for (int r = 0; r < 2; ++r) {
                const int row = p + 8 * r;
                for (int t = 0; t < NT; ++t) {
                    const float yd = act[t][i].d;
                    const __m256 mins = _mm256_cvtepi32_ps(_mm256_zextsi128_si256(_mm_madd_epi16(bs[t], min16[r])));
                    const __m256 v = _mm256_fmadd_ps(_mm256_set1_ps(dx[r] * yd), _mm256_cvtepi32_ps(s[r][t]), acc[row][t]);
                    acc[row][t] = _mm256_fmadd_ps(_mm256_set1_ps(-mx[r] * yd), mins, v);
                }
            }
        }
    }
    for (int r = 0; r < k_tile_rows; ++r) {
        for (int t = 0; t < NT; ++t) out[r * NT + t] = hsum_ps(acc[r][t]);
    }
}

template <int NT>
void dot_pass(ExpertFormat fmt, const std::byte* row, int blocks, const BlockQ8K* const* act,
              float* out) noexcept {
    switch (fmt) {
        case ExpertFormat::q4_k: dot_rows_pass<BlockQ45<false>, 1, NT>(row, 0, blocks, act, out, 0); return;
        case ExpertFormat::q5_k: dot_rows_pass<BlockQ45<true>, 1, NT>(row, 0, blocks, act, out, 0); return;
        case ExpertFormat::q6_k: dot_rows_pass<BlockQ6, 1, NT>(row, 0, blocks, act, out, 0); return;
        case ExpertFormat::iq4_xs: dot_rows_pass<BlockIq4xs, 1, NT>(row, 0, blocks, act, out, 0); return;
        default: return;
    }
}

template <int NT>
void dot_group_pass(ExpertFormat fmt, const std::byte* rows, std::size_t row_stride, int blocks,
                    const BlockQ8K* const* act, float* out, int out_stride) noexcept {
    constexpr int k_nr = k_row_group;
    switch (fmt) {
        case ExpertFormat::q4_k:
            dot_rows_pass<BlockQ45<false>, k_nr, NT>(rows, row_stride, blocks, act, out, out_stride);
            return;
        case ExpertFormat::q5_k:
            dot_rows_pass<BlockQ45<true>, k_nr, NT>(rows, row_stride, blocks, act, out, out_stride);
            return;
        case ExpertFormat::q6_k:
            dot_rows_pass<BlockQ6, k_nr, NT>(rows, row_stride, blocks, act, out, out_stride);
            return;
        case ExpertFormat::iq4_xs:
            dot_rows_pass<BlockIq4xs, k_nr, NT>(rows, row_stride, blocks, act, out, out_stride);
            return;
        default: return;
    }
}

}  // namespace

void dot_group_avx2(ExpertFormat fmt, const std::byte* rows, std::size_t row_stride, int cols,
                    const BlockQ8K* const* act, int tokens, float* out) noexcept {
    constexpr int k_group_pass_tokens = 2;
    const int blocks = cols / k_block_elems;
    for (int t0 = 0; t0 < tokens; t0 += k_group_pass_tokens) {
        if (tokens - t0 == 1) {
            dot_group_pass<1>(fmt, rows, row_stride, blocks, act + t0, out + t0, tokens);
        } else {
            dot_group_pass<2>(fmt, rows, row_stride, blocks, act + t0, out + t0, tokens);
        }
    }
}

void dot_avx2(ExpertFormat fmt, const std::byte* row, int cols, const BlockQ8K* const* act,
              int tokens, float* out) noexcept {
    const int blocks = cols / k_block_elems;
    for (int t0 = 0; t0 < tokens; t0 += k_pass_tokens) {
        switch (tokens - t0 < k_pass_tokens ? tokens - t0 : k_pass_tokens) {
            case 1: dot_pass<1>(fmt, row, blocks, act + t0, out + t0); break;
            case 2: dot_pass<2>(fmt, row, blocks, act + t0, out + t0); break;
            case 3: dot_pass<3>(fmt, row, blocks, act + t0, out + t0); break;
            default: dot_pass<4>(fmt, row, blocks, act + t0, out + t0); break;
        }
    }
}

void dot_tile_avx2(ExpertFormat fmt, const std::byte* strip, int cols, const BlockQ8K* const* act,
                   int tokens, float* out) noexcept {
    constexpr int k_tile_pass_tokens = 2;
    if (fmt != ExpertFormat::q4_k && fmt != ExpertFormat::iq4_xs) return;
    const bool iq4 = fmt == ExpertFormat::iq4_xs;
    const int blocks = cols / k_block_elems;
    float part[k_tile_rows * k_tile_pass_tokens];
    for (int t0 = 0; t0 < tokens; t0 += k_tile_pass_tokens) {
        const int nt = tokens - t0 < k_tile_pass_tokens ? tokens - t0 : k_tile_pass_tokens;
        if (nt == 1) {
            iq4 ? dot_tile_iq4xs<1>(strip, blocks, act + t0, part) : dot_tile_q4k<1>(strip, blocks, act + t0, part);
        } else {
            iq4 ? dot_tile_iq4xs<2>(strip, blocks, act + t0, part) : dot_tile_q4k<2>(strip, blocks, act + t0, part);
        }
        for (int r = 0; r < k_tile_rows; ++r) {
            for (int t = 0; t < nt; ++t) out[r * tokens + t0 + t] = part[r * nt + t];
        }
    }
}

void quantize_avx2(const float* x, int n, BlockQ8K* out) noexcept {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < n / k_block_elems; ++b) {
        const float* xb = x + static_cast<std::size_t>(b) * k_block_elems;
        BlockQ8K& y = out[b];
        __m256 vmax = _mm256_setzero_ps();
        for (int j = 0; j < k_block_elems; j += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign, _mm256_loadu_ps(xb + j)));
        }
        __m128 m = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_movehdup_ps(m));
        const float amax = _mm_cvtss_f32(m);
        if (amax == 0.0f) {
            std::memset(&y, 0, sizeof(y));
            continue;
        }
        const __m256 iscale = _mm256_set1_ps(127.0f / amax);
        for (int g = 0; g < k_block_elems / 32; ++g) {
            __m256i v[4];
            for (int u = 0; u < 4; ++u) {
                v[u] = _mm256_cvtps_epi32(_mm256_mul_ps(iscale, _mm256_loadu_ps(xb + 32 * g + 8 * u)));
            }
            y.bsums[2 * g] = static_cast<int16_t>(hsum_epi32(_mm256_add_epi32(v[0], v[1])));
            y.bsums[2 * g + 1] = static_cast<int16_t>(hsum_epi32(_mm256_add_epi32(v[2], v[3])));
            const __m256i p16 = _mm256_packs_epi32(v[0], v[1]);
            const __m256i p16b = _mm256_packs_epi32(v[2], v[3]);
            const __m256i p8 = _mm256_packs_epi16(p16, p16b);
            const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y.qs + 32 * g),
                                _mm256_permutevar8x32_epi32(p8, order));
        }
        y.d = amax / 127.0f;
    }
}

}  // namespace seppia::kernels::cpu::detail

#else

namespace seppia::kernels::cpu::detail {

void dot_avx2(ExpertFormat fmt, const std::byte* row, int cols, const BlockQ8K* const* act,
              int tokens, float* out) noexcept {
    dot_scalar(fmt, row, cols, act, tokens, out);
}

void quantize_avx2(const float* x, int n, BlockQ8K* out) noexcept { quantize_scalar(x, n, out); }

void dot_group_avx2(ExpertFormat fmt, const std::byte* rows, std::size_t row_stride, int cols,
                    const BlockQ8K* const* act, int tokens, float* out) noexcept {
    dot_group_scalar(fmt, rows, row_stride, cols, act, tokens, out);
}

void dot_tile_avx2(ExpertFormat fmt, const std::byte* strip, int cols, const BlockQ8K* const* act,
                   int tokens, float* out) noexcept {
    dot_tile_scalar(fmt, strip, cols, act, tokens, out);
}

}  // namespace seppia::kernels::cpu::detail

#endif
