// cpu_expert_bench: CPU-only microbenchmarks for a Seppia CPU expert path on the Ryzen 7 5800X (AVX2+FMA+F16C, no AVX-512).
//
// What it measures (all synthetic data with the exact GGUF block layouts of the UD-Q4_K_XL experts):
//   dram   : read bandwidth (AVX2 loads) on a thread list.
//   check  : the AVX2 q4_K / q5_K / q6_K x q8_K dots against a scalar integer reference and a float reference.
//   layer  : one MoE layer's CPU experts (m experts, nt tokens) as the pool would run it: wake on an epoch store,
//            gate/up rows split across threads, one spin barrier, down rows split by output row (no reduction),
//            done counter. Modes: cold (experts drawn from a multi-GiB arena), hot (same experts), pf (the next layer's
//            experts prefetched into L3 during the simulated GPU gap: the 100%-recall upper bound of an L3 prefetch).
//   sync   : handoff latencies: spin ping-pong, fork-join of an empty job, futex wake, MWAITX wake.
// Build: g++ -O3 -march=znver3 -mmwaitx -std=c++20 -pthread cpu_expert_bench.cpp -o cpu_expert_bench
// Run it under nice 10; see run_bench.sh.
#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <x86intrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int QK = 256;
constexpr int HID = 2048;
constexpr int FF = 512;
constexpr int MAXT = 8;
bool g_v2 = std::getenv("KV1") == nullptr;

struct alignas(4) BlockQ8K {
    float d;
    int8_t qs[QK];
    int16_t bsums[QK / 16];
};
static_assert(sizeof(BlockQ8K) == 292);

enum Fmt { Q4K = 12, Q5K = 13, Q6K = 14 };
constexpr size_t blk_bytes(int f) { return f == Q4K ? 144 : f == Q5K ? 176 : 210; }

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void pin_to(int cpu) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}

std::vector<int> parse_cpus(const std::string& s) {
    std::vector<int> v;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        std::string part = s.substr(i, j - i);
        size_t dash = part.find('-');
        if (dash == std::string::npos) {
            v.push_back(std::stoi(part));
        } else {
            for (int c = std::stoi(part.substr(0, dash)); c <= std::stoi(part.substr(dash + 1)); ++c) v.push_back(c);
        }
        i = j + 1;
    }
    return v;
}

void* alloc_huge(size_t bytes) {
    const size_t al = size_t{2} << 20;
    bytes = (bytes + al - 1) / al * al;
    void* raw = mmap(nullptr, bytes + al, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        std::perror("mmap");
        std::exit(1);
    }
    auto p = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + al - 1) / al * al);
    madvise(p, bytes, MADV_HUGEPAGE);
    return p;
}

inline float h2f(uint16_t h) { return _cvtsh_ss(h); }
inline uint16_t f2h(float f) { return _cvtss_sh(f, 0); }

inline float hsum8(__m256 v) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
inline int hsum_i32_8(__m256i v) {
    __m128i r = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4e));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xb1));
    return _mm_cvtsi128_si32(r);
}

// K-quant 6-bit scale/min unpack (ggml get_scale_min_k4) for the 8 sub-blocks of a q4_K / q5_K super-block.
inline void unpack_sm(const uint8_t* q, uint8_t* sc, uint8_t* mn) {
    for (int j = 0; j < 4; ++j) {
        sc[j] = q[j] & 63;
        mn[j] = q[j + 4] & 63;
    }
    for (int j = 4; j < 8; ++j) {
        sc[j] = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        mn[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// The ggml utmp trick: 12 scale bytes -> 8 six-bit scales (bytes 0..7) and 8 six-bit mins (bytes 8..15) in 6 ALU ops.
inline __m128i unpack_sm_v(const uint8_t* q) {
    uint32_t u[4];
    std::memcpy(u, q, 12);
    const uint32_t k1 = 0x3f3f3f3f, k2 = 0x0f0f0f0f, k3 = 0x03030303;
    u[3] = ((u[2] >> 4) & k2) | (((u[1] >> 6) & k3) << 4);
    const uint32_t a = u[1] & k1;
    u[1] = (u[2] & k2) | (((u[0] >> 6) & k3) << 4);
    u[2] = a;
    u[0] &= k1;
    return _mm_set_epi32(int(u[3]), int(u[2]), int(u[1]), int(u[0]));
}

// q8_K quantization of n floats (n % 256 == 0), ggml quantize_row_q8_K_ref semantics.
void quant_q8k(const float* x, BlockQ8K* y, int n) {
    for (int b = 0; b < n / QK; ++b) {
        const float* xb = x + b * QK;
        float amax = 0, mx = 0;
        for (int j = 0; j < QK; ++j) {
            const float a = std::fabs(xb[j]);
            if (a > amax) {
                amax = a;
                mx = xb[j];
            }
        }
        if (amax == 0) {
            y[b].d = 0;
            std::memset(y[b].qs, 0, QK);
            std::memset(y[b].bsums, 0, sizeof y[b].bsums);
            continue;
        }
        const float iscale = -128.f / mx;
        for (int j = 0; j < QK; ++j) {
            int v = static_cast<int>(std::nearbyint(iscale * xb[j]));
            y[b].qs[j] = static_cast<int8_t>(std::min(127, v));
        }
        for (int j = 0; j < QK / 16; ++j) {
            int s = 0;
            for (int i = 0; i < 16; ++i) s += y[b].qs[j * 16 + i];
            y[b].bsums[j] = static_cast<int16_t>(s);
        }
        y[b].d = 1 / iscale;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// AVX2 dots: one weight row (nb super-blocks) against nt q8_K activations; the weight block is unpacked once for all tokens.
// ---------------------------------------------------------------------------------------------------------------------
template <int NT>
inline void dot_q4k(const uint8_t* row, int nb, const BlockQ8K* const* act, float* res) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc[NT];
    float summ[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
        summ[t] = 0;
    }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = row + size_t(i) * 144;
        uint8_t sc[8], mn[8];
        unpack_sm(xb + 4, sc, mn);
        const float dx = h2f(*(const uint16_t*)xb), mx = h2f(*(const uint16_t*)(xb + 2));
        __m256i w[8];
        for (int g = 0; g < 4; ++g) {
            const __m256i q = _mm256_loadu_si256((const __m256i*)(xb + 16 + 32 * g));
            w[2 * g] = _mm256_and_si256(q, m4);
            w[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
        }
        const __m128i mn16 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)mn));
        for (int t = 0; t < NT; ++t) {
            const BlockQ8K& y = act[t][i];
            __m256i s = _mm256_setzero_si256();
            for (int k = 0; k < 8; ++k) {
                const __m256i p = _mm256_maddubs_epi16(w[k], _mm256_loadu_si256((const __m256i*)(y.qs + 32 * k)));
                s = _mm256_add_epi32(s, _mm256_madd_epi16(p, _mm256_set1_epi16(sc[k])));
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y.d), _mm256_cvtepi32_ps(s), acc[t]);
            const __m128i bs = _mm_hadd_epi16(_mm_loadu_si128((const __m128i*)y.bsums),
                                              _mm_loadu_si128((const __m128i*)(y.bsums + 8)));
            const __m128i pm = _mm_madd_epi16(bs, mn16);
            __m128i r = _mm_add_epi32(pm, _mm_shuffle_epi32(pm, 0x4e));
            r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xb1));
            summ[t] += mx * y.d * static_cast<float>(_mm_cvtsi128_si32(r));
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(acc[t]) - summ[t];
}

template <int NT>
inline void dot_q5k(const uint8_t* row, int nb, const BlockQ8K* const* act, float* res) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc[NT];
    float summ[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
        summ[t] = 0;
    }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = row + size_t(i) * 176;
        uint8_t sc[8], mn[8];
        unpack_sm(xb + 4, sc, mn);
        const float dx = h2f(*(const uint16_t*)xb), mx = h2f(*(const uint16_t*)(xb + 2));
        const __m256i hb = _mm256_loadu_si256((const __m256i*)(xb + 16));
        __m256i w[8];
        for (int g = 0; g < 4; ++g) {
            const __m256i q = _mm256_loadu_si256((const __m256i*)(xb + 48 + 32 * g));
            const __m256i bl = _mm256_set1_epi8(static_cast<char>(1u << (2 * g)));
            const __m256i bh = _mm256_set1_epi8(static_cast<char>(1u << (2 * g + 1)));
            const __m256i h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, bl), bl), _mm256_set1_epi8(16));
            const __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, bh), bh), _mm256_set1_epi8(16));
            w[2 * g] = _mm256_or_si256(_mm256_and_si256(q, m4), h0);
            w[2 * g + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4), h1);
        }
        const __m128i mn16 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)mn));
        for (int t = 0; t < NT; ++t) {
            const BlockQ8K& y = act[t][i];
            __m256i s = _mm256_setzero_si256();
            for (int k = 0; k < 8; ++k) {
                const __m256i p = _mm256_maddubs_epi16(w[k], _mm256_loadu_si256((const __m256i*)(y.qs + 32 * k)));
                s = _mm256_add_epi32(s, _mm256_madd_epi16(p, _mm256_set1_epi16(sc[k])));
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y.d), _mm256_cvtepi32_ps(s), acc[t]);
            const __m128i bs = _mm_hadd_epi16(_mm_loadu_si128((const __m128i*)y.bsums),
                                              _mm_loadu_si128((const __m128i*)(y.bsums + 8)));
            const __m128i pm = _mm_madd_epi16(bs, mn16);
            __m128i r = _mm_add_epi32(pm, _mm_shuffle_epi32(pm, 0x4e));
            r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xb1));
            summ[t] += mx * y.d * static_cast<float>(_mm_cvtsi128_si32(r));
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(acc[t]) - summ[t];
}

// q6_K: element e of the 128-chunk n: ql/qh layout of ggml; value = q6 - 32. The -32 is folded with the bsums:
// sum_k sc * (q6 - 32) * y = sum_k sc * q6 * y - 32 * sum_k sc * bsum16.
template <int NT>
inline void dot_q6k(const uint8_t* row, int nb, const BlockQ8K* const* act, float* res) {
    const __m256i m4 = _mm256_set1_epi8(0xF), m2 = _mm256_set1_epi8(3);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = row + size_t(i) * 210;
        const uint8_t* ql = xb;
        const uint8_t* qh = xb + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(xb + 192);
        const float dx = h2f(*(const uint16_t*)(xb + 208));
        __m256i w[8];
        for (int n = 0; n < 2; ++n) {
            const __m256i h = _mm256_loadu_si256((const __m256i*)(qh + 32 * n));
            const __m256i l1 = _mm256_loadu_si256((const __m256i*)(ql + 64 * n));
            const __m256i l2 = _mm256_loadu_si256((const __m256i*)(ql + 64 * n + 32));
            w[4 * n + 0] = _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_slli_epi16(_mm256_and_si256(h, m2), 4));
            w[4 * n + 1] = _mm256_or_si256(_mm256_and_si256(l2, m4),
                                           _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m2), 4));
            w[4 * n + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4),
                                           _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m2), 4));
            w[4 * n + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l2, 4), m4),
                                           _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m2), 4));
        }
        // scale per 16 elements, as 16-bit, for group k (32 elements): {sc[2k] x8, sc[2k+1] x8} in maddubs-pair order.
        const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)sc));
        alignas(32) int16_t s16[16];
        _mm256_store_si256((__m256i*)s16, sc16);
        __m256i scv[8];
        for (int k = 0; k < 8; ++k) {
            scv[k] = _mm256_set_m128i(_mm_set1_epi16(s16[2 * k + 1]), _mm_set1_epi16(s16[2 * k]));
        }
        for (int t = 0; t < NT; ++t) {
            const BlockQ8K& y = act[t][i];
            __m256i s = _mm256_setzero_si256();
            for (int k = 0; k < 8; ++k) {
                const __m256i p = _mm256_maddubs_epi16(w[k], _mm256_loadu_si256((const __m256i*)(y.qs + 32 * k)));
                s = _mm256_add_epi32(s, _mm256_madd_epi16(p, scv[k]));
            }
            const __m256i bs = _mm256_loadu_si256((const __m256i*)y.bsums);
            const int corr = hsum_i32_8(_mm256_madd_epi16(bs, sc16));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y.d),
                                     _mm256_cvtepi32_ps(_mm256_sub_epi32(s, _mm256_setr_epi32(32 * corr, 0, 0, 0, 0, 0, 0, 0))),
                                     acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(acc[t]);
}

template <int NT>
inline void dot_q4k_v2(const uint8_t* row, int nb, const BlockQ8K* const* act, float* res) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i m16 = _mm256_set1_epi8(16);
    (void)m16;
    __m256 acc[NT];
    __m128 accm[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
        accm[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = row + size_t(i) * 144;
        const __m256i ms = _mm256_cvtepu8_epi16(unpack_sm_v(xb + 4));
        const __m128i mn16 = _mm256_extracti128_si256(ms, 1);
        const __m128i sc128 = _mm256_castsi256_si128(ms);
        const __m256i scv = _mm256_set_m128i(sc128, sc128);
        const float dx = h2f(*(const uint16_t*)xb), mx = h2f(*(const uint16_t*)(xb + 2));
        __m256i w[8];
        for (int g = 0; g < 4; ++g) {
            const __m256i q = _mm256_loadu_si256((const __m256i*)(xb + 16 + 32 * g));
            w[2 * g] = _mm256_and_si256(q, m4);
            w[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
        }
        __m256i sk[8];
        for (int k = 0; k < 8; ++k) sk[k] = _mm256_shuffle_epi8(scv, _mm256_set1_epi16(short(0x0100 + 0x0202 * k)));
        for (int t = 0; t < NT; ++t) {
            const BlockQ8K& y = act[t][i];
            __m256i s = _mm256_setzero_si256();
            for (int k = 0; k < 8; ++k) {
                const __m256i p = _mm256_maddubs_epi16(w[k], _mm256_loadu_si256((const __m256i*)(y.qs + 32 * k)));
                s = _mm256_add_epi32(s, _mm256_madd_epi16(p, sk[k]));
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y.d), _mm256_cvtepi32_ps(s), acc[t]);
            const __m128i bs = _mm_hadd_epi16(_mm_loadu_si128((const __m128i*)y.bsums),
                                              _mm_loadu_si128((const __m128i*)(y.bsums + 8)));
            accm[t] = _mm_fmadd_ps(_mm_set1_ps(mx * y.d), _mm_cvtepi32_ps(_mm_madd_epi16(bs, mn16)), accm[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = _mm_add_ps(accm[t], _mm_movehl_ps(accm[t], accm[t]));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum8(acc[t]) - _mm_cvtss_f32(m);
    }
}

template <int NT>
inline void dot_q5k_v2(const uint8_t* row, int nb, const BlockQ8K* const* act, float* res) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i m16 = _mm256_set1_epi8(16);
    (void)m16;
    __m256 acc[NT];
    __m128 accm[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
        accm[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = row + size_t(i) * 176;
        const __m256i ms = _mm256_cvtepu8_epi16(unpack_sm_v(xb + 4));
        const __m128i mn16 = _mm256_extracti128_si256(ms, 1);
        const __m128i sc128 = _mm256_castsi256_si128(ms);
        const __m256i scv = _mm256_set_m128i(sc128, sc128);
        const float dx = h2f(*(const uint16_t*)xb), mx = h2f(*(const uint16_t*)(xb + 2));
        const __m256i hb = _mm256_loadu_si256((const __m256i*)(xb + 16));
        __m256i w[8];
        for (int g = 0; g < 4; ++g) {
            const __m256i q = _mm256_loadu_si256((const __m256i*)(xb + 48 + 32 * g));
            const __m256i h0 = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(hb, 2 * g), 4), m16);
            const __m256i h1 = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(hb, 2 * g + 1), 4), m16);
            w[2 * g] = _mm256_or_si256(_mm256_and_si256(q, m4), h0);
            w[2 * g + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4), h1);
        }
        __m256i sk[8];
        for (int k = 0; k < 8; ++k) sk[k] = _mm256_shuffle_epi8(scv, _mm256_set1_epi16(short(0x0100 + 0x0202 * k)));
        for (int t = 0; t < NT; ++t) {
            const BlockQ8K& y = act[t][i];
            __m256i s = _mm256_setzero_si256();
            for (int k = 0; k < 8; ++k) {
                const __m256i p = _mm256_maddubs_epi16(w[k], _mm256_loadu_si256((const __m256i*)(y.qs + 32 * k)));
                s = _mm256_add_epi32(s, _mm256_madd_epi16(p, sk[k]));
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y.d), _mm256_cvtepi32_ps(s), acc[t]);
            const __m128i bs = _mm_hadd_epi16(_mm_loadu_si128((const __m128i*)y.bsums),
                                              _mm_loadu_si128((const __m128i*)(y.bsums + 8)));
            accm[t] = _mm_fmadd_ps(_mm_set1_ps(mx * y.d), _mm_cvtepi32_ps(_mm_madd_epi16(bs, mn16)), accm[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = _mm_add_ps(accm[t], _mm_movehl_ps(accm[t], accm[t]));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum8(acc[t]) - _mm_cvtss_f32(m);
    }
}

template <int NT>
inline void dot_any(int fmt, const uint8_t* row, int nb, const BlockQ8K* const* act, float* res) {
    if (fmt == Q4K) (g_v2 ? dot_q4k_v2<NT> : dot_q4k<NT>)(row, nb, act, res);
    else if (fmt == Q5K) (g_v2 ? dot_q5k_v2<NT> : dot_q5k<NT>)(row, nb, act, res);
    else dot_q6k<NT>(row, nb, act, res);
}

void dot_rows(int fmt, const uint8_t* row, int nb, const BlockQ8K* const* act, int nt, float* res) {
    switch (nt) {
        case 1: dot_any<1>(fmt, row, nb, act, res); break;
        case 2: dot_any<2>(fmt, row, nb, act, res); break;
        case 3: dot_any<3>(fmt, row, nb, act, res); break;
        case 4: dot_any<4>(fmt, row, nb, act, res); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 4) dot_rows(fmt, row, nb, act + t0, std::min(4, nt - t0), res + t0);
    }
}

// Scalar references: exact integer dot (dequantized integers x q8 integers) and a float dot on dequantized weights.
void deq_row(int fmt, const uint8_t* row, int nb, float* out) {
    for (int i = 0; i < nb; ++i) {
        float* o = out + i * QK;
        if (fmt == Q4K || fmt == Q5K) {
            const size_t bb = blk_bytes(fmt);
            const uint8_t* xb = row + i * bb;
            uint8_t sc[8], mn[8];
            unpack_sm(xb + 4, sc, mn);
            const float d = h2f(*(const uint16_t*)xb), m = h2f(*(const uint16_t*)(xb + 2));
            const uint8_t* qh = xb + 16;
            const uint8_t* qs = fmt == Q4K ? xb + 16 : xb + 48;
            for (int s = 0; s < 8; ++s) {
                for (int l = 0; l < 32; ++l) {
                    const uint8_t byte = qs[32 * (s / 2) + l];
                    int q = (s & 1) ? (byte >> 4) : (byte & 0xF);
                    if (fmt == Q5K) q |= ((qh[l] >> s) & 1) << 4;
                    o[32 * s + l] = d * sc[s] * q - m * mn[s];
                }
            }
        } else {
            const uint8_t* xb = row + i * 210;
            const uint8_t* ql = xb;
            const uint8_t* qh = xb + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(xb + 192);
            const float d = h2f(*(const uint16_t*)(xb + 208));
            for (int n = 0; n < 2; ++n) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = ((ql[64 * n + l] & 0xF) | (((qh[32 * n + l] >> 0) & 3) << 4)) - 32;
                    const int q2 = ((ql[64 * n + l + 32] & 0xF) | (((qh[32 * n + l] >> 2) & 3) << 4)) - 32;
                    const int q3 = ((ql[64 * n + l] >> 4) | (((qh[32 * n + l] >> 4) & 3) << 4)) - 32;
                    const int q4 = ((ql[64 * n + l + 32] >> 4) | (((qh[32 * n + l] >> 6) & 3) << 4)) - 32;
                    o[128 * n + l] = d * sc[8 * n + is] * q1;
                    o[128 * n + l + 32] = d * sc[8 * n + is + 2] * q2;
                    o[128 * n + l + 64] = d * sc[8 * n + is + 4] * q3;
                    o[128 * n + l + 96] = d * sc[8 * n + is + 6] * q4;
                }
            }
        }
    }
}

void fill_blocks(int fmt, uint8_t* p, size_t nblocks, std::mt19937_64& rng) {
    const size_t bb = blk_bytes(fmt);
    for (size_t b = 0; b < nblocks; ++b) {
        uint8_t* xb = p + b * bb;
        for (size_t i = 0; i < bb; i += 8) {
            const uint64_t r = rng();
            std::memcpy(xb + i, &r, std::min<size_t>(8, bb - i));
        }
        std::uniform_real_distribution<float> u(0.0005f, 0.004f);
        if (fmt == Q6K) {
            const uint16_t d = f2h(u(rng));
            std::memcpy(xb + 208, &d, 2);
        } else {
            const uint16_t d = f2h(u(rng)), m = f2h(u(rng));
            std::memcpy(xb, &d, 2);
            std::memcpy(xb + 2, &m, 2);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Expert geometry and the arena
// ---------------------------------------------------------------------------------------------------------------------
struct Geo {
    int gu_fmt, d_fmt;
    size_t gu_row, d_row, up_off, down_off, bytes;
};
Geo make_geo(int gu, int d) {
    Geo g{gu, d, (HID / QK) * blk_bytes(gu), (FF / QK) * blk_bytes(d), 0, 0, 0};
    g.up_off = size_t(FF) * g.gu_row;
    g.down_off = 2 * size_t(FF) * g.gu_row;
    g.bytes = g.down_off + size_t(HID) * g.d_row;
    g.bytes = (g.bytes + 4095) / 4096 * 4096;
    return g;
}

int check_cmd() {
    std::mt19937_64 rng(1);
    int fails = 0;
    for (int fmt : {Q4K, Q5K, Q6K}) {
        const int nb = HID / QK;
        std::vector<uint8_t> row(nb * blk_bytes(fmt));
        fill_blocks(fmt, row.data(), nb, rng);
        std::vector<float> wf(HID), x(HID * 4);
        deq_row(fmt, row.data(), nb, wf.data());
        std::normal_distribution<float> nd(0, 1);
        for (auto& v : x) v = nd(rng);
        std::vector<BlockQ8K> q(4 * nb);
        for (int t = 0; t < 4; ++t) quant_q8k(x.data() + t * HID, q.data() + t * nb, HID);
        const BlockQ8K* act[4] = {&q[0], &q[nb], &q[2 * nb], &q[3 * nb]};
        float r4[4], r1[1];
        dot_rows(fmt, row.data(), nb, act, 4, r4);
        for (int t = 0; t < 4; ++t) {
            double ref_q = 0, ref_f = 0;
            for (int i = 0; i < HID; ++i) {
                ref_q += double(wf[i]) * double(q[t * nb + i / QK].qs[i % QK]) * q[t * nb + i / QK].d;
                ref_f += double(wf[i]) * x[t * HID + i];
            }
            dot_rows(fmt, row.data(), nb, act + t, 1, r1);
            const double eq = std::fabs(r4[t] - ref_q) / (std::fabs(ref_q) + 1e-6);
            const double ef = std::fabs(r4[t] - ref_f) / (std::fabs(ref_f) + 1e-6);
            const bool same = r1[0] == r4[t];
            std::printf("check fmt %d tok %d: avx2 %.6f  int-ref %.6f (rel %.2e)  float-ref %.6f (rel %.2e)  nt=1==nt=4: %s\n",
                        fmt, t, r4[t], ref_q, eq, ref_f, ef, same ? "yes" : "no");
            if (eq > 1e-4 || !same) ++fails;
        }
    }
    std::printf("check: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// The pool: one job per layer = m experts x nt tokens. Phase A gate/up rows, spin barrier, phase B down rows by output row.
// ---------------------------------------------------------------------------------------------------------------------
struct alignas(64) Line {
    std::atomic<uint32_t> v{0};
};

struct Job {
    const uint8_t* blob[16];
    float wt[16][MAXT];
    int m, nt;
    const Geo* geo;
    const BlockQ8K* xq[MAXT];
    const uint8_t* pf_blob[16];
    int pf_m;
};

struct Pool {
    std::vector<int> cpus;
    int n = 0;
    Line epoch, arrive_a, done;
    Line wake_mode;
    Job job{};
    alignas(64) float h[16][MAXT][FF];
    alignas(64) float out[MAXT][HID];
    std::vector<std::thread> th;
    std::atomic<bool> stop{false};
    int pf_mode = 0;  // 0 none, 1 prefetch the next job's experts after this job (L3 prefetch upper bound)
    int pf_hint = 1;
    std::vector<double> busy_us;

    void run_slice(int tid, uint32_t ep) {
        const Job& J = job;
        const Geo& g = *J.geo;
        const int gu_nb = HID / QK, d_nb = FF / QK;
        const int rows_a = J.m * FF;
        const int a0 = rows_a * tid / n, a1 = rows_a * (tid + 1) / n;
        float gres[MAXT], ures[MAXT];
        for (int r = a0; r < a1; ++r) {
            const int e = r / FF, rr = r % FF;
            const uint8_t* b = J.blob[e];
            dot_rows(g.gu_fmt, b + size_t(rr) * g.gu_row, gu_nb, J.xq, J.nt, gres);
            dot_rows(g.gu_fmt, b + g.up_off + size_t(rr) * g.gu_row, gu_nb, J.xq, J.nt, ures);
            for (int t = 0; t < J.nt; ++t) h[e][t][rr] = gres[t] / (1.f + std::exp(-gres[t])) * ures[t];
        }
        const uint32_t target = ep * n;
        arrive_a.v.fetch_add(1, std::memory_order_acq_rel);
        while (arrive_a.v.load(std::memory_order_acquire) < target) _mm_pause();
        alignas(64) BlockQ8K hq[16][MAXT][FF / QK];
        for (int e = 0; e < J.m; ++e)
            for (int t = 0; t < J.nt; ++t) quant_q8k(h[e][t], hq[e][t], FF);
        const int b0 = HID * tid / n, b1 = HID * (tid + 1) / n;
        for (int r = b0; r < b1; ++r) {
            float acc[MAXT] = {};
            for (int e = 0; e < J.m; ++e) {
                const BlockQ8K* a[MAXT];
                for (int t = 0; t < J.nt; ++t) a[t] = hq[e][t];
                float s[MAXT];
                dot_rows(g.d_fmt, J.blob[e] + g.down_off + size_t(r) * g.d_row, d_nb, a, J.nt, s);
                for (int t = 0; t < J.nt; ++t) acc[t] += J.wt[e][t] * s[t];
            }
            for (int t = 0; t < J.nt; ++t) out[t][r] = acc[t];
        }
        done.v.fetch_add(1, std::memory_order_acq_rel);
        if (pf_mode == 1 && tid != 0) prefetch_slice(tid);
    }

    // The rows this thread will read in the next job: its gate/up row slice and its down output-row slice.
    void prefetch_slice(int tid) {
        const Job& J = job;
        const Geo& g = *J.geo;
        auto pf = [&](const uint8_t* p, size_t bytes) {
            for (size_t o = 0; o < bytes; o += 64) {
                if (pf_hint == 0) _mm_prefetch((const char*)p + o, _MM_HINT_T0);
                else if (pf_hint == 1) _mm_prefetch((const char*)p + o, _MM_HINT_T1);
                else if (pf_hint == 2) _mm_prefetch((const char*)p + o, _MM_HINT_T2);
                else (void)*(volatile const uint8_t*)(p + o);
            }
        };
        const int rows_a = J.pf_m * FF;
        const int a0 = rows_a * tid / n, a1 = rows_a * (tid + 1) / n;
        for (int r = a0; r < a1; ++r) {
            const uint8_t* b = J.pf_blob[r / FF];
            pf(b + size_t(r % FF) * g.gu_row, g.gu_row);
            pf(b + g.up_off + size_t(r % FF) * g.gu_row, g.gu_row);
        }
        const int b0 = HID * tid / n, b1 = HID * (tid + 1) / n;
        for (int e = 0; e < J.pf_m; ++e) pf(J.pf_blob[e] + g.down_off + size_t(b0) * g.d_row, size_t(b1 - b0) * g.d_row);
    }

    void worker(int tid) {
        pin_to(cpus[tid]);
        uint32_t seen = 0;
        while (true) {
            uint32_t ep;
            while ((ep = epoch.v.load(std::memory_order_acquire)) == seen) {
                if (stop.load(std::memory_order_relaxed)) return;
                _mm_pause();
            }
            seen = ep;
            run_slice(tid, ep);
        }
    }

    void start(const std::vector<int>& c) {
        cpus = c;
        n = static_cast<int>(c.size());
        pin_to(cpus[0]);
        for (int t = 1; t < n; ++t) th.emplace_back([this, t] { worker(t); });
    }
    // Host thread = worker 0: publish, run its own slice, wait for everyone.
    double run(uint32_t ep) {
        const double t0 = now_us();
        epoch.v.store(ep, std::memory_order_release);
        run_slice(0, ep);
        while (done.v.load(std::memory_order_acquire) < ep * uint32_t(n)) _mm_pause();
        const double dt = now_us() - t0;
        if (pf_mode == 1) prefetch_slice(0);
        return dt;
    }
    void finish() {
        stop = true;
        for (auto& t : th) t.join();
        th.clear();
    }
};

// layer: cpus fmt_set m nt mode iters gap_us arena_gib pf_hint
int layer_cmd(int argc, char** argv) {
    if (argc < 8) {
        std::fprintf(stderr, "layer CPUS SET(A|B|C) M NT MODE(cold|hot|pf) ITERS GAP_US ARENA_GIB [PF_HINT 0..3]\n");
        return 2;
    }
    const std::vector<int> cpus = parse_cpus(argv[0]);
    const char set = argv[1][0];
    const int m = std::atoi(argv[2]), nt = std::atoi(argv[3]);
    const std::string mode = argv[4];
    const int iters = std::atoi(argv[5]);
    const double gap = std::atof(argv[6]);
    const double arena_gib = std::atof(argv[7]);
    const int pf_hint = argc > 8 ? std::atoi(argv[8]) : 1;
    const Geo g = set == 'A' ? make_geo(Q4K, Q5K) : set == 'B' ? make_geo(Q4K, Q6K) : make_geo(Q5K, Q6K);
    const size_t n_exp = std::max<size_t>(64, static_cast<size_t>(arena_gib * (1ull << 30) / g.bytes));
    auto* arena = static_cast<uint8_t*>(alloc_huge(n_exp * g.bytes));
    {
        std::vector<std::thread> fill;
        const int nf = static_cast<int>(cpus.size());
        for (int t = 0; t < nf; ++t)
            fill.emplace_back([&, t] {
                pin_to(cpus[t]);
                std::mt19937_64 rng(100 + t);
                for (size_t e = t; e < n_exp; e += nf) {
                    uint8_t* b = arena + e * g.bytes;
                    fill_blocks(g.gu_fmt, b, 2 * FF * (HID / QK), rng);
                    fill_blocks(g.d_fmt, b + g.down_off, HID * (FF / QK), rng);
                }
            });
        for (auto& t : fill) t.join();
    }
    std::mt19937_64 rng(7);
    std::normal_distribution<float> nd(0, 1);
    std::vector<float> x(MAXT * HID);
    for (auto& v : x) v = nd(rng);
    std::vector<BlockQ8K> xq(MAXT * (HID / QK));
    for (int t = 0; t < MAXT; ++t) quant_q8k(x.data() + t * HID, xq.data() + t * (HID / QK), HID);

    auto* pool = new Pool();
    pool->pf_mode = mode == "pf" ? 1 : 0;
    pool->pf_hint = pf_hint;
    pool->start(cpus);
    std::vector<size_t> next(m);
    auto draw = [&](std::vector<size_t>& v) {
        for (int e = 0; e < m; ++e) v[e] = (mode == "hot") ? size_t(e) : (rng() % n_exp);
    };
    draw(next);
    std::vector<double> t_us;
    for (int it = -20; it < iters; ++it) {
        Job& J = pool->job;
        J.geo = &g;
        J.m = m;
        J.nt = nt;
        for (int t = 0; t < nt; ++t) J.xq[t] = xq.data() + t * (HID / QK);
        for (int e = 0; e < m; ++e) {
            J.blob[e] = arena + next[e] * g.bytes;
            for (int t = 0; t < nt; ++t) J.wt[e][t] = 0.125f;
        }
        draw(next);
        J.pf_m = m;
        for (int e = 0; e < m; ++e) J.pf_blob[e] = arena + next[e] * g.bytes;
        const double dt = pool->run(static_cast<uint32_t>(it + 21));
        if (it >= 0) t_us.push_back(dt);
        const double tg = now_us();
        while (now_us() - tg < gap) _mm_pause();
    }
    pool->finish();
    std::sort(t_us.begin(), t_us.end());
    const double med = t_us[t_us.size() / 2], p10 = t_us[t_us.size() / 10], p90 = t_us[t_us.size() * 9 / 10];
    const double mb = double(m) * double(g.down_off + size_t(HID) * g.d_row) / 1e6;
    std::printf("layer set %c cpus %s threads %zu m %d nt %d mode %s gap %.0f us: median %.1f us (p10 %.1f, p90 %.1f), "
                "%.1f us/expert, %.1f GB/s of expert bytes (%.3f MB/expert)\n",
                set, argv[0], cpus.size(), m, nt, mode.c_str(), gap, med, p10, p90, med / m, mb / med * 1e3,
                mb / m);
    return 0;
}

int dram_cmd(int argc, char** argv) {
    const std::vector<int> cpus = parse_cpus(argc > 0 ? argv[0] : "0");
    const size_t bytes = size_t(argc > 1 ? std::atoi(argv[1]) : 2048) << 20;
    auto* buf = static_cast<uint8_t*>(alloc_huge(bytes));
    std::memset(buf, 1, bytes);
    const int n = static_cast<int>(cpus.size());
    double best = 0;
    for (int it = 0; it < 6; ++it) {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<double> t0(n), t1(n);
        std::vector<std::thread> th;
        for (int t = 0; t < n; ++t)
            th.emplace_back([&, t] {
                pin_to(cpus[t]);
                const size_t per = bytes / n & ~size_t(127);
                const uint8_t* p = buf + per * t;
                ready++;
                while (!go) _mm_pause();
                t0[t] = now_us();
                __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
                for (size_t i = 0; i < per; i += 128) {
                    a0 = _mm256_xor_si256(a0, _mm256_load_si256((const __m256i*)(p + i)));
                    a1 = _mm256_xor_si256(a1, _mm256_load_si256((const __m256i*)(p + i + 32)));
                    a2 = _mm256_xor_si256(a2, _mm256_load_si256((const __m256i*)(p + i + 64)));
                    a3 = _mm256_xor_si256(a3, _mm256_load_si256((const __m256i*)(p + i + 96)));
                }
                t1[t] = now_us();
                volatile int sink = _mm256_extract_epi32(_mm256_xor_si256(_mm256_xor_si256(a0, a1), _mm256_xor_si256(a2, a3)), 0);
                (void)sink;
            });
        while (ready < n) _mm_pause();
        go = true;
        for (auto& t : th) t.join();
        const double dt = *std::max_element(t1.begin(), t1.end()) - *std::min_element(t0.begin(), t0.end());
        best = std::max(best, double(bytes / n & ~size_t(127)) * n / dt / 1e3);
    }
    std::printf("dram cpus %s threads %d MiB %zu: best %.2f GB/s\n", argc > 0 ? argv[0] : "0", n, bytes >> 20, best);
    return 0;
}

long futex(std::atomic<uint32_t>* a, int op, uint32_t v) {
    return syscall(SYS_futex, reinterpret_cast<uint32_t*>(a), op, v, nullptr, nullptr, 0);
}

int sync_cmd(int argc, char** argv) {
    const std::vector<int> cpus = parse_cpus(argc > 0 ? argv[0] : "1,2");
    const int iters = 20000;
    // 1) spin ping-pong between cpus[0] and cpus[1]
    {
        Line a, b;
        std::thread t([&] {
            pin_to(cpus[1]);
            for (uint32_t i = 1; i <= uint32_t(iters); ++i) {
                while (a.v.load(std::memory_order_acquire) != i) _mm_pause();
                b.v.store(i, std::memory_order_release);
            }
        });
        pin_to(cpus[0]);
        std::vector<double> rt;
        for (uint32_t i = 1; i <= uint32_t(iters); ++i) {
            const double t0 = now_us();
            a.v.store(i, std::memory_order_release);
            while (b.v.load(std::memory_order_acquire) != i) _mm_pause();
            rt.push_back(now_us() - t0);
        }
        t.join();
        std::sort(rt.begin(), rt.end());
        std::printf("sync spin ping-pong cpu %d<->%d: round trip median %.3f us p99 %.3f us\n", cpus[0], cpus[1],
                    rt[rt.size() / 2], rt[rt.size() * 99 / 100]);
    }
    // 2) futex wake round trip: the partner sleeps in FUTEX_WAIT, is woken, answers on a spin line.
    {
        std::atomic<uint32_t> word{0};
        Line b;
        std::thread t([&] {
            pin_to(cpus[1]);
            for (uint32_t i = 1; i <= 2000; ++i) {
                while (word.load(std::memory_order_acquire) != i) futex(&word, FUTEX_WAIT_PRIVATE, i - 1);
                b.v.store(i, std::memory_order_release);
            }
        });
        pin_to(cpus[0]);
        std::vector<double> rt;
        for (uint32_t i = 1; i <= 2000; ++i) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            const double t0 = now_us();
            word.store(i, std::memory_order_release);
            futex(&word, FUTEX_WAKE_PRIVATE, 1);
            while (b.v.load(std::memory_order_acquire) != i) _mm_pause();
            rt.push_back(now_us() - t0);
        }
        t.join();
        std::sort(rt.begin(), rt.end());
        std::printf("sync futex wake round trip cpu %d->%d: median %.2f us p99 %.2f us\n", cpus[0], cpus[1],
                    rt[rt.size() / 2], rt[rt.size() * 99 / 100]);
    }
    // 3) MWAITX: the partner waits with MONITORX/MWAITX on the line instead of spinning.
    {
        Line a, b;
        std::thread t([&] {
            pin_to(cpus[1]);
            for (uint32_t i = 1; i <= uint32_t(iters); ++i) {
                while (a.v.load(std::memory_order_acquire) != i) {
                    _mm_monitorx(&a, 0, 0);
                    if (a.v.load(std::memory_order_acquire) == i) break;
                    _mm_mwaitx(0, 0, 0);
                }
                b.v.store(i, std::memory_order_release);
            }
        });
        pin_to(cpus[0]);
        std::vector<double> rt;
        for (uint32_t i = 1; i <= uint32_t(iters); ++i) {
            const double t0 = now_us();
            a.v.store(i, std::memory_order_release);
            while (b.v.load(std::memory_order_acquire) != i) _mm_pause();
            rt.push_back(now_us() - t0);
        }
        t.join();
        std::sort(rt.begin(), rt.end());
        std::printf("sync mwaitx round trip cpu %d<->%d: median %.3f us p99 %.3f us\n", cpus[0], cpus[1],
                    rt[rt.size() / 2], rt[rt.size() * 99 / 100]);
    }
    // 4) fork-join of an empty job across all cpus (epoch store, everyone answers on a counter).
    if (cpus.size() > 2) {
        const int n = static_cast<int>(cpus.size());
        Line ep, dn;
        std::atomic<bool> stop{false};
        std::vector<std::thread> th;
        for (int t = 1; t < n; ++t)
            th.emplace_back([&, t] {
                pin_to(cpus[t]);
                uint32_t seen = 0;
                while (!stop) {
                    const uint32_t e = ep.v.load(std::memory_order_acquire);
                    if (e != seen) {
                        seen = e;
                        dn.v.fetch_add(1, std::memory_order_acq_rel);
                    } else {
                        _mm_pause();
                    }
                }
            });
        pin_to(cpus[0]);
        std::vector<double> rt;
        for (uint32_t i = 1; i <= uint32_t(iters); ++i) {
            const double t0 = now_us();
            ep.v.store(i, std::memory_order_release);
            while (dn.v.load(std::memory_order_acquire) < i * uint32_t(n - 1)) _mm_pause();
            rt.push_back(now_us() - t0);
        }
        stop = true;
        for (auto& t : th) t.join();
        std::sort(rt.begin(), rt.end());
        std::printf("sync fork-join empty job, %d threads: median %.3f us p99 %.3f us\n", n, rt[rt.size() / 2],
                    rt[rt.size() * 99 / 100]);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s check | dram CPUS [MiB] | layer ... | sync CPUS\n", argv[0]);
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "check") return check_cmd();
    if (cmd == "dram") return dram_cmd(argc - 2, argv + 2);
    if (cmd == "layer") return layer_cmd(argc - 2, argv + 2);
    if (cmd == "sync") return sync_cmd(argc - 2, argv + 2);
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 2;
}
