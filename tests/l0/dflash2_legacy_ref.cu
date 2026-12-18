#include "dflash2_legacy_ref.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/topk.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::test::dflash2_legacy {
namespace {

__device__ __forceinline__ uint32_t i4_byte_to_bf16x2(uint32_t byte_pair) {
    const uint32_t packed =
        (byte_pair & 0x000Fu) | ((byte_pair & 0x00F0u) << 12) | 0x43004300u;
    const uint32_t bias_bits = 0x43084308u;
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&packed);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&bias_bits);
    const __nv_bfloat162 r = __hsub2(v, b);
    return *reinterpret_cast<const uint32_t*>(&r);
}

template <int SplitK, bool AddToOut>
__global__ void __launch_bounds__(SplitK * 32)
int4_g32_gemv_bf16_kernel(const __nv_bfloat16* __restrict__ x, int m,
                          const uint32_t* __restrict__ qwords,
                          const uint16_t* __restrict__ scales_f16, int rows, int cols,
                          __nv_bfloat16* __restrict__ out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const bool valid_a = ra < rows;
    const bool valid_b = rb < rows;
    const bool lx = g < m;
    const int num_sg = cols >> 7;
    const std::size_t row_words = static_cast<std::size_t>(cols >> 3);
    const std::size_t row_scales = static_cast<std::size_t>(cols >> 5);
    const uint32_t* qa_base = qwords + static_cast<std::size_t>(valid_a ? ra : 0) * row_words;
    const uint32_t* qb_base = qwords + static_cast<std::size_t>(valid_b ? rb : 0) * row_words;
    const uint16_t* sa_base = scales_f16 + static_cast<std::size_t>(valid_a ? ra : 0) * row_scales;
    const uint16_t* sb_base = scales_f16 + static_cast<std::size_t>(valid_b ? rb : 0) * row_scales;
    const __nv_bfloat16* x_row =
        x + static_cast<std::size_t>(lx ? g : 0) * static_cast<std::size_t>(cols);
    const uint64_t wpol = seppia::kernels::l2::policy<seppia::kernels::l2::Evict::first>();

    auto load_sg = [&](int sg, uint4& av, uint4& bv, uint2& sa_p, uint2& sb_p) {
        const std::size_t w_off =
            static_cast<std::size_t>(sg) * 16u + static_cast<std::size_t>(t) * 4u;
        av = valid_a
                 ? seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(
                       qa_base + w_off, wpol)
                 : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        bv = valid_b
                 ? seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(
                       qb_base + w_off, wpol)
                 : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        sa_p = valid_a ? __ldg(reinterpret_cast<const uint2*>(sa_base + static_cast<std::size_t>(sg) * 4u))
                       : make_uint2(0u, 0u);
        sb_p = valid_b ? __ldg(reinterpret_cast<const uint2*>(sb_base + static_cast<std::size_t>(sg) * 4u))
                       : make_uint2(0u, 0u);
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (warp < num_sg) {
        uint4 av, bv;
        uint2 sa_p, sb_p;
        load_sg(warp, av, bv, sa_p, sb_p);
        for (int sg = warp; sg < num_sg; sg += SplitK) {
            uint4 nav, nbv;
            uint2 nsa_p = make_uint2(0u, 0u), nsb_p = make_uint2(0u, 0u);
            const int nsg = sg + SplitK;
            if (nsg < num_sg) load_sg(nsg, nav, nbv, nsa_p, nsb_p);

            const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
            const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
            const float2 sa01 = __half22float2(*reinterpret_cast<const __half2*>(&sa_p.x));
            const float2 sa23 = __half22float2(*reinterpret_cast<const __half2*>(&sa_p.y));
            const float2 sb01 = __half22float2(*reinterpret_cast<const __half2*>(&sb_p.x));
            const float2 sb23 = __half22float2(*reinterpret_cast<const __half2*>(&sb_p.y));
            const float sa[4] = {sa01.x, sa01.y, sa23.x, sa23.y};
            const float sb[4] = {sb01.x, sb01.y, sb23.x, sb23.y};
            const __nv_bfloat16* x_sg =
                x_row + static_cast<std::size_t>(sg) * 128u + static_cast<std::size_t>(t) * 8u;

#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 xv = lx ? __ldg(reinterpret_cast<const uint4*>(x_sg + s * 32))
                                    : make_uint4(0u, 0u, 0u, 0u);
                float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint32_t af0[4] = {
                    i4_byte_to_bf16x2(aw[s]), i4_byte_to_bf16x2(bw[s]),
                    i4_byte_to_bf16x2(aw[s] >> 8), i4_byte_to_bf16x2(bw[s] >> 8),
                };
                seppia::kernels::mma_m16n8k16_bf16(gacc, af0, xv.x, xv.y);
                const uint32_t af1[4] = {
                    i4_byte_to_bf16x2(aw[s] >> 16), i4_byte_to_bf16x2(bw[s] >> 16),
                    i4_byte_to_bf16x2(aw[s] >> 24), i4_byte_to_bf16x2(bw[s] >> 24),
                };
                seppia::kernels::mma_m16n8k16_bf16(gacc, af1, xv.z, xv.w);
                if (valid_a) {
                    acc[0] = fmaf(gacc[0], sa[s], acc[0]);
                    acc[1] = fmaf(gacc[1], sa[s], acc[1]);
                }
                if (valid_b) {
                    acc[2] = fmaf(gacc[2], sb[s], acc[2]);
                    acc[3] = fmaf(gacc[3], sb[s], acc[3]);
                }
            }
            av = nav;
            bv = nbv;
            sa_p = nsa_p;
            sb_p = nsb_p;
        }
    }

    __shared__ float cs[SplitK][8][16];
    cs[warp][2 * t][g] = acc[0];
    cs[warp][2 * t + 1][g] = acc[1];
    cs[warp][2 * t][g + 8] = acc[2];
    cs[warp][2 * t + 1][g + 8] = acc[3];
    __syncthreads();

    if (tid < m * 16) {
        const int mi = tid >> 4;
        const int ri = tid & 15;
        const int out_row = r0 + ri;
        if (out_row < rows) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < SplitK; ++w) sum += cs[w][mi][ri];
            __nv_bfloat16* dst =
                out + static_cast<std::size_t>(mi) * static_cast<std::size_t>(rows) +
                static_cast<std::size_t>(out_row);
            if constexpr (AddToOut) {
                *dst = __float2bfloat16_rn(__bfloat162float(*dst) + sum);
            } else {
                *dst = __float2bfloat16_rn(sum);
            }
        }
    }
}

template <int SplitK, bool AddToOut>
__global__ void __launch_bounds__(SplitK * 32, SplitK == 4 ? 8 : 1)
int4_gemv_bf16_kernel(const __nv_bfloat16* __restrict__ x, int m,
                      const uint32_t* __restrict__ qwords,
                      const uint16_t* __restrict__ scales_f16, int rows, int cols,
                      __nv_bfloat16* __restrict__ out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const bool valid_a = ra < rows;
    const bool valid_b = rb < rows;
    const bool lx = g < m;
    const int num_groups = cols >> 7;
    const std::size_t row_words = static_cast<std::size_t>(cols >> 3);
    const uint32_t* qa_base = qwords + static_cast<std::size_t>(valid_a ? ra : 0) * row_words;
    const uint32_t* qb_base = qwords + static_cast<std::size_t>(valid_b ? rb : 0) * row_words;
    const uint16_t* sa_base = scales_f16 + static_cast<std::size_t>(valid_a ? ra : 0) * num_groups;
    const uint16_t* sb_base = scales_f16 + static_cast<std::size_t>(valid_b ? rb : 0) * num_groups;
    const __nv_bfloat16* x_row = x + static_cast<std::size_t>(lx ? g : 0) * static_cast<std::size_t>(cols);
    const uint64_t wpol = seppia::kernels::l2::policy<seppia::kernels::l2::Evict::first>();

    auto load_grp = [&](int grp, uint4& av, uint4& bv, float& sa, float& sb) {
        const std::size_t w_off =
            static_cast<std::size_t>(grp) * 16u + static_cast<std::size_t>(t) * 4u;
        av = valid_a
                 ? seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(
                       qa_base + w_off, wpol)
                 : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        bv = valid_b
                 ? seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(
                       qb_base + w_off, wpol)
                 : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        sa = valid_a ? __half2float(__ushort_as_half(__ldg(sa_base + grp))) : 0.0f;
        sb = valid_b ? __half2float(__ushort_as_half(__ldg(sb_base + grp))) : 0.0f;
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (warp < num_groups) {
        uint4 av, bv;
        float sa, sb;
        load_grp(warp, av, bv, sa, sb);
        for (int grp = warp; grp < num_groups; grp += SplitK) {
            uint4 nav, nbv;
            float nsa = 0.0f, nsb = 0.0f;
            const int ngrp = grp + SplitK;
            if (ngrp < num_groups) load_grp(ngrp, nav, nbv, nsa, nsb);

            const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
            const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
            const __nv_bfloat16* x_grp =
                x_row + static_cast<std::size_t>(grp) * 128u + static_cast<std::size_t>(t) * 32u;

            float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 xv = lx ? __ldg(reinterpret_cast<const uint4*>(x_grp + s * 8))
                                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t af0[4] = {
                    i4_byte_to_bf16x2(aw[s]), i4_byte_to_bf16x2(bw[s]),
                    i4_byte_to_bf16x2(aw[s] >> 8), i4_byte_to_bf16x2(bw[s] >> 8),
                };
                seppia::kernels::mma_m16n8k16_bf16(gacc, af0, xv.x, xv.y);
                const uint32_t af1[4] = {
                    i4_byte_to_bf16x2(aw[s] >> 16), i4_byte_to_bf16x2(bw[s] >> 16),
                    i4_byte_to_bf16x2(aw[s] >> 24), i4_byte_to_bf16x2(bw[s] >> 24),
                };
                seppia::kernels::mma_m16n8k16_bf16(gacc, af1, xv.z, xv.w);
            }
            if (valid_a) {
                acc[0] = fmaf(gacc[0], sa, acc[0]);
                acc[1] = fmaf(gacc[1], sa, acc[1]);
            }
            if (valid_b) {
                acc[2] = fmaf(gacc[2], sb, acc[2]);
                acc[3] = fmaf(gacc[3], sb, acc[3]);
            }
            av = nav;
            bv = nbv;
            sa = nsa;
            sb = nsb;
        }
    }

    __shared__ float cs[SplitK][8][16];
    cs[warp][2 * t][g] = acc[0];
    cs[warp][2 * t + 1][g] = acc[1];
    cs[warp][2 * t][g + 8] = acc[2];
    cs[warp][2 * t + 1][g + 8] = acc[3];
    __syncthreads();

    if (tid < m * 16) {
        const int mi = tid >> 4;
        const int ri = tid & 15;
        const int out_row = r0 + ri;
        if (out_row < rows) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < SplitK; ++w) sum += cs[w][mi][ri];
            __nv_bfloat16* dst =
                out + static_cast<std::size_t>(mi) * static_cast<std::size_t>(rows) +
                static_cast<std::size_t>(out_row);
            if constexpr (AddToOut) {
                *dst = __float2bfloat16_rn(__bfloat162float(*dst) + sum);
            } else {
                *dst = __float2bfloat16_rn(sum);
            }
        }
    }
}

constexpr std::size_t k_q4_tile_bytes = 288;

struct alignas(256) Q4RowTile64 {
    uint2 q[64][32];
    uint32_t d[64][8];
};
static_assert(sizeof(Q4RowTile64) == 64 * k_q4_tile_bytes);
constexpr int k_q4_max_top_k = 16;

template <int M, int MaxBlocks>
__global__ void __launch_bounds__(128, 4)
q4_topk_mma_kernel(const Q4RowTile64* __restrict__ q4_tiles, int cols, int prefix_vocab, int top_k,
                   const int32_t* __restrict__ q8_qs, const float* __restrict__ q8_d,
                   float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids,
                   int total_chunks) {
    constexpr int k_warps = 4;
    constexpr int k_threads = k_warps * 32;
    __shared__ int32_t sm_qs[MaxBlocks][M][9];
    __shared__ float sm_d[MaxBlocks][M];
    __shared__ float sm_red[2][k_warps][M][17];
    __shared__ float sm_vals[M][k_q4_max_top_k];
    __shared__ int32_t sm_ids[M][k_q4_max_top_k];
    __shared__ float sm_kth_v[M];
    __shared__ int32_t sm_kth_i[M];

    const int tid = static_cast<int>(threadIdx.x);
    const int nblocks = cols >> 5;
    for (int i = tid; i < M * nblocks * 8; i += k_threads) {
        const int m = i / (nblocks * 8);
        const int rem = i - m * (nblocks * 8);
        sm_qs[rem >> 3][m][rem & 7] = __ldg(q8_qs + i);
    }
    for (int i = tid; i < M * nblocks; i += k_threads) {
        const int m = i / nblocks;
        const int b = i - m * nblocks;
        sm_d[b][m] = __ldg(q8_d + i);
    }
    for (int i = tid; i < M * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        sm_vals[pm][pk] = -INFINITY;
        sm_ids[pm][pk] = 0x7FFFFFFF;
    }
    if (tid < M) {
        sm_kth_v[tid] = -INFINITY;
        sm_kth_i[tid] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int col0 = 2 * t;
    const int col1 = col0 + 1;
    const int blk0 = (warp * nblocks) >> 2;
    const int blk1 = ((warp + 1) * nblocks) >> 2;
    const int n_tiles = (prefix_vocab + 15) >> 4;
    const int tile_stride = static_cast<int>(gridDim.x);
    const uint64_t wpol = seppia::kernels::l2::policy<seppia::kernels::l2::Evict::first>();
    const int mi = tid >> 4;
    const int ri = tid & 15;
    const int half_w = (tid >> 4) & 1;

    int iter = 0;
    for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < n_tiles;
         tile_idx += tile_stride, ++iter) {
        const Q4RowTile64* rt = q4_tiles + tile_idx;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        auto load_q_vec = [&](int blk) -> uint2 {
            uint2 q;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (seppia::kernels::l2::k_hinted<seppia::kernels::l2::Evict::first>) {
                asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                             : "=r"(q.x), "=r"(q.y)
                             : "l"(&rt->q[blk][lane]), "l"(wpol));
            } else {
                q = __ldg(&rt->q[blk][lane]);
            }
#else
            (void)wpol;
            q = __ldg(&rt->q[blk][lane]);
#endif
            return q;
        };

        if (blk0 < blk1) {
            uint2 q_cur = load_q_vec(blk0);
            uint32_t d_cur = __ldg(&rt->d[blk0][rg]);
#pragma unroll 4
            for (int blk = blk0; blk < blk1; ++blk) {
                uint2 q_next{};
                uint32_t d_next = 0u;
                if (blk + 1 < blk1) {
                    q_next = load_q_vec(blk + 1);
                    d_next = __ldg(&rt->d[blk + 1][rg]);
                }
                const uint32_t a[4] = {
                    static_cast<uint32_t>(
                        __vsub4(static_cast<int>((q_cur.x >> 0) & 0x0F0F0F0Fu), 0x08080808)),
                    static_cast<uint32_t>(
                        __vsub4(static_cast<int>((q_cur.y >> 0) & 0x0F0F0F0Fu), 0x08080808)),
                    static_cast<uint32_t>(
                        __vsub4(static_cast<int>((q_cur.x >> 4) & 0x0F0F0F0Fu), 0x08080808)),
                    static_cast<uint32_t>(
                        __vsub4(static_cast<int>((q_cur.y >> 4) & 0x0F0F0F0Fu), 0x08080808)),
                };
                const uint32_t b0 = (rg < M) ? static_cast<uint32_t>(sm_qs[blk][rg][t]) : 0u;
                const uint32_t b1 = (rg < M) ? static_cast<uint32_t>(sm_qs[blk][rg][4 + t]) : 0u;
                int32_t d_int[4] = {0, 0, 0, 0};
                seppia::kernels::mma_m16n8k32_s8(d_int, a, b0, b1);

                const float2 dw = __half22float2(*reinterpret_cast<const __half2*>(&d_cur));
                const float xd0 = (col0 < M) ? sm_d[blk][col0] : 0.0f;
                const float xd1 = (col1 < M) ? sm_d[blk][col1] : 0.0f;
                acc0 = fmaf(dw.x * xd0, static_cast<float>(d_int[0]), acc0);
                acc1 = fmaf(dw.x * xd1, static_cast<float>(d_int[1]), acc1);
                acc2 = fmaf(dw.y * xd0, static_cast<float>(d_int[2]), acc2);
                acc3 = fmaf(dw.y * xd1, static_cast<float>(d_int[3]), acc3);
                q_cur = q_next;
                d_cur = d_next;
            }
        }

        const int st = iter & 1;
        if (col0 < M) {
            sm_red[st][warp][col0][rg] = acc0;
            sm_red[st][warp][col0][rg + 8] = acc2;
        }
        if (col1 < M) {
            sm_red[st][warp][col1][rg] = acc1;
            sm_red[st][warp][col1][rg + 8] = acc3;
        }
        __syncthreads();

        const int r0 = tile_idx * 16;
        const int row_id = r0 + ri;
        const bool active = (mi < M) && (row_id < prefix_vocab);
        const float sum =
            active ? ((sm_red[st][0][mi][ri] + sm_red[st][1][mi][ri]) +
                      (sm_red[st][2][mi][ri] + sm_red[st][3][mi][ri]))
                   : -INFINITY;
        const bool beat =
            active && seppia::kernels::common::topk_better(sum, row_id, sm_kth_v[mi], sm_kth_i[mi]);
        const uint32_t hit = __ballot_sync(0xFFFFFFFFu, beat);
        if (hit != 0u) {
            if (active) sm_red[st][0][mi][ri] = sum;
            __syncwarp();
            const uint32_t m_bits = (hit >> (half_w * 16)) & 0xFFFFu;
            if (ri == 0 && m_bits != 0u) {
                uint32_t bits = m_bits;
                while (bits != 0u) {
                    const int k = __ffs(static_cast<int>(bits)) - 1;
                    bits &= (bits - 1u);
                    seppia::kernels::common::insert_topk_smem(sm_vals[mi], sm_ids[mi], top_k,
                                                              sm_red[st][0][mi][k], r0 + k);
                }
                sm_kth_v[mi] = sm_vals[mi][top_k - 1];
                sm_kth_i[mi] = sm_ids[mi][top_k - 1];
            }
        }
    }

    __syncthreads();
    for (int i = tid; i < M * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t off =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
             static_cast<std::size_t>(blockIdx.x)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[off] = sm_vals[pm][pk];
        stage_ids[off] = sm_ids[pm][pk];
    }
}

template <int SplitK, bool AddToOut>
void launch_g(bool g32, unsigned grid, const __nv_bfloat16* x, int m, const uint32_t* qw,
              const uint16_t* sc, int rows, int cols, __nv_bfloat16* out, cudaStream_t stream) {
    if (g32) {
        int4_g32_gemv_bf16_kernel<SplitK, AddToOut><<<grid, SplitK * 32, 0, stream>>>(
            x, m, qw, sc, rows, cols, out);
    } else {
        int4_gemv_bf16_kernel<SplitK, AddToOut><<<grid, SplitK * 32, 0, stream>>>(
            x, m, qw, sc, rows, cols, out);
    }
}

template <int SplitK>
void launch_split(bool g32, bool add, unsigned grid, const __nv_bfloat16* x, int m,
                  const uint32_t* qw, const uint16_t* sc, int rows, int cols, __nv_bfloat16* out,
                  cudaStream_t stream) {
    if (add) {
        launch_g<SplitK, true>(g32, grid, x, m, qw, sc, rows, cols, out, stream);
    } else {
        launch_g<SplitK, false>(g32, grid, x, m, qw, sc, rows, cols, out, stream);
    }
}

template <int MM>
void launch_q4(const Q4RowTile64* tiles, int prefix_vocab, int top_k, const int32_t* q8_qs,
               const float* q8_d, float* stage_vals, int32_t* stage_ids, int total_chunks,
               cudaStream_t stream) {
    const int tiles_n = (prefix_vocab + 15) / 16;
    const int blocks = tiles_n < 256 ? tiles_n : 256;
    auto fn = q4_topk_mma_kernel<MM, 64>;
    SEPPIA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100) ==
                     cudaSuccess,
                 "legacy q4 carveout");
    fn<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(tiles, 2048, prefix_vocab, top_k, q8_qs,
                                                          q8_d, stage_vals, stage_ids, total_chunks);
}

constexpr int k_attn_bc = 16;
constexpr int k_attn_q_warps = 2;
constexpr int k_attn_q_tile = k_attn_q_warps * 16;

inline int attn_split_count(int block_size, int q_heads, int kv_heads) noexcept {
    const int gqa = q_heads / kv_heads;
    const int q_tiles = (gqa * block_size + k_attn_q_tile - 1) / k_attn_q_tile;
    const int total = kv_heads * q_tiles;
    const int s = 128 / (total > 0 ? total : 1);
    return (s < 1) ? 1 : ((s > 32) ? 32 : s);
}

template <int HeadDim, bool SplitK>
__global__ void __launch_bounds__(64)
block_attention_mma_kernel(const __nv_bfloat16* __restrict__ q,
                           const __nv_bfloat16* __restrict__ k_blk,
                           const __nv_bfloat16* __restrict__ v_blk,
                           const __nv_bfloat16* __restrict__ k_ring,
                           const __nv_bfloat16* __restrict__ v_ring,
                           __nv_bfloat16* __restrict__ out,
                           float* __restrict__ split_scratch, int block_size, int q_heads,
                           int kv_heads, const int64_t* __restrict__ prefix_len_dev,
                           int64_t prefix_len_scalar, int ring_slots, int sliding_window,
                           bool is_causal, int num_splits) {
    constexpr int k_dch = HeadDim / 8;
    const int kvh = static_cast<int>(blockIdx.x);
    const int q_tile = static_cast<int>(blockIdx.y);
    const int split = SplitK ? static_cast<int>(blockIdx.z) : 0;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = q_heads / kv_heads;
    const int q_per_kvh = gqa * block_size;
    const int q_local_base = q_tile * k_attn_q_tile;

    const int64_t prefix_len = prefix_len_dev != nullptr ? *prefix_len_dev : prefix_len_scalar;
    const int64_t r_lo_all = (prefix_len > static_cast<int64_t>(ring_slots))
                                 ? (prefix_len - static_cast<int64_t>(ring_slots))
                                 : int64_t{0};
    int64_t k_min_all = r_lo_all;
    if (sliding_window > 0) {
        const int64_t w_lo0 = prefix_len - static_cast<int64_t>(sliding_window - 1);
        if (w_lo0 > k_min_all) k_min_all = w_lo0;
    }
    const int64_t ctx_count_all = (prefix_len > k_min_all) ? (prefix_len - k_min_all) : int64_t{0};
    const int64_t total_k_all = ctx_count_all + static_cast<int64_t>(block_size);

    int64_t t_begin = 0;
    int64_t t_end = total_k_all;
    if constexpr (SplitK) {
        const int64_t total_tiles = (total_k_all + k_attn_bc - 1) / k_attn_bc;
        const int64_t tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
        t_begin = static_cast<int64_t>(split) * tiles_per_split * k_attn_bc;
        const int64_t t_cap = (static_cast<int64_t>(split) + 1) * tiles_per_split * k_attn_bc;
        t_end = (t_cap < total_k_all) ? t_cap : total_k_all;
        if (t_begin >= t_end) {
            if (tid < k_attn_q_tile) {
                const int q_local = q_local_base + tid;
                if (q_local < q_per_kvh) {
                    const int qh_off = q_local / block_size;
                    const int qi = q_local - qh_off * block_size;
                    const int qh = kvh * gqa + qh_off;
                    const std::size_t vec_idx =
                        (static_cast<std::size_t>(qh) * static_cast<std::size_t>(block_size) +
                         static_cast<std::size_t>(qi)) *
                            static_cast<std::size_t>(num_splits) +
                        static_cast<std::size_t>(split);
                    float* dst = split_scratch + vec_idx * (HeadDim + 4);
                    dst[HeadDim] = -INFINITY;
                    dst[HeadDim + 1] = 0.0f;
                }
            }
            return;
        }
    }

    __shared__ __align__(16) uint16_t sm_q[k_attn_q_tile * HeadDim];
    __shared__ __align__(16) uint16_t sm_k[k_attn_bc * HeadDim];
    __shared__ __align__(16) uint16_t sm_v[k_attn_bc * HeadDim];

    const int q_dim = q_heads * HeadDim;
    const int kv_dim = kv_heads * HeadDim;

    for (int i = tid; i < k_attn_q_tile * k_dch; i += 64) {
        const int r = i / k_dch;
        const int ch = i - r * k_dch;
        const int q_local = q_local_base + r;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (q_local < q_per_kvh) {
            const int qh_off = q_local / block_size;
            const int qi = q_local - qh_off * block_size;
            const int qh = kvh * gqa + qh_off;
            const std::size_t off =
                static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_dim) +
                static_cast<std::size_t>(qh) * HeadDim + static_cast<std::size_t>(ch * 8);
            qv = __ldg(reinterpret_cast<const uint4*>(q + off));
        }
        *reinterpret_cast<uint4*>(sm_q + seppia::kernels::swizzle_chunk<k_dch>(r, ch)) = qv;
    }
    __syncthreads();

    int64_t k_lo[2] = {0, 0};
    int64_t k_hi[2] = {-1, -1};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int q_local = q_local_base + warp * 16 + (lane >> 2) + r * 8;
        if (q_local < q_per_kvh) {
            const int qi = q_local % block_size;
            const int64_t q_pos = prefix_len + static_cast<int64_t>(qi);
            int64_t lo = r_lo_all;
            if (sliding_window > 0) {
                const int64_t w_lo = q_pos - static_cast<int64_t>(sliding_window - 1);
                if (w_lo > lo) lo = w_lo;
            }
            k_lo[r] = lo;
            k_hi[r] = is_causal ? q_pos : (prefix_len + static_cast<int64_t>(block_size - 1));
        }
    }

    const float scale_log2e = rsqrtf(static_cast<float>(HeadDim)) * 1.44269504088896340736f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    float o[k_dch][4];
#pragma unroll
    for (int dt = 0; dt < k_dch; ++dt) {
        o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    }

    int64_t tile_slot0 =
        (t_begin < ctx_count_all) ? ((k_min_all + t_begin) % static_cast<int64_t>(ring_slots)) : 0;

    constexpr int k_rows_per_step = 64 / k_dch;
    constexpr int k_load_steps = k_attn_bc / k_rows_per_step;
    const int row_in_step = tid / k_dch;
    const int ch = tid - row_in_step * k_dch;

    for (int64_t t0 = t_begin; t0 < t_end; t0 += k_attn_bc) {
#pragma unroll
        for (int s = 0; s < k_load_steps; ++s) {
            const int kr = s * k_rows_per_step + row_in_step;
            const int64_t t = t0 + static_cast<int64_t>(kr);
            const bool valid_row = (t < t_end);
            const __nv_bfloat16* k_src = k_blk;
            const __nv_bfloat16* v_src = v_blk;
            if (valid_row) {
                if (t < ctx_count_all) {
                    int64_t slot = tile_slot0 + static_cast<int64_t>(kr);
                    if (ring_slots >= k_attn_bc) {
                        if (slot >= ring_slots) slot -= ring_slots;
                    } else {
                        slot %= static_cast<int64_t>(ring_slots);
                    }
                    const std::size_t off =
                        static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
                        static_cast<std::size_t>(kvh) * HeadDim + static_cast<std::size_t>(ch * 8);
                    k_src = k_ring + off;
                    v_src = v_ring + off;
                } else {
                    const int64_t bi = t - ctx_count_all;
                    const std::size_t off =
                        static_cast<std::size_t>(bi) * static_cast<std::size_t>(kv_dim) +
                        static_cast<std::size_t>(kvh) * HeadDim + static_cast<std::size_t>(ch * 8);
                    k_src = k_blk + off;
                    v_src = v_blk + off;
                }
            }
            const int nbytes = valid_row ? 16 : 0;
            seppia::kernels::cp_async16(
                sm_k + seppia::kernels::swizzle_chunk<k_dch>(kr, ch), k_src, nbytes);
            seppia::kernels::cp_async16(
                sm_v + seppia::kernels::swizzle_chunk<k_dch>(kr, ch), v_src, nbytes);
        }
        seppia::kernels::cp_async_commit();
        if (t0 + k_attn_bc < ctx_count_all) {
            if (ring_slots >= k_attn_bc) {
                tile_slot0 += k_attn_bc;
                if (tile_slot0 >= ring_slots) tile_slot0 -= ring_slots;
            } else {
                tile_slot0 = (k_min_all + t0 + k_attn_bc) % static_cast<int64_t>(ring_slots);
            }
        }
        seppia::kernels::cp_async_wait<0>();
        __syncthreads();

        float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int kk = 0; kk < k_dch / 2; ++kk) {
            uint32_t qa[4];
            seppia::kernels::ldmatrix_x4(
                qa, sm_q + seppia::kernels::swizzle_chunk<k_dch>(warp * 16 + (lane & 15),
                                                                 kk * 2 + (lane >> 4)));
            uint32_t kb[4];
            seppia::kernels::ldmatrix_x4(
                kb, sm_k + seppia::kernels::swizzle_chunk<k_dch>((lane & 7) + ((lane >> 4) << 3),
                                                                 kk * 2 + ((lane >> 3) & 1)));
            seppia::kernels::mma_m16n8k16_bf16(sc[0], qa, kb[0], kb[1]);
            seppia::kernels::mma_m16n8k16_bf16(sc[1], qa, kb[2], kb[3]);
        }

        float rmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = e >> 1;
                const int kr = nt * 8 + (lane & 3) * 2 + (e & 1);
                const int64_t t = t0 + static_cast<int64_t>(kr);
                const int64_t k_pos = k_min_all + t;
                const bool ok = (t < t_end) && (k_pos >= k_lo[r]) && (k_pos <= k_hi[r]);
                const float x = ok ? (sc[nt][e] * scale_log2e) : -INFINITY;
                sc[nt][e] = x;
                rmax[r] = fmaxf(rmax[r], x);
            }
        }

        float mref[2];
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 1));
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 2));
            if (rmax[r] == -INFINITY) {
                alpha[r] = 1.0f;
                mref[r] = (m[r] == -INFINITY) ? 0.0f : m[r];
            } else {
                const float m_new = fmaxf(m[r], rmax[r]);
                alpha[r] = (m[r] == -INFINITY) ? 0.0f : seppia::kernels::ex2_approx_ftz(m[r] - m_new);
                m[r] = m_new;
                mref[r] = m_new;
                l[r] *= alpha[r];
            }
        }
        if (__any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
            for (int dt = 0; dt < k_dch; ++dt) {
                o[dt][0] *= alpha[0];
                o[dt][1] *= alpha[0];
                o[dt][2] *= alpha[1];
                o[dt][3] *= alpha[1];
            }
        }

        uint32_t pa[4];
        {
            const float p00 = seppia::kernels::ex2_approx_ftz(sc[0][0] - mref[0]);
            const float p01 = seppia::kernels::ex2_approx_ftz(sc[0][1] - mref[0]);
            const float p02 = seppia::kernels::ex2_approx_ftz(sc[0][2] - mref[1]);
            const float p03 = seppia::kernels::ex2_approx_ftz(sc[0][3] - mref[1]);
            const float p10 = seppia::kernels::ex2_approx_ftz(sc[1][0] - mref[0]);
            const float p11 = seppia::kernels::ex2_approx_ftz(sc[1][1] - mref[0]);
            const float p12 = seppia::kernels::ex2_approx_ftz(sc[1][2] - mref[1]);
            const float p13 = seppia::kernels::ex2_approx_ftz(sc[1][3] - mref[1]);
            l[0] += p00 + p01 + p10 + p11;
            l[1] += p02 + p03 + p12 + p13;
            pa[0] = seppia::kernels::pack_bf16x2(p00, p01);
            pa[1] = seppia::kernels::pack_bf16x2(p02, p03);
            pa[2] = seppia::kernels::pack_bf16x2(p10, p11);
            pa[3] = seppia::kernels::pack_bf16x2(p12, p13);
        }

#pragma unroll
        for (int dp = 0; dp < k_dch / 2; ++dp) {
            uint32_t vb[4];
            seppia::kernels::ldmatrix_x4_trans(
                vb, sm_v + seppia::kernels::swizzle_chunk<k_dch>((lane & 7) + ((lane >> 3) & 1) * 8,
                                                                 dp * 2 + (lane >> 4)));
            seppia::kernels::mma_m16n8k16_bf16(o[2 * dp], pa, vb[0], vb[1]);
            seppia::kernels::mma_m16n8k16_bf16(o[2 * dp + 1], pa, vb[2], vb[3]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 1);
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 2);
        const int q_local = q_local_base + warp * 16 + (lane >> 2) + r * 8;
        if (q_local >= q_per_kvh) continue;
        const int qh_off = q_local / block_size;
        const int qi = q_local - qh_off * block_size;
        const int qh = kvh * gqa + qh_off;
        if constexpr (SplitK) {
            const std::size_t vec_idx =
                (static_cast<std::size_t>(qh) * static_cast<std::size_t>(block_size) +
                 static_cast<std::size_t>(qi)) *
                    static_cast<std::size_t>(num_splits) +
                static_cast<std::size_t>(split);
            float* dst = split_scratch + vec_idx * (HeadDim + 4);
            if ((lane & 3) == 0) {
                dst[HeadDim] = m[r];
                dst[HeadDim + 1] = l[r];
            }
#pragma unroll
            for (int dt = 0; dt < k_dch; ++dt) {
                *reinterpret_cast<float2*>(dst + dt * 8 + (lane & 3) * 2) =
                    make_float2(o[dt][r * 2], o[dt][r * 2 + 1]);
            }
        } else {
            const float inv = (l[r] > 0.0f) ? (1.0f / l[r]) : 0.0f;
            const std::size_t row_off =
                static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_dim) +
                static_cast<std::size_t>(qh) * HeadDim;
#pragma unroll
            for (int dt = 0; dt < k_dch; ++dt) {
                *reinterpret_cast<uint32_t*>(out + row_off + dt * 8 + (lane & 3) * 2) =
                    seppia::kernels::pack_bf16x2(o[dt][r * 2] * inv, o[dt][r * 2 + 1] * inv);
            }
        }
    }
}

template <int HeadDim>
__global__ void __launch_bounds__(32)
block_attention_reduce_kernel(const float* __restrict__ split_scratch,
                              __nv_bfloat16* __restrict__ out, int block_size, int q_heads,
                              int num_splits) {
    constexpr int k_vec = (HeadDim == 128) ? 4 : 2;
    const int qh = static_cast<int>(blockIdx.x);
    const int qi = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int q_dim = q_heads * HeadDim;
    const std::size_t q_vec_idx =
        static_cast<std::size_t>(qh) * static_cast<std::size_t>(block_size) +
        static_cast<std::size_t>(qi);
    const float* base =
        split_scratch + q_vec_idx * static_cast<std::size_t>(num_splits) * (HeadDim + 4);

    float m_all = -INFINITY;
    float l_all = 0.0f;
    float acc[k_vec] = {};
    for (int s = 0; s < num_splits; ++s) {
        const float* sp = base + static_cast<std::size_t>(s) * (HeadDim + 4);
        const float ls = sp[HeadDim + 1];
        if (ls <= 0.0f) continue;
        const float ms = sp[HeadDim];
        const float m_new = fmaxf(m_all, ms);
        const float w_old =
            (m_all == -INFINITY) ? 0.0f : seppia::kernels::ex2_approx_ftz(m_all - m_new);
        const float w_new = seppia::kernels::ex2_approx_ftz(ms - m_new);
        m_all = m_new;
        l_all = fmaf(l_all, w_old, ls * w_new);
        if constexpr (HeadDim == 128) {
            const float4 v = *reinterpret_cast<const float4*>(sp + lane * 4);
            acc[0] = fmaf(acc[0], w_old, v.x * w_new);
            acc[1] = fmaf(acc[1], w_old, v.y * w_new);
            acc[2] = fmaf(acc[2], w_old, v.z * w_new);
            acc[3] = fmaf(acc[3], w_old, v.w * w_new);
        } else {
            const float2 v = *reinterpret_cast<const float2*>(sp + lane * 2);
            acc[0] = fmaf(acc[0], w_old, v.x * w_new);
            acc[1] = fmaf(acc[1], w_old, v.y * w_new);
        }
    }

    const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    const std::size_t out_off =
        static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_dim) +
        static_cast<std::size_t>(qh) * HeadDim + static_cast<std::size_t>(lane * k_vec);
    if constexpr (HeadDim == 128) {
        uint2 raw;
        raw.x = seppia::kernels::pack_bf16x2(acc[0] * inv, acc[1] * inv);
        raw.y = seppia::kernels::pack_bf16x2(acc[2] * inv, acc[3] * inv);
        *reinterpret_cast<uint2*>(out + out_off) = raw;
    } else {
        *reinterpret_cast<uint32_t*>(out + out_off) =
            seppia::kernels::pack_bf16x2(acc[0] * inv, acc[1] * inv);
    }
}

}  // namespace

std::size_t block_attention_scratch_bytes(int block_size, int q_heads, int kv_heads,
                                        int head_dim) noexcept {
    if (block_size <= 0 || q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0) return 0;
    const int splits = attn_split_count(block_size, q_heads, kv_heads);
    if (splits <= 1) return 0;
    return static_cast<std::size_t>(splits) * static_cast<std::size_t>(q_heads) *
           static_cast<std::size_t>(block_size) * static_cast<std::size_t>(head_dim + 4) *
           sizeof(float);
}

void block_attention_impl(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                     const __nv_bfloat16* v_blk, const __nv_bfloat16* k_ring,
                     const __nv_bfloat16* v_ring, __nv_bfloat16* out, int block_size, int q_heads,
                     int kv_heads, int head_dim, const int64_t* prefix_len_dev, int64_t prefix_len,
                     int ring_slots, int sliding_window, bool is_causal, cudaStream_t stream,
                     float* split_scratch, std::size_t split_scratch_bytes) {
    SEPPIA_CHECK(q != nullptr && k_blk != nullptr && v_blk != nullptr && k_ring != nullptr &&
                     v_ring != nullptr && out != nullptr,
                 "dflash2::block_attention: null pointer");
    SEPPIA_CHECK(block_size > 0 && q_heads > 0 && kv_heads > 0 && (q_heads % kv_heads) == 0 &&
                     ring_slots > 0,
                 "dflash2::block_attention: invalid shape");
    SEPPIA_CHECK(head_dim == 64 || head_dim == 128, "dflash2::block_attention: unsupported head_dim");

    const int gqa = q_heads / kv_heads;
    const int q_tiles = (gqa * block_size + k_attn_q_tile - 1) / k_attn_q_tile;
    const std::size_t need_ws = block_attention_scratch_bytes(block_size, q_heads, kv_heads, head_dim);
    int splits = (split_scratch != nullptr && split_scratch_bytes >= need_ws && need_ws > 0)
                     ? attn_split_count(block_size, q_heads, kv_heads)
                     : 1;
    if (splits > 1 && prefix_len_dev == nullptr) {
        const int64_t ctx_max = (prefix_len > static_cast<int64_t>(ring_slots))
                                    ? static_cast<int64_t>(ring_slots)
                                    : (prefix_len > 0 ? prefix_len : 0);
        const int64_t total_max = ctx_max + static_cast<int64_t>(block_size);
        const int max_useful = static_cast<int>((total_max + k_attn_bc - 1) / k_attn_bc);
        if (max_useful < splits) splits = (max_useful > 1) ? max_useful : 1;
    }

    const dim3 grid(static_cast<unsigned>(kv_heads), static_cast<unsigned>(q_tiles),
                    static_cast<unsigned>(splits));
    const dim3 rgrid(static_cast<unsigned>(q_heads), static_cast<unsigned>(block_size));
    auto launch = [&](auto hd_tag) {
        constexpr int k_hd = std::decay_t<decltype(hd_tag)>::value;
        if (splits > 1) {
            block_attention_mma_kernel<k_hd, true><<<grid, 64, 0, stream>>>(
                q, k_blk, v_blk, k_ring, v_ring, out, split_scratch, block_size, q_heads, kv_heads,
                prefix_len_dev, prefix_len, ring_slots, sliding_window, is_causal, splits);
            CUDA_CHECK(cudaGetLastError());
            block_attention_reduce_kernel<k_hd><<<rgrid, 32, 0, stream>>>(
                split_scratch, out, block_size, q_heads, splits);
        } else {
            block_attention_mma_kernel<k_hd, false><<<grid, 64, 0, stream>>>(
                q, k_blk, v_blk, k_ring, v_ring, out, nullptr, block_size, q_heads, kv_heads,
                prefix_len_dev, prefix_len, ring_slots, sliding_window, is_causal, 1);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    if (head_dim == 128) launch(std::integral_constant<int, 128>{});
    else launch(std::integral_constant<int, 64>{});
}

void int4_gemv_bf16(const __nv_bfloat16* x, int m, const uint32_t* qwords, const uint16_t* scales,
                    int rows, int cols, int group_elems, __nv_bfloat16* out, bool add_to_out,
                    cudaStream_t stream) {
    const unsigned grid = static_cast<unsigned>((rows + 15) / 16);
    const int num_groups = cols >> 7;
    const bool g32 = group_elems == 32;
    if (rows <= 2560 && num_groups == 16) {
        launch_split<16>(g32, add_to_out, grid, x, m, qwords, scales, rows, cols, out, stream);
    } else if (rows <= 2560 && num_groups >= 8) {
        launch_split<8>(g32, add_to_out, grid, x, m, qwords, scales, rows, cols, out, stream);
    } else {
        launch_split<4>(g32, add_to_out, grid, x, m, qwords, scales, rows, cols, out, stream);
    }
    SEPPIA_CHECK(cudaGetLastError() == cudaSuccess, "legacy int4 gemv launch");
}

void q4_topk_mma(int m, const void* q4_tiles, int prefix_vocab, int top_k, const int32_t* q8_qs,
                 const float* q8_d, float* stage_vals, int32_t* stage_ids, int total_chunks,
                 cudaStream_t stream) {
    const auto* tiles = static_cast<const Q4RowTile64*>(q4_tiles);
    switch (m) {
        case 2: launch_q4<2>(tiles, prefix_vocab, top_k, q8_qs, q8_d, stage_vals, stage_ids, total_chunks, stream); break;
        case 3: launch_q4<3>(tiles, prefix_vocab, top_k, q8_qs, q8_d, stage_vals, stage_ids, total_chunks, stream); break;
        case 4: launch_q4<4>(tiles, prefix_vocab, top_k, q8_qs, q8_d, stage_vals, stage_ids, total_chunks, stream); break;
        case 5: launch_q4<5>(tiles, prefix_vocab, top_k, q8_qs, q8_d, stage_vals, stage_ids, total_chunks, stream); break;
        case 6: launch_q4<6>(tiles, prefix_vocab, top_k, q8_qs, q8_d, stage_vals, stage_ids, total_chunks, stream); break;
        case 7: launch_q4<7>(tiles, prefix_vocab, top_k, q8_qs, q8_d, stage_vals, stage_ids, total_chunks, stream); break;
        case 8: launch_q4<8>(tiles, prefix_vocab, top_k, q8_qs, q8_d, stage_vals, stage_ids, total_chunks, stream); break;
        default: SEPPIA_CHECK(false, "legacy q4: m must be in 2..8");
    }
    SEPPIA_CHECK(cudaGetLastError() == cudaSuccess, "legacy q4 launch");
}

}  // namespace seppia::test::dflash2_legacy
