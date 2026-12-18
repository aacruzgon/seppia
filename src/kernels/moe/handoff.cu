#include "kernels/moe/handoff.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/cpu/mailbox.h"

#include <cuda_bf16.h>

namespace seppia::kernels::moe::handoff {
namespace {

namespace mb = seppia::kernels::cpu;
static_assert(k_max_tokens == mb::k_max_tokens);

constexpr int k_threads = 256;
constexpr int k_max_experts = 256;

struct PublishSmem {
    uint32_t mask[k_max_experts];
    float wts[k_max_experts][mb::k_max_tokens];
    int32_t any_slot[mb::k_max_tokens];
    int warp_count[k_threads / 32];
    int cpu_entries;
    int cpu_experts;
};

__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_relaxed_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ void quantize_block(const uint16_t* __restrict__ x, mb::BlockQ8K* __restrict__ y, int lane) {
    const uint4 raw = *reinterpret_cast<const uint4*>(x + 8 * lane);
    const auto* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float iscale = amax > 0.0f ? 127.0f / amax : 0.0f;
    uint32_t packed[2] = {0u, 0u};
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(v[i] * iscale);
        sum += q;
        packed[i >> 2] |= (static_cast<uint32_t>(q) & 0xffu) << (8 * (i & 3));
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    auto* qs = reinterpret_cast<uint32_t*>(y->qs + 8 * lane);
    qs[0] = packed[0];
    qs[1] = packed[1];
    if ((lane & 1) == 0) y->bsums[lane >> 1] = static_cast<int16_t>(sum);
    if (lane == 0) y->d = amax / 127.0f;
}

__device__ __forceinline__ unsigned long long min_u64(unsigned long long a, unsigned long long b) {
    return a < b ? a : b;
}

__device__ unsigned long long block_min_u64(unsigned long long key, unsigned long long* warp_min, int lane,
                                            int warp) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) key = min_u64(key, __shfl_xor_sync(0xffffffffu, key, o));
    if (lane == 0) warp_min[warp] = key;
    __syncthreads();
    unsigned long long best = ~0ull;
#pragma unroll
    for (int w = 0; w < k_threads / 32; ++w) best = min_u64(best, warp_min[w]);
    __syncthreads();
    return best;
}

__device__ __forceinline__ uint32_t ordered_key(float k) {
    const uint32_t b = __float_as_uint(k);
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ unsigned long long victim_key(const cache::Table& t, int tid, int live,
                                                         uint32_t clock) {
    if (tid <= 0 || tid >= live) return ~0ull;
    const int e = t.slot_expert[tid];
    const bool empty = e < 0;
    const uint32_t st = t.slot_stamp[tid];
    if (!empty && st == clock) return ~0ull;
    const uint32_t rank = empty ? 0u
                          : t.lfu_lambda > 0.0f ? min(ordered_key(t.expert_key[e]), 0xfffffffeu) + 1u
                                                 : st + 1u;
    return (static_cast<unsigned long long>(rank) << 32) | static_cast<unsigned>(tid);
}

__device__ __forceinline__ float lfu_bump(float key, float now, int uses) {
    return now + __logf(__expf(fmaxf(key - now, -80.0f)) + static_cast<float>(uses));
}

template <bool Admit>
__global__ void __launch_bounds__(k_threads)
publish_kernel(cache::Table t, int layer, const int32_t* __restrict__ top_idx,
               const float* __restrict__ top_wts, const uint16_t* __restrict__ x, int tokens,
               int top_k, int32_t* __restrict__ gpu_idx, float* __restrict__ gpu_wts,
               int32_t* __restrict__ split_idx, std::byte* mailbox, uint32_t* ctl, uint32_t* __restrict__ miss_stamp, int hidden,
               bool promote, int gpu_fills) {
    __shared__ PublishSmem sh;
    __shared__ unsigned long long warp_min[k_threads / 32];
    __shared__ int promote_expert;
    __shared__ int pull_slot[k_max_experts];
    __shared__ int uses[k_max_experts];
    __shared__ int pulls;
    __shared__ int rejects;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n = tokens * top_k;
    const uint32_t clock = t.ctl[0] + 1u;
    const uint32_t token_clock = t.ctl[cache::k_ctl_lfu_tokens] + static_cast<uint32_t>(tokens);
    const mb::MailboxLayout layout = mb::mailbox_layout(hidden);
    const bool lfu = t.lfu_lambda > 0.0f;
    if (tid < t.experts) {
        sh.mask[tid] = 0u;
        pull_slot[tid] = -1;
        uses[tid] = 0;
    }
    if (tid < tokens) sh.any_slot[tid] = 0;
    if (tid == 0) {
        sh.cpu_entries = 0;
        sh.cpu_experts = 0;
        promote_expert = k_max_experts;
        pulls = 0;
        rejects = 0;
    }
    __syncthreads();

    int slot = -1;
    if (tid < n) {
        const int e = top_idx[tid];
        slot = t.expert_slot[e];
        const int tok = tid / top_k;
        if (lfu) atomicAdd(&uses[e], 1);
        if (slot >= 0) {
            sh.any_slot[tok] = slot;
            t.slot_stamp[slot] = clock;
        } else {
            if (atomicOr(&sh.mask[e], 1u << tok) == 0u) atomicAdd(&sh.cpu_experts, 1);
            atomicAdd(&sh.cpu_entries, 1);
            sh.wts[e][tok] = top_wts[tid];
        }
    }
    __syncthreads();
    if (lfu) {
        if (tid < t.experts && uses[tid] > 0) {
            const uint32_t lfu_now = cache::lfu_clock(clock, token_clock, t.lfu_per_token);
            t.expert_key[tid] = lfu_bump(t.expert_key[tid], static_cast<float>(lfu_now) * t.lfu_lambda, uses[tid]);
        }
        __syncthreads();
    }
    const int live = static_cast<int>(t.ctl[3]);
    const int max_pulls = min(gpu_fills, sh.cpu_experts - 1);
    for (int tries = 0; tries < max_pulls; ++tries) {
        unsigned long long ck = ~0ull;
        if (tid < t.experts && sh.mask[tid] != 0u && pull_slot[tid] == -1) {
            const uint32_t pref = lfu ? ~ordered_key(t.expert_key[tid]) : 0u;
            ck = (static_cast<unsigned long long>(32 - __popc(sh.mask[tid])) << 40) |
                 (static_cast<unsigned long long>(pref) << 8) | static_cast<unsigned>(tid);
        }
        ck = block_min_u64(ck, warp_min, lane, warp);
        const unsigned long long vk = block_min_u64(victim_key(t, tid, live, clock), warp_min, lane, warp);
        if (ck == ~0ull || vk == ~0ull) break;
        if (tid == 0) {
            const int e = static_cast<int>(ck & 0xffu);
            const int v = static_cast<int>(vk & 0xffffffffu);
            const int old = t.slot_expert[v];
            if (Admit && old >= 0 && t.expert_key[e] <= t.expert_key[old]) {
                pull_slot[e] = -2;
                ++rejects;
            } else {
                if (old >= 0) t.expert_slot[old] = -1;
                t.expert_slot[e] = v;
                t.slot_expert[v] = e;
                t.slot_stamp[v] = clock;
                t.job_slot[pulls] = v;
                t.job_expert[pulls] = e;
                pull_slot[e] = v;
                ++pulls;
            }
        }
        __syncthreads();
    }
    const bool pulled = tid < n && slot < 0 && pull_slot[top_idx[tid]] >= 0;
    if (pulled) slot = pull_slot[top_idx[tid]];
    if (tid < n) {
        const int placeholder = tokens == 1 ? sh.any_slot[tid / top_k] : -1;
        gpu_idx[tid] = slot >= 0 ? slot : placeholder;
        gpu_wts[tid] = slot >= 0 ? top_wts[tid] : 0.0f;
        if (split_idx != nullptr) {
            split_idx[tid] = pulled ? -1 : (slot >= 0 ? slot : placeholder);
            split_idx[n + tid] = pulled ? slot : -1;
        }
    }

    const uint32_t mask = (tid < t.experts && pull_slot[tid] < 0) ? sh.mask[tid] : 0u;
    if (mask != 0u && promote && miss_stamp != nullptr) {
        uint32_t* stamp = miss_stamp + static_cast<std::size_t>(layer) * t.experts + tid;
        const uint32_t last = *stamp;
        if (last != 0u && clock - last <= k_admit_window) atomicMin(&promote_expert, tid);
        *stamp = clock;
    }
    const unsigned ballot = __ballot_sync(0xffffffffu, mask != 0u);
    if (lane == 0) sh.warp_count[warp] = __popc(ballot);
    __syncthreads();
    int base = 0;
    int total = 0;
    for (int w = 0; w < k_threads / 32; ++w) {
        if (w < warp) base += sh.warp_count[w];
        total += sh.warp_count[w];
    }
    if (mask != 0u) {
        auto* jobs = reinterpret_cast<mb::Job*>(mailbox + layout.jobs);
        mb::Job job{};
        job.expert = tid;
        job.token_mask = mask;
#pragma unroll
        for (int k = 0; k < mb::k_max_tokens; ++k) job.weight[k] = ((mask >> k) & 1u) ? sh.wts[tid][k] : 0.0f;
        jobs[base + __popc(ballot & ((1u << lane) - 1u))] = job;
    }
    if (total > 0) {
        auto* act = reinterpret_cast<mb::BlockQ8K*>(mailbox + layout.act);
        const int blocks = tokens * layout.act_blocks;
        for (int b = warp; b < blocks; b += k_threads / 32) {
            const int tok = b / layout.act_blocks;
            const int blk = b - tok * layout.act_blocks;
            quantize_block(x + static_cast<std::size_t>(tok) * hidden + blk * mb::k_block_elems,
                           act + static_cast<std::size_t>(tok) * layout.act_blocks + blk, lane);
        }
    }

    unsigned long long key = victim_key(t, tid, live, clock);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) key = min_u64(key, __shfl_xor_sync(0xffffffffu, key, o));
    if (lane == 0) warp_min[warp] = key;
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        unsigned long long best = ~0ull;
        for (int w = 0; w < k_threads / 32; ++w) best = min_u64(best, warp_min[w]);
        const int cand = promote_expert;
        uint32_t jobs = static_cast<uint32_t>(pulls);
        if (gpu_fills == 0 && cand < t.experts && best != ~0ull) {
            const int victim = static_cast<int>(best & 0xffffffffu);
            const int old = t.slot_expert[victim];
            if (old >= 0) t.expert_slot[old] = -1;
            t.expert_slot[cand] = victim;
            t.slot_expert[victim] = cand;
            t.slot_stamp[victim] = clock;
            t.job_slot[0] = victim;
            t.job_expert[0] = cand;
            jobs = 1u;
        }
        t.ctl[2] = jobs;
        t.ctl[0] = clock;
        t.ctl[cache::k_ctl_lfu_tokens] = token_clock;
        ctl[1] = static_cast<uint32_t>(total);
        t.stats->hits += static_cast<unsigned long long>(n - sh.cpu_entries);
        t.stats->misses += static_cast<unsigned long long>(sh.cpu_entries);
        t.stats->fill_jobs += static_cast<unsigned long long>(pulls);
        t.stats->cpu_jobs += static_cast<unsigned long long>(total);
        if (Admit) t.stats->admit_rejects += static_cast<unsigned long long>(rejects);
        if (total > 0) {
            auto* req = reinterpret_cast<mb::Request*>(mailbox + layout.request);
            req->layer = layer;
            req->tokens = tokens;
            req->jobs = total;
            __threadfence_system();
            const uint32_t seq = ctl[0] + 1u;
            ctl[0] = seq;
            st_release_sys(&req->seq, seq);
        }
    }
}

__global__ void __launch_bounds__(k_threads)
prefetch_kernel(cache::Table t, const int32_t* __restrict__ idx, const float* __restrict__ wts, int n,
                int max_fills) {
    __shared__ float score[k_max_experts];
    __shared__ unsigned long long warp_min[k_threads / 32];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t clock = t.ctl[0] + 1u;
    const int live = static_cast<int>(t.ctl[3]);
    if (tid < t.experts) score[tid] = 0.0f;
    __syncthreads();
    if (tid < n) {
        const int e = idx[tid];
        atomicAdd(&score[e], fmaxf(wts[tid], 1e-20f));
        const int slot = t.expert_slot[e];
        if (slot >= 0) t.slot_stamp[slot] = clock;
    }
    __syncthreads();
    bool cand = tid < t.experts && score[tid] > 0.0f && t.expert_slot[tid] < 0;
    int fills = 0;
    for (; fills < max_fills; ++fills) {
        unsigned long long ck = ~0ull;
        if (cand) {
            ck = (static_cast<unsigned long long>(0xffffffffu - __float_as_uint(score[tid])) << 32) |
                 static_cast<unsigned>(tid);
        }
        ck = block_min_u64(ck, warp_min, lane, warp);
        const unsigned long long vk = block_min_u64(victim_key(t, tid, live, clock), warp_min, lane, warp);
        if (ck == ~0ull || vk == ~0ull) break;
        const int e = static_cast<int>(ck & 0xffffffffu);
        if (tid == 0) {
            const int v = static_cast<int>(vk & 0xffffffffu);
            const int old = t.slot_expert[v];
            if (old >= 0) t.expert_slot[old] = -1;
            t.expert_slot[e] = v;
            t.slot_expert[v] = e;
            t.slot_stamp[v] = clock;
            t.job_slot[fills] = v;
            t.job_expert[fills] = e;
        }
        if (tid == e) cand = false;
        __syncthreads();
    }
    if (tid == 0) {
        t.ctl[2] = static_cast<uint32_t>(fills);
        t.stats->prefetch_jobs += static_cast<unsigned long long>(fills);
    }
}

__device__ void note_error(uint32_t* error, uint32_t flag, int counter, int layer) {
    st_release_sys(error + counter, ld_relaxed_sys(error + counter) + 1u);
    if (ld_relaxed_sys(error + k_error_first_layer) == 0u) {
        st_release_sys(error + k_error_first_layer, static_cast<uint32_t>(layer) + 1u);
    }
    st_release_sys(error + k_error_flags, ld_relaxed_sys(error + k_error_flags) | flag);
}

__global__ void __launch_bounds__(k_threads)
collect_kernel(const std::byte* mailbox, const uint32_t* ctl, uint32_t* error, int tokens, int hidden,
               float* __restrict__ rows, std::size_t stride, long long timeout_ns) {
    __shared__ int ok;
    const int tid = static_cast<int>(threadIdx.x);
    if (ctl[1] == 0u) return;
    const mb::MailboxLayout layout = mb::mailbox_layout(hidden);
    if (tid == 0) {
        const auto* resp = reinterpret_cast<const mb::Response*>(mailbox + layout.response);
        const auto* done = reinterpret_cast<const uint32_t*>(&resp->done);
        const uint32_t want = ctl[0];
        const int layer = reinterpret_cast<const mb::Request*>(mailbox + layout.request)->layer;
        const unsigned long long t0 = global_ns();
        int state = 1;
        while (ld_relaxed_sys(done) != want) {
            if (static_cast<long long>(global_ns() - t0) > timeout_ns) {
                state = 0;
                note_error(error, k_error_timeout, k_error_timeouts, layer);
                break;
            }
        }
        if (state == 1) {
            (void)ld_acquire_sys(done);
            const auto* status = reinterpret_cast<const uint32_t*>(&resp->status);
            if (ld_relaxed_sys(status) != static_cast<uint32_t>(mb::Status::ok)) {
                state = 0;
                note_error(error, k_error_status, k_error_bad_status, layer);
            }
        }
        ok = state;
    }
    __syncthreads();
    if (!ok) return;
    const auto* out = reinterpret_cast<const float4*>(mailbox + layout.out);
    const int vec = hidden / 4;
    for (int i = tid; i < tokens * vec; i += k_threads) {
        const int tok = i / vec;
        const int c = i - tok * vec;
        const float4 v = __ldcv(out + i);
        float4* dst = reinterpret_cast<float4*>(rows + static_cast<std::size_t>(tok) * stride) + c;
        float4 r = *dst;
        r.x += v.x;
        r.y += v.y;
        r.z += v.z;
        r.w += v.w;
        *dst = r;
    }
}

}  // namespace

std::size_t miss_stamp_bytes(int layers, int experts) noexcept {
    return static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts) * sizeof(uint32_t);
}

void publish(const cache::Table& t, int layer, const int32_t* top_idx, const float* top_wts,
             const uint16_t* x_bf16, int tokens, int top_k, int32_t* gpu_idx, float* gpu_wts,
             int32_t* split_idx, const Channel& ch, cudaStream_t stream) {
    SEPPIA_CHECK(ch.active() && t.expert_slot != nullptr && t.experts <= k_max_experts &&
                     t.slots <= k_threads,
                 "moe::handoff::publish: inactive channel or table");
    SEPPIA_CHECK(tokens >= 1 && tokens <= mb::k_max_tokens && tokens * top_k <= k_threads &&
                     ch.hidden > 0 && ch.hidden % mb::k_block_elems == 0 && ch.gpu_fills >= 0 &&
                     ch.gpu_fills <= k_max_gpu_fills,
                 "moe::handoff::publish: unsupported shape");
    auto* kernel = ch.admit ? publish_kernel<true> : publish_kernel<false>;
    kernel<<<1, k_threads, 0, stream>>>(t, layer, top_idx, top_wts, x_bf16, tokens, top_k, gpu_idx, gpu_wts,
                                        split_idx, ch.mailbox, ch.ctl, ch.miss_stamp, ch.hidden, ch.promote,
                                        ch.gpu_fills);
    CUDA_CHECK(cudaGetLastError());
}

void prefetch(const cache::Table& t, const int32_t* pred_idx, const float* pred_wts, int tokens,
              int top_k, int max_fills, cudaStream_t stream) {
    SEPPIA_CHECK(pred_idx != nullptr && pred_wts != nullptr && t.expert_slot != nullptr &&
                     t.experts <= k_max_experts && t.slots <= k_threads && tokens >= 1 &&
                     tokens * top_k <= k_threads && max_fills >= 0 && max_fills <= k_max_gpu_fills,
                 "moe::handoff::prefetch: invalid input");
    prefetch_kernel<<<1, k_threads, 0, stream>>>(t, pred_idx, pred_wts, tokens * top_k, max_fills);
    CUDA_CHECK(cudaGetLastError());
}

void collect(const Channel& ch, int tokens, float* rows, std::size_t row_stride_elems,
             cudaStream_t stream) {
    SEPPIA_CHECK(ch.active() && ch.error != nullptr && rows != nullptr && tokens >= 1 && tokens <= mb::k_max_tokens &&
                     row_stride_elems % 4 == 0,
                 "moe::handoff::collect: invalid input");
    collect_kernel<<<1, k_threads, 0, stream>>>(ch.mailbox, ch.ctl, ch.error, tokens, ch.hidden, rows,
                                                row_stride_elems, ch.timeout_ns);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::moe::handoff
