// handoff_bench: GPU <-> CPU per-layer handoff cost on this box, inside a CUDA graph, with no expert work.
// Per "layer": publish kernel (1 block) writes a 2.3 KB payload into mapped pinned memory, __threadfence_system,
// st.release.sys of a sequence number taken from a device counter; CPU threads spin (pause or MWAITX) on it,
// write 8 KB * tokens of output (plain or non-temporal stores), release-store done; collect kernel polls done with
// ld.acquire.sys (+ __nanosleep) and copies the output to device memory with ld.global.cv.
// Also: H2D DMA of a 2 MB block that the CPU just read (L2/L3 snoop) vs a cold one.
// Build: nvcc -O3 -arch=sm_86 -std=c++20 -Xcompiler -mmwaitx,-mavx2,-pthread handoff_bench.cu -o handoff_bench
#include <cuda_runtime.h>
#include <immintrin.h>
#include <x86intrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

constexpr int kLayers = 40;
constexpr int kHidden = 2048;
constexpr size_t kPayload = 2368;  // 8 q8_K blocks (2336 B) + header
struct alignas(64) Line { uint32_t v; };

struct Mailbox {
    Line req;              // seq
    Line resp;             // done
    alignas(64) unsigned char payload[kPayload];
    alignas(64) float out[8 * kHidden];
};

__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__global__ void publish(Mailbox* mb, uint32_t* ctr, int payload_bytes) {
    for (int i = threadIdx.x * 16; i < payload_bytes; i += blockDim.x * 16)
        *reinterpret_cast<uint4*>(mb->payload + i) = make_uint4(i, i + 1, i + 2, i + 3);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t s = ++ctr[0];
        st_release_sys(&mb->req.v, s);
    }
}

__global__ void collect(Mailbox* mb, const uint32_t* ctr, float* dst, int tokens, int sleep_ns, uint32_t* timeouts) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const uint32_t want = ctr[0];
        uint64_t t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        ok = 1;
        while (ld_acquire_sys(&mb->resp.v) != want) {
            if (sleep_ns > 0) __nanosleep(sleep_ns);
            uint64_t t1;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
            if (t1 - t0 > 2000000000ull) { ok = 0; atomicAdd(timeouts, 1u); break; }
        }
    }
    __syncthreads();
    if (!ok) return;
    const float4* src = reinterpret_cast<const float4*>(mb->out);
    float4* d = reinterpret_cast<float4*>(dst);
    for (int i = threadIdx.x; i < tokens * kHidden / 4; i += blockDim.x) d[i] = __ldcv(src + i);
}

__global__ void dummy_work(float* p, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = p[i];
    for (int k = 0; k < iters; ++k) v = v * 1.0000001f + 1e-7f;
    p[i] = v;
}

static void pin(int cpu) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}

struct CpuSide {
    Mailbox* mb;
    int mode_wait;   // 0 pause spin, 1 mwaitx
    int nt_store;    // 0 plain, 1 non-temporal
    int tokens;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> served{0};
    void run(int cpu) {
        pin(cpu);
        uint32_t seen = std::atomic_ref(mb->req.v).load(std::memory_order_acquire);
        while (!stop.load(std::memory_order_relaxed)) {
            uint32_t s = std::atomic_ref(mb->req.v).load(std::memory_order_acquire);
            if (s == seen) {
                if (mode_wait == 1) {
                    _mm_monitorx(&mb->req.v, 0, 0);
                    s = std::atomic_ref(mb->req.v).load(std::memory_order_acquire);
                    if (s == seen) { _mm_mwaitx(2, 0, 200000); continue; }
                } else { _mm_pause(); continue; }
            }
            seen = s;
            volatile uint32_t sink = 0;
            for (size_t i = 0; i < kPayload; i += 64) sink += mb->payload[i];
            const int n = tokens * kHidden;
            if (nt_store) {
                const __m256 v = _mm256_set1_ps(1.0f);
                for (int i = 0; i < n; i += 8) _mm256_stream_ps(mb->out + i, v);
                _mm_sfence();
            } else {
                for (int i = 0; i < n; ++i) mb->out[i] = 1.0f;
            }
            std::atomic_ref(mb->resp.v).store(s, std::memory_order_release);
            served.fetch_add(1, std::memory_order_relaxed);
        }
    }
};

static double graph_us(cudaStream_t st, cudaGraphExec_t ge, int reps) {
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st));
    std::vector<float> v;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); v.push_back(ms * 1000.f);
    }
    std::sort(v.begin(), v.end());
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return v[v.size() / 2];
}

static cudaGraphExec_t build(cudaStream_t st, Mailbox* mbd, uint32_t* ctr, float* dst, int tokens, int sleep_ns, uint32_t* to, bool with_handoff, float* work, int work_iters) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < kLayers; ++l) {
        if (work) dummy_work<<<46, 256, 0, st>>>(work, 46 * 256, work_iters);
        if (with_handoff) {
            publish<<<1, 256, 0, st>>>(mbd, ctr, (int)kPayload);
            collect<<<1, 256, 0, st>>>(mbd, ctr, dst, tokens, sleep_ns, to);
        }
    }
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphDestroy(g));
    return ge;
}

int main(int argc, char** argv) {
    const int cpu = argc > 1 ? std::atoi(argv[1]) : 2;
    pin(0);
    Mailbox* mb; CK(cudaHostAlloc(&mb, sizeof(Mailbox), cudaHostAllocMapped));
    std::memset(mb, 0, sizeof(Mailbox));
    Mailbox* mbd; CK(cudaHostGetDevicePointer(&mbd, mb, 0));
    uint32_t *ctr, *to; float *dst, *work;
    CK(cudaMalloc(&ctr, 64)); CK(cudaMemset(ctr, 0, 64));
    CK(cudaMalloc(&to, 64)); CK(cudaMemset(to, 0, 64));
    CK(cudaMalloc(&dst, 8 * kHidden * 4));
    CK(cudaMalloc(&work, 46 * 256 * 4)); CK(cudaMemset(work, 0, 46 * 256 * 4));
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    std::printf("# handoff_bench: %d layers per graph, CPU responder on cpu %d\n", kLayers, cpu);
    cudaGraphExec_t base = build(st, mbd, ctr, dst, 1, 0, to, false, work, 0);
    const double t_base = graph_us(st, base, 200);
    std::printf("empty graph (40 x dummy kernel): %.1f us\n", t_base);
    for (int mode_wait : {0, 1}) {
        for (int nt : {0, 1}) {
            for (int tokens : {1, 4}) {
                for (int sl : {0, 100}) {
                    CpuSide cs{mbd ? mb : mb, mode_wait, nt, tokens};
                    std::thread th([&] { cs.run(cpu); });
                    cudaGraphExec_t ge = build(st, mbd, ctr, dst, tokens, sl, to, true, work, 0);
                    const double t = graph_us(st, ge, 200);
                    cs.stop = true; th.join();
                    CK(cudaGraphExecDestroy(ge));
                    std::printf("handoff wait=%s store=%s tokens=%d gpu_sleep=%dns: graph %.1f us -> %.2f us per layer (minus dummy %.2f)\n",
                                mode_wait ? "mwaitx" : "pause", nt ? "nt" : "plain", tokens, sl, t, t / kLayers, (t - t_base) / kLayers);
                }
            }
        }
    }
    {
        CpuSide cs{mb, 0, 0, 1};
        std::thread th([&] { cs.run(cpu); });
        cudaGraphExec_t g0 = build(st, mbd, ctr, dst, 1, 0, to, false, work, 2000);
        cudaGraphExec_t g1 = build(st, mbd, ctr, dst, 1, 0, to, true, work, 2000);
        const double a = graph_us(st, g0, 100), b = graph_us(st, g1, 100);
        cs.stop = true; th.join();
        std::printf("with ~%.0f us of GPU work per layer: %.1f us vs %.1f us -> handoff adds %.2f us per layer\n",
                    a / kLayers, b, a, (b - a) / kLayers);
    }
    uint32_t h_to = 0; CK(cudaMemcpy(&h_to, to, 4, cudaMemcpyDeviceToHost));
    std::printf("timeouts: %u\n", h_to);

    // DMA of a 2 MB block: cold vs just read by the CPU (snoop hit in L2/L3)
    const size_t blk = 2u << 20, evict = 256u << 20;
    unsigned char* host; CK(cudaHostAlloc(&host, blk + evict, cudaHostAllocDefault));
    std::memset(host, 1, blk + evict);
    void* dev; CK(cudaMalloc(&dev, blk));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int warm : {0, 1, 0, 1}) {
        std::vector<float> v;
        for (int r = 0; r < 30; ++r) {
            volatile uint64_t sink = 0;
            for (size_t i = 0; i < evict; i += 64) sink += host[blk + i];
            if (warm) for (size_t i = 0; i < blk; i += 64) sink += host[i];
            CK(cudaEventRecord(a, st));
            CK(cudaMemcpyAsync(dev, host, blk, cudaMemcpyHostToDevice, st));
            CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b)); v.push_back(ms * 1000.f);
        }
        std::sort(v.begin(), v.end());
        std::printf("H2D DMA 2 MB, source %s: median %.1f us (%.1f GB/s)\n", warm ? "just read by CPU (cache)" : "cold (DRAM)", v[v.size() / 2], blk / (v[v.size() / 2] * 1e3));
    }
    return 0;
}
