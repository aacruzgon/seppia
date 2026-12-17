// Streaming-read bandwidth on Zen 3: N threads pinned to the given cores, each reads its own buffer
// (default 256 MiB, far beyond L3) with 32-byte AVX2 loads, in one of several variants:
//   plain        : _mm256_load_si256, 4 independent accumulators
//   pf<D>        : plain + _mm_prefetch(T0) D bytes ahead, once per 64-byte line
//   pfnta<D>     : plain + _mm_prefetch(NTA) D bytes ahead
//   nt           : _mm256_stream_load_si256 (MOVNTDQA) on write-back memory
//   chunk<KB>    : plain, but each pass reads KB-sized chunks at random chunk offsets (expert-sized jobs, cold)
// Prints per-thread and total GB/s over a fixed wall time. usage: membench VARIANT SECONDS CORE[,CORE...] [MiB]
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

static std::atomic<bool> g_stop{false};
static std::atomic<int> g_ready{0};
static std::atomic<bool> g_go{false};

struct Result { double bytes = 0; long long sink = 0; };

static void pin(int core) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(core, &s);
    pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
}

template <int Mode>
static inline __m256i read_span(const char* p, size_t n, long dist) {
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    for (size_t i = 0; i < n; i += 128) {
        if constexpr (Mode == 1) { _mm_prefetch(p + i + dist, _MM_HINT_T0); _mm_prefetch(p + i + 64 + dist, _MM_HINT_T0); }
        if constexpr (Mode == 2) { _mm_prefetch(p + i + dist, _MM_HINT_NTA); _mm_prefetch(p + i + 64 + dist, _MM_HINT_NTA); }
        if constexpr (Mode == 3) {
            a0 = _mm256_add_epi32(a0, _mm256_stream_load_si256((const __m256i*)(p + i)));
            a1 = _mm256_add_epi32(a1, _mm256_stream_load_si256((const __m256i*)(p + i + 32)));
            a2 = _mm256_add_epi32(a2, _mm256_stream_load_si256((const __m256i*)(p + i + 64)));
            a3 = _mm256_add_epi32(a3, _mm256_stream_load_si256((const __m256i*)(p + i + 96)));
        } else {
            a0 = _mm256_add_epi32(a0, _mm256_load_si256((const __m256i*)(p + i)));
            a1 = _mm256_add_epi32(a1, _mm256_load_si256((const __m256i*)(p + i + 32)));
            a2 = _mm256_add_epi32(a2, _mm256_load_si256((const __m256i*)(p + i + 64)));
            a3 = _mm256_add_epi32(a3, _mm256_load_si256((const __m256i*)(p + i + 96)));
        }
    }
    return _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
}

static void worker(int core, int mode, long dist, size_t bytes, size_t chunk, Result* r) {
    pin(core);
    char* buf = static_cast<char*>(std::aligned_alloc(4096, bytes + 8192));
    std::memset(buf, 1, bytes + 8192);
    std::mt19937_64 rng(core);
    g_ready.fetch_add(1);
    while (!g_go.load()) std::this_thread::yield();
    __m256i acc = _mm256_setzero_si256();
    double done = 0;
    while (!g_stop.load(std::memory_order_relaxed)) {
        if (chunk) {
            const size_t nchunks = bytes / chunk;
            const size_t off = (rng() % nchunks) * chunk;
            acc = _mm256_add_epi32(acc, read_span<0>(buf + off, chunk, 0));
            done += chunk;
        } else {
            const size_t step = 1 << 20;
            for (size_t off = 0; off < bytes && !g_stop.load(std::memory_order_relaxed); off += step) {
                switch (mode) {
                    case 1: acc = _mm256_add_epi32(acc, read_span<1>(buf + off, step, dist)); break;
                    case 2: acc = _mm256_add_epi32(acc, read_span<2>(buf + off, step, dist)); break;
                    case 3: acc = _mm256_add_epi32(acc, read_span<3>(buf + off, step, dist)); break;
                    default: acc = _mm256_add_epi32(acc, read_span<0>(buf + off, step, dist)); break;
                }
                done += step;
            }
        }
    }
    alignas(32) int v[8]; _mm256_store_si256((__m256i*)v, acc);
    r->bytes = done; r->sink = v[0] + v[7];
    std::free(buf);
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: membench VARIANT SECONDS CORES [MiB]\n"); return 2; }
    const std::string var = argv[1];
    const double secs = std::atof(argv[2]);
    std::vector<int> cores;
    for (char* tok = std::strtok(argv[3], ","); tok; tok = std::strtok(nullptr, ",")) cores.push_back(std::atoi(tok));
    const size_t bytes = (argc > 4 ? std::atol(argv[4]) : 256) << 20;
    int mode = 0; long dist = 0; size_t chunk = 0;
    if (var.rfind("pfnta", 0) == 0) { mode = 2; dist = std::atol(var.c_str() + 5); }
    else if (var.rfind("pf", 0) == 0) { mode = 1; dist = std::atol(var.c_str() + 2); }
    else if (var == "nt") mode = 3;
    else if (var.rfind("chunk", 0) == 0) chunk = std::atol(var.c_str() + 5) << 10;
    pin(0);
    std::vector<Result> res(cores.size());
    std::vector<std::thread> th;
    for (size_t i = 0; i < cores.size(); ++i) th.emplace_back(worker, cores[i], mode, dist, bytes, chunk, &res[i]);
    while (g_ready.load() < static_cast<int>(cores.size())) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const auto t0 = std::chrono::steady_clock::now();
    g_go.store(true);
    std::this_thread::sleep_for(std::chrono::duration<double>(secs));
    g_stop.store(true);
    for (auto& t : th) t.join();
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double tot = 0; long long sink = 0;
    std::printf("%-9s", var.c_str());
    for (size_t i = 0; i < cores.size(); ++i) { std::printf(" c%d:%.2f", cores[i], res[i].bytes / dt / 1e9); tot += res[i].bytes; sink += res[i].sink; }
    std::printf(" | total %.2f GB/s (%zu thr, %.1fs) [%lld]\n", tot / dt / 1e9, cores.size(), dt, sink & 1);
    return 0;
}
