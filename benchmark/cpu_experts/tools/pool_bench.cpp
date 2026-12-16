// pool_bench: the production kernels::cpu::Pool (src/kernels/cpu) on cold experts, as the GPU would drive it:
// a producer writes the request into the mailbox and release-stores seq; the pool answers on the done word.
// Layer sets: A = q4_K gate/up in s8tc tiles + q5_K down (layers 0-15), C = q5_K gate/up + q6_K down (24-39).
// usage: pool_bench CPUS SET JOBS TOKENS_PER_JOB WINDOW_TOKENS ITERS GAP_US ARENA_GIB
#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/cpu/pool.h"
#include "kernels/cpu/quant.h"

#include <immintrin.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace seppia;
using kernels::ExpertFormat;
using kernels::ExpertLayout;
namespace kc = seppia::kernels::cpu;

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::vector<int> cpus_of(const std::string& s) {
    std::vector<int> v;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        const std::string p = s.substr(i, j - i);
        const size_t d = p.find('-');
        if (d == std::string::npos) v.push_back(std::stoi(p));
        else for (int c = std::stoi(p.substr(0, d)); c <= std::stoi(p.substr(d + 1)); ++c) v.push_back(c);
        i = j + 1;
    }
    return v;
}

static std::byte* huge(size_t bytes) {
    const size_t al = size_t{2} << 20;
    bytes = (bytes + al - 1) / al * al;
    void* raw = mmap(nullptr, bytes + al, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    auto* p = reinterpret_cast<std::byte*>((reinterpret_cast<uintptr_t>(raw) + al - 1) / al * al);
    madvise(p, bytes, MADV_HUGEPAGE);
    return p;
}

static void fill(ExpertFormat fmt, std::byte* p, size_t bytes, std::mt19937_64& rng) {
    const size_t bb = kc::row_bytes(fmt, 256);
    for (size_t b = 0; b + bb <= bytes; b += bb) {
        for (size_t i = 0; i < bb; i += 8) {
            const uint64_t r = rng();
            std::memcpy(p + b + i, &r, std::min<size_t>(8, bb - i));
        }
        const uint16_t d = _cvtss_sh(0.002f, 0);
        if (fmt == ExpertFormat::q6_k) std::memcpy(p + b + 208, &d, 2);
        else { std::memcpy(p + b, &d, 2); std::memcpy(p + b + 2, &d, 2); }
    }
}

int main(int argc, char** argv) {
    if (argc < 9) {
        std::fprintf(stderr, "usage: %s CPUS SET(A|C) JOBS TOKENS_PER_JOB WINDOW_TOKENS ITERS GAP_US ARENA_GIB\n", argv[0]);
        return 2;
    }
    const std::vector<int> cpus = cpus_of(argv[1]);
    const char set = argv[2][0];
    const int jobs = std::atoi(argv[3]), tpj = std::atoi(argv[4]), window = std::atoi(argv[5]);
    const int iters = std::atoi(argv[6]);
    const double gap = std::atof(argv[7]), arena_gib = std::atof(argv[8]);
    const int hidden = 2048, inter = 512;
    const ExpertFormat gu = set == 'A' ? ExpertFormat::q4_k : ExpertFormat::q5_k;
    const ExpertFormat dn = set == 'A' ? ExpertFormat::q5_k : ExpertFormat::q6_k;
    const size_t w13_stride = 2 * size_t(inter) * kc::row_bytes(gu, hidden);
    const size_t w2_stride = size_t(hidden) * kc::row_bytes(dn, inter);
    const int experts = std::max(16, static_cast<int>(arena_gib * (1ull << 30) / (w13_stride + w2_stride)));
    std::byte* w13 = huge(w13_stride * experts);
    std::byte* w2 = huge(w2_stride * experts);
    std::mt19937_64 rng(1);
    fill(gu, w13, w13_stride * experts, rng);
    fill(dn, w2, w2_stride * experts, rng);
    kc::LayerExperts l{w13, w2, w13_stride, w2_stride, gu, dn,
                       (set == 'A' && std::getenv("ROWMAJOR") == nullptr) ? ExpertLayout::s8tc_16x256 : ExpertLayout::row_major, ExpertLayout::row_major};
    const kc::MailboxLayout lay = kc::mailbox_layout(hidden);
    std::byte* mb = huge(lay.total_bytes);
    kc::Pool pool(kc::PoolShape{hidden, inter, experts}, {l}, cpus, mb);
    pool.arm();
    auto* req = reinterpret_cast<kc::Request*>(mb + lay.request);
    auto* resp = reinterpret_cast<kc::Response*>(mb + lay.response);
    auto* jb = reinterpret_cast<kc::Job*>(mb + lay.jobs);
    auto* act = reinterpret_cast<kc::BlockQ8K*>(mb + lay.act);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(hidden);
    for (int t = 0; t < window; ++t) {
        for (float& v : x) v = nd(rng);
        kc::quantize(x.data(), hidden, act + size_t(t) * lay.act_blocks);
    }
    std::vector<double> lat;
    uint32_t seq = 0;
    for (int it = -20; it < iters; ++it) {
        req->layer = 0;
        req->tokens = window;
        req->jobs = jobs;
        for (int j = 0; j < jobs; ++j) {
            uint32_t mask = 0;
            for (int k = 0; k < tpj; ++k) mask |= 1u << ((j + k) % window);
            jb[j].expert = static_cast<int>(rng() % experts);
            jb[j].token_mask = mask;
            for (int t = 0; t < kc::k_max_tokens; ++t) jb[j].weight[t] = 0.1f;
        }
        const double t0 = now_us();
        std::atomic_ref(req->seq).store(++seq, std::memory_order_release);
        while (std::atomic_ref(resp->done).load(std::memory_order_acquire) != seq) _mm_pause();
        if (it >= 0) lat.push_back(now_us() - t0);
        const double tg = now_us();
        while (now_us() - tg < gap) _mm_pause();
    }
    std::sort(lat.begin(), lat.end());
    const double med = lat[lat.size() / 2];
    const double mb_bytes = double(jobs) * double(w13_stride + w2_stride) / 1e6;
    std::printf("pool cpus %s (%zu, %d pinned) set %c jobs %d tokens/job %d window %d: median %.1f us (p10 %.1f p90 %.1f), "
                "%.1f us/expert, %.1f GB/s\n",
                argv[1], cpus.size(), pool.pinned(), set, jobs, tpj, window, med, lat[lat.size() / 10],
                lat[lat.size() * 9 / 10], med / jobs, mb_bytes / med * 1e3);
    return 0;
}
