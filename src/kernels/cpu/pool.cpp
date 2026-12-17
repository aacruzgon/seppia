#include "kernels/cpu/pool.h"

#include "core/check.h"
#include "core/os.h"
#include "kernels/cpu/quant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#include <immintrin.h>
#endif

namespace seppia::kernels::cpu {
namespace {

inline void relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

uint64_t now_ns() noexcept {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
}

template <class T>
T* at(std::byte* base, std::size_t offset) noexcept {
    return reinterpret_cast<T*>(base + offset);
}

std::size_t slice(std::size_t total, int tid, int threads) noexcept {
    return total * static_cast<std::size_t>(tid) / static_cast<std::size_t>(threads);
}

}  // namespace

struct Pool::Plan {
    const Request* req = nullptr;
    const Job* jobs = nullptr;
    const BlockQ8K* act = nullptr;
    float* out = nullptr;
    const LayerExperts* layer = nullptr;
    int8_t token[k_max_jobs][k_max_tokens]{};
    int8_t count[k_max_jobs]{};
};

Pool::Pool(PoolShape shape, std::vector<LayerExperts> layers, std::span<const int> cpus,
           std::byte* mailbox, PoolTiming timing)
    : shape_(shape), timing_(timing), layout_(mailbox_layout(shape.hidden)), layers_(std::move(layers)),
      mailbox_(mailbox) {
    SEPPIA_CHECK(mailbox_ != nullptr, "cpu::Pool: null mailbox");
    SEPPIA_CHECK(reinterpret_cast<std::uintptr_t>(mailbox_) % k_line_bytes == 0,
                 "cpu::Pool: mailbox must be 64-byte aligned");
    SEPPIA_CHECK(shape_.hidden > 0 && shape_.hidden % k_block_elems == 0 && shape_.inter > 0 &&
                     shape_.inter % k_block_elems == 0 && shape_.experts > 0,
                 "cpu::Pool: hidden and inter must be positive multiples of 256");
    SEPPIA_CHECK(!cpus.empty() && cpus.size() <= 64, "cpu::Pool: 1..64 worker cpus");
    for (const LayerExperts& l : layers_) {
        SEPPIA_CHECK(l.w13 == nullptr || (supports(l.gate_up) && supports(l.down)),
                     "cpu::Pool: unsupported expert format");
        SEPPIA_CHECK((l.down_layout == ExpertLayout::row_major ||
                      (supports_tiled(l.down) && supports_tiled_cols(shape_.inter) &&
                       shape_.hidden % k_tile_rows == 0)) &&
                         (l.gate_up_layout == ExpertLayout::row_major ||
                          (supports_tiled(l.gate_up) && supports_tiled_cols(shape_.hidden) &&
                           shape_.inter % k_tile_rows == 0)),
                     "cpu::Pool: unsupported expert layout");
    }
    const auto units = static_cast<std::size_t>(k_max_jobs) * k_max_tokens;
    ff_ = std::make_unique<float[]>(units * static_cast<std::size_t>(shape_.inter));
    hq_ = std::make_unique<BlockQ8K[]>(units * static_cast<std::size_t>(shape_.inter / k_block_elems));
    std::memset(mailbox_, 0, layout_.total_bytes);
    workers_.reserve(cpus.size());
    for (std::size_t i = 0; i < cpus.size(); ++i) {
        workers_.emplace_back([this, i, cpu = cpus[i]] { run(static_cast<int>(i), cpu); });
    }
    while (started_.load(std::memory_order_acquire) < threads()) std::this_thread::yield();
}

Pool::~Pool() noexcept {
    stop_.store(true, std::memory_order_release);
    armed_.store(true, std::memory_order_release);
    armed_.notify_all();
    wake_gen_.fetch_add(1, std::memory_order_acq_rel);
    wake_gen_.notify_all();
    for (std::thread& t : workers_) {
        if (t.joinable()) t.join();
    }
}

void Pool::arm() noexcept {
    armed_at_ns_.store(now_ns(), std::memory_order_relaxed);
    armed_.store(true, std::memory_order_release);
    wake_gen_.fetch_add(1, std::memory_order_acq_rel);
    if (parked_.load(std::memory_order_acquire) > 0) {
        armed_.notify_all();
        wake_gen_.notify_all();
    }
}

void Pool::disarm() noexcept { armed_.store(false, std::memory_order_release); }

void Pool::rebase(uint32_t seq) noexcept {
    disarm();
    while (parked_.load(std::memory_order_acquire) < threads()) std::this_thread::yield();
    std::atomic_ref(at<Request>(mailbox_, layout_.request)->seq).store(seq, std::memory_order_release);
    std::atomic_ref(at<Response>(mailbox_, layout_.response)->done).store(seq, std::memory_order_release);
    served_.store(seq, std::memory_order_release);
}

PoolStats Pool::stats() const noexcept {
    return PoolStats{stat_requests_.load(std::memory_order_relaxed),
                     stat_jobs_.load(std::memory_order_relaxed),
                     stat_busy_ns_.load(std::memory_order_relaxed),
                     stat_rejected_.load(std::memory_order_relaxed),
                     stat_late_wakes_.load(std::memory_order_relaxed)};
}

void Pool::run(int tid, int cpu) noexcept {
    if (os::pin_thread(cpu)) pinned_.fetch_add(1, std::memory_order_relaxed);
    started_.fetch_add(1, std::memory_order_release);
    uint32_t seen = served_.load(std::memory_order_acquire);
    uint64_t gen = 0;
    while (wait_request(tid, seen)) {
        serve(tid, seen, gen);
        ++gen;
    }
}

bool Pool::park_due(uint64_t idle_since) const noexcept {
    const uint64_t now = now_ns();
    const uint64_t armed_at = armed_at_ns_.load(std::memory_order_relaxed);
    return now - idle_since > timing_.park_after_ns && now - armed_at > timing_.arm_grace_ns;
}

bool Pool::wait_request(int tid, uint32_t& seen) noexcept {
    constexpr uint32_t k_clock_every = 1024;
    const auto doze = std::chrono::nanoseconds(timing_.doze_ns);
    const auto seq = std::atomic_ref(at<Request>(mailbox_, layout_.request)->seq);
    uint32_t gen = wake_gen_.load(std::memory_order_acquire);
    uint64_t idle_since = now_ns();
    for (uint32_t spin = 0;; ++spin) {
        if (!armed_.load(std::memory_order_acquire)) {
            parked_.fetch_add(1, std::memory_order_acq_rel);
            armed_.wait(false, std::memory_order_acquire);
            parked_.fetch_sub(1, std::memory_order_acq_rel);
            seen = served_.load(std::memory_order_acquire);
            gen = wake_gen_.load(std::memory_order_acquire);
            idle_since = now_ns();
        }
        if (stop_.load(std::memory_order_acquire)) return false;
        const uint32_t s = seq.load(std::memory_order_acquire);
        if (s != seen && armed_.load(std::memory_order_acquire)) {
            seen = s;
            return true;
        }
        if (spin % k_clock_every == 0 && park_due(idle_since)) {
            parked_.fetch_add(1, std::memory_order_acq_rel);
            while (wake_gen_.load(std::memory_order_acquire) == gen &&
                   seq.load(std::memory_order_acquire) == seen && !stop_.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(doze);
            }
            parked_.fetch_sub(1, std::memory_order_acq_rel);
            if (tid == 0 && seq.load(std::memory_order_acquire) != seen &&
                wake_gen_.load(std::memory_order_acquire) == gen) {
                stat_late_wakes_.fetch_add(1, std::memory_order_relaxed);
            }
            gen = wake_gen_.load(std::memory_order_acquire);
            idle_since = now_ns();
            continue;
        }
        relax();
    }
}

bool Pool::validate(const Request& req) const noexcept {
    if (req.layer < 0 || static_cast<std::size_t>(req.layer) >= layers_.size()) return false;
    if (req.tokens < 1 || req.tokens > k_max_tokens || req.jobs < 0 || req.jobs > k_max_jobs) {
        return false;
    }
    const LayerExperts& l = layers_[static_cast<std::size_t>(req.layer)];
    if (req.jobs > 0 && (l.w13 == nullptr || l.w2 == nullptr)) return false;
    const auto* jobs = at<const Job>(mailbox_, layout_.jobs);
    const uint32_t valid = (1u << req.tokens) - 1u;
    for (int j = 0; j < req.jobs; ++j) {
        if (jobs[j].expert < 0 || jobs[j].expert >= shape_.experts) return false;
        if (jobs[j].token_mask == 0 || (jobs[j].token_mask & ~valid) != 0) return false;
    }
    return true;
}

void Pool::serve(int tid, uint32_t seq, uint64_t gen) noexcept {
    const int n = threads();
    const uint64_t target = (gen + 1) * static_cast<uint64_t>(n);
    if (tid == 0) start_ns_.store(now_ns(), std::memory_order_relaxed);
    const Request req = *at<const Request>(mailbox_, layout_.request);
    const bool ok = validate(req);
    if (!ok || req.jobs == 0) {
        arrive_a_.fetch_add(1, std::memory_order_acq_rel);
        arrive_q_.fetch_add(1, std::memory_order_acq_rel);
        finish(seq, ok ? Status::ok : Status::bad_request, gen);
        return;
    }
    Plan plan{};
    plan.req = &req;
    plan.jobs = at<const Job>(mailbox_, layout_.jobs);
    plan.act = at<const BlockQ8K>(mailbox_, layout_.act);
    plan.out = at<float>(mailbox_, layout_.out);
    plan.layer = &layers_[static_cast<std::size_t>(req.layer)];
    for (int j = 0; j < req.jobs; ++j) {
        int c = 0;
        for (int t = 0; t < req.tokens; ++t) {
            if ((plan.jobs[j].token_mask >> t) & 1u) plan.token[j][c++] = static_cast<int8_t>(t);
        }
        plan.count[j] = static_cast<int8_t>(c);
    }
    gate_up(tid, plan);
    barrier(arrive_a_, target);
    quantize_hidden(tid, plan);
    barrier(arrive_q_, target);
    down(tid, plan);
    finish(seq, Status::ok, gen);
}

void Pool::gate_up(int tid, const Plan& plan) noexcept {
    const int inter = shape_.inter;
    const int hidden = shape_.hidden;
    const LayerExperts& l = *plan.layer;
    const bool tiled = l.gate_up_layout == ExpertLayout::s8tc_16x256;
    const int rows_per_unit = tiled ? k_tile_rows : k_row_group;
    const std::size_t rb = row_bytes(l.gate_up, hidden);
    const std::size_t unit_bytes = rb * static_cast<std::size_t>(rows_per_unit);
    const int units_per_job = inter / rows_per_unit;
    const std::size_t units = static_cast<std::size_t>(plan.req->jobs) * static_cast<std::size_t>(units_per_job);
    const std::size_t u1 = slice(units, tid + 1, threads());
    const BlockQ8K* act[k_max_tokens];
    float g[k_tile_rows * k_max_tokens];
    float u[k_tile_rows * k_max_tokens];
    for (std::size_t unit = slice(units, tid, threads()); unit < u1; ++unit) {
        const int j = static_cast<int>(unit / static_cast<std::size_t>(units_per_job));
        const int i = static_cast<int>(unit % static_cast<std::size_t>(units_per_job));
        const int c = plan.count[j];
        for (int k = 0; k < c; ++k) {
            act[k] = plan.act + static_cast<std::size_t>(plan.token[j][k]) * layout_.act_blocks;
        }
        const std::byte* base =
            l.w13 + static_cast<std::size_t>(plan.jobs[j].expert) * l.w13_stride_bytes;
        const std::byte* gate = base + static_cast<std::size_t>(i) * unit_bytes;
        const std::byte* up = base + static_cast<std::size_t>(units_per_job + i) * unit_bytes;
        if (tiled) {
            dot_tile(l.gate_up, gate, hidden, act, c, g);
            dot_tile(l.gate_up, up, hidden, act, c, u);
        } else {
            dot_group(l.gate_up, gate, rb, hidden, act, c, g);
            dot_group(l.gate_up, up, rb, hidden, act, c, u);
        }
        for (int r = 0; r < rows_per_unit; ++r) {
            const std::size_t row = static_cast<std::size_t>(i * rows_per_unit + r);
            for (int k = 0; k < c; ++k) {
                const std::size_t ff_unit = static_cast<std::size_t>(j) * k_max_tokens + plan.token[j][k];
                const float gv = g[r * c + k];
                ff_[ff_unit * static_cast<std::size_t>(inter) + row] = gv / (1.0f + std::exp(-gv)) * u[r * c + k];
            }
        }
    }
}

void Pool::quantize_hidden(int tid, const Plan& plan) noexcept {
    const int blocks = shape_.inter / k_block_elems;
    const std::size_t units =
        static_cast<std::size_t>(plan.req->jobs) * k_max_tokens * static_cast<std::size_t>(blocks);
    const std::size_t u1 = slice(units, tid + 1, threads());
    for (std::size_t u = slice(units, tid, threads()); u < u1; ++u) {
        const std::size_t unit = u / static_cast<std::size_t>(blocks);
        const auto b = static_cast<std::size_t>(u % static_cast<std::size_t>(blocks));
        const int j = static_cast<int>(unit / k_max_tokens);
        const int t = static_cast<int>(unit % k_max_tokens);
        if (((plan.jobs[j].token_mask >> t) & 1u) == 0) continue;
        quantize(&ff_[unit * static_cast<std::size_t>(shape_.inter) + b * k_block_elems],
                 k_block_elems, &hq_[unit * static_cast<std::size_t>(blocks) + b]);
    }
}

void Pool::down(int tid, const Plan& plan) noexcept {
    const int inter = shape_.inter;
    const int hidden = shape_.hidden;
    const int blocks = inter / k_block_elems;
    const int tokens = plan.req->tokens;
    const LayerExperts& l = *plan.layer;
    const bool tiled = l.down_layout == ExpertLayout::s8tc_16x256;
    const int rows_per_unit = tiled ? k_tile_rows : k_row_group;
    const std::size_t rb = row_bytes(l.down, inter);
    const std::size_t units = static_cast<std::size_t>(hidden / rows_per_unit);
    const auto u1 = static_cast<int>(slice(units, tid + 1, threads()));
    const BlockQ8K* act[k_max_tokens];
    float s[k_tile_rows * k_max_tokens];
    for (int u = static_cast<int>(slice(units, tid, threads())); u < u1; ++u) {
        float acc[k_tile_rows][k_max_tokens]{};
        for (int j = 0; j < plan.req->jobs; ++j) {
            const Job& job = plan.jobs[j];
            const int c = plan.count[j];
            for (int k = 0; k < c; ++k) {
                const std::size_t unit = static_cast<std::size_t>(j) * k_max_tokens + plan.token[j][k];
                act[k] = &hq_[unit * static_cast<std::size_t>(blocks)];
            }
            const std::byte* w = l.w2 + static_cast<std::size_t>(job.expert) * l.w2_stride_bytes +
                                 static_cast<std::size_t>(u) * static_cast<std::size_t>(rows_per_unit) * rb;
            if (tiled) {
                dot_tile(l.down, w, inter, act, c, s);
            } else {
                dot_group(l.down, w, rb, inter, act, c, s);
            }
            for (int r = 0; r < rows_per_unit; ++r) {
                for (int k = 0; k < c; ++k) {
                    acc[r][plan.token[j][k]] += job.weight[plan.token[j][k]] * s[r * c + k];
                }
            }
        }
        for (int r = 0; r < rows_per_unit; ++r) {
            const std::size_t row = static_cast<std::size_t>(u * rows_per_unit + r);
            for (int t = 0; t < tokens; ++t) {
                plan.out[static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden) + row] = acc[r][t];
            }
        }
    }
}

void Pool::barrier(std::atomic<uint64_t>& counter, uint64_t target) noexcept {
    counter.fetch_add(1, std::memory_order_acq_rel);
    while (counter.load(std::memory_order_acquire) < target) relax();
}

void Pool::finish(uint32_t seq, Status status, uint64_t gen) noexcept {
    const uint64_t target = (gen + 1) * static_cast<uint64_t>(threads());
    if (arrive_done_.fetch_add(1, std::memory_order_acq_rel) + 1 != target) return;
    auto* resp = at<Response>(mailbox_, layout_.response);
    const Request& req = *at<const Request>(mailbox_, layout_.request);
    if (status == Status::ok) {
        stat_requests_.fetch_add(1, std::memory_order_relaxed);
        stat_jobs_.fetch_add(static_cast<uint64_t>(req.jobs), std::memory_order_relaxed);
    } else {
        stat_rejected_.fetch_add(1, std::memory_order_relaxed);
        std::memset(at<float>(mailbox_, layout_.out), 0,
                    sizeof(float) * static_cast<std::size_t>(shape_.hidden) * k_max_tokens);
    }
    const uint64_t t0 = start_ns_.load(std::memory_order_relaxed);
    const uint64_t t1 = now_ns();
    if (t1 > t0) stat_busy_ns_.fetch_add(t1 - t0, std::memory_order_relaxed);
    std::atomic_ref(resp->status).store(status, std::memory_order_relaxed);
    served_.store(seq, std::memory_order_release);
    std::atomic_ref(resp->done).store(seq, std::memory_order_release);
}

}  // namespace seppia::kernels::cpu
