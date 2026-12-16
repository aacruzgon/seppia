#pragma once

#include "kernels/common/expert_types.h"
#include "kernels/cpu/mailbox.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <thread>
#include <vector>

namespace seppia::kernels::cpu {

struct LayerExperts {
    const std::byte* w13 = nullptr;
    const std::byte* w2 = nullptr;
    std::size_t w13_stride_bytes = 0;
    std::size_t w2_stride_bytes = 0;
    ExpertFormat gate_up = ExpertFormat::q4_k;
    ExpertFormat down = ExpertFormat::q4_k;
    ExpertLayout gate_up_layout = ExpertLayout::row_major;
    ExpertLayout down_layout = ExpertLayout::row_major;
};

struct PoolShape {
    int hidden = 0;
    int inter = 0;
    int experts = 0;
};

struct PoolTiming {
    uint64_t park_after_ns = 50'000'000;
    uint64_t arm_grace_ns = 2'000'000'000;
    uint64_t doze_ns = 500'000;
};

struct PoolStats {
    uint64_t requests = 0;
    uint64_t jobs = 0;
    uint64_t busy_ns = 0;
    uint64_t rejected = 0;
    uint64_t late_wakes = 0;
};

class Pool {
  public:
    Pool(PoolShape shape, std::vector<LayerExperts> layers, std::span<const int> cpus,
         std::byte* mailbox, PoolTiming timing = {});
    ~Pool() noexcept;

    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    void arm() noexcept;
    void disarm() noexcept;
    void rebase(uint32_t seq) noexcept;

    int threads() const noexcept { return static_cast<int>(workers_.size()); }
    int pinned() const noexcept { return pinned_.load(std::memory_order_relaxed); }
    uint32_t served() const noexcept { return served_.load(std::memory_order_acquire); }
    PoolStats stats() const noexcept;
    const MailboxLayout& layout() const noexcept { return layout_; }

  private:
    struct Plan;

    void run(int tid, int cpu) noexcept;
    bool wait_request(int tid, uint32_t& seen) noexcept;
    bool park_due(uint64_t idle_since) const noexcept;
    void serve(int tid, uint32_t seq, uint64_t gen) noexcept;
    bool validate(const Request& req) const noexcept;
    void gate_up(int tid, const Plan& plan) noexcept;
    void quantize_hidden(int tid, const Plan& plan) noexcept;
    void down(int tid, const Plan& plan) noexcept;
    void barrier(std::atomic<uint64_t>& counter, uint64_t target) noexcept;
    void finish(uint32_t seq, Status status, uint64_t gen) noexcept;

    PoolShape shape_;
    PoolTiming timing_;
    MailboxLayout layout_;
    std::vector<LayerExperts> layers_;
    std::byte* mailbox_ = nullptr;
    std::unique_ptr<float[]> ff_;
    std::unique_ptr<BlockQ8K[]> hq_;

    alignas(k_line_bytes) std::atomic<uint64_t> arrive_a_{0};
    alignas(k_line_bytes) std::atomic<uint64_t> arrive_q_{0};
    alignas(k_line_bytes) std::atomic<uint64_t> arrive_done_{0};
    alignas(k_line_bytes) std::atomic<uint64_t> start_ns_{0};
    alignas(k_line_bytes) std::atomic<uint32_t> served_{0};
    alignas(k_line_bytes) std::atomic<bool> armed_{false};
    std::atomic<uint32_t> wake_gen_{0};
    std::atomic<uint64_t> armed_at_ns_{0};
    std::atomic<int> parked_{0};
    std::atomic<bool> stop_{false};
    std::atomic<int> pinned_{0};
    std::atomic<int> started_{0};
    std::atomic<uint64_t> stat_requests_{0};
    std::atomic<uint64_t> stat_jobs_{0};
    std::atomic<uint64_t> stat_busy_ns_{0};
    std::atomic<uint64_t> stat_rejected_{0};
    std::atomic<uint64_t> stat_late_wakes_{0};
    std::vector<std::thread> workers_;
};

}  // namespace seppia::kernels::cpu
