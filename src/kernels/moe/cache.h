#pragma once

#include "kernels/moe/moe.h"
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::cache {

inline constexpr int k_max_experts = 1024;
inline constexpr int k_max_planes = 6;
inline constexpr int k_max_stage_planes = 3;
inline constexpr float k_lfu_unseen = -1.0e30f;
inline constexpr int k_ctl_lfu_tokens = 4;
inline constexpr int k_ctl_prefetch_jobs = 5;
inline constexpr int k_prefetch_jobs = 4;

__host__ __device__ constexpr uint32_t lfu_clock(uint32_t calls, uint32_t tokens, bool per_token) noexcept {
    return per_token ? tokens : calls;
}

enum class Jobs { pulls, prefetch };

struct Plane {
    const std::byte* src = nullptr;
    std::byte* dst = nullptr;
    std::size_t stride_bytes = 0;
};

struct StagePlanes {
    Plane planes[k_max_stage_planes]{};
    int plane_count = 0;
};

struct Stats {
    unsigned long long hits = 0;
    unsigned long long misses = 0;
    unsigned long long fill_jobs = 0;
    unsigned long long prefetch_jobs = 0;
};

struct Table {
    int32_t* expert_slot = nullptr;
    int32_t* slot_expert = nullptr;
    uint32_t* slot_stamp = nullptr;
    float* expert_key = nullptr;
    int32_t* job_slot = nullptr;
    int32_t* job_expert = nullptr;
    uint32_t* ctl = nullptr;
    Stats* stats = nullptr;
    int experts = 0;
    int slots = 0;
    int live_slots = 0;
    int min_occupied_slots = 0;
    float lfu_lambda = 0.0f;
    bool lfu_per_token = false;
    bool has_remapped = false;
    Plane planes[k_max_planes]{};
    int plane_count = 0;

    bool is_backed() const noexcept { return slots > 0; }
    bool active() const noexcept { return slots > 0 && (live_slots < experts || has_remapped); }
};

static_assert(std::is_trivially_copyable_v<Table>);
static_assert(std::is_trivially_copyable_v<StagePlanes>);

std::size_t bytes(int experts, int slots) noexcept;
Table bind(void* base, int experts, int slots);
void seed(const Table& t, cudaStream_t stream);
void seed(const Table& t, int live_slots, cudaStream_t stream);
void resize(Table& t, int live_slots, cudaStream_t stream);
void remap(const Table& t, const int32_t* idx, int n, int32_t* out, cudaStream_t stream);
void split_tiles(const Table& t, const RouteWork& work, TileDesc* hit_tiles, int32_t* hit_n,
                 TileDesc* miss_tiles, int32_t* miss_n, int32_t* miss_experts, int32_t* miss_exp_n,
                 cudaStream_t stream);
void stage_batch(int experts, const TileDesc* miss_tiles, const int32_t* miss_n,
                 const int32_t* miss_experts, const int32_t* miss_exp_n, int start, int cap,
                 TileDesc* out_tiles, int32_t* out_n, int32_t* batch_count,
                 const StagePlanes& stage, int sms, cudaStream_t stream);
void select_batch(int experts, const TileDesc* miss_tiles, const int32_t* miss_n,
                  const int32_t* miss_experts, const int32_t* miss_exp_n, int start, int cap,
                  TileDesc* out_tiles, int32_t* out_n, int32_t* batch_count, cudaStream_t stream);
void fill(const Table& t, int sms, cudaStream_t stream, Jobs jobs = Jobs::pulls);

}  // namespace seppia::kernels::moe::cache
