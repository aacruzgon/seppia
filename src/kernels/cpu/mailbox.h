#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#ifdef __CUDACC__
#define SEPPIA_MAILBOX_HD __host__ __device__
#else
#define SEPPIA_MAILBOX_HD
#endif

namespace seppia::kernels::cpu {

inline constexpr int k_block_elems = 256;
inline constexpr int k_max_tokens = 8;
inline constexpr int k_max_jobs = 64;
inline constexpr std::size_t k_line_bytes = 64;

struct BlockQ8K {
    float d;
    int8_t qs[k_block_elems];
    int16_t bsums[k_block_elems / 16];
};
static_assert(sizeof(BlockQ8K) == 292);
static_assert(std::is_trivially_copyable_v<BlockQ8K>);

struct Job {
    int32_t expert;
    uint32_t token_mask;
    float weight[k_max_tokens];
};
static_assert(sizeof(Job) == 40);

struct alignas(k_line_bytes) Request {
    uint32_t seq;
    int32_t layer;
    int32_t tokens;
    int32_t jobs;
};
static_assert(sizeof(Request) == k_line_bytes);

enum class Status : uint32_t { ok = 0, bad_request = 1, worker_error = 2 };

struct alignas(k_line_bytes) Response {
    uint32_t done;
    Status status;
};
static_assert(sizeof(Response) == k_line_bytes);

struct MailboxLayout {
    std::size_t request = 0;
    std::size_t response = 0;
    std::size_t jobs = 0;
    std::size_t act = 0;
    std::size_t out = 0;
    std::size_t total_bytes = 0;
    int hidden = 0;
    int act_blocks = 0;
};

SEPPIA_MAILBOX_HD constexpr std::size_t align_line(std::size_t bytes) noexcept {
    return (bytes + k_line_bytes - 1) / k_line_bytes * k_line_bytes;
}

SEPPIA_MAILBOX_HD constexpr MailboxLayout mailbox_layout(int hidden) noexcept {
    MailboxLayout l{};
    l.hidden = hidden;
    l.act_blocks = hidden / k_block_elems;
    l.request = 0;
    l.response = l.request + sizeof(Request);
    l.jobs = l.response + sizeof(Response);
    l.act = align_line(l.jobs + sizeof(Job) * k_max_jobs);
    l.out = align_line(l.act + sizeof(BlockQ8K) * static_cast<std::size_t>(l.act_blocks) * k_max_tokens);
    l.total_bytes = align_line(l.out + sizeof(float) * static_cast<std::size_t>(hidden) * k_max_tokens);
    return l;
}

static_assert(mailbox_layout(2048).total_bytes == 86912);

}  // namespace seppia::kernels::cpu

#undef SEPPIA_MAILBOX_HD
