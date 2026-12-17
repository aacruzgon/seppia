#pragma once

#include "core/heap.h"
#include "core/memory.h"
#include "core/stream.h"
#include "kernels/moe/cache.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace seppia::nn {

struct ExpertSource {
    struct Plane {
        const void* key = nullptr;
        const std::byte* src = nullptr;
        std::size_t stride_bytes = 0;
    };
    std::array<Plane, kernels::moe::cache::k_max_planes> planes{};
    int plane_count = 0;

    bool valid() const noexcept { return plane_count > 0; }
    void add(const void* key, const void* src, std::size_t stride_bytes) noexcept;
};

ExpertSource expert_source(const kernels::moe::cache::Table& t) noexcept;

struct ExpertStreamBatch {
    int group = -1;
    int count = 0;
    weights::Expert experts{};
};

class ExpertStream {
  public:
    ExpertStream() noexcept = default;

    static ExpertStream create(std::size_t ring_bytes, int groups);

    explicit operator bool() const noexcept { return ring_bytes_ > 0; }
    std::size_t ring_bytes() const noexcept { return ring_bytes_; }
    bool mapped() const noexcept { return ring_.mapped_bytes() >= ring_bytes_ && ring_bytes_ > 0; }
    bool aliases(unsigned long long handle) const noexcept {
        return ring_.offset_of(handle) != static_cast<std::size_t>(-1);
    }
    void map();
    void unmap();
    void map_aliased(std::span<const std::pair<unsigned long long, std::size_t>> chunks, std::size_t& next);
    void order_after(Stream compute);
    void order_before(Stream compute);
    int groups() const noexcept { return groups_; }

    int capacity(const ExpertSource& src, const weights::Expert& ex, bool is_gate_up) const noexcept;
    ExpertStreamBatch begin(const ExpertSource& src, const weights::Expert& ex, bool is_gate_up,
                            std::span<const std::int32_t> experts, Stream compute);
    void end(const ExpertStreamBatch& batch, Stream compute);

  private:
    cuda::Heap ring_;
    std::size_t ring_bytes_ = 0;
    cuda::OwnedStream copy_;
    std::vector<cuda::Event> ready_;
    std::vector<cuda::Event> free_;
    cuda::Event fence_;
    std::size_t group_bytes_ = 0;
    int groups_ = 0;
    std::uint64_t next_ = 0;
};

struct ExpertStreamView {
    ExpertStream* stream = nullptr;
    const ExpertSource* source = nullptr;
    std::span<const std::int32_t> host_experts;
    const std::int32_t* dev_experts = nullptr;
    const std::int32_t* dev_count = nullptr;
    bool host_only = false;

    bool active() const noexcept {
        return stream != nullptr && *stream && source != nullptr && source->valid() &&
               dev_experts != nullptr && dev_count != nullptr;
    }
};

}  // namespace seppia::nn
