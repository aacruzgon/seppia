#include "nn/expert_stream.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"

#include <cuda_runtime.h>

#include <algorithm>

namespace seppia::nn {
namespace {

constexpr std::size_t k_ring_align_bytes = 256;
constexpr int k_stage_planes = kernels::moe::cache::k_max_stage_planes;

const void* stage_field(const weights::Expert& ex, bool is_gate_up, int i) noexcept {
    switch (i) {
        case 0: return is_gate_up ? ex.w13 : ex.w2;
        case 1: return is_gate_up ? ex.w13_scale : ex.w2_scale;
        default: return is_gate_up ? ex.w13_factor : ex.w2_factor;
    }
}

void set_stage_field(weights::Expert& ex, bool is_gate_up, int i, const std::byte* p) noexcept {
    switch (i) {
        case 0: (is_gate_up ? ex.w13 : ex.w2) = p; break;
        case 1: (is_gate_up ? ex.w13_scale : ex.w2_scale) = p; break;
        default:
            (is_gate_up ? ex.w13_factor : ex.w2_factor) = reinterpret_cast<const float*>(p);
            break;
    }
}

const ExpertSource::Plane* find_plane(const ExpertSource& src, const void* key) noexcept {
    if (key == nullptr) return nullptr;
    for (int i = 0; i < src.plane_count; ++i) {
        if (src.planes[static_cast<std::size_t>(i)].key == key) {
            return &src.planes[static_cast<std::size_t>(i)];
        }
    }
    return nullptr;
}

std::size_t group_span(const ExpertSource& src, const weights::Expert& ex, bool is_gate_up,
                       int cap) noexcept {
    std::size_t total = 0;
    for (int i = 0; i < k_stage_planes; ++i) {
        const ExpertSource::Plane* pl = find_plane(src, stage_field(ex, is_gate_up, i));
        if (pl == nullptr) continue;
        total += math::align_up(static_cast<std::size_t>(cap) * pl->stride_bytes, k_ring_align_bytes);
    }
    return total;
}

}  // namespace

void ExpertSource::add(const void* key, const void* src, std::size_t stride_bytes) noexcept {
    if (key == nullptr || src == nullptr || stride_bytes == 0) return;
    if (plane_count >= static_cast<int>(planes.size())) return;
    planes[static_cast<std::size_t>(plane_count++)] =
        Plane{key, static_cast<const std::byte*>(src), stride_bytes};
}

ExpertSource expert_source(const kernels::moe::cache::Table& t) noexcept {
    ExpertSource out{};
    for (int i = 0; i < t.plane_count; ++i) {
        const kernels::moe::cache::Plane& pl = t.planes[static_cast<std::size_t>(i)];
        out.add(pl.dst, pl.src, pl.stride_bytes);
    }
    return out;
}

ExpertStream ExpertStream::create(std::size_t ring_bytes, int groups) {
    SEPPIA_CHECK(groups >= 1 && groups <= 64, "ExpertStream: groups out of range");
    const std::size_t group_bytes =
        (ring_bytes / static_cast<std::size_t>(groups)) / k_ring_align_bytes * k_ring_align_bytes;
    SEPPIA_CHECK(group_bytes > 0, "ExpertStream: ring too small");
    ExpertStream out;
    out.ring_bytes_ = group_bytes * static_cast<std::size_t>(groups);
    out.ring_.reserve(out.ring_bytes_);
    out.ring_.grow(out.ring_bytes_);
    out.copy_ = cuda::OwnedStream::create();
    out.fence_ = cuda::Event::create();
    out.ready_.reserve(static_cast<std::size_t>(groups));
    out.free_.reserve(static_cast<std::size_t>(groups));
    for (int g = 0; g < groups; ++g) {
        out.ready_.push_back(cuda::Event::create());
        out.free_.push_back(cuda::Event::create());
    }
    out.group_bytes_ = group_bytes;
    out.groups_ = groups;
    return out;
}

void ExpertStream::map() { ring_.grow(ring_bytes_); }

void ExpertStream::map_aliased(std::span<const std::pair<unsigned long long, std::size_t>> chunks,
                               std::size_t& next) {
    const std::size_t va = math::align_up(ring_bytes_, std::max<std::size_t>(ring_.granularity_bytes(), 1));
    while (next < chunks.size() && ring_.mapped_bytes() + chunks[next].second <= va) {
        ring_.map_alias(chunks[next].first, chunks[next].second);
        ++next;
    }
    ring_.grow(ring_bytes_);
}

void ExpertStream::order_after(Stream compute) {
    fence_.record(compute);
    fence_.wait(copy_.get());
}

void ExpertStream::order_before(Stream compute) {
    fence_.record(copy_.get());
    fence_.wait(compute);
}

void ExpertStream::unmap() {
    cuda::drain_teardown(copy_.get());
    ring_.shrink(0);
}

int ExpertStream::capacity(const ExpertSource& src, const weights::Expert& ex,
                           bool is_gate_up) const noexcept {
    std::size_t per = 0;
    for (int i = 0; i < k_stage_planes; ++i) {
        if (const ExpertSource::Plane* pl = find_plane(src, stage_field(ex, is_gate_up, i))) {
            per += pl->stride_bytes;
        }
    }
    if (per == 0 || group_bytes_ == 0) return 0;
    int cap = static_cast<int>(std::min<std::size_t>(group_bytes_ / per, 1024));
    while (cap > 0 && group_span(src, ex, is_gate_up, cap) > group_bytes_) --cap;
    return cap;
}

ExpertStreamBatch ExpertStream::begin(const ExpertSource& src, const weights::Expert& ex,
                                      bool is_gate_up, std::span<const std::int32_t> experts,
                                      Stream compute) {
    const int cap = capacity(src, ex, is_gate_up);
    SEPPIA_CHECK(cap > 0 && static_cast<int>(experts.size()) <= cap,
                 "ExpertStream::begin: batch exceeds ring group");
    const int g = static_cast<int>(next_++ % static_cast<std::uint64_t>(groups_));
    const auto gi = static_cast<std::size_t>(g);
    Stream copy = copy_.get();
    free_[gi].wait(copy);

    ExpertStreamBatch out{g, static_cast<int>(experts.size()), ex};
    SEPPIA_CHECK(mapped(), "ExpertStream::begin: ring is lent to the expert cache");
    auto* base = static_cast<std::byte*>(ring_.base()) + gi * group_bytes_;
    std::size_t off = 0;
    for (int pi = 0; pi < k_stage_planes; ++pi) {
        const ExpertSource::Plane* pl = find_plane(src, stage_field(ex, is_gate_up, pi));
        if (pl == nullptr) continue;
        std::byte* dst = base + off;
        off += math::align_up(static_cast<std::size_t>(cap) * pl->stride_bytes, k_ring_align_bytes);
        const std::size_t stride = pl->stride_bytes;
        std::size_t i = 0;
        while (i < experts.size()) {
            std::size_t j = i + 1;
            while (j < experts.size() && experts[j] == experts[j - 1] + 1) ++j;
            CUDA_CHECK(cudaMemcpyAsync(dst + i * stride,
                                       pl->src + static_cast<std::size_t>(experts[i]) * stride,
                                       (j - i) * stride, cudaMemcpyDefault, copy));
            i = j;
        }
        set_stage_field(out.experts, is_gate_up, pi, dst);
    }
    ready_[gi].record(copy);
    ready_[gi].wait(compute);
    return out;
}

void ExpertStream::end(const ExpertStreamBatch& batch, Stream compute) {
    SEPPIA_CHECK(batch.group >= 0 && batch.group < groups_, "ExpertStream::end: bad batch");
    free_[static_cast<std::size_t>(batch.group)].record(compute);
}

}  // namespace seppia::nn
