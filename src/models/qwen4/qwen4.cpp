#include "models/qwen4/qwen4.h"
#include "models/qwen4/mtp.h"
#include "models/qwen4/internal.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/log.h"
#include "core/bump.h"
#include "core/math.h"
#include "models/common/weight_helpers.h"
#include "core/os.h"
#include "core/perf.h"
#include "models/common/registry.h"
#include "kernels/cpu/quant.h"
#include "models/qwen4/kernels.h"
#include "nn/moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_align_bytes = model::k_align_bytes;
constexpr std::size_t k_max_ple_ring_bytes = std::size_t{32} << 20;
constexpr std::size_t k_kv_grow_headroom_bytes = std::size_t{256} << 20;
constexpr std::size_t k_unpack_reserve_headroom_bytes = std::size_t{64} << 20;
constexpr std::size_t k_prefill_vram_headroom_bytes = std::size_t{512} << 20;
constexpr int k_min_vram_clamped_chunk = 2048;
constexpr int k_clamp_grid_tokens = 512;
constexpr int k_stream_auto_chunk_tokens = 8192;
constexpr int k_planned_prefill_chunk_tokens = 4096;
constexpr float k_cpu_expert_draft_step_cost = 0.3f;
constexpr std::size_t k_default_ring_bytes = std::size_t{512} << 20;
constexpr int k_default_ring_groups = 4;
constexpr int k_ring_group_experts = 16;
constexpr int k_max_prefill_trim_div = 4;
constexpr int k_max_prefill_chunk_tokens = 16384;
constexpr double k_mib_bytes = 1048576.0;

struct KvLayoutBytes {
    std::size_t k = 0;
    std::size_t v = 0;
    std::size_t aux = 0;
    std::size_t pool = 0;
};

KvLayoutBytes kv_layout_bytes(kv::Format fmt, int tokens, const ModelConfig& model) noexcept {
    const int ratio =
        model.indexer_compress_ratio > 0 ? model.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model.indexer_head_dim > 0 ? model.indexer_head_dim : k_idx_head_dim;
    return {kv::k_bytes(fmt, tokens, model), kv::v_bytes(fmt, tokens, model),
            kv::aux_bytes(fmt, tokens, model),
            static_cast<std::size_t>(math::ceil_div(tokens, ratio)) *
                static_cast<std::size_t>(idx_hd)};
}

std::size_t heap_grow_delta(const cuda::Heap& heap, std::size_t target_bytes) noexcept {
    if (target_bytes == 0) return 0;
    const std::size_t gran = heap.granularity_bytes();
    const std::size_t aligned = gran > 0 ? math::align_up(target_bytes, gran) : target_bytes;
    return aligned > heap.mapped_bytes() ? aligned - heap.mapped_bytes() : 0;
}

void grow_and_zero(cuda::Heap& heap, void* base, std::size_t target_bytes, std::size_t chunk_bytes,
                   Stream stream) {
    const std::size_t prev = heap.mapped_bytes();
    heap.grow(target_bytes, chunk_bytes);
    if (heap.mapped_bytes() > prev) {
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(base) + prev, 0,
                                   heap.mapped_bytes() - prev, stream));
    }
}

std::unique_ptr<ModelRuntime> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<Qwen4Runtime>(cfg, std::move(edit_plan));
}

void report_cache(const Weights& w, Stream stream) noexcept {
    if (stream == nullptr) return;
    kernels::moe::cache::Stats sum{};
    int layers = 0;
    for (const LayerWeights& lw : w.layers) {
        if (!lw.moe.cache.is_backed()) continue;
        kernels::moe::cache::Stats s{};
        if (cudaMemcpyAsync(&s, lw.moe.cache.stats, sizeof(s), cudaMemcpyDeviceToHost, stream) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        cuda::drain_teardown(stream);
        sum.hits += s.hits;
        sum.misses += s.misses;
        sum.fill_jobs += s.fill_jobs;
        sum.prefetch_jobs += s.prefetch_jobs;
        ++layers;
    }
    const unsigned long long loads = sum.hits + sum.misses;
    if (layers == 0 || loads == 0) return;
    char msg[192];
    std::snprintf(msg, sizeof(msg),
                  "qwen4: moe-cache hit rate %.1f%% (%llu hits, %llu misses, %llu CPU-path PCIe fills, "
                  "%llu prefetches, %d layers)",
                  100.0 * static_cast<double>(sum.hits) / static_cast<double>(loads), sum.hits,
                  sum.misses, sum.fill_jobs, sum.prefetch_jobs, layers);
    try {
        log::info(msg);
    } catch (...) {
    }
}

std::vector<kernels::gdn::CommitLayerDesc> build_gdn_commit_descs(
    const ModelConfig& model, const Weights& weights, const State& state,
    std::span<__nv_bfloat16* const> qkv_stash, std::span<__nv_bfloat16* const> conv_in_stash,
    std::span<__nv_bfloat16* const> ba_stash, int ba_split_stride) {
    const int k_heads = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads;
    const int head_dim = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * head_dim;
    const int full_iv = model.full_attn_interval > 0 ? model.full_attn_interval : k_full_interval;
    std::vector<kernels::gdn::CommitLayerDesc> descs;
    descs.reserve(static_cast<std::size_t>(state.num_gdn));
    for (int il = 0; il < model.num_layers; ++il) {
        const LayerWeights& lw = weights.layers[static_cast<std::size_t>(il)];
        if (lw.full_attn) continue;
        const auto gi = static_cast<std::size_t>(gdn_index(il, full_iv));
        const bool merged_ba = (lw.gdn.ba.data != nullptr);
        kernels::gdn::CommitLayerDesc d{};
        d.qkv_conv = qkv_stash[gi];
        d.conv_in = conv_in_stash[gi];
        d.b = ba_stash[gi];
        d.a = merged_ba
                  ? (ba_stash[gi] + v_heads)
                  : (ba_stash[gi] + static_cast<std::size_t>(ba_split_stride) * v_heads);
        d.a_log = lw.gdn.a_log;
        d.dt_bias = lw.gdn.dt_bias;
        d.conv_state = state.gdn_conv[gi];
        d.rec_state = state.gdn_rec[gi];
        d.qkv_stride = qkv_dim;
        d.ba_stride = merged_ba ? (2 * v_heads) : v_heads;
        d.a_is_neg_exp = lw.gdn.a_is_neg_exp;
        descs.push_back(d);
    }
    return descs;
}

}  // namespace

void Weights::resize_tables(int target_slots, Stream stream) {
    for (LayerWeights& lw : layers) {
        if (lw.moe.cache.is_backed()) kernels::moe::cache::resize(lw.moe.cache, target_slots, stream);
    }
    moe_cache_live_slots = target_slots;
}

void Weights::unmap_planes(int target_slots) {
    for (MoeCachePlane& mp : moe_cache_planes) {
        mp.heap.shrink(static_cast<std::size_t>(target_slots) * mp.stride_bytes);
    }
}

bool Weights::map_planes(int target_slots, bool coarse) {
    std::size_t grown = 0;
    try {
        for (; grown < moe_cache_planes.size(); ++grown) {
            MoeCachePlane& mp = moe_cache_planes[grown];
            mp.heap.grow(static_cast<std::size_t>(target_slots) * mp.stride_bytes,
                         coarse ? 0 : mp.chunk_bytes);
        }
    } catch (...) {
        for (std::size_t i = 0; i < grown; ++i) {
            MoeCachePlane& mp = moe_cache_planes[i];
            mp.heap.shrink(static_cast<std::size_t>(moe_cache_live_slots) * mp.stride_bytes);
        }
        return false;
    }
    return true;
}

bool Weights::set_moe_cache_slots(int target_slots, Stream stream, bool coarse) {
    if (moe_cache_planes.empty() || moe_cache_max_slots <= 0) return false;
    target_slots = std::clamp(target_slots, moe_cache_floor_slots, moe_cache_max_slots);
    if (target_slots == moe_cache_live_slots) return false;

    auto any_active = [&]() noexcept {
        for (const LayerWeights& lw : layers) {
            if (lw.moe.cache.active()) return true;
        }
        return false;
    };
    const bool was_active = any_active();

    if (target_slots < moe_cache_live_slots) {
        resize_tables(target_slots, stream);
        cuda::sync_setup(stream);
        unmap_planes(target_slots);
    } else {
        if (!map_planes(target_slots, coarse)) return false;
        resize_tables(target_slots, stream);
    }
    return was_active != any_active();
}

void register_family() { register_factory(ArchFamily::qwen4, &make_runtime); }

Qwen4Runtime::Qwen4Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : ModelConfig::qwen4_35b_a3b()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
      state_(std::make_unique<State>()),
      graphs_enabled_(cfg.use_cuda_graphs) {
    if (edit_plan_.is_active()) {
        if (edit_plan_.kind != edit::Kind::steer) {
            throw std::invalid_argument("qwen4: --ablate is not supported on Qwen4 models");
        }
        for (const edit::Visit& v : edit_plan_.attn) {
            if (v.is_active()) {
                throw std::invalid_argument(
                    "qwen4: attention-branch steering is not supported on Qwen4 models");
            }
        }
        for (const edit::Visit& v : edit_plan_.mlp) {
            if (v.has_ablation()) {
                throw std::invalid_argument("qwen4: --ablate is not supported on Qwen4 models");
            }
            if (v.has_steer() && v.steer_alpha != 1.0f) {
                throw std::invalid_argument(
                    "qwen4: only pre-scaled GGUF control vectors are supported "
                    "(use --control-vector or --steer <file.gguf>)");
            }
        }
    }
    if (cfg_.policy.quant_override_dir.has_value() && !cfg_.policy.quant_override_dir->empty()) {
        throw std::invalid_argument("qwen4: --quant-override-dir is not supported on Qwen4 models");
    }
    if (cfg_.policy.embed != weights::DenseFormat::bf16) {
        throw std::invalid_argument(
            "qwen4: --layer-policy embed override is not supported on Qwen4 models");
    }
    const auto has_layer_override = [&](const std::vector<weights::DenseFormat>& fmts) {
        return std::any_of(fmts.begin(), fmts.end(), [&](weights::DenseFormat f) {
            return f != cfg_.profile.precision.dense;
        });
    };
    if (has_layer_override(cfg_.policy.wproj) || has_layer_override(cfg_.policy.wo)) {
        throw std::invalid_argument(
            "qwen4: per-layer --layer-policy overrides are not supported on Qwen4 models "
            "(only head:<fmt> is supported)");
    }

    state_->kv_fmt = resolve_kv_format(cfg_.profile.precision.kv);
    state_->route_trace_path = env::str("SEPPIA_ROUTE_TRACE");
    if (!state_->route_trace_path.empty()) {
        constexpr uint32_t k_trace_tokens = 200000;
        auto mapped = cuda::try_map(k_route_trace_header_bytes +
                                    static_cast<std::size_t>(k_trace_tokens) *
                                        static_cast<std::size_t>(model_.num_layers) *
                                        static_cast<std::size_t>(model_.top_k));
        if (mapped.has_value()) {
            std::memset(mapped->data(), 0, k_route_trace_header_bytes);
            state_->route_trace = std::move(*mapped);
            state_->route_trace_cap = k_trace_tokens;
        } else {
            perf::state().note("route_trace_off", "SEPPIA_ROUTE_TRACE: not enough host RAM to pin");
        }
    }
    state_->aux_stream = cuda::OwnedStream::create(false);
    state_->fork_event = cuda::Event::create();
    state_->join_event = cuda::Event::create();
    state_->prefill_draft_event = cuda::Event::create();
    state_->num_full = num_full_layers(model_);
    state_->num_gdn = num_gdn_layers(model_);
    verify_widths_ = {1, 2, 3, 4, 5, 6, 7, 8};
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);

    vram_mark("context+streams");
    decode_split_layer_ = env::integer_or("SEPPIA_DECODE_GRAPH_SPLIT", 0);
    verify_split_layer_ = env::integer_or("SEPPIA_VERIFY_GRAPH_SPLIT", 1);
    hc_facts_ = cfg_.facts;
    hc_facts_.sms *= std::max(1, env::integer_or("SEPPIA_HC_SMS_MULT", 1));
    weights_ = load_weights(cfg_, model_, stream_.get());
    vram_mark("load_weights rest");
    init_cpu_experts();
    vram_mark("cpu experts");
    state_->has_ple = weights_->has_ple_table && model_.ple_layer_idx >= 0 &&
                      model_.ple_layer_idx < model_.num_layers &&
                      weights_->layers[static_cast<std::size_t>(model_.ple_layer_idx)].ple.valid();

    if (!cfg_.vision_disabled) {
        std::optional<std::filesystem::path> vpath = cfg_.vision_path;
        if (!vpath.has_value()) vpath = find_vision_weights(cfg_.model_path);
        if (vpath.has_value()) {
            vision_ = std::make_unique<VisionEncoder>(*vpath, cfg_.facts,
                                                      cfg_.profile.precision.paths,
                                                      cfg_.profile.precision.vision, stream_.get());
        }
    }

    const gpu::Paths& paths = cfg_.profile.precision.paths;
    auto& ps = perf::state();
    ps.decode_graph.hit(graphs_enabled_, "disabled by config", false);
    const bool l2_on = paths.l2_hints == gpu::L2HintMode::evict_first;
    ps.l2_hints.hit(l2_on, l2_on ? std::string{} : gpu::l2_hints_off_reason(cfg_.facts), false);
    ps.prefill_gemm_pin.hit(paths.prefill_gemm == gpu::PrefillGemmPath::pinned_algo,
                            "heuristic cuBLASLt", false);
    const bool has_s8tc_moe = std::any_of(
        weights_->layers.begin(), weights_->layers.end(), [](const LayerWeights& lw) noexcept {
            return lw.moe.experts.w13_layout == weights::ExpertLayout::s8tc_16x256 ||
                   lw.moe.experts.w2_layout == weights::ExpertLayout::s8tc_16x256;
        });
    ps.moe_mma.hit(paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a || has_s8tc_moe,
                   "bf16 dequant MMA", false);
    if (weights_->exl3_lru_disabled) {
        ps.note("exl3_no_lru", "EXL3 experts bypass GPU LRU cache and run resident/mapped");
    }
    if (weights_->exl3_mtp_disabled) {
        ps.note("exl3_no_mtp", "EXL3 MTP .trellis weights are not loaded; MTP drafter inactive");
    }
}

Qwen4Runtime::~Qwen4Runtime() noexcept {
    if (state_) state_->ple_prefetch.shutdown();
    clear_all_graphs();
    vision_.reset();
    if (state_ && state_->ple_copy_stream) {
        cuda::drain_teardown(state_->ple_copy_stream.get());
    }
    if (state_ && state_->aux_stream) {
        cuda::drain_teardown(state_->aux_stream.get());
    }
    cuda::drain_teardown(stream_.get());
    if (weights_ != nullptr) report_cache(*weights_, stream_.get());
    if (state_ && state_->lend_count > 0) {
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "qwen4: prefill slot lending: %llu prefills ran with %d slots, decode with %d",
                      static_cast<unsigned long long>(state_->lend_count), state_->lend_prefill_slots,
                      state_->lend_decode_slots);
        try {
            log::info(msg);
        } catch (...) {
        }
    }
    if (state_ && state_->route_trace_cap > 0) dump_route_trace();
    if (state_ && state_->cpu_pool) report_cpu_experts();
}

namespace {

struct CpuExpertErrors {
    uint32_t flags = 0;
    uint32_t timeouts = 0;
    uint32_t bad_status = 0;
    int first_layer = -1;
};

CpuExpertErrors read_cpu_expert_errors(const State& st) noexcept {
    namespace ho = kernels::moe::handoff;
    auto* w = reinterpret_cast<uint32_t*>(static_cast<std::byte*>(st.cpu_mailbox.data()) +
                                          st.cpu_pool->layout().total_bytes);
    auto load = [&](int i) { return std::atomic_ref(w[i]).load(std::memory_order_acquire); };
    return CpuExpertErrors{load(ho::k_error_flags), load(ho::k_error_timeouts),
                           load(ho::k_error_bad_status),
                           static_cast<int>(load(ho::k_error_first_layer)) - 1};
}

}  // namespace

void vram_mark(std::string_view what) {
    static const bool on = !env::str("SEPPIA_VRAM_TRACE").empty();
    static std::size_t last_used = 0;
    if (!on) return;
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    const std::size_t used = total_bytes - free_bytes;
    char msg[192];
    std::snprintf(msg, sizeof(msg), "qwen4: vram %-28.*s used %8.1f MiB (%+8.1f)",
                  static_cast<int>(what.size()), what.data(), static_cast<double>(used) / k_mib_bytes,
                  (static_cast<double>(used) - static_cast<double>(last_used)) / k_mib_bytes);
    log::info(msg);
    last_used = used;
}

void check_cpu_experts(State& st) {
    if (!st.cpu_pool) return;
    const CpuExpertErrors e = read_cpu_expert_errors(st);
    const uint64_t total = static_cast<uint64_t>(e.timeouts) + e.bad_status;
    if (total == st.cpu_errors_seen) return;
    const uint64_t fresh = total - st.cpu_errors_seen;
    st.cpu_errors_seen = total;
    char msg[384];
    std::snprintf(msg, sizeof(msg),
                  "qwen4: CPU expert pool failed to deliver %llu layer result(s) in this step "
                  "(%u timeouts, %u bad results so far, first at layer %d); the step's output is "
                  "missing those experts and is discarded",
                  static_cast<unsigned long long>(fresh), e.timeouts, e.bad_status, e.first_layer);
    log::error(msg);
    perf::state().note("moe_cpu_error", msg);
    throw std::runtime_error(msg);
}

void Qwen4Runtime::report_cpu_experts() const noexcept {
    const CpuExpertErrors e = read_cpu_expert_errors(*state_);
    const kernels::cpu::PoolStats st = state_->cpu_pool->stats();
    char msg[384];
    std::snprintf(msg, sizeof(msg),
                  "qwen4: CPU experts served %llu layer requests, %llu expert jobs (%.2f per request), "
                  "pool busy %.1f us per request, %llu late wakes, %llu rejected, %u timeouts, "
                  "%u bad results",
                  static_cast<unsigned long long>(st.requests), static_cast<unsigned long long>(st.jobs),
                  st.requests ? static_cast<double>(st.jobs) / static_cast<double>(st.requests) : 0.0,
                  st.requests ? static_cast<double>(st.busy_ns) / 1e3 / static_cast<double>(st.requests) : 0.0,
                  static_cast<unsigned long long>(st.late_wakes),
                  static_cast<unsigned long long>(st.rejected), e.timeouts, e.bad_status);
    try {
        log::info(msg);
        if (e.flags != 0u) perf::state().note("moe_cpu_error", msg);
    } catch (...) {
    }
}

void Qwen4Runtime::init_cpu_experts() {
    if (cfg_.cpu_expert_cores.empty()) return;
    auto& ps = perf::state();
    if (!kernels::cpu::has_avx2()) {
        ps.note("moe_cpu_off", "CPU experts need AVX2, FMA and F16C; misses stay on PCIe");
        return;
    }
    auto host_of = [&](const std::byte* dev) -> const std::byte* {
        for (const cuda::PinnedHost& pin : weights_->moe_pinned) {
            if (static_cast<const std::byte*>(pin.device_ptr()) == dev) return pin.data();
        }
        return nullptr;
    };
    std::vector<kernels::cpu::LayerExperts> layers(weights_->layers.size());
    for (std::size_t il = 0; il < weights_->layers.size(); ++il) {
        const LayerWeights& lw = weights_->layers[il];
        const kernels::moe::cache::Table& t = lw.moe.cache;
        const weights::Expert& ex = lw.moe.experts;
        const bool tiled_ok = ex.w13_layout == weights::ExpertLayout::row_major ||
                              kernels::cpu::supports_tiled(ex.w13_format);
        const bool down_ok = ex.w2_layout == weights::ExpertLayout::row_major ||
                             kernels::cpu::supports_tiled(ex.w2_format);
        const bool ok = t.is_backed() && t.plane_count == 2 &&
                        ex.gate_up == weights::GateUpLayout::split &&
                        kernels::cpu::supports(ex.w13_format) && kernels::cpu::supports(ex.w2_format) &&
                        down_ok && tiled_ok;
        const std::byte* w13 = ok ? host_of(t.planes[0].src) : nullptr;
        const std::byte* w2 = ok ? host_of(t.planes[1].src) : nullptr;
        if (w13 == nullptr || w2 == nullptr) {
            ps.note("moe_cpu_off", "a MoE layer is not cached or its expert format/layout has no "
                                   "CPU kernel; misses stay on PCIe");
            return;
        }
        layers[il] = kernels::cpu::LayerExperts{w13, w2, t.planes[0].stride_bytes,
                                                t.planes[1].stride_bytes, ex.w13_format, ex.w2_format,
                                                ex.w13_layout, ex.w2_layout};
    }
    const kernels::cpu::MailboxLayout layout = kernels::cpu::mailbox_layout(model_.hidden);
    static_assert(kernels::moe::handoff::k_error_words * sizeof(uint32_t) <= kernels::cpu::k_line_bytes);
    auto mailbox = cuda::try_map(layout.total_bytes + kernels::cpu::k_line_bytes);
    if (!mailbox.has_value()) {
        ps.note("moe_cpu_off", "not enough host RAM to pin the CPU expert mailbox");
        return;
    }
    state_->cpu_mailbox = std::move(*mailbox);
    std::memset(state_->cpu_mailbox.data(), 0, layout.total_bytes + kernels::cpu::k_line_bytes);
    state_->cpu_ctl = cuda::DeviceBuffer(64);
    state_->cpu_ctl.zero_async(stream_.get());
    state_->cpu_miss_stamp = cuda::DeviceBuffer(
        kernels::moe::handoff::miss_stamp_bytes(model_.num_layers, model_.experts));
    state_->cpu_miss_stamp.zero_async(stream_.get());
    state_->cpu_fill_stream = cuda::OwnedStream::create(true);
    state_->cpu_fill_fork = cuda::Event::create();
    state_->cpu_fill_join = cuda::Event::create();
    state_->cpu_fill_done = cuda::Event::create();
    if (cfg_.cpu_expert_prefetch > 0) {
        const kernels::dense::WorkspaceBytes rwb = kernels::dense::workspace_bytes(
            cfg_.facts, cfg_.profile.precision.paths, k_max_decode_m, model_.experts);
        const std::size_t sel = math::align_up(
            static_cast<std::size_t>(k_max_decode_m) * nn::moe_shape(model_).top_k * sizeof(int32_t),
            k_align_bytes);
        const std::size_t scr = math::align_up(rwb.scratch_bytes, k_align_bytes);
        state_->cpu_pf_buf = cuda::DeviceBuffer(2 * sel + scr + rwb.counter_bytes);
        state_->cpu_pf_buf.zero_async(stream_.get());
        auto* base = static_cast<std::byte*>(state_->cpu_pf_buf.data());
        state_->cpu_pf_idx = reinterpret_cast<int32_t*>(base);
        state_->cpu_pf_wts = reinterpret_cast<float*>(base + sel);
        state_->cpu_pf_ws = kernels::dense::Workspace{
            rwb.scratch_bytes > 0 ? base + 2 * sel : nullptr, rwb.scratch_bytes,
            rwb.counter_bytes > 0 ? reinterpret_cast<uint32_t*>(base + 2 * sel + scr) : nullptr,
            rwb.counter_bytes};
        state_->cpu_pf_stream = cuda::OwnedStream::create(false);
        state_->cpu_pf_fork = cuda::Event::create();
        state_->cpu_pf_xread = cuda::Event::create();
        state_->cpu_pf_go = cuda::Event::create();
        state_->cpu_pf_done = cuda::Event::create();
    }
    cuda::sync_setup(stream_.get());
    state_->cpu_pool = std::make_unique<kernels::cpu::Pool>(
        kernels::cpu::PoolShape{model_.hidden, model_.inter_size, model_.experts}, std::move(layers),
        cfg_.cpu_expert_cores, static_cast<std::byte*>(state_->cpu_mailbox.data()));
    kernels::moe::handoff::Channel ch{};
    ch.mailbox = static_cast<std::byte*>(state_->cpu_mailbox.device_ptr());
    ch.ctl = static_cast<uint32_t*>(state_->cpu_ctl.data());
    ch.miss_stamp = static_cast<uint32_t*>(state_->cpu_miss_stamp.data());
    ch.error = reinterpret_cast<uint32_t*>(static_cast<std::byte*>(state_->cpu_mailbox.device_ptr()) +
                                           layout.total_bytes);
    ch.hidden = model_.hidden;
    ch.experts = model_.experts;
    ch.gpu_fills = cfg_.cpu_expert_gpu_fills;
    ch.prefetch = cfg_.cpu_expert_prefetch;
    ch.promote = ch.gpu_fills == 0 && ch.prefetch == 0;
    state_->cpu_channel = ch;
    const float lfu_decay = cfg_.moe_cache_lfu_decay;
    const float lfu_lambda =
        (lfu_decay > 0.0f && lfu_decay < 1.0f) ? -std::log(lfu_decay) : 0.0f;
    for (LayerWeights& lw : weights_->layers) {
        if (lw.moe.cache.is_backed()) {
            lw.moe.cache.lfu_lambda = lfu_lambda;
            lw.moe.cache.lfu_per_token = cfg_.moe_cache_lfu_per_token;
        }
    }
    char msg[192];
    std::snprintf(msg, sizeof(msg),
                  "qwen4: CPU experts on %d cores (%d pinned), %d MoE layers, %d PCIe fills and %d "
                  "next-layer prefetches per layer, %s victims",
                  state_->cpu_pool->threads(), state_->cpu_pool->pinned(), model_.num_layers,
                  ch.gpu_fills, ch.prefetch, lfu_lambda > 0.0f ? "decayed-LFU" : "LRU");
    log::info(msg);
}

void Qwen4Runtime::dump_route_trace() const noexcept {
    auto* base = static_cast<uint32_t*>(state_->route_trace.data());
    const uint32_t tokens =
        std::min(std::atomic_ref(*base).load(std::memory_order_acquire), state_->route_trace_cap);
    std::FILE* f = os::open_file_write(state_->route_trace_path);
    if (f == nullptr) return;
    const uint32_t hdr[4] = {0x52545253u, static_cast<uint32_t>(model_.num_layers),
                             static_cast<uint32_t>(model_.top_k), tokens};
    std::fwrite(hdr, sizeof(hdr), 1, f);
    std::fwrite(static_cast<const std::byte*>(state_->route_trace.data()) + k_route_trace_header_bytes,
                static_cast<std::size_t>(tokens) *
                                                static_cast<std::size_t>(model_.num_layers) *
                                                static_cast<std::size_t>(model_.top_k),
                1, f);
    std::fclose(f);
    char msg[160];
    std::snprintf(msg, sizeof(msg), "qwen4: route trace %u tokens -> %s", tokens,
                  state_->route_trace_path.c_str());
    log::info(msg);
}

draft::SharedWeights Qwen4Runtime::shared_drafter_weights() const noexcept {
    draft::SharedWeights sw{};
    if (weights_ != nullptr) {
        sw.embed = weights_->embed;
        sw.embed_norm_dev = nullptr;
        sw.unembed = weights_->lm_head;
        sw.valid_vocab_size = model_.vocab_size;
        sw.embed_on_host = weights_->embed_on_host;
    }
    return sw;
}

std::optional<float> Qwen4Runtime::spec_step_cost_hint() const noexcept {
    if (cfg_.cpu_expert_cores.empty()) return std::nullopt;
    return k_cpu_expert_draft_step_cost;
}

bool Qwen4Runtime::has_native_mtp() const noexcept {
    return weights_ != nullptr && weights_->has_mtp_tensors;
}

std::unique_ptr<draft::Drafter> Qwen4Runtime::make_native_drafter(
    draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) {
    if (!has_native_mtp()) return nullptr;
    return make_mtp_drafter(*this, kind, settings, max_ctx_tokens);
}

void Qwen4Runtime::bind_drafter(draft::Drafter* drafter) {
    drafter_ = drafter;
    bound_tree_spec_dev_ = nullptr;
    clear_all_graphs();
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);
    num_taps_ = 0;
    wants_raw_hc_ = false;
    if (drafter_ != nullptr && drafter_->has_taps()) {
        const std::span<const int> ids = drafter_->requested_tap_layers();
        if (ids.empty()) {
            wants_raw_hc_ = true;
            return;
        }
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const int layer_id = ids[i];
            SEPPIA_CHECK(layer_id >= 0 && layer_id < model_.num_layers,
                         "qwen4::bind_drafter: target tap layer out of range");
            SEPPIA_CHECK(tap_slot_[static_cast<std::size_t>(layer_id)] < 0,
                         "qwen4::bind_drafter: duplicate target tap layer");
            tap_slot_[static_cast<std::size_t>(layer_id)] = static_cast<int>(i);
        }
        num_taps_ = static_cast<int>(ids.size());
    }
}

void Qwen4Runtime::allocate_state(int ctx_tokens) {
    SEPPIA_CHECK(ctx_tokens >= 16, "qwen4: ctx_tokens must be >= 16");
    state_->max_ctx = ctx_tokens;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    state_->max_qsa_blocks = math::ceil_div(ctx_tokens, ratio);

    const kv::Format fmt = state_->kv_fmt;
    const bool sealed = kv::is_sealed(fmt);
    const KvLayoutBytes max_b = kv_layout_bytes(fmt, ctx_tokens, model_);
    const std::size_t sb = sealed ? kv::seal_sink_visit_bytes(model_) : 0;
    const std::size_t wb = sealed ? kv::seal_win_visit_bytes(model_) : 0;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);

    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        state_->kv_k_heaps[fi].release();
        state_->kv_v_heaps[fi].release();
        state_->kv_aux_heaps[fi].release();
        state_->qsa_pool_heaps[fi].release();

        state_->kv_k_heaps[fi].reserve(max_b.k);
        state_->kv_k[f] = state_->kv_k_heaps[fi].base();
        state_->kv_v_heaps[fi].reserve(max_b.v);
        state_->kv_v[f] = state_->kv_v_heaps[fi].base();
        if (max_b.aux > 0) {
            state_->kv_aux_heaps[fi].reserve(max_b.aux);
            state_->kv_aux[f] = state_->kv_aux_heaps[fi].base();
        } else {
            state_->kv_aux[f] = nullptr;
        }
        state_->qsa_pool_heaps[fi].reserve(max_b.pool);
        state_->qsa_k_pool[f] = reinterpret_cast<uint8_t*>(state_->qsa_pool_heaps[fi].base());
    }

    if (sealed) {
        Bump b = Bump::measure();
        std::vector<std::size_t> ks_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> vs_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> kw_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> vw_off(static_cast<std::size_t>(state_->num_full));
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            ks_off[fi] = model::bump_offset(b, sb, k_align_bytes);
            vs_off[fi] = model::bump_offset(b, sb, k_align_bytes);
            kw_off[fi] = model::bump_offset(b, wb, k_align_bytes);
            vw_off[fi] = model::bump_offset(b, wb, k_align_bytes);
        }
        state_->kv_fixed_arena.resize(b.used_bytes(k_align_bytes));
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state_->kv_k_sink[f] = state_->kv_fixed_arena.at(ks_off[fi]);
            state_->kv_v_sink[f] = state_->kv_fixed_arena.at(vs_off[fi]);
            state_->kv_k_win[f] = state_->kv_fixed_arena.at(kw_off[fi]);
            state_->kv_v_win[f] = state_->kv_fixed_arena.at(vw_off[fi]);
        }
    } else {
        for (int f = 0; f < state_->num_full; ++f) {
            state_->kv_k_sink[f] = nullptr;
            state_->kv_v_sink[f] = nullptr;
            state_->kv_k_win[f] = nullptr;
            state_->kv_v_win[f] = nullptr;
        }
    }

    {
        Bump b = Bump::measure();
        std::vector<std::size_t> t_off(static_cast<std::size_t>(state_->num_full));
        for (int f = 0; f < state_->num_full; ++f) {
            t_off[static_cast<std::size_t>(f)] = model::bump_offset(b, tail_b, k_align_bytes);
        }
        state_->qsa_tail_arena.resize(b.used_bytes(k_align_bytes));
        for (int f = 0; f < state_->num_full; ++f) {
            state_->qsa_k_tail[f] = reinterpret_cast<float*>(
                state_->qsa_tail_arena.at(t_off[static_cast<std::size_t>(f)]));
        }
    }

    const bool has_vmm = cuda::vmm_supported();
    if (cfg_.kv_grow && !has_vmm) {
        perf::state().note("vmm_fallback", "qwen4: VMM unavailable; disabled --kv-grow");
    }
    state_->kv_grow_active = cfg_.kv_grow && has_vmm && ctx_tokens > k_kv_grow_init_tokens;
    state_->init_mapped_ctx = state_->kv_grow_active ? k_kv_grow_init_tokens : ctx_tokens;
    state_->mapped_ctx = 0;
    set_kv_mapped_tokens(state_->init_mapped_ctx);
    if (state_->kv_grow_active) {
        std::size_t mapped_bytes = 0;
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            mapped_bytes += state_->kv_k_heaps[fi].mapped_bytes() +
                            state_->kv_v_heaps[fi].mapped_bytes() +
                            state_->kv_aux_heaps[fi].mapped_bytes() +
                            state_->qsa_pool_heaps[fi].mapped_bytes();
        }
        const std::size_t full_bytes =
            static_cast<std::size_t>(state_->num_full) * (max_b.k + max_b.v + max_b.aux + max_b.pool);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "qwen4: kv-grow VMM %d/%d tokens mapped (%.0f/%.0f MiB)",
                      state_->mapped_ctx, state_->max_ctx,
                      static_cast<double>(mapped_bytes) / k_mib_bytes,
                      static_cast<double>(full_bytes) / k_mib_bytes);
        log::info(msg);
    }

    {
        const std::size_t conv_b = gdn_conv_layer_elems(model_) * sizeof(float);
        const std::size_t rec_b = gdn_rec_layer_elems(model_) * sizeof(float);
        Bump b = Bump::measure();
        std::vector<std::size_t> c_off(static_cast<std::size_t>(state_->num_gdn));
        std::vector<std::size_t> r_off(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            c_off[static_cast<std::size_t>(g)] = model::bump_offset(b, conv_b, k_align_bytes);
            r_off[static_cast<std::size_t>(g)] = model::bump_offset(b, rec_b, k_align_bytes);
        }
        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->gdn_arena.resize(pl);
        state_->gdn_conv.resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_rec.resize(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            state_->gdn_conv[static_cast<std::size_t>(g)] =
                reinterpret_cast<float*>(state_->gdn_arena.at(c_off[static_cast<std::size_t>(g)]));
            state_->gdn_rec[static_cast<std::size_t>(g)] =
                reinterpret_cast<float*>(state_->gdn_arena.at(r_off[static_cast<std::size_t>(g)]));
        }
    }

    if (state_->has_ple) {
        const std::size_t ple_b = ple_conv_state_bytes(model_);
        state_->ple_state_arena.resize(math::align_up(ple_b, k_align_bytes));
        state_->ple_conv = reinterpret_cast<float*>(state_->ple_state_arena.data());
    }

    const bool spec_enabled = (drafter_ != nullptr);
    state_->spec_deferred_ready = false;
    if (spec_enabled) {
        const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
        const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
        const int head_dim = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
        const int qkv_dim = (2 * k_heads + v_heads) * head_dim;
        const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * model_.hidden;

        const std::size_t qkv_b =
            static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(qkv_dim) *
            sizeof(__nv_bfloat16);
        const std::size_t ba_b =
            static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(2 * v_heads) *
            sizeof(__nv_bfloat16);
        const std::size_t ple_b =
            state_->has_ple ? (static_cast<std::size_t>(k_max_decode_m) *
                               static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16))
                            : 0;
        const std::size_t desc_b =
            static_cast<std::size_t>(state_->num_gdn) * sizeof(kernels::gdn::CommitLayerDesc);
        const std::size_t wide_descs_b = k_wide_buckets.size() * desc_b;
        const int idx_kv_heads =
            model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
        const std::size_t qsa_kidx_b =
            static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(idx_kv_heads) *
            static_cast<std::size_t>(idx_hd) * sizeof(__nv_bfloat16);
        const std::size_t qsa_ptrs_b =
            static_cast<std::size_t>(state_->num_full) * sizeof(uint16_t*);

        Bump b = Bump::measure();
        std::vector<std::size_t> qkv_off(static_cast<std::size_t>(state_->num_gdn));
        std::vector<std::size_t> cin_off(static_cast<std::size_t>(state_->num_gdn));
        std::vector<std::size_t> ba_off(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            qkv_off[gi] = model::bump_offset(b, qkv_b, k_align_bytes);
            cin_off[gi] = model::bump_offset(b, qkv_b, k_align_bytes);
            ba_off[gi] = model::bump_offset(b, ba_b, k_align_bytes);
        }
        std::array<std::size_t, kv::k_max_full_visits> qsa_kidx_off{};
        for (int f = 0; f < state_->num_full; ++f) {
            qsa_kidx_off[static_cast<std::size_t>(f)] =
                model::bump_offset(b, qsa_kidx_b, k_align_bytes);
        }
        const std::size_t qsa_ptrs_off =
            qsa_ptrs_b > 0 ? model::bump_offset(b, qsa_ptrs_b, k_align_bytes) : 0;
        const std::size_t emitted_off =
            model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * sizeof(int32_t),
                               k_align_bytes);
        const std::size_t ple_off =
            ple_b > 0 ? model::bump_offset(b, ple_b, k_align_bytes) : 0;
        const std::size_t dec_desc_off =
            desc_b > 0 ? model::bump_offset(b, desc_b, k_align_bytes) : 0;
        const std::size_t wide_desc_off =
            wide_descs_b > 0 ? model::bump_offset(b, wide_descs_b, k_align_bytes) : 0;
        const std::size_t wide_args_off =
            model::bump_offset(b, sizeof(WideCommitArgs), k_align_bytes);
        const std::size_t ts_off =
            model::bump_offset(b, sizeof(kernels::TreeSpec), k_align_bytes);
        const std::size_t tc_off =
            model::bump_offset(b, sizeof(kernels::TreeCommit), k_align_bytes);

        state_->spec_stash_arena.resize(b.used_bytes(k_align_bytes));
        state_->gdn_qkv_stash.resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_conv_in_stash.resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_ba_stash.resize(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            state_->gdn_qkv_stash[gi] =
                reinterpret_cast<__nv_bfloat16*>(state_->spec_stash_arena.at(qkv_off[gi]));
            state_->gdn_conv_in_stash[gi] =
                reinterpret_cast<__nv_bfloat16*>(state_->spec_stash_arena.at(cin_off[gi]));
            state_->gdn_ba_stash[gi] =
                reinterpret_cast<__nv_bfloat16*>(state_->spec_stash_arena.at(ba_off[gi]));
        }
        std::array<uint16_t*, kv::k_max_full_visits> host_qsa_ptrs{};
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state_->qsa_k_idx_stash[fi] =
                reinterpret_cast<__nv_bfloat16*>(state_->spec_stash_arena.at(qsa_kidx_off[fi]));
            host_qsa_ptrs[fi] = reinterpret_cast<uint16_t*>(state_->qsa_k_idx_stash[fi]);
        }
        state_->dev_qsa_k_idx_ptrs =
            qsa_ptrs_b > 0
                ? reinterpret_cast<uint16_t**>(state_->spec_stash_arena.at(qsa_ptrs_off))
                : nullptr;
        state_->dev_emitted =
            reinterpret_cast<int32_t*>(state_->spec_stash_arena.at(emitted_off));
        state_->ple_conv_in_stash =
            ple_b > 0 ? reinterpret_cast<__nv_bfloat16*>(state_->spec_stash_arena.at(ple_off))
                      : nullptr;
        state_->dev_gdn_commit_descs =
            desc_b > 0 ? reinterpret_cast<kernels::gdn::CommitLayerDesc*>(
                             state_->spec_stash_arena.at(dec_desc_off))
                       : nullptr;
        for (std::size_t bi = 0; bi < k_wide_buckets.size(); ++bi) {
            state_->dev_wide_commit_descs[bi] =
                desc_b > 0 ? reinterpret_cast<kernels::gdn::CommitLayerDesc*>(
                                 state_->spec_stash_arena.at(wide_desc_off + bi * desc_b))
                           : nullptr;
        }
        state_->dev_wide_commit_args =
            reinterpret_cast<WideCommitArgs*>(state_->spec_stash_arena.at(wide_args_off));
        state_->dev_tree_spec =
            reinterpret_cast<kernels::TreeSpec*>(state_->spec_stash_arena.at(ts_off));
        state_->dev_tree_commit =
            reinterpret_cast<kernels::TreeCommit*>(state_->spec_stash_arena.at(tc_off));

        bool need_setup_sync = false;
        if (state_->num_full > 0 && state_->dev_qsa_k_idx_ptrs != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(
                state_->dev_qsa_k_idx_ptrs, host_qsa_ptrs.data(),
                static_cast<std::size_t>(state_->num_full) * sizeof(uint16_t*),
                cudaMemcpyHostToDevice, stream_.get()));
            need_setup_sync = true;
        }

        const auto descs = build_gdn_commit_descs(
            model_, *weights_, *state_, state_->gdn_qkv_stash, state_->gdn_conv_in_stash,
            state_->gdn_ba_stash, k_max_decode_m);
        if (!descs.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(
                state_->dev_gdn_commit_descs, descs.data(),
                descs.size() * sizeof(kernels::gdn::CommitLayerDesc), cudaMemcpyHostToDevice,
                stream_.get()));
            need_setup_sync = true;
        }
        if (need_setup_sync) cuda::sync_setup(stream_.get());
        state_->spec_deferred_ready = true;
    }

    {
        const std::size_t qsa_tail_total = static_cast<std::size_t>(state_->num_full) *
                                           static_cast<std::size_t>(ratio) *
                                           static_cast<std::size_t>(idx_hd) * sizeof(float);
        const std::size_t logits_b = static_cast<std::size_t>(model_.vocab_size) * sizeof(float);
        Bump b = Bump::measure();
        const std::size_t o_gdn = model::bump_offset(b, state_->gdn_arena.capacity_bytes(), k_align_bytes);
        const std::size_t o_ple =
            state_->has_ple ? model::bump_offset(b, state_->ple_state_arena.capacity_bytes(), k_align_bytes)
                            : 0;
        const std::size_t o_qsa = model::bump_offset(b, qsa_tail_total, k_align_bytes);
        const std::size_t o_log = model::bump_offset(b, logits_b, k_align_bytes);
        const std::size_t ckpt_wb = sealed ? kv::seal_win_visit_bytes(model_) : 0;
        std::vector<std::size_t> o_kw(static_cast<std::size_t>(state_->num_full), 0);
        std::vector<std::size_t> o_vw(static_cast<std::size_t>(state_->num_full), 0);
        if (ckpt_wb > 0) {
            for (int f = 0; f < state_->num_full; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                o_kw[fi] = model::bump_offset(b, ckpt_wb, k_align_bytes);
                o_vw[fi] = model::bump_offset(b, ckpt_wb, k_align_bytes);
            }
        }
        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->checkpoint_arena.resize(pl);
        state_->ckpt_gdn = state_->checkpoint_arena.at(o_gdn);
        state_->ckpt_ple = state_->has_ple ? state_->checkpoint_arena.at(o_ple) : nullptr;
        state_->ckpt_qsa_tail = state_->checkpoint_arena.at(o_qsa);
        state_->ckpt_logits = reinterpret_cast<float*>(state_->checkpoint_arena.at(o_log));
        state_->ckpt_kv_win_bytes = ckpt_wb;
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state_->ckpt_kv_k_win[f] = ckpt_wb > 0 ? state_->checkpoint_arena.at(o_kw[fi]) : nullptr;
            state_->ckpt_kv_v_win[f] = ckpt_wb > 0 ? state_->checkpoint_arena.at(o_vw[fi]) : nullptr;
        }
        state_->ckpt_bytes = pl;
        SEPPIA_CHECK(o_log + logits_b <= state_->ckpt_bytes,
                     "qwen4::allocate_state: ckpt_bytes does not cover ckpt_logits");
        if (ckpt_wb > 0 && state_->num_full > 0) {
            const auto last = static_cast<std::size_t>(state_->num_full - 1);
            SEPPIA_CHECK(o_vw[last] + ckpt_wb <= state_->ckpt_bytes,
                         "qwen4::allocate_state: ckpt_bytes does not cover ckpt_kv_win");
        }
    }

    {
        const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * model_.hidden;
        const kernels::head::WorkspaceBytes hwb = kernels::head::workspace_bytes(k_max_decode_m);
        const kernels::moe::Shape mshape = nn::moe_shape(model_);
        const kernels::moe::WorkspaceBytes mwb = kernels::moe::workspace_bytes(
            nn::moe_policy(cfg_.facts, cfg_.profile.precision.paths), k_max_decode_m, 0, mshape);
        const kernels::dense::WorkspaceBytes rwb = kernels::dense::workspace_bytes(
            cfg_.facts, cfg_.profile.precision.paths, k_max_decode_m, mshape.experts);

        Bump b = Bump::measure();
        const std::size_t o_tok = model::bump_offset(b, k_max_decode_m * sizeof(int32_t), k_align_bytes);
        const std::size_t o_pos = model::bump_offset(b, 2 * sizeof(int64_t), k_align_bytes);
        const std::size_t o_ple_prev =
            model::bump_offset(b, k_max_ple_ngram * sizeof(int32_t), k_align_bytes);
        const std::size_t o_emb =
            model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * model_.hidden * 2, k_align_bytes);
        const std::size_t o_hc =
            model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * hc_dim * 2, k_align_bytes);
        const std::size_t o_log =
            model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * model_.vocab_size * 4,
                  k_align_bytes);
        const std::size_t o_arg = model::bump_offset(
            b, static_cast<std::size_t>(draft::k_suffix_wide_max_tokens + 1) * sizeof(int32_t),
            k_align_bytes);
        const std::size_t o_tk_ids = model::bump_offset(
            b, static_cast<std::size_t>(k_max_decode_m) * kernels::head::pruned::k_max_top_k *
                   sizeof(int32_t),
            k_align_bytes);
        const std::size_t o_tk_vals = model::bump_offset(
            b, static_cast<std::size_t>(k_max_decode_m) * kernels::head::pruned::k_max_top_k *
                   sizeof(float),
            k_align_bytes);
        const std::size_t o_acc = model::bump_offset(b, sizeof(kernels::head::AcceptResult), k_align_bytes);
        const std::size_t o_hws = model::bump_offset(b, hwb.scratch_bytes, k_align_bytes);
        const std::size_t o_hct = model::bump_offset(b, hwb.counter_bytes, k_align_bytes);
        const std::size_t o_vp =
            spec_enabled
                ? model::bump_offset(b, kernels::head::verify_probs_bytes(k_max_decode_m, model_.vocab_size),
                        k_align_bytes)
                : 0;
        const std::size_t o_vr =
            spec_enabled
                ? model::bump_offset(b, kernels::head::verify_resid_bytes(model_.vocab_size), k_align_bytes)
                : 0;
        const std::size_t o_ptok = model::bump_offset(b, k_max_decode_m * sizeof(int32_t), k_align_bytes);
        const int bm_words = kernels::head::bitmask_words(model_.vocab_size);
        const int bm_stride = kernels::head::bitmask_stride_words(model_.vocab_size);
        const std::size_t bm_bytes = static_cast<std::size_t>(k_max_decode_m) *
                                     static_cast<std::size_t>(bm_stride) * sizeof(uint32_t);
        const std::size_t o_bm = model::bump_offset(b, bm_bytes, k_align_bytes);
        const std::size_t o_pen =
            model::bump_offset(b, penalty_dev_bytes(model_.vocab_size), k_align_bytes);
        const std::size_t taps_b =
            num_taps_ > 0
                ? static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(num_taps_) *
                      static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t)
                : 0;
        const std::size_t o_taps = taps_b > 0 ? model::bump_offset(b, taps_b, k_align_bytes) : 0;
        const std::size_t o_mws =
            mwb.scratch_bytes > 0 ? model::bump_offset(b, mwb.scratch_bytes, k_align_bytes) : 0;
        const std::size_t o_mct =
            mwb.counter_bytes > 0 ? model::bump_offset(b, mwb.counter_bytes, k_align_bytes) : 0;
        const std::size_t o_rws =
            rwb.scratch_bytes > 0 ? model::bump_offset(b, rwb.scratch_bytes, k_align_bytes) : 0;
        const std::size_t o_rct =
            rwb.counter_bytes > 0 ? model::bump_offset(b, rwb.counter_bytes, k_align_bytes) : 0;
        const int gdn_vh = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
        const std::size_t gdn_ct_bytes =
            state_->num_gdn > 0 ? static_cast<std::size_t>(gdn_vh) * sizeof(int32_t) : 0;
        const std::size_t o_gct =
            gdn_ct_bytes > 0 ? model::bump_offset(b, gdn_ct_bytes, k_align_bytes) : 0;

        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->fixed_io_arena.resize(pl);
        state_->dev_tokens = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_tok));
        state_->dev_pos = reinterpret_cast<int64_t*>(state_->fixed_io_arena.at(o_pos));
        state_->dev_ple_prev = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_ple_prev));
        state_->dev_embed_stage =
            reinterpret_cast<__nv_bfloat16*>(state_->fixed_io_arena.at(o_emb));
        state_->dev_hc_mid = reinterpret_cast<__nv_bfloat16*>(state_->fixed_io_arena.at(o_hc));
        state_->dev_logits = reinterpret_cast<float*>(state_->fixed_io_arena.at(o_log));
        state_->dev_argmax = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_arg));
        state_->dev_topk_ids = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_tk_ids));
        state_->dev_topk_vals = reinterpret_cast<float*>(state_->fixed_io_arena.at(o_tk_vals));
        state_->dev_accept =
            reinterpret_cast<kernels::head::AcceptResult*>(state_->fixed_io_arena.at(o_acc));
        state_->head_scratch = state_->fixed_io_arena.at(o_hws);
        state_->head_scratch_bytes = hwb.scratch_bytes;
        state_->head_counters = reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_hct));
        state_->head_counter_bytes = hwb.counter_bytes;
        state_->verify_probs =
            spec_enabled ? reinterpret_cast<float*>(state_->fixed_io_arena.at(o_vp)) : nullptr;
        state_->verify_resid =
            spec_enabled ? reinterpret_cast<float*>(state_->fixed_io_arena.at(o_vr)) : nullptr;
        state_->dev_prop_tokens = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_ptok));
        state_->dev_bitmask = reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_bm));
        state_->bitmask_words = bm_words;
        state_->bitmask_stride_words = bm_stride;
        bind_penalty_dev(state_->fixed_io_arena.at(o_pen), model_.vocab_size, state_->penalty_buf);
        state_->dev_taps =
            taps_b > 0 ? reinterpret_cast<uint16_t*>(state_->fixed_io_arena.at(o_taps)) : nullptr;
        state_->moe_scratch = mwb.scratch_bytes > 0 ? state_->fixed_io_arena.at(o_mws) : nullptr;
        state_->moe_scratch_bytes = mwb.scratch_bytes;
        state_->moe_counters =
            mwb.counter_bytes > 0 ? reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_mct))
                                  : nullptr;
        state_->moe_counter_bytes = mwb.counter_bytes;
        state_->router_scratch = rwb.scratch_bytes > 0 ? state_->fixed_io_arena.at(o_rws) : nullptr;
        state_->router_scratch_bytes = rwb.scratch_bytes;
        state_->router_counters =
            rwb.counter_bytes > 0 ? reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_rct))
                                  : nullptr;
        state_->router_counter_bytes = rwb.counter_bytes;
        state_->gdn_norm_counters =
            gdn_ct_bytes > 0 ? reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_gct))
                             : nullptr;
        state_->gdn_norm_counter_bytes = gdn_ct_bytes;
    }

    {
        const std::size_t bm_bytes = static_cast<std::size_t>(k_max_decode_m) *
                                     static_cast<std::size_t>(state_->bitmask_stride_words) *
                                     sizeof(uint32_t);
        const std::size_t pen_host_off = math::align_up(4096 + bm_bytes, k_align_bytes);
        const std::size_t io_bytes = pen_host_off + penalty_host_bytes();
        auto pinned = cuda::try_pin(io_bytes);
        if (!pinned) {
            perf::state().note("unpinned_host", "qwen4: decode IO buffer fell back to pageable");
        }
        state_->io_pinned = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(io_bytes);
        std::byte* p = state_->io_pinned.data();
        state_->host_tokens_pinned = reinterpret_cast<int32_t*>(p);
        state_->host_pos_pinned = reinterpret_cast<int64_t*>(p + 64);
        state_->host_out_token_pinned = reinterpret_cast<int32_t*>(p + 128);
        state_->host_accept_pinned = reinterpret_cast<kernels::head::AcceptResult*>(p + 192);
        state_->host_draft_count_pinned = reinterpret_cast<int32_t*>(p + 256);
        constexpr std::size_t k_wide_slot_bytes =
            static_cast<std::size_t>(draft::k_suffix_wide_max_tokens + 1) * sizeof(int32_t);
        constexpr std::size_t k_wide_args_off = 1536;
        constexpr std::size_t k_ple_prev_ring_off = 2048;
        constexpr std::size_t k_ple_prev_ring_bytes =
            64u * static_cast<std::size_t>(k_max_ple_ngram) * sizeof(int32_t);
        static_assert(512 + 2 * k_wide_slot_bytes <= k_wide_args_off);
        static_assert(k_wide_args_off + sizeof(WideCommitArgs) <= k_ple_prev_ring_off);
        static_assert(k_ple_prev_ring_off + k_ple_prev_ring_bytes <= 4096);
        state_->host_draft_tokens_pinned = reinterpret_cast<int32_t*>(p + 320);
        state_->host_emitted_pinned = reinterpret_cast<int32_t*>(p + 384);
        state_->host_commit_count_pinned = reinterpret_cast<int32_t*>(p + 448);
        state_->host_wide_tokens_pinned[0] = reinterpret_cast<int32_t*>(p + 512);
        state_->host_wide_tokens_pinned[1] = reinterpret_cast<int32_t*>(p + 512 + k_wide_slot_bytes);
        state_->host_wide_commit_args_pinned = reinterpret_cast<WideCommitArgs*>(p + k_wide_args_off);
        state_->host_ple_prev_ring = reinterpret_cast<int32_t*>(p + k_ple_prev_ring_off);
        state_->ple_prev_ring_slot = 0;
        state_->host_bitmask_pinned = reinterpret_cast<uint32_t*>(p + 4096);
        bind_penalty_host(p + pen_host_off, state_->penalty_buf);
    }

    if (state_->has_ple) {
        state_->ple_prefetch.drain();
        if (state_->ple_copy_stream) {
            cuda::sync_setup(state_->ple_copy_stream.get());
        }
        CUDA_CHECK(cudaGetDevice(&state_->ple_device_id));
        state_->ple_copy_stream = cuda::OwnedStream::create(false);
        for (int s = 0; s < 2; ++s) {
            const auto idx = static_cast<std::size_t>(s);
            state_->ple_ready_event[idx] = cuda::Event::create();
            state_->ple_consumed_event[idx] = cuda::Event::create();
            state_->ple_host_done[idx] = cuda::Event::create();
        }
        state_->ple_host_in_flight = {false, false};
        state_->ple_dev_in_use = {false, false};
        state_->ple_ring_slot = 0;
        state_->ple_active_slot = 0;
        state_->ple_row_bytes = weights_->ple_table.row_bytes();
        const int n_heads = weights_->ple_table.params().n_heads;
        const int chunk_cap = std::max(k_max_decode_m, requested_prefill_chunk());
        const std::size_t per_tok_bytes = static_cast<std::size_t>(n_heads) * state_->ple_row_bytes;
        std::size_t max_ring_bytes = k_max_ple_ring_bytes;
        if (!os::has_ram_headroom(max_ring_bytes * 2u, os::host_pin_headroom_bytes())) {
            max_ring_bytes = std::min(max_ring_bytes, std::size_t{8} << 20);
        }
        const std::size_t want_bytes =
            std::min(max_ring_bytes, static_cast<std::size_t>(chunk_cap) * per_tok_bytes);
        const std::size_t stage_bytes =
            math::align_up(std::max(want_bytes, static_cast<std::size_t>(k_max_decode_m) * per_tok_bytes),
                           k_align_bytes);
        state_->ple_max_stage_tokens = static_cast<int>(stage_bytes / per_tok_bytes);
        for (int s = 0; s < 2; ++s) {
            const auto idx = static_cast<std::size_t>(s);
            auto pinned = cuda::try_pin(stage_bytes);
            if (!pinned) {
                perf::state().note("unpinned_host", "qwen4: PLE staging ring fell back to pageable");
            }
            state_->ple_host_ring[idx] =
                pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(stage_bytes);
            state_->ple_dev_raw[idx] = cuda::DeviceBuffer(stage_bytes);
        }
    }
}

void Qwen4Runtime::allocate_scratch() {
    std::size_t decode_bytes = 4096;
    for (int m_probe : {1, 3, 7, k_max_decode_m}) {
        if (m_probe > k_max_decode_m) continue;
        nn::Ctx m0 = nn::Ctx::measure();
        emit_decode_full(m0, m_probe, false);
        decode_bytes = std::max(decode_bytes, m0.total_bytes());
        if (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, m_probe, 1)) {
            nn::Ctx ma = nn::Ctx::measure();
            emit_decode_full(ma, m_probe, false, true, HeadMode::pruned_argmax, 0);
            decode_bytes = std::max(decode_bytes, ma.total_bytes());
        }
        if (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, m_probe,
                                                   kernels::head::pruned::k_max_top_k)) {
            nn::Ctx m1 = nn::Ctx::measure();
            emit_decode_full(m1, m_probe, false, true, HeadMode::pruned_topk,
                             kernels::head::pruned::k_max_top_k);
            decode_bytes = std::max(decode_bytes, m1.total_bytes());
        }
    }
    if (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head,
                                               draft::k_suffix_wide_max_tokens + 1, 32)) {
        const int max_wm = draft::k_suffix_wide_max_tokens + 1;
        const std::size_t wide_topk_b =
            kernels::dense::s8tc_q6k_topk_scratch_bytes(max_wm, weights_->lm_head.cols,
                                                        model_.vocab_size, 32) +
            static_cast<std::size_t>(max_wm) * 32u * 16u + 4096u;
        decode_bytes = std::max(decode_bytes, wide_topk_b);
    }
    state_->decode_scratch.resize(decode_bytes);

    int cap = std::clamp(requested_prefill_chunk(), 1, k_max_prefill_chunk_tokens);
    if (state_->max_ctx > 0) cap = std::min(cap, state_->max_ctx);
    if (state_->has_ple && state_->ple_max_stage_tokens > 0) {
        cap = std::min(cap, state_->ple_max_stage_tokens);
    }
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;

    const auto measure_prefill = [&](int m_chunk) -> std::size_t {
        nn::Ctx mp = nn::Ctx::measure();
        auto hc_state = mp.alloc<__nv_bfloat16>(m_chunk, hc_dim);
        auto hc_norm = mp.alloc<__nv_bfloat16>(m_chunk, hc_dim);
        if (num_taps_ > 0) (void)mp.alloc<uint16_t>(m_chunk, num_taps_ * model_.hidden);
        (void)mp.alloc<int32_t>(m_chunk, 3);
        if (state_->has_ple && weights_->ple_uva_dev_ptr != nullptr) {
            (void)mp.alloc<int32_t>(m_chunk, 1);
        }
        {
            auto sc = mp.scope();
            if (!weights_->embed_on_host) (void)mp.alloc<int32_t>(m_chunk, 1);
            (void)mp.alloc<__nv_bfloat16>(m_chunk, model_.hidden);
        }
        bool hc_norm_valid = false;
        bool hc_q8_valid = false;
        for (int il = 0; il < model_.num_layers; ++il) {
            run_layer(mp, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                      next_layer_norm_w(il, model_.num_layers, false), false, 0, nullptr, nullptr,
                      true, false, nullptr, nullptr);
        }
        {
            bool dummy_q8 = false;
            (void)run_hc_mix(mp, weights_->hc_head, hc_state, {}, nullptr, false, false, nullptr, 0,
                             -1, dummy_q8);
        }
        {
            auto last_hc = mp.alloc<__nv_bfloat16>(1, hc_dim);
            bool dummy_q8 = false;
            auto final_h = run_hc_mix(mp, weights_->hc_head, last_hc, {}, nullptr, false, false,
                                      nullptr, 0, -1, dummy_q8);
            make_lm_head().forward(mp, final_h, {nullptr, 1, model_.vocab_size});
        }
        return mp.total_bytes();
    };
    const auto measure_wide = [&](int m_wide) -> std::size_t {
        if (!state_->spec_deferred_ready) return 0;
        nn::Ctx mw = nn::Ctx::measure();
        WideDeferredStash ws = layout_wide_stash(mw, m_wide);
        auto hc_state = mw.alloc<__nv_bfloat16>(m_wide, hc_dim);
        auto hc_norm = mw.alloc<__nv_bfloat16>(m_wide, hc_dim);
        if (num_taps_ > 0) (void)mw.alloc<uint16_t>(m_wide, num_taps_ * model_.hidden);
        if (weights_->embed_on_host) (void)mw.alloc<__nv_bfloat16>(m_wide, model_.hidden);
        const bool ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
        if (ple_uva || !weights_->embed_on_host) (void)mw.alloc<int32_t>(m_wide, 1);
        DeferredStash def{};
        def.gdn_qkv = ws.gdn_qkv.data();
        def.gdn_conv_in = ws.gdn_conv_in.data();
        def.gdn_ba = ws.gdn_ba.data();
        def.gdn_ba_split_stride = m_wide;
        def.ple_conv_in = ws.ple_conv_in;
        def.qsa_k_idx = ws.qsa_k_idx.data();
        if (!weights_->embed_on_host) {
            auto sc = mw.scope();
            (void)mw.alloc<__nv_bfloat16>(m_wide, model_.hidden);
        }
        bool hc_norm_valid = false;
        bool hc_q8_valid = false;
        for (int il = 0; il < model_.num_layers; ++il) {
            run_layer(mw, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                      next_layer_norm_w(il, model_.num_layers, false), false, 0, nullptr, nullptr,
                      true, false, &def, nullptr);
        }
        bool dummy_q8 = false;
        auto final_h = run_hc_mix(mw, weights_->hc_head, hc_state, {}, nullptr, false, false,
                                  nullptr, 0, -1, dummy_q8);
        emit_wide_greedy_head(mw, final_h);
        return mw.total_bytes();
    };
    int planned = cfg_.prefill_chunk_explicit ? cap : k_planned_prefill_chunk_tokens;
    if (state_->max_ctx > 0) planned = std::min(planned, state_->max_ctx);
    if (!cfg_.moe_host_bytes.has_value() && moe_experts_on_host() && weights_->moe_cache_slot_bytes > 0 &&
        planned > k_min_vram_clamped_chunk &&
        weights_->moe_cache_live_slots > weights_->moe_cache_floor_slots) {
        const std::size_t ring = prefill_ring_target_bytes();
        const std::size_t scratch = measure_prefill(planned);
        const std::size_t need = scratch + finalize_reserve_bytes() +
                                 std::max(k_prefill_vram_headroom_bytes, ring + k_kv_grow_headroom_bytes);
        const auto avail_bytes = [&]() {
            std::size_t free_bytes = 0;
            std::size_t total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            return free_bytes + state_->prefill_scratch.capacity_bytes();
        };
        const int prev = weights_->moe_cache_live_slots;
        const int keep = std::max(weights_->moe_cache_floor_slots, prev - prev / k_max_prefill_trim_div);
        for (std::size_t avail = avail_bytes(); avail < need && weights_->moe_cache_live_slots > keep;
             avail = avail_bytes()) {
            const int drop = std::max(
                1, static_cast<int>(math::ceil_div(need - avail, weights_->moe_cache_slot_bytes)));
            const int next = std::max(keep, weights_->moe_cache_live_slots - drop);
            if (weights_->set_moe_cache_slots(next, stream_.get())) clear_all_graphs();
        }
        if (weights_->moe_cache_live_slots != prev) {
            weights_->moe_cache_max_slots = weights_->moe_cache_live_slots;
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "qwen4: moe-cache %d -> %d slots per layer for a %d-token prefill chunk "
                          "(scratch %.0f MiB) and a %.0f MiB expert ring",
                          prev, weights_->moe_cache_live_slots, planned,
                          static_cast<double>(scratch) / k_mib_bytes, static_cast<double>(ring) / k_mib_bytes);
            log::info(msg);
        }
    }
    std::size_t peak_prefill = measure_prefill(cap);
    if (cap > k_min_vram_clamped_chunk) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const std::size_t avail_bytes = free_bytes + state_->prefill_scratch.capacity_bytes();
        const std::size_t reserve_bytes = finalize_reserve_bytes() + k_prefill_vram_headroom_bytes;
        const std::size_t budget_bytes =
            avail_bytes > reserve_bytes ? (avail_bytes - reserve_bytes) : 0;
        const int req_cap = cap;
        if (peak_prefill > budget_bytes) {
            int lo = k_min_vram_clamped_chunk;
            int hi = cap;
            while (hi - lo > k_clamp_grid_tokens) {
                const int mid =
                    lo + ((hi - lo) / 2) / k_clamp_grid_tokens * k_clamp_grid_tokens;
                if (mid <= lo) break;
                if (measure_prefill(mid) <= budget_bytes) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            cap = lo;
            peak_prefill = measure_prefill(cap);
        }
        if (cap < req_cap) {
            char msg[224];
            std::snprintf(msg, sizeof(msg),
                          "qwen4: clamped prefill_chunk %d -> %d to fit VRAM (scratch %.0f MiB, "
                          "budget %.0f MiB)",
                          req_cap, cap, static_cast<double>(peak_prefill) / k_mib_bytes,
                          static_cast<double>(budget_bytes) / k_mib_bytes);
            log::info(msg);
        }
    }
    state_->prefill_chunk_cap = cap;
    if (cap != cfg_.profile.prefill_chunk_tokens) {
        char msg[160];
        std::snprintf(msg, sizeof(msg), "qwen4: prefill chunk %d tokens (scratch %.0f MiB)", cap,
                      static_cast<double>(peak_prefill) / k_mib_bytes);
        log::info(msg);
    }
    const int chunk_cap = cap;
    for (int tail_m : {255, 128, 127, 63, 17, 16}) {
        if (tail_m > 0 && tail_m < chunk_cap) {
            peak_prefill = std::max(peak_prefill, measure_prefill(tail_m));
        }
    }
    const int wide_max = std::min(draft::k_suffix_wide_max_tokens + 1, chunk_cap);
    for (int wn : k_wide_buckets) {
        if (wn <= wide_max) {
            peak_prefill = std::max(peak_prefill, measure_wide(wn));
        }
    }
    state_->prefill_scratch.resize(std::max(peak_prefill, std::size_t{4096}));
    if (cfg_.prefill_slot_lending && weights_->moe_cache_cap_slots > weights_->moe_cache_max_slots) {
        std::size_t resident = 4096;
        for (int tail_m : {k_lend_min_tokens - 1, 63, 17, 16}) {
            if (tail_m > 0 && tail_m < chunk_cap) resident = std::max(resident, measure_prefill(tail_m));
        }
        for (int wn : k_wide_buckets) {
            if (wn <= wide_max) resident = std::max(resident, measure_wide(wn));
        }
        LendScratch& sc = state_->prefill_scratch;
        sc.resident_bytes = std::min(resident, sc.full_bytes);
        sc.heap.shrink(0);
        sc.heap.grow(sc.resident_bytes);
        sc.heap.grow(sc.full_bytes);
    }
    populate_wide_commit_descs();
}

std::size_t Qwen4Runtime::prefill_ring_target_bytes() const noexcept {
    if (!expert_stream_wanted()) return 0;
    std::size_t expert_bytes = 0;
    for (const LayerWeights& lw : weights_->layers) {
        std::size_t b = 0;
        for (int p = 0; p < lw.moe.source.plane_count; ++p) {
            b += lw.moe.source.planes[static_cast<std::size_t>(p)].stride_bytes;
        }
        expert_bytes = std::max(expert_bytes, b);
    }
    const int groups = cfg_.prefill_ring_groups > 0 ? cfg_.prefill_ring_groups : k_default_ring_groups;
    const std::size_t want = static_cast<std::size_t>(groups) * k_ring_group_experts * expert_bytes;
    return std::min(want, cfg_.prefill_ring_bytes.value_or(k_default_ring_bytes));
}

int Qwen4Runtime::requested_prefill_chunk() const noexcept {
    const int profile = cfg_.profile.prefill_chunk_tokens;
    if (cfg_.prefill_chunk_explicit || !expert_stream_wanted()) return profile;
    return std::max(profile, k_stream_auto_chunk_tokens);
}

bool Qwen4Runtime::moe_experts_on_host() const noexcept {
    for (const LayerWeights& lw : weights_->layers) {
        if (lw.moe.source.valid()) return true;
    }
    return false;
}

bool Qwen4Runtime::expert_stream_wanted() const noexcept {
    if (cfg_.prefill_ring_bytes.has_value() && *cfg_.prefill_ring_bytes == 0) return false;
    return moe_experts_on_host();
}

void Qwen4Runtime::init_expert_stream() {
    constexpr std::size_t k_min_ring_group_bytes = std::size_t{8} << 20;
    const std::size_t want_bytes = cfg_.prefill_ring_bytes.value_or(k_default_ring_bytes);
    const int groups = cfg_.prefill_ring_groups > 0 ? cfg_.prefill_ring_groups : k_default_ring_groups;
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t avail_bytes =
        free_bytes > k_kv_grow_headroom_bytes ? free_bytes - k_kv_grow_headroom_bytes : 0;
    const std::size_t step_bytes = static_cast<std::size_t>(groups) << 20;
    const std::size_t ring_bytes = std::min(want_bytes, avail_bytes) / step_bytes * step_bytes;
    if (!state_->expert_stream) {
        const std::size_t lend_want = want_bytes > 0 ? want_bytes : k_default_ring_bytes;
        state_->lend_ring_bytes = std::min(lend_want, avail_bytes) / step_bytes * step_bytes;
    }
    if (state_->expert_stream || !expert_stream_wanted()) return;
    if (ring_bytes < static_cast<std::size_t>(groups) * k_min_ring_group_bytes) {
        log::info("qwen4: prefill expert stream off: not enough free VRAM for the ring");
        perf::state().note("prefill_stream", "expert stream ring does not fit: serial staging");
        return;
    }
    if (ring_bytes < want_bytes && cfg_.prefill_ring_bytes.has_value()) {
        perf::state().note("prefill_stream", "expert stream ring shrunk to fit free VRAM");
    }
    try {
        state_->expert_stream = nn::ExpertStream::create(ring_bytes, groups);
    } catch (const std::exception& e) {
        log::info(std::string("qwen4: prefill expert stream off: ") + e.what());
        perf::state().note("prefill_stream", "expert stream ring unavailable: serial staging");
        return;
    }
    const int experts = model_.experts;
    const std::size_t lists = weights_->layers.size() * static_cast<std::size_t>(experts + 1);
    state_->xs_dev_lists = cuda::DeviceBuffer(lists * sizeof(int32_t));
    state_->xs_host_lists.assign(lists, 0);
    state_->xs_upload.assign(lists, 0);
    state_->xs_slot_read.assign(weights_->layers.size() * static_cast<std::size_t>(experts), -1);
    state_->xs_views.assign(weights_->layers.size(), nn::ExpertStreamView{});
    state_->xs_slots_seen = -1;
    char msg[160];
    std::snprintf(msg, sizeof(msg), "qwen4: prefill expert stream %.0f MiB ring x %d groups",
                  static_cast<double>(state_->expert_stream.ring_bytes()) / k_mib_bytes, groups);
    log::info(msg);
}

void Qwen4Runtime::refresh_expert_stream() {
    if (!state_->expert_stream) return;
    const int experts = model_.experts;
    const auto e = static_cast<std::size_t>(experts);
    Stream stream = stream_.get();
    for (std::size_t l = 0; l < weights_->layers.size(); ++l) {
        const LayerWeights& lw = weights_->layers[l];
        if (lw.moe.source.valid() && lw.moe.cache.is_backed()) {
            CUDA_CHECK(cudaMemcpyAsync(state_->xs_slot_read.data() + l * e, lw.moe.cache.expert_slot,
                                       e * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        }
    }
    cuda::sync_download(stream);
    auto* dev = static_cast<int32_t*>(state_->xs_dev_lists.data());
    for (std::size_t l = 0; l < weights_->layers.size(); ++l) {
        const LayerWeights& lw = weights_->layers[l];
        nn::ExpertStreamView& v = state_->xs_views[l];
        v = nn::ExpertStreamView{};
        if (!lw.moe.source.valid()) continue;
        const bool host_only = !lw.moe.cache.is_backed();
        int32_t* host = state_->xs_host_lists.data() + l * (e + 1);
        int n = 0;
        for (int x = 0; x < experts; ++x) {
            if (host_only || state_->xs_slot_read[l * e + static_cast<std::size_t>(x)] < 0) {
                host[n++] = x;
            }
        }
        host[e] = n;
        std::copy(host, host + e + 1, state_->xs_upload.data() + l * (e + 1));
        v.stream = &state_->expert_stream;
        v.source = &lw.moe.source;
        v.host_experts = std::span<const int32_t>(host, static_cast<std::size_t>(n));
        v.dev_experts = dev + l * (e + 1);
        v.dev_count = dev + l * (e + 1) + e;
        v.host_only = host_only;
    }
    CUDA_CHECK(cudaMemcpyAsync(dev, state_->xs_upload.data(),
                               state_->xs_upload.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                               stream));
    state_->xs_slots_seen = weights_->moe_cache_live_slots;
}

void Qwen4Runtime::populate_wide_commit_descs() {
    if (!state_->spec_deferred_ready || state_->num_gdn <= 0 || !state_->prefill_scratch) return;
    std::vector<kernels::gdn::CommitLayerDesc> all_descs;
    all_descs.reserve(k_wide_buckets.size() * static_cast<std::size_t>(state_->num_gdn));
    const int wide_max = std::min(draft::k_suffix_wide_max_tokens + 1, state_->prefill_chunk_cap);
    std::size_t count_buckets = 0;
    for (std::size_t bi = 0; bi < k_wide_buckets.size(); ++bi) {
        const int n = k_wide_buckets[bi];
        if (n > wide_max || state_->dev_wide_commit_descs[bi] == nullptr) break;
        nn::Ctx c = nn::Ctx::over(state_->prefill_scratch.data(),
                                  state_->prefill_scratch.capacity_bytes(), stream_.get());
        WideDeferredStash ws = layout_wide_stash(c, n);
        const auto descs = build_gdn_commit_descs(
            model_, *weights_, *state_, ws.gdn_qkv, ws.gdn_conv_in, ws.gdn_ba, n);
        all_descs.insert(all_descs.end(), descs.begin(), descs.end());
        ++count_buckets;
    }
    if (count_buckets > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_wide_commit_descs[0], all_descs.data(),
            all_descs.size() * sizeof(kernels::gdn::CommitLayerDesc), cudaMemcpyHostToDevice,
            stream_.get()));
        cuda::sync_setup(stream_.get());
    }
}

void Qwen4Runtime::ensure_kv_capacity(int needed_tokens) {
    const int target =
        std::min(state_->max_ctx, math::align_up(needed_tokens, k_kv_grow_step_tokens));
    if (needed_tokens <= state_->mapped_ctx) {
        reserve_prefill_unpack(prefill_unpack_bytes(target));
        return;
    }
    set_kv_mapped_tokens(target);
}

std::size_t Qwen4Runtime::prefill_unpack_bytes(int kv_tokens) const noexcept {
    return state_->unpack_reserve_on ? prefill_all_heads_bytes(kv_tokens) : 0;
}

std::size_t Qwen4Runtime::prefill_all_heads_bytes(int kv_tokens) const noexcept {
    if (state_->num_full <= 0) return 0;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const kernels::attn::GqaShape shape{
        .q_heads = model_.q_heads,
        .kv_heads = model_.kv_heads,
        .head_dim = model_.head_dim,
    };
    return kernels::attn::gqa_prefill_sparse_scratch_bytes(
        state_->kv_fmt, kv_tokens, prefill_chunk_cap(), budget / ratio, ratio, shape);
}

void Qwen4Runtime::reserve_prefill_unpack(std::size_t bytes) {
    if (bytes == 0) return;
    const std::size_t cap = kernels::attn::gqa_prefill_scratch_capacity();
    if (cap >= bytes) return;
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (free_bytes + cap < bytes + k_unpack_reserve_headroom_bytes) {
        perf::state().note("prefill_unpack_reserve",
                           "prefill: no VRAM for the all-heads seal unpack scratch, kernel sizes its own");
        return;
    }
    (void)kernels::attn::gqa_prefill_reserve_scratch(bytes, stream_.get());
    state_->unpack_reserved = true;
}

void Qwen4Runtime::set_kv_mapped_tokens(int target_tokens) {
    if (state_->num_full <= 0) {
        state_->mapped_ctx = std::clamp(target_tokens, 0, state_->max_ctx);
        return;
    }
    const int clamped = std::clamp(target_tokens, state_->init_mapped_ctx, state_->max_ctx);
    if (clamped == state_->mapped_ctx) return;
    if (clamped > state_->mapped_ctx) {
        grow_kv_mapped(clamped);
    } else {
        shrink_kv_mapped(clamped);
    }
}

void Qwen4Runtime::grow_kv_mapped(int target_tokens) {
    const KvLayoutBytes b = kv_layout_bytes(state_->kv_fmt, target_tokens, model_);
    const bool is_initial = state_->mapped_ctx == 0;
    const int prev_ctx = state_->mapped_ctx;
    const int prev_slots = weights_->moe_cache_live_slots;
    const std::size_t unpack_bytes = prefill_unpack_bytes(target_tokens);
    const std::size_t unpack_cap =
        unpack_bytes > 0 ? kernels::attn::gqa_prefill_scratch_capacity() : 0;
    std::size_t need_bytes = unpack_bytes > unpack_cap ? unpack_bytes - unpack_cap : 0;
    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        need_bytes += heap_grow_delta(state_->kv_k_heaps[fi], b.k) +
                      heap_grow_delta(state_->kv_v_heaps[fi], b.v) +
                      heap_grow_delta(state_->qsa_pool_heaps[fi], b.pool);
        if (b.aux > 0) need_bytes += heap_grow_delta(state_->kv_aux_heaps[fi], b.aux);
    }
    if (!is_initial && need_bytes > 0 && weights_->moe_cache_slot_bytes > 0 &&
        weights_->moe_cache_live_slots > weights_->moe_cache_floor_slots) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        while (free_bytes < need_bytes + k_kv_grow_headroom_bytes &&
               weights_->moe_cache_live_slots > weights_->moe_cache_floor_slots) {
            const std::size_t deficit = (need_bytes + k_kv_grow_headroom_bytes) - free_bytes;
            const int drop = std::max(
                1, static_cast<int>(math::ceil_div(deficit, weights_->moe_cache_slot_bytes)));
            const int next_slots = std::max(weights_->moe_cache_floor_slots,
                                            weights_->moe_cache_live_slots - drop);
            if (weights_->set_moe_cache_slots(next_slots, stream_.get())) {
                clear_all_graphs();
            }
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        }
        if (!state_->lent && remap_lent_chunks()) {
            const int target = std::min(state_->lend_decode_slots, mapped_cache_slots());
            if (target > weights_->moe_cache_live_slots) weights_->resize_tables(target, stream_.get());
        }
    }
    const KvLayoutBytes step =
        is_initial ? KvLayoutBytes{} : kv_layout_bytes(state_->kv_fmt, k_kv_grow_step_tokens, model_);
    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        grow_and_zero(state_->kv_k_heaps[fi], state_->kv_k[f], b.k, step.k, stream_.get());
        grow_and_zero(state_->kv_v_heaps[fi], state_->kv_v[f], b.v, step.v, stream_.get());
        if (b.aux > 0) {
            grow_and_zero(state_->kv_aux_heaps[fi], state_->kv_aux[f], b.aux, step.aux,
                          stream_.get());
        }
        grow_and_zero(state_->qsa_pool_heaps[fi], state_->qsa_k_pool[f], b.pool, step.pool,
                      stream_.get());
    }
    state_->mapped_ctx = target_tokens;
    reserve_prefill_unpack(unpack_bytes);
    if (!is_initial && weights_->moe_cache_live_slots != prev_slots) {
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "qwen4: kv-grow %d -> %d tokens, moe-cache %d -> %d/%d slots",
                      prev_ctx, state_->mapped_ctx, prev_slots, weights_->moe_cache_live_slots,
                      model_.experts);
        log::info(msg);
    }
}

void Qwen4Runtime::shrink_kv_mapped(int target_tokens) {
    const KvLayoutBytes b = kv_layout_bytes(state_->kv_fmt, target_tokens, model_);
    const int prev_ctx = state_->mapped_ctx;
    cuda::sync_setup(stream_.get());
    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        state_->kv_k_heaps[fi].shrink(b.k);
        state_->kv_v_heaps[fi].shrink(b.v);
        if (b.aux > 0) state_->kv_aux_heaps[fi].shrink(b.aux);
        state_->qsa_pool_heaps[fi].shrink(b.pool);
    }
    state_->mapped_ctx = target_tokens;

    const int prev_slots = weights_->moe_cache_live_slots;
    if (state_->lent) return;
    if (restack_lent_chunks() || remap_lent_chunks()) {
        const int target = std::min(state_->lend_decode_slots, mapped_cache_slots());
        if (target > weights_->moe_cache_live_slots) weights_->resize_tables(target, stream_.get());
    }
    regrow_moe_cache();
    if (weights_->moe_cache_live_slots > prev_slots) {
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "qwen4: kv-shrink %d -> %d tokens, moe-cache %d -> %d/%d slots",
                      prev_ctx, state_->mapped_ctx, prev_slots, weights_->moe_cache_live_slots,
                      model_.experts);
        log::info(msg);
    }
}

int Qwen4Runtime::regrow_target_slots() const {
    if (weights_->moe_cache_slot_bytes == 0 ||
        weights_->moe_cache_live_slots >= weights_->moe_cache_max_slots) {
        return weights_->moe_cache_live_slots;
    }
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t avail =
        free_bytes > k_kv_grow_headroom_bytes ? free_bytes - k_kv_grow_headroom_bytes : 0;
    int next_slots = weights_->moe_cache_max_slots;
    while (next_slots > weights_->moe_cache_live_slots) {
        std::size_t regrow_bytes = 0;
        for (const MoeCachePlane& mp : weights_->moe_cache_planes) {
            regrow_bytes +=
                heap_grow_delta(mp.heap, static_cast<std::size_t>(next_slots) * mp.stride_bytes);
        }
        if (regrow_bytes <= avail) break;
        --next_slots;
    }
    return next_slots;
}

void Qwen4Runtime::regrow_moe_cache() {
    const int next_slots = regrow_target_slots();
    if (next_slots > weights_->moe_cache_live_slots &&
        weights_->set_moe_cache_slots(next_slots, stream_.get(), state_->lend_on)) {
        clear_all_graphs();
    }
}

int Qwen4Runtime::mapped_cache_slots() const noexcept {
    int slots = weights_->moe_cache_cap_slots;
    for (const MoeCachePlane& mp : weights_->moe_cache_planes) {
        if (mp.stride_bytes > 0) {
            slots = std::min(slots, static_cast<int>(mp.heap.mapped_bytes() / mp.stride_bytes));
        }
    }
    return slots;
}

void Qwen4Runtime::setup_lending() {
    LendScratch& sc = state_->prefill_scratch;
    const int prefill_slots = weights_->moe_cache_live_slots;
    const std::size_t gran = std::max<std::size_t>(sc.heap.granularity_bytes(), 1);
    cuda::sync_setup(stream_.get());
    sc.heap.shrink(sc.resident_bytes);
    const bool ring = static_cast<bool>(state_->expert_stream);
    if (ring) state_->expert_stream.unmap();
    const std::size_t scratch_va = math::align_up(sc.full_bytes, gran);
    const std::size_t need = (scratch_va - sc.heap.mapped_bytes()) +
                             math::align_up(state_->lend_ring_bytes, gran);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t avail =
        free_bytes > k_kv_grow_headroom_bytes ? free_bytes - k_kv_grow_headroom_bytes : 0;
    int decode_slots = prefill_slots;
    for (int s = weights_->moe_cache_cap_slots; s > prefill_slots; --s) {
        std::size_t plane_bytes = 0;
        for (const MoeCachePlane& mp : weights_->moe_cache_planes) {
            plane_bytes += heap_grow_delta(mp.heap, static_cast<std::size_t>(s) * mp.stride_bytes);
        }
        if (std::max(plane_bytes, need) <= avail) {
            decode_slots = s;
            break;
        }
    }
    std::vector<std::pair<unsigned long long, std::size_t>> chunks;
    state_->lend_chunks.clear();
    if (decode_slots > prefill_slots) {
        chunks.reserve(weights_->moe_cache_planes.size());
        for (std::size_t p = 0; p < weights_->moe_cache_planes.size(); ++p) {
            MoeCachePlane& mp = weights_->moe_cache_planes[p];
            std::size_t bytes = 0;
            const unsigned long long h =
                mp.heap.grow_shared(static_cast<std::size_t>(decode_slots) * mp.stride_bytes, bytes);
            if (h != 0) {
                chunks.emplace_back(h, bytes);
                state_->lend_chunks.push_back(LendChunk{p, h, bytes});
            }
        }
    }
    std::size_t next = 0;
    while (next < chunks.size() && sc.heap.mapped_bytes() + chunks[next].second <= scratch_va) {
        sc.heap.map_alias(chunks[next].first, chunks[next].second);
        ++next;
    }
    sc.heap.grow(sc.full_bytes);
    if (ring) state_->expert_stream.map_aliased(chunks, next);
    state_->lend_chunks.resize(next);
    weights_->moe_cache_max_slots = weights_->moe_cache_cap_slots;
    if (decode_slots > weights_->moe_cache_live_slots) {
        weights_->resize_tables(decode_slots, stream_.get());
    }
    cuda::sync_setup(stream_.get());
    state_->lend_on = decode_slots > prefill_slots;
    sc.full_mapped = !state_->lend_on;
    state_->lent = false;
    state_->lend_prefill_slots = prefill_slots;
    state_->lend_base_prefill_slots = prefill_slots;
    state_->lend_decode_slots = decode_slots;
    state_->lend_aliased = next;
}

bool Qwen4Runtime::borrow_prefill_vram() {
    if (!state_->lend_on || state_->lent) return true;
    if (weights_->moe_cache_live_slots > state_->lend_prefill_slots) {
        weights_->resize_tables(state_->lend_prefill_slots, stream_.get());
    }
    if (state_->expert_stream) state_->expert_stream.order_after(stream_.get());
    state_->prefill_scratch.full_mapped = true;
    state_->lent = true;
    ++state_->lend_count;
    return true;
}

bool Qwen4Runtime::lent_chunk_alive(const LendChunk& lc) const {
    constexpr std::size_t k_absent = static_cast<std::size_t>(-1);
    return state_->prefill_scratch.heap.offset_of(lc.handle) != k_absent ||
           (state_->expert_stream && state_->expert_stream.aliases(lc.handle));
}

bool Qwen4Runtime::restack_lent_chunks() {
    if (!state_->lend_on || state_->lent || state_->lend_chunks.empty() ||
        state_->lend_prefill_slots >= state_->lend_base_prefill_slots) {
        return false;
    }
    constexpr std::size_t k_absent = static_cast<std::size_t>(-1);
    const std::size_t n_planes = weights_->moe_cache_planes.size();
    std::vector<std::size_t> chunk_off(n_planes, k_absent);
    std::vector<std::size_t> chunk_bytes(n_planes, 0);
    std::size_t released = 0;
    for (const LendChunk& lc : state_->lend_chunks) {
        const MoeCachePlane& mp = weights_->moe_cache_planes[lc.plane];
        const std::size_t off = mp.heap.offset_of(lc.handle);
        if (off == k_absent || mp.stride_bytes == 0 || !lent_chunk_alive(lc) ||
            chunk_off[lc.plane] != k_absent) {
            return false;
        }
        chunk_off[lc.plane] = off;
        chunk_bytes[lc.plane] = lc.bytes;
        released += mp.heap.mapped_bytes() - (off + lc.bytes);
    }
    const auto plain_bytes = [&](std::size_t p, int slots) {
        const MoeCachePlane& mp = weights_->moe_cache_planes[p];
        const std::size_t gran = std::max<std::size_t>(mp.heap.granularity_bytes(), 1);
        return math::align_up(static_cast<std::size_t>(slots) * mp.stride_bytes, gran);
    };
    const auto need_bytes = [&](int slots) {
        int want = weights_->moe_cache_cap_slots;
        for (std::size_t p = 0; p < n_planes; ++p) {
            if (chunk_off[p] == k_absent) continue;
            const MoeCachePlane& mp = weights_->moe_cache_planes[p];
            want = std::min(want, static_cast<int>((plain_bytes(p, slots) + chunk_bytes[p]) / mp.stride_bytes));
        }
        std::size_t need = 0;
        for (std::size_t p = 0; p < n_planes; ++p) {
            const MoeCachePlane& mp = weights_->moe_cache_planes[p];
            if (chunk_off[p] != k_absent) {
                const std::size_t target = plain_bytes(p, slots);
                need += target > chunk_off[p] ? target - chunk_off[p] : 0;
            } else {
                need += heap_grow_delta(mp.heap, static_cast<std::size_t>(want) * mp.stride_bytes);
            }
        }
        return need;
    };
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t avail = free_bytes + released > k_kv_grow_headroom_bytes
                                  ? free_bytes + released - k_kv_grow_headroom_bytes
                                  : 0;
    int slots = state_->lend_base_prefill_slots;
    while (slots > state_->lend_prefill_slots && need_bytes(slots) > avail) --slots;
    if (slots <= state_->lend_prefill_slots) return false;

    const int prev_prefill = state_->lend_prefill_slots;
    if (weights_->moe_cache_live_slots > prev_prefill) weights_->resize_tables(prev_prefill, stream_.get());
    cuda::sync_setup(stream_.get());
    for (std::size_t p = 0; p < n_planes; ++p) {
        if (chunk_off[p] != k_absent) weights_->moe_cache_planes[p].heap.shrink(chunk_off[p]);
    }
    try {
        for (std::size_t p = 0; p < n_planes; ++p) {
            MoeCachePlane& mp = weights_->moe_cache_planes[p];
            if (chunk_off[p] != k_absent) {
                mp.heap.grow(static_cast<std::size_t>(slots) * mp.stride_bytes, mp.chunk_bytes);
            }
        }
    } catch (const std::exception& e) {
        perf::state().note("prefill_lend", e.what());
    }
    const bool remapped = remap_lent_chunks();
    char msg[160];
    std::snprintf(msg, sizeof(msg),
                  "qwen4: prefill slot lending: chunks re-stacked above the cache, prefills %d -> %d slots",
                  prev_prefill, state_->lend_prefill_slots);
    log::info(msg);
    return remapped;
}

bool Qwen4Runtime::remap_lent_chunks() {
    if (!state_->lend_on || state_->lend_chunks.empty()) return false;
    constexpr std::size_t k_absent = static_cast<std::size_t>(-1);
    std::size_t remapped = 0;
    for (const LendChunk& lc : state_->lend_chunks) {
        MoeCachePlane& mp = weights_->moe_cache_planes[lc.plane];
        if (mp.heap.offset_of(lc.handle) != k_absent) continue;
        if (!lent_chunk_alive(lc)) continue;
        try {
            mp.heap.map_alias(lc.handle, lc.bytes);
        } catch (const std::exception& e) {
            perf::state().note("prefill_lend", e.what());
            continue;
        }
        ++remapped;
    }
    if (remapped == 0) return false;
    int prefill_slots = weights_->moe_cache_cap_slots;
    int want = state_->lend_decode_slots;
    std::vector<bool> lent_plane(weights_->moe_cache_planes.size(), false);
    for (const LendChunk& lc : state_->lend_chunks) {
        const MoeCachePlane& mp = weights_->moe_cache_planes[lc.plane];
        const std::size_t off = mp.heap.offset_of(lc.handle);
        if (off == k_absent || mp.stride_bytes == 0) continue;
        lent_plane[lc.plane] = true;
        prefill_slots = std::min(prefill_slots, static_cast<int>(off / mp.stride_bytes));
        want = std::min(want, static_cast<int>(mp.heap.mapped_bytes() / mp.stride_bytes));
    }
    std::size_t top_up = 0;
    for (std::size_t p = 0; p < weights_->moe_cache_planes.size(); ++p) {
        const MoeCachePlane& mp = weights_->moe_cache_planes[p];
        if (!lent_plane[p]) top_up += heap_grow_delta(mp.heap, static_cast<std::size_t>(want) * mp.stride_bytes);
    }
    if (top_up > 0) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (free_bytes >= top_up + k_kv_grow_headroom_bytes) {
            try {
                for (std::size_t p = 0; p < weights_->moe_cache_planes.size(); ++p) {
                    MoeCachePlane& mp = weights_->moe_cache_planes[p];
                    if (!lent_plane[p]) mp.heap.grow(static_cast<std::size_t>(want) * mp.stride_bytes);
                }
            } catch (const std::exception& e) {
                perf::state().note("prefill_lend", e.what());
            }
        }
    }
    const int decode_slots = mapped_cache_slots();
    state_->lend_prefill_slots = std::min(prefill_slots, decode_slots);
    state_->lend_decode_slots = decode_slots;
    ++state_->lend_remaps;
    char msg[192];
    std::snprintf(msg, sizeof(msg),
                  "qwen4: prefill slot lending: cache re-mapped %zu shared chunk(s), prefills run with %d "
                  "slots, decode with %d",
                  remapped, state_->lend_prefill_slots, state_->lend_decode_slots);
    log::info(msg);
    return true;
}

void Qwen4Runtime::return_prefill_vram() {
    if (!state_->lend_on || !state_->lent) return;
    if (state_->expert_stream) state_->expert_stream.order_before(stream_.get());
    (void)remap_lent_chunks();
    const int target = std::min(state_->lend_decode_slots, mapped_cache_slots());
    if (target > weights_->moe_cache_live_slots) weights_->resize_tables(target, stream_.get());
    state_->prefill_scratch.full_mapped = false;
    state_->lent = false;
    state_->unpack_reserve_on = false;
    if (!state_->unpack_reserved) return;
    state_->unpack_reserved = false;
    (void)kernels::attn::gqa_prefill_release_scratch(stream_.get());
    const int prev_slots = weights_->moe_cache_live_slots;
    regrow_moe_cache();
    if (weights_->moe_cache_live_slots > prev_slots) {
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "qwen4: prefill unpack scratch freed, moe-cache %d -> %d/%d slots", prev_slots,
                      weights_->moe_cache_live_slots, model_.experts);
        log::info(msg);
    }
}

bool Qwen4Runtime::can_use_pruned_unembed() const noexcept {
    return cfg_.use_pruned_unembed && weights_ != nullptr &&
           model::PrunedHead::supports(weights_->lm_head);
}

std::size_t Qwen4Runtime::finalize_reserve_bytes() const noexcept {
    if (!can_use_pruned_unembed()) return 0;
    return state_->pruned_unembed.reserve_bytes(weights_->lm_head, model_.vocab_size);
}

void Qwen4Runtime::init_pruned_unembed() {
    if (!can_use_pruned_unembed()) return;
    constexpr std::size_t k_pruned_headroom_bytes = std::size_t{256} << 20;
    state_->pruned_unembed.init(weights_->lm_head, model_.vocab_size, cfg_.facts, stream_.get(),
                                k_pruned_headroom_bytes,
                                "qwen4: insufficient free VRAM for pruned unembed index");
}

void Qwen4Runtime::finalize_ctx_and_graphs(int fitted_ctx_tokens) {
    clear_all_graphs();
    if (state_->lend_on) {
        (void)borrow_prefill_vram();
        cuda::sync_setup(stream_.get());
        weights_->unmap_planes(weights_->moe_cache_live_slots);
        state_->lend_on = false;
        state_->lent = false;
        weights_->moe_cache_max_slots = weights_->moe_cache_live_slots;
    }
    state_->lend_chunks.clear();
    state_->pruned_unembed.reset();
    vram_mark("finalize start");
    allocate_state(fitted_ctx_tokens);
    vram_mark("allocate_state (kv, gdn)");
    allocate_scratch();
    vram_mark("allocate_scratch (+trim)");
    init_pruned_unembed();
    vram_mark("pruned unembed index");
    init_expert_stream();
    vram_mark("prefill expert ring");
    if (state_->prefill_scratch.resident_bytes < state_->prefill_scratch.full_bytes) {
        setup_lending();
        state_->lend_count = 0;
        char msg[288];
        std::snprintf(msg, sizeof(msg),
                      "qwen4: prefill slot lending: decode %d slots per layer, prefills of %d+ tokens run "
                      "with %d; the scratch tail (%.0f MiB) and ring (%.0f MiB) share %zu of the cache's "
                      "top VMM chunks",
                      state_->lend_decode_slots, k_lend_min_tokens, state_->lend_prefill_slots,
                      static_cast<double>(state_->prefill_scratch.full_bytes -
                                          state_->prefill_scratch.resident_bytes) / k_mib_bytes,
                      static_cast<double>(state_->expert_stream ? state_->expert_stream.ring_bytes() : 0) /
                          k_mib_bytes,
                      state_->lend_aliased);
        log::info(msg);
        vram_mark("lending: decode layout");
    }
    resize_mtp_drafter_ctx(drafter_, fitted_ctx_tokens);
    kernels::dense::q8_1_prewarm_scratch(stream_.get());
    cuda::sync_setup(stream_.get());
    reset_state();
    perf::state().decode_graph.hit(graphs_enabled_, "disabled by config", false);
    if (drafter_ != nullptr || cfg_.enable_spec) {
        perf::state().spec_graph.hit(graphs_enabled_, "disabled by config", false);
    }
}

void Qwen4Runtime::reset_state() {
    sync_pending_draft_prompt();
    if (state_->has_ple) {
        state_->ple_prefetch.drain();
    }
    if (state_->gdn_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->gdn_arena.data(), 0,
                                   state_->gdn_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->ple_state_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->ple_state_arena.data(), 0,
                                   state_->ple_state_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->qsa_tail_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->qsa_tail_arena.data(), 0,
                                   state_->qsa_tail_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->kv_grow_active && state_->mapped_ctx > state_->init_mapped_ctx) {
        const bool need_moe_reclaim =
            weights_->moe_cache_slot_bytes > 0 &&
            weights_->moe_cache_live_slots < weights_->moe_cache_max_slots;
        bool low_free_vram = false;
        if (!need_moe_reclaim) {
            std::size_t free_bytes = 0;
            std::size_t total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            low_free_vram = free_bytes < (k_kv_grow_headroom_bytes * 2);
        }
        if (need_moe_reclaim || low_free_vram) {
            set_kv_mapped_tokens(state_->init_mapped_ctx);
        }
    }
    for (int f = 0; f < state_->num_full; ++f) {
        const std::size_t mapped_b = state_->qsa_pool_heaps[static_cast<std::size_t>(f)].mapped_bytes();
        if (mapped_b > 0 && state_->qsa_k_pool[f] != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(state_->qsa_k_pool[f], 0, mapped_b, stream_.get()));
        }
    }
    if (state_->head_counters && state_->head_counter_bytes > 0) {
        CUDA_CHECK(
            cudaMemsetAsync(state_->head_counters, 0, state_->head_counter_bytes, stream_.get()));
    }
    if (state_->moe_counters && state_->moe_counter_bytes > 0) {
        CUDA_CHECK(
            cudaMemsetAsync(state_->moe_counters, 0, state_->moe_counter_bytes, stream_.get()));
    }
    if (state_->router_counters && state_->router_counter_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(state_->router_counters, 0, state_->router_counter_bytes,
                                   stream_.get()));
    }
    if (state_->gdn_norm_counters && state_->gdn_norm_counter_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(state_->gdn_norm_counters, 0, state_->gdn_norm_counter_bytes,
                                   stream_.get()));
    }
    state_->token_history.clear();
    state_->cur_pos = 0;
    state_->rope_pos_delta = 0;
}

std::size_t Qwen4Runtime::full_rows_bytes(int tokens) const noexcept {
    if (tokens <= 0) return 0;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t qsa_pool = static_cast<std::size_t>(state_->num_full) *
                                 static_cast<std::size_t>(math::ceil_div(tokens, ratio)) *
                                 static_cast<std::size_t>(idx_hd);
    return kv_cache_bytes(state_->kv_fmt, tokens, model_) + qsa_pool;
}

void Qwen4Runtime::save_device_checkpoint() {
    if (state_->gdn_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_gdn, state_->gdn_arena.data(),
                                   state_->gdn_arena.capacity_bytes(), cudaMemcpyDeviceToDevice,
                                   stream_.get()));
    }
    if (state_->has_ple && state_->ple_state_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_ple, state_->ple_state_arena.data(),
                                   state_->ple_state_arena.capacity_bytes(),
                                   cudaMemcpyDeviceToDevice, stream_.get()));
    }
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    for (int f = 0; f < state_->num_full; ++f) {
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(state_->ckpt_qsa_tail) +
                                       static_cast<std::size_t>(f) * tail_b,
                                   state_->qsa_k_tail[f], tail_b, cudaMemcpyDeviceToDevice,
                                   stream_.get()));
    }
    if (kv::is_sealed(state_->kv_fmt) && state_->ckpt_kv_win_bytes > 0) {
        for (int f = 0; f < state_->num_full; ++f) {
            CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_kv_k_win[f], state_->kv_k_win[f],
                                       state_->ckpt_kv_win_bytes, cudaMemcpyDeviceToDevice,
                                       stream_.get()));
            CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_kv_v_win[f], state_->kv_v_win[f],
                                       state_->ckpt_kv_win_bytes, cudaMemcpyDeviceToDevice,
                                       stream_.get()));
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_logits, state_->dev_logits,
                               static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_.get()));
    state_->ckpt_token_history = state_->token_history;
    state_->ckpt_pos = state_->cur_pos;
    state_->ckpt_rope_pos_delta = state_->rope_pos_delta;
}

void Qwen4Runtime::save_drafter_checkpoint(draft::Drafter& drafter) {
    if (state_->prefill_draft_pending && state_->aux_stream) {
        drafter.save_checkpoint(state_->aux_stream.get());
        state_->prefill_draft_event.record(state_->aux_stream.get());
    } else {
        drafter.save_checkpoint(stream_.get());
    }
}

void Qwen4Runtime::restore_device_checkpoint() {
    sync_pending_draft_prompt();
    if (state_->gdn_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->gdn_arena.data(), state_->ckpt_gdn,
                                   state_->gdn_arena.capacity_bytes(), cudaMemcpyDeviceToDevice,
                                   stream_.get()));
    }
    if (state_->has_ple && state_->ple_state_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->ple_state_arena.data(), state_->ckpt_ple,
                                   state_->ple_state_arena.capacity_bytes(),
                                   cudaMemcpyDeviceToDevice, stream_.get()));
    }
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    for (int f = 0; f < state_->num_full; ++f) {
        CUDA_CHECK(cudaMemcpyAsync(state_->qsa_k_tail[f],
                                   static_cast<const std::byte*>(state_->ckpt_qsa_tail) +
                                       static_cast<std::size_t>(f) * tail_b,
                                   tail_b, cudaMemcpyDeviceToDevice, stream_.get()));
    }
    if (kv::is_sealed(state_->kv_fmt) && state_->ckpt_kv_win_bytes > 0) {
        for (int f = 0; f < state_->num_full; ++f) {
            CUDA_CHECK(cudaMemcpyAsync(state_->kv_k_win[f], state_->ckpt_kv_k_win[f],
                                       state_->ckpt_kv_win_bytes, cudaMemcpyDeviceToDevice,
                                       stream_.get()));
            CUDA_CHECK(cudaMemcpyAsync(state_->kv_v_win[f], state_->ckpt_kv_v_win[f],
                                       state_->ckpt_kv_win_bytes, cudaMemcpyDeviceToDevice,
                                       stream_.get()));
        }
    }
    state_->token_history = state_->ckpt_token_history;
    state_->cur_pos = state_->ckpt_pos;
    state_->rope_pos_delta = state_->ckpt_rope_pos_delta;
}

std::vector<int32_t> Qwen4Runtime::checkpoint_metadata() const {
    constexpr int32_t k_q4_ckpt_magic = 0x5134434B;
    constexpr int32_t k_q4_ckpt_ver = 2;
    const int hist_len = static_cast<int>(state_->ckpt_token_history.size());
    const int tail_n = std::min(hist_len, 64);
    const uint64_t rope_u = static_cast<uint64_t>(state_->ckpt_rope_pos_delta);
    std::vector<int32_t> meta;
    meta.reserve(static_cast<std::size_t>(7 + tail_n));
    meta.push_back(k_q4_ckpt_magic);
    meta.push_back(k_q4_ckpt_ver);
    meta.push_back(state_->ckpt_pos);
    meta.push_back(static_cast<int32_t>(rope_u & 0xFFFFFFFFull));
    meta.push_back(static_cast<int32_t>((rope_u >> 32) & 0xFFFFFFFFull));
    meta.push_back(hist_len);
    meta.push_back(tail_n);
    for (int i = hist_len - tail_n; i < hist_len; ++i) {
        meta.push_back(state_->ckpt_token_history[static_cast<std::size_t>(i)]);
    }
    return meta;
}

bool Qwen4Runtime::can_adopt_device_checkpoint(std::span<const int32_t> metadata,
                                               std::span<const int32_t> tokens) const {
    constexpr int32_t k_q4_ckpt_magic = 0x5134434B;
    constexpr int32_t k_q4_ckpt_ver = 2;
    if (metadata.size() < 7 || tokens.empty()) return false;
    if (metadata[0] != k_q4_ckpt_magic || metadata[1] != k_q4_ckpt_ver) return false;
    const int pos = metadata[2];
    const int hist_len = metadata[5];
    const int tail_n = metadata[6];
    if (pos <= 0 || pos > state_->max_ctx) return false;
    if (static_cast<std::size_t>(pos) != tokens.size()) return false;
    if (hist_len != pos || tail_n < 0 || tail_n > hist_len) return false;
    if (metadata.size() != static_cast<std::size_t>(7 + tail_n)) return false;
    if (state_->ckpt_logits == nullptr ||
        state_->ckpt_bytes < static_cast<std::size_t>(model_.vocab_size) * sizeof(float)) {
        return false;
    }
    if (kv::is_sealed(state_->kv_fmt) && state_->num_full > 0 &&
        (state_->ckpt_kv_win_bytes != kv::seal_win_visit_bytes(model_) ||
         state_->ckpt_kv_k_win[0] == nullptr || state_->ckpt_kv_v_win[0] == nullptr)) {
        return false;
    }
    const std::size_t tail_off = static_cast<std::size_t>(hist_len - tail_n);
    for (int i = 0; i < tail_n; ++i) {
        if (tokens[tail_off + static_cast<std::size_t>(i)] !=
            metadata[static_cast<std::size_t>(7 + i)]) {
            return false;
        }
    }
    return true;
}

bool Qwen4Runtime::adopt_device_checkpoint(std::span<const int32_t> metadata,
                                           std::span<const int32_t> tokens) {
    if (!can_adopt_device_checkpoint(metadata, tokens)) return false;
    const uint64_t rope_lo = static_cast<uint32_t>(metadata[3]);
    const uint64_t rope_hi = static_cast<uint32_t>(metadata[4]);
    state_->ckpt_token_history.assign(tokens.begin(), tokens.end());
    state_->ckpt_pos = metadata[2];
    state_->ckpt_rope_pos_delta = static_cast<int64_t>((rope_hi << 32) | rope_lo);
    return true;
}

std::vector<ConstDeviceSpan> Qwen4Runtime::park_read_spans(int tokens) const {
    std::vector<ConstDeviceSpan> out;
    if (state_->checkpoint_arena) {
        out.push_back(ConstDeviceSpan{state_->checkpoint_arena.data(), state_->ckpt_bytes, 0, 1});
    }
    const kv::Format fmt = state_->kv_fmt;
    const KvLayoutBytes b = kv_layout_bytes(fmt, tokens, model_);

    for (int f = 0; f < state_->num_full; ++f) {
        out.push_back(ConstDeviceSpan{state_->kv_k[f], b.k, 0, 1});
        out.push_back(ConstDeviceSpan{state_->kv_v[f], b.v, 0, 1});
        if (b.aux > 0 && state_->kv_aux[f]) {
            out.push_back(ConstDeviceSpan{state_->kv_aux[f], b.aux, 0, 1});
        }
        if (kv::is_sealed(fmt)) {
            const std::size_t sb = kv::seal_sink_visit_bytes(model_);
            out.push_back(ConstDeviceSpan{state_->kv_k_sink[f], sb, 0, 1});
            out.push_back(ConstDeviceSpan{state_->kv_v_sink[f], sb, 0, 1});
        }
        out.push_back(ConstDeviceSpan{state_->qsa_k_pool[f], b.pool, 0, 1});
    }
    return out;
}

std::vector<DeviceSpan> Qwen4Runtime::park_write_spans(int tokens) {
    ensure_kv_capacity(tokens);
    const auto rd = park_read_spans(tokens);
    std::vector<DeviceSpan> out;
    out.reserve(rd.size());
    for (const auto& s : rd) {
        out.push_back(DeviceSpan{const_cast<void*>(s.ptr), s.row_bytes, s.stride_bytes, s.rows});
    }
    return out;
}

void Qwen4Runtime::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    SEPPIA_CHECK(logits_dev != nullptr &&
                     out_host.size() >= static_cast<std::size_t>(model_.vocab_size),
                 "qwen4::copy_logits_to_host: invalid buffer");
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev,
                               static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
    check_cpu_experts(*state_);
}

}  // namespace seppia::models::qwen4
