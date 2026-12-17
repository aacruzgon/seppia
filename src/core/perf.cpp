#include "core/perf.h"
#include "core/perf_spec.h"

#include "core/log.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <format>
#include <mutex>
#include <string>

namespace seppia::perf {
namespace {

constexpr int k_spec_sources = static_cast<int>(SpecSource::count);

struct SpecSourceStats {
    std::atomic<int> rounds[k_spec_sources]{};
    std::atomic<int> proposed[k_spec_sources]{};
    std::atomic<int> accepted[k_spec_sources]{};

    void reset() noexcept {
        for (int i = 0; i < k_spec_sources; ++i) {
            rounds[i].store(0, std::memory_order_relaxed);
            proposed[i].store(0, std::memory_order_relaxed);
            accepted[i].store(0, std::memory_order_relaxed);
        }
    }
};

constexpr int k_shape_slots = 17;

struct SpecShapeStats {
    std::atomic<int> rounds_at_k[k_shape_slots]{};
    std::atomic<int> reached[k_shape_slots]{};
    std::atomic<int> passed[k_shape_slots]{};

    void reset() noexcept {
        for (int i = 0; i < k_shape_slots; ++i) {
            rounds_at_k[i].store(0, std::memory_order_relaxed);
            reached[i].store(0, std::memory_order_relaxed);
            passed[i].store(0, std::memory_order_relaxed);
        }
    }

    void record(int proposed, int accepted) noexcept {
        const int k = proposed < 0 ? 0 : (proposed >= k_shape_slots ? k_shape_slots - 1 : proposed);
        const int a = accepted < 0 ? 0 : (accepted > k ? k : accepted);
        rounds_at_k[k].fetch_add(1, std::memory_order_relaxed);
        for (int i = 1; i <= k; ++i) reached[i].fetch_add(1, std::memory_order_relaxed);
        for (int i = 1; i <= a; ++i) passed[i].fetch_add(1, std::memory_order_relaxed);
    }
};

SpecShapeStats& spec_shape() noexcept {
    static SpecShapeStats stats;
    return stats;
}

constexpr int k_wide_slots = 4;
constexpr int k_wide_bucket_tokens[k_wide_slots] = {15, 31, 63, 127};

struct SpecWideStats {
    std::atomic<int> rounds[k_wide_slots]{};
    std::atomic<int> accepted[k_wide_slots]{};
    std::atomic<int64_t> us[k_wide_slots]{};

    void reset() noexcept {
        for (int i = 0; i < k_wide_slots; ++i) {
            rounds[i].store(0, std::memory_order_relaxed);
            accepted[i].store(0, std::memory_order_relaxed);
            us[i].store(0, std::memory_order_relaxed);
        }
    }
};

SpecWideStats& spec_wide() noexcept {
    static SpecWideStats stats;
    return stats;
}

SpecSourceStats& spec_sources() noexcept {
    static SpecSourceStats stats;
    return stats;
}

constexpr double k_gib_bytes = 1024.0 * 1024.0 * 1024.0;

void write_stderr(std::string_view line) {
    std::string out(line);
    out += '\n';
    std::fwrite(out.data(), 1, out.size(), stderr);
}

struct PerfSinkState {
    std::mutex mu;
    Sink sink;
    std::atomic<bool> echo{true};
};

PerfSinkState& active_sink() {
    static PerfSinkState st;
    return st;
}

}

std::string Gate::format() const {
    if (!seen.load(std::memory_order_acquire)) return "N/A";
    if (!off.load(std::memory_order_acquire)) return "ON";
    return std::format("OFF({})", reason_str());
}

std::string GraphStats::format() const {
    if (!seen.load(std::memory_order_acquire)) return "N/A";
    const int reps = replays.load(std::memory_order_relaxed);
    const bool is_off = off.load(std::memory_order_acquire);
    if (reps > 0) {
        if (is_off) return std::format("ON(replays={},partial={})", reps, reason_str());
        return std::format("ON(replays={})", reps);
    }
    if (is_off) return std::format("OFF({})", reason_str());
    return "ON";
}

State& state() {
    static State s;
    return s;
}

void State::reset() {
    decode_graph.reset();
    spec_graph.reset();
    l2_hints.reset();
    prefill_gemm_pin.reset();
    sliding_l2_split.reset();
    moe_mma.reset();
    spec_sources().reset();
    spec_shape().reset();
    spec_wide().reset();
    std::lock_guard<std::mutex> lk(notes_mu);
    notes.clear();
}

void State::reset_request() {
    decode_graph.reset_request();
    spec_graph.reset_request();
    spec_sources().reset();
    spec_shape().reset();
    spec_wide().reset();
    std::lock_guard<std::mutex> lk(notes_mu);
    notes.clear();
}

void record_spec_source(SpecSource source, int proposed_tokens, int accepted_tokens) noexcept {
    const auto i = static_cast<int>(source);
    if (i < 0 || i >= k_spec_sources) return;
    SpecSourceStats& s = spec_sources();
    s.rounds[i].fetch_add(1, std::memory_order_relaxed);
    s.proposed[i].fetch_add(proposed_tokens, std::memory_order_relaxed);
    s.accepted[i].fetch_add(accepted_tokens, std::memory_order_relaxed);
    if (source == SpecSource::drafter) spec_shape().record(proposed_tokens, accepted_tokens);
}

std::string format_spec_sources() {
    constexpr std::string_view k_names[k_spec_sources] = {"draft", "sfx", "host", "wide"};
    const SpecSourceStats& s = spec_sources();
    std::string out;
    for (int i = 0; i < k_spec_sources; ++i) {
        const int r = s.rounds[i].load(std::memory_order_relaxed);
        if (r == 0) continue;
        out += std::format("{}{}:{}/{}/{}", out.empty() ? "" : ",", k_names[i], r,
                           s.accepted[i].load(std::memory_order_relaxed),
                           s.proposed[i].load(std::memory_order_relaxed));
    }
    return out;
}

void record_spec_wide(int proposed_tokens, int accepted_tokens, double ms) noexcept {
    int slot = 0;
    while (slot + 1 < k_wide_slots && proposed_tokens > k_wide_bucket_tokens[slot]) ++slot;
    SpecWideStats& s = spec_wide();
    s.rounds[slot].fetch_add(1, std::memory_order_relaxed);
    s.accepted[slot].fetch_add(accepted_tokens, std::memory_order_relaxed);
    s.us[slot].fetch_add(static_cast<int64_t>(ms * 1000.0), std::memory_order_relaxed);
}

std::string format_spec_wide() {
    const SpecWideStats& s = spec_wide();
    std::string out;
    for (int i = 0; i < k_wide_slots; ++i) {
        const int n = s.rounds[i].load(std::memory_order_relaxed);
        if (n == 0) continue;
        out += std::format("{}{}:{}/{}/{:.1f}", out.empty() ? "" : ",", k_wide_bucket_tokens[i], n,
                           s.accepted[i].load(std::memory_order_relaxed),
                           static_cast<double>(s.us[i].load(std::memory_order_relaxed)) / 1000.0);
    }
    return out;
}

std::string format_spec_shape() {
    const SpecShapeStats& s = spec_shape();
    std::string ks;
    std::string pos;
    for (int k = 0; k < k_shape_slots; ++k) {
        const int n = s.rounds_at_k[k].load(std::memory_order_relaxed);
        if (n != 0) ks += std::format("{}{}:{}", ks.empty() ? "" : ",", k, n);
    }
    for (int i = 1; i < k_shape_slots; ++i) {
        const int reached = s.reached[i].load(std::memory_order_relaxed);
        if (reached == 0) break;
        pos += std::format("{}{}/{}", pos.empty() ? "" : ",",
                           s.passed[i].load(std::memory_order_relaxed), reached);
    }
    if (ks.empty()) return {};
    return "spec_k=" + ks + " spec_pos=" + pos;
}

void State::note(const char* tag, const char* reason) {
    std::lock_guard<std::mutex> lk(notes_mu);
    auto& entry = notes[tag ? tag : "unknown"];
    ++entry.first;
    if (entry.second.empty() && reason && *reason) entry.second = reason;
}

void set_sink(Sink sink) {
    auto& st = active_sink();
    std::lock_guard<std::mutex> lk(st.mu);
    st.sink = std::move(sink);
}

void set_console_echo(bool enabled) { active_sink().echo.store(enabled, std::memory_order_release); }

std::string State::format_summary(const Summary& s) const {
    const double accept = s.spec_rounds > 0
                              ? static_cast<double>(s.spec_accepted_tokens) /
                                    static_cast<double>(s.spec_rounds)
                              : 0.0;
    const double total_s = s.prefill_s + s.decode_s;
    std::string line = std::format(
        "[seppia:perf] decode_graph={} spec_graph={} l2_hints={} prefill_gemm_pin={} "
        "sliding_l2_split={} moe_mma={} kv_format={} reuse={} reused={} prefilled={} "
        "generated={} accept={:.2f}/rnd prefill={:.3f}s decode={:.3f}s ttft={:.3f}s total={:.3f}s",
        decode_graph.format(), spec_graph.format(), l2_hints.format(), prefill_gemm_pin.format(),
        sliding_l2_split.format(), moe_mma.format(), s.kv_format, s.reuse_mode, s.reused_tokens,
        s.prompt_tokens - s.reused_tokens, s.generated_tokens, accept, s.prefill_s, s.decode_s,
        s.ttft_s, total_s);
    if (s.vram_total_bytes > 0) {
        line += std::format(" vram={:.2f}/{:.2f}GiB",
                            static_cast<double>(s.vram_used_bytes) / k_gib_bytes,
                            static_cast<double>(s.vram_total_bytes) / k_gib_bytes);
    }
    if (const std::string src = format_spec_sources(); !src.empty()) line += " spec_src=" + src;
    if (const std::string shape = format_spec_shape(); !shape.empty()) line += " " + shape;
    if (const std::string wide = format_spec_wide(); !wide.empty()) line += " spec_wide=" + wide;
    return line;
}

std::string State::format_warnings() const {
    std::string warns;
    auto add_warn = [&](std::string_view item) {
        if (!warns.empty()) warns += "; ";
        warns += item;
    };
    const std::pair<const char*, const Gate*> gates[] = {
        {"decode_graph", &decode_graph},
        {"spec_graph", &spec_graph},
        {"l2_hints", &l2_hints},
        {"prefill_gemm_pin", &prefill_gemm_pin},
        {"sliding_l2_split", &sliding_l2_split},
        {"moe_mma", &moe_mma},
    };
    for (const auto& [name, g] : gates) {
        if (g->warn_off.load(std::memory_order_acquire)) {
            add_warn(std::format("{}=OFF({})", name, g->reason_str()));
        }
    }
    {
        std::lock_guard<std::mutex> lk(notes_mu);
        for (const auto& [tag, info] : notes) {
            add_warn(std::format("{}(x{}: {})", tag, info.first,
                                 info.second.empty() ? std::string_view("fallback")
                                                     : std::string_view(info.second)));
        }
    }
    return warns;
}

void State::emit(const Summary& s) const {
    bool echo = true;
    {
        auto& sink_st = active_sink();
        std::lock_guard<std::mutex> lk(sink_st.mu);
        if (sink_st.sink) sink_st.sink(s);
        echo = sink_st.echo.load(std::memory_order_acquire);
    }
    const std::string warns = format_warnings();
    if (echo) {
        write_stderr(format_summary(s));
        if (!warns.empty()) {
            const std::string warn_line = "[seppia:perf:warn] " + warns;
            write_stderr(warn_line);
            log::record("warn", warn_line);
        }
    } else if (!warns.empty()) {
        log::warn("[seppia:perf:warn] " + warns);
    }
}

}
