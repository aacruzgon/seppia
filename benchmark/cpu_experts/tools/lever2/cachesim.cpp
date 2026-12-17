// Expert-cache replacement simulator for lever 2 (hit rate). One cache per MoE layer, replaying routing traces.
// Engine policy (src/kernels/moe/handoff.cu publish_kernel): decayed LFU key += uses, decay per call of the layer;
// victims = lowest key among slots not used in this call; pulls <= min(fills, missed experts - 1) ("keep-1"),
// candidates ordered by token count then key; a pull always admits. No next-layer prefetch is modelled (all
// policies compared without it).
// OPT: Belady with bypass under the same pull cap: admit a missed expert only if its next use is sooner than the
// farthest next use among evictable residents, evict that one. "OPT-free" lifts the pull cap (residency ceiling).
//
// usage: cachesim TRACE.srtr POLICY SLOTS [fills=3] [decay=0.98] [maxw=8] [layer_slots_file]
//   POLICY: lfu | lru | lfu-admit (pull only if hotter than the victim) | opt | opt-free
//   trace: v1 (header {magic, layers, top_k, tokens} + tokens x layers x top_k u8; one call per token) or
//          v2 (same, then u32 ncalls + u32 width per call, then the round log). Calls wider than maxw are skipped
//          (prefill chunks and wide verifies do not use the decode cache path).
// output: one line: calls, misses/call, misses/token, distinct/call, fills/call, cpu/call, hit rate (per routed
//         expert-call, i.e. 1 - misses/distinct), per-layer misses (with -v).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: cachesim TRACE POLICY SLOTS [fills] [decay] [maxw] [layer_slots_file]\n"); return 2; }
    const std::string path = argv[1], pol = argv[2];
    const int S = std::atoi(argv[3]);
    const int F = argc > 4 ? std::atoi(argv[4]) : 3;
    const double decay = argc > 5 ? std::atof(argv[5]) : 0.98;
    const int maxw = argc > 6 ? std::atoi(argv[6]) : 8;
    std::vector<int> layer_slots;
    std::ifstream in(path, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), {});
    uint32_t hdr[4]; std::memcpy(hdr, raw.data(), 16);
    const int L = (int)hdr[1], K = (int)hdr[2]; const long T = hdr[3];
    const uint8_t* route = raw.data() + 16;
    size_t off = 16 + (size_t)T * L * K;
    std::vector<long> start, width;
    if (off + 4 <= raw.size()) {
        uint32_t nc; std::memcpy(&nc, raw.data() + off, 4); off += 4;
        long s = 0;
        for (uint32_t c = 0; c < nc; ++c) { uint32_t w; std::memcpy(&w, raw.data() + off + 4 * c, 4); start.push_back(s); width.push_back(w); s += w; }
    } else {
        for (long t = 0; t < T; ++t) { start.push_back(t); width.push_back(1); }
    }
    std::vector<int> calls;
    for (size_t c = 0; c < start.size(); ++c)
        if (width[c] >= 1 && width[c] <= maxw && start[c] + width[c] <= T) calls.push_back((int)c);
    if (argc > 7) { std::ifstream ls(argv[7]); int v; while (ls >> v) layer_slots.push_back(v); }
    const int E = 256;
    const int C = (int)calls.size();
    double miss = 0, distinct = 0, fills = 0, cpu = 0, tokens = 0;
    std::vector<double> miss_layer(L, 0.0);
    for (int c : calls) tokens += width[c];
    for (int l = 0; l < L; ++l) {
        const int SL = layer_slots.empty() ? S : layer_slots[l];
        // per call: needed experts with token counts
        std::vector<std::vector<std::pair<int, int>>> need(C);
        for (int i = 0; i < C; ++i) {
            int cnt[256] = {0};
            const int c = calls[i];
            for (long r = start[c]; r < start[c] + width[c]; ++r)
                for (int k = 0; k < K; ++k) cnt[route[((size_t)r * L + l) * K + k]]++;
            for (int e = 0; e < E; ++e) if (cnt[e]) need[i].push_back({e, cnt[e]});
        }
        // next use index per (call, expert) for OPT
        std::vector<int> next_at(E, C);
        std::vector<std::vector<int>> nxt(C);
        if (pol.rfind("opt", 0) == 0) {
            for (int i = C - 1; i >= 0; --i) {
                nxt[i].resize(need[i].size());
                for (size_t j = 0; j < need[i].size(); ++j) nxt[i][j] = next_at[need[i][j].first];
                for (auto& [e, n] : need[i]) next_at[e] = i;
            }
        }
        std::vector<int> slot_of(E, -1), next_use(E, C);
        std::vector<int> resident;  // experts
        std::vector<double> key(E, 0.0);
        std::vector<int> last(E, -1);
        double now = 0.0;  // LFU in log space: key = log(sum uses * decay^(now-t)), stored as score*decay^-now
        const double lam = (decay > 0 && decay < 1) ? -std::log(decay) : 0.0;
        const bool per_token = std::getenv("DECAY_PER_TOKEN") != nullptr;
        for (int i = 0; i < C; ++i) {
            now += per_token ? lam * (double)width[calls[i]] : lam;
            std::vector<char> used(E, 0);
            std::vector<std::pair<int, int>> missing;
            for (size_t j = 0; j < need[i].size(); ++j) {
                const int e = need[i][j].first;
                used[e] = 1;
                if (slot_of[e] < 0) missing.push_back(need[i][j]);
                if (pol == "lfu" || pol == "lfu-admit") {
                    // key_e = now + log(exp(key_e - now) + uses)
                    key[e] = (last[e] < 0) ? now + std::log((double)need[i][j].second)
                                           : now + std::log(std::exp(std::max(key[e] - now, -80.0)) + need[i][j].second);
                }
                last[e] = i;
                if (pol.rfind("opt", 0) == 0) next_use[e] = nxt[i][j];
            }
            distinct += need[i].size();
            miss += missing.size(); miss_layer[l] += missing.size();
            int cap = pol == "opt-free" ? (int)missing.size() : std::min<int>(F, (int)missing.size() - 1);
            if (cap < 0) cap = 0;
            int pulls = 0;
            if (pol == "lfu" || pol == "lfu-admit" || pol == "lru") {
                std::sort(missing.begin(), missing.end(), [&](auto& a, auto& b) {
                    if (a.second != b.second) return a.second > b.second;
                    return pol == "lru" ? a.first < b.first : key[a.first] > key[b.first];
                });
                for (auto& [e, n] : missing) {
                    if (pulls >= cap) break;
                    if ((int)resident.size() < SL) { slot_of[e] = (int)resident.size(); resident.push_back(e); ++pulls; continue; }
                    int vi = -1; double vk = 1e300;
                    for (size_t r = 0; r < resident.size(); ++r) {
                        const int x = resident[r];
                        if (used[x]) continue;
                        const double kx = pol == "lru" ? (double)last[x] : key[x];
                        if (kx < vk) { vk = kx; vi = (int)r; }
                    }
                    if (vi < 0) break;
                    if (pol == "lfu-admit" && key[e] <= vk) continue;
                    slot_of[resident[vi]] = -1; resident[vi] = e; slot_of[e] = vi; ++pulls;
                }
            } else {  // OPT with bypass
                std::sort(missing.begin(), missing.end(), [&](auto& a, auto& b) { return next_use[a.first] < next_use[b.first]; });
                for (auto& [e, n] : missing) {
                    if (pulls >= cap) break;
                    if (next_use[e] >= C) continue;
                    if ((int)resident.size() < SL) { slot_of[e] = (int)resident.size(); resident.push_back(e); ++pulls; continue; }
                    int vi = -1; int vn = -1;
                    for (size_t r = 0; r < resident.size(); ++r) {
                        const int x = resident[r];
                        if (used[x]) continue;
                        if (next_use[x] > vn) { vn = next_use[x]; vi = (int)r; }
                    }
                    if (vi < 0 || vn <= next_use[e]) continue;
                    slot_of[resident[vi]] = -1; resident[vi] = e; slot_of[e] = vi; ++pulls;
                }
            }
            fills += pulls; cpu += missing.size() - pulls;
        }
    }
    std::printf("%s %s S=%d F=%d decay=%.3f calls=%d tokens/call=%.2f | misses/call %.3f misses/token-layer %.3f distinct/call %.3f hit %.4f fills/call %.3f cpu/call %.3f\n",
                path.substr(path.find_last_of('/') + 1).c_str(), pol.c_str(), S, F, decay, C, tokens / C,
                miss / C, miss / tokens / L, distinct / C, 1.0 - miss / distinct, fills / C, cpu / C);
    if (std::getenv("PER_LAYER")) { for (int l = 0; l < L; ++l) std::printf("%.4f ", miss_layer[l] / C); std::printf("\n"); }
    return 0;
}
