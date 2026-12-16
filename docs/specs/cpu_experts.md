# A CPU expert path for Seppia on the RTX 3070: phase 1 analysis and design

**Date:** 2026-12-15. **Box:** RTX 3070 8 GB (sm_86, PCIe 4.0 x16), Ryzen 7 5800X (Zen 3, 8 cores, AVX2/FMA/F16C,
no AVX-512 or VNNI, 32 MB L3), 62 GB of dual-channel DDR4-3200.
**Model:** Qwen4-35B-A3B UD-Q4_K_XL GGUF: 40 MoE layers, 256 experts, top-8, hidden size 2048, expert inter 512.
**Engine:** Seppia v0.7.0 (ea2a4aa).
**Scope:** no GPU was used in this phase. GPU numbers come from the 2026-12-15 Seppia logs and the 2026-12-14/15 Strata
logs. CPU numbers are new microbenchmarks, run at nice 10.

## 0. Summary and recommendation

**Today, half of every token waits on PCIe.** Seppia decodes at 51.3-52.6 tok/s (19.3 ms a token). Each token moves
about **230 MB over PCIe** (34% of the 668 MB of routed expert weight bytes), which costs about **9.6 ms**:
- **Zero-copy layers:** the 8 layers that hold 0 VRAM slots read all of their experts every token, 147 MB.
- **Cache misses:** the 32 cached layers (64 of 256 slots, LRU) miss 15% of lookups, and each miss copies its expert
  into VRAM, 78-83 MB.

Both transfers sit on the critical path, in series with the GPU's own ~9.8 ms.

**The CPU computes a missed expert faster than PCIe can deliver it.** The CPU reads it from DRAM at 36-40 GB/s, against
PCIe at 23.5-26.3 GB/s. It also removes the copies.

**Placement matters as much as the CPU.** Today 8 layers get no slots because the planner's slot floor is 64
(`k_max_decode_m × top_k`): a layer gets 64 slots or none. A placement that covers all 40 layers, guided by a routing
profile, cuts the RAM-side bytes from 230 to about 125-157 MB per token.

**Decode bounds from the measured inputs (`tools/bounds.py`):**

| Design | tok/s |
|---|---|
| today, measured | 51.3-52.6 |
| (a) ceiling of today's design (LRU fill + zero-copy, PCIe only) | 54 with today's placement; 63-66 with the best placement |
| (b) CPU path + static placement on all layers, 8-bit trunk | 77-81 (CPU alone) / 81-85 (CPU + PCIe share) |
| (b) + adaptive tier + L3 prefetch + 5-bit trunk | 94-103 |
| (b) floor with perfect CPU/GPU overlap, 5-bit trunk | 115 |
| Strata on this box, same night | 78.4-82.2 (8-bit trunk); 88.3-94.5 (5-bit trunk) |

**Recommendation: build it.**
- It is the only route by which Seppia reaches or passes Strata at decode.
- With the same 8-bit trunk, expect parity: ~80 against 79-82.
- With the 5-bit trunk, the adaptive tier and L3 prefetch, expect about 95-103 against Strata's 88-94.
- The margin is modest. It depends on Seppia's GPU time per token (estimated at ~9.8 ms, close to Strata's) and on the
  hit-rate curve, which I took from Strata's logs (the measurement to confirm it is item 4.0).

**Caveat: the agent benchmark depends mostly on prefill, which this path does not fix.**
- Seppia's 8-turn agent run takes 60 s; Strata's takes 28-30 s.
- About 45 of Seppia's 60 s is prefill: 855 tok/s against Strata's 2,900. The CPU expert path removes at most ~6 s of the
  remaining decode time.
- Prefill is a separate track (§4, item P). I give its bound and a likely cause, but no design.

## 1. How Seppia handles an expert miss today

**Code path** (decode, `src/models/qwen4/forward.cpp:1624-1646`):
1. The router (bf16 GEMV + top-k) runs.
2. `cache::remap` (`src/kernels/moe/cache.cu:156-270`) runs one block of 256 threads per layer. If all experts hit, it
   only stamps them. Otherwise it LRU-ranks the victims and rewrites the `expert_slot`/`slot_expert` tables. The misses
   become fill jobs.
3. `cache::fill` (`cache.cu:401-408`, 16 blocks of 256 threads) copies each missed expert's planes from pinned host RAM
   into its VRAM slot. It uses `__ldcs` zero-copy reads over PCIe and runs **in the stream, before** the expert kernels.
4. `up_down_s8tc_slots` runs the 8 experts out of the slots.
5. The shared expert runs at the same time on the aux stream.
6. `hc_post_combine_moe_slots` combines the results.

**Zero-copy layers.** A layer with 0 slots runs the same expert kernel on `top_idx` directly over the pinned host
pointers, so the kernel itself streams 8 experts over PCIe.

**Everything is in one CUDA graph** per decode width (`run_decode_impl`, `forward.cpp:1939`).

**Placement** (`src/models/qwen4/placement.cpp`, `load.cpp:2470-2560`):
- `min_slots = k_max_decode_m × top_k = 64`. Every cached layer must be able to hold a full 8-token verify window.
- `plan()` therefore gives each backed layer either a uniform count of at least 64 or 0, in layer order.
- With auto VRAM (all free minus 512 MiB): **64 slots on 32 layers (3.91 GiB) and 0 on layers 32-39**, the 2.30 MB
  q5_K/q6_K layers.
- Experts live in 20.31 GiB of pinned, THP-backed host RAM (`PinnedHost` = `alloc_host_huge` + `cudaHostRegister`).
- q4_K gate/up planes are repacked in place to the `s8tc_16x256` MMA tile layout, host copies included. q5_K and q6_K
  planes stay in GGUF layout.

**Bytes per expert** (`gguf-sizes.txt`; layer 40 is the MTP block):

| Layers | gate/up | down | Bytes per expert | Top-8 per token |
|---|---|---|---|---|
| 0-15 | q4_K | q5_K | 1.901 MB | 15.2 MB |
| 16-23 | q4_K | q6_K | 2.040 MB | 16.3 MB |
| 24-39 | q5_K | q6_K | 2.302 MB | 18.4 MB |

All 40 layers: **668.5 MB of routed expert bytes per token**. The dense trunk is 2.06 GB (q8_0) and the LM head
0.42 GB.

### Decode hit rate of the cached layers
- **ppl run** (decode mode, 44,067 tokens, 33 cached layers; `seppia/logs/ppl-default.log`): **85.3%** (10.0 M hits,
  1.73 M misses). These are all decode lookups.
- **Serve runs:** the logged rate mixes prefill lookups in.
  - `s1-plain-auto`: 50.3% overall. Per layer there were 60,627 lookups. Of these, 24,392 are decode (8 × 3,049
    replays) and ~36,235 prefill: 161 chunks, ≤ 64 hits and ~192 misses each.
  - Taking the prefill hits out (9,800-10,300 per layer) leaves a **decode hit rate of 83-85%**.
  - `s2-plain-park6` gives 84-88% the same way.
- Used below: **h = 0.84-0.85** on cached layers.

### PCIe bytes per decode token (plain, T = 1)

| Source | Experts per token | MB per token |
|---|---|---|
| Zero-copy layers 32-39 (0 slots: every expert, every token) | 64 | 147.3 |
| Misses in cached layers 0-31: 256 × (1 - h) at 2.04 MB average, copied into VRAM by `fill` | 38-41 | 78-83 |
| **Total RAM-side** | **102-105** | **225-231** (34% of routed bytes) |

### Where the 19.3 ms of a token goes
- **PCIe:** 230 MB / 23.5 GB/s (sustained; `ram/pcie.out` pcieloop) = **9.6-9.8 ms**. That is 8.6-8.8 ms even at the
  26.3 GB/s peak.
- **GPU:** the remaining **~9.5-10 ms**. Of this, ~1.2 ms is the 438 MB of VRAM hit experts and ~8.6 ms is everything
  else.
- **Floor check:** the trunk, head and hits are 2.86 GB/token, which at 400-448 GB/s is 6.4-7.1 ms. So the GPU side
  runs at ~70% of its bandwidth floor. That is the usual latency of small decode kernels; Strata measured 160 us a
  layer of GPU-only critical path.
- **Overlap:** none, beyond the shared expert on the aux stream. The fills precede the expert kernel, and the
  zero-copy kernels stall on PCIe.
- **The model reproduces the measurement:** G = 9.8 ms plus PCIe at 23.5 GB/s gives 51.0 tok/s, against 51.3-52.6
  measured (`bounds-v2.txt`).

**For comparison, Strata on this box** (engine logs `~/.local/state/strata/launch/ud-q4_k_xl-{128k,1m}.engine.log`,
aggregated over 302 runs). With a static PROFILE placement and the adaptive tier, the share of routed experts served
from VRAM is:

| Slots | Served from VRAM |
|---|---|
| 1065 | 65% |
| 1271 | 70% |
| 1637 (bench config) | 73.4% |
| 1967 | 76.4% |

In the bench config, 4-5% of routed experts went over PCIe and **22% to the CPU**.

## 2. Lower bounds

Model (`tools/bounds.py`):

T = G_ne + Σ_l T_moe(l)

where G_ne is the GPU's non-MoE time per token and T_moe(l) is layer l's MoE time.

### Inputs (all measured unless marked)

**Bandwidths**

| Input | Value | Source |
|---|---|---|
| PCIe H2D / zero-copy kernel | 26.3 GB/s | `ram/pcie.out` |
| PCIe, sustained loop | 23.5 GB/s | same file |
| CPU DRAM read, AVX2 streams | 40-44 GB/s at 1-8 threads; 39.9 with 16 SMT threads | `bench-01`, `ram/rdbw_suite.out` |
| CPU + PCIe at the same time | 49 GB/s | `ram/both.out` |
| VRAM, GEMV streams (assumed) | 400 GB/s | of 448 peak |

**Cold experts in a real pool layer:**
- What is timed: wake on an epoch store → gate/up rows split over threads → spin barrier → down rows by output row →
  done counter.
- q4_K/q5_K (1.90 MB): **47-52 us**. q5_K/q6_K (2.30 MB): **61-64 us**. That is 36-40 GB/s at 5-7 threads (`bench-03`).
- With 3 threads it is compute-bound at 54-62 us. Strata's xbench agrees: 44-47 and 58 us (`ram/xsuite.out`).

**GPU time G per token:**
- 9.8 ms: implied by the measured 51-52 tok/s minus PCIe at 23.5 GB/s.
- 8.0 ms is an optimistic case.
- The 5-bit trunk saves 1.4 ms (`dense-q5k-imx.gguf`: 2.06 → 1.49 GB). On Strata the same swap took 78.7 → 88.5 tok/s,
  12.7 → 11.3 ms.

**Hit-rate curves:**
- LRU at 64 of 256 slots: 84-85% (above).
- Static profile on all layers, fitted to Strata's numbers: miss(s) ≈ 0.236 · (s/1967)^-0.59.
- Static + adaptive: assumed 0.80 at today's ~1,990 slots.

**Handoff:** 6 us per layer with CPU work. The parts:
- Doorbell kernel: 3.5-4.1 us (Strata, nsys on this 3070).
- CPU wake: 0.05-0.10 us spin RTT (`bench-01`).
- Result poll and read over PCIe: ~1-2 us (estimate; to be measured, §4.0).

### Results, G = 9.8 ms (the calibrated case; the G = 8.0 table is in `bounds-v2.txt`)

| Design | ms / token | tok/s | RAM-side MB / token |
|---|---|---|---|
| (a) today: 32×64 LRU + 8 zero-copy layers, PCIe 23.5 GB/s | 19.6 | 51.0 | 231 |
| (a) same, PCIe at the 26.3 peak | 18.6 | 53.8 | 231 |
| (a) best placement in today's design: LRU on all 40 layers (~51 slots, H ≈ 0.80) | 15.1 | 66.1 | 134 |
| (c) static profile, 1,990 slots (H = 0.766), misses over PCIe | 15.9 | 62.7 | 157 |
| (b) CPU for misses, static 1,990, CPU 38 GB/s | 12.95 | 77.2 | 157 |
| (b) + PCIe share (CPU + PCIe 45 GB/s) | 12.3 | 81.3 | 157 |
| (b) static + adaptive (H = 0.80), CPU + PCIe | 11.8 | 84.8 | 134 |
| (b) + L3 prefetch at 45% recall | 11.3 | 88.8 | 134 |
| (b) + 5-bit trunk (2,260 slots, H = 0.815), CPU + PCIe | 10.2 | 98.3 | 124 |
| (b) + 5-bit trunk + L3 prefetch | 9.7 | 103.3 | 124 |
| (b) floor: perfect overlap, T = max(GPU, RAM/45) | 8.7 | 115.4 | 124 |

### How to read the bounds
- **(a), today's design.**
  - Its ceiling is 54 tok/s with today's placement. Seppia is at 95% of it.
  - Removing the zero-copy layers is worth +20-30% even without a CPU path.
  - Overlapping PCIe with compute would need the routing ahead of time. Strata measured the predictors that are
    available before a layer's own attention output at 50-65% recall at 6-8 picks (`ram-report.md`). So the
    practical bound stays near the serialized one.
- **(b), CPU misses.**
  - A miss costs ~1.6× less time on the CPU than over PCIe: 2.04 MB at 38 GB/s is 54 us, against 87 us at 23.5 GB/s.
  - The VRAM hit experts and the shared expert of the same layer run during it, but they are short (~30 us).
  - The per-layer max() leaves ~45-50 us per layer exposed: about 2 ms per token at H = 0.8.
  - DRAM is the binding resource. The total RAM-side rate cannot exceed ~45-49 GB/s whatever the split between CPU
    and PCIe.
  - So every point of VRAM hit rate is worth about 0.17 ms per token: 1% of 668 MB at ~40 GB/s.
- **(c), static profile vs LRU.**
  - At equal capacity, LRU does slightly better per layer: 84-85% at 25% capacity, against ~80% for static.
  - But in today's design LRU pays a full PCIe copy for every miss.
  - With a CPU path, the best mix is: a static core for determinism and zero copies, plus a small adaptive tier that
    admits experts by decayed frequency (Strata's `ADAPT_FETCH`). That tier gets the temporal locality without paying
    a copy per miss.
- **The bound that matters for beating Strata is G.**
  - At equal hit rate, the CPU side costs both engines the same DRAM time.
  - Seppia's G (~9.8 ms, 8-bit trunk) is about Strata's: Strata's 8-bit-trunk decode of 79-82 tok/s matches the model's
    77-85.
  - Moving the GPU side toward its 7.1 ms floor would be worth up to +25% more on top of everything here, but that is
    GPU-kernel work, not this path.

## 3. Design: a CPU expert path that fits Seppia

### 3.1 Placement (load time)

**Host copies.**
- All 10,240 experts stay in the existing pinned, THP-backed host arena, in **GGUF-native layout**. Do not repack the
  host copies to `s8tc`.
- The CPU reads GGUF blocks directly.
- VRAM-resident q4_K planes are repacked on the GPU at load (the `repack_s8tc_inplace` kernel already exists).
- Adaptive promotions use a fused fill + repack kernel: stage a 16-row strip in shared memory, write the tile. This
  is the existing repack kernel with a host source pointer.

**Choosing the VRAM-resident set.**
- Use a per-(layer, expert) routing profile.
- Saving a pair in VRAM is worth p(l, e) × b_l × (1/BW_cpu − 1/BW_vram), and it costs b_l bytes. The bytes cancel, so
  the optimal greedy order is by **p(l, e) alone**, until the VRAM expert budget is spent.
- This gives non-uniform slots per layer.
- No layer drops to 0 slots unless its profile says so. The 64-slot floor goes away, because overflow now goes to
  the CPU, not to "the slot pool must hold the whole window".

**Splitting the budget.**
- Keep ~85-90% static.
- Keep ~10-15% as an adaptive tier, plus 1-2 spare landing slots per layer.

**Where the profile comes from.**
- A device counter, `atomicAdd(count[l][e])` in the classify kernel (8 per layer per token).
- Dump it after a calibration run: the ppl corpus, or real agent traffic.
- Keep it decayed online for the adaptive tier.
- Strata's `qwen4_strp_ranks.bin` (MIT) is a ranking only. It can seed a first profile, with notice.

**Memory.** 20.3 GiB of experts plus 10.7 GiB of PLE stay pinned: 31 of 62 GB. No second copy.

### 3.2 Per-layer protocol inside the decode graph (no host nodes, no re-capture)

**GPU side**, per layer, in stream order:
1. **router.** Unchanged.
2. **classify + doorbell.** One block. It replaces `remap`/`fill`.
   - Map each (token, k) to a VRAM slot, or to CPU (−1).
   - Deduplicate the CPU experts across tokens: list of (expert, token mask, weights).
   - Quantize the m token activations to q8_K on the GPU: 8 blocks × 292 B = 2.3 KB per token, so less PCIe and no
     CPU quantize.
   - Write the job record and the activations into a mapped pinned **job ring** (`cudaHostAllocMapped`, one 4 KB slot
     per layer).
   - `__threadfence_system()`, then a **posted store** of `seq` to the doorbell word.
   - Take `seq` from a **device-memory counter** incremented in the kernel. A kernel argument is frozen at capture
     (Strata's "cloned literal"), and a read-modify-write on mapped memory costs a PCIe read: 4.08 vs 3.48 us.
   - If no expert goes to the CPU, still ring, with n_jobs = 0. That keeps the CPU's layer clock and lets it prefetch
     ahead.
3. **GPU hit experts.** `up_down_s8tc_slots` over `slot_idx`, skipping −1 entries.
4. **Shared expert.** On the aux stream, as today.
5. **wait_cpu.** One warp.
   - Read the device-side `n_jobs`. If it is 0, return at once.
   - Otherwise spin `ld.acquire.sys` on the mapped done word with `__nanosleep(100)` until it equals `seq`.
   - Bound the spin with `%globaltimer` (e.g. 2 s). On timeout, set a device error word, zero the CPU contribution and
     return. The host turns that into a `perf::state().note("moe_cpu_timeout")` and fails the request. Never hang the GPU.
6. **combine.** `hc_post_combine_moe_slots` gains one pointer, `cpu_rows`: mapped fp32 [m][2048], the CPU's
   **already-weighted** sum of its experts per token. Each block reads its column slice over PCIe, 8 KB per token in
   parallel. Launch with PDL behind the wait.

**One graph per m, as today.**
- The CPU path changes only which kernels are captured. Layers whose experts are all resident (if a profile makes any)
  capture no doorbell.
- On session reset (between launches), the host zeroes the device `seq` counter and the CPU's expected counter.

**Why not host nodes or conditional nodes?**
- A `cudaLaunchHostFunc` node runs on the driver's callback thread and blocks the stream. Strata measured 4 us warm
  and 985 us cold per callback, and its DMA mode hit a driver lock.
- A conditional IF node to skip the wait costs about as much as the early-exit kernel.

### 3.3 CPU pool

**Threads.**
- One worker per physical core, pinned.
- On this box: **cores 1-5**. CI is pinned to cores 6-7, and core 0 takes the GPU interrupts and the host thread. In
  the benchmark, core 0 in the pool cost 25 → 32 us per hot expert.
- When CI is off, cores 1-7 help only the compute-bound cases (hot, multi-token). Cold layers are DRAM-bound at
  5 threads.
- SMT siblings do not help (39.9 GB/s with 16 threads).

**Waiting for the doorbell.**
- During a request, workers spin on the doorbell line with `pause`. Measured: spin RTT 0.07-0.10 us, fork-join of 6
  threads 0.16 us.
- **MONITORX/MWAITX** (AMD, user mode) is as fast: 0.05-0.07 us RTT. It idles the core in C0 at low power and gives
  the SMT sibling its resources.
  - Use it **if** a GPU posted write to the monitored line wakes it. That needs a GPU test (§4.0); the CPU-to-CPU test
    passes.
- Between requests, park on a futex: 4 us median wake, 80 us p99, so never inside a token.
- The engine wakes the pool before the first graph launch of a request.

**Work split per layer.** This is the scheme `cpu_expert_bench` measures.
- **Phase A:** gate/up rows of all the layer's CPU experts, concatenated (m × 512 rows). Each thread takes a
  **static contiguous slice**. ff = silu(gate·x) × (up·x), fp32.
- **One spin barrier.**
- **Phase B:**
  - Each thread quantizes all m × nt intermediate vectors to q8_K itself (2 blocks each; redundant, cheaper than
    another barrier).
  - It then computes its **slice of output rows** across all m experts and accumulates Σ_e w_e,t · down_e(h_e,t).
  - Disjoint output rows mean no cross-thread reduction and no atomics.
- **The last finisher**, detected by a `fetch_add` on the done count, issues `_mm_sfence` and stores `done = seq` to the
  mapped done word.
- **Why static slices?** The rows a thread computes are the rows it prefetched, so the L3 prefetch stays local to that
  thread's core.
  - Strata's alternative is dynamic gate/up → down task stealing (POOL_DEP). It balances better under
    interference, -2.9% window time.
  - Choose by p90 under CI load (§4).

**Output stores.** Regular stores to the mapped buffer; the GPU's PCIe reads snoop the CPU caches. Non-temporal stores
(`movntps` + `sfence`) are an A/B for the GPU read latency (§4.0).

### 3.4 AVX2 kernels: algorithms and the low-level tricks

These are measured, and correct against a scalar integer reference (rel ≤ 1.1e-6) in `tools/cpu_expert_bench.cpp`.

**The dot product.**
- Weights are u8 nibbles or 5-6-bit codes; activations are s8.
- `vpmaddubsw` (u8 × s8 → s16 pairs) then `vpmaddwd` with the broadcast 16-bit sub-block scale → int32 lanes.
- No saturation is possible: the worst case is q6_K at 63 · 128 · 2 = 16,128.
- The 8 sub-blocks of a super-block accumulate as **int32**.
- There is one `cvtepi32_ps` + FMA per super-block per token, and **one horizontal reduction per row**. A reduction per
  block made Strata's kernel compute-bound (expert.hpp comment).

**Unpacking.**
- q4_K: `and` / `srli_epi16 4` on 32-byte vectors, 2 ops per 64 weights.
- q5_K high bit: `cmpeq(and(qh, bit), bit) & 16`, or `slli(srli(qh, s), 4) & 16`.
- q6_K: 2 high bits by `srli` + `and 3` + `slli 4`, OR'ed into the low nibble.

**Folding constants into the activation sums.**
- **q6_K's −32 offset** is folded into the q8_K `bsums`: −32 · Σ_g sc[g] · bsum[g]. That is one `vpmaddwd` per
  super-block, instead of ggml's extra `maddubs(32, q8)` per 32 weights.
- **q4_K/q5_K mins** use the bsums: `hadd_epi16` pairs × mins via `vpmaddwd`. They accumulate in a vector and reduce
  once per row.

**Scales.** The 12 packed bytes unpack into 8 scales and 8 mins with the ggml `utmp` trick (6 ALU ops), not a byte
loop: v2 kernels: q4_K/q5_K layers −15% cold at nt = 1 and −33% at nt = 4.

**Multi-token (verify windows, m ≤ 8).**
- Unpack each weight super-block **once**, keep the 8 unpacked vectors in registers, and loop over the tokens.
- AVX2 has 16 ymm registers: 8 weights + NT accumulators + scales. Keep **NT ≤ 4 per pass**; split larger windows
  into passes of 4.
- Broadcast the scales from memory (`vpbroadcastw` m16). The v2 shuffle form spilled at NT = 4/8 on q5_K: 93 vs 64 us.
- Weight bytes are read once per window. Measured cold, 5 threads, q4_K/q5_K: nt = 2 is free (48 vs 47 us/expert),
  nt = 4 costs 57 us, nt = 8 costs 115 us.

**Prefetch.**
- **`prefetcht0/t1/t2` over a whole slice does nothing on Zen 3:** 43-46 us vs 47-52 cold. The prefetches are dropped
  when the miss buffers fill.
- **Touching one byte per 64 B line** (real loads, as Strata's L3_PF does) reaches hot speed: 23-27 us per 1.9 MB
  expert vs 47-52 cold.
- So the L3 prefetch must use loads, issued by the same thread that will compute those rows. Zen 3's L3 is a victim
  cache, so the lines land in that core's L2, then L3.
- Inside a row stream, the hardware stream prefetcher suffices. Software prefetch inside the row loop gave nothing
  measurable in Strata (`STRATA_ROW_PF`, default off).

**Pages.** The arena is already on 2 MB THP (Strata measured ≤ 2% difference to 4 KB pages). Keep it that way. Check
`AnonHugePages` of the pinned range at start-up, and note it in `[seppia:perf]` if it is missing.

**Compute headroom.** Hot rates:
- Measured: 55-80 GB/s (5-7 threads, nt = 1).
- Strata's kq kernels: 93-101 GB/s at 5 threads.

Cold layers are DRAM-bound either way. The compute rate matters for prefetched experts and for verify windows. Targets:
- ≥ 95 GB/s hot.
- A 2-row × 1-token variant for nt = 1, sharing each activation load across two rows.
- Register-blocked NT = 2/4 variants.
- A dedicated q5_K/q6_K multi-token path. Strata has none on AVX2 and falls back to per-row dots.

### 3.5 Adaptive tier (promotions without stalling the token)

**Counters.** The classify kernel updates decayed per-(l, e) counters in device memory.

**When to promote.**
- After each token, the host compares the counts (a 40 × 256 device → pinned copy, overlapped).
- It picks promotions where count(miss) > 1.5 × count(weakest resident), as Strata's adaptive tier does.
- At most k per token, e.g. 2.

**How to promote.**
1. `cudaMemcpyAsync` the expert into a **spare landing slot** of that layer, on a low-priority copy stream, using the
   DMA engine.
2. A tiny `res_patch` kernel at the head of the next graph launch waits on the copy event (stream order) and swaps the
   table entry.
3. The evicted slot becomes the new spare.

**Why it never stalls.** The decode graph never waits on a copy, and the graph never sees a slot change in mid-token.

**L3 trick.** Promote right after the CPU computed that expert. Its 2 MB is probably still in L2/L3, and AMD's DMA
reads are coherent, served from the caches. That would save DRAM bandwidth. Measure it (§4.0).

**Determinism.** With the adaptive tier, the output depends on history, because CPU and GPU round differently.
Provide `--moe-place static` (profile only, no promotions) for reproducible greedy output and benchmarks. Strata
needed the same switch set.

### 3.6 PCIe share (optional, after the CPU path)

The GPU can compute some misses zero-copy at the same time as the CPU: 49 GB/s combined against ~40 for the CPU alone.

**Mechanism.**
- classify marks a third class.
- The GPU expert kernel reads those experts from the host pointers. It is the same kernel as for the zero-copy layers,
  so it needs the GGUF-layout path for q4_K, which already exists in `up.cu`.

**Choosing the split.** Per layer, by a least-squares model of CPU and GPU time with forgetting: Strata's `PcieModel`
(`expert_source.hpp:441-533`), +1.2% there.

Worth +4-5% here.

### 3.7 L3 prefetch of predicted experts

The DRAM is idle during the GPU's ~150-200 us of non-MoE work per layer. Prefetching the next layer's likely CPU
experts in that window turns 47-63 us cold experts into 23-38 us hot ones.

**Predictor.**
- After layer l's CPU work, the workers run layer l+1's router on layer l's x: a bf16 2048 × 256 GEMV, ~1 MB,
  L3-resident.
- Take the top-4 non-resident experts by votes.
- Strata measured 38-44% recall at 3-4 picks. With the GPU's own early router it reaches 53-56%.

**Mechanism.** Touch loads on each thread's own row slices. Abort when the next doorbell rings.

**Budget.** 4 experts × 2 MB / 40 GB/s = 200 us, about the whole GPU phase. Use 2-3 picks for the 2.3 MB layers.

**Expected gain.** +4-6%, matching Strata's +5.8% on a 5950X.

### 3.8 Multi-token verify (MTP / DFlash2)

- classify deduplicates experts across the window. One CPU job reads the weights once for all the tokens routed to
  that expert (§3.4).
- On 8 GB, today's verify windows lose because every extra unique expert costs a PCIe copy. Measured: DFlash2
  47.8/30.9 and MTP 43.2 tok/s, against 51-52 plain.
- With the CPU at 38 GB/s and tokens nearly free up to nt = 2-4, a window's extra experts cost ~1.6× less. Strata gets
  DFlash2 code 111 tok/s against 76 with drafting off.
- So drafting becomes worth re-measuring once steps 1-3 exist. I give no bound: it depends on acceptance.

### 3.9 Telemetry and gates (house rules)

**`[seppia:perf]` gains:**
- `moe_cpu=ON(threads=5, cores=1-5)`
- `cpu_experts/tok`
- `cpu_us/layer p50/p90`
- `gpu_wait_us/layer`
- `ram_mb/tok`
- `vram_hit` (decode only, separate from prefill)
- `promotions/tok`

**Fallbacks must be visible.** If the pool cannot start (no AVX2, pin failure), fall back to today's path with
`perf::state().note("moe_cpu_off", reason)`.

**Tests:**
- CPU tests for the kernels: parity against a scalar integer reference and a ggml float reference, every format,
  nt = 1..8.
- The pool under `cpu-tsan`.
- An L0 test for the classify, doorbell and wait kernels, using a fake CPU responder thread.
- L1 eager vs graph bit-identity with static placement.

**Static analysis:** `perf_lint`. There is no getenv on the hot path: the options are parsed in `engine/options.cpp`.

### 3.10 Where it lives, and what can be reused from Strata (MIT)

**Where the code goes.**
- AVX2 kernels and the pool: a host-only target, `src/kernels/cpu/` (`seppia_kernels_cpu`). It is compiled with
  `-mavx2 -mfma -mf16c` per translation unit, with a runtime CPUID check, and has no CUDA.
- The classify, doorbell and wait kernels: `src/kernels/moe/`.
- Placement: `src/models/qwen4/placement.*`.
- The protocol wiring: `forward.cpp`.

**What can be reused from Strata (MIT; Copyright (c) 2026 Niko1221 and the Strata contributors).** Keep the notice in
`THIRD_PARTY_NOTICES.txt` and in the header of any file derived from it.
- The fence and doorbell discipline, and the 1-thread `wait_flag_ge` with `__nanosleep`:
  `engine/src/kernels/cuda/elementwise.cu:186-208, 538-582`; `verify_kernels.cu:2318-2333`.
- The epoch/CAS pool claim layout and the separate 64 B lines: `engine/include/strata/kernels/cpu/pool.hpp:8-27`.
- The L3 prefetch predictor and its abort rule: `pool.cpp:1758-1881`.
- `PcieModel`: `expert_source.hpp:441-533`.
- The q4_K multi-token dot: `kq_dots_avx2.cpp`, bit-exact to ggml-cpu. Either copy it with the notice or match it in
  tests.
- The `utmp` scale unpack is ggml's (MIT, ggml authors).
- `strata-orchestration-notes.md` maps all of it with line references.

## 4. Ranked build plan (by expected decode impact) and the measurements that confirm each step

**0. Ground truth first (GPU, small, through the orchestrator and `/tmp/debian-gpu.lock`).**
1. A routing trace: dump `top_idx` per layer per token during a `seppia ppl` decode run on the ppl corpus. This needs
   ~1 MB/1K tokens of instrumentation. It replaces the Strata-derived hit curves with Seppia's own: LRU vs static vs
   static + adaptive at 1,990 and 2,260 slots. Every number in §2 scales with it.
2. A 50-line CUDA handoff test, no model:
   - GPU posted store → CPU spin / MWAITX wake;
   - CPU store → GPU `ld.acquire.sys` poll;
   - an 8 KB mapped read in the combine;
   - DMA read of a just-computed expert (L3 snoop) vs a cold one.

   Gate: ≤ 6 us per layer end to end.

**1. CPU expert path with static all-layer placement** (§3.1-3.4). Expected **51.8 → 77-81 tok/s (+50%)** with the
8-bit trunk.
- Confirm on the bench.py protocol: decode code and prose (12 runs each), prefill 16K, agent 8 turns.
- `[seppia:perf]`: `cpu_us/layer` p50 ≤ 60 us at ~1.9 MB/expert; `gpu_wait_us` ≈ `cpu_us` − hit time;
  `ram_mb/tok` ≈ 157.
- nsys: no idle gaps > 50 us besides the waits.
- `seppia ppl` within ±0.002 of 2.0789.
- Greedy 512/512 identical across two runs.
- `profile_mem` shows 0 leaks.

**2. 5-bit dense trunk** (a GGUF with Q5_K dense tensors, e.g. Strata's `dense-q5k-imx.gguf` spliced into shard 1).
Expected **+12-15%**: −1.4 ms of GPU time plus ~270 more slots. Strata measured +12.5% for the same swap.
- Confirm: ppl and evals against the 8-bit trunk (quality gate), and the bench.py decode numbers.

**3. Adaptive tier** (§3.5). Expected **+4-5%** (H 0.766 → 0.80).
- Confirm: `vram_hit` decode rises to ≥ 0.80; `promotions/tok` ≤ 2; no token-time outliers from copies (p99).

**4. PCIe share** (§3.6). Expected **+4-5%**.
- Confirm: `ram_mb/tok` unchanged, while the CPU's share of time per layer falls. DRAM total ≤ 49 GB/s (perf
  uncore counters, or `ram_mb` × tok/s).

**5. L3 prefetch with touch loads** (§3.7). Expected **+4-6%**.
- Confirm: the predictor's recall from the routing trace of step 0; `cpu_us` per prefetched expert ≤ 30 us.

**6. Kernel compute to ≥ 95 GB/s hot**, plus NT-blocked multi-token kernels. Small for plain decode (cold is
DRAM-bound). It matters for steps 5 and 7.
- Confirm: `cpu_expert_bench` hot rows and nt = 4/8 rows.

**7. Drafting on top** (MTP, then DFlash2). Not bounded here.
- Confirm: the bench.py code/prose split and acceptance per round.

**Not worth doing before step 1:**
- Lowering today's 64-slot floor so that no layer is zero-copy: 51.8 → ~66 tok/s in today's PCIe design. It is
  superseded by step 1. It is the only meaningful win if the CPU path is not built.

**P. Prefill (separate track; the larger lever for the agent benchmark).**
- **Where the time goes:**
  - A 2,048-token chunk takes 2.4 s (855 tok/s).
  - Its non-resident experts are 17.2 GB = 0.65 s at 26.3 GB/s.
  - So ~1.75 s per chunk is not PCIe.
  - The 222-token side requests take 1.1 s each.
- **Likely cause, from the code:**
  - `nn/moe.cpp:130-147` stages misses in batches of 32 experts, using the SM copy kernel on the same stream as the
    GEMMs.
  - So copies and compute serialize, and the expert GEMMs run at ~64 tokens per expert.
- **Bound:** max(PCIe 0.65 s, GPU compute) per chunk. With a double-buffered copy-engine pipeline and larger chunks,
  that is ≥ 3,000 tok/s.
- **Effect on the agent run:** about 45 s → 12-15 s. That is more than everything above, which removes at most ~6 s of
  decode from the 60 s run.
- Needs its own phase-1 analysis.

## 5. Microbenchmarks (CPU only, nice 10, Strata server idle on the box, CI jobs 0)

Files: `tools/cpu_expert_bench.cpp`, `tools/run_bench.sh`, `tools/run_bench2.sh`. Logs: `bench-01-dram-sync.log`,
`bench-02-layer.log`, `bench-03-kernels-v2.log`.

**Superseded lines in `bench-01`:**
- Its `layer` lines are usage errors from an argument-count bug, fixed before `bench-02`.
- Its four prefetch-hint lines report 0.0 GB/s because of a units bug. Their times are valid: hints t0/t1/t2 at 85-87 us
  vs touch at 46 us for 2 × 1.9 MB.

**Pool layer, nt = 1, cores 1-5 (5 threads) / 1-7 (7 threads), v2 kernels, us per expert (`bench-03`):**

| Expert | Cold | Hot (in L2/L3) | Prefetched by touch | Cold at 3 threads |
|---|---|---|---|---|
| q4_K/q5_K, 1.90 MB | 47-56 / 51-55 | 33-34 / 24-25 | 34 / 26-27 | 59-63 (compute-bound) |
| q5_K/q6_K, 2.30 MB | 61-83 / 62-76 | 38 / 27-28 | 38-39 / 29-31 | 69-80 |

**Other measurements:**
- **DRAM read:** 39.9 (1 thread), 43.9 (3), 41.7 (5), 41.4 (6), 40.9 (8) GB/s.
- **Synchronization:**
  - spin round trip: 0.07-0.10 us (same CCX, and SMT sibling 0.07);
  - MWAITX round trip: 0.05-0.07 us;
  - futex wake round trip: 4.0-4.3 us median, 6-80 us p99;
  - fork-join of an empty job over 5 threads: 0.16 us median, 0.20 p99.
- **Multi-token, q4_K/q5_K, 5 threads, cold:**
  - nt = 1/2/4/8: 47/48/57/115 us per expert (v2);
  - hot nt = 8: 114 us, compute-bound.

**Caveats.**
- The prefetch rows include a bench artifact: the host thread's own prefetch runs before the simulated GPU gap, so the
  short-gap prefetch rows overstate what a 60-100 us gap allows. Use the 150 us rows.
- The m = 3 cold rows on 2.30 MB experts have a wide p90. The box had a light background load (Strata server idle,
  load average 1-2).

## 6. Files (in this folder)

| File | What it is |
|---|---|
| `REPORT.md` | This report. |
| `strata-orchestration-notes.md` | Strata's CPU-expert orchestration, with file:line references. |
| `gguf-sizes.txt`, `tools/gguf_sizes.py` | Tensor bytes by class and layer, read from the GGUF headers. |
| `bounds-v1.txt`, `bounds-v2.txt`, `tools/bounds.py` | The decode-time model. v2 uses the measured pool rates. |
| `bench-0*.log`, `tools/cpu_expert_bench.cpp`, `tools/run_bench*.sh` | Microbenchmarks. |

The Seppia branch `agent/seppia-cpu` carries:
- this report as `docs/specs/cpu_experts.md`;
- the tools and logs under `benchmark/cpu_experts/`.
