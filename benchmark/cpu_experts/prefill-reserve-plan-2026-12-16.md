# agent/seppia-plan: automatic VRAM split between the expert cache and prefill

Branch `agent/seppia-plan`, from `agent/seppia-combined` (dc64eeb). Worktree `.claude/worktrees/seppia-plan`.

## What it does
`allocate_scratch()` runs at finalize. KV, decode scratch and drafter weights are already placed by then. If experts
live in host RAM and `--moe-host-mb` was not given, it now does three things.

1. **Measures** the prefill scratch for the planned chunk. It uses the same `measure_prefill()` pass that the clamp
   already runs, so it is exact for this model, quant, context and drafter rather than a hard-coded MiB.
   - The planned chunk is 4,096 tokens, or the explicit `--prefill-chunk N`.
2. **Adds the ring target**, derived from shapes:
   - The target is groups (4) × 16 experts × the largest per-expert bytes across the host-backed layers, capped at
     `--prefill-ring` or the 512 MiB default.
   - For Qwen4-35B-A3B this is 4 × 16 × 2.3 MB ≈ 147 MiB. The existing 512 MiB post-scratch headroom already leaves
     the ring about 256 MiB, so the ring term only matters for models with bigger experts.
   - Need = scratch + pruned-unembed reserve + max(512 MiB headroom, ring + 256 MiB).
3. **Trims the expert cache** if free VRAM (plus the current scratch) is short, by at most a quarter of the slots
   (57 → 43 at worst). If that is not enough, the existing clamp picks a smaller chunk as before, so a huge context
   cannot strip the cache for prefill.
   - It uses the existing elastic `Weights::set_moe_cache_slots()`, the same path kv-grow uses, in a loop until the
     need fits or the floor is reached. The loop is needed because the VMM heaps free memory in granules.
   - It then lowers `moe_cache_max_slots`, so kv-shrink's regrow cannot take the prefill reserve back.
   - It logs `qwen4: moe-cache A -> B slots per layer for a N-token prefill chunk (scratch X MiB) and a Y MiB expert
     ring`.
   - The existing clamp then finds the largest chunk that fits, which is at least the planned one.

Why at finalize and not in `moe_host::plan`: the planner runs inside `load_weights`, before KV, the drafter and any
`measure_prefill` exist, so it could only guess. The cache is elastic (VMM), so trimming slots at finalize frees real
VRAM and the result is exact. The residency plan itself is unchanged, and `--moe-host-mb` still overrides everything.

## Expected effect
From seppia-prefill's measurements on the combined build:
- `--cpu-experts 1-5`, no drafter: 57 → 53 slots, chunk 2,048 → 4,096, ring 120 → ~280 MiB. That is the 53-slot
  point: decode 88.9/95.4 (−2.5%), prefill 16K 2,637 → ~4,790, agent 26.9 → ~23.6 s.
- DFlash2, `--cpu-experts 1-7 --cpu-expert-fills 3`: about 48 → 47 slots, chunk 3,072 → 4,096.
- **No `--cpu-experts`: no change.** All 36 cached layers sit at the 64-slot floor, which the remap path needs for
  8-token windows. Trimming there would mean making whole cached layers zero-copy, about 130 MB each. In
  seppia-prefill's own runs, decode then falls steeply: 30 cached layers gave 49.6 tok/s against about 66 at 36.
  Recommendation: that trade should stay explicit (`--moe-host-mb` or `--vram-budget`). With the CPU path the slots
  can go below 64, so the trade is cheap.

## Chunk 4,096 or 8,192
Scratch grows about 100 MiB per 1,024 tokens: 2,048 → 219 MiB, 3,072 → 378, 4,096 → 424, 6,144 → 636, so 8,192 is
about 850 MiB. One slot per layer is about 84 MB over 40 layers. So:
- 4,096 costs about 4 slots against 2,048, i.e. −2.5% decode for +80% prefill.
- 8,192 would cost about 5 more slots (another −3% decode). Prefill is already near its compute limit: 6,144 gave
  only +7% over 4,096 (5,121 vs 4,790).

4,096 is the knee, and `--prefill-chunk 8192` now plans for 8,192 when someone wants it.

## Trim only the layers with the lowest hit rate?
Simulated from the 24K-token prose routing trace (`tools/layer_slots.py traces/route-trunk5.srtr 57 4`), LRU hit
rate:

| layout | hit rate |
|---|---|
| 57 slots in every layer | 82.25% |
| uniform 53 | 80.77% (−1.48 points) |
| non-uniform, same total (greedy on the marginal loss per layer) | 81.17% (−1.08 points) |

Non-uniform trimming cuts the extra misses by about 27%, roughly 0.7% of decode. The layers that lose least are the
ones with high hit rates (19, 20, 24, 25, 27, 28 drop to 45-46 slots).

It would need per-layer live slots (`set_moe_cache_slots` is global, and kv-grow assumes one count) and per-layer
miss counts at runtime. Worth doing later, together with slot lending (shrink the cache only while a long prefill
runs, then refill), which removes the trade entirely. Not in this commit.

## To measure (seppia-prefill)
- decode, prefill 16K/32K, agent;
- no drafter, `--cpu-experts 1-5`, with no `--moe-host-mb`, expecting the 53-slot point automatically;
- DFlash2, `--cpu-experts 1-7 --cpu-expert-fills 3`;
- one control run without `--cpu-experts`, expecting unchanged 36 × 64 slots;
- check that the trim log line appears.
