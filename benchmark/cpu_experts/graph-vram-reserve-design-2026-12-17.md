# CUDA graph VRAM headroom: design (2026-12-17, not implemented)

## What fails

On the 8 GB card with CPU experts, long generations (2,400+ tokens) lose CUDA graphs part-way:
`spec_graph=OFF(split_instantiate)` on 5e97ee6 and 1bac66a (3 of 12 long MATH-500 requests), and on an older build
`decode_graph=OFF(cudaErrorMemoryAllocation)` / `spec_graph=OFF(cudaErrorMemoryAllocation)` on 6 of 60 requests.
`vram=` sits at 7.67 of 7.68 GiB when it happens. The rounds after the failure run without that graph.
`split_instantiate` now carries the CUDA error name (`split_instantiate:<cudaError>`), so the next occurrence confirms
the cause.

## Why the existing headroom does not cover it

Every VRAM consumer that resizes at run time keeps `k_kv_grow_headroom_bytes` (256 MiB) free when it decides:
kv-grow (`set_kv_mapped_tokens`), slot regrowth (`regrow_target_slots`), the lending re-map top-up and the lending decode
layout. Graph execs are not one of those consumers. They are instantiated afterwards, on demand, one per new key, and
the caches hold up to 64 (`graphs_`) + 32 split pairs + 32 wide + 32 wide split pairs + 16 wide commit execs. Nothing
bounds their device memory, so (the likely cause, to be confirmed by the measurement below) as keys accumulate over a long generation they eat the 256 MiB, and the next
instantiation fails. Regrowth after a kv-shrink then hands the freed memory back to cache slots, so the headroom
never returns to graphs.

## Options

A. **Reclaim on demand (recommended).** One helper, `reclaim_graph_vram(bytes)`, used by every instantiation path
   (`capture_or_replay`, `capture_split`, wide and wide-split capture):
   1. on `cudaErrorMemoryAllocation` from `cudaGraphInstantiate`, evict least-recently-used execs from all graph caches
      (not the one being built) until `cudaMemGetInfo` shows the measured per-exec size free, then retry once;
   2. if the retry still fails, drop one cache slot (`set_moe_cache_slots(live - 1)`, which frees 80 MiB and already
      clears the graphs) and retry once more;
   3. record the outcome with `perf::state().note("graph_vram_reclaim", ...)` so it is visible, never silent.
   Cost: nothing until a session runs out; then a re-capture of evicted keys (milliseconds) and at most one slot for
   the rest of the server's life (slot regrowth gives it back when VRAM frees up).

B. **Static reserve.** Add `k_graph_reserve_bytes` to the headroom used by all the consumers above, sized to the graph
   working set. Cost per 80 MiB (one slot per layer: 40 × 2.01 MiB) is about 1.6% more misses and 0.5-0.6% tok/s
   (hit-rate-2026-12-17.md). A 128 MiB reserve is 2 slots (48 -> 46 prefill, 53 -> 51 decode): about 1-1.2% tok/s on
   every request, to protect the few long ones.

C. **Bound the caches.** Lower `MaxEntries` (64/32/16) so the working set fits the 256 MiB that is already reserved.
   No slot cost, but fewer cached keys means more re-captures on workloads that cycle through many widths.

## Before choosing

Measure, with `SEPPIA_VRAM_TRACE=1` and the error-name build, on a long-generation run (6 level-5 MATH-500 problems, thinking on, 8192-token cap):
`cudaMemGetInfo` before and after each instantiation (bytes per exec, by cache), the number of live execs when the
failure happens, and the error name. If per-exec memory times the live count is the 250 MiB that disappears, A fixes it
at no steady-state cost; B is the fallback if eviction thrashes (the same keys re-captured every few rounds).
