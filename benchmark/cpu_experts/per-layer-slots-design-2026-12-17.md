# Per-layer expert slot counts: design note (offline, 2026-12-17)

**Gain (cachesim, cross-validated across traces):**
- −2 to −3% misses at today's total, worth ~1.5–2 uniform slots per layer. About +1–1.5% tok/s.
- The greedy allocation is nested (budget B+1 ⊇ budget B). One ordered list of per-layer increments therefore gives the allocation for any total: grow by taking the next increments, shrink by dropping the last.

## Why it is not a table change today

- The cache planes are VMM heaps in **slot-major** order. `Weights::map_planes` grows each plane by `target_slots × stride_bytes`, where one slot holds that plane's data for all 40 layers.
- So one more slot means one more slot in every layer.
- Lending and kv-grow resize with one uniform `moe_cache_live_slots` (`set_moe_cache_slots`).

## Design

1. **Layout: layer-major, one VMM heap per layer.**
   - A slot holds the expert's gate, up and down planes together (2.01 MiB, about one 2 MiB granule).
   - Each layer's `Table.planes[p]` points at its own heap, with stride = one layer's slot.
   - The MoE kernels already take a per-layer table and plane stride, so they are unchanged. To verify: the expert descriptors' slot stride in `lw.moe.experts`.
   - Granule waste: < 2 MiB per layer, ~40 MiB in total (0.5 slot).
2. **Allocation:**
   - `live[l]` comes from the nested increment list, calibrated once per model from a routing trace (or shipped as a sidecar).
   - `set_moe_cache_slots(total)` maps or unmaps exactly the granules that differ between `alloc(old)` and `alloc(new)`.
3. **Lending and kv-grow:** keep their byte budgets and convert to a total slot count. Today's shared-chunk aliasing (scratch tail and ring over the cache's top chunks) has to move to whole per-layer heaps, giving the top increments of the list.
4. **Graphs:** live counts change only on resize, as today, so the existing re-capture on a slot change still applies.

## Cost and recommendation

- **Cost:** a cache-layout rewrite. It touches cache allocation, lending, kv-grow, the regrow re-map (where the crash was fixed today) and every consumer of the plane strides. That is a multi-day change with crash risk.
- **Benefit:** about +1–1.5% tok/s.
- **Recommendation:** do it only together with lower-bit resident experts, which need a layout change anyway (different slot sizes per format). On its own, defer: the per-token decay (−0.4 to −6% misses for one line) and the VRAM moves (~6 slots) give more for less risk.
