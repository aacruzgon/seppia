# cpu_experts tools: notes moved out of source headers

The source files carry no prose comments (style_scan --strict); their usage notes live here.

## cachesim (lever2/cachesim.cpp)

```text
Expert-cache replacement simulator for lever 2 (hit rate). One cache per MoE layer, replaying routing traces.
Engine policy (src/kernels/moe/handoff.cu publish_kernel): decayed LFU key += uses, decay per call of the layer;
victims = lowest key among slots not used in this call; pulls <= min(fills, missed experts - 1) ("keep-1"),
candidates ordered by token count then key; a pull always admits. No next-layer prefetch is modelled (all
policies compared without it).
OPT: Belady with bypass under the same pull cap: admit a missed expert only if its next use is sooner than the
farthest next use among evictable residents, evict that one. "OPT-free" lifts the pull cap (residency ceiling).

usage: cachesim TRACE.srtr POLICY SLOTS [fills=3] [decay=0.98] [maxw=8] [layer_slots_file]
  POLICY: lfu | lru | lfu-admit (pull only if hotter than the victim) | opt | opt-free
  trace: v1 (header {magic, layers, top_k, tokens} + tokens x layers x top_k u8; one call per token) or
         v2 (same, then u32 ncalls + u32 width per call, then the round log). Calls wider than maxw are skipped
         (prefill chunks and wide verifies do not use the decode cache path).
output: one line: calls, misses/call, misses/token, distinct/call, fills/call, cpu/call, hit rate (per routed
        expert-call, i.e. 1 - misses/distinct), per-layer misses (with -v).
```

## membench (membench.cpp)

```text
Streaming-read bandwidth on Zen 3: N threads pinned to the given cores, each reads its own buffer
(default 256 MiB, far beyond L3) with 32-byte AVX2 loads, in one of several variants:
  plain        : _mm256_load_si256, 4 independent accumulators
  pf<D>        : plain + _mm_prefetch(T0) D bytes ahead, once per 64-byte line
  pfnta<D>     : plain + _mm_prefetch(NTA) D bytes ahead
  nt           : _mm256_stream_load_si256 (MOVNTDQA) on write-back memory
  chunk<KB>    : plain, but each pass reads KB-sized chunks at random chunk offsets (expert-sized jobs, cold)
Prints per-thread and total GB/s over a fixed wall time. usage: membench VARIANT SECONDS CORE[,CORE...] [MiB]
```

## pcie_load (pcie_load.cu)

```text
PCIe host-read load generator, to measure DRAM contention against CPU expert reads.
  memcpy : cudaMemcpyAsync H2D from pinned host memory, CHUNK_MB per copy
  smcopy : a kernel reads mapped pinned host memory (zero-copy, like the server's fill_kernel) and writes VRAM
RATE_GBPS > 0 paces the copies (sleep between chunks) to an average rate; 0 = flat out.
Prints achieved GB/s. usage: pcie_load MODE SECONDS RATE_GBPS [CHUNK_MB] [HOST_MB]
```
