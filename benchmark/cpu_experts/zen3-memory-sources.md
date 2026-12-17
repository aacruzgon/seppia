# Zen 3 (Ryzen 7 5800X) memory-system sources and pre-measurement bounds

Target: R7 5800X (Family 19h, Vermeer, 1 CCD / 1 CCX, 8C/16T, 32 MB L3), DDR4-3200 2x32 GB
dual-rank (1 DIMM per channel, so 2 ranks per channel), FCLK = UCLK = MEMCLK = 1600 MHz, JEDEC CL22.
Our own measurements: 40.5 GB/s STREAM-like read at 5 threads, ~85 ns idle latency.
Concurrent agent: RTX 3070 on PCIe 4.0 x16, reading pinned host memory (DMA and SM zero-copy).

Tags used on every number:
- **[V]** vendor-stated (AMD, Micron)
- **[M]** third-party measured
- **[I]** my inference or arithmetic. Not a measurement.

Fetch failures (I did not guess their content):
- AnandTech Zen 3 deep dive (`anandtech.com/show/16214/...`): the site now 301-redirects to its forums, the `at-web1` mirror timed out, and web.archive.org is blocked for this client.
- WikiChip (`en.wikichip.org`, `fuse.wikichip.org`): connection refused.
- John McCalpin's single-core bandwidth posts (`sites.utexas.edu/jdm4372/...`): HTTP 404.
- AMD EPYC 7003 microarchitecture white paper (amd.com): the server returned HTML instead of the PDF.
- Guru3D, TechSpot and OpenBenchmarking pages: HTTP 403.
- KitGuru and hwcooling: the AIDA64 numbers are only in chart images.
- AMD64 APM Vol. 4 (MOVNTDQA entry): not fetched.

---

## 1. AMD Software Optimization Guide, Family 19h (pub. 56665)

Source: *Software Optimization Guide for AMD EPYC(TM) 7003 Processors*, pub. 56665 Rev. 3.00, Nov 2020.
Its introduction says it covers AMD Family 19h. I read it from a third-party mirror; I found no
amd.com copy.
URL: https://kib.kiev.ua/x86docs/AMD/Optimization/56665_3.00_Software%20Optimization%20Guide%20for%20AMD%20EPYC%E2%84%A2%207003%20Processors.pdf
Page numbers below are the printed page numbers.

### Caches (§2.6, pp. 24-26)
- **L1D [V]** (§2.6.2, p. 24): 32 KB, 8-way, write-back. Up to 3 memory ops per cycle, at most two of them 128/256-bit loads. 4-5 cycle integer and 7-8 cycle FP load-to-use. "There is a hardware prefetcher that brings data into the L1 data cache."
- **L2 [V]** (§2.6.3, p. 26): 512 KB per core, 8-way, inclusive of L1, latency ≥ 12 cycles. "The L2 to L1 data path is 32 bytes wide."
- **L3 [V]** (§2.6.4, p. 26):
  - Up to 32 MB, 16-way, shared by the 8 cores of the CCX, average latency 46 cycles.
  - "a write-back cache populated by L2 victims". On a load hit, the line is invalidated from L3 if only one core read it.
  - "The L3 maintains shadow tags for each L2 cache in the complex."
- **PREFETCHNTA [V]** (§2.6.4, p. 26): "reduces cache pollution for data that will only be used once. It is not suitable for cache blocking of small data sets. Lines filled into the L2 cache with PREFETCHNTA are marked for quicker eviction from the L2, and when evicted from the L2 are not inserted into the L3."
  - This is the only software-prefetch behaviour the guide documents. It says nothing specific about PREFETCHT0, T1 or T2.

### TLB (§2.7, p. 27)
- **[V]** L1 DTLB: 64 entries, fully associative (4K/2M/1G). L2 DTLB: 2048 entries, 16-way (4K/2M). Six hardware page-table walkers.
- **[I]** With 4 KB pages, the L2 DTLB covers 8 MB. A ~2 MB expert is 512 pages, and every expert is cold in the TLB. Using 2 MB pages removes the walks.

### Load-store unit and miss buffers (§2.12, p. 46)
- **[V]** "The LS unit can track up to 24 outstanding in-flight cache misses in the Miss Address Buffer (MAB)."
- **[V]** The LS unit holds up to 72 out-of-order loads and has a 64-entry store queue.
- **L2→L3 and L3→memory limits [V]:** the guide does not give them. They come from AMD's Hot Chips 33 deck (§2 below):
  - 64 outstanding misses L2→L3 per core
  - 192 outstanding misses L3→memory per CCX

### Hardware prefetchers (§2.12.1, pp. 48-49) [V]
"the L1 data prefetchers fetch lines into both the L1 data cache and the L2 cache, while the L2 data prefetchers fetch lines into the L2 cache."

| Prefetcher | What the guide says |
| :--- | :--- |
| L1 Stream | "Uses history of memory access patterns to fetch additional sequential lines in ascending or descending order." |
| L1 Stride | "Uses memory access history of individual instructions to fetch additional lines when each access is a constant distance from the previous." |
| L1 Region | "...fetch additional lines when the data access for a given instruction tends to be followed by a consistent pattern of other accesses within a localized region." |
| L2 Stream | "...fetch additional sequential lines in ascending or descending order." |
| L2 Up/Down | "...determine whether to fetch the next or previous line for all memory accesses." |

- The guide gives no prefetch distance or degree, no statement about crossing 4 KB pages, and no queue sizes.
- It says "some server variants" have an MSR to disable individual prefetchers. It does not say whether Ryzen desktop parts do.
- **[I]** For a pure sequential read, the L1 stream, L2 stream and L2 up/down prefetchers should all engage. The L2 prefetchers are the ones that can use the 64-entry L2 miss queue beyond the 24 L1 MABs, which is why the effective per-core concurrency can exceed 24 lines.

### Non-temporal operations
- **Streaming stores [V]** (§2.13.3, pp. 50-51): MOVNTQ, MOVNTI and friends use the write-combining buffers (64-byte, line-aligned). Partially filled buffers "may not be closed for significant periods of time".
- **Non-temporal loads (MOVNTDQA):** the guide does not mention MOVNTDQA. I grepped the whole text.
  - The x86 instruction reference (Intel SDM mirror, https://www.felixcloutier.com/x86/movntdqa) says an implementation may use the hint on WB memory "to reduce cache evictions", or "may choose to ignore the hint and process the instruction as a normal MOVDQA for any memory type".
  - **[I]** There is no AMD statement that MOVNTDQA changes anything on WB memory on Zen 3. Treat it as a normal load, and use PREFETCHNTA if the goal is to avoid L3 pollution. I did not fetch AMD's own APM text for MOVNTDQA.

---

## 2. CCD-IOD link, single-CCD bandwidth, per-core bandwidth

### AMD Hot Chips 33 (2021), "AMD Next Generation Zen 3 Core" (Mark Evers), slide 20 "Zen 3 Cache Hierarchy (8-core CCD)" [V]
URL: https://www.hc33.hotchips.org/assets/program/conference/day1/HC2021.C1.2%20AMD%20Mark%20Evers.pdf
The slide text is outlined, so I rendered the page and read it.
- "64 outstanding misses supported from L2 to L3 per core"
- "192 outstanding misses supported from L3 to memory"
- "L3 is filled from L2 victims (i.e., mostly exclusive)"
- "L2 tags duplicated in L3 for probe filtering and fast cache transfer"
- Diagram: L1D↔L2 32B/cycle, L1I↔L2 32B/cycle, L2↔L3 32B/cycle per core, 3 loads per cycle (max 2 for 256b).

### CCD-to-IOD link width
- **[M, documented by Chips and Cheese]** "Like Zen 2 and Zen 3, each Zen 4 core complex has a 32B/cycle read link from fabric, and a 16B/cycle write link."
  - Chips and Cheese, *AMD's Zen 4, Part 3: System Level Stuff, and iGPU*, section "Not So Infinite Fabric?": https://chipsandcheese.com/p/amds-zen-4-part-3-system-level-stuff-and-igpu
  - The same article: "On Zen 2 and Zen 3, the Infinity Fabric interconnect can generally be run at DDR clock... At matched clocks, a single 32 byte per cycle, or 256-bit link offered the same theoretical bandwidth as a 16 byte per cycle, or 128-bit DDR setup."
- **[M]** Chips and Cheese, *Pushing AMD's Infinity Fabric to its Limits* (Nov 2024): https://chipsandcheese.com/p/pushing-amds-infinity-fabric-to-its
  - Attributes the 32 B/cycle read and 16 B/cycle write IFOP widths to an AMD ISSCC 2020 figure.
- **[I]** At FCLK 1600: read 32 × 1.6 GHz = **51.2 GB/s**, write 16 × 1.6 GHz = **25.6 GB/s**.
  - DDR4-3200 dual channel: 2 × 8 B × 3.2 GT/s = **51.2 GB/s**.
  - So the CCD read link and DRAM peak are identical in 1:1 mode. The write link is half of that.
- **[M]** Chips and Cheese, *Deep Diving Zen 3 V-Cache* (2022), section "Bandwidth": "Infinity Fabric being limited to roughly dual channel DDR4-3200 in terms of bandwidth" (Milan context). https://chipsandcheese.com/p/deep-diving-zen-3-v-cache

### Measured multi-thread DRAM read bandwidth (Zen 3, DDR4)
- **[M]** 5950X (2 CCDs), DDR4-3600: "just above 50 GB/s of read bandwidth ... or just above 88% of theoretical DRAM bandwidth".
  - Chips and Cheese, *AMD's Zen 4, Part 2: Memory Subsystem and Conclusion*, DRAM bandwidth section: https://chipsandcheese.com/p/amds-zen-4-part-2-memory-subsystem-and-conclusion
- **[M, forum, anecdotal]** 5600X (single CCD, same IOD path as the 5800X), AIDA64. Posted by user "Avalon" in AnandTech Forums *AMD Ryzen 5000 Builders Thread*, post #271, 10 Nov 2020: https://forums.anandtech.com/threads/amd-ryzen-5000-builders-thread.2585909/post-40348537 . FCLK is not stated; 1:1 is the default at these speeds.

  | Config | Read | Write | Copy | Latency |
  | :--- | :--- | :--- | :--- | :--- |
  | DDR4-2666 CL14 | 38,994 MB/s | 21,281 MB/s | 37,859 MB/s | 74.7 ns |
  | DDR4-3600 CL16 | 51,182 MB/s | 28,734 MB/s | 49,665 MB/s | 64.2 ns |

  - **[I]** The writes match 16 B × FCLK almost exactly: 16 × 1.333 = 21.3 GB/s, and 16 × 1.8 = 28.8 GB/s. That is consistent with the 16 B/cycle single-CCD write link.
  - **[I]** The reads are 91% and 89% of DRAM (and link) peak.
- **[M]** KitGuru 5800X review, section "Memory Tests: Memory Bandwidth and Latency": "the half-speed write performance that is common for the single-CCD Ryzen processors on Zen 2 and Zen 3". The numbers are only in chart images. https://www.kitguru.net/components/cpu/luke-hill/amd-ryzen-7-5800x-cpu-review/8/
- **[M]** Zen 2 3950X with matched FCLK: "Zen 2 achieves about 84.4% of theoretical DRAM bandwidth from a single CCX." From *Pushing AMD's Infinity Fabric to its Limits*, section "Zen 2: Two Clusters Per CCD/IFOP".
- **[I]** Ours: 40.5 / 51.2 = **79%** of peak, with looser JEDEC CL22 timings, versus 84-91% in the tuned-timing data above. Plausible: there is no sign that we are far from the attainable ceiling.

### Single-core bandwidth (Little's law)
- **[M]** Zen 2: "A Zen 2 core can only sustain enough in-flight requests to achieve 24-25 GB/s of DRAM bandwidth. That's well short of Infinity Fabric or DRAM bandwidth limits."
  - Source: *Pushing AMD's Infinity Fabric...*, section "Zen 2". DDR4, FCLK matched, idle latency 71.7 ns.
  - **[I]** Implied effective concurrency: 24.5 GB/s × 71.7 ns / 64 B ≈ 27 lines.
- **[M]** Zen 4 desktop: "The amount of DRAM bandwidth achievable with a single core increases to over 57 GB/s". Source: *Zen 4 Part 2*, conclusion. Zen 4 is a different core; this is an upper reference only.
- **[M]** Zen 3 single-core DRAM read bandwidth: I did not find a fetchable measurement. AnandTech had one, but it is unreachable.
- **[M]** Zen 3 single-core L3 bandwidth: "24 bytes per cycle on Zen 3" (*Zen 4 Part 2*, "Bandwidth, Single Core"). This is not binding for DRAM streaming.

### How many cores saturate it
- **[M]** Chips and Cheese, Zen 4 (single CCD): "Just a couple bandwidth test threads are enough to push the CCD's memory subsystem to its limits." (*Pushing...*, Zen 4 section)
- **[I]** For Zen 3 at FCLK 1600 / DDR4-3200, with ~20-30 GB/s per core: **2-3 streaming cores** should reach the ~41-45 GB/s ceiling.
  - Our own 40.5 GB/s at 5 threads is consistent with that.
  - Beyond ~3 cores, extra cores only add queueing, which raises latency.

---

## 3. Zen 3 latency, L3 behaviour, and the I/O (PCIe) path

- **[V]** The L3 is a victim cache of L2 (guide §2.6.4; HC33 slide 20). It holds L2 shadow tags "for probe filtering".
- **[M]** Chips and Cheese: AMD "does not prefetch into L3" because L3 is filled only with L2 victims. (*Zen 4 Part 2*, describing AMD's design in general)
- **[I]** Consequence for streaming weights: every weight line that leaves L2 is written into L3 as a victim. This costs no DRAM bandwidth, because the victims are clean, but it evicts useful L3 data such as activations, KV and other experts' reuse. PREFETCHNTA avoids that insertion [V, §2.6.4].
- **Loaded latency [M]** (*Pushing AMD's Infinity Fabric...*):
  - Zen 2: "Latency starts at 71.7 ns, and increases to 142.77 ns when three bandwidth hungry threads share the same CCX". With both CCXes of a CCD loaded, 285 ns.
  - Zen 4: "Latency shoots past 400 ns when fighting with five bandwidth threads."
  - Zen 3 numbers were not given there.
  - **[I]** Expect our 85 ns idle latency to grow to roughly 130-250 ns when 5-7 cores stream. That lowers per-core bandwidth (Little's law) even though aggregate bandwidth stays flat.
- **Where PCIe DMA enters [M/I]:**
  - Chips and Cheese: "CCDs connect to a separate IO die, which talks to system memory and slower components like PCIe, SATA, and USB." (*Pushing...*, intro)
  - Zen 1 Zeppelin ISSCC 2018 summary on WikiChip, seen only as a search snippet because the site refused connections: the I/O hub reaches the data fabric through an "I/O Master/Slave (IOMS)" interface, and the "IOMS and the CCMs are the only interfaces that are capable of making DRAM requests".
  - **[I]** On Vermeer the GPU's PCIe reads enter the IOD's I/O hub, go across the IOD data fabric to the UMCs, and **do not use the CCD's 32B/cycle IFOP read link**. Shared resources: the two DRAM channels and their command buses, the UMC queues, and the IOD fabric. Not shared: the CCD link.
  - **[I]** Coherence probes for DMA reads may still reach the CCD as small request packets, filtered by the L3's L2 shadow tags (HC33). AMD does not document their cost on desktop.
- **[V-ish, Intel system]** "Each data transfer between the CPU and a PCIe device requires a corresponding memory read or write operation."
  - Aurora (Xeon Max) study, arXiv 2504.03632, §III-B "CPU-GPU PCIe Bandwidth": https://arxiv.org/pdf/2504.03632
  - It also finds that once PCIe demand approaches achievable DDR bandwidth, "PCIe transfers are unable to fully utilize the memory bandwidths reported by the STREAM benchmark".
  - Different platform. It is cited only for the mechanism: DMA bytes come out of the same DRAM bandwidth budget.

---

## 4. DRAM organisation: ranks, refresh, pages, mixed streams

- **[V] Micron 16Gb DDR4 datasheet** (Rev. H 8/2021): https://mm.digikey.com/Volume0/opasdata/d220001/medias/docus/8827/16gb-ddr4-sdram.pdf
  - Table 52 "tREFI and tRFC Parameters" (p. 146): tREFI = 7.8 µs (≤85 °C; halved at 85-95 °C), **tRFC1 = 350 ns for 16Gb** in Micron's table.
    - Other vendors' 16Gb dies, and the JEDEC worst case, can be larger. Read the actual tRFC from ZenTimings; with BIOS auto it is often 560 clocks, which is 350 ns at 3200.
  - Table 2: x8 parts have 4 bank groups × 4 banks and a 1 KB page per bank.
  - DDR4-3200 CL22 is speed grade -062E (feature list).
  - **[I]** Our 32 GB dual-rank DIMMs are almost certainly 16 × (16Gb x8). Per rank: 16 banks, and an 8 KB row across the 8 chips.
  - **[I]** Per channel: 2 ranks × 16 = 32 banks. Across both channels: 64 banks.
- **[I] Refresh cost:** tRFC/tREFI = 350/7812 = **4.5%** of each rank's time (7.0% if tRFC is 550 ns).
  - With 2 ranks per channel and staggered refresh, the controller can serve the other rank, so the channel-level loss is between ~0 and 4.5%.
  - It is already included in any measured STREAM number, including our 40.5 GB/s.
- **[M] Dual vs single rank on Zen 3:**
  - Tom's Hardware, *Ryzen 5000 RAM Guide*, section "Single-Rank vs. Dual-Rank" (5900X, FCLK kept 1:1): "dual-rank memory offered up to 7% more performance than single-rank memory in our application tests", and "Four memory ranks are definitely the way to go for Ryzen 5000". https://www.tomshardware.com/features/ryzen-5000-ram-guide
  - The same article: "FCLK ... with ... UCLK and ... MEMCLK in a 1:1:1 ratio... breaking that synchronicity results in a heavy latency penalty".
  - No AIDA64 single- vs dual-rank bandwidth numbers for Zen 3 were in fetchable text.
- **Page policy and address mapping:** AMD does not publish the desktop UMC page policy or channel/bank interleave granularity in any source I could fetch. **[I]** Effects on mixed streams:
  - Each concurrent sequential stream (7 CPU streams plus 1 DMA stream) opens rows in different banks.
  - With 64 banks and only ~8-16 open-row streams, row-buffer locality should remain decent.
  - The loss shows up mostly as tRRD/tFAW-limited activates and row misses when streams collide in a bank.
  - Expect a few % to ~10% lower efficiency than a single-stream benchmark. This is an educated guess; measure it.
- **Read/write turnaround [I]:**
  - GPU H2D and zero-copy reads are DRAM *reads*, so they cause no bus turnaround with CPU reads.
  - D2H writes (or CPU stores) mixed in add write-to-read turnaround penalties (tWTR, tRTW), so η falls more than the bytes alone suggest.
- **[M] CPU bandwidth loss under concurrent GPU H2D on AMD desktop:**
  - **I found no published measurement.**
  - The closest are the Intel Xeon Max Aurora paper above and NVIDIA forum anecdotes. A dual-socket server poster reported ~0.1x transfer rates "when stressing the CPU": https://forums.developer.nvidia.com/t/slow-memcpy-performance-in-dual-cpu-10-gpu-system/239847
  - Both are different platforms and not quantitative for us. This has to be measured: STREAM-like read on 1/3/5/7 cores × `bandwidthTest --memory=pinned --htod` or our own fill kernel.
- **[V/M] PCIe 4.0 x16:** 16 GT/s with 128b/130b encoding, ≈31.5 GB/s per direction before protocol overhead.
  - Tom's Hardware PCIe 4.0 table: https://www.tomshardware.com/news/pcie-4.0-power-speed-express%2C32525.html
  - Rambus: https://www.rambus.com/?p=60943
  - **[I]** Real H2D from pinned memory is typically ~24-26 GB/s, so the GPU alone can ask for about half of DRAM peak.

---

## 5. Bounds (all [I], derived from the numbers above)

Constants:
- 64 B line
- Idle latency L0 = 85 ns (ours)
- Expert size S = 2.0-2.3 MB
- DRAM peak 51.2 GB/s
- CCD read link 51.2 GB/s
- Attainable CPU read ceiling C_eff ≈ 0.79-0.89 × 51.2 = **40.5-45.5 GB/s**. The low end is our measurement; the high end is the third-party tuned-timing efficiency.

### Per-core read bound: BW_core = N_inflight × 64 B / L

| Inflight lines | L = 85 ns | 100 ns | 120 ns | 150 ns | 250 ns |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 24 (L1 MAB only, demand misses) | 18.1 | 15.4 | 12.8 | 10.2 | 6.1 |
| ~28 (implied by measured Zen 2 core) | 21.1 | 17.9 | 14.9 | 11.9 | 7.2 |
| 64 (L2→L3 limit, prefetch-filled) | 48.2 | 41.0 | 34.1 | 27.3 | 16.4 |

All values are GB/s.

- Hard ceiling per core: 64 × 64 / 85 = **48 GB/s at idle latency**. The core would never reach it, because the L2 prefetcher does not keep all 64 slots full.
- **Expected single Zen 3 core: ~20-30 GB/s.** Anchors: the Zen 2 core measured 24-25 GB/s with the same DDR4/IF setup, and Zen 3 doubled the per-CCX L3→memory miss count to 192. Measure it; this is the most uncertain number here.

### CCD and DRAM bounds
- CCD read link: **51.2 GB/s**. CCD write link: 25.6 GB/s.
- L3→memory: 192 misses × 64 B / L. That is 145 GB/s at 85 ns, and only becomes binding at L ≥ 240 ns (192 × 64 / 51.2 GB/s = 240 ns).
- DRAM: **51.2 GB/s peak, ~40.5-45.5 GB/s attainable** for CPU reads.
- With link and DRAM equal at 51.2 GB/s, the DRAM side (efficiency η) is what binds in practice.

### Time to stream one expert (memory-only; ignores compute and sync)

| Case | BW used | 2.0 MB | 2.3 MB |
| :--- | :--- | :--- | :--- |
| 1 core, demand-only (24 MAB) | 18 GB/s | 110 µs | 127 µs |
| 1 core, expected | 25 GB/s | 80 µs | 92 µs |
| 1 core, optimistic | 34 GB/s | 59 µs | 68 µs |
| 7 cores, measured ceiling | 40.5 GB/s | 49 µs | 57 µs |
| 7 cores, tuned-timing ceiling | 45 GB/s | 44 µs | 51 µs |
| Absolute floor | 51.2 GB/s | 39 µs | 45 µs |

- With 7 cores, one expert split 7 ways is only ~290-330 KB per core. Prefetcher ramp-up (a few hundred ns) and barrier cost become a visible fraction of ~50 µs.
- Running 7 experts at once (one per core) amortizes that. The throughput floor stays ≈ S / C_eff per expert.
- 7 cores gain only ~1.6-2× over 1 core, because 2-3 cores already saturate the link and DRAM.

### Interference model with the GPU reading X GB/s

Model, zero-sum on DRAM:
- Both agents draw from one DRAM budget C_eff. The CCD link is not shared (§3 inference), so it is not a second bottleneck.
- Aggregate CPU bandwidth: BW_cpu(X) ≈ min(BW_cpu_alone, C_eff − X).
- A concurrency-limited single core is affected mainly through latency: BW_core ≈ N_eff × 64 / L_loaded(total utilization). L grows sharply as total utilization nears C_eff.
- Assumptions: DMA reads have the same DRAM efficiency as CPU reads, and arbitration is proportional. The UMC's arbitration priority for I/O versus CPU is undocumented.

| X (PCIe reads) | 7-core CPU BW (C_eff 40.5…45.5) | 2.0 MB expert at 7 cores | Loss vs alone |
| :--- | :--- | :--- | :--- |
| 0 | 40.5 | 49 µs | — |
| 5 GB/s | 35.5…40.5 | 49-56 µs | 0-12% |
| 10 GB/s | 30.5…35.5 | 56-66 µs | 12-25% |
| 15 GB/s | 25.5…30.5 | 66-78 µs | 25-37% |
| 20 GB/s | 20.5…25.5 | 78-98 µs | 37-49% |
| 25 GB/s (≈PCIe 4 x16 max) | 15.5…20.5 | 98-129 µs | 49-62% |

- For 1 core, while X + BW_core stays below ~70% of C_eff (X ≲ 5-8 GB/s alongside one ~25 GB/s core), expect only a modest latency increase and a <10-15% slowdown.
- Above that, latency-driven loss grows faster than the zero-sum share.
- Bursty fills (several GB/s for short windows) hurt only in the windows they overlap. Average the loss by duty cycle.
- Extra penalties not in the table:
  - D2H writes or CPU stores mixed in cause read/write turnaround.
  - More concurrent row streams cause bank conflicts: a few % (guess).
  - Refresh is already inside the measured C_eff.

### What to measure first to collapse the uncertainty
1. 1-core read bandwidth with the real kernel's access pattern, with and without PREFETCHNTA, on 4K and 2M pages.
2. Aggregate read bandwidth at 1/2/3/5/7 cores, to find where it saturates.
3. Item 2 again while the GPU does a pinned H2D loop at fixed X (5/10/20 GB/s), with a loaded-latency probe thread. This tests the zero-sum model and the latency inflation directly.
