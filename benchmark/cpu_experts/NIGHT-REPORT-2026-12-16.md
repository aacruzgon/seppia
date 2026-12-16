# Seppia CPU expert path: first GPU night (2026-12-15 22:48 → 2026-12-16 02:42)

Box: RTX 3070 8 GB, Ryzen 7 5800X, 62 GB RAM. Model: Qwen4-35B-A3B UD-Q4_K_XL with the 5-bit trunk (`UD-Q4_K_XL-trunk5`).
Branch `agent/seppia-cpu`, build `build/sm86`. CI was paused for the whole night (0 runners in every run) and Strata was
off. `seppia-cpu` held the GPU lock throughout.

**Method:**
- Every bench runs `bench.py --tests decode,prefill,agent --prefill-sizes 16k --repeats 2` through `seppia serve` on
  port 8091 (`tools/night.sh`).
- Logs are in `night/` (per run, `<label>.serve.log` and `<label>.bench.txt`; the queues are `queue1..7.log`). Results
  are also appended to `~/models/qwen4-bench/results.jsonl` with labels `seppiacpu-<label>`.
- The tables come from `tools/summarize_night.py` (output in `night/SUMMARY.txt`).
- Rounds alternate configurations: `rN-` is the CPU-only/fills build 8db8e6c, `kN-` the keep-1 build 7d397d7, `dN-`
  the final defaults 741fb8a.
- **Contaminated:** `nd-base` (22:57-22:59) overlapped a build by seppia-prefill; it was rerun as `nd-base-r2` and the
  `r1..r3` rounds. The other runs are clean.

## Final state (commit 741fb8a): `--cpu-experts 1-5` (2 PCIe fills per layer by default), 3 rounds each
| | decode code | decode prose | prefill 16K | agent 8 turns |
|---|---|---|---|---|
| **Seppia, no drafter** | **91.7** [91.2-92.0] | **98.0** [97.8-98.4] | 2,022 | 29.0 s |
| Strata, no drafter (`k33-q5k-k1opt-pf25-4..6`, `k40-off-1..6`) | 82.4-88.8 | 90.7-94.5 | ~2,915 | 27.7-30.1 s |
| Seppia before tonight, no drafter (`r1..r3-nd-base`) | 65.9 | 69.9 | 1,223 | 46.4 s |
| **Seppia, DFlash2, `--cpu-experts 1-7 --cpu-expert-fills 3`** | **122.3** [119.1-125.4] | 87.0 [85.3-88.5] | 1,960 | 31.2 s |
| Seppia, DFlash2, `--cpu-experts 1-5` (2 fills) | 118.5 [111.3-122.6] | 82.7 [81.4-83.8] | 1,957 | 30.2 s |
| Strata, DFlash2 (`k41-df2-*`, `k46-df2-conf5-*`) | 113.7-132.5 | 99.1-108.5 | ~2,883 | 26.9-28.2 s |
| Seppia, MTP, `--cpu-experts 1-5` (2 fills) | 94.1 [93.5-94.4] | 97.4 [96.7-98.8] | 1,952 | 30.8 s |
| Seppia before tonight, DFlash2 / MTP | 62.0 / 50.2 | 39.3 / 54.2 | 795 | 67.2 / 65.7 s |

**Versus Strata (same trunk):**
- **No drafter:** decode is ahead, +3-4% (code 91.7 vs 88.3-88.8 in the k33 runs, prose 98.0 vs 93.9-94.5). Agent time
  is at parity (29.0 s vs 28-30 s).
- **Prefill:** 30% behind (2,022 vs ~2,915). This path does not touch prefill; it is seppia-prefill's area.
- **DFlash2:** code is at parity (122 vs 114-132); prose is 15-20% behind (87 vs 99-108). In verify windows the CPU
  still carries 7 jobs per layer.

**Versus Seppia before tonight:** decode is up 39-40%, prefill 65% and agent turns 37% faster.
- The prefill gain comes from placement, not CPU compute. With `--cpu-experts`, every MoE layer gets VRAM slots
  (57 × 40). Before, 36 layers had 64 slots each and 4 layers were zero-copy over PCIe.

## How it got there (no drafter, mean of rounds)
| Step | Build | Decode code / prose | CPU jobs per layer request |
|---|---|---|---|
| Before tonight (all misses over PCIe, 4 layers zero-copy) | — | 65.9 / 69.9 | — |
| CPU serves every miss; ≤1 async promotion per layer per token | 6fed0aa | 84.6 / 94.6 | 2.3 |
| + up to N sync PCIe fills of misses on the main stream (N=1) | 8db8e6c | 87.4 / 93.2 | 2.2 |
| + fills always leave at least one missed expert to the CPU, N=2 | 7d397d7 / 741fb8a | 91.7 / 98.0 | 1.3 |

**Why keep-1 matters:** a PCIe fill (~77 µs per 2 MB expert at 26 GB/s) and a CPU expert (~50-75 µs) take about the
same time. When a layer has a single miss, a fill only moves it from one queue to the other. With two or more misses,
the CPU and PCIe work in parallel. Fills N=1-4 (keep-1, 2 rounds): no drafter 89.7/96.7, **91.7/97.1**, 90.1/96.0,
89.3/95.9; MTP N=2-4: **94.3/99.2**, 92.0/93.7, 92.6/92.5; DFlash2 1-5 N=2-4: 110.9/85.7, **117.8/87.2**, 115.4/85.5.

## Core sweep (the user's question), CI off
**Plain decode** (no fills, one round, `queue1.log`):

| cores | code / prose |
|---|---|
| 1-5 | 87.3 / 92.2 |
| 1-6 | 85.5 / 92.0 |
| 1-7 | 84.8 / 94.3 |
| 1-5 + SMT siblings | 85.9 / 94.3 |

No difference. With 2 fills (keep-1): 1-5 gives 91.7 / 97.1, 1-7 gives 91.8 / 98.4.

**Drafting** (3 rounds each, `r` build):

| cores | MTP + 2 fills: code / prose | DFlash2 + 3 fills: code / prose |
|---|---|---|
| 1-5 | 91.7 / 90.8 | 116.4 / 82.4 |
| 1-6 | 93.4 / 94.4 | 117.1 / 83.5 |
| 1-7 | 94.2 / 92.8 | 119.8 / 85.0 |
| 1-5 + SMT (1-5,9-13) | 92.9 / 93.6 | 119.3 / 86.4 |

Keep-1 build, DFlash2 + 3 fills: 1-5 gives 117.8 / 87.2 (2 rounds), 1-7 gives 118.8 / 87.3 (2 rounds) and
122.3 / 87.0 (3 rounds).

Drafting without fills (one round, `queue2.log`):
- MTP: 1-5 70.4 / 79.6, 1-6 78.6 / 82.2, 1-7 75.2 / 83.1, SMT 75.7 / 87.1.
- DFlash2: 1-5 79.3 / 60.7, 1-6 82.1 / 66.0, 1-7 84.9 / 63.4, SMT 81.1 / 64.4.

**Why:** the CPU side is DRAM-bound.
- The quiet pool microbench (`pool-scaling-02-quiet.log`) gives 48-52 µs per 1.9 MB expert (37-40 GB/s, against a
  40-44 GB/s DRAM ceiling) at 5 threads. 6, 7 or 10 threads do not change it.
- Extra cores help only where the CPU is the bottleneck (drafting verify windows), by +2-4%. That is at the edge of the
  round-to-round range.

**Recommendation:** `--cpu-experts 1-5` for everyday use. It leaves cores 0, 6 and 7 for the host thread, HTTP and the
pinned CI. Use 1-7 for DFlash2 when cores 6-7 are free.

## Quality (24K prose, decode mode, window 4096; same corpus and settings as before)
| config | ppl | vs base | ppl-run speed |
|---|---|---|---|
| base (no CPU path) | 1.970327 | — | 56.9 tok/s |
| `--cpu-experts 1-5`, CPU only (6fed0aa) | 1.973510 | +0.16% | 74.3 |
| CPU + 2 fills, before keep-1 | 1.974677 | +0.22% | 72.7 |
| **default (741fb8a, keep-1, 2 fills)** | **1.971290** | **+0.05%** | **77.3** |

The CPU experts use q8_K activations, with one scale per 256 values, as llama.cpp's CPU path does. The GPU kernels use
finer activation scales, so the fewer experts land on the CPU, the closer ppl stays to the base.

## Where decode time goes (nsys, `night/nsys/*_cuda_gpu_kern_sum.csv`, 256-token request, µs per token)
| | CPU only (6fed0aa) | default (741fb8a) |
|---|---|---|
| decode wall in the traced request | 3.09 s / 256 tok | 2.96 s / 256 tok |
| waiting on CPU experts (`collect_kernel`) | 4,430 | 670 |
| PCIe fills on the main stream (`fill_kernel`) | (async side stream) 2,100 | 2,940 |
| trunk GEMVs (`s8tc_gemv_16r_sk` ×2) | 2,820 | 2,780 |

Decode is now limited by host bandwidth for misses. Each token needs about 2.3 misses per layer × 40 layers × 2 MB,
about 180 MB from host DRAM, served by the CPU (37-40 GB/s) and PCIe (26 GB/s) together. Further gains need a higher
VRAM hit rate (63% here in bench; 79% in the steady-state ppl run) or a faster GPU trunk.

## Tried and dropped
- **Next-layer prefetch.** A side stream routes layer L+1 from layer L's input and copies up to N predicted misses
  ahead. The hit rate rose to 77-80% (decode test only), but decode fell to 70-81 tok/s, against 84-93 at the same
  time. That held with or without the async promotions and with a high-priority fill stream. The copies compete with
  the CPU experts for DRAM, and the main stream waits for them. The patch is kept in `night/prefetch-experiment.patch`;
  it is not committed. Logs: `nd-p*-*.bench.txt`, `night/nsys/nd-c15-p2*`.
- **Sync fills without keep-1** (8db8e6c): 1 fill was noise-level and 2-3 fills were worse for plain decode. Superseded
  by keep-1.

## Fixes found by the first GPU runs
| Commit | Problem | Fix |
|---|---|---|
| 52badbd | `cudaErrorMisalignedAddress` on the first decode. q8_K blocks are 292 bytes, so the 8-byte store of the quants into the mailbox was misaligned | two 4-byte stores |
| 52badbd | The log said "5 cores (3 pinned)": the pin count was read before the workers ran | the pool constructor waits until every worker has pinned |
| 6fed0aa | DFlash2's first request took 82 s, about 40 collect timeouts of 2 s: one decode-path forward ran while the pool was parked and was never woken | idle workers now doze-poll the request word every 500 µs, so a missed arm costs ≤0.5 ms instead of a timeout. The arm also added to `run_wide_layers` is not the fix: the wide verify pass runs with `is_prefill=true` and never uses the CPU path (found on 2026-12-16 while reviewing the merge). The forward that missed the arm is not identified |
| 6fed0aa | The MTP head's MoE layer would have reached the CPU with a bogus layer index | the CPU path runs only for the model's own layers and windows of ≤8 tokens |

After 6fed0aa, no run raised a GPU error flag (timeout or bad status). `test_kernels_cpu_moe` passes, as do
`test_engine_options`, `perf_lint` (0 violations) and `style_scan --strict`.

**Lint gate:** `premerge_gate --mode lint` fails only on `scripts/test_profile_mem.py` C20 ("anonymous minor page fault
storm"). That is environmental: this box runs THP=always, so the 200 MB test touches few pages. It is unrelated to this
branch.

## Commits tonight
52badbd, 6fed0aa, 8db8e6c (`--cpu-expert-fills`), 7d397d7 (keep-1, CLI docs) and 741fb8a (default 2 fills). The final
commit adds the night logs and tools under `benchmark/cpu_experts/`.

## Next (ranked)
1. **Prefill (seppia-prefill):** prefill is now the one large gap to Strata (2,020 vs 2,910).
2. **DFlash2 prose:** 87 vs 99-108. In verify windows the CPU carries about 7 jobs per layer. Options:
   - spread a window's misses over CPU + PCIe with a cost model, instead of a fixed N;
   - let the GPU expert kernels skip the weight-0 placeholder entries, which now sit on the critical path behind the
     fills.
3. **Hit rate:** VRAM is full (7.32 / 7.68 GiB). Smaller fixed buffers or a smaller trunk would add expert slots
   directly.
