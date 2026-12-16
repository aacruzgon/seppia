# Strata: how CPU MoE experts are orchestrated on the CUDA path (Qwen4 q4_lite, GGUF)

Source: read-only survey of ~/Github/Strata (main a88dd1868) and the agent/strata-kernels worktree, 2026-12-15
(subagent report, saved verbatim in substance; file:line references are to that tree). Nothing was built or run.

Which code: a Qwen4 GGUF runs on the main `strata` binary built with `-DSTRATA_GEOMETRY=q4_lite`
(docs/QWEN4_35B.md:3-14, 316-325). Decode = `Verifier` (engine/src/core/verify.cpp) + pool
(engine/src/core/expert_source.cpp, engine/src/kernels/cpu/pool.cpp). The `.strata`-pack q4lite engine
(engine/src/q4lite/) has a different doorbell (section 10).

main vs branch agent/strata-kernels (9 ahead, 0 behind): branch adds opt-in `STRATA_DOORBELL_STORE=1` on CUDA
(f1a563893; main has it for HIP only, verify.cpp:391, 3762-3770), `STRATA_DIAG_POOL`/`STRATA_L3PF_GPU_DIAG`
accounting (937f57602, 4b1095eeb, 44c107fb7), and HC-read kernel work. No orchestration logic differs otherwise.

## 1. GPU -> CPU handoff (per layer and token group)
- Buffers: `mapped()` verify.cpp:621-633, `cudaHostAlloc(cudaHostAllocMapped [| Portable])` +
  `cudaHostGetDevicePointer`; not write-combined. verify.cpp:1255-1272: `h_x_` T x N fp32 activation, `h_ids_`
  T x K int32, `h_w_` T x K fp32 (only plain `doorbell_publish`), `h_seq_`, `h_flag_`, `h_flagA_`, `h_flagB_` (one
  64-B word each), `h_plan_`, `h_ymiss_` T x K x N fp32 CPU results.
- After the router (bf16 GEMV + `native_router_topk_logits`), `doorbell_publish_res` (verify.cpp:3777-3781; kernel
  elementwise.cu:538-558), one block of 1024 threads: always copies top-k ids; copies x (fp32 MoE input) only if some
  routed expert is non-resident (`d_res[id] < 0`, `__syncthreads_or`). Router weights not published: CPU returns
  unweighted rows, GPU combine applies weights.
- x crosses PCIe as fp32 (8 KB/token at N=2048). The CPU quantizes it (`native_quant_act`, once per token, host
  thread, expert_source.cpp:5916-5928). The GPU's q8_1 copy is only for VRAM experts.
- Fences: payload stores -> `__threadfence_system()` -> `__syncthreads` -> thread 0 volatile `seq = seq + 1`
  (elementwise.cu:547-557). Comment elementwise.cu:186-208: a missing fence cost ~10 ms/token; old `cudaEventQuery`
  polling cost 10-22 us/call; a kernel-argument value is frozen at capture ("cloned literal").
- `STRATA_DOORBELL_STORE`: stores the capture-time constant ring value instead of a PCIe read-modify-write:
  3.48 vs 4.08 us doorbell kernel on the RTX 3070 (nsys, branch commit message).
- CPU detection: the main decode thread (not a pool thread) spins `while (*seq < want) _mm_pause();`
  (verify.cpp:5478-5553; cpu_relax.hpp:15-17), checks the clock every 1024 spins, `cudaStreamQuery` every 2 ms,
  timeout `STRATA_VERIFY_TIMEOUT_S` 20 s, then `release_gpu_waits`. No futex on this thread.
- Host steps per layer (verify.cpp:5564-5611): pool call -> plan written to `h_plan_` + flag A (`_mm_sfence` +
  volatile store, verify.cpp:5953-5957) -> CPU experts -> seq_cst fence + `_mm_sfence` -> `*flag = want`.

## 2. CPU -> GPU return and combine
- CPU writes unweighted fp32 rows into mapped `h_ymiss_[(t*K+j)*N]`, one per routed (token, slot), even when deduped.
- GPU `post()` (verify.cpp:4027-4115): `wait_flag_ge(flagA)` -> copy plan -> grouped VRAM experts into `hit_out` ->
  `wait_flag_ge(flagB)` -> PCIe share (fetch/rebase, grouped PCIe experts) -> `wait_flag_ge(flag)` ->
  `copy_rows_from_mapped` (elementwise.cu:238-261, one block per row, reads only CPU rows over PCIe) -> `moe_hit_add`
  -> `native_moe_combine_multi` (router weights + shared expert, verify.cpp:4129-4149).
- `wait_flag_ge` (verify_kernels.cu:2318-2333): 1 thread, `while (*flag < value) __nanosleep(100);` then
  `__threadfence_system()`. No timeout on CUDA; host recovery writes UINT32_MAX into the flags (verify.cpp:727-751).
  Bounded `wait_handoff` (STRATA_SPLIT_WAIT_MS 30 s, mapped err word) only for layer-split stages.
- `STRATA_FUSE_WAIT=1|2` folds the wait into the copy kernel; off on CUDA (rows version -1.5% on Turing because every
  block polls over PCIe; verify.cpp:519-575). `STRATA_L2_PF=1` (next layer's dense weights into L2 during the CPU
  wait) regressed partial-VRAM decode 8-12%.

## 3. CUDA graph integration
- Whole verify window = one captured graph per T (`cudaStreamBeginCapture(ThreadLocal)`, `exec_[sel_long][T]`,
  verify.cpp:4570-4580; launch 5399-5402). Two variants per T: all-resident `exec_` (no doorbells) and doorbell
  `exec_nr_`; `refresh_ar()` picks before each window.
- No device counter: ring values are capture-time constants per (layer, group); the host zeroes `h_seq_`/flags before
  each launch (verify.cpp:4965-4974).
- No host nodes / conditional nodes by default. `cudaLaunchHostFunc` only with `--pcie-mode dma` (flag_order.hpp:46-57);
  default mode 2 = in-graph copy kernel from the mapped arena (DMA left the host stuck on a driver lock in
  cudaMemcpyAsync, issue #31; generate.cpp:15673-15679).
- Driver callback thread pre-warmed before pinning: 985 us vs 4 us per callback (generate.cpp:10200-10214).
- After the window the host blocks in `cudaStreamSynchronize`; polling with `cudaStreamQuery` cost ~3% decode.

## 4. Work split per layer (VRAM / CPU / PCIe)
- Host-side, `expert_pool_dispatch_multi` (expert_source.cpp:5636-5857): distinct experts in routing order;
  `host_res[l][e] >= 0` -> VRAM group; else miss; the last `nmiss*pcie_num/256` misses -> PCIe share, rest -> CPU.
  With `STRATA_ADAPT_FETCH` the PCIe share = most-routed misses by decayed usage counts (5716-5733).
- `--pcie-frac`: startup H2D probe (0.55 x link/20 GB/s, generate.cpp:3092); PcieAuto re-fits from measured pool
  time per missed expert after 12 and 48 windows (generate.cpp:3215-3253, 16929-17060).
- `STRATA_PCIE_BALANCE=1` (generate.cpp:6156-6164): `PcieModel` least squares with forgetting
  (expert_source.hpp:441-533), CPU `a + c n_cpu + d n_pcie`, GPU `g0 + g n_pcie`, minimizes max(GPU, CPU); GPU
  timestamps from `wait_flag_ge_stamped`.
- Cache: `--expert-cache auto` (reserve 480 MiB on <=8.5 GiB cards, low_vram_rules.hpp). Initial placement from
  `--expert-profile` (ranked by routing frequency, tools/make_profile.py); for Qwen4 Control installs a profile
  (docs/QWEN4_35B.md:60 calls it uniform 40x256). Adaptive tier every 4 rounds swaps up to 96 most-routed misses for
  least-routed residents, counts decay x0.7, gain margin 1.5 (generate.cpp:1080-1125).
- sm_86 with <=13 GiB (the RTX 3070) defaults `STRATA_ADAPT_FETCH=2`, `STRATA_ADAPT_LAG=2` (nv_defaults.cpp:84-128):
  the PCIe share's fetch kernel writes the blob straight into an evicted VRAM slot (verify_kernels.cu:1296-1310);
  `res_patch` kernel updates the device table before the next window (generate.cpp:17241-17337).

## 5. CPU thread pool
- Workers = physical cores - 1 (pool_plan.hpp:76-123), pinned one per physical core, host thread also drains
  (pool.hpp:197-209): 7 workers + host on a 5800X. `--pool-cores` explicit list; `--host-core` keeps the host off the
  core taking GPU interrupts (~13 us per ISR, pool.hpp:112-123).
- Slicing: per distinct expert, rows split across all threads (`run_split_multi_native`, pool.cpp:1685-1756).
  Default POOL_DEP (mode 7): one batch, gate/up row tasks and down tasks ~3 x threads per phase; a down task spins
  until its expert's gate/up tasks are done; first arrival quantizes the intermediate (pool.cpp:1515-1580).
- Sync: `head = epoch<<32 | njobs<<16 | idx` claimed by CAS; done/parked/epoch on separate 64-B lines; publish =
  `epoch.fetch_add` + `notify_all` only if sleepers. Workers spin `_mm_pause` 20 ms (`STRATA_POOL_SPIN_US`) then sleep
  on a condition variable (futex). 60 s stall aborts.
- L3 prefetch `STRATA_L3_PF` (generate.cpp:11944-11986; pool.cpp:1758-1881): default on only with >=8 pool workers
  (so off on the 5800X unless set; the server sets it). Needs static row slices. Predictor: after layer l's CPU work,
  workers compute layer l+1's bf16 router on layer l's x, votes (k - rank), top `STRATA_L3_PF_TOP`=4 non-resident
  experts; each worker touches one byte per 64-B line of its own row slice. Next batch aborts it. Measured
  +5.8% decode, 74 -> 60 us per missed expert on 5950X + 3090 (docs/DETAILS.md:1679).
- `row_prefetch.hpp`: `_mm_prefetch` a distance ahead in row loops (`STRATA_ROW_PF`, default off, hint T1).
- AVX2 coverage: kq256 covers Q4_K gate/up only for 2+ tokens, Q5_1/Q8_0 down. Q5_K and Q6_K, and any 1-token
  group, fall back to per-row dots (ggml-cpu's, or Strata's x4 dot from 2 tokens). AVX-512 kq512 covers Q5_K/Q6_K.

## 6. Multi-token verify windows
- T <= `STRATA_VERIFY_MAX_T` (8); above, G=2 token groups each with its own ring and pool call.
- Experts deduplicated across tokens (`job_of[e]`, up to MAXT=8 tokens per job; expert_source.cpp:6008-6066); weight
  rows read once for all of an expert's tokens.

## 7. Prefill CPU share
- On by default for CUDA single GPU (prefill.cpp:704-785; share_rules.hpp). Chunks under the share limit (3072, link
  rule can raise) are staged; host reads back routing; non-resident experts routed by <= NT tokens (8; 32 in the sm_86
  table) go to the CPU, cheapest first, CPU fraction g/(c+g) from measured per-expert times; runs on std::async into
  pinned rows; not graph-captured.

## 8. Numbers in comments/docs
| What | Number | Where |
|---|---|---|
| Doorbell kernel, RTX 3070 | 3.48 us (store) vs 4.08 us (RMW) | branch f1a563893 |
| Missing doorbell fence | ~10 ms/token; cudaEventQuery 10-22 us/call | elementwise.cu:192-204 |
| Polling window sync | -3% decode | verify.cpp:5648 |
| Driver callback thread unwarmed/warmed | 985 us / 4 us | generate.cpp:10203 |
| CPU time per missed expert | 3060 IQ3_XXS 32-37 us; P100 84-97; A4000 Q2_0 97-115 | DETAILS.md:1755 |
| L3_PF on 5950X + 3090 | 74 -> 60 us per missed expert, +5.8-6% | DETAILS.md:1679 |
| Pool bandwidth (6-core ref) | 33.7-44 GB/s DRAM-bound; unpinned 1.35x cost | pool.hpp:156-158, 200-203 |
| POOL_DEP | window -2.9% | pool.cpp:986 |

## 9. License
MIT, "Copyright (c) 2026 Niko1221 and the Strata contributors", ~/Github/Strata/LICENSE; third-party notices in
~/Github/Strata/notices/ (Qwen4 Apache-2.0, DFlash2 MIT, Inkling-2-Mini DFlash2 Apache-2.0).

## 10. The `.strata` q4lite engine (alternative)
Device-side counter: `k_specmoeoff_doorbell_ring` copies ids + fp32 x into a mapped `DoorbellBlock`, increments a
device-memory `d_seq_ctr`, stores `req_seq` with `__threadfence_system` around it; `k_specmoeoff_doorbell_wait`
spins `__nanosleep(200)` on `ack_seq` or `stop_flag`; scatter kernel copies back CPU pairs. CPU side: a dedicated
doorbell thread spins with pause, yields after 2 ms idle, acquire/release around `ack_seq`
(q4_specmoeoff.cu:121-175, 675-686; q4_moe_cpu.cpp:1182-1220). N==1 only.
