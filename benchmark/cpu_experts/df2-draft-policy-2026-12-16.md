# DFlash2 with CPU experts: draft policy (seppia-cpu, round 2, 2026-12-16)

Branch agent/seppia-df2, commit d09bd26, based on agent/seppia-combined d5815ec. Model trunk5 UD-Q4_K_XL, KV parking 6 GB,
DFlash2 `--cpu-experts 1-7 --cpu-expert-fills 3`. Both A/B sides use the same binary. The old policy is restored with
`SEPPIA_DRAFT_TREE=1 SEPPIA_DRAFT_STEP_COST=0.095`, which is identical to d5815ec.

## Change
- With `--cpu-experts`, Qwen4 now hints the drafter (`ModelRuntime::spec_step_cost_hint`):
  - tree verify is off;
  - the DFlash2 Bellman step cost is 0.3 instead of 0.095.
- DFlash2 already cut its drafts adaptively in `selector_walk_kernel`, from per-token survival against the verify cost per
  extra token. Tree verify (on by default at `--draft-tokens 7`) bypassed that cut and verified 8 nodes every round.
- With experts on the CPU, each extra verified token adds about 2 expert reads from DRAM per layer.
- `SEPPIA_DRAFT_STEP_COST` and `SEPPIA_DRAFT_TREE` override the hint.
- Plain decode and runs without `--cpu-experts` are unchanged.

## A/B, 3 alternating rounds (bench.py: decode 2 runs per kind per round, prefill 16K/32K, agent 8 turns)
| | code tok/s | prose tok/s | prefill 16K | prefill 32K | agent s |
|---|---|---|---|---|---|
| old (d5815ec policy) | 115.4 | 83.9 | 4,726 | 4,660 | 25.3 |
| new (d09bd26) | **127.8** | **105.2** | 4,724 | 4,648 | 24.4 |
| Strata DFlash2 | 114-132 | 99-108 | | | |

Counters (round 1):
- **CPU jobs:** 7.77 → 3.38 expert jobs per layer request.
- **Pool busy:** 597 → 281 µs per layer request.
- **Hit rate:** 66.9% → 58.8%. There are more, narrower rounds, and fewer co-routed tokens per expert.
- **Errors:** 0 timeouts, 0 late wakes and 0 bad results in every run.

## Sweeps (2 runs each, decode only)
- **Draft tokens** (old policy): 7 (tree) 114.6/86.5; 5: 123.7/98.6; 3: 124.6/97.0; 2: 114.1/102.4.
- **Step cost** (tree off): 0.095: 125.4/98.0; 0.2: 122.0/100.4; **0.3: 125.0/104.2**; 0.45: 113.6/101.8.

## Per-round GPU time (nsys, one prose request of 256 tokens plus one of 64; kernel totals divided by rounds = publishes / 40)
| per round | old (142 rounds) | new (197 rounds) |
|---|---|---|
| `fill_kernel` (PCIe fills, SM copy from pinned host) | 8.4 ms | 4.5 ms |
| `collect_kernel` (GPU waiting for the CPU pool) | 5.1 ms | 1.0 ms |
| drafter (DFlash2 kernels) | 0.9 ms | 0.8 ms |
| all MoE kernels (fills included) | 15.2 ms | 8.9 ms |

- **Fills are now the largest item:** 4.5 ms per round, about 70 µs per 1.9 MB expert (27 GB/s), on the critical path
  of the main stream.
- **seppia-prefill's side-stream fill overlap** plus the next-layer prefetch target exactly this.
- **With the new policy the CPU waits only about 1 ms per round.** So fewer fills per layer (1-2) may now beat 3.
  Not yet measured.

## Correctness
- **Unit tests:** `test_kernels_cpu_moe` and `test_engine_options` pass.
- **Validate, ring off against ring on** (no drafter, `--cpu-experts 1-5`):
  - short-90, mid-150 and code-1.5k are bit-identical;
  - prose-10k has KL 4.4e-3, the same as seppia-prefill's d5815ec baseline (3.9e-3).
- **ppl** (no drafter): 1.965753 against the reference 1.965813.
- **Greedy lossless check** (20 prompts: 10 code, 10 prose; 256 tokens; first divergence from no-drafter on the same
  `--cpu-experts 1-7 f3`; `lossless/compare.txt`):
  - **No-drafter, run twice:** 20/20 identical, so plain decode is deterministic.
  - **Old policy:** 19/20 diverge. First-divergence token position mean 14, min 2. Top-2 dense-logit gap at the
    divergence: median 1.125, max 4.6.
  - **New policy:** 20/20 diverge. Mean 33.8, min 4. Gap median 1.125, max 2.5.
  - **So the new policy diverges later, not earlier, than the old one.**
  - **Caveat on the gaps:** they come from a logprobs pass, which skips speculative decoding and uses the dense head.
    That pass itself departs from fast-head greedy at gaps with median 0.375 (mean position 58).
  - **Spec divergences sit at larger dense gaps (about 1.1 nats) than the fast-head noise.** This is pre-existing, not
    caused by this change: the old policy diverges even earlier. Worth a separate look. Candidate causes are a different
    verify head for m > 1, and CPU vs GPU expert arithmetic.
  - **Next check:** the same test without `--cpu-experts`, to separate the CPU path from the head.

## Next
1. **Fills per layer with the new policy:** 1, 2 and 3, after seppia-prefill's overlap lands.
2. **Lossless check without `--cpu-experts`.**
3. **Suffix drafting**, queued by the orchestrator. The default DFlash2 here already loads "DFlash2 + Suffix drafter".
