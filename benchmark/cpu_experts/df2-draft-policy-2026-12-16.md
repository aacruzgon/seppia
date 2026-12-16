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

## Update 15:55: verify-path bug fixed, A/B re-run

### Bug: CPU experts dropped expert contributions in multi-token verify (fixed in 3eaeb2a)
- **Mechanism:** CPU-handled entries got a zero-weight placeholder GPU slot.
  - `publish_kernel` chose a slot that the same token already hit.
  - The m>1 down kernels (`moe_down_kquant_s8_sb_db`, `moe_down_q8_multi_preq`) apply only the first entry of each
    (expert, token) pair.
  - When the placeholder came first, the real expert's contribution was dropped.
- **Fix:** at m>1, CPU entries get index -1. Every m>1 kernel's expert compaction already skips idx < 0. m=1 is
  unchanged.
- **Tool:** a new validate mode measures this, `seppia validate --verify-width M [--reference FILE]
  [--verify-prefill-every K]` (commit 80667a7).
  - The reference is llama.cpp b13042 run CPU-only: top-40 logprobs over 20 prompts × 64 positions.

| path (KL vs llama.cpp / top-1) | before fix | after fix |
|---|---|---|
| GPU only, width 1 | 3.43e-2 / 94.4% | |
| GPU only, width 8 | 3.19e-2 / 94.2% | |
| Seppia prefill | 3.64e-2 / 95.0% | |
| CPU experts 1-7 f3, width 1 | 3.31e-2 / 94.8% | 3.48e-2 / 95.2% |
| CPU experts 1-7 f3, width 8 | **5.96e-2 / 93.4%** | **3.46e-2 / 94.7%** |
| CPU experts, width 2 | | 3.36e-2 / 94.8% |
| CPU experts f0 (async promote), width 8 | | 4.09e-2 / 94.9% (its width 1: 3.34e-2) |

- **Spec output against width-1 dense argmax**, counting tokens whose dense-logit gap exceeds 0.5 (20 prompts ×
  256 tokens):

  | run | tokens above 0.5 |
  |---|---|
  | plain decode, CPU experts | 69 |
  | DFlash2 new policy, before the fix | 113 |
  | DFlash2 old policy, before the fix | 146 |
  | DFlash2 new policy, after the fix | 80 |
  | GPU-only plain | 0 |

- **What remains** is residency-dependent arithmetic: an expert gives slightly different results on the CPU than on
  the GPU. It is present in plain decode as well.

### DFlash2 A/B on the fixed build (3 alternating rounds, decode tok/s)
| | code | prose |
|---|---|---|
| old policy (tree, 0.095) | 120.7 | 84.0 |
| new policy (no tree, 0.3) | **131.0** | **106.8** |
| new, fills 1 | 125.7 | 104.4 |
| new, fills 2 | 126.3 | 108.9 |
| Strata DFlash2 | 114-132 | 99-108 |

### Suffix drafting (CPU experts 1-7 f3; code-edit bench = repeat a 140-190-line file with a one-line change)
| decode tok/s | fresh prompt | same prompt again (reuse=parked) |
|---|---|---|
| no drafter | 80-83 | 80-83 |
| suffix only | 131-185 (acc 26-68/rnd) | 61-68 (acc 0.1/rnd) |
| DFlash2 + suffix (default) | 174-215 (acc 54-85/rnd) | 133-146 (acc 5.4-5.7/rnd) |
| DFlash2 without suffix | 156-163 | 156-163 |

- **A second bug:** after a parked restore, the suffix index is reset and the parked context is never re-indexed. In an
  agent session, where reuse=parked is the norm, suffix drafting therefore never sees the files that were read.
  - The fix (in this branch, to be measured): `Drafter::note_history(tokens)` runs after the restore. The suffix
    drafters rebuild their index from the parked tokens.
- **Agent test** (bench.py, 8 turns, one run each): total 24.6 / 26.3 / 24.7 / 23.5 s (none / suffix / hybrid /
  no-suffix).
  - Mean decode in the agent turns: 87.4 / 76.8 / 94.8 / 109.0 tok/s.
  - So suffix proposals on summary text cost decode there. This is one run per config, so it needs re-measuring with
    the fix.

## 16:30 update: window6 (16:11–16:28)

### KL vs llama.cpp: fills HEAD (e729937 + validate tooling 7241f9d) vs df2 (3eaeb2a)
`validate --reference llama-ref.json --decode-steps 64 --cpu-experts 1-7 --cpu-expert-fills 3 --verify-width 8`, 20 prompts x 64 steps = 1280 rows, 2 rounds each (identical across rounds: deterministic). Logs: diverge/kl-{fills,df2}-r{1,2}.log.

| build | REF width 1 KL | REF width 8 KL | width 8 vs own width 1 KL | top1 vs llama (w1 / w8) |
|---|---|---|---|---|
| fills HEAD | 3.618e-2 | 3.340e-2 | 3.159e-2 | 1210 / 1215 |
| df2 3eaeb2a | 3.482e-2 | 3.460e-2 | 2.991e-2 | 1218 / 1212 |

The differences (+0.14e-2 at w1, -0.12e-2 at w8) are inside the ~0.3e-2 spread and the 3.2–3.6e-2 band all GPU paths show vs llama.cpp. The +0.1% ppl on fills HEAD isn't a divergence regression, so I'm not chasing it.

### Suffix index rebuilt on parked restore (Drafter::note_history)
edit bench, same three tasks, second request is reuse=parked; per-request decode tok/s (accept/rnd). Logs: suffix/logs/fixhist-*.serve.log; per-request lines via suffix/perflines.py.

| drafter | fresh (reuse=none) | parked, before fix | parked, with fix |
|---|---|---|---|
| suffix only | 194 / 242 / 296 (26.1 / 48.8 / 68.4) | 68 / 69 / 74 (0.10–0.15) | **199 / 242 / 296** (26.1 / 48.8 / 68.4) |
| DFlash2 + suffix | 214 / 238 / 286 (54.0 / 68.7 / 84.7) | 133 / 139 / 143 (5.4–5.7) | **225 / 241 / 287** (54.0 / 68.7 / 84.7) |

With the fix, parked acceptance is identical to a fresh prompt.

Agent test (1 run each, bench.py agent): total 25.4 s suffix / 25.0 s hybrid (before: 26.3 / 24.7). The parked agent turns (17–27K tokens reused, ~100 tokens generated each) decode slower with the history indexed:
- hybrid: 68–92 tok/s, vs 87–103 before;
- suffix-only: 62–75, vs 73–80.

Accept/rnd is about the same (hybrid 1.2–1.6, suffix ≤0.34), so the cost is extra spurious suffix proposals and wide verifies on summary prose. A fresh long prompt with the same text would do this already, so the fix only exposes it. Next lever: suffix-proposal thresholds in the hybrid.

## 18:00 update: window7, suffix backoff A/B (17:37–17:54)
Build: df2 8af70b0 + backoff (uncommitted). CPU tests engine_session / engine_options / draft_suffix PASS. 3 alternating rounds; bench.py decode (1 code + 1 prose request, 512 tokens) + agent (8 turns) per server; edit bench 3 tasks x (fresh + parked). Logs: backoff/logs/*. Per-request source split from the new `spec_src=` field (rounds/accepted/proposed).

| config | code tok/s (r1/r2/r3, mean) | prose | agent total s | agent mean decode tok/s | edit tok/s (fnmatch/shlex/textwrap) |
|---|---|---|---|---|---|
| hybrid, backoff off | 121.5/129.0/123.8, 124.8 | 108.1/106.1/107.0, 107.1 | 24.6/24.8/24.9 | 80.5/79.0/81.6, 80.4 | 219/239/285 |
| hybrid, backoff on (4–64 rounds, bypass 32) | 122.7/129.3/127.5, 126.5 | 101.4/107.7/104.9, 104.7 | 25.9/25.3/24.3 | 92.4/88.1/85.3, 88.6 | 199/255/285 |
| DFlash2 without suffix | 133.0/142.5/131.6, 135.7 | 107.1/103.0/105.5, 105.2 | 23.7/24.1/21.5 | 104.3/103.4/104.4, 104.0 | 153/160/157 |

Diagnosis from spec_src:
- On agent turns the hybrid makes only 1–2 suffix rounds per turn, but they are wide verifies of 31 or 62 tokens that accept 1–2. With experts on the CPU, a 32-token verify touches most of the 256 experts per layer, so one such round costs about as much as ~8 ordinary rounds. That accounts for the ~15% agent decode loss (96 vs 108–122 tok/s per turn).
- On code decode, every hybrid run has exactly one wide-15 round with 0–2 accepted, against 0 for no-suffix. That plus fewer good rounds is the 126 vs 136 tok/s.
- The backoff helps (agent 80→89) but can't stop the first wide probe of each request. It costs fnmatch-rename 10% (220→199): renames miss at every call site, and the 32-token bypass took too long to come back.

Next (window8): **slow start**. With CPU experts, each request starts its suffix with probes of at most 7 tokens (verified like a DFlash2 round). Only a fully accepted probe opens wide verifies (16, then doubling as before). The fast path to a 32-token window is held back until then. The backoff is gentler: 2–16 rounds, bypass at match ≥16. GPU-only defaults are unchanged (SEPPIA_SUFFIX_SLOW_START defaults on only with --cpu-experts).

## 18:40 update: window8, suffix slow start (18:19–18:36)
Same protocol as window7 (3 alternating rounds; logs: backoff/logs8/*). CPU tests PASS.

| config | code tok/s (r1/r2/r3, mean) | prose | agent total s | agent mean decode tok/s | edit tok/s (fnmatch/shlex/textwrap) |
|---|---|---|---|---|---|
| hybrid, slow start + backoff (2–16, bypass 16) | 129.6/130.3/138.8, 132.9 | 106.4/104.5/104.4, 105.1 | 23.7/23.8/21.5 | 101.1/102.1/103.0, 102.1 | 197/236/286 |
| **hybrid, slow start** | 135.1/131.1/134.3, **133.5** | 107.0/103.8/107.4, **106.1** | 24.0/23.5/23.4 | 103.4/105.4/98.5, **102.4** | **209/242/285** |
| DFlash2 without suffix | 137.0/122.6/137.4, 132.3 | 107.9/104.7/105.7, 106.1 | 23.5/23.3/24.0 | 107.9/113.2/100.5, 107.2 | 152/158/156 |
| (window7) hybrid as before, no backoff | 124.8 | 107.1 | 24.6–24.9 | 80.4 | 219/239/285 |

Slow start closes the gap:
- Code and prose decode match DFlash2 without suffix.
- Agent totals are the same, and agent decode is within the no-suffix run-to-run spread (100–113).
- The edits keep their 1.4–1.8x gain over no-suffix.

On agent turns the suffix now costs one or two 7-token probes per turn (`host:1–2/1–2/7–14`), verified at the price of an ordinary round. The backoff adds nothing on top and costs fnmatch-rename 6% (renames miss at every call site), so it is dropped. Kept:
- slow start, default on with --cpu-experts (SEPPIA_SUFFIX_SLOW_START);
- the `spec_src=` perf field;
- the `Drafter::note_round` hook that feeds probe hits back.

The relative gain of slow start + suffix vs the window7 hybrid:
- code +7%;
- agent decode +27%;
- edit about the same (fnmatch 209 vs 219: the one probe round before going wide).
