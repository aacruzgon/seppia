# window12: DFlash2 draft policy and CPU-expert prefetch depth (2026-12-17)

## Setup

- **Binary:** agent/seppia-tune at 97abf4b, built for sm86. It contains:
  - merge1;
  - the 4-row CPU dot product;
  - tensor-core down projection from width 2 (6e8da51);
  - the s8tc −1 slot fixes;
  - the spec_k / spec_pos telemetry.
- **Model and hardware:** Qwen4-35B-A3B UD-Q4_K_XL trunk5, RTX 3070 8 GB, Ryzen 7 5800X.
- **CPU experts:** cores 1-7. DFlash2 arms use 3 fills (`--cpu-expert-fills 3`) and DFlash2 + suffix drafting. Plain-decode arms use `--drafter none` and 2 fills.
- **Bench:** decode (code, prose) + agent turns + 3 edit tasks.
- **Run time:** 08:22–09:10.
- **Logs:**
  - per-run logs are in `logs/<arm>.{serve.log,bench.txt,edit.json}`;
  - the console output is in `logs/window12.out`;
  - the table is in `logs/window12-table.txt`.

Throughput below comes from the bench (`decode_tps` / `mean_decode_tps`). The shape lines in window12.out (k-mix, acceptance by position) come from the serve log. There, the agent class also includes the edit-bench requests, so its tok/s differs from the bench in plain decode.

## 1. Draft policy

The arms set r (`SEPPIA_DRAFT_STEP_COST`), the cost of each extra draft, and c0 (`SEPPIA_DRAFT_C0_RATIO`), the cost of a round with no draft. They ran in 3 rounds, alternating A, B, C, D.

| arm | r | c0 | code | prose | agent | edit (mean of 3) |
|---|---|---|---|---|---|---|
| A (old default) | 0.3 | 0.8 | 152.8 ± 3.7 | 118.4 ± 2.4 | 120.2 ± 4.0 | 238.3 ± 1.7 |
| **B** | 0.3 | **0.7** | **154.7 ± 2.9** | **124.7 ± 3.9** | **122.2 ± 1.2** | 237.9 ± 0.2 |
| C | 0.2 | 0.7 | 153.3 ± 2.5 | 117.4 ± 3.0 | 118.9 ± 0.7 | 238.8 ± 2.2 |
| D | 0.45 | 0.8 | 150.9 ± 2.1 | 117.1 ± 0.5 | 115.5 ± 1.6 | **245.7 ± 0.5** |
| T (A + TC down from width 4) | 0.3 | 0.8 | 156.5 | 119.3 | 117.1 | 237.8 |
| L (long chains) | 0.02 | 0 | 121.3 | 95.1 | 98.9 | 232.7 |

Paired differences against A in the same round (rounds 1, 2, 3):

| | code | prose | agent | edit |
|---|---|---|---|---|
| B − A | +2.9 +1.7 +1.0 → **+1.2%** | +4.3 +6.8 +7.7 → **+5.3%** | +5.1 +0.8 +0.0 → **+1.6%** | +0.6 −2.3 +0.6 → −0.2% |
| C − A | +6.0 −0.7 −3.9 → +0.3% | −2.0 −0.7 −0.4 → −0.9% | +3.9 −3.4 −4.4 → −1.1% | +0.5% |
| D − A | +0.1 −2.6 −3.1 → −1.2% | −0.2 +0.0 −3.8 → −1.1% | +0.8 −5.4 −9.5 → −3.9% | +8.3 +4.9 +9.0 → **+3.1%** |

**c0 0.7 is the new default** (agent/seppia-tune, `k_default_c0_ratio`).
- B beats A in every round on code and prose and is never behind on agent; edits are flat.
- The model in `MODEL-df2-policy.md` §3 predicted this: at c0 0.8 the drafter skips too rarely.
- With B, prose rounds skip drafting about 4× as often: k=0 in 69 of 280 rounds, against 11 of 282 for A (r1 shape lines).
- r stays 0.3:
  - Lowering it to 0.2 (C) gives longer chains and a −1% average.
  - Raising it to 0.45 (D) costs agent −3.9% and code −1.2%.

**D's edit gain (+3.1%) is a round-alignment effect on one task, not a per-draft cost effect** (corrected 2026-12-17, after the first version of this note).
- Decoding is greedy, so every run of an arm repeats the same rounds. "3 rounds out of 3" only shows the run repeats exactly, not that the effect is general.
- Per task (tok/s, rounds 1–3):

  | arm | fnmatch-rename | shlex-typehints | textwrap-const |
  |---|---|---|---|
  | A | 202.5 / 202.7 / 202.5 | 232.5 / 241.2 / 232.4 | 277.5 / 277.0 / 276.5 |
  | C | 201.4 / 201.4 / 202.0 | 241.6 / 231.0 / 242.2 | 274.6 / 277.0 / 278.1 |
  | D | 204.8 / 204.6 / 205.2 | 252.1 / 251.9 / 252.4 | 280.4 / 279.2 / 280.9 |

- Most of the gain is shlex-typehints. Edit requests are almost all wide suffix verifies (`spec_src` wide: 20, 17 and 14 rounds per task) plus 3–12 drafter rounds per task; there are no `sfx` rounds.
- In shlex-typehints, D's shorter drafter chains give 5 drafter rounds (21 tokens) instead of 3 (17). The wide verifies then start at different positions: **15 wide rounds instead of 17**, with 1521 tokens proposed instead of 1583.
- C lands on the same 15 rounds in 2 of 3 runs (241–242 tok/s); A and B land on 17 rounds (232). One wide verify with experts on the CPU costs several ordinary rounds, so 2 fewer is the whole gain.
- On the other two tasks D gains about +1.1%, also from a deterministic path.
- r only sets drafter chain lengths; the wide verifies' length comes from the suffix match and slow start. A separate r for suffix chains would therefore have nothing to act on here: `sfx` rounds occur in 1–3 requests per run.

**TC down from width 4 (T)** shows no effect, within noise of A on all four classes. 6e8da51 (TC from width 2) stays.

**Long chains (L: r 0.02, c0 0)** show acceptance by position without length selection. Each value is passed / reached at that position:

| class | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| code | 0.80 | 0.67 | 0.50 | 0.39 | 0.30 | 0.26 | 0.26 |
| prose | 0.57 | 0.33 | 0.21 | 0.14 | 0.06 | 0.06 | 0.03 |
| agent | 0.70 | 0.48 | 0.34 | 0.28 | 0.19 | 0.15 | 0.16 |
| edit | 1.00 | 1.00 | 0.94 | 0.79 | 0.68 | 0.56 | 0.47 |

Without length selection, throughput drops 15–20% on code, prose and agent. Prose drafts past position 2 are almost never accepted.

**Round-cost refit** (`roundcost.py` over A–D, L and T; requests without wide, host or suffix rounds):

| class | C0 | c | ρ = c/C0 |
|---|---|---|---|
| prose | 11.97 ms | 2.46 ms/draft | 0.21 |
| agent | 12.91 ms | 4.04 ms/draft | 0.31 |
| code | 11.48 ms | 3.58 ms/draft | 0.31 |

- These are in line with the 16 Dec fit.
- Prose's lower per-draft cost would favour a lower r, but arm C does not gain on prose: r 0.2 lengthens prose chains whose later positions are rarely accepted.

## 2. CPU-expert prefetch depth (`SEPPIA_CPU_EXPERT_PREFETCH`)

The prefetch depth is how many predicted next-layer experts are copied to the GPU ahead of time. 2 alternating rounds; DFlash2 arms use A's policy.

| arm | code | prose | agent | edit | hit rate | prefetches |
|---|---|---|---|---|---|---|
| plain pf1 | **102.3 ± 0.1** | **107.3 ± 0.5** | **100.5 ± 0.8** | 93.8 | 77.8% | 358k |
| plain pf2 | 97.2 ± 0.5 | 103.9 ± 0.9 | 98.2 ± 0.5 | 90.2 | 79.6% | 600k |
| plain pf3 | 90.4 ± 0.1 | 96.8 ± 0.2 | 91.9 ± 0.3 | 83.2 | 80.3% | 744k |
| DFlash2 pf1 | 152.4 ± 10.5 | 119.3 ± 0.4 | 122.1 ± 3.1 | 240.2 | 54.3% | 31k |
| DFlash2 pf2 | 153.1 ± 4.9 | 118.1 ± 0.7 | 117.1 ± 6.8 | 238.8 | 55.0% | 55k |
| DFlash2 pf3 | 143.3 ± 3.5 | 105.7 ± 2.1 | 110.1 ± 2.8 | 238.3 | 56.1% | 79k |

**Prefetch 1 (the default) stays.**
- In plain decode, each extra prefetched expert costs 3–5% (pf2) and then another 6–7% (pf3). The hit rate gains only 1.8 and 0.7 points.
- In DFlash2:
  - pf2 is at best even with pf1: code +0.7, prose −1.2, agent −5.0, all within noise.
  - pf3 loses 6–11%.
- This matches the memory study (window13). The copy window per layer is already at the DRAM limit together with the fills and CPU expert reads. A speculative copy that misses takes bandwidth from copies that would have hit.

Plain decode with pf1 (102.3 / 107.3 / 100.5) reproduces window9's plain fills 2 (101.5 / 107.9 / 102.1) on the older binary. The tune merges did not regress plain decode.

## Changes

- agent/seppia-tune: `k_default_c0_ratio` 0.80 → 0.70 in `src/models/common/dflash2.cpp`; `docs/CLI.md` default updated.
  - The measured arm B used the same code path via the env variable, so no new measurement is needed.
  - The binary is not rebuilt yet.
- The seppia-df2 worktree is back on agent/seppia-df2 (b26115f). Its build/sm86/seppia is still the 97abf4b binary until the next build there.

## Follow-ups (not done)

- None for r. Whether to run a drafter round or a wide verify (and how long a wide verify should be) is what moves edit throughput; that is the suffix slow-start / wide-cap policy, a separate study.
- None for prefetch depth.
