# window16: expert-cache hit-rate levers (2026-12-17)

Binary: agent/seppia-tune 1bac66a (sha256 7a7735fd…), RTX 3070 8 GB, Qwen4-35B-A3B UD-Q4_K_XL trunk5, `--cpu-experts 1-7 --cpu-expert-fills 3`,
DFlash2 drafter, wide-by-count on (default with CPU experts). 2 alternating rounds × 5 arms, each run = bench.py decode+agent
(`--nonce-seed w16-r<round>`, so all arms of a round get identical prompts) + the 18-task edit bench (greedy, outputs saved).
`SEPPIA_VRAM_TRACE=1` on every run; round 1 also loaded a `--no-vision` server for the VRAM audit. Script audited (PASS) before running.

| arm | env | decode slots |
|---|---|---|
| base | `SEPPIA_DFLASH2_HOST_CODEBOOKS=0` (codebooks in VRAM, as the default "auto" chose) | 53 |
| lfutok | per-token LFU decay `SEPPIA_MOE_LFU_PER_TOKEN=1` | 53 |
| cbhost | drafter codebooks on pinned host `SEPPIA_DFLASH2_HOST_CODEBOOKS=1` | 55 |
| int4 | int4 drafter `SEPPIA_DRAFT_QUANT=int4` | 53 |
| all3 | all three | 55 |

## Results

Mean of both rounds vs base (bench decode = one request per kind; edits = geomean tok/s over 18 tasks):

| arm | code | prose | bench mean | edits (18) | edits, identical-text tasks only (n=24) | wins |
|---|---|---|---|---|---|---|
| lfutok | +3.7% | +4.1% | +1.9% | +2.1% | +0.8% | 15/24 |
| cbhost | +2.7% | −2.8% | +3.7% | +2.2% | +1.1% | 23/24 |
| int4 | +2.3% | −0.7% | +0.5% | +0.3% | −0.2% | 10/24 |
| all3 | +1.1% | +5.9% | +1.6% | +1.7% | +2.0% | 20/24 |

Per round (code / prose / edits geomean): base 160.2/120.4/274.7 and 153.6/125.3/278.4; lfutok 163.6/125.8/283.1 and 161.6/129.9/281.8;
all3 155.0/131.4/280.4 and 162.2/128.8/282.1. The two base runs differ by 4% on code decode, so single-request decode numbers carry about ±3% noise.

## Findings

- **Per-token LFU decay helps a little in both rounds** (correction: window16b, on 12 prose + 6 code + 24 agent requests per round, found it neutral; see hit-rate-window16b-2026-12-17.md): decode code +2.1%/+5.2%, prose +4.5%/+3.7%, edits +0.8% on identical-text tasks.
  This matches the cache simulation (−6.1% misses on DFlash2 greedy traces, roughly +2% tok/s). No regression larger than −2.8% on any task.
- **Codebooks on host buy 2 slots (53 → 55)** and win 23/24 identical-text edit tasks (+1.1%), but prose decode is −2.8% in both rounds:
  the drafter reads the 123 MiB of codebooks over PCIe each draft step, and prose leans on the drafter most.
- **The int4 drafter frees 88 MiB but gains no slot.** The saving lands in the scratch tail (445 MiB vs 319 MiB in base) because the
  slot trim works in 80 MiB granules. Alone it is neutral (−0.2%); it only pays when combined with another saving.
- **all3 is the best edit arm (+2.0%) and best prose (+5.9%)**: int4 halves the codebooks (62.5 MiB), so host codebooks cost less PCIe per
  draft step (a likely explanation, not measured), and per-token decay adds its share.
- **The vision tower is not in VRAM**: the `--no-vision` load has a byte-identical VRAM trace to base. Nothing to move there.
- **Greedy outputs are not fully repeatable**: base r1 and base r2 (same binary, same env) give different text on 3/18 edit tasks.
  The likeliest cause is that an expert's result depends on whether it ran on the CPU or the GPU (different arithmetic), which depends on
  cache residency at that moment. Tasks whose text differs move tok/s by up to ±30% through wide-round alignment, so A/B comparisons
  should use the identical-text subset.

## Recommendation

1. Turn per-token decay on by default with `--cpu-experts` (no cost, positive in both rounds).
2. Make all3 the next candidate (per-token decay + int4 drafter + host codebooks), with one confirmation run on a wider set
   (prose and agent: the drafter-heavy cases where host codebooks hurt alone).
3. Follow-up: let the slot trim reclaim sub-granule savings (int4 alone freed 88 MiB with no slot), or pair savings so they cross 80 MiB.

Raw logs, per-task tables and the summary scripts are in the session share (r6/logs/w16-*, window16-table.txt, window16-sametext.txt).

## Open question (not investigated yet)

Why do two greedy runs with the same binary and settings give different text on 3/18 tasks? Hypothesis: numerics. The CPU and GPU expert
paths round differently, and which path an expert takes depends on cache residency, which depends on timing. To check later: force
all experts onto one path (or replay with a fixed residency trace) and test whether the outputs become repeatable.
