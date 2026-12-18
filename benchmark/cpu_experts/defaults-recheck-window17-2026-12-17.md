# window17: recheck of adopted CPU-path defaults (2026-12-17, 18:28–19:25)

Purpose: three defaults in EVIDENCE-AUDIT.md rested on single-request decode numbers. This window re-measures each on the wider set
with paired intervals.

## Setup

- Binary: agent/seppia-tune 6beed1e, built with build17.sh, frozen as seppia-tune-6beed1e.bin (sha256 71dd01c7…).
- Base is the 6beed1e configuration, NOT the deployed qwen4-server binary (5e97ee6):
  - `--cpu-experts 1-7 --cpu-expert-fills 3`;
  - per-token LFU;
  - DFlash2 int4 with host codebooks;
  - wide-by-count;
  - C0 0.7;
  - TC_MIN_M 2.
- Every arm sets every knob explicitly. Each other arm changes one knob:
  - **c0**: SEPPIA_DRAFT_C0_RATIO 0.8 instead of 0.7 (adopted in abff725);
  - **tc4**: SEPPIA_MOE_DOWN_TC_MIN_M 4 instead of 2 (adopted in 6e8da51);
  - **fills2**: `--cpu-expert-fills 2` (the engine default since 741fb8a) instead of 3 (what qwen4-server runs).
- Rounds: 3, arms in the order base, c0, tc4, fills2. Seeds w17-r<round>. Each arm took about 4.7 min.
- Each run used:
  - decode_bench2: 12 prose and 6 code prompts at 512 tokens, then 3 agent sessions × 8 turns;
  - edit_bench2: 18 edits;
  - bench.py decode+agent, as a sanity check only.
- Run health:
  - tests touching the new code passed in the build dir (6 tests, model_drafter skipped);
  - all 12 runs completed: 0 CPU-expert timeouts, 0 bad results, 0 late wakes;
  - decode had 55 cache slots per layer in every arm.
- Verdicts come from w17_summary.py v2 (audited):
  - a kind whose per-round geomeans disagree in sign is noise;
  - so is a kind whose pooled 95% interval includes 0.
- The interval is optimistic, because requests from one server run are not independent.

## Results (arm vs base, paired per-request tok/s)

| arm | kind | r1 | r2 | r3 | pooled [95%] | n | verdict |
|---|---|---|---|---|---|---|---|
| c0 0.8 | prose | -0.4% | +1.1% | +0.3% | +0.3% [-0.9, +1.6] | 36 | noise (rounds disagree) |
| | code | +1.0% | +3.0% | +0.7% | +1.6% [-1.6, +4.8] | 18 | noise (interval includes 0) |
| | agent | -0.0% | -0.3% | -0.2% | -0.1% [-2.2, +1.9] | 72 | noise |
| | edit | +0.0% | -0.4% | +0.6% | +0.1% [-0.5, +0.6] | 54 | noise; identical-text -0.2%, 11/46 wins |
| tc4 | prose | -2.8% | +0.1% | -0.7% | -1.2% [-2.1, -0.2] | 36 | noise (rounds disagree) |
| | code | -0.6% | +1.4% | -1.9% | -0.4% [-2.9, +2.2] | 18 | noise |
| | agent | -2.8% | -0.9% | -2.4% | **-2.0% [-3.8, -0.2]** | 72 | **loss** |
| | edit | -0.6% | +0.3% | +1.4% | +0.4% [-1.0, +1.7] | 54 | noise; identical-text -0.3%, 12/43 wins |
| fills2 | prose | +1.3% | +1.8% | +1.9% | **+1.7% [+0.5, +2.8]** | 36 | **gain** |
| | code | +1.9% | +2.4% | -2.5% | +0.6% [-1.7, +2.9] | 18 | noise (rounds disagree) |
| | agent | -1.0% | -0.0% | +0.1% | -0.3% [-2.4, +1.8] | 72 | noise |
| | edit | -0.1% | -1.1% | -0.1% | -0.5% [-1.0, +0.1] | 54 | noise; identical-text -0.8%, **3/43 wins** |

Token-weighted tok/s over the 3 rounds:

| kind | base | c0 | tc4 | fills2 |
|---|---|---|---|---|
| prose | 127.7 | 128.1 (+0.3%) | 126.3 (-1.0%) | 129.9 (+1.8%) |
| code | 163.9 | 166.3 (+1.5%) | 163.2 (-0.4%) | 164.8 (+0.5%) |
| agent | 132.2 | 132.2 (+0.0%) | 130.0 (-1.6%) | 131.5 (-0.5%) |
| edit | 251.3 | 251.5 (+0.1%) | 251.1 (-0.1%) | 250.3 (-0.4%) |

## Reading

1. **C0 0.7 stays.**
   - 0.8 is noise on every kind.
   - Code leans positive in all three rounds (+1.6%), but its interval spans 0 with n=18.
   - There is no case for changing it.
2. **TC_MIN_M 2 stays: confirmed.**
   - Raising the tensor-core threshold to 4 loses on agent in all three rounds (-2.0%, interval excludes 0).
   - Prose leans the same way (-1.2%; one round +0.1%).
   - The default adopted in 6e8da51 holds.
3. **Fills: mixed; neither setting dominates.**
   - Fills 2 gains on prose in all three rounds (+1.7%, interval excludes 0).
   - Fills 2 loses slightly on edits:
     - the pooled -0.5% interval just touches 0;
     - on identical-text edits it is -0.8%, winning only 3 of 43.
   - Code and agent are noise.
   - Mechanism: with 2 fills, the CPU pool runs about 19% more expert jobs per layer request (2.95–2.98 vs 2.44–2.52) and is busy about 7–10% longer (222–229 vs 202–211 µs). That suits long prose decodes and costs a little on short, cache-friendly edits.
   - The engine default (2, from 741fb8a) is therefore not overturned. The deployed qwen4-server flag (3) is not clearly worse either.
   - Changing the server flag would trade about +1.7% prose for about -0.5 to -0.8% edits; that is the user's call.
   - Decision (2026-12-17, the user): keep `--cpu-expert-fills 3` on the server.
4. **Caveat on identical-text wins.**
   - All three arms win fewer than half of the identical-text edits (11/46, 12/43, 3/43).
   - So base, which always ran first in its round, may carry a small position advantage, about 0.2–0.3% judging by c0 and tc4.
   - fills2's -0.8% is larger than that, but its pooled edit verdict is still noise.

## Consequence for the gate

No adopted default is overturned, so 6beed1e needs no code change before the gate. The gate compares 6beed1e's defaults against the
deployed 5e97ee6 server configuration.

Logs:
- logs/window17.out
- logs/window17-table.txt
- logs/w17-*.{serve.log,decode.json,edit.json}
