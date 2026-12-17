# window16b: confirmation of the window16 hit-rate levers on a wider set (2026-12-17)

Same binary and setup as window16 (agent/seppia-tune 1bac66a, `--cpu-experts 1-7 --cpu-expert-fills 3`, DFlash2). Three arms, 2 rounds,
seeds `w16b-r<round>` (identical prompts across arms of a round): base (per-token decay off), decay (per-token LFU decay on), all3
(decay + drafter codebooks on host + int4 drafter). Each run: bench.py decode+agent, a new decode set (12 prose and 6 code prompts of
512 tokens, 3 agent sessions of 8 turns with 120-token answers), and the 18 edit tasks. 16:34-17:02, nothing skipped; script audited.

## Identical text across arms

| kind | requests with identical text in all three arms |
|---|---|
| prose | 0/12 and 0/12 |
| code | 0/6 and 0/6 |
| agent | 0/24 and 0/24 |
| edit | 14/18 and 13/18 |

Free generation diverges early between arms (prose at char 65-415, agent answers at char 11-41: "which provides" vs "a command-line
parsing library"). Edits copy their source and stay mostly identical. So the identical-text comparison only works for edits; for prose, code
and agent the table below uses paired ratios over all requests, with a 95% interval.

## Results (both rounds, geomean of per-request ratios vs base, ± 1.96 standard errors)

| kind | n | decay | all3 |
|---|---|---|---|
| prose | 24 | +0.7% ± 0.8% | **+2.4% ± 1.2%** |
| code | 12 | +2.2% ± 3.5% | +1.2% ± 2.8% |
| agent | 48 | −2.4% ± 3.6% | −0.9% ± 2.8% |
| edit, identical text | 27 | +0.4% (wins 14/27) | **+1.7% (wins 22/27)** |
| edit, all | 36 | −0.2% ± 1.0% | +2.6% ± 1.9% |

bench.py (one request per kind, sum of rounds): decay code −1.2%, prose +4.8%, agent −1.7%; all3 code +2.2%, prose +7.1%, agent −2.7%.

## Conclusions

- **Per-token decay alone is neutral.** Every interval includes zero. The +2-5% decode gain in window16 came from single requests and
  did not hold up on the wider set. It does no measurable harm, and all3 builds on it.
- **all3 is a real but small gain**: prose +2.4% (interval excludes zero), edits +1.7% on identical-text tasks (22/27 wins), agent
  within noise. The gain over decay comes from the int4 drafter plus host codebooks (2 more cache slots, half the codebook bytes over PCIe).
- Single-request bench.py numbers swing by ±5% between arms that the wider set shows equal; don't use them to decide.
