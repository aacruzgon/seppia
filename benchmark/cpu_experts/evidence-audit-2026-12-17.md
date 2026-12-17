# Evidence audit: adopted CPU-path defaults that rested on single-request decode numbers (2026-12-17)

Prompted by window16b, where a +2-5% decode gain from single requests (window16, per-token LFU decay) vanished on a wider set
(12 prose + 6 code + 24 agent requests per round). bench.py's decode test sends one code and one prose prompt; repeating it in
more rounds repeats the same text, so it checks run-to-run noise but not prompt-to-prompt spread. With DFlash2 that spread is large
(acceptance depends on the text): two identical base runs differed by 4% on code in window16.

Rating: **recheck** = adopted on single-request DFlash2 decode numbers with a small effect; **low risk** = single prompt, but the
mechanism was measured directly (hit rate, nsys, bit-identical outputs) or the effect is large; **confirmed** = many tasks or prompts.

| change (commit) | default | evidence at adoption | rating |
|---|---|---|---|
| DFlash2 zero-draft cost c0 0.7 (abff725) | on | window12, bench.py decode, 3 rounds: prose +5.3%, code +1.2%; agent one session +1.6%; 3 edit tasks flat | **recheck** (small effect, one prose prompt, DFlash2) |
| TC down projection from width 2 (6e8da51) | on | DFlash2 code +3.3% single prompt, prose flat; window12 T arm (width 4) within noise | **recheck, low stakes**: kept for the better width-2/3 KL (4.0e-3 → 3.1e-3), not for speed |
| 2 PCIe fills by default (741fb8a) | 2 | night of 12-16, plain decode, bench.py, 3 rounds, `--cpu-experts 1-5` | **recheck for DFlash2**: every DFlash2 window since runs `--cpu-experts 1-7 --cpu-expert-fills 3`, so the default (2) is not what is measured |
| per-token LFU decay (86adc28) | on | window16, single requests | rechecked in window16b: **neutral**, kept (no harm, all3 builds on it) |
| decayed LFU 0.98 (6e14111) | on | plain decode, 3 rounds, one prompt per kind: +3.8%/+3.5%; hit rate 79.8 → 82.8%; ppl neutral | low risk (hit rate measured; plain decode repeats tightly: 95.6-96.4) |
| fill/GEMM overlap (3d21cce) | on | plain decode 2 rounds +2.7%/+2.0%; nsys MoE window 137.7 → 127.5 us; outputs bit-identical | low risk |
| next-layer prefetch 1 (dd1718b) | 1 | plain decode 2 rounds, hit rate 74.5 → 80%; 3-round full bench.py +7.5%/+6.7%; window12 pf2/pf3 with DFlash2 worse | low risk |
| verify graph split (2fff78a) | on | code +2.4-2.8% single prompt; nsys launch gap 300 → 18 us per round (~2%); bit-identical | low risk |
| tree verify off and step cost 0.3 with CPU experts (d09bd26) | on | single prompt per kind, old policy (tree, step cost 0.095) → new (no tree, 0.3): code 120.7 → 131.0, prose 84.0 → 106.8; tree verify cost 29-41 ms per round | low risk (large effect, cost measured) |
| suffix slow start with CPU experts (a3aa82c) | on | window8, 3 rounds: agent decode +27%, code +7%, 3 edit tasks about the same | low risk (large effect; mechanism = missed wide verifies, counted in spec_src) |
| wide verify sized by count (ce8f48a) | on | window15, 18 edit tasks x 2 rounds | **confirmed**; offline re-analysis on identical-text tasks: +5.5%, 27/29 wins (all tasks +6.4%) |
| int4 drafter + host codebooks (6beed1e) | on | window16b wide set, paired intervals | confirmed (prose +2.4% ± 1.2%, edits +1.7%), not yet built |
| equal prefill chunks (d44786c) | on | one prefill per size: 16K 4,384 → 4,765 tok/s, 32K 4,648 → 4,689 | low risk (mechanism: no short tail chunk), single run |

## Suggested rechecks (wider set, paired intervals, 2+ rounds)

1. **c0 0.7 vs 0.8** (largest adopted claim on one prose prompt): one A/B with `SEPPIA_DRAFT_C0_RATIO=0.8` vs default.
2. **Fills 2 vs 3 with DFlash2 and `--cpu-experts 1-7`**: the measured configuration differs from the default.
3. Optionally TC down from width 2 vs 4, only if a speed claim is needed; the KL gain already justifies it.

All three fit one window of 4 arms (default, `SEPPIA_DRAFT_C0_RATIO=0.8`, `--cpu-expert-fills 3`, `SEPPIA_MOE_DOWN_TC_MIN_M=4`) on window16b's harness, about 80 min for 2 rounds.
