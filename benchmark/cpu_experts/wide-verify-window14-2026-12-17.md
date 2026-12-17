# window14: SEPPIA_SUFFIX_WIDE_BY_COUNT A/B (2026-12-17 09:52-10:05)

**Setup:**
- Binary: agent/seppia-tune 37c9802, frozen as `seppia-tune-37c9802.bin` (sha256 8cc59cd2…).
- CPU experts on cores 1-7, 3 fills (`--cpu-expert-fills 3`), DFlash2 + suffix drafting.
- 2 alternating rounds of {base, count}.
- Each run: bench.py decode + agent, then edit_bench2 (18 tasks; response texts saved in `logs/*.edit.json`).

**Tests before the window:**
- Passed: draft_suffix, engine_options, models_dflash2, serve_openai_spec, dflash2_kernels (L0).
- Skipped: model_drafter (needs a model path).

## Result: the knob is a no-op in this setup

| arm | 18-task geomean r1 / r2 (tok/s) | code / prose / agent (r1, r2) |
|---|---|---|
| base | 244.8 / 248.8 | 153.7/123.4/125.3, 156.8/121.4/124.9 |
| count | 244.4 / 253.3 | 155.0/119.8/124.7, 155.1/119.2/120.0 |

- Per task, count vs base averages +1.0%, ranging from −2.0% to +19.9%.
- The +19.9% is secrets.py:comment in count-r2, which happened to take a different round path (7 wide rounds instead of 11).
- Round paths also change between two runs of the same arm (heapq.py base-r1 249 vs base-r2 290). So the per-task spread is path luck, not the knob.

**Why it did nothing:**
- The count arm still sends 15- and 31-token wide verifies, which `wide_bucket_by_count` never returns.
- With this DFlash2 checkpoint, tree mode is off: `DFlash2::supports_tree_mode()` is false, and drafter rounds are chains of up to 7.
- So the hybrid takes `SuffixHybridMixin::wide_draft_tokens` → `lookup_wide_suffix`, sized by the AIMD window, and `WideVerifyPolicy` rounds that to 15/31/63/127. The tree-mode `lookup_tree_wide` that the study simulated and the knob changes is never called.
- That path differs from the one simulated in two ways:
  - with `--cpu-experts`, slow start begins the window at 8 (16 after a fully accepted probe);
  - the window does **not** reset on drafter rounds; it doubles at ≥ 3/4 accepted and halves below 1/2.

**Adoption criteria:** not met. The default stays off.

## First direct cost by size (spec_wide, all 4 runs agree within 1%)

| size | rounds per run | mean accepted | mean ms | tok/ms |
|---|---|---|---|---|
| 15 | 3–4 | 10.7–11.8 | 146–148 | 0.08 |
| 31 | 60–66 | 27.0–27.3 | 217 | 0.13 |
| 63 | 44–48 | 47.0–49.4 | 309–311 | 0.155 |
| 127 | 220–221 | 113.7–115.3 | 394–395 | 0.29 |

- Drafter rounds in these edits run about 0.17 tok/ms (6.3 tokens per ~37 ms).
- So 15-, 31- and 63-token wide verifies all run below the drafter, and only 127 beats it.
- The study's miss-scaled cost model predicted 162 / 221 / 304 / 400 ms; measured is 147 / 217 / 310 / 395. That model is confirmed, and the fixed-cost model is ruled out.
- In base-r1, the 117 rounds of size 15–63 took 29.7 s of the edits' decode time and gave about 4,200 tokens (141 tok/s).

## Next

- Re-target the study at the AIMD path: replay `lookup_wide_suffix`, slow start and `WideVerifyPolicy` with the measured costs.
- Validate against window14's 18 tasks. Their outputs are now saved, so the simulator's truth is the model's actual output.
- Then move the size rule into `lookup_wide_suffix`, or the knob's equivalent there.
