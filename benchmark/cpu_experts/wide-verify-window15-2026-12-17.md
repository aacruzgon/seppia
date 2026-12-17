# window15: wide suffix verify sized by match length, on the AIMD path (2026-12-17 12:02–12:14)

**Setup:**
- Binary: agent/seppia-tune 5e97ee6, frozen as `seppia-tune-5e97ee6.bin` (sha256 8b8c917f…). It contains the regrow fixes 4692307 and 33d63b0.
- CPU experts on cores 1-7, 3 fills (`--cpu-expert-fills 3`), DFlash2 + suffix drafting.
- 2 alternating rounds of {base, `SEPPIA_SUFFIX_WIDE_BY_COUNT=1`}.
- Each run: bench.py decode + agent, then edit_bench2 (18 tasks).

**Tests before the window:**
- Passed: draft_suffix (with the new gate cases), engine_options, models_dflash2, serve_openai_spec, dflash2_kernels.
- Skipped: model_drafter (needs a model path).

## Edits (18 tasks)

| arm | geomean r1 | geomean r2 |
|---|---|---|
| base | 257.1 | 258.2 |
| count | 274.3 (+6.7%) | 279.1 (+8.1%) |

- The simulator predicted +8.4% / +8.3%.
- Per task, count vs base (mean of 2 runs) averages +7.8% and ranges from −3.1% (bisect.py:rename) to +39.9% (secrets.py:comment); 17 of 18 tasks gain.
- Wide verifies by size, count arm: almost all are 127 tokens (271–272 rounds, 107 accepted, 380 ms).
- In the base arm, 109–113 rounds per run were 15, 31 or 63 tokens.

## Decode and agent

| arm | code | prose | agent mean decode |
|---|---|---|---|
| base | 153.6 / 159.1 | 121.3 / 123.2 | 127.8 / 126.9 |
| count | 156.7 / 160.1 | 118.4 / 120.3 | 117.4 / 120.0 |

- Neither arm sent a wide verify on any decode or agent request (spec_src shows only drafter rounds). So the knob's decisions there were identical to base's.
- The lower agent mean comes from different outputs:
  - bench.py prepends a random `[session …]` nonce to every run, so even the two base runs differ (request 7: 120 vs 94 tokens);
  - the count runs' agent answers happened to be shorter (65–95 tokens against 94–120);
  - short answers have lower tok/s.
- Code is +1.6%. Prose's −2.4% is within the run-to-run spread for these requests.

## Decision

- The criteria are met:
  - the 18-task geomean is +6.7% / +8.1%, above the +3% bar;
  - the worst task is −3.1%, inside the −10% limit;
  - decode and agent are unaffected by construction.
- Default flipped: `SEPPIA_SUFFIX_WIDE_BY_COUNT` is on with `--cpu-experts`, set in `engine/live.cpp` next to slow start and tree-verify-off. Commit ce8f48a.

## Wide verify cost by size

The base arm measured 139 / 206 / 295 / 379 ms for 15 / 31 / 63 / 127 tokens. That is about 4–6% below window14's 147 / 217 / 310 / 395 on 37c9802; the regrow fixes are the likely cause (decode gets back slots after the kv-grow).
