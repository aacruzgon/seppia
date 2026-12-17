# Wide suffix verify policy with experts on the CPU: offline study (2026-12-17)

**Question:** When the hybrid DFlash2 + suffix drafter sends a wide verify, how should it decide between a wide verify and an ordinary drafter round, and how wide should the verify be?

**Method:**
- No GPU and no build.
- Measured costs come from window12's serve logs (`r4/logs`).
- Earlier window7/8 results (`r2/REPORT-df2.md`) supply the drafter-only baseline.
- A replay simulator runs the policy on known greedy outputs. It is built from Seppia's own code.

## 1. What the code does today (tree mode, the edit bench's path)

1. Each round, `HybridDFlash2::lookup_tree_wide` looks for the longest suffix match of the context in the history.
   - The history is the prompt plus everything generated.
   - The match must be at least 3 tokens long and is checked against up to 64 earlier positions.
   - It returns a continuation of up to 127 tokens (`count`).
2. A wide verify triggers when count ≥ 8 and either the match is at least 12 tokens long, or the window is at least 16 and the match at least 6.
3. Its size comes from the window `tree_wide_win_`:
   - The window starts at 8, which gives a 15-token verify.
   - It doubles after a fully accepted round, giving 31, 63, then 127.
   - It halves when fewer than half the tokens are accepted.
   - **It resets to 8 whenever a round is not wide**, which happens after every edit point.
4. The verify proposes the continuation padded to the bucket size: 15, 31, 63 or 127 tokens.

## 2. Measured costs

- **A wide round costs about 372–380 ms.**
  - Fitted from the 3 edit tasks over 122 requests: decode time ≈ n_wide·a + n_draft·C(7).
  - The per-token slope comes out ≈ 0 (−0.1 to −0.2 ms per proposed token).
  - The data can't separate size, because almost all wide verifies are 63 or 127 tokens.
- **A drafter round in the edits costs about 37 ms.**
  - From the window12 round-cost fit at k = 7: 11.5 + 3.6·7.
  - It emits about 6.3 tokens: 58 accepted + 11 bonus over 11 rounds on fnmatch.
  - That is about 170 tok/s, consistent with window8's DFlash2-without-suffix edits at 152–160 tok/s.
- **Size dependence, estimated from the routing trace (`traces/route-trunk5.srtr`).** Experts per layer that fall outside a 40-slot hot set, for a verify of M tokens:

  | M | 16 | 32 | 64 | 128 |
  |---|---|---|---|---|
  | missed experts | 24.5 | 38.8 | 58.7 | 81.7 |

  So a 127-token verify reads about 3.3× the expert weights of a 15-token one, not 8×.
- **Break-even:** a wide round pays only if it yields ≥ 0.37 s × 170 tok/s ≈ 60–65 tokens.
  - A fully accepted 127-token verify gives 128 tokens: about 340 tok/s.
  - A 15- or 31-token verify can never pay if it costs about the same as a 127. This is the climb the window makes after every reset.

## 3. Replay simulator (`widesim.py`)

- **What it copies:**
  - tier-1 `SuffixIndex` lookup and `pick_continuation` (`src/models/common/suffix.cpp`);
  - `lookup_tree_wide` and `on_wide_round` (`src/models/common/dflash2.cpp`).
- **Drafter rounds** are drawn from window12's edit acceptance-by-position profile (1.00 1.00 0.94 0.86 0.78 0.82 0.80). Each policy is scored as the mean over seeds, so the alignment luck of a single greedy run averages out.
- **Tokenizer:** the Qwen4 tokenizer rebuilt from the GGUF vocabulary and merges (`qwen4_tok.py`).
  - For fnmatch-rename and textwrap-const, the reconstructed outputs match the bench's completion-token counts exactly (1597, 1458).
  - shlex-typehints is within 2 tokens.
- **Calibration against measured decode tok/s:**

  | task | measured | sim, fixed-cost model | sim, miss-scaled model |
  |---|---|---|---|
  | fnmatch-rename | 203 | 173 | 207 |
  | shlex-typehints | 233 / 252 | 240 | 261 |
  | textwrap-const | 279 | 241 | 260 |

  - The simulator overcounts drafter rounds on fnmatch (about 19 against 11).
  - Each task is within about 15%.
- **Cost models:**
  - *fixed*: every wide round costs 372 ms.
  - *miss-scaled*: 60 ms + 4.2 ms × missed experts per layer. That gives 15 → 162, 31 → 221, 63 → 304, 127 → 400 ms; the mean is 372 at the measured size mix.
- **Wider task set (`tasks.py: wide_set`):** 116 synthetic edits on 30 stdlib files, 120–240 lines each.
  - Kinds: rename an identifier everywhere, change one constant, delete a function, insert a new 7-line helper, add a comment line.
  - The outputs are the files with the edit applied (median 1850 tokens).

## 4. Results (`eval-2.txt`, `eval-3.txt`; geometric-mean decode tok/s relative to today)

| rule | bench3, fixed | bench3, miss | 116 tasks, fixed | 116 tasks, miss | worst task, fixed / miss |
|---|---|---|---|---|---|
| today (window ladder, reset to 8) | 0 | 0 | 0 | 0 | — |
| cap at 63 / at 31 (first run, 23 ms drafter round) | ≈ −33% / −62% | ≈ −23% / −42% | | | |
| reset to 64 instead of 8 | +8.0% | +2.3% | +7.6% | +2.1% | |
| no reset | +2.3% | −1.0% | +3.6% | +1.2% | |
| no reset, start at 128 | +14.3% | +5.9% | +11.0% | +4.5% | −24% / −21% |
| **size by count: 127 if count ≥ 64, 63 if ≥ 32, else drafter** | **+32.1%** | **+11.8%** | **+27.4%** | **+9.9%** | **+6.1% / −9.0%** |
| 127 only (count ≥ 64) | +33.0% | +11.4% | +26.1% | +8.7% | +5.6% / −11.7% |
| hazard gate (127 while the request's misses per accepted token ≤ 1/60, else drafter) | +33.0% | +11.4% | +27.2% | +9.5% | −26% / −35% |
| expected-value rule (per-request geometric miss hazard) | +33.0% | +11.4% | +25.0% | +8.0% | −23% / −39% |

- **The gain comes from skipping the climb.**
  - Today, after each edit point the drafter takes over, the window resets to 8, and the next wide verifies are 15 → 31 → 63 before reaching 127.
  - Each of those costs nearly a full wide round.
  - Sizing by how much continuation the history actually has sends 127 straight away when the copy is long.
- **The adaptive rules (hazard, expected value) do as well on average but much worse on some tasks.** After a few misses they stop sending wide verifies on files that still have long copyable stretches.
- **Size-by-count is the robust choice:**
  - Under the fixed-cost model no task loses (worst +6.1%).
  - Under the miss-scaled model 7 of 116 lose, the worst being copy.py rename at −9% and tokenize.py rename at −4.7%.
- **Agent turns:** in window12 wide verifies triggered on only 1 of 25 agent requests per run. The trigger is unchanged, so the rule changes only the size of those rare rounds.

## 5. Candidate (agent/seppia-tune 23cb86d, not built)

- `SEPPIA_SUFFIX_WIDE_BY_COUNT` (off by default) switches the tree-mode size choice to `draft::wide_bucket_by_count`.
- The old ladder is now `draft::wide_bucket_by_window`, unchanged in behaviour. Both are constexpr in `suffix.h` and unit-tested in `tests/cpu/draft_suffix.cpp`.
- The `[seppia:perf]` line gains `spec_wide=<size>:rounds/accepted/ms`, the host time of each wide verify by size. Tested in `tests/cpu/engine_options.cpp`.
- One GPU window therefore gives both the A/B and the missing cost-by-size curve, which decides between the two cost models.
- Not covered: the non-tree path (`lookup_wide_suffix` with the AIMD window, used when tree verify is unavailable).

## 6. Proposed GPU window (`window14.sh`, ~25 min)

- 2 alternating rounds of {base, `SEPPIA_SUFFIX_WIDE_BY_COUNT=1`}.
- Each run:
  - bench.py decode + agent (regression check);
  - `edit_bench2.py`: the 3 original tasks plus 15 synthetic stdlib edits from 15 other files, 3 per kind, one greedy request each, with the response text saved.
- Because greedy runs repeat exactly, the second round only measures timing noise; the 18 distinct tasks carry the comparison.
- `wide_summary.py` prints per-task tok/s and the per-size wide costs.

**Decision rule:**
- Adopt the rule if the 18-task geometric mean improves by at least 3%, no task loses more than 10%, and decode/agent are within noise.
- Use `spec_wide` to refit the cost model and rerun the simulator on the 116-task set.

## 7. Correction after window14 (2026-12-17)

- This setup never uses the tree-mode path simulated above. With this DFlash2 checkpoint, `supports_tree_mode()` is false.
- The edits' wide verifies come from `lookup_wide_suffix` with the AIMD window and slow start, which does not reset on drafter rounds. So the SEPPIA_SUFFIX_WIDE_BY_COUNT knob was a no-op; see RESULTS-window14.md.
- window14's new `spec_wide` timings confirm the miss-scaled cost model (147 / 217 / 310 / 395 ms for 15 / 31 / 63 / 127 tokens).
- The rankings in §4 should be redone on the AIMD path.

## 8. AIMD path (the one these edits use), validated on window14 (2026-12-17)

- `widesim_aimd.py` replays `lookup_wide_suffix`, `SuffixAimd` with slow start, `WideVerifyPolicy` bucketing, the host-suffix probe and the probe-hit feedback.
- Costs are window14's measured `spec_wide` (147 / 217 / 310 / 395 ms) and 37 ms per drafter round.
- **Validation** against window14 base-r1, using the model's own saved outputs as truth:
  - wide rounds by size match exactly on 11 of 18 tasks, and within 1–2 rounds on the rest;
  - geomean 245.8 simulated against 244.8 tok/s measured; median per-task error 2.5%.

| rule (AIMD path) | w14 outputs r1 / r2 | 116 synthetic | worst task |
|---|---|---|---|
| today | 0 | 0 | — |
| keep the window, but only 63/127 buckets | −13.6% / −14.6% | −13.0% | −28% |
| window floor 64 | +1.4% / +1.2% | +1.9% | −10% |
| no slow start | −0.2% / −0.3% | +0.2% | −12% |
| size by count (probe the full 127, round down to a bucket) | +8.3% / +8.1% | +8.4% | −5.3% |
| **size by count only while the window is ≥ 16 (slow start still gates)** | **+8.4% / +8.3%** | **+9.1%** | **+0.4%** |
| same, 127-token verifies only | +9.0% / +8.9% | +9.8% | +0.4% |

**Candidate (agent/seppia-tune, after 1cac096, not built):**
- `SuffixAimd::set_size_by_count` is set from `SEPPIA_SUFFIX_WIDE_BY_COUNT`.
- `lookup_wide_suffix` then probes up to the full max and returns the continuation length.
- This applies only while `allows_fast()`: a fully accepted probe opened the window to 16, and misses have not halved it below 16. So the slow start that keeps agent turns safe is unchanged.
- Unit-tested in `tests/cpu/draft_suffix.cpp` (gate closed, open, closes again after a miss).
