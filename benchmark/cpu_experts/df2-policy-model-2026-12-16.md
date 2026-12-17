# DFlash2 draft policy on the current stack: round-cost model and plan (2026-12-16 evening)

Data: window9 (DFlash2 servers, 1 round each) and window10 (3 rounds). Build 6b3d94f = merge1 + 4-row CPU dot, before the TC-down change 6e8da51. Cores 1-5 or 1-7, fills 1–3, default DFlash2+suffix. Tools: `roundcost.py` (per-request perf lines, classified code/prose/agent/edit) and `shape.py` (spec_k/spec_pos, new telemetry).

## 1. Round cost by width

Per-class means of the drafter rounds (requests with only drafter rounds):

| class | drafts/round | accepted/draft | tokens/round | ms/round | tok/s |
|---|---|---|---|---|---|
| prose | 1.40 | 0.61 | 1.86 | 15.65 | 118.6 |
| agent (17–27k context) | 1.84 | 0.72 | 2.32 | 20.92 | 110.9 |
| code | 3.46 | 0.81 | 3.79 | 24.51 | 154.7 |

Reference: plain decode (no drafter), same stack, 9.8–9.9 ms per token (101–102 tok/s).

- **Per-request fits:** within a class, drafts per round barely vary from request to request, so the fits are ill-conditioned (C0 and c swing, c even negative for code). The usable fit is across classes at the same context length, prose vs code.
- **New stack:** **C(k) ≈ 9.6 + 4.3·k ms** for k drafts. At k = 0 that is 9.6 ms, which matches the plain decode step plus about 0.6 ms of drafter.
- **Old stack** (window8, b26115f): C(k) ≈ 10.3 + 5.3·k ms. merge1 lowered the per-draft cost c by about 1 ms.
- **Agent turns** sit above the line: C0 ≈ 13 ms at 17–27k tokens of context (attention and KV), with c ≈ 4.2 ms.

The per-draft cost is large: one extra verified token costs about 45% of a decode step. Each extra token brings new experts per layer, and with a 70% hit rate those are CPU jobs or PCIe fills.

## 1b. What the 4.3 ms per extra draft is made of

Source: the two nsys traces in r3/BOUND-cpu-kernels.md section 5.
- DFlash2 prose: 17.70 ms/round, 1.9 tokens/round, about 1.4 drafts/round; cores 1-7, fills 3.
- Plain decode: 11.86 ms/token; cores 1-5, fills 2.

Both traces are on the pre-merge1 stack and run under nsys, so read the split as shares, not exact ms.

The round difference is 17.70 − 11.86 = 5.84 ms. Take away the drafter's 0.61 ms, which is paid per round whatever k is. That leaves 5.23 ms over about 1.4 drafts: **about 3.7 ms per extra draft** under nsys.

| part of the extra cost per draft | ms/draft | share | what lowers it |
|---|---|---|---|
| expert misses: PCIe fills (+1.13) and wait on the CPU pool (+0.23) | 1.36 | 37% | fewer misses: higher hit rate (a bigger expert cache, e.g. from a smaller trunk), and residency that keeps the experts drafted tokens are likely to route to |
| GPU experts on VRAM hits (more distinct experts and tokens per layer) | 1.03 | 28% | expert kernel efficiency at width 2–4 (6e8da51, TC down from width 2, targets this) |
| per-token fixed work: GDN recurrent/commit, lm head/verify, publish, attention | 0.46 | 12% | little; it scales with tokens |
| host gaps / GPU idle | 0.54 | 15% | fewer launches per round (graph coverage of the verify path) |
| trunk dense GEMV + act/mix | 0.28 | 8% | already amortized: the weights are read once per round |

Confounds:
- The DFlash2 trace has fills 3 against fills 2 in the plain trace. Part of the +1.58 ms of fills is the third fill slot itself, so the misses share is an upper bound of about 37%.
- The GPU-expert share is a lower bound.

On the new stack (c ≈ 4.3 ms): about 1.4–1.6 ms of misses, about 1.2 ms of GPU expert compute, and about 1.5 ms of per-token work and host gaps.

### Rough miss count

- A verify round of w tokens touches about 8 experts per token per layer. Neighbouring tokens share some experts, so an extra token adds perhaps 4–6 new distinct experts per layer.
- At the 68–72% hit rate seen in window9, that is 1.2–1.8 misses per layer per extra token, or 50–70 per round over 40 layers.
- At about 37 us of stream time per filled expert, plus keep-1 CPU work that is mostly hidden, that is consistent with 1.4–1.6 ms.
- Misses scale with (1 − hit rate). Moving the hit rate from 70% to 80% removes about a third of them. That is about 0.5 ms per extra draft, roughly 12% of c, and a similar share of the miss part of C0 (fills are 25% of a plain decode step).

### Implications

- For the residency work, cache size counts twice for speculative decoding: in C0 (the decode step's own misses) and in c (the drafted tokens' misses).
- For the policy, r should be re-measured whenever the hit rate or the expert kernels change. The window12 arms do this for 6e8da51.

## 2. Mapping to the kernel's rule

`selector_walk_kernel`'s Bellman stop maximizes (1 + E_k) / (1 + (k−1)·r), with the k = 0 option at rate 1/c0. Here:
- E_k is the expected accepted drafts from the drafter's step probabilities, and the leading 1 is the bonus token.
- Costs are normalized to a 1-draft round.

From the cost model:
- **r = c / (C0 + c).**
  - Prose/code: 4.3 / 13.9 = 0.31.
  - Agent: 4.2 / 17.4 = 0.24.
  - Today's 0.3 is right for prose/code and a bit high for long-context agent turns.
- **c0 = C(0) / C(1).**
  - A 0-draft round in the spec loop is a decode step plus the drafter, about 10.4 ms, so c0 ≈ 0.69–0.75.
  - Today's 0.8 makes skipping slightly too rare. At c0 = 0.8 the drafter verifies one draft whenever its first-position probability is above about 0.25. At 0.7 the threshold is about 0.43.

Toy check with constant per-position probability p and C(k) = 9.6 + 4.3k:
- k = 0 beats k = 1 for p < 0.45.
- The best k is 1 for p = 0.5–0.7, 2 at 0.8, 3 at 0.9 and 6 at 0.95.

## 3. Prose: why the gap to 200 is not a policy problem

- **The ceiling:** at prose's per-draft acceptance (about 0.6), the best rate is (1 + 0.6) / C(1) = 1.6 / 13.9 ms ≈ 115 tok/s. That is 1 draft per round, with the best possible policy and a calibrated drafter. The measured 118 tok/s is already at this ceiling; adaptive length picks up the confident stretches.
- **What 200 tok/s would take:** 200 tok/s at k = 1 needs C(1) ≤ 8 ms. At k = 2 it needs 2.0–2.4 tokens per round in 10–12 ms. Both are below today's 9.6 ms base step alone.
- **What would help:** prose needs a cheaper base step (C0: trunk GEMV, fills, hit rate), a cheaper per-draft cost c (fewer new expert misses per extra token), or a better prose drafter.
- **What policy tuning can add:** about +2–4% on prose, by skipping drafts on low-confidence tokens (c0 = 0.7) and by r matched to the new TC-down costs.

## 4. Changes for tomorrow's A/B

### Code

09cea20 on agent/seppia-df3:
- `SEPPIA_DRAFT_C0_RATIO` (0–4, default 0.8) sets the kernel's zero-draft cost. It was a constant; now it can be A/B'd without a rebuild.
- The perf line adds two fields:
  - `spec_k=K:N`: drafter rounds by proposed length.
  - `spec_pos=passed/reached`: acceptance by draft position.
  - They give the width mix and the acceptance curve per request.
  - Caveat: suffix-override rounds are counted with the drafter's rounds. They are rare outside edits.

### Build

agent/seppia-tune contains:
- 09cea20;
- a merge of agent/seppia-verify (0ba01c7 and 6e8da51: TC down from width 2);
- seppia-bytes' b95b73d and c37d0be (the −1 hardening and the s8tc down prep fix), cherry-picked.

Everything merged cleanly. It is not built yet.

### window12.sh

About 25 minutes. Cores 1-7, fills 3, decode + agent + edit benches.
- 3 alternating rounds of four arms:
  - A: r 0.3, c0 0.8 (today's default);
  - B: r 0.3, c0 0.7;
  - C: r 0.2, c0 0.7;
  - D: r 0.45, c0 0.8.
- Run once:
  - L: long chains (r 0.02, c0 0). This gives acceptance by position without length selection, and C(k) at large k.
  - T: arm A with the old TC-down width 4. This isolates how 6e8da51 shifts C(2) and C(3).

### After the run

- Refit C(k) from the spec_k mixes; acceptance by position per class comes from L.
- Pick r and c0 globally, and per class if they differ by more than the round-to-round noise.
- If agent turns favour a lower r, the hint can scale r with context length later.
