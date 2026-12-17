# Lever 4 (per-draft cost c): offline evidence (2026-12-17)

**Question:** how much of the cost of each extra drafted token is the GPU expert kernels at widths 2–4, and how much is new expert misses? Can either be cut without better prediction or a higher hit rate?

## Where the marginal cost goes

**Data:** nsys, DFlash2 prose, `r2/nsys/df2-new-prose.sqlite` (older stack). Every main-stream kernel between a layer's resident-expert up-GEMM and its collect is attributed to the verify width, read off the up kernel's gridY = 8 × tokens. Output in `kernels-by-width.txt`.

| width | calls | up (hits) | down | GPU expert total | collect (CPU wait) | fill | publish→collect window |
|---|---|---|---|---|---|---|---|
| 2 | 1692 | 36.5 | 30.5 | 67.0 | 11.0 | 97.1 | 172 µs |
| 3 | 492 | 42.7 | 38.0 | 80.7 | 55.7 | 155.8 | 289 µs |
| 4 | 60 | 48.9 | 32.7 (kquant s8 down) | 81.6 | 63.6 | 202.8 | 354 µs |
| 5 | 12 | 57.0 | 37.1 | 94.1 | 120.0 | 200.9 | 460 µs |

- Each extra token adds 65–117 µs per layer to the MoE window, about 4 ms per draft over 40 layers (under nsys).
- **The GPU expert kernels are +7 to +14 µs per layer of that, about 8–13% of c.** The up-GEMM grows +6.2 µs per token.
- The rest is fills (+50 to +60 µs) and CPU wait (+10 to +45 µs), i.e. misses. That is about 85–90% of c.

## The miss part, by row and residency rule

**Data:** route traces with verify-row boundaries, seppia-prefill `logs/xpred/df2v2-route.srtr` (greedy decode bench, 389 rounds) and `df2bv2-route.srtr` (sampled + agent, 1741 rounds). Output in `rowmiss-1.txt`.

- **New experts per layer added by row j:** 8, then 4.5, 3.8, 3.5, 3.2, 2.9 for the following rows.
- **Distinct experts per layer:** 12.5 at width 2, 16 at 3, 20 at 4, 23–24 at 5.
- **Misses per round:** 172–190 (46-slot decayed LFU, fills ≤ 3).
  - 36% are first needed by row 0.
  - 44–48% by a row that was kept.
  - **16–20% are needed only by rows that were then rejected.** That is the waste a drafted token can cause; the draft-length policy (r) already prices it in.
- **Residency rules that weight experts by row acceptance do not help:**

  | rule | miss cost, df2v2 | miss cost, df2bv2 |
  |---|---|---|
  | count every row (today) | 12.43 | 11.46 ms/round |
  | count only kept rows | 12.64 | 11.71 |
  | weight row j by P(kept) | 12.45 | 11.50 |

  Rows that get rejected still predict the next round's experts.

## Conclusion

- **The kernel part of lever 4 is small:** at most ~0.3 ms per draft even if the marginal kernel cost halved, about +2% prose and +2–3% agent.
- The up-GEMM's marginal cost (+6.2 µs per token per layer) is about what reading 1–2 more resident experts costs, so there is little left to win at widths 2–4.
- **The miss part (85–90% of c) is the same bytes as levers 1a and 2.** In-window miss bytes cross host DRAM whichever path takes them (FILLS §2), so only a higher hit rate or better prediction lowers it. Acceptance-weighted residency was the one rule specific to lever 4, and it is a no-gain.
- **Recommendation:**
  - Fold lever 4 into lever 2.
  - Don't spend kernel work on widths 2–4.
  - A 2-minute nsys trace on agent/seppia-tune (which has TC down from width 2 and merge1) would confirm the kernel share is smaller still. It is optional and only after the gate rerun and sweep.
