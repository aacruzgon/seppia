# Prose and agent toward 200 tok/s: levers ranked by expected throughput (2026-12-17)

## Baseline

| | tok/s (window12 arm B, c0 0.7) | tokens per round | ms per round |
|---|---|---|---|
| prose | 124.7 | 1.87 | 15.0 |
| agent | 122.2 | 2.35 | 19.3 |

- Code is 155 tok/s and edits 275 tok/s (window15).
- 200 tok/s needs ×1.60 on prose and ×1.64 on agent.
- Same acceptance would need prose rounds of 9.4 ms and agent rounds of 11.8 ms.
- Same round cost would need 3.0 tokens per round on prose and 3.9 on agent.

## Where a prose round goes

Shares from the nsys round breakdown (BOUND-cpu-kernels.md §5), scaled to the 15.0 ms round:

| part | ms | share |
|---|---|---|
| PCIe fills (SM copy, blocks the stream) | 4.0 | 27% |
| trunk dense GEMV | 2.9 | 19% |
| GPU experts on VRAM hits | 2.7 | 18% |
| trunk act / mix / router / hc combine | 2.1 | 14% |
| GPU idle (host gaps) | 1.3 | 9% |
| CPU pool wait | 0.9 | 6% |
| GDN, head, drafter, publish, attention | 2.4 | 16% |

Agent rounds are C0 ≈ 13 ms plus 1.95 drafts × c ≈ 4.0 ms (window12 refit). About 40% of an agent round therefore scales with the number of drafts, against about 25% for prose.

## Ranked levers

Estimates hold acceptance fixed unless stated, and give the gain if the lever is fully realised (realistic gain in brackets). Rows 1a–1c and 2 act on the same miss bytes and do not add.

- **Correction (after seppia-prefill's PREDICT-PLAN / FILLS bounds):** the first version had "fills off the critical path, +36% if all hidden".
  - Fills are not mostly stream time that scheduling can hide. Inside a layer's window the miss bytes must cross host DRAM, and the 2+-miss layers already run at that bound.
  - Moving bytes out of the window needs speculation, so lever 1 is mainly a prediction lever with a small scheduling remainder.

| # | lever | what it removes | prose | agent |
|---|---|---|---|---|
| 1a | **Better next-layer prediction at today's copy budget:** 1 prefetch per layer, no extra DRAM traffic (seppia-prefill idea 2; the **2a fold** measured 2026-12-17). | Misses per layer: x 1.260 → fold 1.073 → y 1.041 → oracle 0.847, 46 slots. The fold closes 45% of the x→oracle gap, ~7.3 fewer misses per token, with fixed gates (32 KB per layer) plus the existing router GEMV. Caveat: its copy window is only L+1's attention. | Fold: +3.5–6% plain before its own cost (~13 µs per layer); ceiling 8–14% (oracle) | similar, scaled by misses per round |
| 1b | **Extra predicted copies** (draft-based, in idle PCIe) | Closed by seppia-prefill: extra copies take DRAM from fills and CPU experts in the verify window | ≤ +2% | ≤ +2% |
| 1c | **Scheduling only** (copies already known, issued earlier or overlapped better) | Fill/GEMM overlap is done (3d21cce: +2–2.7% plain, ~+1% DFlash2). In 2+-miss layers the MoE window is at the host-DRAM bound. What is left: ~10 µs per layer of overlap ceiling in 1-pull layers, plus the unexplained 4–10 µs per layer the prefetch copy adds to attention (FILLS §8.2). | +1.5–3.5% | +1–3% |
| 2 | **Higher expert hit rate** (measured offline, lever2/RESULTS.md) | OPT ceiling is −32 to −36% misses at 48 slots, but that is future knowledge (= 1a). Lossless policy changes: LFU decay per token (−6% DFlash2 greedy, −0.4% sampled) and per-layer slot counts (−2 to −3% cross-validated). VRAM: 1 slot/layer = 80 MiB = −1.6–1.7% misses; movable lossless VRAM ≈ 490–540 MiB (drafter codebooks to host, int4 drafter, pruned-unembed index). | policy +1–3%; VRAM +3–4% if the drafter and head keep their speed | same |
| 3 | **Prose drafter acceptance:** prose's first position is accepted 0.57 of the time, agent's 0.70, code's 0.80 (window12 L-long). | Lifting prose to 0.70 at today's costs gives the policy about 2.2 tokens per round instead of 1.87. | +12–15% | (agent is already at 0.70) |
| 4 | **Per-draft cost c** (measured, lever4/RESULTS.md) | Per extra token the MoE window grows 65–117 µs per layer. GPU expert kernels are only +7–14 µs of it (8–13% of c), and the up-GEMM margin is already about two resident experts' reads. The rest is misses (the same bytes as 1a/2). Acceptance-weighted residency gives no gain (offline, two traces). | kernels ≤ +2% | kernels ≤ +2–3%; the miss part belongs to lever 2 |
| 5 | **Trunk act / mix / router / hc combine fusion** | 2.1 ms of mostly element-wise and launch-bound work per round. Halving it is −1 ms. | +7% | +5% |
| 6 | **Host gaps:** graph coverage of the remaining eager launches and the per-round host round-trip. | 1.3 ms idle per round; half of it is −0.65 ms. The verify split took part of this (+2.4–2.8% on code). | +4–9% | +3–7% |
| 7 | **Trunk dense GEMV bandwidth:** a roofline check of the trunk5 GEMVs, or a lower-bit trunk. | 2.9 ms per round. 20% fewer bytes or better bandwidth use is −0.6 ms. | +4% | +3% |
| 8 | **CPU pool wait** | 0.9 ms; the pool is DRAM-bound in its window (window13), so little is left. | ≤ +3% | ≤ +3% |
| 9 | **Draft policy** | Done: c0 0.7, r 0.3, and the wide-verify sizing for edits. | ≤ +2% | ≤ +2% |

## Reading

- **Expert misses (rows 1–2) are the only lever big enough on its own to move prose and agent by double digits.** Fills are a quarter of every round, and on agent they grow with the verify width.
- **Engine-only budget for a prose round** (15.0 ms; 200 tok/s at the same acceptance needs 9.4 ms):

  | lever | realistic | optimistic |
  |---|---|---|
  | next-layer prediction (1a) | −0.6 | −2.1 ms (oracle) |
  | scheduling remainder (1c) | −0.3 | −0.5 |
  | hit rate (2): policy + movable VRAM | −0.6 | −1.0 |
  | act/mix fusion (5) | −1.0 | −1.0 |
  | host gaps (6) | −0.65 | −1.3 |
  | trunk GEMV (7) | −0.6 | −0.6 |
  | GPU expert kernels at widths 2–4 (4, measured margin) | −0.2 | −0.3 |

  - That is −4.0 ms (realistic) to −6.8 ms (optimistic).
  - An 11.0 ms round gives ≈ 170 tok/s; 8.2 ms gives ≈ 228 tok/s.
  - **Engine-only prose realistically lands around 170–175 tok/s.** 200 needs the optimistic end of prediction and host gaps, or a better drafter.
- **A better prose drafter (row 3)** is the margin: about +12–15% on top of whatever the engine reaches.
- **Agent** has the same budget on 19.3 ms (11.8 ms needed). Because 40% of an agent round scales with drafts, the per-draft levers (rows 1, 2 and 4 act on misses and expert work in c) count more there than on prose.
