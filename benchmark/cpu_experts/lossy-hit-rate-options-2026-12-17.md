# Lossy hit-rate options: short proposal for after the SB4/SH evals

Today (lossless):
- the expert cache holds 48–53 slots per layer on the 3070;
- misses are ~1.5 per token per layer in DFlash2 verify;
- misses (fills + CPU wait) are ~33% of a prose round.

| option | what changes | expected effect | quality risk | how to measure |
|---|---|---|---|---|
| **Lower-bit resident experts** (SH-style: VRAM copies in IQ3/IQ2, host and CPU path keep q4_k/q5_k) | ~2× the slots in the same VRAM (96 per layer) | misses −50% (cachesim: 1.50 → 0.77 per token-layer, DFlash2 greedy); about +12–15% prose/agent tok/s | the resident (hot) experts compute at lower precision, so outputs change | SB4/SH eval suites, ppl/KL vs q4_k, then the bench |
| **Cache-aware routing** | when a non-resident expert's router score is within ε of a resident one's, route to the resident one | misses −10 to −30% depending on ε | changes routing directly; small ε may be invisible in evals | KL per ε, eval suites |
| **4-bit trunk** (q4_k instead of q5_k dense) | ~300 MiB more cache, ~3.7 slots | misses −6%; trunk GEMV −20% bytes; about +4–6% | dense-layer precision | ppl/KL, evals |
| **bf16 router gates** (f32 `ffn_gate_inp`, 82 MiB) | 41 MiB more cache, 0.5 slot | ~+0.3% | routing ties flip rarely | KL |

**Recommendation:**
- Lower-bit resident experts is the only option above 10%.
- Evaluate it first on the SB4/SH eval set with the same protocol as the hybrid evals.
- Ship it only behind an explicit option, never as the lossless default.
