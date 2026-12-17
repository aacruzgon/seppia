# CPU experts: 4-row grouped dot and the CPU/PCIe split (2026-12-16)

Model: Qwen4-35B-A3B UD-Q4_K_XL trunk5. GPU: RTX 3070 8 GB. CPU: Ryzen 7 5800X (8 cores, 16 threads).
Build: 6b3d94f, which is merge1 (f50e9a9) plus the 4-row grouped CPU dot (87d5ee7 cherry-picked).
Server flags: `--kv-host-budget 6gb`. DFlash2 runs use the default DFlash2+suffix drafter.
Benchmarks: bench.py decode (code and prose) and agent turns; window10 adds the edit bench.

## Expert formats in trunk5

| tensor | q4_K layers | q5_K layers | q6_K layers |
|---|---|---|---|
| ffn_gate/up_exps | 24 | 17 | 0 |
| ffn_down_exps | 0 | 17 | 24 |

Only q4_K and IQ4_XS repack into s8tc 16x256 tiles. So every down projection, and gate/up on 17 layers, reach the CPU as row-major rows.

## Kernel: 4-row grouped dot

`dot_group` computes 4 output rows per call for row-major q4_K/q5_K/q6_K/IQ4_XS weights. It shares the per-block AVX2 bodies with the single-row path and does one 4-way horizontal sum. The pool uses it for row-major gate/up and down, in units of 4 rows. The tiled (s8tc) kernels are unchanged.

Single core, hot cache, row kernel → 4-row group:

- down q5_K: 62.7 → 48.2 us (1 token), 90.6 → 69.8 us (2 tokens); equal at 4–8 tokens.
- down q6_K: 51.8 → 41.7, 67.2 → 50.4, 125 → 99.5, 252 → 197 us (1/2/4/8 tokens).
- down IQ4_XS: 54.4 → 41.3 us.
- gate/up q5_K: −3% at 1–2 tokens, +4–7% at 4–8 tokens (2-token passes against the row kernel's 4).

Pool, hot experts, 7 threads (q4_K tiled gate/up, q5_K down):

| experts × tokens | before (us) | after (us) |
|---|---|---|
| 1 × 1 | 27.6 | 22.9 |
| 4 × 1/4 | 33.5 | 21.3 |
| 6 × 2/8 | 43.9 | 30.3 |

Cold experts stay DRAM-bound: 0 to −10%.

Thread scaling, with the producer thread pinned off the pool cores: 129 → 65 → 33 → 28.5 → 24.6 → 21.4 us for 1 to 7 threads. The earlier "4-thread ceiling" came from an unpinned producer thread and a busy machine.

## window9: fills × cores, one round each

Agent decode (tok/s):

| config | fills 0 | fills 1 | fills 2 | fills 3 |
|---|---|---|---|---|
| plain decode, cores 1-5 | 92.0 | 100.1 | 100.8 | 100.1 |
| plain decode, cores 1-7 | 92.4 | 101.4 | 102.1 | 100.7 |
| DFlash2, cores 1-5 | — | 119.0 | 120.8 | 120.7 |
| DFlash2, cores 1-7 | — | 117.3 | 121.6 | 116.3 |

Code / prose decode (tok/s):
- plain decode: about 101–102 / 106–108 at fills 1–3; 93–95 / 99 at fills 0.
- DFlash2: code 140–152 at fills 1 and 151–161 at fills 2–3; prose 117–122.

Pool time per layer request:
- plain decode: 91–109 us at fills 1–3; 138–141 us at fills 0.
- DFlash2: 255–267 us at fills 2–3; 290–300 us at fills 1.

Confining the server's non-pool threads to cores 0,8 (taskset): +1–3%, within noise.

## window10: DFlash2 confirmation, 3 alternating rounds

Mean, with min–max in brackets. merge1 is f50e9a9 without the 4-row kernel, one run in round 2.

| config | code tok/s | prose tok/s | agent decode tok/s | edit fnmatch | edit shlex | edit textwrap | CPU jobs/req | pool busy us/req |
|---|---|---|---|---|---|---|---|---|
| cores 1-7, fills 3 | 159.0 [156.1–162.0] | 118.1 [116.8–120.2] | 116.0 [112.6–121.2] | 203.7 | 233.1 | 277.8 | 3.7 | 299 [291–305] |
| cores 1-7, fills 2 | 152.0 [143.1–157.9] | 117.6 [115.6–121.1] | 119.6 [117.7–121.3] | 201.9 | 232.2 | 275.7 | 4.2 | 317 [305–329] |
| cores 1-5, fills 3 | 158.2 [152.9–162.6] | 119.3 [115.4–122.1] | 114.9 [111.1–121.7] | 203.4 | 239.2 | 278.5 | 3.6 | 291 [266–310] |
| merge1, cores 1-7, fills 3 | 155.6 | 115.6 | 122.9 | 203.5 | 232.4 | 278.3 | 3.6 | 294 |

## Conclusions

- **Fills:** any PCIe fills beat none (plain decode +9%). Between fills 1, 2 and 3, plain decode ties.
- **DFlash2 split:** fills 1 is worst. Fills 2 and 3, and cores 1-5 vs 1-7, tie within the round-to-round spread.
  - Keep the defaults: fills 2 for plain decode; cores 1-7, fills 3 for DFlash2.
  - Fills 2 hands the pool more work (4.2 against 3.7 jobs per request) for no gain.
- **Cores:** cores 1-5 match 1-7. Two cores could go to something else; nothing else uses them today.
- **The kernel in the server:**
  - merge1 alone and 6b3d94f are within noise: pool busy 294 against 291 us per request in round 2, and decode within ±2%.
  - In the server the pool's work is mostly cold experts, which are DRAM-bound. So the 20–30% hot-path gain doesn't show in end-to-end throughput.
  - It is a gain for repeated hot experts, such as longer verify rounds.
- **Gain over window8:** DFlash2 throughput rose about 11–14% over window8 (b26115f: code 133.5, prose 106.1, agent 102.4). That gain comes from merge1, not from this kernel.

## Notes

- **Graph capture failures:**
  - On merge1-based builds (f50e9a9 and 6b3d94f), DFlash2 servers sometimes log `spec_graph=ON(replays=N,partial=cudaErrorMemoryAllocation)` late in agent turns, with VRAM at 7.65–7.67 of 7.68 GiB.
  - Frequency: window9 in 4 of 9 DFlash2 servers; window10 in 4 of 10.
  - window8 (b26115f, before merge1) had none in 9 servers.
  - Part of those verifies run outside the CUDA graph. Reported to the merge1 owner.
- **Index -1 in tiled down:**
  - The m>1 handoff gives CPU-handled entries index −1 (3eaeb2a).
  - `s8tc_prep_down_kernel` mishandled it, but only s8tc (tiled) down weights reach that kernel.
  - trunk5 has none, so these results are unaffected. The fix is on the merge1 owner's branch.
