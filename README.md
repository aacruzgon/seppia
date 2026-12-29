# Qwen4-35B-A3B on one consumer PC: an RTX 3070 with 8 GB and a Ryzen 7 5800X

This repository is an unofficial fork of [Seppia](https://github.com/sfumato-ai/seppia), the C++20 and CUDA inference
engine by sfumato-ai. It is changed to run one model, Qwen4-35B-A3B, on one desktop PC with an 8 GB graphics card.
It is not affiliated with or endorsed by sfumato-ai, and it is not an official Seppia release. The upstream README is
kept in [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md), with only its relative links adjusted for the new
location.

All figures below come from the results site,
[aacruzgon.github.io/qwen4-rtx3070-bench](https://aacruzgon.github.io/qwen4-rtx3070-bench/), which works each one out
from the raw benchmark records. Two terms are used throughout:

- **Decode speed** is how fast the answer is written, in tokens per second (tok/s): the answer tokens after the first
  one, divided by the time from the first answer token to the last. Reading the prompt is not included. A token is
  about 3/4 of an English word.
- **Prefill speed** is how fast the prompt is read: prompt tokens divided by the time to the first answer token.

## Long context: the deployed build reads and answers prompts of up to 1 million tokens

These runs test the deployed build on prompts from 16K to 1M tokens, with and without drafting. In drafting, a small
helper model, the drafter, guesses the next few tokens, and the full model checks them all in one pass.

- **Build:** c5307b8 (SHA-256 prefix ec0bc574), the build the server runs now (the *deployed build*).
- **Model file:** S5 (`UD-Q4_K_XL-trunk5`, see [Quantization](#quantization-a-5-bit-trunk)).
- **Drafting:** off (no drafter) or on (DFlash2 with suffix drafting, as deployed; see
  [Drafting](#drafting-and-speculative-verify)).
- **Context setting:** `--ctx auto` (391,456 tokens) for prompts up to 388K; `--ctx 1048576` for 512K to 1M, and for a
  second run of 256K.
- **Prompts:** two kinds, code and prose, at each size. Each prompt hides a word, and the model found the hidden word
  in all 132 requests. After reading each prompt, the server wrote two answers of 1,024 tokens each.
- **Rounds:** 3, run on 2026-12-26 and 2026-12-27 on a quiet machine (no other work ran beside the requests).
- **Each cell:** the mean of the 3 rounds, ± the half-width of its 95% interval (Student's t over the rounds).
- **Change:** decode speed with drafting against without it. "Unclear" means the change does not meet the gain rule:
  every round must change in the same direction, and the 95% interval over the rounds must exclude zero.

### Decode speed (tok/s) as the context grows

| Prompt size | Context setting | Code, no drafter | Code, drafting | Change | Prose, no drafter | Prose, drafting | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| 16K | 391,456 | 103.4 ± 0.3 | 156.3 ± 7.2 | +51.2% | 111.8 ± 1.3 | 128.9 ± 9.4 | +15.3% |
| 64K | 391,456 | 102.1 ± 1.6 | 156.2 ± 10.4 | +53.0% | 110.1 ± 0.6 | 124.6 ± 2.3 | +13.2% |
| 128K | 391,456 | 100.2 ± 0.4 | 149.7 ± 6.1 | +49.4% | 109.1 ± 2.7 | 126.4 ± 3.9 | +15.8% |
| 192K | 391,456 | 98.5 ± 1.1 | 129.8 ± 9.1 | +31.8% | 106.5 ± 1.7 | 117.0 ± 1.9 | +9.9% |
| 256K | 391,456 | 95.1 ± 0.2 | 122.6 ± 15.5 | +28.7% | 106.2 ± 2.1 | 117.3 ± 1.9 | +10.4% |
| 320K | 391,456 | 94.5 ± 2.8 | 125.6 ± 18.7 | +32.8% | 103.9 ± 0.9 | 111.7 ± 6.2 | +7.5% |
| 388K | 391,456 | 92.9 ± 2.1 | 124.9 ± 3.0 | +34.4% | 102.2 ± 2.1 | 106.1 ± 17.6 | +3.7% (unclear) |
| 256K, again | 1,048,576 | 95.9 ± 0.2 | 128.2 ± 31.4 | +33.3% | 106.3 ± 2.2 | 116.8 ± 7.8 | +9.8% |
| 512K | 1,048,576 | 88.6 ± 2.1 | 110.3 ± 8.6 | +24.5% | 95.1 ± 3.5 | 98.4 ± 4.5 | +3.5% (unclear) |
| 768K | 1,048,576 | 76.8 ± 2.6 | 88.2 ± 11.1 | +14.8% (unclear) | 82.9 ± 5.2 | 81.4 ± 5.9 | −1.9% (unclear) |
| 1M | 1,048,576 | 71.6 ± 2.0 | 80.7 ± 13.9 | +12.5% (unclear) | 77.7 ± 2.0 | 73.6 ± 9.0 | −5.4% (unclear) |

### Prefill speed (tok/s) and time to the first answer token

These are the same runs, and each cell is again the mean of 3 rounds; the site gives the intervals. The time to the
first token is the wait before the answer starts, with drafting on.

| Prompt size | Prompt tokens, code / prose | Code, no drafter | Code, drafting | Prose, no drafter | Prose, drafting | First token, code / prose (s) |
|---|---|---:|---:|---:|---:|---:|
| 16K | 16,404 / 16,390 | 4,554 | 4,446 | 4,702 | 4,594 | 3.7 / 3.6 |
| 64K | 65,556 / 65,417 | 4,789 | 4,704 | 4,715 | 4,627 | 13.9 / 14.1 |
| 128K | 131,009 / 131,085 | 4,492 | 4,420 | 4,456 | 4,367 | 29.6 / 30.0 |
| 192K | 196,619 / 196,623 | 4,320 | 4,240 | 4,247 | 4,169 | 46.4 / 47.2 |
| 256K | 262,065 / 262,164 | 4,162 | 4,080 | 4,085 | 3,997 | 64.2 / 65.6 |
| 320K | 327,644 / 327,688 | 4,022 | 3,929 | 3,923 | 3,812 | 83.4 / 86.0 |
| 388K | 388,001 / 388,014 | 3,892 | 3,782 | 3,843 | 3,750 | 102.6 / 103.5 |
| 256K, again | 262,065 / 262,164 | 4,175 | 4,088 | 4,041 | 3,997 | 64.1 / 65.6 |
| 512K | 524,299 / 524,259 | 3,676 | 3,630 | 3,535 | 3,521 | 144.4 / 148.9 |
| 768K | 786,370 / 786,305 | 3,242 | 3,230 | 3,132 | 3,128 | 243.5 / 251.4 |
| 1M | 1,043,903 / 1,044,010 | 2,958 | 2,956 | 2,905 | 2,899 | 353.2 / 360.1 |

The same benchmark ran five tasks of RULER (a long-context test with 13 tasks), 3 samples each, at 16K, 64K, 128K, 256K,
512K and 1M. Every task scored 100% at every size except one task at 512K, which scored 93.3%. At 512K the five tasks
together scored 98.7%.

For comparison, Seppia v0.7.0, the release this fork starts from, could not read a 256K prompt on this card. Depending
on its settings, it ran out of GPU memory or refused the prompt as longer than its context (see
[Before and after](#before-and-after-v070-as-first-run-here-against-the-deployed-build)).

## The goal: use all of a consumer PC to run a 35B model well

Qwen4-35B-A3B is a mixture-of-experts (MoE) model: each of its 40 layers has 256 small expert networks, and each token
uses 8 of them. The experts hold most of the 35B weights. They do not fit in the 8 GB of the graphics card, so most of
the model lives in the PC's main memory (RAM).

The goal of this fork is to make the engine use every part of one ordinary desktop PC at the same time: the GPU, the
CPU cores, the RAM and the PCIe link between them. With that, Qwen4-35B-A3B runs at the speeds shown in this README on this PC, and it
keeps working with contexts up to 1 million tokens. The work covers GPU kernels, a CPU path for the experts, the
copies over PCIe, how the 8 GB of VRAM is shared, the model file, drafting, prompt reading, and the hardware and
system settings. [How it gets there](#how-it-gets-there-the-techniques) lists each of them.

## The machine: one desktop PC

Each figure says what kind of number it is: **rated** (the part's specification), **configured** (what the BIOS,
driver or OS set), **measured** (our benchmark on this PC), **derived** (worked out from other figures), **expected**
(assumed by the reports, not read from the hardware) or **planned** (not done yet). A blank kind is a fact about the
part itself.

| Part | Item | Value | Kind |
|---|---|---|---|
| GPU | Model | NVIDIA GeForce RTX 3070 (Ampere GA104, sm_86): 46 SMs (streaming multiprocessors), 4 MiB L2 | |
| GPU | VRAM | 8 GB GDDR6 on a 256-bit bus | rated |
| GPU | Firmware and driver | VBIOS 94.04.3A.40.DB; driver 620.70.10 (open kernel module); CUDA 13.5 | configured |
| GPU | Power limit | 270 W (the default and the maximum) | configured |
| GPU | Clocks, maximum | 2100 MHz SM, 7001 MHz memory | rated |
| GPU | Clocks during decode | P2 state (the clock state the driver uses during CUDA work): about 1935 MHz SM, 6801 MHz memory, 149–181 W, 51–55 °C | measured |
| GPU | VRAM bandwidth, specification | 448.06 GB/s (P0, 7001 MHz) | rated |
| GPU | VRAM bandwidth at the decode clock | 435.26 GB/s (P2, 6801 MHz) | derived |
| GPU | VRAM bandwidth, achieved | 422.7 GB/s streaming read; 405.4 GB/s read+write copy (1 GiB) | measured |
| PCIe | Link | PCIe 4.0 x16, running at 16 GT/s x16 | configured |
| PCIe | Link bandwidth | 31.5 GB/s per direction | rated |
| PCIe | Copies, benchmark (256 MiB) | 26.3 GB/s host to GPU, 26.4 GB/s GPU to host (pinned); 44.2 GB/s both ways; 20.5 GB/s pageable | measured |
| PCIe | Copies in the running server | 23.7 GB/s, implied by an 82 µs copy per expert (1.9–2.3 MB) | derived |
| CPU | Model | AMD Ryzen 7 5800X (Zen 3): 8 cores, 16 threads, 512 KiB L2 per core, 32 MiB L3, AVX2 (no AVX-512) | |
| CPU | Clocks and power, specification | base 3.8 GHz, boost up to 4.7 GHz, 105 W TDP | rated |
| CPU | Frequency control | amd-pstate-epp driver, governor powersave, EPP performance, boost on; maximum 4851 MHz | configured |
| CPU | Clock under the model's load | 4.49–4.53 GHz (mean of the per-sample highest clock among cores 1–7); Tctl mean 68.7–72.8 °C (max 76.8) | measured |
| RAM | Modules | 64 GB: 2 × 32 GB Lexar LD4AU032G-3200ST (dual rank), one per channel, dual channel | |
| RAM | Speed and timings | DDR4-3200, JEDEC CL22-22-22-52 at 1.2 V, no XMP | configured |
| RAM | Infinity Fabric | FCLK 1600 MHz, 1:1 with the memory clock | expected |
| RAM | Bandwidth, specification | 51.2 GB/s (2 channels × 8 B × 3200 MT/s) | rated |
| RAM | Bandwidth and latency, achieved | 40.5 GB/s read (5 threads; 12.2 with 1); 28.6 GB/s triad (1 thread); about 83–86 ns at 256 MiB to 1 GiB | measured |
| RAM | Timing change scheduled for 2026-12-21 | CL18-20-20-40, tRFC 640, 1.35 V, FCLK 1600 | planned, not yet made |
| Board and OS | Motherboard | ASRock B550AM Gaming, BIOS P10.43A (2025-10-03) | configured |
| Board and OS | Operating system | Debian 13, Linux 6.12.121 | configured |

Notes on these figures:

- During CUDA work the driver holds the card in the P2 state, whose memory clock (6801 MHz) is below the 7001 MHz
  maximum. The achieved VRAM read is 97.1% of the P2 figure; smaller reads reach less (378.7 GB/s at 6 MiB).
- The copies in the running server were timed on build 6beed1e during DFlash2 decode, and the bandwidth is worked out from
  that time. It is below the standalone 26 GB/s because the CPU experts read the same RAM at the same time.
- The maximum of 4851 MHz is amd-pstate's highest-performance value from the CPPC firmware, above AMD's rated 4.7 GHz
  boost, and the CPU does not sustain it.
- Of the 64 GB of RAM, 62 GB are visible to the operating system.

## Results: decode speed is 2.5 to 3.4 times that of v0.7.0 on the same requests

### Before and after: v0.7.0 as first run here, against the deployed build

A controlled benchmark of 2026-12-26 ran Seppia v0.7.0 (commit ea2a4aa, where this fork starts) and the deployed build
on the same requests, in 4 interleaved rounds, on a quiet machine. Four setups ran:

| Setup | Build | Model file | Drafting | KV parking | CPU experts | Context (chosen by the engine) |
|---|---|---|---|---|---|---|
| A: the start, v0.7.0 as first run here | v0.7.0 ea2a4aa | STOCK (`UD-Q4_K_XL` as published: 4-bit experts, 8-bit trunk) | off | off | not in this version | 281,152 |
| B: v0.7.0 with the deployed model file, drafter and settings | v0.7.0 ea2a4aa | S5 | DFlash2 with suffix drafting | 6 GB of RAM | not in this version | 311,120 |
| P: as B, without a drafter | v0.7.0 ea2a4aa | S5 | off | 6 GB of RAM | not in this version | 230,768 |
| C: the deployed build | c5307b8 | S5 | DFlash2 with suffix drafting | 6 GB of RAM | cores 1–7, 3 copies per layer | 391,456 |

KV parking keeps a conversation's KV cache in RAM between turns (see [VRAM and KV memory](#vram-and-kv-memory)).

The requests were sent over HTTP one at a time, at temperature 0, with thinking off. These four request sets are the
**gate sets**: a new build is measured on them against the running build before it replaces it.

| Request set | What it is | Tokens in | Tokens out |
|---|---|---|---|
| Code answers | 6 coding prompts, one request each | 61–72 | 468–512 |
| Prose answers | 12 writing prompts, one request each | 50–72 | 286–512 |
| Agent sessions | 3 coding sessions of 8 turns; each turn adds a file to a long conversation | 5,049–21,657 | 51–120 |
| Code edits | 18 files, each written out again with one small change | 666–2,445 | 608–2,351 |

How the figures are made:

- **A level** (the tok/s in a cell) is all answer tokens over all their time, pooled over the requests of the 4
  rounds.
- **A ratio** pairs each request with the same request of the other setup in the same round. A round's ratio is the
  geometric mean of its pairs; the ratio shown is the geometric mean of the 4 rounds, with Student's 95% interval
  over them. A ratio above 1 means that C is faster. All four ratios below meet the gain rule.
- Because a ratio is made from pairs, it can differ a little from the ratio of the two levels.
- **The conservative ratio** compares the deployed build with v0.7.0 on the same model file: against P, or against
  B where B is faster than P.

| Request set | Speed | A: v0.7.0 (tok/s) | C: deployed (tok/s) | C ÷ A (95% interval) | Same model file on v0.7.0 | C ÷ same file |
|---|---|---:|---:|---:|---|---:|
| Code answers | decode | 52.1 | 174.2 | 3.36× (3.25–3.47) | P: 67.5 tok/s | 2.59× |
| Prose answers | decode | 54.0 | 134.6 | 2.50× (2.47–2.52) | P: 72.7 tok/s | 1.85× |
| Agent sessions | decode | 52.1 | 137.0 | 2.63× (2.50–2.77) | P: 68.3 tok/s | 2.00× |
| Code edits | end to end (answer tokens over the whole request, reading the prompt included) | 46.3 | 259.2 | 5.55× (5.50–5.59) | B: 98.6 tok/s | 2.64× |

Long prompts in the same benchmark (one long text with a question about a fact hidden in it, then a follow-up
question on the same text):

| Request | Speed | A: v0.7.0 | C: deployed | C ÷ A (95% interval) |
|---|---|---:|---:|---:|
| Read 124,660 tokens | prefill | 860.1 tok/s | 4,382.6 tok/s | 5.10× (5.09–5.10) |
| Follow-up answer after the 128K read (320–350 tokens out) | decode | 50.9 tok/s | 126.1 tok/s | 2.48× (2.15–2.86) |
| Read 249,868 tokens | prefill | failed: out of GPU memory | 4,124.3 tok/s | — |
| Follow-up answer after the 256K read (312–350 tokens out) | decode | — | 118.5 tok/s | — |

At 256K, setup B also ran out of GPU memory and setup P refused the prompt (HTTP 400) as longer than its context.

One agent session of 8 turns, each followed by a side request that asks for a title (16 requests, 219–29,113 tokens
in, 6–120 out): the whole session took 241.3 s on A and 21.8 s on C, so C finished it 11.07 times as fast (95% interval
10.52–11.64), 4 rounds. The
later turns' mean wait for the first token was 28.05 s on A, which has no KV parking, and 0.81 s on C.

On the public suite llm-serving-bench v3.3 (80 Spec-Bench and HumanEval prompts, run inside the engine with the
suite's own prompts and defaults), decode speed was 51.9 tok/s on A and 155.5 tok/s on C, 3.00× (2.96–3.03), 4 rounds.
In that suite, 34 of the 132 requests that the deployed build ran each round ran some steps without their CUDA
graph (see [GPU](#gpu-trunk-layers-kernels-and-graphs)), for lack of GPU memory: 16 of the 24 turns of its agent
sessions, and all 6 requests of each of its 4K, 8K and 16K long windows. None of the 80 prompts behind the figure above,
and none of our own requests, did. The site shows every request set of this benchmark, with all four
setups and the time to the first token.

### Accuracy: Seppia's evals on the deployed model file

The deployed model file S5 was evaluated on six suites of questions. These ran on build 052cc39, an earlier build than the
deployed c5307b8, with CPU experts on cores 1–5, no drafter, greedy decoding (temperature 0) and seed 1234. The interval
is the 95% Wilson interval.

| Suite | Questions | Correct | Accuracy (95% interval) |
|---|---:|---:|---:|
| HumanEval | 164 | 148 | 90.2% (84.7–93.9) |
| MBPP | 378 | 288 | 76.2% (71.6–80.2) |
| IFEval | 541 | 434 | 80.2% (76.7–83.4) |
| BFCL | 1,000 | 781 | 78.1% (75.4–80.6) |
| MMLU-Pro | 1,000 | 810 | 81.0% (78.5–83.3) |
| GPQA | 198 | 140 | 70.7% (64.0–76.6) |
| All six suites together | 3,281 | | 79.3% |

Two more suites ran separately, on the same build and model file with `--quant kv=seal2 --cpu-experts 1-5
--drafter none`:

- **BFCL multi-turn:** 282 of 800 (35.3%, 95% interval 32.0–38.6), temperature 0, thinking off.
- **GPQA with thinking, 4 samples per question:** 697 of 792 answers (88.0%, 95% interval 83.9–92.1) over the 198
  questions, temperature 1, top-p 0.95, top-k 20, reasoning effort high.

The other model files tried are compared with S5 under [Quantization](#quantization-a-5-bit-trunk). The published file
(STOCK) was not evaluated, so these figures do not compare accuracy before and after.

## How it gets there: the techniques

The deployed build is the result of many small changes. Each is listed with what it does, why it helps on this PC, and
its measured effect where the data has one. "Deployed" means the change is in build c5307b8 and is on in the deployed
settings. "Tried and dropped" lists what was measured or analyzed and not kept.

Two things to keep in mind:

- The measured effects come from separate experiments, on different builds and request sets. They do not add up or
  multiply to the before-and-after ratio.
- An experiment with 1 or 2 rounds is a **small sample**: with 2 rounds, both rounds change in the same
  direction half the time by chance alone.

The before-and-after benchmark shows the effect of the engine work as a whole: on the same model file and the same
drafter, the deployed build (C) is 2.77 times as fast as v0.7.0 (B) on code, 3.38 times on prose, 3.31 times on agent
turns (decode), and 2.64 times on code edits (end to end), 4 rounds each.

### GPU: trunk layers, kernels and graphs

The trunk is the part of the model every token uses (attention, the router and the shared expert), as opposed to the
experts. A CUDA graph records a sequence of GPU kernels once and launches it again as a whole, which removes most of the
cost of launching many small kernels.

Deployed:

- **Verify step as two CUDA graphs.** With drafting, the model checks several tokens in one wide step. That step is
  launched as a small head graph (the embedding and the first layer) and a tail graph for the rest, so the launch of
  the large graph hides behind the first layer instead of leaving the GPU idle. Outputs are bit-identical.
- **Tensor-core down projection from verify width 2.** The down projection is the last matrix product of each
  expert, and the verify width is the number of tokens one verify step checks. The down projection in a verify step
  runs on the int8 tensor-core kernel as soon as the step checks two tokens, instead of four. The speed gain did not
  hold on the gate sets; width 2 stays because its output probabilities are closer to a reference run's, and width 4
  was slower on agent sessions.
- **Compact Q5_K weight tile.** The 5-bit trunk weights are stored in a tighter tile, so each matrix-vector product
  reads fewer bytes for the same values. The kernels recover exactly the same values.
- **More loads in flight in the drafter kernels.** The drafter's kernels load the next tile while working on the
  current one. Outputs are bit-identical.
- **Early exit for empty expert launches.** Expert launches with no work skip quantizing their input.

The last three were measured end to end only together, as part of build combo1.

Tried and dropped: plain decode (decode without drafting) as two CUDA graphs (no gain in two tries); rewrites of the
small hyper-connection kernels (slower in the kernel microbenchmark); fusing small kernels (the gaps inside the CUDA graph are already tiny);
more thread blocks per SM for the hyper-connection kernels; running the router while the CPU works; moving the output
head to host RAM (prefill and verify read the whole head). A GPU roofline study rated every decode kernel against the
card's memory bandwidth. One more fix that it pointed to (the three-way fork at each MoE layer) is planned and not yet
built.

### CPU expert path

Deployed:

- **Missed experts computed on the CPU.** When a token needs an expert that is not in VRAM (a *miss*), the CPU computes it from
  RAM with AVX2, and only the small activations cross PCIe, through a mailbox inside the CUDA graph. v0.7.0 copied
  every missing expert over PCIe for every token. The idea: computing a missed expert on the CPU was estimated to take
  about as long as copying it, so the CPU can take misses that the link would otherwise have to carry. Its largest
  effect is indirect: it made drafting faster than plain decode (see [Drafting](#drafting-and-speculative-verify)).
- **The expert pool runs on cores 1–7** (`--cpu-experts 1-7`). A three-round DFlash2 check showed no difference between
  cores 1–5 and 1–7; the launcher uses 1–7.
- **Fixes to the GPU-to-CPU handoff:** aligned stores for the mailbox, and a polling and timeout scheme that ended the
  multi-second stalls on the first DFlash2 request. The path could not run without them.
- **CPU dot kernels that work on 4 rows at a time** and share the activation loads. Faster in the microbenchmark; their
  end-to-end effect was never separated from the rest of their build.

Tried and dropped: workers that sleep on the GPU's doorbell write instead of spinning (no speed difference);
non-temporal stores for the CPU's output rows (no gain); copying an expert right after the CPU read it, hoping to copy
from L3 (no faster); pre-reading the next layer's expert into L3 (the predictor loads too few of the experts that are then needed);
confining the server's other threads to cores 0 and 8 (within noise); a GPU fallback when the CPU misses its deadline
(too costly per layer; a timeout now fails the request instead). A study of Zen 3 memory found that software prefetch,
non-temporal loads and L3 reuse do not speed the CPU experts: the CPU experts are limited by DRAM, so the only ways
left to speed them up are to read fewer bytes or to do the work at another time.

### PCIe copies and the VRAM expert cache

Part of VRAM holds a cache of experts.

Deployed:

- **Copies over PCIe, with one miss always left to the CPU** (`--cpu-expert-fills 3`). Up to 3 missed experts per
  layer are copied into the VRAM cache, and at least one miss stays on the CPU, so the CPU and the PCIe link work at the
  same time. Copying some experts is faster than copying none; whether 2 or 3 is better is still open.
- **Copies on a side stream.** The copies run on a high-priority stream while the experts already in VRAM compute,
  instead of before them. Outputs are bit-identical.
- **Next-layer prefetch of one expert.** The next layer's router runs early on this layer's input to guess one expert
  that will miss, and that expert is copied while this layer finishes. More than one costs more than it saves.
- **Decayed least-frequently-used eviction.** When a slot is needed, the cache evicts the expert with the lowest decayed
  use count instead of the least recently used one. Both measurements below are decode speed on the single code prompt
  (78–80 tokens in, 512 out), model file S5; their context setting is not recorded.
  - Plain decode, build dd1718b, CPU experts on cores 1–5 with 2 copies per layer, 3 rounds, each value the mean of 6
    code requests: 95.8 → 99.4 tok/s (+3.8%).
  - With DFlash2 and suffix drafting, together with slot lending (below), build 052cc39, cores 1–7 with 3 copies per
    layer, 2 rounds (small sample), each value the mean of 4 code requests: 119.7 → 140.4 tok/s (+17%).
- **Use counts that decay once per token** instead of once per call. No measurable effect on the gate sets; it stays
  because it does no harm.

Tried and dropped: copies by the GPU's copy engine (not possible inside the decode graph without large costs);
prefetch copies during the layer's own expert work (they compete with the CPU for DRAM); better next-layer predictors
(their guesses arrived too late or cost as much as they saved); predicting a verify round's experts from the draft;
pinning the experts a profiling run used most; sixteen other eviction policies replayed on real traces (none beats the
decayed LFU by more than a fraction of a percent); residency weighted by draft acceptance. Tried, not deployed: admitting
a missed expert only if it is used more than the one it would evict (a small gain without drafting, no clear effect
with DFlash2). A predictor that folds in the next layer's gate is set aside for now, and another attempt at expert
prediction is planned.

### VRAM and KV memory

The KV cache is the model's memory of the conversation: keys and values for every token so far. It grows with the
context and competes with the expert cache for the 8 GB of VRAM.

Deployed:

- **KV parking in host RAM** (`--kv-host-budget 6gb --min-park-tokens 2048`). Between turns, a conversation's KV cache
  is parked in RAM and restored on the next turn, instead of reading the whole prompt again.
- **The seal2 KV format** (`--quant kv=seal2`), a compressed format that keeps more context in VRAM. On build 6beed1e
  with DFlash2, the automatic context was 362,864 tokens with seal2 against 198,160 with seal4. Its quality could not be
  ranked against the other formats: run-to-run noise is as large as the differences between formats. Of all the
  formats, seal2 had the highest mean KL divergence (how far the output probabilities move from a reference).
- **Slot lending.** Between prompts, the VRAM held for prompt-reading scratch and the prefill expert ring (see
  [Prefill](#prefill-reading-the-prompt)) is mapped as extra
  expert-cache slots; a prompt takes it back. The final version maps the memory twice, so lending costs no remapping
  and no prefill time.
- **Lent slots mapped again after the KV cache grows**, so the extra slots come back.
- **Prefill slots regrown after the KV cache shrinks.** Prefill slots are the expert-cache slots per layer while a
  prompt is read. After a conversation grew and shrank the KV cache twice, 46 prefill slots remained with the fix,
  against 42 without it (2 runs per build, 6 requests each).
- **Drafter codebooks in host RAM and an int4 drafter**, which free VRAM for expert-cache slots. Adopted together.
- **Prompt-reading scratch freed after each prompt.** A scratch buffer was never freed, and the verify graph later
  failed to build 1 to 3 times per server start; after the fix, none failed.

### Quantization: a 5-bit trunk

The deployed model file S5 (`UD-Q4_K_XL-trunk5`) keeps the experts of Unsloth's `UD-Q4_K_XL` at 4 bits as published,
and stores the trunk at 5 bits (Q5_K, with Unsloth's importance matrix, which weights each value by how much it
matters to the output when quantizing) instead of 8 bits (Q8_0). Every token reads the
trunk, so fewer bits mean fewer bytes per token and more room in VRAM for the expert cache.

On v0.7.0 without a drafter, the S5 file (setup P) against the published file (setup A) gave 1.30× on code, 1.35× on
prose and 1.31× on agent turns (decode, 4 rounds). P also had KV parking and a different automatic context (see the
setup table).

Other files were evaluated on the same six suites, all 3,281 questions together, against S5's 79.3%. None is deployed.
The p value is from the exact McNemar test, which compares two files on the questions that only one of them got right:

| File | What changes against S5 | Accuracy | Note |
|---|---|---:|---|
| S4 (`UD-Q4_K_XL-trunk4`) | 4-bit trunk (Q4_K) | 80.2% | No pooled difference (p = 0.17). |
| SB4 (`UD-Q4_K_XL-trunk-Q4_K-bf16`) | 4-bit trunk quantized from the BF16 weights | 80.6% | p = 0.04; with three files compared with S5, not enough to rule out chance. |
| SH (`UD-Q4_K_XL-trunk5-hyb24`) | experts of layers 24–39 from `UD-Q3_K_XL` | 80.8% | p = 0.006, holds with three files compared; its multi-turn eval is not finished. |

Also tried and dropped: the engine flag `--quant dense=int4`, which applies only to float checkpoints (the runs used
the 8-bit trunk, and the result was withdrawn); and a Q5_K trunk requantized from Q8_0 with another importance matrix
(higher perplexity: it predicts a sample of prose less well).

### Drafting and speculative verify

With drafting (see above), the full model checks the drafter's guesses in one wider pass and keeps the accepted part.
The text with drafting is not always identical to the text without it.

Deployed:

- **DFlash2 on the CPU expert path.** On v0.7.0, DFlash2 was slower than plain decode (setup B against P in the
  before-and-after benchmark, decode: 63.1 against 67.5 tok/s on code, 39.9 against 72.7 on prose, 41.3 against 68.3 on
  agent turns), because each verify pass needs more experts and they came over PCIe. With experts on the CPU it became
  the fastest mode for code right away; prose and agent turns passed plain decode only after the draft policy and the
  suffix slow start below.
- **Draft policy: a short adaptive chain, step cost 0.3.** Each extra drafted token costs CPU work, so the drafter
  proposes a short chain instead of a tree, and stops when the next token is not worth its cost. The step cost (0.3)
  is the cost of each extra checked draft token, as a fraction of a verify step that checks one token.
- **Cost of a step without a draft: 0.7** (the default; the cost of a plain decode step, as a fraction of a verify step
  that checks one token). It sets how readily a step skips drafting. A recheck found no difference between 0.7 and 0.8,
  so the default is kept as harmless, not as a proven gain.
- **Suffix drafter beside DFlash2.** When the answer repeats text already in the conversation (code edits), a suffix
  index proposes long runs copied from it; DFlash2 drafts the rest. The index is rebuilt after a parked conversation
  returns.
- **Suffix slow start.** Wide suffix verifies (checking a long copied run in one pass) start only after a short trial
  run is accepted in full, so turns that do not repeat text no longer pay for wide failed guesses.
- **Wide suffix verifies sized by match length** (`SEPPIA_SUFFIX_WIDE_BY_COUNT=1`, also this build's default). When the
  suffix match is long, the verify window grows with it.
- **Verify-path fixes**: an expert computed on the CPU could hide the result of another expert in a verify window, and
  a crash hit models with tiled down weights. Both are fixed.

Tried and dropped: MTP, the model's own multi-token-prediction head, as the drafter (a small gain on code only);
retraining the drafter for the quantized model (the drafter's accepted tokens per check were close to the model
card's, and the small gap is partly due to the prompts and sample size). The long-context table above shows where
the gain from drafting is no longer clear: for prose at 388K and from 512K on, for code from 768K on.

### Prefill: reading the prompt

Deployed:

- **Prefill expert ring.** While a prompt is read, every expert not in VRAM streams through a ring buffer in VRAM on its
  own copy stream, running ahead across layers. The ring is sized to free VRAM, so it takes no room from decode.
- **Automatic, balanced prefill chunks and a startup trim.** The chunk size fits free VRAM, the prompt is cut into equal
  chunks, and at startup the cache gives up a few slots so a large chunk and the ring fit.
- **Deterministic sparse attention for long prompts.** Past 2,048 tokens, the sparse attention visited key blocks in an
  order that changed from run to run, so two identical requests could diverge. A fixed order makes long prompts
  repeatable at a small kernel cost.
- **A scratch reserve for long prompts** (commits cd529ac to c5307b8). Past a certain length the sparse prefill fell
  back to a slow path, because its scratch was sized from whatever VRAM was free. The deployed build sets aside a
  small scratch for long prompts and gives it back afterwards.

Tried and dropped: bigger prefill chunks bought with fewer cached layers (faster reading, but decode fell); a fused down
projection and weighted sum (no gain in one round). Set aside for now: sparse attention without scratch on agent turns
and short verifies, and a CPU share for small prompts.

### Hardware and system settings

This group is about the PC itself: what was set, what was measured, and what is left as it came.

- **Left as stock:** the GPU's power limit (270 W, the default) and its clocks, the RAM at JEDEC DDR4-3200 CL22 without
  XMP, the Infinity Fabric at the board's automatic setting (assumed, not read from the hardware), and the CPU's
  frequency control (amd-pstate-epp, governor powersave, EPP performance, boost on).
- **CPU clock (tried; not worth it).** A clock test on 2026-12-18, on build combo1 with the deployed settings, capped
  the cores at 3.8 GHz (the rated base clock). It cost 0.1% to 0.4% of the speed and ran about 20 °C cooler. The CPU
  experts wait on memory, not on the core clock, so overclocking the cores is not worth it.
- **GPU memory clock lock (tried; dropped).** The driver accepted the lock, but the memory clock stayed at the P2
  value, and decode was slightly lower while locked.
- **Tighter RAM timings (planned).** The CPU experts and the PCIe copies share the same DRAM bandwidth, so faster
  memory could help both. A change to CL18-20-20-40 at 1.35 V was scheduled for 2026-12-21, with a decode test before
  and after; the records have neither the change nor a measurement yet.
- **A quiet machine for benchmarks.** The PC also runs CI jobs, which slow decode while they run. Benchmarks ran with
  CI paused, and runs that overlapped other work are found from the load averages and left out.

## Running it

### Build

The CUDA build follows upstream. The `sm86` preset builds for the RTX 30 series:

```bash
cmake --preset sm86 && cmake --build --preset sm86 -j    # -> ./build/sm86/seppia
```

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) and [docs/CLI.md](docs/CLI.md) for the other presets and every flag.

### Model and drafter

- **Model:** the experts come from `UD-Q4_K_XL` in
  [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (two shards). The deployed file S5
  replaces its 8-bit trunk with a 5-bit (Q5_K) trunk made with Unsloth's importance matrix. This repository has no tool that makes the
  S5 file; [docs/specs/cpu_experts.md](docs/specs/cpu_experts.md) describes the plan to splice such a trunk into the
  first shard.
- **Drafter:** DFlash2 from
  [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).

### The deployed command

This is how the deployed server starts. `$MODELS` and `$KEYFILE` stand for your own paths. The API key is read from a
file with `--api-key-file`, so it stays out of the process list and shell history.

```bash
SEPPIA_SUFFIX_WIDE_BY_COUNT=1 ./build/sm86/seppia serve \
  "$MODELS/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL-trunk5/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
  --host 127.0.0.1 --port 8080 --api-key-file "$KEYFILE" \
  --ctx auto --cpu-experts 1-7 --cpu-expert-fills 3 --kv-host-budget 6gb --min-park-tokens 2048 --quant kv=seal2 \
  --drafter dflash2 --drafter-path "$MODELS/Qwen4-35B-A3B-DFlash2"
```

| Setting | What it does |
|---|---|
| `SEPPIA_SUFFIX_WIDE_BY_COUNT=1` | Wide suffix verifies sized by match length. It is this build's default; the launcher sets it anyway. |
| `--ctx auto` | Fits the context to free VRAM: 391,456 tokens with DFlash2 on this card. Pass a number, such as `--ctx 1048576`, for longer prompts. |
| `--cpu-experts 1-7` | Computes missed experts on CPU cores 1–7. Choose cores that suit your CPU. |
| `--cpu-expert-fills 3` | Copies up to 3 missed experts per layer to VRAM; at least one stays on the CPU. |
| `--kv-host-budget 6gb` | Parks idle conversations' KV caches in up to 6 GB of RAM. |
| `--min-park-tokens 2048` | Parks only conversations of at least 2,048 tokens. |
| `--quant kv=seal2` | The seal2 KV format. |
| `--drafter dflash2 --drafter-path ...` | DFlash2 drafting. The deployed build's start banner reports "DFlash2 + Suffix drafter": the suffix drafter runs beside DFlash2. |

The server answers OpenAI clients at `/v1/chat/completions` and `/v1/responses`, and Anthropic clients at
`/v1/messages`.

## Benchmarks and data

- **Results site:** [aacruzgon.github.io/qwen4-rtx3070-bench](https://aacruzgon.github.io/qwen4-rtx3070-bench/). It
  shows every figure in this README with its request set, rounds, intervals and the runs it rests on, the
  experiments behind each technique, and a glossary.
- **In this repository:** [benchmark/cpu_experts/](benchmark/cpu_experts/) holds the reports and tools of the CPU expert
  work (simulators, microbenchmarks and run scripts). `seppia bench` runs the public suite llm-serving-bench v3.3 inside
  the engine (see [docs/CLI.md](docs/CLI.md)). The client scripts behind the request sets above are not in this
  repository.
- **Experiment branches** are published as `exp/<name>`, including the ones that fell short.

## Other engines: matched runs pending

Matched runs of unmodified Strata and llama.cpp releases on this PC, in which each engine runs under the same listed
conditions as Seppia, are pending. This README has no figures for them.

## License and credits

Seppia is by sfumato-ai and is licensed under the Business Source License 1.1; see [LICENSE](LICENSE). This fork keeps
[LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) unchanged. The engine is upstream's work; this
fork adds the changes described above. See [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md) for upstream's
documentation, credits and references. The model is
Qwen4-35B-A3B; the GGUF files are by Unsloth; the DFlash2 drafter is by RadixArk.
