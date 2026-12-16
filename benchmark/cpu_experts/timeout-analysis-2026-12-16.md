# DFlash2 first-request timeouts: root cause and hardening (2026-12-16, read-only analysis)

## What happened
In `failed-01/smoke-df2-c15.serve.log`, on build 52badbd:
- The first request decoded 160 tokens in 82.5 s.
- The second request ran normally (1.8 s).
- The GPU error flag was 0x1, which is a collect timeout.

82.5 s is about 41 × 2 s. So **one forward lost all 40 layers**: each layer's collect waited the full 2 s, then went
on without that layer's CPU experts. The next forward was normal. That matches the old pool:
- After 50 ms without a request, a worker blocked on a futex (`wake_gen_.wait`).
- Only `arm()` woke it.
- Once a worker was asleep there, the GPU's request word went unread until the host called `arm()` again, at the start
  of the next forward.

## Which forward published without a wake
I checked every candidate the orchestrator listed. The flaw is in when the pool is armed, not in any single forward:
`arm()` runs when the host **enqueues** a forward, but the first publish happens when the GPU **executes** it. If more
than 50 ms pass between the two, the workers fall asleep before the first request arrives.

| Candidate | Can it publish CPU work? | Can it open a >50 ms gap after `arm()`? |
|---|---|---|
| The drafter's own forward (DFlash2 draft model, MTP head) | No. DFlash2's drafter has no routed MoE on the CPU path. The MTP head's MoE layer is excluded (`main_layer`, 6fed0aa) | Yes, indirectly. Its GPU work queued just before the verify graph delays that graph's first publish |
| Accept/rollback (wide commit, GDN commit, KV rollback) | No. These run no MoE | Its queued GPU work also delays the next publish |
| Wide verify pass (`run_wide_layers`) | No. It runs with `is_prefill=true` | — |
| **CUDA-graph capture and instantiation of a new decode graph** (first use of a verify width or head mode) | The capture itself publishes nothing, and the replay right after it does publish | **Yes, on the host.** It records about 2,600 kernel launches, loads new kernel modules on first use (lazy loading), and instantiates the graph. All of that runs after `arm()` and before the launch. For DFlash2's first verify, new widths and kernel variants are loaded for the first time |
| **First decode after the prompt** (DFlash2 prompt features, drafter context) | The verify graph publishes | **Yes, on the GPU.** Work queued ahead of the verify graph runs after `arm()` |

**Most likely trigger:** DFlash2's first verify, where a new graph is captured and the drafter's first-use GPU work runs
between `arm()` and the first publish. Both effects happen only on the first request, which fits the evidence.
- MTP did not hit it. Its first captures and its tiny drafter apparently stayed under 50 ms.
- Plain decode did not hit it either. Its width-1 graph instantiates in 4.7 ms (`cudaGraphInstantiate` in
  `night/nsys/nd-c15-k1f2`).

I cannot tell the two variants apart from the logs I have: there is no per-forward timing. The new `late wakes`
counter (below) will show it on the next GPU run.

## Does the 500 µs doze-poll (6fed0aa) cost latency now?
- **Before this change:** yes, but only once per gap. When the first publish came more than 50 ms after `arm()`, the
  workers were dozing. The first layer of that forward then waited up to 500 µs plus timer slack (about 50 µs), and
  about 275 µs on average. The 5 workers doze independently and must all reach the first barrier, so the worst case is
  about 0.55 ms. After that request the workers spin again, so it cost at most about 0.5 ms per request. That is below
  TTFT noise and never on steady decode.
- **After this change:** workers do not doze within 2 s of the last `arm()`. A capture or a GPU backlog after `arm()`
  therefore costs nothing, unless the gap exceeds 2 s. The doze remains only as a safety net.
- **Cost of the grace:** the 5 pool cores keep spinning (PAUSE loop, no DRAM traffic) for up to 2 s after the last
  decode step of a request. That includes the start of a following prefill. After 2 s they doze (about 2,000 wake-ups
  per second per thread, negligible).

## Timeouts can no longer produce silent wrong output
Code on `agent/seppia-cpu`, commit 49d9639:
- **GPU:** `collect` counts timeouts and bad results in the mapped error block: words [flags, timeouts, bad_status,
  first failing layer + 1]. One thread writes them, in stream order, so the read-modify-write is safe without host
  atomics.
- **Host:** `check_cpu_experts(State&)` runs after every decode sync point (`spec.cpp`, `sample_token_host`,
  `copy_logits_to_host`) and before every decode forward. If the counters have grown:
  - it logs at `log::error`, with the counts and the first failing layer;
  - it adds the perf warning `moe_cpu_error`;
  - it throws, so that step's output is discarded and the request ends with "generation failed". The bad token is
    never used.

  The server keeps running, and the shutdown line now reports timeouts, bad results and late wakes.
- **Pool:** the `PoolTiming` knobs (park after, arm grace, doze) and the `late_wakes` counter are tested in
  `test_pool_idle_timing`: doze pickup within the timeout, and no doze within the grace.

**Not done: a correct GPU-side fallback** (computing the dropped experts on the GPU from pinned host memory).
- The decode expert kernels have no skip for placeholder entries. A fallback that is always launched would therefore
  cost a full extra up/down per layer, about 40 µs, roughly 15% of decode.
- Running it only on a timeout needs CUDA-graph conditional nodes, or a new single-kernel K-quant expert GEMV that
  returns early when nothing failed.
- Neither can be tested without the GPU tonight.

With the grace and the doze, a timeout now needs the pinned pool threads to make no progress for 2 s. That would be a
stuck or starved process, where failing the request loudly is the right answer anyway. If we want the fallback, the
cheap route is an early-exit path in `moe_down_kquant_m1_direct` / `moe_up_*_m1` for entries with weight 0.
