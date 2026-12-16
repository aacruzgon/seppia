#!/usr/bin/env python3
"""Per-token decode time model for Seppia v0.7.0 on the RTX 3070 + Ryzen 7 5800X (Qwen4-35B-A3B UD-Q4_K_XL).

Every input is a measurement or a derivation documented in ../REPORT.md; change one and re-run.
T = G_ne + sum_l T_moe(l), with T_moe(l) depending on the design:
  (a) today:   GPU hits + serialized PCIe (LRU fill or zero-copy) for every miss
  (b) hybrid:  max(GPU hits of layer l, CPU misses of layer l + handoff)  [CPU at DRAM speed]
  (c) placement: the VRAM-resident share H of routed experts for a given slot budget (LRU vs profile)
"""
import argparse

MB = 1e6
# per-expert bytes (gguf_sizes.txt): layers 0-15 q4_K/q5_K, 16-23 q4_K/q6_K, 24-39 q5_K/q6_K
B = [1.901 * MB] * 16 + [2.040 * MB] * 8 + [2.302 * MB] * 16
TOPK = 8
ROUTED = sum(TOPK * b for b in B)                     # 668 MB of routed expert bytes per token

VRAM_BW = 400e9      # practical GDDR6 read rate for GEMV streams on the 3070 (448 GB/s peak)
PCIE = 26.3e9        # measured H2D / zero-copy (ram/pcie.out); sustained loop 23.5
DRAM_CPU = 38.0e9    # cold experts in the pool model, 5-7 threads: 36-40 GB/s (bench-03); raw AVX2 read 40-44 (bench-01)
DRAM_BOTH = 45.0e9   # CPU + PCIe at once: 49 GB/s raw streams (ram/both.out), ~90% of it for expert kernels
HANDOFF = 6e-6       # doorbell ~3.5 us + CPU wake + result poll/read ~1-2 us, per layer with CPU work


def gpu_moe(layer, h):
    return h * TOPK * B[layer] / VRAM_BW + 3e-6


def today(g_ne, hit_cached=0.84, cached_layers=32, pcie=PCIE):
    t, ram = g_ne, 0.0
    for l in range(40):
        h = hit_cached if l < cached_layers else 0.0
        miss = (1 - h) * TOPK * B[l]
        ram += miss
        t += gpu_moe(l, h) + miss / pcie
    return t, ram


def hybrid(g_ne, H, bw=DRAM_CPU, recall=0.0, hot_rate=75e9, handoff=HANDOFF):
    """H: share of routed expert evaluations resident in VRAM (uniform over layers).
    recall: share of CPU-missed bytes already prefetched into L3 during the GPU phase (then compute-bound at hot_rate)."""
    t, ram = g_ne, 0.0
    for l in range(40):
        miss = (1 - H) * TOPK * B[l]
        ram += miss
        cpu = miss * (1 - recall) / bw + miss * recall / hot_rate + handoff
        t += max(gpu_moe(l, H), cpu)
    return t, ram


def static_miss(slots):
    """Strata's static PROFILE placement on this box (ud-q4_k_xl-128k/1m engine logs): miss share of routed experts
    65-67% hit at 1065-1069 slots, 70.1% at 1271, 73.4% at 1637, 76.4% at 1967 -> miss ~ 0.236 (s/1967)^-0.59."""
    return 0.236 * (slots / 1967.0) ** -0.59


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--g', type=float, nargs='+', default=[8.0, 9.8], help='G = GPU time per token today (ms)')
    ap.add_argument('--trunk-save-ms', type=float, default=1.4, help='GPU ms saved by the 5-bit dense trunk (dense-q5k-imx: 2.06 -> 1.49 GB)')
    ap.add_argument('--slots', type=int, default=1990)
    ap.add_argument('--slots-int4', type=int, default=2260)
    a = ap.parse_args()
    print(f'routed expert bytes/token {ROUTED/MB:.1f} MB')
    for g in a.g:
        t0, ram0 = today(0)
        gpu_hits_today = sum(gpu_moe(l, 0.84 if l < 32 else 0) for l in range(40))
        g_ne = g / 1e3 - gpu_hits_today
        print(f'\n== G = {g:.1f} ms (GPU non-MoE {g_ne*1e3:.2f} ms + GPU hit experts {gpu_hits_today*1e3:.2f} ms)')
        rows = []
        t, ram = today(g_ne)
        rows.append(('(a) today: 32x64 LRU + 8 zero-copy layers, PCIe 26.3', t, ram))
        t, ram = today(g_ne, pcie=23.5e9)
        rows.append(('(a) today, PCIe at the sustained 23.5 GB/s', t, ram))
        for H, lab in [(0.80, 'LRU on all 40 layers (~51 slots), H~0.80')]:
            t = g_ne + sum(gpu_moe(l, H) + (1 - H) * TOPK * B[l] / PCIE for l in range(40))
            rows.append((f'(a) best placement in today\'s design: {lab}', t, (1 - H) * ROUTED))
        Hs = 1 - static_miss(a.slots)
        t = g_ne + sum(gpu_moe(l, Hs) + (1 - Hs) * TOPK * B[l] / PCIE for l in range(40))
        rows.append((f'(c) static profile {a.slots} slots (H={Hs:.3f}), PCIe misses', t, (1 - Hs) * ROUTED))
        for H, lab in [(0.656, 'today\'s placement'), (Hs, f'static {a.slots}'), (0.80, 'static+adaptive H=0.80')]:
            t, ram = hybrid(g_ne, H)
            rows.append((f'(b) CPU misses, {lab} (H={H:.3f}), CPU 38 GB/s', t, ram))
            t, ram = hybrid(g_ne, H, bw=DRAM_BOTH)
            rows.append((f'(b) CPU+PCIe split, {lab}, 45 GB/s', t, ram))
        t, ram = hybrid(g_ne, 0.80, bw=DRAM_BOTH, recall=0.45)
        rows.append(('(b) + L3 prefetch at 45% recall, H=0.80', t, ram))
        g4 = g_ne - a.trunk_save_ms / 1e3
        H4 = 1 - static_miss(a.slots_int4) * 0.85
        for lab, kw in [('CPU 38', {}), ('CPU+PCIe 45', {'bw': DRAM_BOTH}), ('CPU+PCIe 45 + L3 pf 45%', {'bw': DRAM_BOTH, 'recall': 0.45})]:
            t, ram = hybrid(g4, H4, **kw)
            rows.append((f'(b) 5-bit trunk, {a.slots_int4} slots static+adaptive (H={H4:.3f}), {lab}', t, ram))
        rows.append(('(b) floor: perfect overlap, T = max(GPU, RAM/45)', max(g4 + sum(gpu_moe(l, H4) for l in range(40)), (1 - H4) * ROUTED / DRAM_BOTH), (1 - H4) * ROUTED))
        for lab, t, ram in rows:
            print(f'{lab:78s} {t*1e3:6.2f} ms  {1/t:6.1f} tok/s  RAM-side {ram/MB:6.1f} MB/token')


if __name__ == '__main__':
    main()
