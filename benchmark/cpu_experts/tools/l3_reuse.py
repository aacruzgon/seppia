"""L3 reuse of CPU-handled experts on a decode routing trace (SRTR).
Model: per-layer LRU GPU expert cache of S slots (inserting every miss, like the server's async promotion);
per layer request the misses go fills-first (up to F per layer) with at least `keep` on the CPU; the CPU-handled experts
stream through an L3 model: LRU over bytes, capacity C MB. Reports the share of CPU jobs whose weights were still in L3,
for policies that choose which miss stays on the CPU: 'first' (route order), 'last' (lowest weight), and 'l3' (prefer one
already in L3). usage: l3_reuse.py TRACE [--slots S] [--fills F] [--l3 MB]"""
import argparse, collections
import numpy as np
BYTES = [1.901] * 16 + [2.040] * 8 + [2.302] * 16
ap = argparse.ArgumentParser(); ap.add_argument('trace'); ap.add_argument('--slots', type=int, nargs='+', default=[40])
ap.add_argument('--fills', type=int, nargs='+', default=[2]); ap.add_argument('--l3', type=float, nargs='+', default=[28.0])
ap.add_argument('--keep', type=int, default=1); ap.add_argument('--no-promote-cpu', action='store_true'); ap.add_argument('--tokens', type=int, default=12000)
a = ap.parse_args()
raw = np.fromfile(a.trace, dtype=np.uint8); hdr = raw[:16].view(np.uint32)
L, K, T = int(hdr[1]), int(hdr[2]), int(hdr[3]); tr = raw[16:16 + T * L * K].reshape(T, L, K)[:a.tokens]
class L3:
    def __init__(s, cap): s.cap, s.used, s.d = cap, 0.0, collections.OrderedDict()
    def has(s, key): return key in s.d
    def touch(s, key, mb):
        if key in s.d: s.d.move_to_end(key); return True
        s.d[key] = mb; s.used += mb
        while s.used > s.cap: _, v = s.d.popitem(last=False); s.used -= v
        return False
for S in a.slots:
    for F in a.fills:
        for cap in a.l3:
            res = {}
            for pol in ('first', 'last', 'l3'):
                gpu = [collections.OrderedDict() for _ in range(L)]; l3 = L3(cap)
                hits = refs = jobs = l3hits = fills = 0
                for t in range(tr.shape[0]):
                    for l in range(L):
                        miss = []
                        for e in tr[t, l]:
                            e = int(e); refs += 1; c = gpu[l]
                            if e in c: c.move_to_end(e); hits += 1
                            else: miss.append(e)
                        cpu = []
                        if miss:
                            ncpu = max(a.keep, len(miss) - F) if len(miss) > 0 else 0
                            ncpu = min(ncpu, len(miss))
                            if pol == 'first': cpu = miss[:ncpu]
                            elif pol == 'last': cpu = miss[-ncpu:]
                            else:
                                inl3 = [e for e in miss if l3.has((l, e))]; rest = [e for e in miss if not l3.has((l, e))]
                                cpu = (inl3 + rest[::-1])[:ncpu]
                            fills += len(miss) - len(cpu)
                            for e in cpu:
                                jobs += 1; l3hits += l3.touch((l, e), BYTES[l])
                        for e in miss:
                            if a.no_promote_cpu and e in cpu: continue
                            c = gpu[l]; c[e] = 1
                            if len(c) > S: c.popitem(last=False)
                res[pol] = l3hits / max(jobs, 1)
            print(f"slots={S:3d} fills={F} L3={cap:4.0f}MB hit={hits/refs:.3f} cpu_jobs/layer={jobs/(tr.shape[0]*L):.2f} fills/layer={fills/(tr.shape[0]*L):.2f} "
                  f"| CPU job in L3: first {res['first']:.3f}  last {res['last']:.3f}  l3-aware {res['l3']:.3f}")
