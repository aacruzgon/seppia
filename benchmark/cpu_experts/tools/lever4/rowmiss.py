"""Lever 4 offline evidence: what each extra verify row (drafted token) costs in expert misses, and whether a residency
rule that weights experts by row acceptance lowers it.

Input: seppia-prefill's route trace v2 (SEPPIA_ROUTE_TRACE on agent/seppia-xpred): per-row top-8 per layer, per-call
widths, and the round log (rows, accepted). usage: rowmiss.py ROUTE.srtr [slots=46] [fills=3] [decay=0.98]

Cache model per layer (same as xpred_bound.py): decayed-LFU over `slots`, demand fills <= `fills` per layer and round
(hottest misses first), the rest on the CPU. Policies differ only in what feeds the LFU score:
  all       every verify row's experts (today's behaviour: the engine counts each routed token)
  accepted  only rows 0..accepted (the tokens that were kept; rejected rows' experts do not earn residency)
  weighted  row j weighted by the observed P(row j accepted | width)
Cost per round: demand fills x 85 us + CPU experts x 48 us (DRAM-bound miss cost, FILLS.md 2).
"""
import sys, collections, numpy as np

E, K = 256, 8
path = sys.argv[1]
S = int(sys.argv[2]) if len(sys.argv) > 2 else 46
F = int(sys.argv[3]) if len(sys.argv) > 3 else 3
decay = float(sys.argv[4]) if len(sys.argv) > 4 else 0.98

raw = np.fromfile(path, dtype=np.uint8)
magic, L, k, T = (int(v) for v in raw[:16].view(np.uint32))
assert magic == 0x52545253 and k == K
off = 16 + T * L * k
route = raw[16:off].reshape(T, L, k)
ncalls = int(raw[off:off + 4].view(np.uint32)[0]); off += 4
widths = raw[off:off + 4 * ncalls].view(np.uint32).astype(np.int64); off += 4 * ncalls
nwords = int(raw[off:off + 4].view(np.uint32)[0]); off += 4
log = raw[off:off + 4 * nwords].view(np.int32)
starts = np.concatenate([[0], np.cumsum(widths)])
rounds, i = [], 0
while i < len(log):
    calls, toks, pos, mode, rows, acc, nxt, n = (int(v) for v in log[i:i + 8])
    rounds.append(dict(call=calls - 1, tok_end=toks, mode=mode, rows=rows, acc=acc))
    i += 8 + n
rounds = [r for r in rounds if r["mode"] == 0 and 0 <= r["call"] < ncalls and widths[r["call"]] == r["rows"]
          and r["tok_end"] <= T]
R = len(rounds)
wc = collections.Counter(r["rows"] for r in rounds)
print(f"{path}: {R} linear rounds, widths {dict(sorted(wc.items()))}, mean width {np.mean([r['rows'] for r in rounds]):.2f}, "
      f"mean accepted {np.mean([r['acc'] for r in rounds]):.2f}")

# P(row j accepted) for the weighted policy: row 0 always kept; row j>0 kept if acc >= j.
pacc = np.ones(16)
for j in range(1, 16):
    reach = [r for r in rounds if r["rows"] > j]
    pacc[j] = np.mean([r["acc"] >= j for r in reach]) if reach else 0.0
print("P(row j kept | row exists):", " ".join(f"{pacc[j]:.2f}" for j in range(8)))

# Distinct experts per layer by width, and marginal new experts per extra row.
U = collections.defaultdict(list); marg = collections.defaultdict(list)
for r in rounds:
    a = starts[r["call"]]
    for l in range(0, L, 2):
        seen = set()
        for j in range(r["rows"]):
            new = set(route[a + j, l].tolist()) - seen
            marg[j].append(len(new)); seen |= new
        U[r["rows"]].append(len(seen))
print("distinct experts/layer by width:", ", ".join(f"w{w}: {np.mean(v):.1f}" for w, v in sorted(U.items())))
print("new experts added by row j:", ", ".join(f"r{j}: {np.mean(v):.2f}" for j, v in sorted(marg.items()) if j < 8))


def simulate(policy):
    out = dict(miss=0, fills=0, cpu=0, miss_row0=0, miss_kept=0, miss_rej_only=0)
    by_w = collections.defaultdict(lambda: [0, 0, 0])
    for l in range(L):
        res = set(); score = np.zeros(E)
        for r in rounds:
            a = starts[r["call"]]
            rows = [route[a + j, l] for j in range(r["rows"])]
            need = set(); first = {}
            for j, ex in enumerate(rows):
                for e in ex.tolist():
                    need.add(e); first.setdefault(e, j)
            m = [e for e in need if e not in res]
            nf = min(F, len(m))
            out["miss"] += len(m); out["fills"] += nf; out["cpu"] += len(m) - nf
            w = by_w[r["rows"]]; w[0] += 1; w[1] += nf; w[2] += len(m) - nf
            for e in m:
                j = first[e]
                if j == 0: out["miss_row0"] += 1
                elif j <= r["acc"]: out["miss_kept"] += 1
                else: out["miss_rej_only"] += 1
            score *= decay ** r["rows"]
            for j, ex in enumerate(rows):
                wgt = 1.0 if policy == "all" else (1.0 if j <= r["acc"] else 0.0) if policy == "accepted" else pacc[min(j, 15)]
                if wgt:
                    np.add.at(score, ex, wgt)
            for e in sorted(m, key=lambda z: -score[z])[:nf]:
                if len(res) >= S:
                    pool = [v for v in res if v not in need]
                    if not pool: break
                    v = min(pool, key=lambda z: score[z]); res.discard(v)
                res.add(e)
    ms = (out["fills"] * 85 + out["cpu"] * 48) / R / 1000
    return out, ms, by_w


for pol in ("all", "accepted", "weighted"):
    o, ms, by_w = simulate(pol)
    print(f"\npolicy {pol}: misses/round {o['miss'] / R:.1f} (first needed by row 0: {o['miss_row0'] / R:.1f}, by a kept row: "
          f"{o['miss_kept'] / R:.1f}, only by rejected rows: {o['miss_rej_only'] / R:.1f}); fills {o['fills'] / R:.1f}, "
          f"CPU {o['cpu'] / R:.1f}/round -> {ms:.2f} ms/round of miss cost")
    print("  miss ms by width:", ", ".join(f"w{w}: {(v[1] * 85 + v[2] * 48) / v[0] / 1000:.2f}" for w, v in sorted(by_w.items())))
