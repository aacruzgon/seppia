#!/usr/bin/env python3
"""Table of night/*.bench.txt: decode tok/s (code, prose; mean of runs), prefill 16k tok/s, agent total s and decode tok/s, CPU-path stats."""
import json, re, sys, pathlib
night = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent / "night")
rows = []
for f in sorted(night.glob("*.bench.txt"), key=lambda p: p.stat().st_mtime):
    d = {"code": [], "prose": [], "prefill": [], "agent": None}
    for line in f.read_text().splitlines():
        m = re.match(r"\s+(decode|prefill|agent): (\{.*\})", line)
        if not m: continue
        r = json.loads(m.group(2))
        if m.group(1) == "decode": d[r["kind"]].append(r["decode_tps"])
        elif m.group(1) == "prefill": d["prefill"].append(r["prefill_tps"])
        else: d["agent"] = r
    log = f.with_name(f.name.replace(".bench.txt", ".serve.log"))
    hit = jobs = busy = ""
    if log.exists():
        t = log.read_text()
        if (m := re.findall(r"hit rate ([\d.]+)%", t)): hit = m[-1]
        if (m := re.findall(r"\(([\d.]+) per request\), pool busy ([\d.]+) us", t)): jobs, busy = m[-1]
    mean = lambda v: f"{sum(v)/len(v):.1f}" if v else "-"
    a = d["agent"] or {}
    rows.append((f.name[:-10], mean(d["code"]), mean(d["prose"]), mean(d["prefill"]), str(a.get("total_s", "-")), str(a.get("mean_decode_tps", "-")), hit, jobs, busy))
hdr = ("config", "dec code", "dec prose", "pf16k", "agent s", "agent dec", "hit%", "jobs/req", "pool us/req")
w = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr))]
for r in [hdr] + rows: print("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))

# Rounds: configs labelled rN-<config> (kN-<config>: PCIe fills that leave one expert to the CPU, commit after 52badbd+fills) aggregated across rounds (mean and range of the per-round means).
agg = {}
for r in rows:
    m = re.match(r"([rkd])(\d+)-(.*)", r[0])
    if not m: continue
    agg.setdefault(({"k": "keep1:", "d": "default:"}.get(m.group(1), "")) + m.group(3), []).append(r)
if agg:
    print("\nrounds (mean [min-max] over rounds)")
    hdr2 = ("config", "n", "dec code", "dec prose", "pf16k", "agent s", "hit%", "jobs/req")
    out = []
    for k, rs in agg.items():
        def col(i):
            v = [float(x[i]) for x in rs if x[i] not in ("-", "")]
            return f"{sum(v)/len(v):.1f} [{min(v):.1f}-{max(v):.1f}]" if v else "-"
        out.append((k, str(len(rs)), col(1), col(2), col(3), col(4), col(6), col(7)))
    w = [max(len(str(r[i])) for r in out + [hdr2]) for i in range(len(hdr2))]
    for r in [hdr2] + out: print("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))
