"""Per content class (code, prose, agent, edit; classified as in roundcost.py) from a server log's [seppia:perf] lines:
drafter chain-length mix (spec_k) and acceptance by position (spec_pos passed/reached), plus tok/s and ms per drafter round.
usage: shape.py LOG..."""
import re, sys, collections
sys.path.insert(0, __import__("os").path.dirname(__file__))
from roundcost import parse, classify
agg = collections.defaultdict(lambda: dict(k=collections.Counter(), pas=collections.Counter(), rea=collections.Counter(), gen=0, dec=0.0, rounds=0))
for p in sys.argv[1:]:
    raw = [l for l in open(p) if l.startswith("[seppia:perf]")]
    reqs = parse(p)
    for (c, r) in classify(reqs):
        l = raw[reqs.index(r)]
        a = agg[c]; a["gen"] += r["gen"]; a["dec"] += r["dec"]; a["rounds"] += sum(v[0] for v in r["src"].values())
        m = re.search(r"spec_k=([^ ]+)", l)
        if m:
            for kv in m[1].split(","):
                k, n = kv.split(":"); a["k"][int(k)] += int(n)
        m = re.search(r"spec_pos=([^ ]+)", l)
        if m:
            for i, pr in enumerate(m[1].split(","), 1):
                ps, re_ = pr.split("/"); a["pas"][i] += int(ps); a["rea"][i] += int(re_)
for c, a in agg.items():
    kmix = " ".join(f"{k}:{n}" for k, n in sorted(a["k"].items()))
    pos = " ".join(f"{a['pas'][i]/a['rea'][i]:.2f}" for i in sorted(a["rea"]) if a["rea"][i])
    print(f"  {c:6s} tok/s={a['gen']/a['dec'] if a['dec'] else 0:6.1f} ms/rnd={1000*a['dec']/max(a['rounds'],1):5.2f} k-mix[{kmix}] accept-by-pos[{pos}]")
