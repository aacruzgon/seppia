"""Round-cost model from [seppia:perf] lines. For each DFlash2 server log, classify requests
(code = 1st 512-token request, prose = 2nd, edit = requests with wide rounds, agent = the rest with >=20 tokens),
then fit decode_s = R*C0 + P*c over draft rounds (R rounds, P proposed drafts) per class by least squares,
where only requests without wide/host/sfx rounds are used. usage: roundcost.py LOG..."""
import re, sys, collections
import numpy as np
def parse(path):
    reqs = []
    for l in open(path):
        if not l.startswith("[seppia:perf]"): continue
        g = lambda k: (re.search(k + r"=([^ ]+)", l) or [None, None])[1]
        src = {}
        for part in (g("spec_src") or "").split(","):
            if ":" in part:
                k, v = part.split(":"); src[k] = tuple(int(x) for x in v.split("/"))
        reqs.append(dict(gen=int(g("generated")), dec=float(g("decode").rstrip("s")), src=src, reuse=g("reuse")))
    return reqs
def classify(reqs):
    out = []; n512 = 0
    for r in reqs:
        if r["gen"] < 20: continue
        if "wide" in r["src"]: c = "edit"
        elif r["gen"] == 512 and n512 < 2: c = ["code", "prose"][n512]; n512 += 1
        else: c = "agent"
        out.append((c, r))
    return out
def main():
    rows = collections.defaultdict(list)
    for p in sys.argv[1:]:
        for c, r in classify(parse(p)):
            s = r["src"]
            if set(s) - {"draft"} or "draft" not in s: continue
            R, A, P = s["draft"]
            rows[c].append((R, P, A, r["dec"], r["gen"]))
    for c, v in rows.items():
        a = np.array(v, float)
        X = a[:, :2]; y = a[:, 3]
        (c0, cp), *_ = np.linalg.lstsq(X, y, rcond=None)
        R, P, A, T, G = a.sum(0)
        print(f"{c:6s} n={len(v):3d} rounds={R:6.0f} drafts/rnd={P/R:4.2f} acc/draft={A/P:4.2f} tok/rnd={G/R:4.2f} "
              f"ms/rnd={1000*T/R:5.2f} tok/s={G/T:6.1f} | fit C0={1000*c0:5.2f} ms c={1000*cp:5.2f} ms/draft rho=c/C0={cp/c0:4.2f}")

if __name__ == "__main__":
    main()
