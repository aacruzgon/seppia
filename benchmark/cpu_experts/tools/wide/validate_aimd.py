"""Validate widesim_aimd against window14 base runs: per task, wide rounds by size and decode tok/s."""
import json, re, sys, statistics as st
sys.path.insert(0, '.')
from tasks import bench3, wide_set, prompt_text
from qwen4_tok import load
import widesim_aimd as A
tk = load()
prof = [1.00, 1.00, 0.94, 0.86, 0.78, 0.82, 0.80]
src = {n: (c, a) for n, c, a, _ in bench3()} | {n: (c, a) for n, c, a, _ in wide_set()}


def tasks_from(run):
    ej = json.load(open(f'logs/{run}.edit.json'))
    return [(e['task'], tk.encode(prompt_text(*src[e['task']])).ids, tk.encode(e['text']).ids) for e in ej]


def measured(run):
    t = open('logs/window14.out').read()
    b = re.split(r'^== \S+ ', t, flags=re.M)
    blk = [x for x in b if x.startswith(run)][0]
    out = {}
    for name, tps, w in re.findall(r'^\s+(\S+)\s+([\d.]+) tok/s.*?wide (\S+)$', blk, re.M):
        out[name] = (float(tps), {int(s): int(n) for s, n in re.findall(r'(\d+):(\d+)/', w)})
    return out


if __name__ == '__main__':
    T = tasks_from('base-r1'); M = measured('base-r1')
    rows = []
    for name, p, g in T:
        sims = [A.run(p, g, A.Policy(), prof, sd) for sd in range(4)]
        ms = st.mean(A.summarize(r)['ms'] for r in sims)
        w = A.summarize(sims[0])['wide']
        tps = len(g) / (ms / 1000)
        rows.append((M[name][0], tps))
        print(f"{name:22} meas {M[name][0]:6.1f} sim {tps:6.1f}  meas wide {dict(sorted(M[name][1].items()))}  sim wide {dict(sorted((k, v[0]) for k, v in w.items()))}")
    gm = st.geometric_mean([a for a, _ in rows]); gs = st.geometric_mean([b for _, b in rows])
    print(f'geomean measured {gm:.1f} sim {gs:.1f}; per-task |error| median {st.median(abs(b / a - 1) for a, b in rows) * 100:.1f}%')
