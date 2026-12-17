"""Score wide-verify policies on the bench's 3 edit tasks and the 116-task synthetic set, under two cost models."""
import sys, collections, statistics as st
sys.path.insert(0, '.')
from tasks import bench3, wide_set, prompt_text
from qwen4_tok import load
from widesim import *
tk = load()
prof = [1.00, 1.00, 0.94, 0.86, 0.78, 0.82, 0.80]
enc = lambda L: [(n, tk.encode(prompt_text(c, a)).ids, tk.encode(o).ids) for n, c, a, o in L]
B3, WS = enc(bench3()), enc(wide_set())
seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 4
for cname, cost in [('fixed 380 ms', cost_fixed), ('miss-scaled', cost_miss)]:
    pols = [Policy(), Policy('reset->32', reset_to=32), Policy('reset->64', reset_to=64),
            Policy('no reset', reset_on_draft=False), Policy('no reset, init 128', reset_on_draft=False, init_win=128),
            Policy('EV rule', expect=ev_rule(cost)), Policy('EV rule, ml>=8', expect=ev_rule(cost, floor_ml=8))]
    print(f'## cost model: {cname}')
    base = None
    for pol in pols:
        b = evaluate(B3, pol, prof, cost, seeds)
        w = evaluate(WS, pol, prof, cost, seeds)
        kinds = collections.defaultdict(list)
        for k, v in w.items():
            kinds[k.split(':')[1]].append(v)
        g = st.geometric_mean(list(w.values()))
        if base is None:
            base = (st.geometric_mean(list(b.values())), g, {k: st.geometric_mean(v) for k, v in kinds.items()})
        rel = lambda x, y: f'{100 * (x / y - 1):+5.1f}%'
        print(f"  {pol.name:20} bench3 {st.geometric_mean(list(b.values())):5.0f} ({rel(st.geometric_mean(list(b.values())), base[0])})"
              f"  wide-set {g:5.0f} ({rel(g, base[1])})  by kind: " +
              ' '.join(f"{k} {rel(st.geometric_mean(v), base[2][k])}" for k, v in sorted(kinds.items())))
