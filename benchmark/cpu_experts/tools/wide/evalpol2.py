"""Simple implementable rules and cross-model robustness of the EV rule."""
import sys, collections, statistics as st
sys.path.insert(0, '.')
from tasks import bench3, wide_set, prompt_text
from qwen4_tok import load
from widesim import *
tk = load(); prof = [1.00, 1.00, 0.94, 0.86, 0.78, 0.82, 0.80]
enc = lambda L: [(n, tk.encode(prompt_text(c, a)).ids, tk.encode(o).ids) for n, c, a, o in L]
B3, WS = enc(bench3()), enc(wide_set())


from rules import only_big, big_or_63, hazard_gate


seeds = 3
for cname, cost in [('fixed', cost_fixed), ('miss', cost_miss)]:
    pols = [Policy(), Policy('no reset, init 128', reset_on_draft=False, init_win=128),
            Policy('127 only (cnt>=64)', expect=only_big()), Policy('127/63 by count', expect=big_or_63()),
            Policy('hazard gate 1/60', expect=hazard_gate(1 / 60)), Policy('hazard gate 1/100', expect=hazard_gate(1 / 100)),
            Policy('EV(fixed model)', expect=ev_rule(cost_fixed)), Policy('EV(miss model)', expect=ev_rule(cost_miss))]
    print(f'## true cost: {cname}')
    base = None
    for pol in pols:
        b = evaluate(B3, pol, prof, cost, seeds); w = evaluate(WS, pol, prof, cost, seeds)
        kinds = collections.defaultdict(list)
        for k, v in w.items(): kinds[k.split(':')[1]].append(v)
        gb, gw = st.geometric_mean(list(b.values())), st.geometric_mean(list(w.values()))
        worst = min(w[k] / base[3][k] for k in w) if base else 1.0
        if base is None: base = (gb, gw, {k: st.geometric_mean(v) for k, v in kinds.items()}, w)
        rel = lambda x, y: f'{100 * (x / y - 1):+5.1f}%'
        print(f"  {pol.name:20} bench3 {gb:4.0f} ({rel(gb, base[0])})  set {gw:4.0f} ({rel(gw, base[1])})  worst task {100*(worst-1):+5.1f}%  " +
              ' '.join(f"{k} {rel(st.geometric_mean(v), base[2][k])}" for k, v in sorted(kinds.items())))
