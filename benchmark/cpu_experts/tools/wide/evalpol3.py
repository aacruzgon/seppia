import sys, statistics as st
sys.path.insert(0, '.')
from tasks import bench3, wide_set, prompt_text
from qwen4_tok import load
from widesim import *
from rules import big_or_63
ENC = lambda L: [(n, tk.encode(prompt_text(c, a)).ids, tk.encode(o).ids) for n, c, a, o in L]
tk = load()
prof = [1.00, 1.00, 0.94, 0.86, 0.78, 0.82, 0.80]
enc = ENC
B3 = enc(bench3()); WS = enc(wide_set())
for cname, cost in [('fixed', cost_fixed), ('miss', cost_miss)]:
    cur = evaluate(B3, Policy(), prof, cost, 4); new = evaluate(B3, Policy('c', expect=big_or_63()), prof, cost, 4)
    print(cname, 'bench3 current', {k[:8]: round(v) for k, v in cur.items()}, ' rule', {k[:8]: round(v) for k, v in new.items()}, ' measured {fnmatch 203, shlex 233/252, textwrap 279}')
    cw = evaluate(WS, Policy(), prof, cost, 3); nw = evaluate(WS, Policy('c', expect=big_or_63()), prof, cost, 3)
    r = sorted((nw[k] / cw[k] - 1, k) for k in cw)
    print('  worst 6:', ', '.join(f'{k} {100*v:+.1f}%' for v, k in r[:6]))
    print('  share of tasks that lose:', sum(1 for v, _ in r if v < 0), 'of', len(r))
