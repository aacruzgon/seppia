"""Score rules on the AIMD path with window14's measured costs: window14's 18 real outputs (base-r1, base-r2) and the 116 synthetic edits."""
import sys, collections, statistics as st
sys.path.insert(0, '.')
from tasks import wide_set, prompt_text
from qwen4_tok import load
import widesim_aimd as A
from validate_aimd import tasks_from
tk = load(); prof = [1.00, 1.00, 0.94, 0.86, 0.78, 0.82, 0.80]
R1, R2 = tasks_from('base-r1'), tasks_from('base-r2')
WS = [(n, tk.encode(prompt_text(c, a)).ids, tk.encode(o).ids) for n, c, a, o in wide_set()]
seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def score(T, pol):
    out = {}
    for name, p, g in T:
        ms = st.mean(A.summarize(A.run(p, g, pol, prof, sd))['ms'] for sd in range(seeds))
        out[name] = len(g) / (ms / 1000)
    return out


pols = [A.Policy(), A.Policy('count, all buckets', rule='count'), A.Policy('count, 127 only', rule='count', min_bucket=127),
        A.Policy('count gated by window>=16', rule='count_gated'), A.Policy('count gated, 127 only', rule='count_gated', min_bucket=127)]
base = None
for pol in pols:
    res = [score(T, pol) for T in (R1, R2, WS)]
    if base is None:
        base = res
    rel = lambda r, b: st.geometric_mean([r[k] / b[k] for k in r])
    worst = min(min(r[k] / b[k] for k in r) for r, b in zip(res, base))
    kinds = collections.defaultdict(list)
    for k in res[2]:
        kinds[k.split(':')[1]].append(res[2][k] / base[2][k])
    w = sorted((res[2][k] / base[2][k], k) for k in res[2])[:3] + sorted((r[k] / b[k], k) for r, b in zip(res[:2], base[:2]) for k in r)[:2]
    print(f"{pol.name:26} w14-r1 {100*(rel(res[0],base[0])-1):+5.1f}%  w14-r2 {100*(rel(res[1],base[1])-1):+5.1f}%  116-set {100*(rel(res[2],base[2])-1):+5.1f}%  worst task {100*(worst-1):+6.1f}%  | " +
          ' '.join(f"{k} {100*(st.geometric_mean(v)-1):+5.1f}%" for k, v in sorted(kinds.items())), flush=True)
    print('    worst:', ', '.join(f"{k} {100*(v-1):+.1f}%" for v, k in w))
