"""Per edit task: decode tok/s, wide rounds by size (rounds/accepted/ms) from the serve log's last N perf lines. usage: wide_summary.py SERVE.log EDIT.json"""
import json, re, sys
log, ej = sys.argv[1], json.load(open(sys.argv[2]))
perf = [l for l in open(log) if '[seppia:perf]' in l][-len(ej):]
tot = {}
for e, l in zip(ej, perf):
    dec = float(re.search(r' decode=([\d.]+)s', l).group(1)); gen = int(re.search(r'generated=(\d+)', l).group(1))
    w = re.search(r'spec_wide=(\S+)', l); src = re.search(r'spec_src=(\S+)', l)
    print(f"  {e['task']:22} {gen / dec:6.1f} tok/s  gen {gen:5}  src {src.group(1) if src else '-':45} wide {w.group(1) if w else '-'}")
    for b, n, a, ms in re.findall(r'(\d+):(\d+)/(\d+)/([\d.]+)', w.group(1) if w else ''):
        t = tot.setdefault(int(b), [0, 0, 0.0]); t[0] += int(n); t[1] += int(a); t[2] += float(ms)
print('  wide by size (rounds, mean accepted, mean ms):', ', '.join(f"{b}: {t[0]}, {t[1] / t[0]:.1f}, {t[2] / t[0]:.0f}" for b, t in sorted(tot.items())))
