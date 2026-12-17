"""Replay of Seppia's DFlash2+suffix round selection on a known greedy output (tree mode, as in the edit bench).

Mirrors src/models/common/suffix.cpp (tier-1 lookup, pick_continuation) and HybridDFlash2::lookup_tree_wide /
on_wide_round in src/models/common/dflash2.cpp. Drafter (tree) rounds are drawn from an acceptance-by-position
profile, so a policy is judged on the mean over seeds rather than on one alignment of rounds.
"""
import random
from collections import defaultdict
from dataclasses import dataclass, field

MAX_MATCH, MAX_PROBE, MAX_TIES, WIDE_MAX = 64, 64, 16, 127


class Suffix:
    def __init__(self):
        self.h = []
        self.chain = defaultdict(list)

    def append(self, toks):
        for t in toks:
            self.h.append(t)
            i = len(self.h) - 1
            if i >= 2:
                self.chain[(self.h[i - 2], self.h[i - 1], t)].append(i)

    def lookup(self, cap):
        h = self.h
        q = len(h)
        if q < 4 or cap <= 0:
            return 0, 0, []
        lst = self.chain.get((h[-3], h[-2], h[-1]))
        if not lst:
            return 0, 0, []
        max_p = q - 2
        best, ties = 0, []
        for probed, p in enumerate(reversed(lst)):
            if probed >= MAX_PROBE:
                break
            if p > max_p:
                continue
            mb = min(MAX_MATCH, p + 1, q)
            ml = 3
            while ml < mb and h[p - ml] == h[q - 1 - ml]:
                ml += 1
            if ml > best:
                best, ties = ml, [p]
            elif ml == best and len(ties) < MAX_TIES:
                ties.append(p)
        if best < 3:
            return 0, 0, []
        out, active = [], ties
        for k in range(min(cap, WIDE_MAX)):
            freq = {}
            for p in active:
                a = p + 1 + k
                if a < q:
                    freq[h[a]] = freq.get(h[a], 0) + 1
            if not freq:
                break
            pick = max(freq.items(), key=lambda kv: kv[1])[0]  # first max in insertion order, as in C++
            out.append(pick)
            active = [p for p in active if p + 1 + k < q and h[p + 1 + k] == pick]
        return len(out), best, out


@dataclass
class Policy:
    """Current behaviour by default. Fields are the knobs a candidate may change."""
    name: str = 'current'
    init_win: int = 8
    reset_on_draft: bool = True
    reset_to: int = 8
    max_bucket: int = 127
    grow: str = 'double'          # 'double' | 'keep'
    shrink_half_below: float = 0.5
    min_ml_wide: int = 12         # match_len that triggers a wide verify on its own
    pad: bool = True              # pad the suffix continuation to the bucket size
    expect: object = None         # optional factory() -> (choose(ml, cnt, win, cap, cont, k_cur) -> k, observe(k, acc))


def tree_wide_k(m_count, ml, win, cap, pol):
    if cap < 15:
        return 0
    if not (m_count >= 8 and (ml >= pol.min_ml_wide or (win >= 16 and ml >= 6))):
        return 0
    eff = win
    if ml >= 12 and m_count >= 16:
        eff = max(eff, min(32, cap + 1))
    mb = min(pol.max_bucket, cap)
    if eff >= 128 and m_count >= 64 and mb >= 127:
        return 127
    if eff >= 64 and m_count >= 32 and mb >= 63:
        return 63
    if eff >= 32 and m_count >= 16 and mb >= 31:
        return 31
    if eff >= 16 and m_count >= 8 and mb >= 15:
        return 15
    if ml >= 12 and m_count >= 8 and mb >= 15:
        return 15
    return 0


def on_wide(win, k, acc, pol):
    t, n = k + 1, acc + 1
    if n >= t:
        return min(WIDE_MAX + 1, max(win, t) * 2) if pol.grow == 'double' else max(win, t)
    if n < pol.shrink_half_below * t:
        return max(8, min(win, t) // 2)
    return max(win, t)


@dataclass
class Trace:
    rounds: list = field(default_factory=list)  # (kind, k_proposed, accepted, emitted)


def run(prompt, truth, pol, draft_profile, seed, draft_k=7):
    """Return a Trace of rounds for generating `truth` (token list, EOS excluded) after `prompt`."""
    rng = random.Random(seed)
    s = Suffix()
    s.append(prompt)
    pos, win, tr = 0, pol.init_win, Trace()
    n = len(truth)
    choose, observe = pol.expect() if pol.expect is not None else (None, None)
    while pos < n:
        rem = n - pos
        cap = min(WIDE_MAX, rem + 1 - 1)
        cnt, ml, cont = s.lookup(min(cap, WIDE_MAX))
        k = tree_wide_k(cnt, ml, win, cap, pol) if cnt else 0
        if choose is not None and cnt:
            k = choose(ml, cnt, win, cap, cont, k)
        if k >= 15:
            prop = cont[:k] if (len(cont) >= k or not pol.pad) else cont + [cont[-1]] * (k - len(cont))
            acc = 0
            while acc < len(prop) and pos + acc < n and prop[acc] == truth[pos + acc]:
                acc += 1
            emit = min(acc + 1, rem)
            tr.rounds.append(('wide', len(prop), acc, emit))
            win = on_wide(win, len(prop), acc, pol)
            if observe is not None:
                observe(len(prop), acc)
        else:
            if pol.reset_on_draft:
                win = pol.reset_to
            a = 0
            while a < draft_k and rng.random() < draft_profile[a]:
                a += 1
            emit = min(a + 1, rem)
            tr.rounds.append(('draft', draft_k, a, emit))
        s.append(truth[pos:pos + emit])
        pos += emit
    return tr


def summary(tr):
    w = [r for r in tr.rounds if r[0] == 'wide']
    d = [r for r in tr.rounds if r[0] == 'draft']
    return dict(wide=len(w), wide_acc=sum(r[2] for r in w), wide_prop=sum(r[1] for r in w),
                draft=len(d), draft_acc=sum(r[2] for r in d),
                buckets={b: sum(1 for r in w if r[1] == b) for b in (15, 31, 63, 127)})


# ---- cost models and policy evaluation ----
MISS = {15: 24.5, 31: 38.8, 63: 58.7, 127: 81.7}   # experts per layer outside a 40-slot hot set (route trace)


def cost_fixed(kind, k, ms_wide=372.0, ms_draft=37.0):
    return ms_wide if kind == 'wide' else ms_draft


def cost_miss(kind, k, c0=60.0, ms_draft=37.0):
    c1 = (372.0 - c0) / 75.0
    return c0 + c1 * MISS[k] if kind == 'wide' else ms_draft


def evaluate(tasks, pol, profile, cost, seeds=8):
    out = {}
    for name, p, g in tasks:
        ts = []
        for sd in range(seeds):
            tr = run(p, g, pol, profile, sd)
            ms = sum(cost(r[0], r[1]) for r in tr.rounds)
            ts.append(len(g) / (ms / 1000.0))
        out[name] = sum(ts) / len(ts)
    return out


def ev_rule(cost, hazard_prior=(1.0, 200.0), ms_draft=37.0, draft_tokens=6.3, floor_ml=12):
    """Factory: pick k in {0,15,31,63,127} maximizing expected tokens per ms under a geometric miss hazard
    learned per request from wide-round outcomes (misses / accepted tokens, with a prior)."""
    def factory():
        st = {'miss': hazard_prior[0], 'tok': hazard_prior[1]}

        def choose(ml, cnt, win, cap, cont, k_cur):
            if k_cur < 15 and ml < floor_ml:
                return k_cur
            h = st['miss'] / (st['miss'] + st['tok'])
            q = 1.0 - h
            best_k, best_rate = 0, draft_tokens / ms_draft
            for k in (15, 31, 63, 127):
                if k > cap or cnt < min(k, 64):
                    continue
                e_acc = q * (1 - q ** k) / (1 - q) if h > 0 else k
                rate = (e_acc + 1) / cost('wide', k)
                if rate > best_rate:
                    best_k, best_rate = k, rate
            return best_k if best_k else (k_cur if k_cur and ml >= floor_ml and False else 0)

        def observe(k, acc):
            st['tok'] += acc
            st['miss'] += 1 if acc < k else 0
        return choose, observe
    return factory
