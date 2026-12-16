#!/usr/bin/env python3
"""Expert-placement simulator on a Seppia decode routing trace (SEPPIA_ROUTE_TRACE file: 'SRTR' u32 x4 + tokens*layers*k u8).

Reports, per placement policy and VRAM slot budget, the share of routed expert evaluations served from VRAM (hit) and
the expert copies into VRAM per token (fills). Static profiles are fitted on the first half and evaluated on the second
half (out of sample) and also in sample.
"""
import argparse
import collections
import sys

import numpy as np

BYTES = [1.901] * 16 + [2.040] * 8 + [2.302] * 16  # MB per expert (UD-Q4_K_XL)


def load(path):
    raw = np.fromfile(path, dtype=np.uint8)
    hdr = raw[:16].view(np.uint32)
    assert hdr[0] == 0x52545253, 'not a SRTR trace'
    layers, k, tokens = int(hdr[1]), int(hdr[2]), int(hdr[3])
    tr = raw[16:16 + tokens * layers * k].reshape(tokens, layers, k)
    return tr, layers, k


def lru(tr, slots_per_layer):
    T, L, K = tr.shape
    hits = fills = 0
    for l in range(L):
        s = slots_per_layer[l]
        if s <= 0:
            fills += 0
            continue
        cache = collections.OrderedDict()
        col = tr[:, l, :]
        for t in range(T):
            cur = col[t]
            for e in cur:
                e = int(e)
                if e in cache:
                    hits += 1
                    cache.move_to_end(e)
                else:
                    fills += 1
                    cache[e] = True
                    if len(cache) > s:
                        cache.popitem(last=False)
    return hits / (T * L * K), fills / T


def lru_limited(tr, slots, max_fills, admit_after=1, window=64):
    """CPU serves every miss; at most `max_fills` misses per layer per token are copied into VRAM afterwards (LRU
    victim), and only experts missed `admit_after` times within the last `window` tokens. Hits counted before the
    copy lands (next token)."""
    T, L, K = tr.shape
    hits = fills = 0
    for l in range(L):
        cache = collections.OrderedDict()
        recent = collections.defaultdict(collections.deque)
        col = tr[:, l, :]
        for t in range(T):
            pending = []
            for e in col[t]:
                e = int(e)
                if e in cache:
                    hits += 1
                    cache.move_to_end(e)
                    continue
                q = recent[e]
                q.append(t)
                while q and q[0] <= t - window:
                    q.popleft()
                if len(q) >= admit_after:
                    pending.append(e)
            for e in pending[:max_fills]:
                fills += 1
                cache[e] = True
                if len(cache) > slots:
                    cache.popitem(last=False)
    return hits / (T * L * K), fills / T


def counts(tr):
    T, L, K = tr.shape
    c = np.zeros((L, 256), dtype=np.int64)
    for l in range(L):
        c[l] = np.bincount(tr[:, l, :].ravel(), minlength=256)
    return c


def static_hit(tr, resident):
    T, L, K = tr.shape
    hits = 0
    for l in range(L):
        hits += int(resident[l][tr[:, l, :]].sum())
    return hits / (T * L * K)


def static_sets(cnt, budget_slots, per_layer_cap=256, uniform=False):
    L = cnt.shape[0]
    res = np.zeros((L, 256), dtype=bool)
    if uniform:
        s = budget_slots // L
        for l in range(L):
            res[l, np.argsort(-cnt[l], kind='stable')[:s]] = True
        return res
    flat = [(cnt[l, e], l, e) for l in range(L) for e in range(256)]
    flat.sort(key=lambda x: -x[0])
    for _, l, e in flat[:budget_slots]:
        res[l, e] = True
    return res


def static_plus_adaptive(tr, cnt0, budget_slots, adaptive_frac, decay=0.7, every=4, max_swaps=2, margin=1.5):
    """Static core from the training profile plus per-layer adaptive slots, Strata-style: decayed counts, every
    `every` tokens swap the most-routed non-resident expert for the least-counted adaptive resident (at most
    `max_swaps` per layer per check) when its count exceeds margin x the victim's. Fills = swaps."""
    T, L, K = tr.shape
    core = static_sets(cnt0, int(budget_slots * (1 - adaptive_frac)))
    a_slots = int(budget_slots * adaptive_frac) // L
    hits = fills = 0
    for l in range(L):
        col = tr[:, l, :]
        score = np.zeros(256)
        adapt = set()
        for t in range(T):
            cur = col[t]
            for e in cur:
                e = int(e)
                if core[l, e] or e in adapt:
                    hits += 1
            score *= decay ** (1.0 / every)
            np.add.at(score, cur, 1.0)
            if a_slots and t % every == every - 1:
                cand = [e for e in np.argsort(-score)[:a_slots + max_swaps * 2] if not core[l, e] and e not in adapt]
                for e in cand[:max_swaps]:
                    if len(adapt) < a_slots:
                        adapt.add(int(e)); fills += 1
                        continue
                    victim = min(adapt, key=lambda x: score[x])
                    if score[e] > margin * score[victim]:
                        adapt.discard(victim); adapt.add(int(e)); fills += 1
    return hits / (T * L * K), fills / T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--budgets', type=int, nargs='+', default=[1990, 2260, 2560])
    ap.add_argument('--write-profile', help="write a Seppia SPRF profile (per layer, experts by count, descending)")
    a = ap.parse_args()
    tr, L, K = load(a.trace)
    if a.write_profile:
        c = counts(tr)
        with open(a.write_profile, 'wb') as f:
            f.write(np.array([0x46525053, 1, L, 256], dtype=np.uint32).tobytes())
            for l in range(L):
                f.write(np.argsort(-c[l], kind='stable').astype(np.uint16).tobytes())
                f.write(c[l].astype(np.uint32).tobytes())
        print(f'profile written to {a.write_profile}')
    T = tr.shape[0]
    half = T // 2
    train, test = tr[:half], tr[half:]
    print(f'trace {a.trace}: {T} tokens x {L} layers x top-{K}')
    c_train, c_all = counts(train), counts(tr)
    for B in a.budgets:
        s = B // L
        print(f'\n== budget {B} slots ({s}/layer uniform, {100*B/(L*256):.1f}% of experts)')
        h, f = lru(test, [s] * L)
        print(f'  LRU per layer, {s} slots, all layers           hit {h:.3f}  fills/token {f:.1f}  (test half)')
        if True:
            nl = min(L, B // 64)
            h2, f2 = lru(test, [64] * nl + [0] * (L - nl))
            print(f'  today: 64 LRU slots on {nl} layers, rest 0     hit {h2:.3f}  fills/token {f2:.1f}')
        for uni in (True, False):
            res = static_sets(c_train, B, uniform=uni)
            print(f'  static profile ({"uniform per layer" if uni else "global ranking  "}), out of sample   hit {static_hit(test, res):.3f}')
        res = static_sets(c_all, B)
        print(f'  static profile (global), in sample              hit {static_hit(tr, res):.3f}')
        for mf in (1, 2, 4):
            for adm in (1, 2):
                h4, f4 = lru_limited(test, s, mf, adm)
                print(f'  LRU, CPU serves misses, <= {mf} async fills/layer/token, admit after {adm} miss(es)   hit {h4:.3f}  fills/token {f4:.1f}')
        for frac in (0.1, 0.2):
            h3, f3 = static_plus_adaptive(test, c_train, B, frac)
            print(f'  static + {int(frac*100)}% adaptive (decayed counts)          hit {h3:.3f}  fills/token {f3:.2f}')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
