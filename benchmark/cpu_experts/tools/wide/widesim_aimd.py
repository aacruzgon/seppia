"""Replay of the non-tree hybrid DFlash2 + suffix round selection (the path the edits take with this checkpoint).

Mirrors:
- draft::lookup_wide_suffix and SuffixAimd (src/models/common/suffix.h), slow start on (default with --cpu-experts);
- WideVerifyPolicy::plan / bucket_draft_tokens (src/models/common/spec_helpers.h): raw count bucketed down to 15/31/63/127;
- the spec loop's host-suffix probe (src/models/qwen4/spec.cpp): wide_raw >= 8 but no bucket -> a 7-token probe round;
- note_round -> note_probe_round -> on_probe_hit (fully accepted probe opens the window to 16);
- HybridDFlash2::propose/advance non-tree branch: override proposals of <= 7 strong-match tokens (sfx rounds).
Drafter rounds are drawn from an acceptance-by-position profile.
"""
import random
from dataclasses import dataclass
from widesim import Suffix

MIN_TOK, INIT_TOK, WIDE_MAX, DECODE_M = 8, 16, 127, 8
COST = {15: 147.0, 31: 217.0, 63: 310.0, 127: 395.0}   # window14 spec_wide, ms per wide verify
MS_DRAFT = 37.0                                         # a 7-draft chain round at edit context (window12 fit)


class Aimd:
    def __init__(self, slow=True):
        self.slow = slow
        self.win = MIN_TOK if slow else INIT_TOK

    def allows_fast(self):
        return not self.slow or self.win >= INIT_TOK

    def probe_hit(self):
        self.win = max(self.win, INIT_TOK)

    def on_round(self, prop, acc, pol):
        if prop < MIN_TOK:
            return
        acc = max(0, min(acc, prop))
        if acc * 4 >= prop * 3:
            self.win = min(WIDE_MAX, self.win * 2)
        elif acc * 2 < prop:
            self.win = max(pol.floor_win, self.win // 2)


def is_strong_wide(cnt, ml, win):
    if cnt < MIN_TOK:
        return False
    return ml >= 10 or (ml >= 8 and cnt >= 16) or (win >= 16 and ml >= 6)


@dataclass
class Policy:
    name: str = 'current'
    rule: str = 'window'        # 'window' (today) | 'count' | 'count127'
    min_bucket: int = 15        # buckets below this become a probe/drafter round
    floor_win: int = MIN_TOK
    slow: bool = True


def bucket(raw, pol):
    if raw < 15:
        return 0
    b = 127 if raw >= 127 else 63 if raw >= 63 else 31 if raw >= 31 else 15
    return b if b >= pol.min_bucket else 0


def plan(s, aimd, pol, cap=WIDE_MAX):
    """Return (bucket k, raw, continuation)."""
    base = aimd.win
    fast = min(cap, max(base, 32))
    rule = pol.rule
    if rule == 'count_gated':
        rule = 'count' if aimd.allows_fast() else 'window'
    if rule == 'window':
        probe = min(cap, fast)
    else:
        probe = cap
    cnt, ml, cont = s.lookup(probe)
    if not is_strong_wide(cnt, ml, base) or cnt < MIN_TOK:
        return 0, 0, cont
    if rule == 'window':
        eff = fast if (aimd.allows_fast() and ml >= 8 and cnt >= 32) else base
        raw = min(cnt, min(probe, eff))
    else:
        raw = cnt
    return bucket(raw, pol), raw, cont


def run(prompt, truth, pol, profile, seed):
    rng = random.Random(seed)
    s = Suffix(); s.append(prompt)
    aimd = Aimd(pol.slow)
    pos, rounds, n = 0, [], len(truth)
    while pos < n:
        k, raw, cont = plan(s, aimd, pol)
        if k:
            prop = cont[:k] if len(cont) >= k else cont + [cont[-1]] * (k - len(cont))
            acc = 0
            while acc < k and pos + acc < n and prop[acc] == truth[pos + acc]:
                acc += 1
            emit = min(acc + 1, n - pos)
            rounds.append(('wide', k, acc, emit))
            aimd.on_round(k, acc, pol)
        elif raw >= DECODE_M:
            kd = min(7, raw)
            acc = 0
            while acc < kd and pos + acc < n and cont[acc] == truth[pos + acc]:
                acc += 1
            emit = min(acc + 1, n - pos)
            rounds.append(('host', kd, acc, emit))
            if kd >= 2 and acc >= kd:
                aimd.probe_hit()
        else:
            a = 0
            while a < 7 and rng.random() < profile[a]:
                a += 1
            emit = min(a + 1, n - pos)
            rounds.append(('draft', 7, a, emit))
        s.append(truth[pos:pos + emit])
        pos += emit
    return rounds


def cost(r):
    return COST[r[1]] if r[0] == 'wide' else MS_DRAFT


def summarize(rounds):
    w = {}
    for r in rounds:
        if r[0] == 'wide':
            t = w.setdefault(r[1], [0, 0]); t[0] += 1; t[1] += r[2]
    return dict(wide=w, host=sum(1 for r in rounds if r[0] == 'host'), draft=sum(1 for r in rounds if r[0] == 'draft'),
                ms=sum(cost(r) for r in rounds))
