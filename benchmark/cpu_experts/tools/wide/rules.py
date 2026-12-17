"""Candidate wide-verify size rules for widesim.Policy(expect=...)."""


def only_big(min_k=127, need=64):
    def f():
        return (lambda ml, cnt, win, cap, cont, k: (min_k if (k >= 15 and cnt >= need and cap >= min_k) else 0)), None
    return f


def big_or_63():
    def f():
        def ch(ml, cnt, win, cap, cont, k):
            if k < 15: return 0
            if cnt >= 64: return 127
            if cnt >= 32: return 63
            return 0
        return ch, None
    return f


def hazard_gate(max_hazard, prior=(1.0, 200.0)):
    """127 when count>=64 and the request's miss rate per accepted token is below max_hazard, else drafter."""
    def f():
        s = {'m': prior[0], 't': prior[1]}
        def ch(ml, cnt, win, cap, cont, k):
            if k < 15 or cnt < 64: return 0
            return 127 if s['m'] / (s['m'] + s['t']) <= max_hazard else 0
        def ob(k, acc):
            s['t'] += acc; s['m'] += 1 if acc < k else 0
        return ch, ob
    return f
