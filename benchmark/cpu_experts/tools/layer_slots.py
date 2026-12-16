#!/usr/bin/env python3
"""Per-layer LRU hit rate vs slots from a routing trace: is a non-uniform slot trim better than a uniform one?
usage: layer_slots.py TRACE.srtr [base_slots] [trim_per_layer]"""
import sys, numpy as np
raw = np.fromfile(sys.argv[1], dtype=np.uint8)
magic, L, k, T = raw[:16].view(np.uint32)
tr = raw[16:16 + T * L * k].reshape(T, L, k)
base = int(sys.argv[2]) if len(sys.argv) > 2 else 57
trim = int(sys.argv[3]) if len(sys.argv) > 3 else 4
lo, hi = base - 3 * trim, base

def lru_hits(seq, slots_list):
    # stack distances: hits with S slots = accesses whose LRU stack distance < S (token-batched: 8 experts per token)
    out = {s: 0 for s in slots_list}
    stack = []
    for row in seq:
        for e in row:
            e = int(e)
            if e in stack:
                d = stack.index(e)
                for s in slots_list:
                    if d < s: out[s] += 1
                stack.pop(d)
            stack.insert(0, e)
    return out

S = list(range(lo, hi + 1))
H = np.zeros((L, len(S)))
for l in range(L):
    h = lru_hits(tr[:, l, :], S)
    H[l] = [h[s] for s in S]
n = T * k
uni = H[:, S.index(hi - trim)].sum() / (n * L)
full = H[:, S.index(hi)].sum() / (n * L)
# greedy non-uniform: remove trim*L slots one at a time from the layer losing the fewest hits
cur = np.full(L, len(S) - 1)
for _ in range(trim * L):
    loss = [H[l, cur[l]] - H[l, cur[l] - 1] if cur[l] > 0 else 1e18 for l in range(L)]
    j = int(np.argmin(loss)); cur[j] -= 1
nonuni = sum(H[l, cur[l]] for l in range(L)) / (n * L)
print(f"tokens {T}, layers {L}: LRU hit rate with {hi} slots everywhere {full:.4f}; uniform {hi-trim} {uni:.4f}; "
      f"non-uniform same total {nonuni:.4f}")
print("non-uniform slots per layer:", [S[c] for c in cur])
print("per-layer hit rate at", hi, ":", [round(H[l, -1] / n, 3) for l in range(L)])
