#!/usr/bin/env python3
"""Read GGUF tensor headers (no tensor data) and sum bytes by class: routed experts per layer, dense trunk, head, embeddings."""
import struct, sys, collections, re
BLK = {0:(1,4),1:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(32,24),8:(32,34),9:(32,36),10:(256,84),11:(256,110),12:(256,144),
       13:(256,176),14:(256,210),15:(256,292),16:(256,66),17:(256,74),18:(256,98),19:(256,50),20:(32,18),21:(256,110),
       22:(256,82),23:(256,136),24:(1,1),25:(1,2),26:(1,4),27:(1,8),28:(1,8),29:(256,56),30:(1,2),39:(32,17)}
NAME = {0:'f32',1:'f16',8:'q8_0',12:'q4_k',13:'q5_k',14:'q6_k',30:'bf16',23:'iq4_xs',20:'iq4_nl',11:'q3_k',10:'q2_k'}
def rd(f, fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))
def rstr(f): (n,) = rd(f,'Q'); return f.read(n).decode('utf-8','replace')
def skip_val(f, t):
    sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    if t in sz: return f.read(sz[t])
    if t == 8: return rstr(f)
    if t == 9:
        (at,) = rd(f,'I'); (n,) = rd(f,'Q')
        return [skip_val(f, at) for _ in range(n)]
    raise ValueError(t)
tensors = []
for path in sys.argv[1:]:
    with open(path,'rb') as f:
        assert f.read(4) == b'GGUF'
        (ver,) = rd(f,'I'); nt, nkv = rd(f,'QQ')
        for _ in range(nkv):
            k = rstr(f); (t,) = rd(f,'I'); v = skip_val(f,t)
            if any(s in k for s in ('expert','block_count','embedding_length','feed_forward','context_length')) and not isinstance(v,list):
                print('kv', k, v if not isinstance(v,bytes) else int.from_bytes(v,'little'))
        for _ in range(nt):
            name = rstr(f); (nd,) = rd(f,'I'); dims = rd(f,'Q'*nd); (t,) = rd(f,'I'); (off,) = rd(f,'Q')
            n = 1
            for d in dims: n *= d
            be, bb = BLK[t]
            tensors.append((name, dims, t, n // be * bb))
cls = collections.defaultdict(int); per_layer = collections.defaultdict(lambda: collections.defaultdict(int)); fmts = collections.defaultdict(set)
for name, dims, t, b in tensors:
    m = re.match(r'blk\.(\d+)\.(.*)', name)
    if m and '_exps' in name:
        L = int(m.group(1)); per_layer[L]['experts'] += b; fmts[L].add(m.group(2).split('.')[0]+':'+NAME.get(t,str(t)))
        cls['routed_experts'] += b
    elif m:
        per_layer[int(m.group(1))]['dense'] += b; cls['dense_layers'] += b
        if '_shexp' in name: cls['shared_expert'] += b
    else:
        cls[name] += b
GB = 1e9
for k, v in sorted(cls.items(), key=lambda x: -x[1])[:12]: print(f'{k:40s} {v/GB:8.3f} GB')
print('layer  experts_GB  per_expert_MB  dense_MB  formats')
for L in sorted(per_layer):
    e = per_layer[L]['experts']; print(f'{L:5d} {e/GB:10.3f} {e/256/1e6:12.3f} {per_layer[L]["dense"]/1e6:9.1f}  {sorted(fmts[L])}')
dense_tok = sum(v['dense'] for v in per_layer.values())
print(f'dense layer bytes total {dense_tok/GB:.3f} GB; experts total {cls["routed_experts"]/GB:.3f} GB; top-8 expert bytes/token {sum(v["experts"] for v in per_layer.values())/256*8/1e6:.1f} MB')
