"""Read tokenizer metadata (tokens, merges, pre, token types) from a GGUF file header."""
import struct, sys
T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def read_meta(path, want=None):
    f = open(path, 'rb')
    assert f.read(4) == b'GGUF'
    ver, nt, nkv = struct.unpack('<IQQ', f.read(20))
    def rs():
        n, = struct.unpack('<Q', f.read(8)); return f.read(n).decode('utf-8', 'replace')
    def rv(t):
        if t == 8: return rs()
        if t == 9:
            at, n = struct.unpack('<IQ', f.read(12))
            if at == 8: return [rs() for _ in range(n)]
            fmt = T[at]; sz = struct.calcsize(fmt)
            return list(struct.unpack('<%d%s' % (n, fmt), f.read(n * sz)))
        fmt = T[t]; return struct.unpack('<' + fmt, f.read(struct.calcsize(fmt)))[0]
    meta = {}
    for _ in range(nkv):
        k = rs(); t, = struct.unpack('<I', f.read(4)); v = rv(t)
        if want is None or k.startswith(want): meta[k] = v
    return meta
if __name__ == '__main__':
    m = read_meta(sys.argv[1], 'tokenizer.')
    for k, v in m.items():
        print(k, (len(v), v[:5]) if isinstance(v, list) else (v if len(str(v)) < 300 else str(v)[:300]))
