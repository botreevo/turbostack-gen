import sys, struct
# soup.py out.weights in1.weights in2.weights ...: average the variables of WTCK checkpoints of the same shape
def read(p):
    b = open(p, 'rb').read(); assert b[:4] == b'WTCK'
    return b
ins = [read(p) for p in sys.argv[2:]]
hdr = ins[0][:12]; count = struct.unpack('<I', hdr[8:12])[0]
out = bytearray(hdr); at = 12
for k in range(count):
    nl = struct.unpack('<I', ins[0][at:at+4])[0]; head_end = at + 4 + nl
    rank = struct.unpack('<I', ins[0][head_end:head_end+4])[0]
    dims = struct.unpack('<%dI' % rank, ins[0][head_end+4:head_end+4+4*rank])
    n = 1
    for d in dims: n *= d
    dstart = head_end + 4 + 4*rank
    out += ins[0][at:dstart]
    vals = [struct.unpack('<%df' % n, b[dstart:dstart+4*n]) for b in ins]
    avg = [sum(v[i] for v in vals) / len(vals) for i in range(n)]
    out += struct.pack('<%df' % n, *avg)
    at = dstart + 4*n
assert at == len(ins[0])
open(sys.argv[1], 'wb').write(out)
