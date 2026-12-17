#!/usr/bin/env python3
"""randinit.py <shape.weights> <out.weights> [seed]: a network of the same shape with random weights.

Kernels are He-normal (standard deviation sqrt(2 / fan-in), fan-in = all but the last dimension), the output
kernel is scaled down 100x so every value starts near zero, and biases are zero. Only the variable names and
shapes are read from <shape.weights>; none of its values are used."""
import random, struct, sys
src, out = sys.argv[1], sys.argv[2]
rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
b = open(src, 'rb').read()
assert b[:4] == b'WTCK'
count = struct.unpack('<I', b[8:12])[0]
o = bytearray(b[:12]); at = 12
for k in range(count):
    nl = struct.unpack('<I', b[at:at + 4])[0]; name = b[at + 4:at + 4 + nl].decode()
    rank = struct.unpack('<I', b[at + 4 + nl:at + 8 + nl])[0]
    dims = struct.unpack('<%dI' % rank, b[at + 8 + nl:at + 8 + nl + 4 * rank])
    head = at + 8 + nl + 4 * rank
    o += b[at:head]
    n = 1
    for d in dims: n *= d
    if name.endswith('kernel'):
        fanin = n // dims[-1]
        sd = (2.0 / fanin) ** 0.5 * (0.01 if name.startswith('out') else 1.0)
        vals = [rng.gauss(0, sd) for _ in range(n)]
    else:
        vals = [0.0] * n
    o += struct.pack('<%df' % n, *vals)
    at = head + 4 * n
assert at == len(b)
open(out, 'wb').write(o)
