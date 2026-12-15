# widen_conv.py in.weights out.weights CH: widen the first convolution to CH channels; the new channels get random
# kernels and zero outgoing weights, so the network's outputs are unchanged.
import struct, sys, numpy as np
src, dst, ch = sys.argv[1], sys.argv[2], int(sys.argv[3])
b = open(src, 'rb').read()
head = b[:12]; n = struct.unpack_from('<I', b, 8)[0]; at = 12; vs = []
for k in range(n):
    nl = struct.unpack_from('<I', b, at)[0]; name = b[at + 4:at + 4 + nl]; at += 4 + nl
    r = struct.unpack_from('<I', b, at)[0]; shape = list(struct.unpack_from('<%dI' % r, b, at + 4)); at += 4 + 4 * r
    cnt = int(np.prod(shape)); d = np.frombuffer(b, '<f4', cnt, at).reshape(shape).copy(); at += 4 * cnt
    vs.append((name, d))
assert at == len(b)
rng = np.random.default_rng(1)
def pad(d, axis, fill):
    old = d.shape[axis]; extra = list(d.shape); extra[axis] = ch - old
    return np.concatenate([d, fill(extra)], axis=axis).astype('<f4')
k0 = vs[0][1]; print('shapes', [v[1].shape for v in vs])
vs[0] = (vs[0][0], pad(k0, 3, lambda s: rng.normal(0, k0.std(), s)))
vs[1] = (vs[1][0], pad(vs[1][1], 0, lambda s: rng.normal(0, vs[1][1].std(), s)))
vs[2] = (vs[2][0], pad(vs[2][1], 2, np.zeros))
vs[4] = (vs[4][0], pad(vs[4][1], 2, np.zeros))
out = bytearray(head)
for name, d in vs:
    out += struct.pack('<I', len(name)) + name + struct.pack('<I', d.ndim) + struct.pack('<%dI' % d.ndim, *d.shape) + d.astype('<f4').tobytes()
open(dst, 'wb').write(out); print('new', [v[1].shape for v in vs])
