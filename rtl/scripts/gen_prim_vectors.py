"""Unit-test vectors for the phase-1 arithmetic primitives, computed with the golden model's own functions.
Output: rtl/build/vec/<name>.hex, one test per line, space-separated two's-complement hex fields.
Usage: python3 rtl/scripts/gen_prim_vectors.py [n_per_test]"""
import math
import pathlib
import random
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from neurons.hw import golden as G  # noqa: E402
from neurons.hw import golden_train as GT  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
OUT = ROOT / "rtl/build/vec"
OUT.mkdir(parents=True, exist_ok=True)
rnd = random.Random(1234)
T = lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731


def hx(v, bits):
    v = int(v) & ((1 << bits) - 1)
    return f"{v:0{(bits + 3) // 4}x}"


def write(name, rows):
    with open(OUT / f"{name}.hex", "w") as f:
        for r in rows:
            f.write(" ".join(hx(v, b) for v, b in r) + "\n")
    print(f"{name}: {len(rows)}")


class FakeRNG:
    """Stands in for golden RNG: returns preset draws in call order."""
    def __init__(self, u):
        self.u = u

    def u32(self, *shape):
        return self.u.view(*shape)


def rand_signed(bits):
    """Random signed value with a random bit length up to `bits` (heavy on edge cases)."""
    bl = rnd.randint(0, bits - 1)
    v = rnd.getrandbits(bl) | (1 << bl >> 1 if bl else 0)
    if rnd.random() < 0.05:
        v = (1 << bl) - 1
    return -v if rnd.random() < 0.5 else v


def u32():
    return rnd.getrandbits(32)


# ---- bitlen (W = 64)
rows = []
for _ in range(N):
    x = rand_signed(64)
    rows.append([(x, 64), (int(G._bitlen(T([x]))[0]) if abs(x) < 2**53 else abs(x).bit_length(), 7)])
rows += [[(-(1 << 63), 64), (64, 7)], [(0, 64), (0, 7)], [(-1, 64), (1, 7)]]
write("bitlen", rows)

# ---- rshift_round (W = 64), shift amounts 0..70
rows = []
for _ in range(N):
    x = rand_signed(62)
    s = rnd.randint(0, 70)
    rows.append([(x, 64), (s, 7), (int(G.rshift_round(T([x]), T([s]))[0]), 64)])
write("rshift_round", rows)

# ---- srshift (W = 64)
rows = []
for _ in range(N):
    x = rand_signed(61)
    k = rnd.randint(0, 70) if rnd.random() < 0.3 else rnd.randint(0, 40)
    u = u32()
    y = int(G.srshift(T([x]), T([k]), FakeRNG(T([u])))[0])
    rows.append([(x, 64), (k, 7), (u, 32), (y, 64)])
write("srshift", rows)

# ---- shift (W = 64 in, 64 out), k in [-80, 30], left shifts kept in range
rows = []
for _ in range(N):
    k = rnd.randint(-80, 30)
    x = rand_signed(62 - max(k, 0) if k > 0 else 62)
    rows.append([(x, 64), (k, 24), (int(G.shift(T([x]), T([k]))[0]), 64)])
write("shift", rows)

# ---- requant of 16-element vectors (40-bit inputs), nearest and stochastic, 8 and 16 bits
rows = []
for _ in range(N // 16):
    bits = rnd.choice([8, 16])
    stoch = rnd.random() < 0.5
    top = rnd.randint(0, 40)
    m = [rand_signed(top) if top else 0 for _ in range(16)]
    if rnd.random() < 0.1:
        m = [0] * 16
    e = rnd.randint(-40, 20)
    us = [u32() for _ in range(16)]
    r = G.requant(T([m]), T([[e]]), bits, FakeRNG(T(us)) if stoch else None)
    for j in range(16):
        rows.append([(m[j], 40), (e, 24), (us[j], 32), (int(stoch), 1), (int(bits == 16), 1),
                     (int(r.m[0, j]), 16), (int(r.e[0, 0]), 24)])
write("requant", rows)

# ---- align of two 4-element vectors (mantissas up to 40 bits), including the 30-gap and 60-top limits
rows = []
for _ in range(N // 4):
    ta, tb = rnd.randint(0, 40), rnd.randint(0, 40)
    a = [rand_signed(ta) if ta else 0 for _ in range(4)]
    b = [rand_signed(tb) if tb else 0 for _ in range(4)]
    ea = rnd.randint(-60, 60)
    eb = ea + rnd.randint(-45, 45)
    if rnd.random() < 0.05:
        eb = -(1 << 20)                         # empty gradient buffer exponent
    ma, mb, er = G.align(G.BV(T([a]), T([[ea]])), G.BV(T([b]), T([[eb]])))
    for j in range(4):
        rows.append([(a[j], 40), (ea, 24), (b[j], 40), (eb, 24), (int(ma[0, j]), 64), (int(mb[0, j]), 64),
                     (int(er[0, 0]), 24)])
write("align", rows)

# ---- tanh / sigmoid
rows = []
for _ in range(N):
    m = rand_signed(40)
    e = rnd.randint(-45, 10)
    sig = rnd.random() < 0.5
    x = G.BV(T([[m]]), T([[e]]))
    y, sl = (G.sigmoid_q if sig else G.tanh_q)(x)
    rows.append([(m, 40), (e, 24), (int(sig), 1), (int(y.m[0, 0]), 16), (int(sl[0, 0]), 18)])
write("tanh", rows)

# ---- exp_q, z in [-2^20, 0]
rows = []
for _ in range(N):
    z = -rnd.randint(0, 1 << rnd.choice([8, 12, 16, 17, 20]))
    rows.append([(z, 32), (int(G.exp_q(T([z]))[0]), 17)])
rows.append([(0, 32), (int(G.exp_q(T([0]))[0]), 17)])
write("exp_q", rows)

# ---- log16_sqrt
lg = T(GT.LG64)
rows = []
for _ in range(N):
    vm = rnd.getrandbits(rnd.randint(1, 61)) | 1
    ve = rnd.randint(-200, 40)
    u = u32()
    ls = int(GT._log16_sqrt(T([vm]), T([ve]), FakeRNG(T([u])), lg)[0])
    rows.append([(vm, 64), (ve, 24), (u, 32), (ls, 29)])
write("log16_sqrt", rows)

# ---- hash32 and ARX (6 rounds, keys from a stream base)
rows = []
for _ in range(N):
    x = u32()
    rows.append([(x, 32), (int(G.hash32(T([x]))[0]), 32)])
write("hash32", rows)
rows = []
for _ in range(N // 8):
    seed, stream = rnd.getrandbits(16), rnd.choice([3, 4])
    base = int(G.hash32(T([(seed * 0x9E3779B1 + stream) & G.M32]))[0])
    keys = [int(v) & 0xFFFF for v in G.hash32(T([(base + 1 + i) & G.M32 for i in range(6)]))]
    for _ in range(8):
        x = u32()
        h = int(G.arx32(T([x]), keys)[0])
        rows.append([(seed, 32), (stream, 32), (base, 32)] + [(k, 16) for k in keys] + [(x, 32), (h, 32)])
write("arx32", rows)

# ---- isqrt (96-bit) and divide (64 / 48)
rows = []
for _ in range(N // 4):
    v = rnd.getrandbits(rnd.randint(1, 96))
    if rnd.random() < 0.1:
        r_ = rnd.getrandbits(rnd.randint(1, 48)); v = r_ * r_ - rnd.randint(0, 1) if r_ else 0
    rows.append([(v, 96), (math.isqrt(v), 48)])
rows += [[((1 << 96) - 1, 96), (math.isqrt((1 << 96) - 1), 48)], [(0, 96), (0, 48)]]
write("isqrt", rows)
rows = []
for _ in range(N // 4):
    n = rnd.getrandbits(rnd.randint(1, 64))
    d = rnd.getrandbits(rnd.randint(1, 48)) or 1
    rows.append([(n, 64), (d, 48), (n // d, 64), (n % d, 48)])
write("div", rows)
