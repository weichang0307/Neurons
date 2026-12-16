"""Layer-level vectors for the matrix engine (phase 2), computed with the golden model.

Each case loads a layer (W, b, inputs, deltas, gradient-buffer state) into the engine memories, runs
F (y = W x + b), G (gradient + bias buffers += ...) and B (dx = W^T d), and checks every result word.
The golden calls are the real ones: linear/requant (forward) and GoldenTrainer.lin_b (backward: _acc_grad then
the dx requant), with CFG = the RTL target (ARX streams 3-4, 16-element gradient blocks).

Script format (rtl/build/vec/mx_layers.hex), hex fields:
  10 id M K B                    case marker
  2  addr d0..d15                weight memory: word addr of banks 0..15
  3  lane addr e0..e15           lane memory word
  4  lane addr exp               exponent of the vector starting at addr
  5  addr exp e0..e15            gradient-buffer block
  6  k0..k5                      stream-3 round keys
  1  <19 descriptor fields>      run one matrix operation (mx_desc_t in wm_pkg.v order)
  7  lane addr e0..e15           check lane memory word
  8  lane addr exp               check exponent
  9  addr exp e0..e15            check gradient-buffer block
"""
import pathlib
import random
import sys
import types

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from neurons.hw import golden as G  # noqa: E402

G.CFG["arx_streams"] = (3, 4)
G.CFG["gbuf_block"] = 16
from neurons.hw import golden_train as GT  # noqa: E402

OUT = ROOT / "rtl/build/vec"
OUT.mkdir(parents=True, exist_ok=True)
rnd = random.Random(7)
torch.manual_seed(7)
T = lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731
EW = 24
W_BASE, B_BASE = 0, 3584
X_ADDR, D_ADDR, O_ADDR = 0, 64, 128
GW_BASE, GB_BASE = 0, 3584
cdiv = lambda a, b: -(-a // b)  # noqa: E731


def hx(v, bits):
    return f"{int(v) & ((1 << bits) - 1):x}"


class Script:
    def __init__(self):
        self.lines = []

    def add(self, op, *fields):
        self.lines.append(" ".join([str(op)] + [hx(v, b) for v, b in fields]))


def wlayout(Wm: torch.Tensor):
    """Skewed column-tile-major layout of an R x C matrix: {addr: [16 bank words]}."""
    R, C = Wm.shape
    words = {}
    for t in range(cdiv(C, 16)):
        for r in range(R):
            row = [0] * 16
            for cc in range(16):
                c = 16 * t + cc
                row[(r % 16 + cc) % 16] = int(Wm[r, c]) if c < C else 0
            words[t * R + r] = row
    return words


def rand_mant(shape, bits, scale=1.0):
    lim = (1 << (bits - 1)) - 1
    return (torch.randn(shape) * lim * scale / 2.5).round().clamp(-lim, lim).to(torch.int64)


def lane_words(m: torch.Tensor):
    """(n,) mantissas -> list of 16-element words, zero padded."""
    n = m.shape[0]
    pad = torch.zeros(cdiv(n, 16) * 16, dtype=torch.int64)
    pad[:n] = m
    return pad.view(-1, 16).tolist()


def emit_lane(sc, op, lane, addr, m):
    for i, w in enumerate(lane_words(m)):
        sc.add(op, (lane, 8), (addr + i, 16), *[(v, 16) for v in w])


def emit_gbuf(sc, op, base, gb):
    for i in range(gb.rows * gb.nb):
        sc.add(op, (base + i, 16), (int(gb.eb[i, 0]), EW), *[(int(v), 16) for v in gb.bm[i]])


def desc(mode, M, K, nl, **kw):
    f = dict(w_base=W_BASE, w_e=0, bias_en=0, b_base=B_BASE, b_e=0, in_addr=X_ADDR, d_addr=D_ADDR,
             out_addr=O_ADDR, out_b16=0, stoch=0, rng_idx0=0, rng_idx1=0,
             g_base=GW_BASE, gb_base=GB_BASE)
    f.update(kw)
    order = [(mode, 2), (M, 10), (K, 10), (nl, 4), (f["w_base"], 14), (f["w_e"], EW), (f["bias_en"], 1),
             (f["b_base"], 14), (f["b_e"], EW), (f["in_addr"], 10), (f["d_addr"], 10),
             (f["out_addr"], 10), (f["out_b16"], 1), (f["stoch"], 1),
             (f["rng_idx0"], 32), (f["rng_idx1"], 32), (f["g_base"], 15), (f["gb_base"], 15), (0, 1), (0, 5), (0, 10), (0, 10)]
    return order


def case(sc, cid, M, K, B, in_bits, out_bits, prefill=True, e_spread=6):
    seed = rnd.getrandbits(16)
    name = "L"
    W = G.QTensor(rand_mant((M, K), 16, rnd.choice([0.3, 1.0])), rnd.randint(-19, -12))
    bias = G.QTensor(rand_mant((M,), 16), W.e + rnd.randint(-12, 40))
    ex = [rnd.randint(-10, 2) for _ in range(B)]
    x = G.BV(rand_mant((B, K), in_bits), T(ex).view(B, 1))
    if rnd.random() < 0.5:                              # post-ReLU style input
        x = G.BV(x.m.clamp_min(0), x.e)
    ed0 = rnd.randint(-30, -10)
    edl = [ed0 + rnd.randint(-e_spread, e_spread) for _ in range(B)]
    if B > 2 and rnd.random() < 0.5:
        edl[1] -= 40                                    # a lane far below the others (large right shifts)
    dlt = G.BV(rand_mant((B, M), 16, rnd.choice([0.05, 1.0])), T(edl).view(B, 1))

    # ---- forward
    s0 = G.STATS.get("acc_sat", 0)
    G.STATS["acc_sat"] = s0
    a = G.linear(W, bias, x)
    nsat = G.STATS["acc_sat"] - s0
    y = G.requant(a.m, a.e, out_bits)

    # ---- backward (real golden trainer methods on a stand-in object)
    rng = G.RNG(seed, 3, "cpu")
    ns = types.SimpleNamespace(P={f"{name}.w": W, f"{name}.b": bias}, rng_b=rng,
                               grads={f"{name}.w": GT.GradBuf((M, K), "cpu"), f"{name}.b": GT.GradBuf((M,), "cpu")})
    ns._acc_grad = lambda n_, dy, xq: GT.GoldenTrainer._acc_grad(ns, n_, dy, xq)
    if prefill:                                         # earlier contributions already in the buffers
        x0 = G.BV(rand_mant((B, K), in_bits), T(ex).view(B, 1) + 1)
        d0 = G.BV(rand_mant((B, M), 16), T(edl).view(B, 1) + rnd.randint(-3, 3))
        ns._acc_grad(name, d0, x0)
    rng.ctr.fill_(rnd.getrandbits(32) if rnd.random() < 0.5 else 0xFFFFFF00 + rnd.randint(0, 255))
    ctr0 = int(rng.ctr)
    gw0 = GT.GradBuf((M, K), "cpu"); gw0.mp.copy_(ns.grads[f"{name}.w"].mp); gw0.eb.copy_(ns.grads[f"{name}.w"].eb)
    gb0 = GT.GradBuf((M,), "cpu"); gb0.mp.copy_(ns.grads[f"{name}.b"].mp); gb0.eb.copy_(ns.grads[f"{name}.b"].eb)
    dx = GT.GoldenTrainer.lin_b(ns, name, dlt, x)
    kt, mt = cdiv(K, 16), cdiv(M, 16)
    n_w, n_b = M * kt * 16, mt * 16
    assert int(rng.ctr) == (ctr0 + n_w + n_b + B * K) & 0xFFFFFFFF

    # ---- script
    sc.add(10, (cid, 16), (M, 16), (K, 16), (B, 8))
    sc.add(6, *[(k, 16) for k in rng.keys])
    for addr, row in wlayout(W.m).items():
        sc.add(2, (W_BASE + addr, 16), *[(v, 16) for v in row])
    bpad = torch.zeros(mt * 16, dtype=torch.int64); bpad[:M] = bias.m
    for addr, row in wlayout(bpad.view(mt, 16)).items():
        sc.add(2, (B_BASE + addr, 16), *[(v, 16) for v in row])
    for b in range(B):
        emit_lane(sc, 3, b, X_ADDR, x.m[b]); sc.add(4, (b, 8), (X_ADDR, 16), (int(x.e[b, 0]), EW))
        emit_lane(sc, 3, b, D_ADDR, dlt.m[b]); sc.add(4, (b, 8), (D_ADDR, 16), (int(dlt.e[b, 0]), EW))
    emit_gbuf(sc, 5, GW_BASE, gw0)
    emit_gbuf(sc, 5, GB_BASE, gb0)
    # F
    sc.add(1, *desc(0, M, K, B, w_e=W.e, bias_en=1, b_e=bias.e, out_b16=int(out_bits == 16)))
    sc.add(12, (int(nsat > 0), 8))
    for b in range(B):
        emit_lane(sc, 7, b, O_ADDR, y.m[b]); sc.add(8, (b, 8), (O_ADDR, 16), (int(y.e[b, 0]), EW))
    # G
    sc.add(1, *desc(2, M, K, B, w_e=W.e, rng_idx0=ctr0, rng_idx1=(ctr0 + n_w) & 0xFFFFFFFF))
    emit_gbuf(sc, 9, GW_BASE, ns.grads[f"{name}.w"])
    emit_gbuf(sc, 9, GB_BASE, ns.grads[f"{name}.b"])
    # B
    sc.add(1, *desc(1, M, K, B, w_e=W.e, in_addr=D_ADDR, out_b16=1, stoch=1,
                    rng_idx0=(ctr0 + n_w + n_b) & 0xFFFFFFFF))
    for b in range(B):
        emit_lane(sc, 7, b, O_ADDR, dx.m[b]); sc.add(8, (b, 8), (O_ADDR, 16), (int(dx.e[b, 0]), EW))


CASES = [  # M, K, lanes, in bits, out bits   (shapes of the real layers)
    (128, 128, 8, 8, 8),     # dec0 / upd1 / rew0-like
    (15, 128, 8, 8, 8),      # dec1: partial row tile
    (384, 128, 8, 16, 16),   # gi / gh
    (128, 6, 8, 8, 8),       # act_proj: K < 16
    (128, 159, 8, 8, 8),     # upd0: K = 159
    (1, 64, 8, 8, 8),        # rew1: one output
    (64, 128, 3, 8, 8),      # partial lanes
    (128, 128, 1, 16, 16),   # one lane (OBSERVE / COMMIT)
]
def sat_case(sc, cid):
    """F layer whose accumulator + bias overflows 40 bits in the drain (K = 384, all products 2^30, bias shifted up 23
    bits): golden saturation, the STATUS.ACC_SAT source. The MAC sum itself stays below 2^39 for K <= 511 (the chip's
    layers have K <= 384), so only the drain can saturate."""
    M, K, B = 16, 384, 2
    W = G.QTensor(torch.full((M, K), 32767, dtype=torch.int64), -15)
    W.m[1::2] = -32767                                 # odd rows saturate negative
    bias = G.QTensor(torch.full((M,), 32767, dtype=torch.int64), W.e + 23)
    bias.m[1::2] = -32767
    x = G.BV(torch.full((B, K), 32767, dtype=torch.int64), T([[0], [-3]]))
    s0 = G.STATS.get("acc_sat", 0)
    G.STATS["acc_sat"] = s0
    a = G.linear(W, bias, x)
    assert G.STATS["acc_sat"] - s0 > 0
    y = G.requant(a.m, a.e, 16)
    sc.add(10, (cid, 16), (M, 16), (K, 16), (B, 8))
    for addr, row in wlayout(W.m).items():
        sc.add(2, (W_BASE + addr, 16), *[(v, 16) for v in row])
    for addr, row in wlayout(bias.m.view(1, 16)).items():
        sc.add(2, (B_BASE + addr, 16), *[(v, 16) for v in row])
    for b in range(B):
        emit_lane(sc, 3, b, X_ADDR, x.m[b]); sc.add(4, (b, 8), (X_ADDR, 16), (int(x.e[b, 0]), EW))
    sc.add(1, *desc(0, M, K, B, w_e=W.e, bias_en=1, b_e=bias.e, out_b16=1))
    sc.add(12, (1, 8))
    for b in range(B):
        emit_lane(sc, 7, b, O_ADDR, y.m[b]); sc.add(8, (b, 8), (O_ADDR, 16), (int(y.e[b, 0]), EW))


sc = Script()
for i, c in enumerate(CASES):
    case(sc, i, *c, prefill=(i != 1))
sat_case(sc, len(CASES))
(OUT / "mx_layers.hex").write_text("\n".join(sc.lines) + "\n")
print(f"mx_layers: {len(CASES)} cases, {len(sc.lines)} lines")
