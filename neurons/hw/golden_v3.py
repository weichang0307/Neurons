"""Bit-exact golden model of the WM chip v3 (spec docs/hw/wm_chip_v3_spec.md, hardware report
docs/hw/wm_chip_v3_hw_design.md section 14).

Self-contained (report G1): nothing is imported from the v2 golden model; the v2 rules that still hold are
written here again.

Implementation notes (not part of the spec):
- Values are torch int64 tensors on any device (report G2). Matrix products are done in float64 on integer
  values, one tile row at a time (16 products below 2**30 each), which is exact far below 2**53.
- A block-floating-point vector is a pair (m, e): integer mantissas m of shape (..., n) and one exponent per
  vector e of shape (..., 1). Its value is m * 2**e.

This file is built up piece by piece. Section 1: number primitives (spec section 9).
"""
from __future__ import annotations

import math
from fractions import Fraction

import torch

Tensor = torch.Tensor

ACC_BITS = 40                   # accumulators and staging values (spec section 9.1)
SHIFT_MAX = 62                  # right shifts are clamped to 62; a 40-bit value shifted by >= 41 rounds to 0
M16 = 0xFFFF
M32 = 0xFFFFFFFF


# ------------------------------------------------------------------------------------------------
# 1. number primitives
# ------------------------------------------------------------------------------------------------
def bitlen(x: Tensor) -> Tensor:
    """Number of bits of |x| (0 for 0). Exact for |x| < 2**53."""
    return torch.frexp(x.abs().double()).exponent.to(torch.int64)


def rsr(x: Tensor, s) -> Tensor:
    """Arithmetic right shift with round half up: (x + 2**(s-1)) >> s; s = 0 is the identity; s is clamped to
    [0, 62]. The MAC engine's rule (H2) and the sum rule's (H5.2)."""
    if not torch.is_tensor(s):
        s = min(max(int(s), 0), SHIFT_MAX)
        return x if s == 0 else (x + (1 << (s - 1))) >> s
    s = s.clamp(0, SHIFT_MAX)
    half = torch.where(s > 0, torch.ones_like(s) << (s - 1).clamp_min(0), torch.zeros_like(s))
    return (x + half) >> s


def saturate(x: Tensor, bits: int) -> Tensor:
    """Clamp to the symmetric range +-(2**(bits-1) - 1)."""
    lim = (1 << (bits - 1)) - 1
    return x.clamp(-lim, lim)


def round_bfp(m: Tensor, e: Tensor, bits: int, rand: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Round a vector (last axis) to `bits`-bit block FP (spec 9.1): s = max(0, bitlen(max|m|) - (bits - 1));
    nearest = round half up; stochastic = add (rand & (2**s - 1)) before the shift; saturate.
    rand: uint32 draws (int64 tensor) of m's shape, or None for round to nearest. Returns (m', e + s)."""
    s = (bitlen(m.abs().amax(-1, keepdim=True)) - (bits - 1)).clamp_min(0)
    if rand is None:
        out = rsr(m, s)
    else:
        mask = (torch.ones_like(s) << s.clamp_max(32)) - 1
        out = (m + (rand & mask)) >> s
    return saturate(out, bits), e + s


def sum2(m1: Tensor, e1: Tensor, m2: Tensor, e2: Tensor) -> tuple[Tensor, Tensor]:
    """Sum of two differently scaled terms (spec 9.1, H5.2): line up on the coarser exponent e = max(e1, e2);
    the finer term is shifted right (round half up); add; saturate at 40 bits. Exponents are per vector."""
    e = torch.maximum(e1, e2)
    return saturate(rsr(m1, e - e1) + rsr(m2, e - e2), ACC_BITS), e


def to_q12(m: Tensor, e: Tensor) -> Tensor:
    """Block-FP vector to Q12 fixed point, round half up, saturated to +-4 (gate inputs, spec 9)."""
    k = e + 12                                              # value * 2**12 = m * 2**k
    up = m.clamp(-(1 << 20), 1 << 20) << k.clamp(0, 20)     # |m| >= 2**20 with k > 0 saturates anyway
    out = torch.where(k >= 0, up, rsr(m, (-k).clamp_min(0)))
    return out.clamp(-4 * 4096, 4 * 4096)


# ------------------------------------------------------------------------------------------------
# sigma / tanh: 32-segment piecewise linear on [-4, 4], table in Q14 (spec 9, H5.7)
# ------------------------------------------------------------------------------------------------
TANH_T = [int(math.floor(math.tanh(-4.0 + 0.25 * k) * 2 ** 14 + 0.5)) for k in range(33)]
_TT: dict = {}


def _tanh_table(dev) -> Tensor:
    if dev not in _TT:
        _TT[dev] = torch.tensor(TANH_T, dtype=torch.int64, device=dev)
    return _TT[dev]


def pwl_tanh(x12: Tensor) -> tuple[Tensor, Tensor]:
    """tanh of a Q12 input in [-4, 4] -> (value in Q14, segment slope in Q14 per unit input; 0 at +-4)."""
    x = x12.clamp(-4 * 4096, 4 * 4096)
    u = x + 4 * 4096                                        # [0, 32768]
    i = (u >> 10).clamp_max(31)
    f = u - (i << 10)
    T = _tanh_table(x12.device)
    t0, t1 = T[i], T[i + 1]
    y = t0 + rsr((t1 - t0) * f, 10)
    slope = torch.where(x.abs() >= 4 * 4096, torch.zeros_like(y), (t1 - t0) << 2)
    return y, slope


def pwl_sigmoid(x12: Tensor) -> tuple[Tensor, Tensor]:
    """sigma(x) = (1 + tanh(x/2)) / 2 of a Q12 input -> (value in Q15, tanh slope at x/2 in Q14).
    x/2 is formed by a round-half-up shift; d sigma / dx = slope / 4."""
    t, slope = pwl_tanh(rsr(x12, 1))
    return t + (1 << 14), slope


# ------------------------------------------------------------------------------------------------
# random numbers: ARX32 (spec 9.4). The 6 round keys are constants (report G4): lowbias32(0x57A30000 + i) & 0xFFFF,
# computed once and written here and in the spec. The host seeds the generator through RNG_CTR.
# ------------------------------------------------------------------------------------------------
ARX_KEYS = [0x26C7, 0xF9E1, 0xC661, 0x4481, 0x770D, 0xAC4D]

def arx32(x: Tensor, keys: list[int] = ARX_KEYS) -> Tensor:
    """Speck32-style rounds on the 16-bit halves (L, R) of x:
    L = (rotr16(L, 7) + R mod 2**16) ^ k_i;  R = rotl16(R, 2) ^ L;  output (L << 16) | R."""
    L, R = (x >> 16) & M16, x & M16
    for k in keys:
        L = ((((L >> 7) | (L << 9)) & M16) + R) & M16 ^ k
        R = (((R << 2) | (R >> 14)) & M16) ^ L
    return (L << 16) | R


def lane_draws(ctr: int, n: int, keys: list[int] = ARX_KEYS, lanes: int = 8, dev=None) -> Tensor:
    """Draws for one pass of n values per lane (spec 9.4, H5.4): value k of lane l uses draw ctr + 8k + l.
    Returns (lanes, n); the counter then advances by lanes * n."""
    k = torch.arange(n, dtype=torch.int64, device=dev)
    l_ = torch.arange(lanes, dtype=torch.int64, device=dev)
    idx = (ctr + lanes * k[None, :] + l_[:, None]) & M32
    return arx32(idx, keys)


# ------------------------------------------------------------------------------------------------
# 2. model tensors and the W / OPT memory layout (spec sections 3, 7.3)
# ------------------------------------------------------------------------------------------------
TENSORS = [("W_a", (128, 6)), ("b_a", (128,)), ("W_ih", (384, 128)), ("W_hh", (384, 128)), ("b_ih", (384,)),
           ("b_hh", (384,)), ("W_d1", (128, 128)), ("b_d1", (128,)), ("W_d2", (15, 128)), ("b_d2", (15,)),
           ("W_u1", (128, 159)), ("b_u1", (128,)), ("W_u2", (128, 128)), ("b_u2", (128,)),
           ("W_u3", (128, 128)), ("b_u3", (128,)), ("W_r1", (64, 128)), ("b_r1", (64,)), ("W_r2", (1, 64)),
           ("b_r2", (1,))]


def _up16(n: int) -> int:
    return (n + 15) // 16 * 16


class Layout:
    """Unit numbering and word offsets of the W and OPT regions. A unit is a 16x16 tile (64 W words, rows of
    4 words) or a 16-element bias block (4 W words); tiles are row-block major (spec 7.3)."""

    def __init__(self):
        self.units = []                      # (tensor index, row block, column block); column block 0 for biases
        self.first = {}                      # tensor name -> index of its first unit
        self.grid = {}                       # tensor name -> (row blocks, column blocks)
        for ti, (name, shp) in enumerate(TENSORS):
            rb, cb = _up16(shp[0]) // 16, (_up16(shp[1]) // 16 if len(shp) == 2 else 1)
            self.first[name], self.grid[name] = len(self.units), (rb, cb)
            self.units += [(ti, i, j) for i in range(rb) for j in range(cb)]
        self.is_tile = [len(TENSORS[ti][1]) == 2 for ti, _, _ in self.units]
        self.w_words = [64 if t else 4 for t in self.is_tile]
        self.w_off = [0]
        for n in self.w_words:
            self.w_off.append(self.w_off[-1] + n)
        n_u = len(self.units)
        self.w_exp_off = self.w_off[-1]                       # unit exponent table: 802 entries, 4 per word
        self.w_et_off = self.w_exp_off + (n_u + 3) // 4       # E_T: 20 entries, from a fresh word
        self.w_size = self.w_et_off + (len(TENSORS) + 3) // 4
        self.o_words = [32 if t else 2 for t in self.is_tile]  # INT8, 8 per word
        self.o_m_off = [0]
        for n in self.o_words:
            self.o_m_off.append(self.o_m_off[-1] + n)
        self.o_v_off = [self.o_m_off[-1] + o for o in self.o_m_off]   # the sqrt(v) codes, same packing
        self.o_mexp_off = self.o_v_off[-1]                    # m exponent per unit
        self.o_top_off = self.o_mexp_off + (n_u + 3) // 4     # sqrt(v) top T per unit
        self.o_size = self.o_top_off + (n_u + 3) // 4


LAYOUT = Layout()


def pack16(v: Tensor) -> Tensor:
    """(..., 4k) signed 16-bit values -> (..., k) 64-bit words (int64 bit patterns), element 0 in bits [15:0]."""
    v = (v & M16).reshape(*v.shape[:-1], -1, 4)
    return v[..., 0] | (v[..., 1] << 16) | (v[..., 2] << 32) | (v[..., 3] << 48)


def unpack16(w: Tensor) -> Tensor:
    """(..., k) words -> (..., 4k) sign-extended 16-bit values."""
    v = torch.stack([(w >> (16 * i)) & M16 for i in range(4)], -1)
    return ((v ^ 0x8000) - 0x8000).reshape(*w.shape[:-1], -1)


def pack8(v: Tensor) -> Tensor:
    """(..., 8k) 8-bit values (signed or unsigned) -> (..., k) words, element 0 in bits [7:0]."""
    v = (v & 0xFF).reshape(*v.shape[:-1], -1, 8)
    out = v[..., 0]
    for i in range(1, 8):
        out = out | (v[..., i] << (8 * i))
    return out


def unpack8(w: Tensor, signed: bool) -> Tensor:
    v = torch.stack([(w >> (8 * i)) & 0xFF for i in range(8)], -1).reshape(*w.shape[:-1], -1)
    return (v ^ 0x80) - 0x80 if signed else v


class Params:
    """Weights in chip form: per tensor, mantissas padded to whole units (tiles (rb*16, cb*16), biases (rb*16,))
    and one exponent per unit (rb, cb); E_T per tensor."""

    def __init__(self, m: dict[str, Tensor], e: dict[str, Tensor], et: dict[str, int]):
        self.m, self.e, self.et = m, e, et


def write_w(img: Tensor, base: int, P: Params):
    L = LAYOUT
    exps = []
    for name, _ in TENSORS:
        rb, cb = L.grid[name]
        m = P.m[name]
        if m.dim() == 2:
            t = m.reshape(rb, 16, cb, 16).permute(0, 2, 1, 3).reshape(rb * cb, 256)
        else:
            t = m.reshape(rb, 16)
        words = pack16(t).reshape(-1)
        o = base + L.w_off[L.first[name]]
        img[o:o + words.numel()] = words
        exps.append(P.e[name].reshape(-1))
    ex = torch.cat(exps)
    ex = torch.cat([ex, ex.new_zeros((-ex.numel()) % 4)])
    img[base + L.w_exp_off:base + L.w_et_off] = pack16(ex)
    et = torch.tensor([P.et[n] for n, _ in TENSORS], dtype=torch.int64, device=img.device)
    img[base + L.w_et_off:base + L.w_size] = pack16(et)


def read_w(img: Tensor, base: int) -> Params:
    L = LAYOUT
    ex = unpack16(img[base + L.w_exp_off:base + L.w_et_off])
    et = unpack16(img[base + L.w_et_off:base + L.w_size])
    m, e, etd = {}, {}, {}
    for ti, (name, _) in enumerate(TENSORS):
        rb, cb = L.grid[name]
        u0 = L.first[name]
        o = base + L.w_off[u0]
        n = L.w_off[u0 + rb * cb] - L.w_off[u0]
        v = unpack16(img[o:o + n])
        if L.is_tile[u0]:
            m[name] = v.reshape(rb, cb, 16, 16).permute(0, 2, 1, 3).reshape(rb * 16, cb * 16)
        else:
            m[name] = v
        e[name] = ex[u0:u0 + rb * cb].reshape(rb, cb)
        etd[name] = int(et[ti])
    return Params(m, e, etd)


# ------------------------------------------------------------------------------------------------
# 3. matrix-vector products with per-unit exponents (spec 9.2, H2, H3, report G5)
# ------------------------------------------------------------------------------------------------
TILE_SHIFT_ZERO = 30            # a tile-row partial whose shift exceeds 30 contributes 0 (spec 9.2)


def bias_term(bm: Tensor, be: Tensor, g: Tensor) -> Tensor:
    """Bias block mantissas bm (..., 16) with exponent be (..., 1) on the accumulator grid g (..., 1) (G5):
    b * 2**(be - g), left shift when be >= g, round-half-up right shift otherwise, saturated at 40 bits."""
    k = be - g
    up = saturate(bm << k.clamp(0, 40), ACC_BITS)
    return torch.where(k >= 0, up, rsr(bm, (-k).clamp_min(0)))


def matvec(Wm: Tensor, We: Tensor, ET: int, xm: Tensor, xe: Tensor, transpose: bool = False,
           bm: Tensor | None = None, be: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """y = W x (transpose=False, mode 1) or y = W^T x (mode 2) for all lanes, as the MAC engine computes it.
    Wm (rb*16, cb*16) padded tile mantissas; We (rb, cb) unit exponents; ET the tensor's maximum unit exponent.
    xm (lanes, n_in) with n_in = cb*16 (mode 1) or rb*16 (mode 2), zero-padded; xe (lanes, 1).
    bm (rb*16,), be (rb,): bias blocks (mode 1 only), loaded into the accumulators first.
    Each output block is accumulated tile by tile (in order along the reduction axis); every tile row's exact
    16-product partial is shifted right by ET - e_tile (round half up; > 30 gives 0) and added with 40-bit
    saturation. Returns the 40-bit accumulators (lanes, n_out) and their grid g = ET + xe (lanes, 1)."""
    rb, cb = We.shape
    lanes = xm.shape[0]
    T4 = Wm.reshape(rb, 16, cb, 16).double()                       # [R, r, C, c]
    g = xe + ET
    s = ET - We                                                    # [R, C]
    if not transpose:
        x4 = xm.reshape(lanes, cb, 16).double()                    # [l, C, c]
        part = torch.einsum("RrCk,lCk->lRCr", T4, x4).round().to(torch.int64)                # [l, R, C, r]
        out_blocks, red = rb, cb
        sh = s[None, :, :, None]                                   # [1, R, C, 1]
    else:
        x4 = xm.reshape(lanes, rb, 16).double()                    # [l, R, r]
        part = torch.einsum("RrCk,lRr->lCRk", T4, x4).round().to(torch.int64)                # [l, C, R, k]
        out_blocks, red = cb, rb
        sh = s.t()[None, :, :, None]                               # [1, C, R, 1]
    term = torch.where(sh > TILE_SHIFT_ZERO, torch.zeros_like(part), rsr(part, sh.expand_as(part)))
    if bm is not None:
        acc = bias_term(bm.reshape(rb, 16)[None].expand(lanes, rb, 16), be.reshape(1, rb, 1), g[:, :, None])
    else:
        acc = torch.zeros(lanes, out_blocks, 16, dtype=torch.int64, device=xm.device)
    for k in range(red):                                           # tiles in order, saturating after each row
        acc = saturate(acc + term[:, :, k, :], ACC_BITS)
    return acc.reshape(lanes, out_blocks * 16), g


# ------------------------------------------------------------------------------------------------
# 4. forward filter step: assimilate, evolve, heads (spec 4.1, 9.2; report G5, G6, G7)
# ------------------------------------------------------------------------------------------------
def quantize_params(fp: dict[str, Tensor]) -> Params:
    """Float weights (spec shapes) -> chip form: each unit gets the smallest exponent e with max|v| / 2**e <=
    32767, mantissas rounded to nearest; E_T = the tensor's largest unit exponent. Host-side helper."""
    L = LAYOUT
    m, e, et = {}, {}, {}
    for name, shp in TENSORS:
        rb, cb = L.grid[name]
        v = torch.zeros(rb * 16, cb * 16 if len(shp) == 2 else 1, dtype=torch.float64)
        src = fp[name].double().cpu()
        v[:shp[0], :(shp[1] if len(shp) == 2 else 1)] = src if len(shp) == 2 else src[:, None]
        u = v.reshape(rb, 16, cb, v.shape[1] // cb).permute(0, 2, 1, 3)
        amax = u.abs().amax((-1, -2)).clamp_min(1e-30)
        ex = torch.ceil(torch.log2(amax / 32767)).to(torch.int64)
        ex = torch.where(amax / torch.exp2(ex.double()) > 32767, ex + 1, ex)
        mm = torch.round(u / torch.exp2(ex.double())[:, :, None, None]).clamp(-32767, 32767).to(torch.int64)
        mm = mm.permute(0, 2, 1, 3).reshape(v.shape)
        m[name] = mm if len(shp) == 2 else mm[:, 0]
        e[name] = ex
        et[name] = int(ex.max())
    return Params(m, e, et)


def _lin(P: Params, w: str, b: str, xm: Tensor, xe: Tensor, transpose: bool = False):
    return matvec(P.m[w], P.e[w], P.et[w], xm, xe, transpose, P.m[b], P.e[b].reshape(-1))


def _pad16(m: Tensor) -> Tensor:
    return torch.nn.functional.pad(m, (0, (-m.shape[-1]) % 16))


def linear8(P: Params, w: str, b: str, x8: tuple, relu: bool) -> tuple[Tensor, Tensor]:
    """Linear layer with an 8-bit input: accumulate, round the output to 8 bits, then ReLU (G6)."""
    acc, g = _lin(P, w, b, _pad16(x8[0]), x8[1])
    om, oe = round_bfp(acc, g, 8)
    return (om.clamp_min(0) if relu else om), oe


def evolve(P: Params, c: tuple, a14: Tensor) -> dict:
    """s' = evolve(c, a) for all lanes. c = (m16 (lanes, 128), e (lanes, 1)); a14: actions in Q14 (lanes, 6).
    Returns every value the records need."""
    a8 = round_bfp(_pad16(a14), torch.full_like(a14[:, :1], -14), 8)
    u = linear8(P, "W_a", "b_a", a8, relu=True)
    gi = round_bfp(*_lin(P, "W_ih", "b_ih", _pad16(u[0]), u[1]), 16)
    gh = round_bfp(*_lin(P, "W_hh", "b_hh", c[0], c[1]), 16)
    H = 128
    a_r = to_q12(*sum2(gi[0][:, :H], gi[1], gh[0][:, :H], gh[1]))
    a_z = to_q12(*sum2(gi[0][:, H:2 * H], gi[1], gh[0][:, H:2 * H], gh[1]))
    r, sl_r = pwl_sigmoid(a_r)                                  # Q15
    z, sl_z = pwl_sigmoid(a_z)
    eta = (gh[0][:, 2 * H:], gh[1])
    a_n = to_q12(*sum2(gi[0][:, 2 * H:], gi[1], r * eta[0], eta[1] - 15))
    n, sl_n = pwl_tanh(a_n)                                     # Q14
    t1 = ((1 << 15) - z) * n                                    # exact, exponent -29
    t2 = z * c[0]                                               # exact, exponent e_c - 15
    x_new = round_bfp(*sum2(t1, torch.full_like(c[1], -29), t2, c[1] - 15), 16)
    return {"a8": a8, "u": u, "gi": gi, "gh": gh, "a_r": a_r, "a_z": a_z, "a_n": a_n, "r": r, "z": z, "n": n,
            "eta": eta, "slopes": (sl_r, sl_z, sl_n), "x": x_new}


def heads(P: Params, x: tuple) -> dict:
    """Predictions from the new state: s8 = x rounded to 8 bits; m, o_hat (decoder); j, r_hat (reward head)."""
    s8 = round_bfp(x[0], x[1], 8)
    m = linear8(P, "W_d1", "b_d1", s8, relu=True)
    o = linear8(P, "W_d2", "b_d2", m, relu=False)
    j = linear8(P, "W_r1", "b_r1", s8, relu=True)
    r = linear8(P, "W_r2", "b_r2", j, relu=False)
    return {"s8": s8, "m": m, "o_hat": (o[0][:, :15], o[1]), "j": j, "r_hat": (r[0][:, :1], r[1])}


def round_parts(parts: list[tuple[Tensor, Tensor]], bits: int) -> tuple[Tensor, Tensor]:
    """Join vectors with their own exponents and round them once to `bits`-bit block FP (report G7, spec 9.2):
    E = max(min_p e_p, max_p (e_p + bitlen(max|m_p|)) - (bits - 1)); each part shifted by E - e_p (right with
    round half up, or left, exact), saturated. parts: (m (lanes, n_p), e (lanes, 1)). Returns (m, E)."""
    es = torch.stack([e for _, e in parts])
    tops = torch.stack([e + bitlen(m.abs().amax(-1, keepdim=True)) for m, e in parts])
    E = torch.maximum(es.amin(0), tops.amax(0) - (bits - 1))
    out = []
    for m, e in parts:
        k = E - e
        out.append(saturate(torch.where(k >= 0, rsr(m, k.clamp_min(0)), m << (-k).clamp(0, 40)), bits))
    return torch.cat(out, -1), E


def assimilate(P: Params, x: tuple, obs: tuple) -> dict:
    """c = assimilate(x, o~) for all lanes (spec 4.1). x = (m16 (lanes, 128), e (lanes, 1)) the state;
    obs = (m16 (lanes, 15), e_obs (lanes, 1)) the observation as the host writes it."""
    lanes = x[0].shape[0]
    s8 = round_bfp(x[0], x[1], 8)
    h = linear8(P, "W_d1", "b_d1", s8, relu=True)
    p = linear8(P, "W_d2", "b_d2", h, relu=False)
    err = sum2(obs[0], obs[1], -p[0][:, :15], p[1])
    one = (torch.ones(lanes, 1, dtype=torch.int64, device=x[0].device), torch.zeros_like(x[1]))
    q = round_parts([x, obs, err, one], 8)
    k1 = linear8(P, "W_u1", "b_u1", q, relu=True)
    k2 = linear8(P, "W_u2", "b_u2", k1, relu=True)
    dacc, dg = _lin(P, "W_u3", "b_u3", k2[0], k2[1])            # 40-bit accumulator, not rounded
    c = round_bfp(*sum2(x[0], x[1], dacc, dg), 16)
    return {"s8": s8, "h": h, "p": (p[0][:, :15], p[1]), "err": err, "q": q, "k1": k1, "k2": k2, "c": c}


ZERO_EXP = -128                 # exponent of the zero state (report G8, spec 4.2)


def zero_state(lanes: int, dev=None) -> tuple[Tensor, Tensor]:
    return (torch.zeros(lanes, 128, dtype=torch.int64, device=dev),
            torch.full((lanes, 1), ZERO_EXP, dtype=torch.int64, device=dev))


# ------------------------------------------------------------------------------------------------
# 5. INFER (spec 4.2, INFER_IO layout 7.3)
# ------------------------------------------------------------------------------------------------
def _hdr(img: Tensor, o: int) -> list[int]:
    return unpack16(img[o:o + 1]).tolist()


def infer(img: Tensor, base: int, P: Params) -> dict:
    """One INFER command on the INFER_IO record at word `base` of the memory image (modified in place)."""
    flags, e_obs = _hdr(img, base)[:2]
    v, first = flags & 1, (flags >> 1) & 1
    a = unpack16(img[base + 1:base + 3])[None, :6]
    obs = (unpack16(img[base + 3:base + 7])[None, :15], torch.tensor([[e_obs]], device=img.device))
    out = {}
    if first:
        x = zero_state(1, img.device)
    else:
        c_prev = (unpack16(img[base + 8:base + 40])[None], torch.tensor([[_hdr(img, base + 7)[0]]], device=img.device))
        ev = evolve(P, c_prev, a)
        x = ev["x"]
        hd = heads(P, x)
        out.update(evolve=ev, heads=hd)
        o_m, o_e = hd["o_hat"]
        r_m, r_e = hd["r_hat"]
        img[base + 40:base + 41] = pack16(torch.tensor([[int(o_e), int(r_m[0, 0]), int(r_e), 0]], device=img.device))[0]
        img[base + 41:base + 45] = pack16(torch.cat([o_m[0], o_m.new_zeros(1)]))
    if v:
        asm = assimilate(P, x, obs)
        c = asm["c"]
        out["assimilate"] = asm
    else:
        c = x
    img[base + 7:base + 8] = pack16(torch.tensor([[int(c[1]), 0, 0, 0]], device=img.device))[0]
    img[base + 8:base + 40] = pack16(c[0][0])
    out["c"] = c
    return out


# ------------------------------------------------------------------------------------------------
# 6. TRAIN_A: forward over the window, output errors (spec 4.3.2, 4.3.3, 9.3)
# ------------------------------------------------------------------------------------------------
class Rng:
    """The draw counter RNG_CTR. Every stochastic rounding takes one pass of draws (spec 9.4)."""

    def __init__(self, ctr: int = 0):
        self.ctr = ctr & M32

    def take(self, n: int, lanes: int = 8, dev=None) -> Tensor:
        r = lane_draws(self.ctr, n, lanes=lanes, dev=dev)
        self.ctr = (self.ctr + lanes * n) & M32
        return r


def sround(rng: Rng, m: Tensor, e: Tensor, bits: int) -> tuple[Tensor, Tensor]:
    """Stochastic rounding of a lane-vector (lanes, n) to `bits`-bit block FP; takes one pass of draws."""
    return round_bfp(m, e, bits, rng.take(m.shape[-1], m.shape[0], m.device))


def _sel(v: Tensor, a: tuple, b: tuple) -> tuple:
    """Per lane: a where v = 1, else b (lanes masked by v_t)."""
    k = v.bool()[:, None]
    return torch.where(k, a[0], b[0]), torch.where(k, a[1], b[1])


def train_forward(P: Params, win: dict) -> list[dict]:
    """Forward pass of TRAIN_A for 8 windows (one per lane). win: o_m (25, 8, 15), o_e (25, 8, 1),
    a (24, 8, 6) Q14, v (24, 8). Returns 24 per-step dicts (assimilate, evolve, heads values; v) plus the final
    state. Lanes with v_t = 0 compute assimilate too but keep c = s (their values are not recorded)."""
    s = zero_state(8, win["a"].device)
    recs = []
    for t in range(24):
        asm = assimilate(P, s, (win["o_m"][t], win["o_e"][t]))
        c = _sel(win["v"][t], asm["c"], s)
        ev = evolve(P, c, win["a"][t])
        hd = heads(P, ev["x"])
        recs.append({"s": s, "s8": round_bfp(s[0], s[1], 8), "asm": asm, "c": c, "ev": ev, "hd": hd, "v": win["v"][t]})
        s = ev["x"]
    recs.append({"s": s, "s8": round_bfp(s[0], s[1], 8)})
    return recs


def sf16(x: float) -> tuple[int, int]:
    """Host helper: a positive real to SF16 (M <= 32767, report G13), round half up, finest exponent."""
    return frac16(Fraction(x)) if x > 0 else (0, 0)


def round_parts_sto(rng: Rng, parts: list[tuple[Tensor, Tensor]], bits: int) -> tuple[Tensor, Tensor]:
    """Join parts and round them once, stochastically, to `bits` bits (G7 exponent rule; one pass of draws
    over the joined vector). Used for the stored delta_gi and delta_gh."""
    es = torch.stack([e for _, e in parts])
    tops = torch.stack([e + bitlen(m.abs().amax(-1, keepdim=True)) for m, e in parts])
    E = torch.maximum(es.amin(0), tops.amax(0) - (bits - 1))
    n = sum(m.shape[-1] for m, _ in parts)
    r = rng.take(n, parts[0][0].shape[0], parts[0][0].device)
    out, o = [], 0
    for m, e in parts:
        k = E - e
        w = m.shape[-1]
        rr = r[:, o:o + w] & ((torch.ones_like(k) << k.clamp(0, 32)) - 1)
        out.append(saturate(torch.where(k >= 0, (m + rr) >> k.clamp_min(0), m << (-k).clamp(0, 40)), bits))
        o += w
    return torch.cat(out, -1), E


def _r16(m: Tensor, e: Tensor) -> tuple[Tensor, Tensor]:
    """In-between rounding (G9): 16 bits, round half up."""
    return round_bfp(m, e, 16)


def _tlin(P: Params, w: str, d: tuple) -> tuple[Tensor, Tensor]:
    """W^T d (mode 2), d zero-padded to the tensor's row blocks; 40-bit accumulators."""
    return matvec(P.m[w], P.e[w], P.et[w], _pad16(d[0]), d[1], transpose=True)


def output_errors(rng: Rng, rec: dict, win: dict, t: int, k_obs: tuple[int, int], k_rew: tuple[int, int]):
    """Output errors of step t (spec 4.3.3) with the G9 rule between products; the stored values are rounded
    stochastically, delta_o first. kw = K_OBS * w_t (w_t UQ4.4) rounded to 16 bits; d = o_hat - o~_{t+1}
    (sum rule) rounded to 16 bits; delta_o = d * kw. delta_r = (r_hat - r_t) (sum rule, 16 bits) * K_REW."""
    lanes = win["w"].shape[1]
    kw = _r16((k_obs[0] * win["w"][t])[:, None], torch.full((lanes, 1), k_obs[1] - 4, device=win["w"].device))
    om, oe = rec["hd"]["o_hat"]
    d = _r16(*sum2(om, oe, -win["o_m"][t + 1], win["o_e"][t + 1]))
    d_o = sround(rng, d[0] * kw[0], d[1] + kw[1], 16)
    rm, re_ = rec["hd"]["r_hat"]
    dr = _r16(*sum2(rm, re_, -win["r"][t][:, None], torch.full_like(re_, -14)))
    d_r = sround(rng, dr[0] * k_rew[0], dr[1] + k_rew[1], 16)
    return d_o, d_r


def backward_step(P: Params, rng: Rng, rec: dict, ds_in: tuple | None, d_o: tuple, d_r: tuple) -> dict:
    """One step of the backward pass (spec 4.3.4), all lanes. ds_in: the 40-bit delta_s_{t+1} carried from the
    later step (None at t = 23). Stochastic roundings, one pass each, in this order: delta_m, delta_j, delta_s,
    delta_gi, delta_gh, delta_u, delta_c, delta_k2, delta_k1, delta_p, delta_h. Returns the stored deltas and the
    40-bit delta_s_t to carry."""
    H = 128
    hd, ev, asm = rec["hd"], rec["ev"], rec["asm"]
    # 1. heads
    am, ag = _tlin(P, "W_d2", d_o)
    dm = sround(rng, am[:, :H] * (hd["m"][0] > 0), ag, 16)
    aj, gj = _tlin(P, "W_r2", d_r)
    dj = sround(rng, aj[:, :64] * (hd["j"][0] > 0), gj, 16)
    acc = sum2(*_tlin(P, "W_d1", dm), *_tlin(P, "W_r1", dj))
    if ds_in is not None:
        acc = sum2(*ds_in, *acc)
    ds = sround(rng, acc[0], acc[1], 16)
    # 2. GRU
    z, slz = pwl_sigmoid(ev["a_z"])
    r, slr = pwl_sigmoid(ev["a_r"])
    n, sln = pwl_tanh(ev["a_n"])
    c = rec["c"]
    dn = _r16(ds[0] * ((1 << 15) - z), ds[1] - 15)
    g_n = _r16(dn[0] * sln, dn[1] - 14)
    cn = _r16(*sum2(c[0], c[1], -n, torch.full_like(c[1], -14)))
    dz = _r16(ds[0] * cn[0], ds[1] + cn[1])
    g_z = _r16(dz[0] * slz, dz[1] - 16)
    gne = _r16(g_n[0] * ev["eta"][0], g_n[1] + ev["eta"][1])
    g_r = _r16(gne[0] * slr, gne[1] - 16)
    gnr = _r16(g_n[0] * r, g_n[1] - 15)
    dgi = round_parts_sto(rng, [g_r, g_z, g_n], 16)
    dgh = round_parts_sto(rng, [g_r, g_z, gnr], 16)
    au, gu = _tlin(P, "W_ih", dgi)
    du = sround(rng, au * (ev["u"][0] > 0), gu, 16)
    dc = sround(rng, *sum2(ds[0] * z, ds[1] - 15, *_tlin(P, "W_hh", dgh)), 16)
    # 3. assimilate (lanes with v_t = 0: delta_s_t = delta_c)
    a2, g2 = _tlin(P, "W_u3", dc)
    dk2 = sround(rng, a2 * (asm["k2"][0] > 0), g2, 16)
    a1, g1 = _tlin(P, "W_u2", dk2)
    dk1 = sround(rng, a1 * (asm["k1"][0] > 0), g1, 16)
    aq, gq = _tlin(P, "W_u1", dk1)
    dp = sround(rng, _pad16(-aq[:, 143:158]), gq, 16)
    ah, gh_ = _tlin(P, "W_d2", dp)
    dh = sround(rng, ah * (asm["h"][0] > 0), gh_, 16)
    full = sum2(*sum2(dc[0], dc[1], aq[:, :H], gq), *_tlin(P, "W_d1", dh))
    ds_t = _sel(rec["v"], full, dc)
    return {"d_o": d_o, "d_r": d_r, "dm": dm, "dj": dj, "ds": ds, "dgi": dgi, "dgh": dgh, "du": du, "dc": dc,
            "dk2": dk2, "dk1": dk1, "dp": (dp[0][:, :15], dp[1]), "dh": dh, "ds_t": ds_t}


def train_backward(P: Params, rng: Rng, recs: list[dict], win: dict, k_obs, k_rew) -> list[dict]:
    """Backward pass of TRAIN_A, t = 23 .. 0. Per step: output errors, then backward_step. Returns the 24 delta
    records (index t)."""
    out = [None] * 24
    ds_in = None
    for t in range(23, -1, -1):
        d_o, d_r = output_errors(rng, recs[t], win, t, k_obs, k_rew)
        out[t] = backward_step(P, rng, recs[t], ds_in, d_o, d_r)
        ds_in = out[t]["ds_t"]
    return out


# ------------------------------------------------------------------------------------------------
# 7. weight gradients per unit (spec 4.3.5, 7.2 gradient pairs, 9.3)
# ------------------------------------------------------------------------------------------------
def grad_pairs(recs: list[dict], deltas: list[dict], name: str) -> list[tuple]:
    """(delta, input, valid) per contribution, in the order TRAIN_B adds them: window-major (lanes are the
    windows, handled together), then t, then the pairs of spec 7.2 in table order. valid (lanes,) is v_t for
    assimilate terms, else all ones. Bias tensors use input None (the constant 1)."""
    out = []
    for t in range(24):
        R, D = recs[t], deltas[t]
        ones, v = torch.ones_like(R["v"]), R["v"]
        hd, asm, ev = R["hd"], R["asm"], R["ev"]
        P = {"W_d2": [(D["d_o"], hd["m"], ones), (D["dp"], asm["h"], v)],
             "W_d1": [(D["dm"], hd["s8"], ones), (D["dh"], asm["s8"], v)],
             "W_r2": [(D["d_r"], hd["j"], ones)], "W_r1": [(D["dj"], hd["s8"], ones)],
             "W_ih": [(D["dgi"], ev["u"], ones)], "W_hh": [(D["dgh"], R["c"], ones)],
             "W_a": [(D["du"], ev["a8"], ones)],
             "W_u3": [(D["dc"], asm["k2"], v)], "W_u2": [(D["dk2"], asm["k1"], v)], "W_u1": [(D["dk1"], asm["q"], v)]}
        key = "W" + name[1:] if name.startswith("b_") else name
        for d, x, ok in P[key]:
            out.append((d, None if name.startswith("b_") else x, ok))
    return out


def weight_grad(recs: list[dict], deltas: list[dict], name: str, E_g: int | None = None) -> tuple[Tensor, Tensor, int]:
    """Delta-W of one tensor, as TRAIN_B forms it (spec 9.3): E_g = max over valid contributions of
    e_delta + e_in; each exact product delta_i * in_j is shifted right by E_g - (e_delta + e_in) (round half up),
    accumulated in 40 bits (saturating after each window-step), then each unit is rounded to 16 bits (nearest).
    Returns (mantissas padded like Params.m, unit exponents (rb, cb), E_g)."""
    L = LAYOUT
    rb, cb = L.grid[name]
    pairs = grad_pairs(recs, deltas, name)
    lanes = pairs[0][0][0].shape[0]
    dev = pairs[0][0][0].device
    one = (torch.ones(lanes, 1, dtype=torch.int64, device=dev), torch.zeros(lanes, 1, dtype=torch.int64, device=dev))
    pairs = [(d, one if x is None else x, ok) for d, x, ok in pairs]
    if E_g is None:
        E_g = max(int((d[1] + x[1])[ok.bool()].max()) for d, x, ok in pairs if ok.any())
    n_in = cb * 16 if not name.startswith("b_") else 1
    acc = torch.zeros(rb * 16, n_in, dtype=torch.int64, device=dev)
    for b in range(lanes):                                       # window-major
        for d, x, ok in pairs:                                   # t, then pair order (grad_pairs)
            if not ok[b]:
                continue
            dm = _pad16(d[0][b:b + 1])[0]
            dm = torch.nn.functional.pad(dm, (0, rb * 16 - dm.shape[0]))
            xm = x[0][b]
            xm = torch.nn.functional.pad(xm, (0, n_in - xm.shape[0]))
            sh = E_g - int(d[1][b, 0] + x[1][b, 0])
            acc = saturate(acc + rsr(dm[:, None] * xm[None, :], sh), ACC_BITS)
    if name.startswith("b_"):
        u = acc[:, 0].reshape(rb, 16)
        m, e = round_bfp(u, torch.full((rb, 1), E_g, device=dev), 16)
        return m.reshape(-1), e.reshape(rb, 1), E_g
    u = acc.reshape(rb, 16, cb, 16).permute(0, 2, 1, 3).reshape(rb, cb, 256)
    m, e = round_bfp(u, torch.full((rb, cb, 1), E_g, device=dev), 16)
    return m.reshape(rb, cb, 16, 16).permute(0, 2, 1, 3).reshape(rb * 16, cb * 16), e[..., 0], E_g


# ------------------------------------------------------------------------------------------------
# 8. TRAIN_B: gradient norm, clip factor, AdamW per unit (spec 4.3.6, 9.1 AdamW sums, 9.3; report G11)
# ------------------------------------------------------------------------------------------------
B1C, B1S = 6554, 16             # 1 - beta1 = 6554 * 2**-16
B2C, B2S = 16777, 24            # 1 - beta2 = 16777 * 2**-24
SQ1B2 = 2072                    # sqrt(1 - beta2) ~ 2072 * 2**-16 (report G12)
P8 = [int(math.floor(2 ** (j / 8) * 2 ** 14 + 0.5)) for j in range(8)]          # 2**(j/8), Q14
N16 = [int(math.floor(2 ** (-j / 16) * 2 ** 14 + 0.5)) for j in range(16)]      # 2**(-j/16), Q14
LG64 = [int(math.floor(math.log2(1 + f / 64) * 256 + 0.5)) for f in range(64)]  # log2(1 + f/64), Q8
CODE_ZERO = 255


def sum_fine(m1: Tensor, e1: Tensor, w1: int, m2: Tensor, e2: Tensor, w2: int) -> tuple[Tensor, Tensor]:
    """AdamW sum (spec 9.1, G11): line up on the finer exponent, capped at e_c - max(0, 39 - w_c) where e_c, w_c
    are the exponent and format width of the coarser term; left shifts exact, right shifts round half up;
    40-bit saturation. Exponents may be per element."""
    e1, e2 = torch.broadcast_tensors(e1, e2)
    ec = torch.maximum(e1, e2)
    wc = torch.where(e1 >= e2, torch.full_like(e1, w1), torch.full_like(e1, w2))
    if w1 != w2:                                        # equal exponents: no shift either way
        wc = torch.where(e1 == e2, torch.full_like(e1, max(w1, w2)), wc)
    e = torch.maximum(torch.minimum(e1, e2), ec - (39 - wc).clamp_min(0))

    def sh(m, ei):
        k = ei - e
        return torch.where(k >= 0, m << k.clamp(0, 39), rsr(m, (-k).clamp_min(0)))
    return saturate(sh(m1, e1) + sh(m2, e2), ACC_BITS), e


def round_elem(m: Tensor, e: Tensor, bits: int, rand: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Round a unit whose elements carry their own exponents to one unit exponent (the G7 rule):
    E = max(min e, max over nonzero (e + bitlen|m|) - (bits - 1)); each element shifted by E - e
    (stochastic with rand, else half up; left shifts exact); saturated. m, e: (n,). Returns (m', E)."""
    nz = m != 0
    top = torch.where(nz, e + bitlen(m.abs()), torch.full_like(e, -(1 << 20)))
    E = torch.maximum(e.amin(), top.amax() - (bits - 1))
    k = E - e
    if rand is None:
        right = rsr(m, k.clamp_min(0))
    else:
        right = (m + (rand & ((torch.ones_like(k) << k.clamp(0, 32)) - 1))) >> k.clamp_min(0)
    out = torch.where(k >= 0, right, m << (-k).clamp(0, 39))
    return saturate(out, bits), E


def frac16(x: Fraction) -> tuple[int, int]:
    """An exact positive rational to (M, E), M <= 32767, the finest E; round half up."""
    if x == 0:
        return 0, 0
    e = math.floor(math.log2(float(x))) - 14
    while x / Fraction(2) ** e > 32767:
        e += 1
    while x / Fraction(2) ** (e - 1) <= 32767:
        e -= 1
    return math.floor(x / Fraction(2) ** e + Fraction(1, 2)), e


def grad_norm_clip(G: dict[str, tuple[Tensor, Tensor]], clip: tuple[int, int]):
    """Global norm of the unit gradients, combined exactly (spec 9.3, v2 _clip_factor): per unit
    S = sum of squared mantissas at exponent 2e; Ec = max(2e + bitlen S) - 47; tot = sum of S shifted to Ec
    (round half up); norm = isqrt(tot * 2**32) * 2**(Ec/2 - 16) (Ec made even first). Returns (GNORM (M, E),
    c (M, E) = min(1, CLIP / norm), norm as an exact Fraction)."""
    S, Ex = [], []
    for name, _ in TENSORS:
        m, e = G[name]
        rb, cb = LAYOUT.grid[name]
        u = m.reshape(rb, 16, -1, 16).permute(0, 2, 1, 3).reshape(rb, -1, 256) if m.dim() == 2 else m.reshape(rb, 1, 16)
        S.append((u * u).sum(-1).reshape(-1))
        Ex.append(2 * e.reshape(-1))
    return clip_from_sums(torch.cat(S), torch.cat(Ex), clip)


def clip_from_sums(S: Tensor, Ex: Tensor, clip: tuple[int, int]):
    """The scalar-unit job (H6.2, H6.3): unit sums of squares S at exponents Ex -> (GNORM, c, norm)."""
    nz = S > 0
    if not bool(nz.any()):
        return (0, 0), frac16(Fraction(1)), Fraction(0)
    Ec = int((Ex + bitlen(S))[nz].max()) - 47
    tot = sum(int(v) for v in torch.where(Ex >= Ec, S << (Ex - Ec).clamp(0, 40), rsr(S, (Ec - Ex).clamp_min(0))).tolist())
    if Ec % 2:
        tot, Ec = tot << 1, Ec - 1
    norm = Fraction(math.isqrt(tot << 32)) * Fraction(2) ** (Ec // 2 - 16)
    cv = Fraction(clip[0]) * Fraction(2) ** clip[1]
    c = Fraction(1) if norm == 0 or cv >= norm else cv / norm
    return frac16(norm), frac16(c), norm


def _unit_draws(rng: Rng, n: int, dev) -> Tensor:
    """Draws for one pass over a unit of n elements spread over the 8 lanes: element i = 8k + l uses ctr + i."""
    return rng.take(n // 8, 8, dev).t().reshape(-1)


def adamw_unit(rng: Rng, dW: tuple, w: tuple, m: tuple, code: Tensor, T: int, c: tuple, alpha: tuple,
               lrwd: tuple) -> dict:
    """AdamW on one unit (spec 9.3 with H7.2 and the G11 sums). dW = (16-bit mantissas (n,), unit exponent),
    w = (INT16 (n,), e), m = (INT8 (n,), e), code: log8 codes (n,), T the unit's top; c, alpha, lrwd: (M, E).
    Four stochastic passes in this order: g, m, the log8 code, W."""
    dev = w[0].device
    n = w[0].shape[0]
    E = lambda v: torch.full((n,), int(v), dtype=torch.int64, device=dev)      # noqa: E731
    # g = c * dW, 16 bits, stochastic
    gm, ge = round_bfp((dW[0] * c[0])[None], E(dW[1] + c[1])[:1][None], 16, _unit_draws(rng, n, dev)[None])
    gm, ge = gm[0], int(ge)
    # m <- m - (1-b1) m + (1-b1) g  -> INT8, stochastic
    s, se = sum_fine(m[0], E(m[1]), 8, -(m[0] * B1C), E(m[1] - B1S), 21)
    s, se = sum_fine(s, se, 24, gm * B1C, E(ge - B1S), 29)
    mm, me = round_elem(s, se, 8, _unit_draws(rng, n, dev))
    # v <- vd - (1-b2) vd + (1-b2) g'^2 ; vd decoded from the code (255 = 0)
    Ls = T - code
    P8t = torch.tensor(P8, device=dev)
    zero = code == CODE_ZERO
    vd = torch.where(zero, torch.zeros_like(code), P8t[Ls & 7])
    ve = (Ls >> 3) - 14
    s, se = sum_fine(vd, ve, 16, -(vd * B2C), ve - B2S, 31)
    h = rsr(gm * SQ1B2, 12)                                    # g * sqrt(1-b2), exponent ge - 4 (G12)
    s, se = sum_fine(s, se, 39, h * h, E(2 * (ge - 4)), 29)
    # sqrt(v) -> log8 code, stochastic with 5 random bits
    r5 = _unit_draws(rng, n, dev) >> 27
    nzv = s > 0
    k = bitlen(s.clamp_min(1)) - 1
    f6 = torch.where(k >= 6, s.clamp_min(1) >> (k - 6).clamp_min(0), s.clamp_min(1) << (6 - k).clamp_min(0)) & 63
    Lv = (se + k) * 256 + torch.tensor(LG64, device=dev)[f6]
    Lnew = (Lv + r5) >> 5
    T_new = int(torch.where(nzv, Lnew, torch.full_like(Lnew, -(1 << 40))).max()) if bool(nzv.any()) else 0
    code_new = torch.where(nzv, (T_new - Lnew).clamp(0, 254), torch.full_like(Lnew, CODE_ZERO))
    # W <- W - ALPHA (m N16)' 2^-(Ls>>4) - LRWD W  -> INT16, stochastic
    Ls = T_new - code_new
    p = rsr(mm * torch.tensor(N16, device=dev)[Ls & 15], 8)
    u = p * alpha[0]
    ue = me - 14 + 8 - (Ls >> 4) + alpha[1]
    s, se = sum_fine(w[0], E(w[1]), 16, -u, ue, 32)
    s, se = sum_fine(s, se, 40, -(w[0] * lrwd[0]), E(w[1] + lrwd[1]), 32)
    wm, we = round_elem(s, se, 16, _unit_draws(rng, n, dev))
    return {"g": (gm, ge), "m": (mm, int(me)), "code": code_new, "T": T_new, "w": (wm, int(we))}


class Opt:
    """AdamW state in chip form: per tensor m (INT8, padded like Params.m) with unit exponents, log8 codes
    (padded) and the unit tops T (rb, cb). Host initial state: m = 0, codes 255, exponents and T = 0."""

    def __init__(self, dev=None):
        self.m, self.me, self.code, self.T = {}, {}, {}, {}
        for name, shp in TENSORS:
            rb, cb = LAYOUT.grid[name]
            full = (rb * 16, cb * 16) if len(shp) == 2 else (rb * 16,)
            self.m[name] = torch.zeros(full, dtype=torch.int64, device=dev)
            self.code[name] = torch.full(full, CODE_ZERO, dtype=torch.int64, device=dev)
            self.me[name] = torch.zeros(rb, cb, dtype=torch.int64, device=dev)
            self.T[name] = torch.zeros(rb, cb, dtype=torch.int64, device=dev)


def _unit_view(x: Tensor, i: int, j: int) -> Tensor:
    """Elements of unit (i, j) in row-major order (tile rows of 16); a bias block for 1-D x."""
    return x[i * 16:(i + 1) * 16, j * 16:(j + 1) * 16].reshape(-1) if x.dim() == 2 else x[i * 16:(i + 1) * 16]


def _unit_store(x: Tensor, i: int, j: int, v: Tensor):
    if x.dim() == 2:
        x[i * 16:(i + 1) * 16, j * 16:(j + 1) * 16] = v.reshape(16, 16)
    else:
        x[i * 16:(i + 1) * 16] = v


def train_b(P: Params, O: Opt, rng: Rng, recs: list[dict], deltas: list[dict], regs: dict,
            E_g: dict[str, int] | None = None) -> dict:
    """TRAIN_B (spec 4.3.5, 4.3.6): unit gradients, global norm and clip factor, then AdamW unit by unit in W
    order; P and O are updated in place (E_T rewritten). regs: CLIP, ALPHA, LRWD as (M, E).
    Returns GNORM (M, E) and the clip factor."""
    G = {name: weight_grad(recs, deltas, name, None if E_g is None else E_g[name])[:2] for name, _ in TENSORS}
    gnorm, c, _ = grad_norm_clip(G, regs["CLIP"])
    for name, _ in TENSORS:
        rb, cb = LAYOUT.grid[name]
        gm, ge = G[name]
        for i in range(rb):
            for j in range(cb):
                r = adamw_unit(rng, (_unit_view(gm, i, j), int(ge[i, j])),
                               (_unit_view(P.m[name], i, j), int(P.e[name][i, j])),
                               (_unit_view(O.m[name], i, j), int(O.me[name][i, j])),
                               _unit_view(O.code[name], i, j), int(O.T[name][i, j]), c, regs["ALPHA"], regs["LRWD"])
                _unit_store(P.m[name], i, j, r["w"][0]); P.e[name][i, j] = r["w"][1]
                _unit_store(O.m[name], i, j, r["m"][0]); O.me[name][i, j] = r["m"][1]
                _unit_store(O.code[name], i, j, r["code"]); O.T[name][i, j] = r["T"]
        P.et[name] = int(P.e[name].max())
    return {"GNORM": gnorm, "c": c}


# ------------------------------------------------------------------------------------------------
# 9. REFRESH (spec 4.4, REF_IN / REF_X0 / REF_OUT layouts 7.3)
# ------------------------------------------------------------------------------------------------
def _read_state(img: Tensor, o: int) -> tuple[Tensor, Tensor]:
    """A state record: header word {e, 0, 0, 0}, then 32 words of 128 16-bit mantissas."""
    return unpack16(img[o + 1:o + 33]), unpack16(img[o:o + 1])[:1]


def _write_state(img: Tensor, o: int, m: Tensor, e: int):
    img[o:o + 1] = pack16(torch.tensor([[e, 0, 0, 0]], device=img.device))[0]
    img[o + 1:o + 33] = pack16(m)


def refresh(img: Tensor, base_in: int, base_x0: int, base_out: int, P: Params) -> list[dict]:
    """One REFRESH command: 8 lanes x 4 steps; img modified in place (REF_OUT, REF_X0)."""
    xs = [_read_state(img, base_x0 + 33 * l) for l in range(8)]
    x = (torch.stack([v[0] for v in xs]), torch.stack([v[1] for v in xs]))
    out = []
    for i in range(4):
        recs = [base_in + 7 * (4 * l + i) for l in range(8)]
        obs = (torch.stack([unpack16(img[o + 1:o + 5])[:15] for o in recs]),
               torch.stack([unpack16(img[o:o + 1])[:1] for o in recs]))
        a = torch.stack([unpack16(img[o + 5:o + 7])[:6] for o in recs])
        asm = assimilate(P, x, obs)
        x = asm["c"]
        for l in range(8):
            _write_state(img, base_out + 33 * (4 * l + i), x[0][l], int(x[1][l]))
        ev = evolve(P, x, a)
        out.append({"assimilate": asm, "evolve": ev})
        x = ev["x"]
    for l in range(8):
        _write_state(img, base_x0 + 33 * l, x[0][l], int(x[1][l]))
    return out


# ------------------------------------------------------------------------------------------------
# 10. memory images of OPT, TRAIN_IN, SCR_ACT, SCR_DELTA; TRAIN_A and TRAIN_B as commands (spec 7.3)
# ------------------------------------------------------------------------------------------------
def _units_flat(x: Tensor, name: str) -> Tensor:
    """All units of a padded tensor, in W order, each in row-major element order, concatenated."""
    rb, cb = LAYOUT.grid[name]
    if x.dim() == 2:
        return x.reshape(rb, 16, cb, 16).permute(0, 2, 1, 3).reshape(-1)
    return x.reshape(-1)


def _units_unflat(v: Tensor, name: str) -> Tensor:
    rb, cb = LAYOUT.grid[name]
    if len(dict(TENSORS)[name]) == 2:
        return v.reshape(rb, cb, 16, 16).permute(0, 2, 1, 3).reshape(rb * 16, cb * 16)
    return v.reshape(rb * 16)


def write_opt(img: Tensor, base: int, O: Opt):
    L = LAYOUT
    m = torch.cat([_units_flat(O.m[n], n) for n, _ in TENSORS])
    c = torch.cat([_units_flat(O.code[n], n) for n, _ in TENSORS])
    nw = L.o_m_off[-1]
    img[base:base + nw] = pack8(m)
    img[base + nw:base + 2 * nw] = pack8(c)

    def tab(d):
        v = torch.cat([d[n].reshape(-1) for n, _ in TENSORS])
        return pack16(torch.cat([v, v.new_zeros((-v.numel()) % 4)]))
    img[base + L.o_mexp_off:base + L.o_top_off] = tab(O.me)
    img[base + L.o_top_off:base + L.o_size] = tab(O.T)


def read_opt(img: Tensor, base: int) -> Opt:
    L = LAYOUT
    O = Opt(img.device)
    nw = L.o_m_off[-1]
    m = unpack8(img[base:base + nw], True)
    c = unpack8(img[base + nw:base + 2 * nw], False)
    me = unpack16(img[base + L.o_mexp_off:base + L.o_top_off])
    T = unpack16(img[base + L.o_top_off:base + L.o_size])
    o = 0
    for k, (name, _) in enumerate(TENSORS):
        u0 = L.first[name]
        rb, cb = L.grid[name]
        n = (L.o_m_off[u0 + rb * cb] - L.o_m_off[u0]) * 8
        O.m[name] = _units_unflat(m[o:o + n], name)
        O.code[name] = _units_unflat(c[o:o + n], name)
        O.me[name] = me[u0:u0 + rb * cb].reshape(rb, cb)
        O.T[name] = T[u0:u0 + rb * cb].reshape(rb, cb)
        o += n
    return O


def write_train_in(img: Tensor, base: int, win: dict):
    """TRAIN_IN: window b, step t = 0..24, 7 words: {e_o, vw, r, 0}, o (4), a (2, Q14); step 24: o only."""
    for b in range(8):
        for t in range(25):
            o = base + 7 * (25 * b + t)
            if t < 24:
                vw = (int(win["v"][t, b]) << 15) | int(win["w"][t, b])
                hdr = [int(win["o_e"][t, b, 0]), vw, int(win["r"][t, b]), 0]
                a = torch.cat([win["a"][t, b], win["a"].new_zeros(2)])
            else:
                hdr = [int(win["o_e"][t, b, 0]), 0, 0, 0]
                a = win["a"].new_zeros(8)
            img[o:o + 1] = pack16(torch.tensor([hdr], device=img.device))[0]
            img[o + 1:o + 5] = pack16(torch.cat([win["o_m"][t, b], win["o_m"].new_zeros(1)]))
            img[o + 5:o + 7] = pack16(a)


def read_train_in(img: Tensor, base: int) -> dict:
    dev = img.device
    win = {"o_m": torch.zeros(25, 8, 15, dtype=torch.int64, device=dev),
           "o_e": torch.zeros(25, 8, 1, dtype=torch.int64, device=dev),
           "a": torch.zeros(24, 8, 6, dtype=torch.int64, device=dev),
           "v": torch.zeros(24, 8, dtype=torch.int64, device=dev),
           "w": torch.zeros(24, 8, dtype=torch.int64, device=dev),
           "r": torch.zeros(24, 8, dtype=torch.int64, device=dev)}
    for b in range(8):
        for t in range(25):
            o = base + 7 * (25 * b + t)
            h = unpack16(img[o:o + 1]).tolist()
            win["o_e"][t, b, 0] = h[0]
            win["o_m"][t, b] = unpack16(img[o + 1:o + 5])[:15]
            if t < 24:
                vw = h[1] & M16
                win["v"][t, b], win["w"][t, b], win["r"][t, b] = vw >> 15, vw & 0xFF, h[2]
                win["a"][t, b] = unpack16(img[o + 5:o + 7])[:6]
    return win


ACT_REC, DLT_REC = 416, 412


def set16(img: Tensor, o: int, k: int, v: int):
    """Write the 16-bit field k (0..3) of word o, leaving the other fields."""
    w = int(img[o]) & ((1 << 64) - 1)
    w = (w & ~(0xFFFF << (16 * k))) | ((v & 0xFFFF) << (16 * k))
    img[o] = w - (1 << 64) if w >= 1 << 63 else w
ACT_WIN = 24 * ACT_REC + 33


def _vec(img: Tensor, o: int, v: Tensor, words: int):
    v = torch.nn.functional.pad(v, (0, 4 * words - v.shape[-1]))
    img[o:o + words] = pack16(v)


def write_act(img: Tensor, base: int, recs: list[dict]):
    """SCR_ACT records (spec 7.3), window-major; h, q, k1, k2 and their header exponents are not written
    when v_t = 0."""
    for b in range(8):
        for t in range(24):
            R = recs[t]
            o = base + ACT_WIN * b + ACT_REC * t
            asm, ev, hd = R["asm"], R["ev"], R["hd"]
            ex = [R["s8"][1], asm["h"][1], asm["q"][1], asm["k1"][1], asm["k2"][1], R["c"][1], ev["u"][1],
                  ev["eta"][1], hd["m"][1], hd["j"][1]]
            for k, x in enumerate(ex):                     # h, q, k1, k2 exponents: only with their vectors
                if k not in (1, 2, 3, 4) or int(R["v"][b]):
                    set16(img, o + k // 4, k % 4, int(x[b, 0]))
            _vec(img, o + 3, R["s8"][0][b], 32)
            if int(R["v"][b]):
                _vec(img, o + 35, asm["h"][0][b], 32)
                _vec(img, o + 67, asm["q"][0][b], 40)
                _vec(img, o + 107, asm["k1"][0][b], 32)
                _vec(img, o + 139, asm["k2"][0][b], 32)
            _vec(img, o + 171, R["c"][0][b], 32)
            _vec(img, o + 203, ev["u"][0][b], 32)
            _vec(img, o + 235, torch.cat([ev["a_r"][b], ev["a_z"][b], ev["a_n"][b]]), 96)
            _vec(img, o + 331, ev["eta"][0][b], 32)
            _vec(img, o + 363, hd["m"][0][b], 32)
            _vec(img, o + 395, hd["j"][0][b], 16)
            _vec(img, o + 411, hd["o_hat"][0][b], 4)                     # G15: predictions for backward
            _vec(img, o + 415, torch.tensor([int(hd["o_hat"][1][b, 0]), int(hd["r_hat"][0][b, 0]),
                                             int(hd["r_hat"][1][b, 0]), 0], device=img.device), 1)
        o = base + ACT_WIN * b + ACT_REC * 24
        s8 = recs[24]["s8"]
        _vec(img, o, torch.tensor([int(s8[1][b, 0])], device=img.device), 1)
        _vec(img, o + 1, s8[0][b], 32)


DLT_FIELDS = [("d_o", 4), ("d_r", 1), ("dm", 32), ("dj", 16), ("dgi", 96), ("dgh", 96), ("du", 32), ("dc", 32),
              ("dk2", 32), ("dk1", 32), ("dp", 4), ("dh", 32)]
ASM_DELTAS = ("dk2", "dk1", "dp", "dh")


def write_delta(img: Tensor, base: int, recs: list[dict], deltas: list[dict], E_g: dict[str, int]):
    """SCR_DELTA records (spec 7.3), window-major; the assimilate deltas are not written when v_t = 0; then
    the 8-word E_g table (one int16 per tensor, TENSORS order)."""
    for b in range(8):
        for t in range(24):
            D = deltas[t]
            o = base + DLT_REC * (24 * b + t)
            for i, (k, _) in enumerate(DLT_FIELDS):
                if k not in ASM_DELTAS or int(recs[t]["v"][b]):
                    set16(img, o + i // 4, i % 4, int(D[k][1][b, 0]))
            o += 3
            for k, n in DLT_FIELDS:
                if k not in ASM_DELTAS or int(recs[t]["v"][b]):
                    _vec(img, o, D[k][0][b], n)
                o += n
    _vec(img, base + DLT_REC * 192, torch.tensor([E_g[n] for n, _ in TENSORS], device=img.device), 8)


def train_a_cmd(img: Tensor, bases: dict, regs: dict, rng: Rng) -> tuple[list[dict], list[dict]]:
    """TRAIN_A as a command on the memory image: reads W and TRAIN_IN, writes SCR_ACT and SCR_DELTA (with the
    E_g table). regs: K_OBS, K_REW (M, E). Returns the in-memory records too."""
    P = read_w(img, bases["W"])
    win = read_train_in(img, bases["TIN"])
    recs = train_forward(P, win)
    deltas = train_backward(P, rng, recs, win, regs["K_OBS"], regs["K_REW"])
    E_g = {n: weight_grad(recs, deltas, n)[2] for n, _ in TENSORS}
    write_act(img, bases["SACT"], recs)
    write_delta(img, bases["SDLT"], recs, deltas, E_g)
    return recs, deltas


def train_b_cmd(img: Tensor, bases: dict, regs: dict, rng: Rng) -> dict:
    """TRAIN_B as a command: reads W, OPT, SCR_ACT, SCR_DELTA (with the E_g table) and TRAIN_IN (for a8) from
    the image; writes W and OPT back."""
    P = read_w(img, bases["W"])
    O = read_opt(img, bases["OPT"])
    recs, deltas, E_g = read_records(img, bases)
    out = train_b(P, O, rng, recs, deltas, regs, E_g)
    write_w(img, bases["W"], P)
    write_opt(img, bases["OPT"], O)
    return out



def read_records(img: Tensor, bases: dict) -> tuple[list[dict], list[dict], dict[str, int]]:
    """What TRAIN_B reads back: the SCR_ACT / SCR_DELTA fields of the gradient pairs (spec 7.2), the action
    a8 re-rounded from TRAIN_IN (G10), and the E_g table. Fields not written (v_t = 0) hold whatever the memory
    had; TRAIN_B skips them."""
    ba, bd, bt = bases["SACT"], bases["SDLT"], bases["TIN"]
    F = {"s8": (3, 128, 0), "h": (35, 128, 1), "q": (67, 160, 2), "k1": (107, 128, 3), "k2": (139, 128, 4),
         "c": (171, 128, 5), "u": (203, 128, 6), "m": (363, 128, 8), "j": (395, 64, 9)}

    def g16(o, k):
        v = (int(img[o]) >> (16 * k)) & 0xFFFF
        return v - 0x10000 if v >= 0x8000 else v

    def act(name, t):
        m = torch.zeros(8, F[name][1], dtype=torch.int64, device=img.device)
        e = torch.zeros(8, 1, dtype=torch.int64, device=img.device)
        for b in range(8):
            o = ba + ACT_WIN * b + ACT_REC * t
            if t == 24:
                m[b], e[b] = unpack16(img[o + 1:o + 33]), g16(o, 0)
                continue
            off, n, k = F[name]
            m[b] = unpack16(img[o + off:o + off + n // 4])
            e[b] = g16(o + k // 4, k % 4)
        return m, e
    win = read_train_in(img, bt)
    recs = []
    for t in range(24):
        a8 = round_bfp(_pad16(win["a"][t]), torch.full((8, 1), -14, device=img.device), 8)
        recs.append({"v": win["v"][t], "c": act("c", t),
                     "hd": {"m": act("m", t), "j": act("j", t), "s8": act("s8", t + 1)},
                     "asm": {"h": act("h", t), "s8": act("s8", t), "k2": act("k2", t), "k1": act("k1", t),
                             "q": act("q", t)},
                     "ev": {"u": act("u", t), "a8": a8}})
    deltas = []
    for t in range(24):
        D, o0 = {}, 3
        for i, (k, n) in enumerate(DLT_FIELDS):
            m = torch.zeros(8, 4 * n, dtype=torch.int64, device=img.device)
            e = torch.zeros(8, 1, dtype=torch.int64, device=img.device)
            for b in range(8):
                o = bd + DLT_REC * (24 * b + t)
                m[b] = unpack16(img[o + o0:o + o0 + n])
                e[b] = g16(o + i // 4, i % 4)
            D[k] = (m[:, :{"d_o": 15, "d_r": 1, "dp": 15}.get(k, 4 * n)], e)
            o0 += n
        deltas.append(D)
    eg = unpack16(img[bd + DLT_REC * 192:bd + DLT_REC * 192 + 8])
    return recs, deltas, {n: int(eg[i]) for i, (n, _) in enumerate(TENSORS)}


# ------------------------------------------------------------------------------------------------
# 11. fast TRAIN_B: AdamW on many units at once (bit-identical to adamw_unit in W order; for long runs)
# ------------------------------------------------------------------------------------------------
def _round_rows(m: Tensor, e: Tensor, bits: int, rand: Tensor) -> tuple[Tensor, Tensor]:
    """round_elem for each row (one unit per row); e per element or per row; stochastic."""
    e = e.expand_as(m)
    nz = m != 0
    top = torch.where(nz, e + bitlen(m.abs()), torch.full_like(e, -(1 << 20)))
    E = torch.maximum(e.amin(1, keepdim=True), top.amax(1, keepdim=True) - (bits - 1))
    k = E - e
    right = (m + (rand & ((torch.ones_like(k) << k.clamp(0, 32)) - 1))) >> k.clamp_min(0)
    return saturate(torch.where(k >= 0, right, m << (-k).clamp(0, 39)), bits), E


def adamw_rows(base: Tensor, dWm, dWe, wm, we, mm, me, code, T, c, alpha, lrwd) -> dict:
    """adamw_unit for U units of n elements at once. base (U,): each unit's first draw (its four passes use
    base + p*n + i). Exponents and T are (U, 1)."""
    dev = wm.device
    U, n = wm.shape
    i = torch.arange(n, device=dev)
    draws = [arx32((base[:, None] + p * n + i[None]) & M32) for p in range(4)]
    gm, ge = _round_rows(dWm * c[0], dWe + c[1], 16, draws[0])
    s, se = sum_fine(mm, me, 8, -(mm * B1C), me - B1S, 21)
    s, se = sum_fine(s, se, 24, gm * B1C, ge - B1S, 29)
    mn, men = _round_rows(s, se, 8, draws[1])
    Ls = T - code
    vd = torch.where(code == CODE_ZERO, torch.zeros_like(code), torch.tensor(P8, device=dev)[Ls & 7])
    ve = (Ls >> 3) - 14
    s, se = sum_fine(vd, ve, 16, -(vd * B2C), ve - B2S, 31)
    h = rsr(gm * SQ1B2, 12)
    s, se = sum_fine(s, se, 39, h * h, 2 * (ge - 4), 29)
    r5 = draws[2] >> 27
    nzv = s > 0
    sc = s.clamp_min(1)
    k = bitlen(sc) - 1
    f6 = torch.where(k >= 6, sc >> (k - 6).clamp_min(0), sc << (6 - k).clamp_min(0)) & 63
    Lnew = ((se + k) * 256 + torch.tensor(LG64, device=dev)[f6] + r5) >> 5
    Tn = torch.where(nzv, Lnew, torch.full_like(Lnew, -(1 << 40))).amax(1, keepdim=True)
    Tn = torch.where(nzv.any(1, keepdim=True), Tn, torch.zeros_like(Tn))
    coden = torch.where(nzv, (Tn - Lnew).clamp(0, 254), torch.full_like(Lnew, CODE_ZERO))
    Ls = Tn - coden
    p = rsr(mn * torch.tensor(N16, device=dev)[Ls & 15], torch.full_like(mn, 8))
    s, se = sum_fine(wm, we, 16, -(p * alpha[0]), men - 6 - (Ls >> 4) + alpha[1], 32)
    s, se = sum_fine(s, se, 40, -(wm * lrwd[0]), we + lrwd[1], 32)
    wn, wen = _round_rows(s, se, 16, draws[3])
    return {"w": (wn, wen), "m": (mn, men), "code": coden, "T": Tn}


def _rows(x: Tensor, name: str) -> Tensor:
    """Padded tensor -> (units, n) in W unit order, elements row-major."""
    rb, cb = LAYOUT.grid[name]
    return x.reshape(rb, 16, cb, 16).permute(0, 2, 1, 3).reshape(rb * cb, 256) if x.dim() == 2 else x.reshape(rb, 16)


def _unrows(v: Tensor, name: str) -> Tensor:
    rb, cb = LAYOUT.grid[name]
    if len(dict(TENSORS)[name]) == 2:
        return v.reshape(rb, cb, 16, 16).permute(0, 2, 1, 3).reshape(rb * 16, cb * 16)
    return v.reshape(rb * 16)


def train_b_fast(P: Params, O: Opt, rng: Rng, recs, deltas, regs: dict, E_g=None) -> dict:
    """train_b with AdamW vectorized per tensor; identical results and draw counter."""
    G = {name: weight_grad(recs, deltas, name, None if E_g is None else E_g[name])[:2] for name, _ in TENSORS}
    gnorm, c, _ = grad_norm_clip(G, regs["CLIP"])
    ctr = rng.ctr
    for name, _ in TENSORS:
        rb, cb = LAYOUT.grid[name]
        U = rb * cb
        n = 256 if P.m[name].dim() == 2 else 16
        base = ctr + 4 * n * torch.arange(U, dtype=torch.int64, device=P.m[name].device)
        ctr += 4 * n * U
        col = lambda x: x.reshape(U, 1)                                   # noqa: E731
        r = adamw_rows(base, _rows(G[name][0], name), col(G[name][1]), _rows(P.m[name], name), col(P.e[name]),
                       _rows(O.m[name], name), col(O.me[name]), _rows(O.code[name], name), col(O.T[name]),
                       c, regs["ALPHA"], regs["LRWD"])
        P.m[name], P.e[name] = _unrows(r["w"][0], name), r["w"][1].reshape(rb, cb)
        O.m[name], O.me[name] = _unrows(r["m"][0], name), r["m"][1].reshape(rb, cb)
        O.code[name], O.T[name] = _unrows(r["code"], name), r["T"].reshape(rb, cb)
        P.et[name] = int(P.e[name].max())
    rng.ctr = ctr & M32
    return {"GNORM": gnorm, "c": c}
