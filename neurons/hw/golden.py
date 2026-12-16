"""Bit-exact golden model of the WM chip, v2 spec (docs/hw/wm_chip_algorithm_v2.md).

Everything here is defined on integers. The RTL must reproduce these functions bit for bit; the definitions
(rounding, shift alignment, table contents, random draw order) are the spec, written down in
docs/hw/wm_chip_golden_v2.md.

Implementation notes (not part of the spec):
- Tensors are torch int64 on any device. Matrix products are computed in float64 on integer values, which is
  exact while |sum| < 2**53; the 40-bit accumulator bound (checked) is far below that.
- A block-floating-point vector is a pair (m, e): integer mantissas m of shape (..., n) and one exponent per
  vector e of shape (..., 1). Its value is m * 2**e.
"""
from __future__ import annotations

import math

import torch

Tensor = torch.Tensor

# ------------------------------------------------------------------------------------------------
# formats
# ------------------------------------------------------------------------------------------------
W_BITS = 16          # weights, biases, normalizer registers (per-tensor exponent)
S_BITS = 16          # GRU state, GRU inputs/outputs, gate pre-activations and gate values (per-vector exponent)
A_BITS = 8           # MLP activations: inputs and outputs of every Linear (per-vector exponent)
ACC_BITS = 40        # MAC accumulator (signed)
MAX_ALIGN = 30       # max left shift when aligning two exponents; larger gaps right-shift the smaller operand

STATS = {"acc_sat": 0}
# Spec options under test (hardware cost): ARX hash for some RNG streams, gradient-buffer exponent block size
# (0 = one exponent per row). Set before building the model.
CFG = {"arx_streams": (), "arx_rounds": 6, "gbuf_block": 0}


def _bitlen(x: Tensor) -> Tensor:
    """Number of bits of |x| (0 for 0). Exact for |x| < 2**53."""
    return torch.frexp(x.abs().double()).exponent.to(torch.int64)


def rshift_round(x: Tensor, s) -> Tensor:
    """Arithmetic right shift by s >= 0 with round-half-up: (x + 2**(s-1)) >> s. s = 0 is the identity."""
    if not torch.is_tensor(s):                                  # python int: no device tensor (graph safe)
        s = min(max(int(s), 0), 62)
        return x if s == 0 else (x + (1 << (s - 1))) >> s
    s = s.clamp(0, 62)
    half = torch.where(s > 0, torch.ones_like(s) << (s - 1).clamp_min(0), torch.zeros_like(s))
    return (x + half) >> s


def shift(x: Tensor, k) -> Tensor:
    """Multiply by 2**k: left shift for k >= 0, rounded right shift for k < 0."""
    if not torch.is_tensor(k):
        k = int(k)
        return x << min(k, 62) if k >= 0 else rshift_round(x, -k)
    return torch.where(k >= 0, x << k.clamp(0, 62), rshift_round(x, (-k).clamp_min(0)))


def srshift(x: Tensor, k, rng: "RNG") -> Tensor:
    """Stochastic arithmetic right shift by k >= 0: floor((x + r) / 2**k), r = 32 random bits aligned to the top of
    the k dropped bits (r = u32 >> (32-k) for k <= 32, u32 << (k-32) otherwise). k >= 62 gives 0."""
    k = (k if torch.is_tensor(k) else torch.zeros_like(x) + int(k)).expand_as(x)
    u = rng.u32(*x.shape)
    r = torch.where(k <= 32, u >> (32 - k).clamp(0, 32), u << (k - 32).clamp(0, 30))
    out = (x + r) >> k.clamp(0, 62)
    return torch.where(k >= 62, torch.zeros_like(out), out)


def saturate(x: Tensor, bits: int) -> Tensor:
    lim = (1 << (bits - 1)) - 1
    return x.clamp(-lim, lim)


# ------------------------------------------------------------------------------------------------
# random numbers: counter-based 32-bit hash (lowbias32). Draw i of a call = hash(base + ctr + i).
# ------------------------------------------------------------------------------------------------
M32 = 0xFFFFFFFF


def _mul32(x: Tensor, c: int) -> Tensor:
    """(x * c) mod 2**32 without int64 overflow."""
    lo, hi = c & 0xFFFF, c >> 16
    return ((x * lo) + (((x * hi) & 0xFFFF) << 16)) & M32


def hash32(x: Tensor) -> Tensor:
    x = x & M32
    x = x ^ (x >> 16)
    x = _mul32(x, 0x7FEB352D)
    x = x ^ (x >> 15)
    x = _mul32(x, 0x846CA68B)
    return x ^ (x >> 16)


M16 = 0xFFFF


def arx32(x: Tensor, keys: list[int]) -> Tensor:
    """Multiply-free counter hash: Speck32-style rounds on the 16-bit halves (L, R) of x:
    L = (rotr16(L, 7) + R mod 2**16) ^ k_i;  R = rotl16(R, 2) ^ L;  output (L << 16) | R."""
    L, R = (x >> 16) & M16, x & M16
    for k in keys:
        L = ((((L >> 7) | (L << 9)) & M16) + R) & M16 ^ k
        R = (((R << 2) | (R >> 14)) & M16) ^ L
    return (L << 16) | R


class RNG:
    """One stream = one hardware generator. Each call consumes numel(shape) consecutive counters, row-major.
    Streams listed in CFG["arx_streams"] use arx32 on the counter with per-stream 16-bit round keys
    k_i = hash32(base + 1 + i) & 0xFFFF (fixed registers); the others use hash32(base + counter)."""

    def __init__(self, seed: int, stream: int, dev):
        self.dev = dev
        self.base = int(hash32(torch.tensor([(seed * 0x9E3779B1 + stream) & M32]))[0])
        self.ctr = torch.zeros((), dtype=torch.int64, device=dev)        # device-resident (CUDA-graph safe)
        self.arx = stream in CFG["arx_streams"]
        if self.arx:
            r = CFG["arx_rounds"]
            self.keys = [int(v) & M16 for v in hash32(torch.tensor([(self.base + 1 + i) & M32 for i in range(r)]))]

    def u32(self, *shape) -> Tensor:
        n = math.prod(shape)
        idx = torch.arange(n, dtype=torch.int64, device=self.dev)
        if self.arx:
            out = arx32((self.ctr + idx) & M32, self.keys).view(*shape)
        else:
            out = hash32((self.base + self.ctr + idx) & M32).view(*shape)
        self.ctr.add_(n).bitwise_and_(M32)
        return out


# ------------------------------------------------------------------------------------------------
# block floating point
# ------------------------------------------------------------------------------------------------
class BV:
    """Block-FP vectors: value = m * 2**e, one exponent per vector (last dim)."""
    __slots__ = ("m", "e")

    def __init__(self, m: Tensor, e: Tensor):
        self.m, self.e = m, e

    def float(self) -> Tensor:
        return self.m.double() * torch.exp2(self.e.double())

    def __getitem__(self, k):
        return BV(self.m[k], self.e[k])

    def expand(self, n: int) -> "BV":
        return BV(self.m.expand(n, -1).contiguous(), self.e.expand(n, -1).contiguous())


def requant(m: Tensor, e: Tensor, bits: int, rng: RNG | None = None) -> BV:
    """Round each vector to `bits` signed mantissas. Shift s = max(0, bitlen(max|m|) - (bits-1)); nearest
    (round half up) if rng is None, else stochastic: (m + (u32 & (2**s - 1))) >> s. Saturates at ±(2**(bits-1)-1)."""
    s = (_bitlen(m.abs().amax(-1, keepdim=True)) - (bits - 1)).clamp_min(0)
    q = rshift_round(m, s) if rng is None else srshift(m, s, rng)
    return BV(saturate(q, bits), e + s)


def from_float(x: Tensor, bits: int) -> BV:
    """Host-side conversion (observations; checkpoint loading): per-vector exponent, round half up."""
    x = x.double()
    qmax = (1 << (bits - 1)) - 1
    amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    e = torch.ceil(torch.log2(amax / qmax)).to(torch.int64)
    m = torch.floor(x * torch.exp2(-e.double()) + 0.5).to(torch.int64)
    return BV(saturate(m, bits), e)


def _vbits(m: Tensor, e: Tensor) -> Tensor:
    """bitlen of max|m| at the granularity of e (per vector if e has last dim 1, else per element)."""
    bl = _bitlen(m)
    return bl.amax(-1, keepdim=True) if e.shape[-1] == 1 and m.shape[-1] != 1 else bl


def align(a: BV, b: BV) -> tuple[Tensor, Tensor, Tensor]:
    """Bring a and b to one exponent e_r = max(min(ea, eb), max(ea, eb) - MAX_ALIGN, top - 60), where top is the
    larger of (e + bitlen(max|m|)). Exact unless a gap exceeds the limits (then the smaller operand is
    right-shifted, round half up); the 60-bit guard keeps every aligned mantissa below 2**60."""
    top = torch.maximum(a.e + _vbits(a.m, a.e), b.e + _vbits(b.m, b.e))
    er = torch.maximum(torch.minimum(a.e, b.e), torch.maximum(a.e, b.e) - MAX_ALIGN)
    er = torch.maximum(er, top - 60)
    return shift(a.m, a.e - er), shift(b.m, b.e - er), er


def add(a: BV, b: BV, bits: int | None, sub: bool = False, rng: "RNG | None" = None) -> BV:
    ma, mb, er = align(a, b)
    m = ma - mb if sub else ma + mb
    return BV(m, er) if bits is None else requant(m, er, bits, rng)


def mul(a: BV, b: BV) -> BV:
    """Elementwise product, exact (mantissa widths add)."""
    return BV(a.m * b.m, a.e + b.e)


def concat(parts: list[BV], bits: int, rng: "RNG | None" = None) -> BV:
    er = torch.stack([p.e for p in parts]).amin(0)
    emax = torch.stack([p.e for p in parts]).amax(0)
    top = torch.stack([p.e + _vbits(p.m, p.e) for p in parts]).amax(0)
    er = torch.maximum(torch.maximum(er, emax - MAX_ALIGN), top - 60)
    return requant(torch.cat([shift(p.m, p.e - er) for p in parts], -1), er, bits, rng)


def to_fixed(v: BV, frac: int) -> Tensor:
    """Integer value * 2**frac (round half up)."""
    return shift(v.m, v.e + frac)


# ------------------------------------------------------------------------------------------------
# weights and layers
# ------------------------------------------------------------------------------------------------
class QTensor:
    """INT16 tensor with one power-of-two exponent per tensor."""

    def __init__(self, m: Tensor, e):
        self.m, self.e = m, (e if torch.is_tensor(e) else int(e))

    @staticmethod
    def from_float(x: Tensor, bits: int = W_BITS) -> "QTensor":
        x = x.detach().double()
        qmax = (1 << (bits - 1)) - 1
        e = math.ceil(math.log2(max(float(x.abs().max()), 1e-30) / qmax))
        m = torch.floor(x * 2.0 ** (-e) + 0.5).to(torch.int64).clamp(-qmax, qmax)
        return QTensor(m, e)

    def float(self) -> Tensor:
        return self.m.double() * 2.0 ** self.e

    def to(self, dev) -> "QTensor":
        return QTensor(self.m.to(dev), self.e)


def linear(W: QTensor, b: QTensor, x: BV, Wd: Tensor | None = None) -> BV:
    """Accumulate W x exactly, add the bias aligned to e_r = max(e_x + e_W, e_b - 23), saturate to ACC_BITS.
    Returns the raw accumulator vector (not yet rounded)."""
    acc = (x.m.double() @ (W.m.double().t() if Wd is None else Wd)).to(torch.int64)
    ea = x.e + W.e
    er = torch.maximum(ea, ea * 0 + (b.e - 23))
    m = shift(acc, ea - er) + shift(b.m.expand_as(acc), b.e - er)
    lim = (1 << (ACC_BITS - 1)) - 1
    if STATS.get("check_sat", True):
        n_sat = int((m.abs() > lim).sum())
        STATS["acc_sat"] += n_sat
    return BV(m.clamp(-lim, lim), er)


def relu(x: BV) -> BV:
    return BV(x.m.clamp_min(0), x.e)


# ------------------------------------------------------------------------------------------------
# sigmoid / tanh: 32-segment piecewise-linear table on [-4, 4] in Q14, input converted to Q12
# ------------------------------------------------------------------------------------------------
LUT_N, LUT_LO = 32, -4.0
TANH_T = [int(math.floor(math.tanh(LUT_LO + 0.25 * k) * 2 ** 14 + 0.5)) for k in range(LUT_N + 1)]
_TT: dict = {}


def _table(dev) -> Tensor:
    if dev not in _TT:
        _TT[dev] = torch.tensor(TANH_T, dtype=torch.int64, device=dev)
    return _TT[dev]


def tanh_q(x: BV, pre_shift: int = 0) -> tuple[BV, Tensor]:
    """tanh(x * 2**pre_shift) -> (Q14 vector, segment slope in Q14 per unit input, 0 when saturated)."""
    k = (x.e + 12 + pre_shift).clamp(-62, 40)
    m = torch.where(k > 0, x.m.clamp(-(1 << 20), 1 << 20), x.m)  # |m| >= 2**20 saturates anyway when k > 0
    xq = shift(m, k)                                            # Q12
    sat = xq.abs() >= 4 * 4096
    u = xq.clamp(-4 * 4096, 4 * 4096) + 4 * 4096                # [0, 32768]
    i = (u >> 10).clamp_max(LUT_N - 1)
    f = u - (i << 10)
    T = _table(x.m.device)
    t0, t1 = T[i], T[i + 1]
    y = t0 + rshift_round((t1 - t0) * f, 10)
    slope = torch.where(sat, torch.zeros_like(y), (t1 - t0) << 2)
    return BV(y, torch.full_like(x.e, -14)), slope


def sigmoid_q(x: BV) -> tuple[BV, Tensor]:
    """sigmoid(x) = (1 + tanh(x/2)) / 2 -> Q15 vector (m = 2**14 + t, e = -15)."""
    t, slope = tanh_q(x, pre_shift=-1)
    return BV(t.m + (1 << 14), torch.full_like(x.e, -15)), slope


# ------------------------------------------------------------------------------------------------
# world model
# ------------------------------------------------------------------------------------------------
LAYERS = ["act", "gi", "gh", "dec0", "dec1", "upd0", "upd1", "upd2", "rew0", "rew1", "v0", "v1"]
CK_NAMES = {"act": "act_proj.0", "gi": ("gru.weight_ih", "gru.bias_ih"), "gh": ("gru.weight_hh", "gru.bias_hh"),
            "dec0": "dec.0", "dec1": "dec.2", "upd0": "upd.0", "upd1": "upd.2", "upd2": "upd.4"}
Q_Z12 = 12           # latent normalizer registers (mu_z, sd_z): Q12, 32-bit


def float_params(ck: dict) -> dict[str, Tensor]:
    """Float weights from a software checkpoint, with the action scaling folded into act_proj."""
    wm, nz, out = ck["wm"], ck["nz"], {}
    for k, v in CK_NAMES.items():
        wn, bn = v if isinstance(v, tuple) else (v + ".weight", v + ".bias")
        out[k + ".w"], out[k + ".b"] = wm[wn].double(), wm[bn].double()
    asd, amu = nz["asd"].double().to(out["act.w"].device), nz["amu"].double().to(out["act.w"].device)
    out["act.w"] = out["act.w"] / asd
    out["act.b"] = out["act.b"] - out["act.w"] @ amu
    for k, n in (("rew0", "0"), ("rew1", "2")):
        out[k + ".w"], out[k + ".b"] = ck["rhead"][n + ".weight"].double(), ck["rhead"][n + ".bias"].double()
    for k, n in (("v0", "0.0"), ("v1", "0.2")):
        out[k + ".w"], out[k + ".b"] = ck["v"][n + ".weight"].double(), ck["v"][n + ".bias"].double()
    return out


class GoldenWM:
    """Chip world model + reward head + V head (inference path). P: name -> INT16 QTensor."""

    def __init__(self, P: dict[str, QTensor], obs_mu: Tensor, obs_sd: Tensor, z_mu: Tensor, z_sd: Tensor, dev,
                 gamma: float = 0.99, r_max: float = 2.0):
        self.dev, self.P = dev, P
        self.obs_mu = QTensor.from_float(obs_mu.view(-1)).to(dev)
        self.obs_isd = QTensor.from_float(1.0 / obs_sd.view(-1).double()).to(dev)
        self.z_mu = torch.floor(z_mu.double() * 2 ** Q_Z12 + 0.5).to(torch.int64).to(dev)     # Q12 registers
        self.z_sd = torch.floor(z_sd.double() * 2 ** Q_Z12 + 0.5).to(torch.int64).to(dev).clamp_min(1)
        self.d = P["gh.w"].m.shape[1]
        self.gamma, self.r_max = gamma, r_max
        self._wd: dict[str, Tensor] = {}

    @classmethod
    def from_ckpt(cls, ck: dict, dev, gamma=0.99, r_max=2.0) -> "GoldenWM":
        P = {k: QTensor.from_float(v).to(dev) for k, v in float_params(ck).items()}
        nz = ck["nz"]
        return cls(P, nz["mu"], nz["sd"], ck["zstat"]["mu"], ck["zstat"]["sd"], dev, gamma, r_max)

    def refresh(self):
        """Weights changed in place: refresh the float64 matmul copies in place (CUDA-graph safe)."""
        for k, v in self._wd.items():
            v.copy_(self.P[k + ".w"].m.double().t())

    # ---- helpers ----
    def lin(self, name: str, x: BV, in_bits: int = A_BITS, out_bits: int = A_BITS) -> tuple[BV, BV]:
        """Returns (rounded output, rounded input). The rounded input is what the backward pass needs."""
        W, b = self.P[name + ".w"], self.P[name + ".b"]
        if name not in self._wd:
            self._wd[name] = W.m.double().t().contiguous()
        xq = requant(x.m, x.e, in_bits)
        a = linear(W, b, xq, self._wd[name])
        return requant(a.m, a.e, out_bits), xq

    def _reg(self, t: QTensor, n: int) -> BV:
        return BV(t.m.expand(n, -1), torch.zeros((n, 1), dtype=torch.int64, device=self.dev) + t.e)

    def init_state(self, n: int) -> BV:
        return BV(torch.zeros(n, self.d, dtype=torch.int64, device=self.dev), torch.zeros(n, 1, dtype=torch.int64, device=self.dev))

    def z_isd(self) -> Tensor:
        """1/sd_z in Q20 (one reciprocal per dimension, round half up)."""
        return ((1 << 32) + self.z_sd // 2) // self.z_sd

    # ---- operations ----
    def gru(self, x: BV, a: BV, cache: dict | None = None) -> BV:
        """evolve: a = actions in [-1, 1] as a Q14 block-FP vector (e = -14)."""
        u, aq = self.lin("act", a)
        u = relu(u)                                                     # 8-bit
        gi, uq = self.lin("gi", u, S_BITS, S_BITS)
        gh, hq = self.lin("gh", x, S_BITS, S_BITS)
        d = self.d
        sl = lambda v, k: BV(v.m[:, k * d:(k + 1) * d], v.e)  # noqa: E731
        r, sr = sigmoid_q(add(sl(gi, 0), sl(gh, 0), None))
        z, sz = sigmoid_q(add(sl(gi, 1), sl(gh, 1), None))
        ghn = sl(gh, 2)
        n, sn = tanh_q(add(sl(gi, 2), mul(r, ghn), None))
        one_m_z = BV((1 << 15) - z.m, z.e)
        out = add(mul(one_m_z, n), mul(z, x), S_BITS)
        if cache is not None:
            cache.update(aq=aq, u=u, uq=uq, hq=hq, r=r, z=z, n=n, ghn=ghn, sr=sr, sz=sz, sn=sn, one_m_z=one_m_z, x=x)
        return out

    def evolve(self, x: BV, a: BV) -> BV:
        return self.gru(x, a)

    def predict(self, x: BV, cache: dict | None = None) -> BV:
        h, xq = self.lin("dec0", x)
        h = relu(h)
        p, hq = self.lin("dec1", h)
        if cache is not None:
            cache.update(xq=xq, h=h, hq=hq)
        return p

    def norm_obs(self, o: BV) -> BV:
        n = o.m.shape[0]
        return requant(*_mt(mul(add(o, self._reg(self.obs_mu, n), None, sub=True), self._reg(self.obs_isd, n))), S_BITS)

    def assimilate(self, x: BV, o_norm: BV, p: BV | None = None, cache: dict | None = None) -> BV:
        """Fully visible observation (v = 1); p = predict(x) if already computed. Masked steps are the identity."""
        n = x.m.shape[0]
        if p is None:
            p = self.predict(x)
        err = add(o_norm, p, S_BITS, sub=True)
        one = BV(torch.ones(n, 1, dtype=torch.int64, device=self.dev), torch.zeros(n, 1, dtype=torch.int64, device=self.dev))
        h0 = concat([x, o_norm, err, one], A_BITS)
        h1, q0 = self.lin("upd0", h0)
        h1 = relu(h1)
        h2, q1 = self.lin("upd1", h1)
        h2 = relu(h2)
        h3, q2 = self.lin("upd2", h2)
        if cache is not None:
            cache.update(q0=q0, h1=h1, q1=q1, h2=h2, q2=q2)
        return add(x, h3, S_BITS)

    def reward(self, x: BV, cache: dict | None = None) -> BV:
        h, xq = self.lin("rew0", x)
        h = relu(h)
        r, hq = self.lin("rew1", h)
        if cache is not None:
            cache.update(xq=xq, h=h, hq=hq)
        return r

    def znorm(self, x: BV) -> BV:
        """(x - mu_z) / sd_z: Q12 difference times the Q20 reciprocal -> block-FP vector with e = -32."""
        xf = to_fixed(x, Q_Z12)
        return BV((xf - self.z_mu) * self.z_isd(), torch.full_like(x.e, -32))

    def value(self, x: BV, prefix: str = "v", cache: dict | None = None) -> BV:
        h, xq = self.lin(prefix + "0", self.znorm(x))
        h = relu(h)
        v, hq = self.lin(prefix + "1", h)
        if cache is not None:
            cache.update(xq=xq, h=h, hq=hq)
        return v


    # ---- external actor-critic support (wm_chip_io_v2 §5.5–5.6); no RNG use, no state change ----
    def heads(self, x: BV) -> tuple[Tensor, Tensor]:
        """r_hat and V of each lane, Q16 ints. V is the V head output clamped to [0, r_max] in per-step reward units
        (the planner multiplies it by gamma^H / (1 - gamma) at the horizon; for return units multiply by
        1 / (1 - gamma) = 100 exactly at gamma = 0.99)."""
        r = to_fixed(self.reward(x), Q_R).squeeze(-1)
        v = to_fixed(self.value(x), Q_R).squeeze(-1).clamp(0, int(self.r_max * 2 ** Q_R))
        return r, v

    def imagine(self, x0: BV, acts_q14: Tensor, ret_latents: bool = False) -> dict:
        """IMAGINE: n lanes from start latents x0 (n x 128 BV16), host actions acts_q14 [n][H][A] (Q14). Per step:
        x = evolve(x, a_h); r_hat_h, V_h = heads(x). Returns r, v [n][H] (Q16) and, if asked, latents [n][H]."""
        n, H = acts_q14.shape[:2]
        em = torch.full((n, 1), -Q_ACT, dtype=torch.int64, device=self.dev)
        x, R, V, Zm, Ze = x0, [], [], [], []
        for h in range(H):
            x = self.evolve(x, BV(acts_q14[:, h].to(self.dev), em))
            r, v = self.heads(x)
            R.append(r), V.append(v)
            if ret_latents:
                Zm.append(x.m), Ze.append(x.e)
        out = {"r": torch.stack(R, 1), "v": torch.stack(V, 1)}
        if ret_latents:
            out["z_m"], out["z_e"] = torch.stack(Zm, 1), torch.stack(Ze, 1)
        return out

    def encode(self, obs: Tensor, acts_q14: Tensor, T: int, x0: BV | None = None, ret_heads: bool = False) -> dict:
        """ENCODE: windows obs [n][>=T][D] (raw, host-converted to BV16 per vector) and actions [n][>=T][A] (Q14),
        all steps visible, start x0 (None: x = 0 as TRAIN). Per step t: x = assimilate(x, o_t); z_t = x;
        x = evolve(x, a_t); optionally r_hat, V of the post-evolve state. Same arithmetic as TRAIN's forward pass."""
        n = obs.shape[0]
        x = self.init_state(n) if x0 is None else x0
        em = torch.full((n, 1), -Q_ACT, dtype=torch.int64, device=self.dev)
        Zm, Ze, R, V = [], [], [], []
        for t in range(T):
            on = self.norm_obs(from_float(obs[:, t].to(self.dev), S_BITS))
            x = self.assimilate(x, on)
            Zm.append(x.m), Ze.append(x.e)
            x = self.evolve(x, BV(acts_q14[:, t].to(self.dev), em))
            if ret_heads:
                r, v = self.heads(x)
                R.append(r), V.append(v)
        out = {"z_m": torch.stack(Zm, 1), "z_e": torch.stack(Ze, 1)}
        if ret_heads:
            out["r"], out["v"] = torch.stack(R, 1), torch.stack(V, 1)
        return out


def _mt(v: BV):
    return v.m, v.e


# ------------------------------------------------------------------------------------------------
# planner (MPPI), all fixed point
# ------------------------------------------------------------------------------------------------
Q_ACT = 14           # actions, plan mean and std: Q14
Q_R = 16             # returns: Q16
Q_Z = 12             # softmax argument: Q12
Q_W = 15             # unnormalized softmax weights: Q15
E2_T = [int(math.floor(2 ** (j / 64) * 2 ** 15 + 0.5)) for j in range(65)]
SQRT3_Q14 = int(math.floor(math.sqrt(3) * 2 ** 14 + 0.5))
LOG2E_Q14 = int(math.floor(math.log2(math.e) * 2 ** 14 + 0.5))


def isqrt(v: Tensor) -> Tensor:
    """floor(sqrt(v)) for v >= 0, exact."""
    s = torch.sqrt(v.double()).floor().to(torch.int64)
    s = torch.where(s * s > v, s - 1, s)
    s = torch.where((s + 1) * (s + 1) <= v, s + 1, s)
    return s


def exp_q(z: Tensor) -> Tensor:
    """exp(z) for z <= 0 in Q12 -> Q15. exp(z) = 2**y, y = z*log2(e) (Q12); 2**frac from a 64-entry table
    with linear interpolation; integer part as a right shift (round half up)."""
    y = rshift_round(z * LOG2E_Q14, 14)
    k = torch.div(y, 4096, rounding_mode="floor")
    f = y - k * 4096
    j, fr = f >> 6, f & 63
    if ("e2", z.device) not in _TT:
        _TT[("e2", z.device)] = torch.tensor(E2_T, dtype=torch.int64, device=z.device)
    T = _TT[("e2", z.device)]
    v = T[j] + rshift_round((T[j + 1] - T[j]) * fr, 6)              # Q15, [32768, 65536)
    return rshift_round(v, (-k).clamp(0, 62))


class GoldenPlanner:
    def __init__(self, wm: GoldenWM, horizon=8, n_samples=128, iters=3, temperature=0.5, std_init=1.0,
                 std_min=0.05, seed=0, A=6):
        self.wm, self.H, self.N, self.iters, self.A = wm, horizon, n_samples, iters, A
        self.E = min(64, max(2, n_samples // 4))
        assert self.E & (self.E - 1) == 0, "elite count must be a power of two"
        self.tau_shift = int(round(-math.log2(temperature)))          # tau = 0.5 -> multiply by 2**-1
        assert 2.0 ** -self.tau_shift == temperature
        self.std_init = int(std_init * 2 ** Q_ACT)
        self.std_min = int(math.floor(std_min * 2 ** Q_ACT + 0.5))
        g = wm.gamma
        self.g_h = [int(math.floor(g ** h * 2 ** 16 + 0.5)) for h in range(horizon)]          # Q16
        self.c_v = int(math.floor(g ** horizon / (1 - g) * 2 ** 8 + 0.5))                      # Q8
        self.r_max = int(wm.r_max * 2 ** Q_R)
        self.dev = wm.dev
        self.rng_eps = RNG(seed, 1, self.dev)
        self.rng_pick = RNG(seed, 2, self.dev)
        self.sample_elite = False
        self.use_graph = False
        self._graphs, self._gout = {}, {}
        self.x = self.wm.init_state(1)
        self.mean = torch.zeros(self.H, self.A, dtype=torch.int64, device=self.dev)
        self.reset()

    def reset(self):
        self.x.m.zero_(), self.x.e.zero_()
        self.mean.zero_()

    def _set_x(self, v: BV):
        self.x.m.copy_(v.m), self.x.e.copy_(v.e)

    # ---- chip commands ----
    def observe(self, o: Tensor):
        on = self.wm.norm_obs(from_float(torch.as_tensor(o, device=self.dev).view(1, -1), S_BITS))
        self._set_x(self.wm.assimilate(self.x, on))

    def commit(self, a_q14: Tensor):
        self._set_x(self.wm.evolve(self.x, BV(a_q14.view(1, -1), torch.full((1, 1), -Q_ACT, dtype=torch.int64, device=self.dev))))

    def _eps(self) -> Tensor:
        """Irwin-Hall(4) Gaussian approximation in Q12: (sum of four 12-bit uniforms - 8190) * sqrt(3)."""
        u = self.rng_eps.u32(self.N, self.H, self.A, 4) & 4095
        return rshift_round((u.sum(-1) - 8190) * SQRT3_Q14, 14)

    def returns(self, acts: Tensor) -> Tensor:
        N = acts.shape[0]
        x = self.x.expand(N)
        R = torch.zeros(N, dtype=torch.int64, device=self.dev)
        em = torch.full((N, 1), -Q_ACT, dtype=torch.int64, device=self.dev)
        for h in range(self.H):
            x = self.wm.evolve(x, BV(acts[:, h], em))
            r = to_fixed(self.wm.reward(x), Q_R).squeeze(-1)
            R = R + rshift_round(self.g_h[h] * r, 16)
        v = to_fixed(self.wm.value(x), Q_R).squeeze(-1).clamp(0, self.r_max)
        return R + rshift_round(v * self.c_v, 8)

    def act(self) -> Tensor:
        """Returns the action as Q14 integers. With use_graph, the whole PLAN is replayed from a CUDA graph
        (one per action mode); results are identical to eager."""
        mode = bool(self.sample_elite)
        if self.use_graph and mode in self._graphs:
            self._graphs[mode].replay()
            return self._gout[mode].clone()
        out = self._act()
        if self.use_graph:
            g = torch.cuda.CUDAGraph()
            state = (self.mean.clone(), self.rng_eps.ctr.clone(), self.rng_pick.ctr.clone())
            chk, STATS["check_sat"] = STATS.get("check_sat", True), False
            with torch.cuda.graph(g):
                self._gout[mode] = self._act()
            STATS["check_sat"] = chk
            self.mean.copy_(state[0]), self.rng_eps.ctr.copy_(state[1]), self.rng_pick.ctr.copy_(state[2])
            self._graphs[mode] = g
        return out

    def _act(self) -> Tensor:
        mean = torch.cat([self.mean[1:], self.mean[-1:]])
        std = torch.full_like(mean, self.std_init)
        lim = 1 << Q_ACT
        E, lgE = self.E, self.E.bit_length() - 1
        for _ in range(self.iters):
            eps = self._eps()
            acts = (mean + rshift_round(std * eps, 12)).clamp(-lim, lim)
            acts[0] = mean.clamp(-lim, lim)
            R = self.returns(acts)
            order = torch.sort(R, descending=True, stable=True).indices[:E]
            Rt = R[order]
            mu = rshift_round(Rt.sum(), lgE)
            var = (((Rt - mu) ** 2).sum() + (E - 1) // 2) // (E - 1)                       # Q32, unbiased
            sd = isqrt(var).clamp_min(1)                                                    # Q16
            d = Rt - Rt[0]                                                                  # <= 0
            z = -torch.div(((-d) << (Q_Z - self.tau_shift)) + sd // 2, sd, rounding_mode="floor")
            w = exp_q(z.clamp_min(-16 * 4096))                                              # Q15
            S = w.sum()
            recip = ((1 << 40) + S // 2) // S
            wn = rshift_round(w * recip, 24)                                                # Q16
            el = acts[order]
            mean = rshift_round((wn[:, None, None] * el).sum(0), 16)
            dv = el - mean
            var_a = rshift_round((wn[:, None, None] * dv * dv).sum(0), 16)                 # Q28
            std = isqrt(var_a).clamp_min(self.std_min)
        self.mean.copy_(mean)
        if self.sample_elite:
            c = torch.cumsum(w, 0)
            t = (self.rng_pick.u32(1) * S) >> 32
            k = (c <= t).sum().view(1)
            return el.index_select(0, k)[0, 0].clamp(-lim, lim)
        return mean[0].clamp(-lim, lim)
