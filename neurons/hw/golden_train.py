"""Bit-exact golden model of the WM chip's between-episode training (v2 spec).

One call to GoldenTrainer.update() is one chip TRAIN step on 8 host-streamed windows:
  forward over 48 steps (8 lanes) -> integer BPTT -> per-row block-FP gradient buffers -> exact global-norm
  clip -> AdamW (INT8 m, log8 sqrt(v), INT16 w) for world model + reward head; V head on the window latents
  (its own AdamW, clip 10); V target EMA (INT16, stochastic); latent normalizer registers.

Definitions that are spec (rounding, alignment, table contents, random draw order) are documented in
docs/hw/wm_chip_golden_v2.md. Gradient values do not depend on how the hardware groups weights into
backward passes, provided every pass replays the same backward random stream (counter restored per pass).
"""
from __future__ import annotations

import math
from fractions import Fraction

import torch

from .golden import (BV, A_BITS, S_BITS, QTensor, RNG, GoldenWM, _bitlen, add, concat, mul, requant,
                     rshift_round, shift, srshift, to_fixed, isqrt, Q_Z12, M32)

Tensor = torch.Tensor
G_BITS = 16             # backprop deltas and gradient buffers (block FP, stochastic rounding)
M_BITS = 8              # AdamW first moment
LOG_FRAC = 4            # log8 sqrt(v): 4 fractional bits, 8-bit code (16 octaves below the tensor top)
WM_GROUP = ["act", "gi", "gh", "dec0", "dec1", "upd0", "upd1", "upd2", "rew0", "rew1"]
V_GROUP = ["v0", "v1"]
P8 = [int(math.floor(2 ** (j / 8) * 2 ** 15 + 0.5)) for j in range(8)]          # 2**(j/8), Q15
N16 = [int(math.floor(2 ** (-j / 16) * 2 ** 15 + 0.5)) for j in range(16)]      # 2**(-j/16), Q15
LG64 = [int(math.floor(math.log2(1 + f / 64) * 256 + 0.5)) for f in range(64)]  # log2(1+f/64), Q8


def _q16(x: float) -> BV:
    """A scalar constant as a 16-bit block-FP value (host/config register)."""
    t = QTensor.from_float(torch.tensor([float(x)], dtype=torch.float64))
    return t


def _scale(v: BV, c: QTensor, rng: RNG) -> BV:
    """v * c (c a scalar QTensor), rounded to G_BITS stochastically."""
    return requant(v.m * c.m, v.e + c.e, G_BITS, rng)


def _common(m: Tensor, e: Tensor, bits: int, rng: RNG | None) -> tuple[Tensor, Tensor]:
    """Round a tensor whose elements/rows carry their own exponents to one per-tensor exponent:
    E = max(e + bitlen(|m|)) - (bits-1) (E = max(e) if all zero); each element shifts by E - e (stochastic if
    rng). Returns (mantissas, E as a 0-dim device tensor)."""
    e = (e if torch.is_tensor(e) else torch.zeros_like(m) + int(e)).expand_as(m)
    nz = m != 0
    top = torch.where(nz, e + _bitlen(m), torch.full_like(e, -(1 << 40)))
    E = torch.where(nz.any(), top.amax() - (bits - 1), e.amax())
    k = E - e
    right = srshift(m, k.clamp_min(0), rng) if rng is not None else rshift_round(m, k.clamp_min(0))
    out = torch.where(k >= 0, right, m << (-k).clamp(0, 62))
    lim = (1 << (bits - 1)) - 1
    return out.clamp(-lim, lim), E


E_ZERO = -(1 << 20)      # exponent of an empty gradient buffer


PHASE = {"label": ""}                     # TRAIN phase / time step, read by the test-vector recorder only


def _phase(name: str, t: int | None = None):
    PHASE["label"] = name if t is None else f"{name}[t={t}]"


class GradBuf:
    """Gradient buffer of one tensor: 16-bit mantissas, one exponent per row (bias: one row), or with
    CFG["gbuf_block"] = B > 0 one exponent per B-element block of a row (rows zero-padded to a multiple of B;
    padding lanes take part in rounding and consume random draws). Starts at m = 0, e = E_ZERO; every
    contribution is an aligned add + stochastic round per block, written in place."""

    def __init__(self, shape, dev):
        from .golden import CFG
        rows, cols = shape if len(shape) == 2 else (1, shape[0])
        B = CFG["gbuf_block"] or cols
        self.rows, self.cols, self.B = rows, cols, B
        self.nb = -(-cols // B)
        self.mp = torch.zeros(rows, self.nb * B, dtype=torch.int64, device=dev)       # padded mantissas
        self.eb = torch.full((rows * self.nb, 1), E_ZERO, dtype=torch.int64, device=dev)

    # block views: (rows*nb, B) mantissas, (rows*nb, 1) exponents
    @property
    def bm(self) -> Tensor:
        return self.mp.view(self.rows * self.nb, self.B)

    def to_blocks(self, m: Tensor) -> Tensor:
        if m.shape[1] != self.nb * self.B:
            m = torch.nn.functional.pad(m, (0, self.nb * self.B - m.shape[1]))
        return m.reshape(self.rows * self.nb, self.B)

    def from_blocks(self, m: Tensor, e: Tensor) -> tuple[Tensor, Tensor]:
        """(rows, cols) mantissas and element-wise exponents."""
        mm = m.reshape(self.rows, self.nb * self.B)[:, :self.cols]
        ee = e.reshape(self.rows, self.nb, 1).expand(self.rows, self.nb, self.B).reshape(self.rows, -1)[:, :self.cols]
        return mm, ee

    @property
    def m(self) -> Tensor:
        return self.mp[:, :self.cols]

    @property
    def e(self) -> Tensor:
        return self.from_blocks(self.bm, self.eb)[1]

    def add(self, m: Tensor, e, rng: RNG):
        """Add one step's exact contribution (all elements at exponent e)."""
        r = add(BV(self.bm, self.eb), BV(self.to_blocks(m), self.eb * 0 + e), G_BITS, rng=rng)
        self.bm.copy_(r.m)
        self.eb.copy_(r.e)

    def zero(self):
        self.mp.zero_()
        self.eb.fill_(E_ZERO)


class AdamState:
    def __init__(self, shape, dev):
        shape = shape if len(shape) == 2 else (1, shape[0])
        self.m = QTensor(torch.zeros(shape, dtype=torch.int64, device=dev), torch.zeros((), dtype=torch.int64, device=dev))
        self.c = torch.zeros(shape, dtype=torch.int64, device=dev)       # log8 code: log2(s)*16 = T - c
        self.T = torch.zeros((), dtype=torch.int64, device=dev)
        self.fresh = True


class GoldenTrainer(GoldenWM):
    def __init__(self, P: dict[str, QTensor], obs_mu, obs_sd, dev, gamma=0.99, r_max=2.0, seed=0,
                 lr=3e-4, wd=1e-4, clip_wm=1.0, clip_v=10.0, soft_ln=0.0, nstep=5, v_tmin=16, tau=0.005):
        d = P["gh.w"].m.shape[1]
        P = {k: QTensor(v.m.clone().to(dev), torch.tensor(int(v.e), dtype=torch.int64, device=dev)) for k, v in P.items()}
        super().__init__(P, obs_mu, obs_sd, torch.zeros(d), torch.ones(d), dev, gamma, r_max)
        for k in ("v0", "v1"):                                           # V target copy
            for s in ("w", "b"):
                src = self.P[f"{k}.{s}"]
                self.P[f"vt{k[1]}.{s}"] = QTensor(src.m.clone(), src.e.clone())
        self.use_graph = True
        self._tab = {"P8": torch.tensor(P8, device=dev), "N16": torch.tensor(N16, device=dev),
                     "LG64": torch.tensor(LG64, device=dev)}
        self._graphs, self._gout, self._pool, self._sb = {}, {}, None, None
        self.rng_b = RNG(seed, 3, dev)                                   # backward deltas + gradient buffers
        self.rng_o = RNG(seed, 4, dev)                                   # optimizer
        self.grads = {k: GradBuf(tuple(v.m.shape), dev) for k, v in P.items()}
        self.adam = {k: AdamState(tuple(v.m.shape), dev) for k, v in P.items()}
        self.n_upd = 0
        self.p1 = {"wm": 1 << 32, "v": 1 << 32}                          # beta1**t, beta2**t registers (Q32)
        self.p2 = {"wm": 1 << 32, "v": 1 << 32}
        self.B1_32 = int(math.floor(0.9 * 2 ** 32 + 0.5))
        self.B2_32 = int(math.floor(0.999 * 2 ** 32 + 0.5))
        self.B1_16 = int(math.floor(0.9 * 2 ** 16 + 0.5))
        self.B2_24 = int(math.floor(0.999 * 2 ** 24 + 0.5))
        self.lr, self.wd, self.clip = lr, wd, {"wm": clip_wm, "v": clip_v}
        self.lrwd = _q16(lr * wd)
        self.tau_q16 = int(math.floor(tau * 2 ** 16 + 0.5))
        self.soft_ln, self.nstep, self.v_tmin = soft_ln, nstep, v_tmin
        self.G_k = [int(math.floor(gamma ** k * 2 ** 16 + 0.5)) for k in range(nstep)]
        self.c1g = int(math.floor((1 - gamma) * 2 ** 16 + 0.5))
        self.gn = int(math.floor(gamma ** nstep * 2 ** 16 + 0.5))
        self.K_mu = int(math.floor(0.05 * 2 ** 16 + 0.5))
        self.log = {}

    def _qconst(self, x: float) -> QTensor:
        """Config constant as a 16-bit value on the device (memoized, so graph capture does no host copies)."""
        if not hasattr(self, "_qc"):
            self._qc = {}
        if x not in self._qc:
            self._qc[x] = _q16(x).to(self.dev)
        return self._qc[x]

    # ---------------------------------------------------------------- linear backward
    def _acc_grad(self, name: str, dy: BV, xq: BV):
        """dW += sum_lanes dy (x) x, bias += sum_lanes dy. Lanes are aligned to e_r = max(e_dy + e_x) - 4 by
        pre-shifting each lane's dy by e_dy + e_x - e_r (left <= 4 bits, or right with round half up), then the
        lane sum of outer products is accumulated exactly and added into the row-wise buffer (stochastic)."""
        eb = dy.e + xq.e                                                 # (B, 1)
        er = eb.amax() - 4
        dys = shift(dy.m, eb - er)                                        # (B, out)
        G = (dys.double().t() @ xq.m.double()).to(torch.int64)           # exact: |sum| < 2**53
        self.grads[name + ".w"].add(G, er, self.rng_b)
        erb = dy.e.amax() - 4
        Gb = shift(dy.m, dy.e - erb).sum(0, keepdim=True)
        self.grads[name + ".b"].add(Gb, erb, self.rng_b)

    def lin_b(self, name: str, dy: BV, xq: BV, need_dx: bool = True) -> BV | None:
        self._acc_grad(name, dy, xq)
        if not need_dx:
            return None
        W = self.P[name + ".w"]
        acc = (dy.m.double() @ W.m.double()).to(torch.int64)
        return requant(acc, dy.e + W.e, G_BITS, self.rng_b)

    def _g(self, m: Tensor, e: Tensor) -> BV:
        return requant(m, e, G_BITS, self.rng_b)

    def _gmul(self, a: BV, b: BV) -> BV:
        return self._g(a.m * b.m, a.e + b.e)

    def _gadd(self, a: BV, b: BV, sub=False) -> BV:
        return add(a, b, G_BITS, sub=sub, rng=self.rng_b)

    @staticmethod
    def _mask(dy: BV, y: BV) -> BV:
        return BV(torch.where(y.m > 0, dy.m, torch.zeros_like(dy.m)), dy.e)

    # ---------------------------------------------------------------- block backward
    def gru_b(self, dxn: BV, c: dict) -> BV:
        d = self.d
        dn = self._gmul(dxn, c["one_m_z"])
        dz = self._gmul(dxn, add(c["x"], c["n"], None, sub=True))
        dh = self._gmul(dxn, c["z"])
        dan = self._g(dn.m * c["sn"], dn.e - 14)
        dghn = self._gmul(dan, c["r"])
        dr = self._gmul(dan, c["ghn"])
        daz = self._g(dz.m * c["sz"], dz.e - 16)
        dar = self._g(dr.m * c["sr"], dr.e - 16)
        dgi = concat([dar, daz, dan], G_BITS, self.rng_b)
        dgh = concat([dar, daz, dghn], G_BITS, self.rng_b)
        dh2 = self.lin_b("gh", dgh, c["hq"])
        du = self.lin_b("gi", dgi, c["uq"])
        self.lin_b("act", self._mask(du, c["u"]), c["aq"], need_dx=False)
        return self._gadd(dh, dh2)

    def mlp2_b(self, names, dy: BV, c: dict, need_dx=True) -> BV | None:
        dh = self.lin_b(names[1], dy, c["hq"])
        return self.lin_b(names[0], self._mask(dh, c["h"]), c["xq"], need_dx)

    # ---------------------------------------------------------------- soft layer norm target
    def _ln(self, x: BV) -> BV:
        """LN(x) in Q12: mean and biased variance over the vector, sigma via isqrt, one reciprocal per vector."""
        D = x.m.shape[-1]
        sh = D.bit_length() - 1
        mu = rshift_round(x.m.sum(-1, keepdim=True), sh)
        dm = x.m - mu
        var = rshift_round((dm * dm).sum(-1, keepdim=True), sh)                       # exponent 2e
        eps = torch.floor(1e-5 * torch.exp2(-2 * x.e.double()) + 0.5).to(torch.int64)
        sig = isqrt((var + eps) << 16)                                                 # units 2**e * 2**-8
        rec = ((1 << 40) + sig // 2) // sig.clamp_min(1)
        return BV(rshift_round(dm * rec, 20), torch.full_like(x.e, -12))

    # ---------------------------------------------------------------- one TRAIN step
    def update(self, o: Tensor, a: Tensor, r: Tensor, b0: int):
        """One TRAIN step. o: (n, L+1, Dobs) raw observations (float, host-converted to 16-bit block FP per
        vector); a: (n, L+1, A) actions as Q14 ints; r: (n, L+1) rewards as Q16 ints; blind span [b0, b0+24).
        The forward/backward part is replayed from a CUDA graph per b0 (same integer results as eager)."""
        if self._sb is None:
            self._sb = {"o": o.to(self.dev).double().clone(), "a": a.to(self.dev).clone(), "r": r.to(self.dev).clone()}
        self._sb["o"].copy_(o), self._sb["a"].copy_(a), self._sb["r"].copy_(r)
        new_graph = False
        if self.use_graph and b0 in self._graphs:
            self._graphs[b0].replay()
            go = self._gout[b0]                                         # copy out before anything else replays
            out = {k: (BV(v.m.clone(), v.e.clone()) if isinstance(v, BV) else v.clone()) for k, v in go.items()}
        else:
            out = self._fwdbwd(b0)
            new_graph = self.use_graph
        _phase("clip")
        self._prep("wm", WM_GROUP)
        self._prep("v", V_GROUP)
        if self.use_graph and getattr(self, "_g_opt", None) is not None:
            self._g_opt.replay()
        else:
            self._optimize()
            if self.use_graph:                                          # state no longer fresh: capture it
                g = torch.cuda.CUDAGraph()                              # own private pool (not shared)
                with torch.cuda.graph(g):
                    self._optimize()
                self._g_opt = g
        _phase("zstat")
        self._zstat(out["z"])
        _phase("")
        self.n_upd += 1
        self.log = {k: v for k, v in out.items() if k != "z"}
        if new_graph:                                                   # capture for the next time this b0 comes up
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            g = torch.cuda.CUDAGraph()
            from .golden import STATS
            chk, STATS["check_sat"] = STATS.get("check_sat", True), False   # no host reads while capturing
            with torch.cuda.graph(g, pool=self._pool):
                self._gout[b0] = self._fwdbwd(b0)
            STATS["check_sat"] = chk
            self._graphs[b0] = g
        return self.log

    def _fwdbwd(self, b0: int, B: int = 24) -> dict:
        dev = self.dev
        o, a, r = self._sb["o"], self._sb["a"], self._sb["r"]
        n, L1, Do = o.shape
        L = L1 - 1
        from .golden import from_float
        _phase("in")
        on = [self.norm_obs(from_float(o[:, t], S_BITS)) for t in range(L1)]
        vis = [not (b0 <= t < b0 + B) for t in range(L)]
        wts = [2.5 if (b0 - 1 <= t < b0 + B - 1) else 1.0 for t in range(L)]
        Wsum = sum(wts)
        em = torch.full((n, 1), -14, dtype=torch.int64, device=dev)

        # ---- forward
        x = self.init_state(n)
        p0c: dict = {}
        p_prev = self.predict(x, p0c)                                    # predict(0) feeds e_0
        caches = []
        Z = []
        for t in range(L):
            _phase("fwd", t)
            c = {"vis": vis[t], "x_in": x, "p_in": p_prev}
            if vis[t]:
                c["upd"] = {}
                x = self.assimilate(x, on[t], p_prev, c["upd"])
            c["xp"] = x
            Z.append(x)
            c["gru"] = {}
            x = self.gru(x, BV(a[:, t].to(dev), em), c["gru"])
            c["dec"], c["rew"] = {}, {}
            p_prev = self.predict(x, c["dec"])
            c["p"] = p_prev
            c["rhat"] = self.reward(x, c["rew"])
            caches.append(c)

        # ---- loss gradients (constants as 16-bit config values)
        _phase("loss")
        q = self._qconst
        c_r = q(2.0 / (n * L))
        c_a = q(self.soft_ln * 2.0 / (L * n * self.d)) if self.soft_ln else None
        l_obs = l_rew = l_aux = torch.zeros((), dtype=torch.float64, device=dev)
        # ---- backward through time
        dx_next = None                       # d loss / d x_in of step t+1 (= d x^-_t)
        dp_from_e = None                     # -d e_{t+1}: feeds dec(x^-_t)
        for t in reversed(range(L)):
            _phase("bwd", t)
            c = caches[t]
            c_t = q(2.0 * wts[t] / (Do * Wsum * n))
            diff = add(c["p"], on[t + 1], None, sub=True)
            dp = _scale(BV(diff.m, diff.e), c_t, self.rng_b)
            l_obs = l_obs + wts[t] * (diff.float() ** 2).mean() / Wsum
            if dp_from_e is not None:
                dp = self._gadd(dp, dp_from_e)
            rq = BV(r[:, t:t + 1].to(dev), torch.full((n, 1), -16, dtype=torch.int64, device=dev))
            dr_ = add(c["rhat"], rq, None, sub=True)
            l_rew = l_rew + (dr_.float() ** 2).mean() / L
            drh = _scale(dr_, c_r, self.rng_b)
            dxm = self._gadd(self.mlp2_b(("dec0", "dec1"), dp, c["dec"]), self.mlp2_b(("rew0", "rew1"), drh, c["rew"]))
            if dx_next is not None:
                dxm = self._gadd(dxm, dx_next)
            dxp = self.gru_b(dxm, c["gru"])
            if self.soft_ln:                                            # spec v2: off (no LN datapath)
                lnx = self._ln(c["xp"])
                dl = add(c["xp"], lnx, None, sub=True)
                l_aux = l_aux + self.soft_ln * (dl.float() ** 2).mean() / L
                dxp = self._gadd(dxp, _scale(dl, c_a, self.rng_b))
            if c["vis"]:
                u = c["upd"]
                dh3 = dxp
                dh2 = self.lin_b("upd2", dh3, u["q2"])
                dh1 = self.lin_b("upd1", self._mask(dh2, u["h2"]), u["q1"])
                dh0 = self.lin_b("upd0", self._mask(dh1, u["h1"]), u["q0"])
                d = self.d
                dxin = self._gadd(dxp, BV(dh0.m[:, :d], dh0.e))
                de = BV(dh0.m[:, d + Do:d + 2 * Do], dh0.e)
                dp_from_e = BV(-de.m, de.e)                              # e = o - p
            else:
                dxin, dp_from_e = dxp, None
            dx_next = dxin
        if dp_from_e is not None:                                         # p_{-1} = predict(0)
            self.mlp2_b(("dec0", "dec1"), dp_from_e, p0c, need_dx=False)

        # ---- V head on the window latents (stop-gradient), pairs (t, t+n)
        _phase("V")
        T0, T1, k = self.v_tmin, L - 1 - self.nstep, self.nstep
        zs = [Z[t] for t in range(T0, T1 + 1)]
        z = BV(torch.cat([v.m for v in zs]), torch.cat([v.e for v in zs]))
        z2s = [Z[t + k] for t in range(T0, T1 + 1)]
        z2 = BV(torch.cat([v.m for v in z2s]), torch.cat([v.e for v in z2s]))
        rr = torch.stack([r[:, t:t + k] for t in range(T0, T1 + 1)]).to(dev).reshape(-1, k)    # Q16
        rs = sum(rshift_round(rr[:, j] * self.G_k[j], 16) for j in range(k))
        vt = to_fixed(self.value(z2, prefix="vt"), 16).squeeze(-1).clamp(0, int(self.r_max * 2 ** 16))
        y = rshift_round(rs * self.c1g, 16) + rshift_round(vt * self.gn, 16)                  # Q16
        vc: dict = {}
        v = self.value(z, cache=vc)
        Nv = z.m.shape[0]
        dv_ = add(v, BV(y.view(-1, 1), torch.full((Nv, 1), -16, dtype=torch.int64, device=dev)), None, sub=True)
        l_v = (dv_.float() ** 2).mean()
        self.mlp2_b(("v0", "v1"), _scale(dv_, q(2.0 / Nv), self.rng_b), vc, need_dx=False)
        return {"obs": l_obs, "rew": l_rew, "aux": l_aux, "v": l_v, "V": v.float().mean() / (1 - self.gamma), "z": z}

    # ---------------------------------------------------------------- optimizer
    def _clip_factor(self, names: list[str], C: float) -> Fraction:
        """Exact global norm: per-row sum of squared mantissas (exponent 2e_row), combined at E_c =
        max(2e_row + bitlen) - 47 (round half up), then c = min(1, C / sqrt(sum)) evaluated exactly."""
        S, Ex = [], []
        for nm in names:
            for s in ("w", "b"):
                g = self.grads[f"{nm}.{s}"]
                S.append((g.bm * g.bm).sum(-1))
                Ex.append(2 * g.eb.view(-1))
        S, Ex = torch.cat(S), torch.cat(Ex)
        nzm = S > 0
        if not bool(nzm.any()):
            return Fraction(1)
        Ec = int((Ex + _bitlen(S))[nzm].max()) - 47
        tot = int(shift(S, Ex - Ec).sum())
        if Ec % 2:
            tot, Ec = tot << 1, Ec - 1
        root = Fraction(_pyisqrt(tot << 32))
        norm = root * Fraction(2) ** (Ec // 2 - 16)
        return min(Fraction(1), Fraction(C) / norm) if norm > 0 else Fraction(1)

    def _alpha(self, grp: str) -> QTensor:
        """alpha_t = lr * c * sqrt(1 - beta2^t) / (1 - beta1^t), from the Q32 beta^t registers, rounded to 16 bits."""
        self.p1[grp] = (self.p1[grp] * self.B1_32 + (1 << 31)) >> 32
        self.p2[grp] = (self.p2[grp] * self.B2_32 + (1 << 31)) >> 32
        sq = Fraction(_pyisqrt(((1 << 32) - self.p2[grp]) << 32), 1 << 32)
        a = Fraction(self.lr) * sq / Fraction((1 << 32) - self.p1[grp], 1 << 32)
        return _frac16(a)

    def _prep(self, grp: str, names: list[str]):
        """Host/SFU scalars for this update: exact clip factor c and alpha_t, rounded to 16 bits, written to
        device registers."""
        if not hasattr(self, "_sc"):
            z = lambda: torch.zeros((), dtype=torch.int64, device=self.dev)  # noqa: E731
            self._sc = {g: {"cm": z(), "ce": z(), "am": z(), "ae": z()} for g in ("wm", "v")}
        cq = _frac16(self._clip_factor(names, self.clip[grp]))
        al = self._alpha(grp)
        sc = self._sc[grp]
        sc["cm"].fill_(int(cq.m[0])), sc["ce"].fill_(int(cq.e))
        sc["am"].fill_(int(al.m[0])), sc["ae"].fill_(int(al.e))

    def _apply(self, grp: str, names: list[str]):
        """AdamW on every tensor of the group (tensor ops only; CUDA-graph safe once no state is fresh).
        Tensors are handled as 2-D rows (a bias is one row)."""
        sc, rng = self._sc[grp], self.rng_o
        P8_t, N16_t = self._tab["P8"], self._tab["N16"]
        for nm in names:
            for s in ("w", "b"):
                key = f"{nm}.{s}"
                gb, st, W = self.grads[key], self.adam[key], self.P[key]
                shape = tuple(W.m.shape)
                Wm = W.m.view(1, -1) if len(shape) == 1 else W.m
                # clip the gradient itself (as in software): g = c * g, always applied (c = 1 rounds exactly)
                r_ = requant(gb.bm * sc["cm"], gb.eb + sc["ce"], G_BITS, rng)
                gm, geE = gb.from_blocks(r_.m, r_.e)
                # m = b1 m + (1 - b1) g  (b1 in Q16)  ->  INT8 per tensor
                A_, B_, er = _align_el(st.m.m * self.B1_16, st.m.e - 16, gm * ((1 << 16) - self.B1_16), geE - 16)
                nm_, E = _common(A_ + B_, er, M_BITS, rng)
                st.m.m.copy_(nm_), st.m.e.copy_(E)
                # v = b2 v + (1 - b2) g^2  (b2 in Q24); sqrt(v) kept as log8 = (T - c) / 16
                t2, e2 = gm * gm * ((1 << 24) - self.B2_24), 2 * geE - 24
                if st.fresh:
                    vm, ve = t2, e2
                else:
                    Ls = st.T - st.c
                    A_, B_, ve = _align_el(P8_t[Ls & 7] * self.B2_24, (Ls >> 3) - 15 - 24, t2, e2)
                    vm = A_ + B_
                nzv = vm > 0
                Ls_new = _log16_sqrt(vm.clamp_min(1), ve, rng, self._tab["LG64"])
                T = torch.where(nzv, Ls_new, torch.full_like(Ls_new, -(1 << 40))).amax()
                T = torch.where(nzv.any(), T, torch.zeros_like(T))
                st.T.copy_(T)
                st.c.copy_(torch.where(nzv, (T - Ls_new).clamp(0, 255), torch.full_like(Ls_new, 255)))
                st.fresh = False
                # w = w - alpha * m / s  (- lr*wd*w on the world model); m/s = m * 2**-(Ls>>4) * N16[Ls & 15]
                Ls = st.T - st.c
                d1 = st.m.m * N16_t[Ls & 15] * sc["am"]
                e1 = st.m.e - (Ls >> 4) - 15 + sc["ae"]
                A_, B_, er = _align_el(Wm, Wm * 0 + W.e, d1, e1)
                acc = A_ - B_
                if grp == "wm" and self.wd:
                    lw = self._qconst(self.lr * self.wd)
                    A_, B_, er = _align_el(acc, er, Wm * lw.m, Wm * 0 + (W.e + lw.e))
                    acc = A_ - B_
                nw, E = _common(acc, er, 16, rng)
                W.m.copy_(nw.view(shape)), W.e.copy_(E)
                gb.zero()

    def _optimize(self):
        """AdamW for both groups, V target EMA, refresh of the float64 matmul copies."""
        _phase("opt")
        self._apply("wm", WM_GROUP)
        self._apply("v", V_GROUP)
        self._vtarget()
        self.refresh()

    def _vtarget(self):
        """theta_tgt += tau * (theta - theta_tgt), tau = 328 / 2**16, INT16 per tensor, stochastic."""
        _phase("vtarget")
        for k in ("0", "1"):
            for s in ("w", "b"):
                src, dst = self.P[f"v{k}.{s}"], self.P[f"vt{k}.{s}"]
                A_, B_, er = _align_el(src.m, src.m * 0 + src.e, dst.m, dst.m * 0 + dst.e)
                diff = (A_ - B_) * self.tau_q16                         # exponent er - 16
                A2, B2, er2 = _align_el(dst.m, dst.m * 0 + dst.e, diff, er - 16)
                nt, E = _common(A2 + B2, er2, 16, self.rng_o)
                dst.m.copy_(nt), dst.e.copy_(E)

    def _zstat(self, z: BV):
        """Batch statistics of the V latents in Q12 (mean; unbiased std via isqrt; +1e-3), then registers:
        copy on update 1, lerp 0.05 (Q16) on every 20th."""
        zf = to_fixed(z, Q_Z12).clamp(-(1 << 19), 1 << 19)
        Nz = zf.shape[0]
        mu = torch.div(zf.sum(0) + Nz // 2, Nz, rounding_mode="floor")
        dz = zf - mu
        var = torch.div((dz * dz).sum(0) + (Nz - 1) // 2, Nz - 1, rounding_mode="floor")
        sd = isqrt(var) + 4                                             # + round(1e-3 * 2**12)
        n = self.n_upd + 1
        if n == 1:
            self.z_mu.copy_(mu), self.z_sd.copy_(sd)
        elif n % 20 == 0:
            self.z_mu.add_(rshift_round((mu - self.z_mu) * self.K_mu, 16))
            self.z_sd.copy_((self.z_sd + rshift_round((sd - self.z_sd) * self.K_mu, 16)).clamp_min(1))


# -------------------------------------------------------------------------------------- helpers
def _pyisqrt(v: int) -> int:
    return math.isqrt(int(v))


def _frac16(x: Fraction) -> QTensor:
    """Round an exact rational to a 16-bit mantissa and power-of-two exponent (round half up)."""
    if x == 0:
        return QTensor(torch.zeros(1, dtype=torch.int64), 0)
    e = 0
    ax = abs(x)
    # smallest e with |x| / 2**e <= 32767
    e = math.floor(math.log2(float(ax))) - 14
    while ax / Fraction(2) ** e > 32767:
        e += 1
    while e > -2000 and ax / Fraction(2) ** (e - 1) <= 32767:
        e -= 1
    m = math.floor(x / Fraction(2) ** e + Fraction(1, 2))
    return QTensor(torch.tensor([m], dtype=torch.int64), e)


def _align_el(a: Tensor, ea, b: Tensor, eb):
    """Elementwise exponents: align to e_r = max(min(ea, eb), top - 60) (top = max(e + bitlen)), round half up."""
    ea = (ea if torch.is_tensor(ea) else torch.zeros_like(a) + int(ea)).expand_as(a)
    eb = (eb if torch.is_tensor(eb) else torch.zeros_like(b) + int(eb)).expand_as(b)
    top = torch.maximum(ea + _bitlen(a), eb + _bitlen(b))
    er = torch.maximum(torch.minimum(ea, eb), top - 60)
    return shift(a, ea - er), shift(b, eb - er), er


def _log16_sqrt(vm: Tensor, ve: Tensor, rng: RNG, lg64: Tensor) -> Tensor:
    """log2(sqrt(v)) * 16 for v = vm * 2**ve > 0, stochastic rounding. log2(v) * 256 = (ve + k) * 256 +
    LG64[6 bits below the leading one]; divided by 32 with 5 random bits."""
    k = _bitlen(vm) - 1
    f6 = torch.where(k >= 6, vm >> (k - 6).clamp_min(0), vm << (6 - k).clamp_min(0)) & 63
    Lv = (ve + k) * 256 + lg64[f6]
    r = rng.u32(*vm.shape) >> 27
    return (Lv + r) >> 5
