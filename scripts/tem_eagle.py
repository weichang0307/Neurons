"""TEM (Tolman-Eichenbaum Machine, TEM-t style) on multi-landscape Eagle.

Every episode flies over a NEW random landscape, so terrain can only be predicted on revisits,
from memory of earlier in the same flight. Models:
  tem         g (where) path-integrated from [v, omega]; hub = attention memory over past (g, x);
              correction: observed x re-anchors g by snapping toward a remembered g (loop closure)
  tem_nocorr  same, no correction (pure path integration)
  tem_oracle  g = Fourier features of the TRUE start-relative pose (upper bound for the memory)
  gru         GRU(256) baseline: must store the map in its hidden state
Training randomly blanks windows of observations (clouds) so models must predict blind.
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from neurons.benchmarks.path_integration import PathIntConfig, sample_foraging_batch

dev = "cuda"
AH, P, RAD, NH, DT = 1.6, 5, 0.48, 18, 0.05
X = P * P
_g = torch.linspace(-RAD, RAD, P)
_gf, _gr = torch.meshgrid(_g.flip(0), _g, indexing="ij")
OFF = torch.stack([_gf.reshape(-1), _gr.reshape(-1)], -1).to(dev)  # (25, 2) [fwd, right]
PI_CFG = PathIntConfig(arena_half=AH, dt=DT, v_min=0.35, v_max=1.05, omega_std=1.6, omega_max=2.6)
OUT = Path("outputs/tem_eagle")
OPT = dict(ripple=1.0, north=False, land="smooth", ncell=100, fixhead=False)   # benchmark options, set by configure()


def _offsets(P_):
    g = torch.linspace(-RAD, RAD, P_)
    gf, gr = torch.meshgrid(g.flip(0), g, indexing="ij")
    return torch.stack([gf.reshape(-1), gr.reshape(-1)], -1).to(dev)


def configure(ripple=1.0, arena=1.6, north=False, land="smooth", ncell=100, patch=5, fixhead=False):
    """ripple=0 removes the global sine pattern (never-seen terrain becomes unpredictable);
    arena = flight/landscape half-width (smaller = more revisits); north=True renders north-up patches."""
    global AH, PI_CFG, P, X, OFF
    AH = arena
    P, X, OFF = patch, patch * patch, _offsets(patch)
    PI_CFG = PathIntConfig(arena_half=AH, dt=DT, v_min=0.35, v_max=1.05, omega_std=1.6, omega_max=2.6)
    OPT.update(ripple=ripple, north=north or fixhead, land=land, ncell=ncell, fixhead=fixhead)


# ---------------------------------------------------------------- landscapes (one per episode)
def _raw(land, pts):
    """pts (..., B, N, 2) -> raw elevation (..., B, N); same formula as eagle_landscape.py.
    Mosaic landscapes ('v' in land): value of the nearest Voronoi cell centre (discontinuous)."""
    if "v" in land:
        d2 = (pts.unsqueeze(-2) - land["c"][:, None]).pow(2).sum(-1)     # (..., B, N, NC)
        idx = d2.argmin(-1, keepdim=True)
        B, NC = land["v"].shape
        v = land["v"].view((1,) * (idx.dim() - 3) + (B, 1, NC)).expand(*idx.shape[:-1], NC)
        return v.gather(-1, idx).squeeze(-1)
    diff = pts.unsqueeze(-2) - land["c"][:, None]                      # (..., B, N, NH, 2)
    d2 = (diff * diff).sum(-1)
    gauss = (land["a"][:, None] * torch.exp(-0.5 * d2 / land["s"][:, None] ** 2)).sum(-1)
    x, y = pts[..., 0], pts[..., 1]
    p1, p2 = land["ph"][:, 0:1], land["ph"][:, 1:2]
    rip = 0.28 * torch.sin(2.6 * x + p1) * torch.cos(2.6 * y + p2) + 0.16 * torch.cos(3.7 * (x - y) + p1)
    return gauss + OPT["ripple"] * rip


def sample_lands(B, gen):
    L = AH * 1.15
    r = lambda *s: torch.rand(*s, generator=gen, device=dev)
    if OPT["land"] == "mosaic":
        NC = OPT["ncell"]
        land = dict(c=(r(B, NC, 2) * 2 - 1) * L, v=torch.randn(B, NC, generator=gen, device=dev),
                    mu=torch.zeros(B, device=dev), sd=torch.ones(B, device=dev))
        return _rasterize(land)
    land = dict(c=(r(B, NH, 2) * 2 - 1) * L,
                a=torch.where(r(B, NH) > 0.45, 1.0, -1.0) * (0.55 + 0.65 * r(B, NH)),
                s=0.28 + 0.26 * r(B, NH), ph=r(B, 2) * 2 * math.pi)
    xs = torch.linspace(-AH, AH, 32, device=dev)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], -1).expand(B, -1, -1)
    raw = _raw(land, pts)
    land["mu"], land["sd"] = raw.mean(1), raw.std(1) + 1e-6
    return _rasterize(land)


RES = 256


def _rasterize(land, chunk=8):
    """Precompute each landscape on a RES x RES grid covering +-LR (normalized heights) for fast patch sampling."""
    LR = AH * 1.15 + 0.75
    g = torch.linspace(-LR, LR, RES, device=dev)
    gy, gx = torch.meshgrid(g, g, indexing="ij")                       # row = y, col = x
    pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)
    B = land["mu"].shape[0]
    imgs = []
    for i in range(0, B, chunk):
        sub = {k: v[i:i + chunk] for k, v in land.items()}
        h = _raw(sub, pts.expand(sub["mu"].shape[0], -1, -1))
        imgs.append(((h - sub["mu"][:, None]) / sub["sd"][:, None]).view(-1, 1, RES, RES))
    land["img"], land["LR"] = torch.cat(imgs), LR
    return land


def render(land, poses):
    """poses (T, B, 3) -> egocentric patches (T, B, 25)."""
    px, py, th = poses[..., 0:1], poses[..., 1:2], poses[..., 2:3]
    if OPT["north"]:
        th = torch.full_like(th, math.pi / 2)                    # patch always faces north
    c, s = torch.cos(th), torch.sin(th)
    f, r = OFF[:, 0], OFF[:, 1]
    pts = torch.stack([px + f * c + r * s, py + f * s - r * c], -1)      # (T, B, N, 2)
    if "img" not in land:
        return (_raw(land, pts) - land["mu"][:, None]) / land["sd"][:, None]
    Tn, B, N = pts.shape[0], pts.shape[1], pts.shape[2]
    grid = (pts / land["LR"]).permute(1, 0, 2, 3).reshape(B, Tn * N, 1, 2)
    mode = "nearest" if "v" in land else "bilinear"
    out = F.grid_sample(land["img"], grid, mode=mode, padding_mode="border", align_corners=True)
    return out.view(B, Tn, N).permute(1, 0, 2)


def actions(poses, vw):
    """Action fed to the model. Default: egocentric [v, omega]. fixhead: world-frame velocity [vx, vy]
    (exact displacement / dt), i.e. the eagle never turns its view and only translates."""
    if OPT["fixhead"]:
        return (poses[1:, :, :2] - poses[:-1, :, :2]) / DT
    return vw


def rel_pose(poses):
    """Start-relative pose (T, B, 4): [dx, dy, sin dth, cos dth] in the start heading frame."""
    p0 = poses[0:1]
    d = poses[..., :2] - p0[..., :2]
    if OPT["fixhead"]:
        z = torch.zeros_like(d[..., 0])
        return torch.stack([d[..., 0], d[..., 1], z, z + 1.0], -1)
    c, s = torch.cos(p0[..., 2]), torch.sin(p0[..., 2])
    dx, dy = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
    dth = poses[..., 2] - p0[..., 2]
    return torch.stack([dx, dy, torch.sin(dth), torch.cos(dth)], -1)


# ---------------------------------------------------------------- models
def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


def rms(g):
    return g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + 1e-6)


class TEM(nn.Module):
    def __init__(self, dg=64, H=4, dk=16, dv=8, corr=True, oracle=False, nfreq=32):
        super().__init__()
        self.corr, self.oracle, self.H, self.dk, self.dv = corr, oracle, H, dk, dv
        if oracle:
            self.register_buffer("Wf", torch.randn(nfreq, 2) * 4.0)  # spatial frequencies ~ patch scale
            dg = 2 * nfreq + 2
        self.dg = dg
        self.g0 = nn.Parameter(torch.randn(dg) * 0.5)
        self.trans = mlp(dg + 2, 128, dg)                      # Act -> where (path integration)
        self.q, self.k = nn.Linear(dg, H * dk), nn.Linear(dg, H * dk)
        self.vg = nn.Linear(dg, H * dv)
        self.null_k = nn.Parameter(torch.zeros(H, dk))         # "nothing remembered here" slot
        self.dec = mlp(H * (X + dv + 1) + dg, 256, X)           # hub -> what
        dc = 32
        self.cqx, self.ckx = nn.Linear(X, dc), nn.Linear(X, dc)  # where-correction (hub -> where)
        self.cqg, self.ckg = nn.Linear(dg, dc), nn.Linear(dg, dc)
        self.c_null = nn.Parameter(torch.tensor(2.0))

    def g_oracle(self, rp):
        ph = rp[..., :2] @ self.Wf.T
        return torch.cat([torch.sin(ph), torch.cos(ph), rp[..., 2:]], -1)

    def forward(self, xs, acts, mask, rp=None):
        """xs (T+1,B,X) obs; acts (T,B,2); mask (T+1,B) bool visible. Returns preds of x_1..x_T, g (T+1,B,dg), info."""
        T, B = acts.shape[0], acts.shape[1]
        H, dk, dv = self.H, self.dk, self.dv
        g = self.g_oracle(rp[0]) if self.oracle else rms(self.g0).expand(B, -1)
        K, VG, VX, CK, G, VAL = [], [], [], [], [], []
        preds, gs, nullw, cw = [], [g], [], []
        for t in range(T):
            m = mask[t]
            # write (g_t, x_t) into the hub memory (only if observed)
            K.append(self.k(g).view(B, H, dk)); VG.append(self.vg(g).view(B, H, dv)); VX.append(xs[t])
            CK.append(self.ckx(xs[t]) + self.ckg(g)); G.append(g); VAL.append(m)
            Km, VGm, VXm, val = torch.stack(K, 1), torch.stack(VG, 1), torch.stack(VX, 1), torch.stack(VAL, 1)
            # where: path integrate
            if self.oracle:
                gp = self.g_oracle(rp[t + 1])
            else:
                gp = rms(g + self.trans(torch.cat([g, acts[t]], -1)))
            # what: predict x_{t+1} by attending memory with the predicted location
            q = self.q(gp).view(B, H, dk)
            sc = torch.einsum("bhd,bshd->bhs", q, Km) / math.sqrt(dk)
            sc = sc.masked_fill(~val[:, None, :], -1e9)
            sn = (q * self.null_k).sum(-1, keepdim=True) / math.sqrt(dk)
            a = torch.softmax(torch.cat([sc, sn], -1), -1)
            ax, an = a[..., :-1], a[..., -1:]
            rx = torch.einsum("bhs,bsx->bhx", ax, VXm)
            rg = torch.einsum("bhs,bshd->bhd", ax, VGm)
            preds.append(self.dec(torch.cat([torch.cat([rx, rg, an], -1).flatten(1), gp], -1)))
            nullw.append(an.mean((1, 2)))
            # correction: observed x_{t+1} re-anchors g toward a remembered location
            if self.corr and not self.oracle:
                xo = xs[t + 1]
                cq = self.cqx(xo) + self.cqg(gp)
                csc = torch.einsum("bd,bsd->bs", cq, torch.stack(CK, 1)) / math.sqrt(32)
                csc = csc.masked_fill(~val, -1e9)
                ca = torch.softmax(torch.cat([csc, self.c_null.expand(B, 1)], -1), -1)
                gc = torch.einsum("bs,bsd->bd", ca[:, :-1], torch.stack(G, 1)) + ca[:, -1:] * gp
                obs = mask[t + 1].unsqueeze(-1)
                g = torch.where(obs, gc, gp)
                cw.append((1 - ca[:, -1]) * mask[t + 1])
            else:
                g = gp
            gs.append(g)
        info = dict(null=torch.stack(nullw), corr=torch.stack(cw) if cw else None)
        return torch.stack(preds), torch.stack(gs), info


def rms_safe(g):
    return g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + 1e-2)


class TEMHop(nn.Module):
    """TEM with a Hopfield fast-weight memory M on the joint pattern [g ; p].
    predict: g~ = where(g, a);  p' = recall(M | g~);  x~ = what_dec(p', g~)
    infer:   p = what_enc(p', x, g~);  g' = recall(M | p);  g = g~ + k (g' - g~), k = confidence
    store:   M <- lam M + eta (k - M k) k^T / |k|^2   (delta rule, k = [g ; p]); no p_{t-1} input.
    Gradients flow through every write (full backprop through M)."""

    def __init__(self, dg=64, dp=64, n_it=2, oracle=False, nfreq=32):
        super().__init__()
        self.oracle = oracle
        if oracle:
            self.register_buffer("Wf", torch.randn(nfreq, 2) * 4.0)
            dg = 2 * nfreq + 2
        self.dg, self.dp, self.n_it = dg, dp, n_it
        self.g0 = nn.Parameter(torch.randn(dg) * 0.5)
        self.trans = mlp(dg + 2, 128, dg)                 # where (free MLP)
        self.enc = mlp(dp + X + dg, max(128, dp), dp)     # what: infer p (hidden >= dp)
        self.dec = mlp(dp + dg, 256, X)                   # what: predict x
        self.conf = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
        nn.init.constant_(self.conf[2].bias, -2.0)        # start trusting path integration
        self.eta_l = nn.Parameter(torch.tensor(0.0))      # write rate (sigmoid)
        self.lam_l = nn.Parameter(torch.tensor(5.0))      # memory retention (sigmoid ~0.993)

    def g_oracle(self, rp):
        ph = rp[..., :2] @ self.Wf.T
        return torch.cat([torch.sin(ph), torch.cos(ph), rp[..., 2:]], -1)

    def recall(self, M, gq=None, pq=None):
        """Hopfield completion with the known half clamped."""
        B = M.shape[0]
        g = gq if gq is not None else M.new_zeros(B, self.dg)
        p = pq if pq is not None else M.new_zeros(B, self.dp)
        for _ in range(self.n_it):
            r = torch.einsum("bij,bj->bi", M, torch.cat([g, p], -1))
            if gq is None: g = r[:, :self.dg]
            if pq is None: p = torch.tanh(r[:, self.dg:])
        return g, p

    def write(self, M, g, p, m):
        k = torch.cat([g, p], -1)
        e = k - torch.einsum("bij,bj->bi", M, k)
        eta = torch.sigmoid(self.eta_l) / (k.pow(2).sum(-1) + 1e-3)
        Mn = torch.sigmoid(self.lam_l) * M + eta[:, None, None] * e[:, :, None] * k[:, None, :]
        return torch.where(m[:, None, None], Mn, M)

    def forward(self, xs, acts, mask, rp=None):
        T, B = acts.shape[0], acts.shape[1]
        D = self.dg + self.dp
        M = xs.new_zeros(B, D, D)
        g = self.g_oracle(rp[0]) if self.oracle else rms(self.g0).expand(B, -1)
        p = torch.tanh(self.enc(torch.cat([xs.new_zeros(B, self.dp), xs[0], g], -1)))
        M = self.write(M, g, p, mask[0])
        g_init, P_, G_, C_ = g, [], [], []
        stepf = self._step_c if self._step_c is not None else self.step
        rpx = rp if self.oracle else xs.new_zeros(T + 1, B, 4)
        K, t = self._chunk, 0
        if self._chunk_c is not None:
            while t + K <= T:
                pr_, g_, c_, g, M = self._chunk_c(g, M, xs[t + 1:t + 1 + K], acts[t:t + K], mask[t + 1:t + 1 + K], rpx[t + 1:t + 1 + K])
                P_.append(pr_); G_.append(g_); C_.append(c_); t += K
        while t < T:
            pred, g, M, c = stepf(g, M, xs[t + 1], acts[t], mask[t + 1], rpx[t + 1])
            P_.append(pred[None]); G_.append(g[None]); C_.append(c[None]); t += 1
        return torch.cat(P_), torch.cat([g_init[None]] + G_), dict(corr=None if self.oracle else torch.cat(C_))

    _step_c = None
    _chunk_c = None
    _chunk = 1

    def compile_step(self, mode=None, chunk=1):
        """torch.compile the per-step function (reused for all T steps); chunk>1 compiles `chunk` unrolled steps as one graph."""
        self._step_c = torch.compile(self.step, mode=mode, dynamic=False)
        if chunk > 1:
            self._chunk = chunk
            self._chunk_c = torch.compile(self.multi_step, mode=mode, dynamic=False)

    def multi_step(self, g, M, xs1, acts, obs, rps):
        P_, G_, C_ = [], [], []
        for k in range(xs1.shape[0]):
            pred, g, M, c = self.step(g, M, xs1[k], acts[k], obs[k], rps[k])
            P_.append(pred); G_.append(g); C_.append(c)
        return torch.stack(P_), torch.stack(G_), torch.stack(C_), g, M

    def step(self, g, M, x1, a, obs, rp1):
        """One time step: predict x1 from memory at the path-integrated location, then infer, correct, write."""
        gp = self.g_oracle(rp1) if self.oracle else rms(g + self.trans(torch.cat([g, a], -1)))
        _, pr = self.recall(M, gq=gp)
        pred = self.dec(torch.cat([pr, gp], -1))
        pi = torch.tanh(self.enc(torch.cat([pr, x1, gp], -1)))
        p = torch.where(obs[:, None], pi, pr)
        if not self.oracle:
            gr, _ = self.recall(M, pq=pi)
            feats = torch.stack([gr.pow(2).mean(-1).sqrt(), F.cosine_similarity(gr, gp, dim=-1)], -1)
            c = torch.sigmoid(self.conf(feats))
            gc = rms(gp + c * (rms_safe(gr) - gp))
            g = torch.where(obs[:, None], gc, gp)
            c = c[:, 0] * obs
        else:
            g, c = gp, gp.new_zeros(gp.shape[0])
        M = self.write(M, g, p, obs)
        return pred, g, M, c


class MapMem(nn.Module):
    """Feature-map memory (fixed-heading mode).
    where:  exact path integration pos_t = sum(v dt) from the start (start-relative frame).
    keys:   a 2-D sheet of place cells (R x R, spacing ~2.75 cm); a location activates its 4 nearest cells (bilinear),
            so the associative write M += V phi^T has no crosstalk: each place cell accumulates what was seen there.
    what:   conv encoder 25x25 -> 13x13 x C feature map; every feature cell has a known ground offset.
    predict: read the map (features + count) at the 13x13 locations of the next view -> conv decoder -> 25x25."""

    def __init__(self, C=16, R=160, extent=2.2, ckpt=10):
        super().__init__()
        assert OPT["fixhead"] and P == 25, "MapMem needs --fixhead 1 --patch 25"
        self.C, self.R, self.E, self.ckpt = C, R, extent, ckpt
        self.enc = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, stride=2, padding=1),
                                 nn.ReLU(), nn.Conv2d(32, C, 1))                                  # 25 -> 13
        self.dec = nn.Sequential(nn.Conv2d(C + 1, 32, 3, padding=1), nn.ReLU(),
                                 nn.ConvTranspose2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),   # 13 -> 25
                                 nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 1, 3, padding=1))
        self.tau = nn.Parameter(torch.tensor(-1.0))          # evidence prior (softplus) for normalising reads
        i = torch.arange(13)
        f = (12 - 2 * i).float() * (2 * RAD / 24)             # north offset of feature row i
        r = (2 * i - 12).float() * (2 * RAD / 24)             # east offset of feature column j
        ff, rr = torch.meshgrid(f, r, indexing="ij")
        self.register_buffer("off", torch.stack([rr.reshape(-1), ff.reshape(-1)], -1))   # (169, 2) world dx, dy
        self.aux = None

    def cells(self, pos):
        """pos (B, 2) -> continuous place-cell coords of the 169 feature locations (B, 169, 2) in [0, R-1]."""
        loc = (pos[:, None, :] + self.off).clamp(-self.E, self.E)
        return (loc + self.E) / (2 * self.E) * (self.R - 1)

    def write(self, Mv, Mc, pos, V, m):
        """Bilinear splat of features V (B,169,C) and counts into the place-cell sheet; m (B,) visible mask."""
        B, R = V.shape[0], self.R
        c = self.cells(pos)
        x0, y0 = c[..., 0].floor(), c[..., 1].floor()
        fx, fy = c[..., 0] - x0, c[..., 1] - y0
        idx, w = [], []
        for dx, dy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            xi = (x0 + dx).clamp(0, R - 1).long(); yi = (y0 + dy).clamp(0, R - 1).long()
            idx.append(yi * R + xi); w.append(ww)
        idx = torch.cat(idx, 1)                                # (B, 676)
        w = torch.cat(w, 1) * m[:, None].float()               # (B, 676)
        Vr = V.repeat(1, 4, 1) * w[..., None]                  # (B, 676, C)
        Mv = Mv.scatter_add(2, idx[:, None, :].expand(-1, self.C, -1), Vr.transpose(1, 2))
        Mc = Mc.scatter_add(2, idx[:, None, :], w[:, None, :])
        return Mv, Mc

    def read(self, Mv, Mc, pos):
        """Bilinear read at the 169 locations of a view -> normalised features (B,169,C), log-count (B,169,1)."""
        B, R = Mv.shape[0], self.R
        c = self.cells(pos) / (R - 1) * 2 - 1                  # grid_sample coords in [-1, 1]
        grid = c[:, :, None, :]                                # (B, 169, 1, 2) x then y
        Fv = F.grid_sample(Mv.view(B, self.C, R, R), grid, align_corners=True)[..., 0].transpose(1, 2)
        D = F.grid_sample(Mc.view(B, 1, R, R), grid, align_corners=True)[..., 0].transpose(1, 2)
        return Fv / (D + F.softplus(self.tau) + 1e-4), torch.log1p(D)

    def feats(self, x):
        return self.enc(x.view(-1, 1, 25, 25)).flatten(2).transpose(1, 2)

    def compile_step(self, mode=None, chunk=None):
        self.chunk = torch.compile(self.chunk, mode=mode, dynamic=False)

    def decode(self, F_, D):
        z = torch.cat([F_, D], -1).transpose(1, 2).reshape(-1, self.C + 1, 13, 13)
        return self.dec(z).flatten(1)

    def chunk(self, Mv, Mc, pos, xs1, acts, obs):
        P_ = []
        for k in range(acts.shape[0]):
            pos = pos + acts[k] * DT                           # where: exact path integration
            P_.append(self.decode(*self.read(Mv, Mc, pos)))    # predict next view from the map
            Mv, Mc = self.write(Mv, Mc, pos, self.feats(xs1[k]), obs[k])   # store the new view (if visible)
        return torch.stack(P_), pos, Mv, Mc

    def forward(self, xs, acts, mask, rp=None):
        T, B = acts.shape[0], acts.shape[1]
        pos = xs.new_zeros(B, 2)
        Mv = xs.new_zeros(B, self.C, self.R * self.R); Mc = xs.new_zeros(B, 1, self.R * self.R)
        Mv, Mc = self.write(Mv, Mc, pos, self.feats(xs[0]), mask[0])
        self.aux = self.decode(*self.read(Mv, Mc, pos))       # Dreamer-style: rebuild the current view
        self.aux_tgt = xs[0]
        P_, G_ = [], [pos[None]]
        for t in range(0, T, self.ckpt):
            sl = slice(t, min(T, t + self.ckpt))
            args = (Mv, Mc, pos, xs[sl.start + 1:sl.stop + 1], acts[sl], mask[sl.start + 1:sl.stop + 1])
            if self.training and torch.is_grad_enabled():
                pr, pos, Mv, Mc = torch.utils.checkpoint.checkpoint(self.chunk, *args, use_reentrant=False)
            else:
                pr, pos, Mv, Mc = self.chunk(*args)
            P_.append(pr); G_.append(pos[None].expand(pr.shape[0], -1, -1))
        return torch.cat(P_), torch.cat(G_, 0), {}


class GRUModel(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.inp = nn.Linear(X + 1 + 2, h)
        self.gru = nn.GRU(h, h)
        self.dec = mlp(h, 256, X)

    def forward(self, xs, acts, mask, rp=None):
        T = acts.shape[0]
        m = mask[:T].float().unsqueeze(-1)
        u = torch.relu(self.inp(torch.cat([xs[:T] * m, m, acts], -1)))
        hs, _ = self.gru(u)
        return self.dec(hs), hs, {}


def make(v, dp=64):
    return dict(tem=lambda: TEM(), tem_nocorr=lambda: TEM(corr=False), tem_oracle=lambda: TEM(oracle=True),
                gru=lambda: GRUModel(), hop=lambda: TEMHop(dp=dp), hop_oracle=lambda: TEMHop(oracle=True, dp=dp), map=lambda: MapMem())[v]()


# ---------------------------------------------------------------- data
def blind_mask(T1, B, gen, max_win=2, lmin=5, lmax=40):
    mask = torch.ones(T1, B, dtype=torch.bool, device=dev)
    for _ in range(max_win):
        on = torch.rand(B, generator=gen, device=dev) < 0.7
        L = torch.randint(lmin, lmax + 1, (B,), generator=gen, device=dev)
        st = torch.randint(10, T1 - 5, (B,), generator=gen, device=dev)
        t = torch.arange(T1, device=dev)[:, None]
        mask &= ~(on & (t >= st) & (t < st + L))
    mask[0] = True
    return mask


def make_test(n=256, T=400, seed=999, c0=300):
    gc = torch.Generator().manual_seed(seed)
    poses, vw = sample_foraging_batch(n, T, cfg=PI_CFG, generator=gc)
    gg = torch.Generator(device=dev).manual_seed(seed)
    land = sample_lands(n, gg)
    poses, vw = poses.to(dev), vw.to(dev)
    xs = render(land, poses)
    mask = torch.ones(T + 1, n, dtype=torch.bool, device=dev)
    mask[c0:c0 + 40] = False                                    # fixed 40-step cloud
    return dict(poses=poses, vw=actions(poses, vw), xs=xs, mask=mask, rp=rel_pose(poses), c0=c0)


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, te, bs=64):
    P_, G_ = [], []
    for i in range(0, te["xs"].shape[1], bs):
        s = slice(i, i + bs)
        p, g, _ = model(te["xs"][:, s], te["vw"][:, s], te["mask"][:, s], te["rp"][:, s])
        P_.append(p); G_.append(g)
    pred, gs = torch.cat(P_, 1), torch.cat(G_, 1)
    tgt = te["xs"][1:]
    err = (pred - tgt).pow(2).mean(-1)                           # (T, N) for x_1..x_T
    pos = te["poses"][..., :2]
    T = err.shape[0]
    # revisit status of target step t+1: min distance to positions observed >= 20 steps earlier
    dmin = torch.full((T, pos.shape[1]), 9.0, device=dev)
    c0 = te.get("c0", 300)
    for t in range(1, T + 1):
        hi = min(t - 20, c0) if t < c0 else c0                 # memory written up to t-20 (or cloud start)
        if hi <= 0:
            continue
        d = (pos[:hi] - pos[t]).norm(dim=-1).min(0).values
        dmin[t - 1] = d
    rev, nov = dmin < 0.12, dmin > 0.6
    vis = torch.zeros(T, dtype=torch.bool, device=dev); vis[:c0 - 1] = True     # targets x_1..x_299 (observed context)
    bl = torch.zeros(T, dtype=torch.bool, device=dev); bl[c0 - 1:c0 + 39] = True    # targets x_300..x_339 (in cloud)
    f = lambda sel: float(err[sel].mean()) if sel.any() else float("nan")
    V, Bm = vis[:, None].expand_as(err), bl[:, None].expand_as(err)
    late = torch.zeros_like(V); late[c0 // 2:c0 - 1] = True
    res = dict(vis_all=f(V), vis_rev=f(V & rev & late), vis_nov=f(V & nov & late),
               blind_all=f(Bm), blind_rev=f(Bm & rev), blind_nov=f(Bm & nov),
               frac_rev_blind=float((Bm & rev).sum() / Bm.sum()),
               blind_curve=[float(err[c0 - 1 + k].mean()) for k in range(40)])
    # persistence baselines
    pers_vis = (te["xs"][1:c0] - te["xs"][:c0 - 1]).pow(2).mean(-1)
    pers_bl = (te["xs"][c0:c0 + 40] - te["xs"][c0 - 1:c0]).pow(2).mean(-1)
    res["persist_vis"], res["persist_blind"] = float(pers_vis.mean()), float(pers_bl.mean())
    # localization probe: ridge from latent to start-relative (dx, dy) at observed steps 50..299
    Z = gs[50:c0].reshape(-1, gs.shape[-1]).float()
    Y = te["rp"][50:c0, :, :2].reshape(-1, 2)
    n = Z.shape[0] // 2
    Zc = torch.cat([Z, torch.ones(Z.shape[0], 1, device=dev)], 1)
    A = Zc[:n]
    W = torch.linalg.solve(A.T @ A + 1e-2 * torch.eye(A.shape[1], device=dev), A.T @ Y[:n])
    Yh = Zc[n:] @ W
    r2 = 1 - (Yh - Y[n:]).pow(2).sum(0) / (Y[n:] - Y[n:].mean(0)).pow(2).sum(0)
    res["probe_r2_xy"] = float(r2.mean())
    res["probe_err_m"] = float((Yh - Y[n:]).norm(dim=-1).mean())
    return res


# ---------------------------------------------------------------- train
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="tem")
    ap.add_argument("--updates", type=int, default=15000)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--T", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--ripple", type=float, default=1.0)
    ap.add_argument("--arena", type=float, default=1.6)
    ap.add_argument("--north", type=int, default=0)
    ap.add_argument("--land", default="smooth", choices=["smooth", "mosaic"])
    ap.add_argument("--ncell", type=int, default=100)
    ap.add_argument("--patch", type=int, default=5)
    ap.add_argument("--compile", default="none", help="none | default | max-autotune-no-cudagraphs | reduce-overhead")
    ap.add_argument("--chunk", type=int, default=1, help="steps unrolled per compiled graph")
    ap.add_argument("--fixhead", type=int, default=0, help="1 = fixed heading: north-up patches, [vx, vy] actions")
    ap.add_argument("--dp", type=int, default=64, help="TEM-Hop 'what' code size p")
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    configure(a.ripple, a.arena, bool(a.north), a.land, a.ncell, a.patch, bool(a.fixhead))
    tag = a.tag or a.variant
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    gc = torch.Generator().manual_seed(a.seed)
    gg = torch.Generator(device=dev).manual_seed(a.seed + 1)
    print("building trajectory pool...", flush=True)
    pool_p, pool_v = sample_foraging_batch(8192, a.T, cfg=PI_CFG, generator=gc)
    pool_p, pool_v = pool_p.to(dev), pool_v.to(dev)
    tests = dict(long=make_test(n=256, T=2 * a.T, c0=2 * a.T - 100), short=make_test(n=256, T=a.T, c0=a.T - 60))
    model = make(a.variant, a.dp).to(dev)
    if a.compile != "none" and hasattr(model, "compile_step"):
        model.compile_step(None if a.compile == "default" else a.compile, chunk=a.chunk)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.updates, eta_min=1e-4)
    log = dict(variant=a.variant, args=vars(a), params=sum(p.numel() for p in model.parameters()), evals=[])
    t0 = time.time()
    for u in range(1, a.updates + 1):
        idx = torch.randint(0, pool_p.shape[1], (a.B,), device=dev)
        poses = pool_p[:, idx]
        vw = actions(poses, pool_v[:, idx])
        land = sample_lands(a.B, gg)
        xs = render(land, poses)
        mask = blind_mask(a.T + 1, a.B, gg)
        pred, _, _ = model(xs, vw, mask, rel_pose(poses))
        w = 1.0 + 1.0 * (~mask[1:]).float()
        loss = ((pred - xs[1:]).pow(2).mean(-1) * w).mean()
        if getattr(model, "aux", None) is not None:
            loss = loss + 0.5 * (model.aux - model.aux_tgt).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if u % a.eval_every == 0 or u == a.updates:
            model.eval()
            r = {k: evaluate(model, te) for k, te in tests.items()}
            model.train()
            r.update(u=u, loss=float(loss), time=time.time() - t0)
            log["evals"].append(r)
            msg = " || ".join(f"{k}: vis {q['vis_all']:.4f} rev {q['vis_rev']:.4f} nov {q['vis_nov']:.4f} | blind rev {q['blind_rev']:.3f} "
                              f"nov {q['blind_nov']:.3f} (persist {q['persist_blind']:.3f}) probe {q['probe_err_m']:.2f}m"
                              for k, q in ((k, r[k]) for k in tests))
            print(f"u {u} loss {loss:.4f} | {msg} ({r['time']/60:.1f} min)", flush=True)
            json.dump(log, open(OUT / f"{tag}.json", "w"))
            torch.save(model.state_dict(), OUT / f"{tag}.pt")


if __name__ == "__main__":
    main()
