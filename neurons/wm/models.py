"""Unified world models for the wide benchmark.

All models expose one interface used by the shared protocol:

    pred, feats, aux = model.forward_sequence(obs, vis, act, dt, return_feats)
        obs  (B, T, K, D)  observations (values where vis == 0 are ignored)
        vis  (B, T, K)     1 = observed this step, 0 = not observed (occluded / dropped / blind)
        act  (B, T, A)     actions applied after step t (A may be 0)
        dt   float         time step (models may ignore it)
      -> pred  (B, T, K, D) prediction of obs[:, t + 1] made after seeing obs[:, : t + 1]
         feats (B, T, F)    filtered latent after assimilating obs[:, t] (for probing)
         aux   scalar       model-specific auxiliary loss (KL, local PC losses, ...)

Model zoo (every recurrent model except FlatGRU shares the same hierarchical slot wrapper,
so the comparison isolates the dynamics cell / learning rule):

    HierSlotWM(cell=...)   L0: K weight-shared object slots + pairwise interaction graph
                           L1: global medium-timescale layer, L2: conserved global layer (dg2/dt = 0)
        cell = "gru"     discrete GRU (ignores dt)
        cell = "rssm"    DreamerV3-style deterministic GRU + categorical stochastic latent (KL)
        cell = "ode"     stabilized continuous-time neural ODE (RK2 midpoint, leak, LayerNorm)
        cell = "ctgru"   continuous-time gated GRU (exponential gates, LayerNorm), end-to-end
        cell = "ctgru", mode = "local"   Repo-PCN style: L1/L2 trained ONLY by local predictive-coding
                         losses (L1 predicts Δx0, L2 predicts L1), state_top_down with detached
                         upper states, soft per-layer state-LayerNorm loss instead of hard LN.
    FlatGRU      a plain single-vector GRU world model (no slots, no global layers)
    TransformerWM  causal transformer over masked observation tokens with continuous-time embeddings
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def mlp(i: int, h: int, o: int, depth: int = 2, out_gain: float | None = None) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = i
    for _ in range(depth):
        layers += [nn.Linear(d, h), nn.SiLU()]
        d = h
    last = nn.Linear(d, o)
    if out_gain is not None:
        with torch.no_grad():
            nn.init.xavier_uniform_(last.weight, gain=out_gain)
            last.bias.zero_()
    layers.append(last)
    return nn.Sequential(*layers)


def soft_ln_penalty(x: Tensor) -> Tensor:
    return F.mse_loss(x, F.layer_norm(x, x.shape[-1:]).detach())


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# =====================================================================================
# Dynamics cells: step(x (N, d), u (N, h), dt) -> x'
# =====================================================================================

class GRUCellT(nn.Module):
    def __init__(self, d: int, u_dim: int, **_: Any) -> None:
        super().__init__()
        self.state_dim = d
        self.gru = nn.GRUCell(u_dim, d)
        self.hard_ln = False

    def step(self, x: Tensor, u: Tensor, dt: float) -> Tensor:
        return self.gru(u, x)


class CTGRUCell(nn.Module):
    """Continuous-time GRU: x <- (1 - a) x + a tanh(cand), a = 1 - exp(-dt * rate(x, u))."""

    def __init__(self, d: int, u_dim: int, h: int, dt_nom: float, rate_scale: float = 1.0, hard_ln: bool = True, **_: Any) -> None:
        super().__init__()
        self.state_dim = d
        self.dt_nom = dt_nom
        self.rate_scale = rate_scale / dt_nom
        self.ln_x = nn.LayerNorm(d)
        self.gate = nn.Linear(d + u_dim, 2 * d)
        self.cand = mlp(d + u_dim, h, d, depth=2)
        self.hard_ln = hard_ln
        self.out_ln = nn.LayerNorm(d) if hard_ln else None
        with torch.no_grad():
            nn.init.xavier_uniform_(self.gate.weight, gain=0.5)
            self.gate.bias[:d].fill_(1.0)
            self.gate.bias[d:].zero_()

    def _one(self, x: Tensor, u: Tensor, dt: float) -> Tensor:
        xn = self.ln_x(x)
        r_raw, k_raw = self.gate(torch.cat([xn, u], -1)).chunk(2, -1)
        a = 1.0 - torch.exp(-(dt * self.rate_scale) * F.softplus(k_raw))
        hc = torch.tanh(self.cand(torch.cat([torch.sigmoid(r_raw) * xn, u], -1)))
        x = (1.0 - a) * x + a * hc
        return self.out_ln(x) if self.out_ln is not None else x

    def step(self, x: Tensor, u: Tensor, dt: float) -> Tensor:
        n = max(1, int(math.ceil(dt / (self.dt_nom * 1.01) - 1e-9)))
        for _ in range(n):
            x = self._one(x, u, dt / n)
        return x


class ODECell(nn.Module):
    """Stabilized neural ODE: dx/dt = s * tanh(f(LN([x, u]))) - leak * x, RK2 midpoint, LN on the state."""

    def __init__(self, d: int, u_dim: int, h: int, dt_nom: float, leak: float = 0.1, rate_scale: float = 1.0, **_: Any) -> None:
        super().__init__()
        self.state_dim = d
        self.dt_nom = dt_nom
        self.scale = 0.3 * rate_scale / dt_nom
        self.leak = leak
        self.ln_in = nn.LayerNorm(d + u_dim)
        self.f = mlp(d + u_dim, h, d, depth=2, out_gain=0.25)
        self.hard_ln = True
        self.out_ln = nn.LayerNorm(d)

    def _deriv(self, x: Tensor, u: Tensor) -> Tensor:
        return self.scale * torch.tanh(self.f(self.ln_in(torch.cat([x, u], -1)))) - self.leak * x

    def step(self, x: Tensor, u: Tensor, dt: float) -> Tensor:
        n = max(1, int(math.ceil(dt / (self.dt_nom * 1.01) - 1e-9)))
        h = dt / n
        for _ in range(n):
            k1 = self._deriv(x, u)
            x = self.out_ln(x + h * self._deriv(x + 0.5 * h * k1, u))
        return x


class RSSMCell(nn.Module):
    """State = [h (deterministic), z (categorical one-hots, straight-through)]."""

    def __init__(self, d: int, u_dim: int, h: int, n_cat: int = 8, n_cls: int = 8, **_: Any) -> None:
        super().__init__()
        self.d_h = d
        self.n_cat, self.n_cls = n_cat, n_cls
        self.d_z = n_cat * n_cls
        self.state_dim = d + self.d_z
        self.inp = nn.Sequential(nn.Linear(self.d_z + u_dim, h), nn.SiLU())
        self.gru = nn.GRUCell(h, d)
        self.prior = mlp(d, h, self.d_z, depth=1)
        self.hard_ln = False

    def probs(self, lg: Tensor) -> Tensor:
        p = F.softmax(lg.view(*lg.shape[:-1], self.n_cat, self.n_cls), -1)
        return 0.99 * p + 0.01 / self.n_cls

    def sample(self, lg: Tensor) -> Tensor:
        p = self.probs(lg)
        # Gumbel-max sampling (no host sync, CUDA-graph safe); also used at evaluation, where the
        # protocol averages several sampled rollouts (the MSE-optimal prediction of a stochastic model)
        gum = -torch.log(-torch.log(torch.rand_like(p).clamp(1e-6, 1 - 1e-6)))
        idx = (p.log() + gum).argmax(-1)
        oh = F.one_hot(idx, self.n_cls).to(p.dtype)
        return (oh + p - p.detach()).flatten(-2)

    def kl(self, q_lg: Tensor, p_lg: Tensor) -> Tensor:
        q, p = self.probs(q_lg), self.probs(p_lg)

        def _kl(a: Tensor, b: Tensor) -> Tensor:
            return (a * (a.log() - b.log())).sum((-1, -2))

        dyn = _kl(q.detach(), p).clamp_min(1.0)
        rep = _kl(q, p.detach()).clamp_min(1.0)
        return 0.5 * dyn + 0.1 * rep

    def step(self, x: Tensor, u: Tensor, dt: float) -> tuple[Tensor, Tensor]:
        h, z = x[..., : self.d_h], x[..., self.d_h:]
        h2 = self.gru(self.inp(torch.cat([z, u], -1)), h)
        lg = self.prior(h2)
        return torch.cat([h2, self.sample(lg)], -1), lg


def make_cell(kind: str, d: int, u_dim: int, h: int, dt_nom: float, rate_scale: float = 1.0, hard_ln: bool = True) -> nn.Module:
    if kind == "gru":
        return GRUCellT(d, u_dim)
    if kind == "ctgru":
        return CTGRUCell(d, u_dim, h, dt_nom, rate_scale=rate_scale, hard_ln=hard_ln)
    if kind == "ode":
        return ODECell(d, u_dim, h, dt_nom, rate_scale=rate_scale)
    if kind == "rssm":
        return RSSMCell(d, u_dim, h)
    raise ValueError(kind)


# =====================================================================================
# Recurrent base: shared sequence loop
# =====================================================================================

class RecurrentWM(nn.Module):
    A: int

    def forward_sequence(self, obs: Tensor, vis: Tensor, act: Tensor, dt: float, return_feats: bool = False):
        B, T = obs.shape[:2]
        st = self.init_state(B, obs.device)
        preds, feats = [], []
        aux = obs.new_zeros(())
        for t in range(T):
            st, a1 = self.assimilate(st, obs[:, t], vis[:, t])
            if return_feats:
                feats.append(self.feat(st))
            st, a2 = self.evolve(st, act[:, t] if self.A > 0 else None, dt)
            preds.append(self.predict(st))
            aux = aux + a1 + a2
        return torch.stack(preds, 1), (torch.stack(feats, 1) if return_feats else None), aux / T


# =====================================================================================
# Hierarchical slot world model (shared wrapper, swappable cell)
# =====================================================================================

class HierSlotWM(RecurrentWM):
    def __init__(self, K: int, D: int, A: int, cell: str = "ctgru", mode: str = "e2e", w: float = 1.0, dt_nom: float = 0.04) -> None:
        super().__init__()
        r = lambda v: max(4, int(round(v * w)))  # noqa: E731
        self.K, self.D, self.A = K, D, A
        self.cell_kind, self.local = cell, (mode == "local")
        self.stochastic = cell == "rssm"
        d_s, self.d_g1, self.d_g2, h = r(48), r(32), r(24), r(128)
        self.msg_dim = r(32) if K > 1 else 0
        self.a_dim = r(32) if A > 0 else 0
        soft = self.local
        self.cell = make_cell(cell, d_s, h, h, dt_nom, hard_ln=not soft)
        S = self.cell.state_dim
        self.S = S
        self.act_proj = nn.Linear(A, self.a_dim) if A > 0 else None
        self.u_net = nn.Sequential(nn.Linear(self.d_g1 + self.d_g2 + self.msg_dim + self.a_dim, h), nn.SiLU())
        self.dec = mlp(S, h, D, depth=1)
        if K > 1:
            self.edge = mlp(2 * S + D + 1, h, self.msg_dim, depth=2)
            ii, jj = zip(*[(i, j) for i in range(K) for j in range(K) if i != j])
            self.register_buffer("ei", torch.tensor(ii), persistent=False)
            self.register_buffer("ej", torch.tensor(jj), persistent=False)
        # medium global layer L1 (same cell family, 4x slower), conserved L2
        g_cell = "gru" if cell == "rssm" else cell
        self.g1_in = nn.Sequential(nn.Linear(self.d_g2, h // 2), nn.SiLU())
        self.g1_cell = make_cell(g_cell, self.d_g1, h // 2, h // 2, dt_nom, rate_scale=0.25, hard_ln=not soft)
        o_in = 2 * D + 1
        gg = self.d_g1 + self.d_g2
        if cell == "rssm":
            self.post = mlp(self.cell.d_h + gg + o_in, h, self.cell.d_z, depth=1)
        else:
            self.x_upd = mlp(S + gg + o_in, h, S, depth=2, out_gain=0.15)
            self.x_ln = nn.LayerNorm(S) if self.cell.hard_ln else None
        if not self.local:
            self.g_enc = nn.Sequential(mlp(S + self.d_g1 + o_in, h, h, depth=1), nn.SiLU())
            self.g1_out = mlp(h + self.d_g1, h // 2, self.d_g1, depth=1, out_gain=0.15)
            self.g2_out = mlp(h + gg, h // 2, self.d_g2, depth=1, out_gain=0.15)
        else:
            self.l1_pred = mlp(S + self.d_g1, h, S, depth=1)
            self.g_enc = nn.Sequential(mlp(3 * S + self.d_g1, h, h, depth=1), nn.SiLU())
            self.g1_out = mlp(h + self.d_g1, h // 2, self.d_g1, depth=1, out_gain=0.15)
            self.l2_pred = mlp(self.d_g2, h // 2, self.d_g1, depth=1)
            self.g2_out = mlp(self.d_g2 + 2 * self.d_g1, h // 2, self.d_g2, depth=1, out_gain=0.15)

    # ---- state -------------------------------------------------------------------
    def init_state(self, B: int, dev: torch.device) -> dict[str, Tensor]:
        st = {
            "x": torch.zeros(B, self.K, self.S, device=dev),
            "g1": torch.zeros(B, self.d_g1, device=dev),
            "g2": torch.zeros(B, self.d_g2, device=dev),
        }
        if self.local:
            st["x_prev"] = st["x"]
        if self.cell_kind == "rssm":
            st["plg"] = torch.zeros(B, self.K, self.cell.d_z, device=dev)
        return st

    def feat(self, st: dict[str, Tensor]) -> Tensor:
        return torch.cat([st["x"].flatten(1), st["g1"], st["g2"]], -1)

    def predict(self, st: dict[str, Tensor]) -> Tensor:
        return self.dec(st["x"])

    @staticmethod
    def _pool(f: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        vs = v.sum(1)
        return (f * v).sum(1) / vs.clamp_min(1e-3), (vs > 1e-3).to(f.dtype)

    # ---- observation update ----------------------------------------------------------
    def assimilate(self, st: dict[str, Tensor], obs: Tensor, vis: Tensor):
        x, g1, g2 = st["x"], st["g1"], st["g2"]
        B, K = x.shape[:2]
        v = vis.unsqueeze(-1)
        err = v * (obs - self.dec(x))
        o = torch.cat([obs * v, err, v], -1)
        aux = x.new_zeros(())
        new = dict(st)
        if not self.local:
            f = self.g_enc(torch.cat([x, g1.unsqueeze(1).expand(B, K, -1), o], -1))
            pooled, anyv = self._pool(f, v)
            g1 = g1 + anyv * self.g1_out(torch.cat([pooled, g1], -1))
            g2 = g2 + anyv * self.g2_out(torch.cat([pooled, g1, g2], -1))
            gctx = torch.cat([g1, g2], -1)
        else:
            gctx = torch.cat([g1, g2], -1).detach()
        gex = gctx.unsqueeze(1).expand(B, K, -1)
        if self.cell_kind == "rssm":
            hd, z = x[..., : self.cell.d_h], x[..., self.cell.d_h:]
            q_lg = self.post(torch.cat([hd, gex, o], -1))
            z = v * self.cell.sample(q_lg) + (1 - v) * z
            kl = self.cell.kl(q_lg, st["plg"])
            aux = aux + 0.02 * (kl * vis).sum() / vis.sum().clamp_min(1.0)
            x = torch.cat([hd, z], -1)
        else:
            xn = x + v * self.x_upd(torch.cat([x, gex, o], -1))
            if self.x_ln is not None:
                xn = v * self.x_ln(xn) + (1 - v) * x
            x = xn
        if self.local:
            xp, xd = st["x_prev"].detach(), x.detach()
            g1e = g1.unsqueeze(1).expand(B, K, -1)
            e1 = (xd - xp) - self.l1_pred(torch.cat([xp, g1e], -1))
            pooled, anyv = self._pool(self.g_enc(torch.cat([xd, xp, e1, g1e], -1)), v)
            g1 = g1 + anyv * self.g1_out(torch.cat([pooled, g1], -1))
            g1d = g1.detach()
            e2 = g1d - self.l2_pred(g2)
            g2 = g2 + anyv * self.g2_out(torch.cat([g2, g1d, e2], -1))
            new["x_prev"] = x
        new.update(x=x, g1=g1, g2=g2)
        return new, aux

    # ---- dynamics ------------------------------------------------------------------
    def evolve(self, st: dict[str, Tensor], act: Tensor | None, dt: float):
        x, g1, g2 = st["x"], st["g1"], st["g2"]
        B, K, S = x.shape
        g2_in = g2.detach() if self.local else g2
        g1n = self.g1_cell.step(g1, self.g1_in(g2_in), dt)
        gctx = torch.cat([g1n, g2], -1)
        if self.local:
            gctx = gctx.detach()
        parts = [gctx.unsqueeze(1).expand(B, K, -1)]
        if K > 1:
            p = self.dec(x)
            dp = p[:, self.ej] - p[:, self.ei]
            e_in = torch.cat([x[:, self.ei], x[:, self.ej], dp, dp.norm(dim=-1, keepdim=True)], -1)
            msg = self.edge(e_in).view(B, K, K - 1, self.msg_dim).sum(2)
            parts.append(msg)
        if self.act_proj is not None:
            parts.append(self.act_proj(act).unsqueeze(1).expand(B, K, -1))
        u = self.u_net(torch.cat(parts, -1)).reshape(B * K, -1)
        new = dict(st)
        aux = x.new_zeros(())
        if self.cell_kind == "rssm":
            xn, plg = self.cell.step(x.reshape(B * K, S), u, dt)
            new["plg"] = plg.view(B, K, -1)
        else:
            xn = self.cell.step(x.reshape(B * K, S), u, dt)
        xn = xn.view(B, K, S)
        if self.local:
            g1e = g1n.unsqueeze(1).expand(B, K, -1)
            pc1 = F.mse_loss(self.l1_pred(torch.cat([x.detach(), g1e], -1)), (xn - x).detach())
            pc2 = F.mse_loss(self.l2_pred(g2), g1n.detach())
            aux = 0.5 * (pc1 + pc2) + 0.03 * (soft_ln_penalty(xn) + soft_ln_penalty(g1n) + soft_ln_penalty(g2))
            new["x_prev"] = x
        new.update(x=xn, g1=g1n)
        return new, aux


# =====================================================================================
# Plain flat GRU world model (no slots / no global layers)
# =====================================================================================

class FlatGRU(RecurrentWM):
    def __init__(self, K: int, D: int, A: int, w: float = 1.0, dt_nom: float = 0.04) -> None:
        super().__init__()
        r = lambda v: max(4, int(round(v * w)))  # noqa: E731
        self.K, self.D, self.A = K, D, A
        d, h = r(128), r(160)
        self.d = d
        self.act_proj = nn.Sequential(nn.Linear(A, h), nn.SiLU()) if A > 0 else None
        self.gru = nn.GRUCell(h if A > 0 else 1, d)
        self.dec = mlp(d, h, K * D, depth=1)
        self.upd = mlp(d + 2 * K * D + K, h, d, depth=2, out_gain=0.15)

    def init_state(self, B, dev):
        return {"x": torch.zeros(B, self.d, device=dev)}

    def feat(self, st):
        return st["x"]

    def predict(self, st):
        return self.dec(st["x"]).view(-1, self.K, self.D)

    def assimilate(self, st, obs, vis):
        x = st["x"]
        v = vis.unsqueeze(-1)
        err = v * (obs - self.predict(st))
        anyv = (vis.sum(1, keepdim=True) > 1e-3).to(x.dtype)
        x = x + anyv * self.upd(torch.cat([x, (obs * v).flatten(1), err.flatten(1), vis], -1))
        return {"x": x}, x.new_zeros(())

    def evolve(self, st, act, dt):
        x = st["x"]
        u = self.act_proj(act) if self.act_proj is not None else x.new_zeros(x.shape[0], 1)
        return {"x": self.gru(u, x)}, x.new_zeros(())


# =====================================================================================
# Causal transformer over masked observation tokens
# =====================================================================================

class TransformerWM(nn.Module):
    def __init__(self, K: int, D: int, A: int, w: float = 1.0, dt_nom: float = 0.04) -> None:
        super().__init__()
        self.K, self.D, self.A = K, D, A
        dm = max(16, int(round(96 * w / 8)) * 8)
        self.n_freq = 8
        self.register_buffer("freqs", torch.logspace(math.log10(0.3), math.log10(40.0), self.n_freq), persistent=False)
        tok_in = 2 * K * D + K + A + 4 * self.n_freq
        self.inp = nn.Sequential(nn.Linear(tok_in, dm), nn.SiLU(), nn.Linear(dm, dm))
        layer = nn.TransformerEncoderLayer(dm, nhead=4, dim_feedforward=2 * dm, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=3, enable_nested_tensor=False)
        self.out_ln = nn.LayerNorm(dm)
        self.head = nn.Linear(dm, K * D)

    def _temb(self, t: Tensor) -> Tensor:
        a = t.unsqueeze(-1) * self.freqs
        return torch.cat([a.sin(), a.cos()], -1)

    def forward_sequence(self, obs: Tensor, vis: Tensor, act: Tensor, dt: float, return_feats: bool = False):
        B, T, K, D = obs.shape
        v = vis.unsqueeze(-1)
        t = torch.arange(T, device=obs.device, dtype=obs.dtype) * dt
        te = torch.cat([self._temb(t), self._temb(t + dt)], -1).unsqueeze(0).expand(B, T, -1)
        # a "last seen value" channel gives the transformer the same information a recurrent filter keeps
        tok = torch.cat([(obs * v).flatten(2), (1 - v).expand(-1, -1, -1, D).flatten(2), vis, act, te], -1)
        mask = torch.triu(torch.full((T, T), float("-inf"), device=obs.device), 1)
        hdn = self.out_ln(self.enc(self.inp(tok), mask=mask, is_causal=True))
        pred = self.head(hdn).view(B, T, K, D)
        return pred, (hdn if return_feats else None), obs.new_zeros(())


# =====================================================================================
# Registry + parameter matching
# =====================================================================================

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "Slot-GRU": dict(cls=HierSlotWM, kw=dict(cell="gru")),
    "Slot-RSSM": dict(cls=HierSlotWM, kw=dict(cell="rssm")),
    "Slot-ODE": dict(cls=HierSlotWM, kw=dict(cell="ode")),
    "Slot-CTGRU": dict(cls=HierSlotWM, kw=dict(cell="ctgru")),
    "Slot-RepoPCN": dict(cls=HierSlotWM, kw=dict(cell="ctgru", mode="local")),
    "Flat-GRU": dict(cls=FlatGRU, kw={}),
    "Transformer": dict(cls=TransformerWM, kw={}),
}


def build_model(name: str, K: int, D: int, A: int, dt: float, target_params: int = 200_000) -> nn.Module:
    spec = MODEL_SPECS[name]
    mk = lambda w: spec["cls"](K, D, A, w=w, dt_nom=dt, **spec["kw"])  # noqa: E731
    lo, hi = 0.15, 6.0
    for _ in range(30):
        mid = math.sqrt(lo * hi)
        if n_params(mk(mid)) < target_params:
            lo = mid
        else:
            hi = mid
    best = min((lo, hi), key=lambda w: abs(n_params(mk(w)) - target_params))
    return mk(best)
