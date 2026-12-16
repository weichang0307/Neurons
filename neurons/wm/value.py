"""Learned value function + policy prior on top of a (frozen) world model, TD-MPC2 style.

The world model's latent state z = model.feat(state) is the input. Because the planner ends its imagined
rollouts on a *prior* state (after evolve, no observation) while acting starts from a *filtered* state
(after assimilate), every transition is stored with both versions and training samples either at random,
so Q and pi accept both.

    QEnsemble   5 heads Q_i(z, a), value in units of (1 - gamma) * return  (so roughly in [0, 2])
    Policy      tanh-Gaussian pi(a | z)
    ValueAgent  TD learning: y = (1-g) r + g * min of 2 random target heads at (z', a' ~ pi(z'))
                policy: maximize normalized Q, small entropy bonus, behaviour-cloning term on offline data
                (TD3+BC style, keeps the policy near the data before online experience exists)
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _mlp(i: int, o: int, h: int = 512) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.LayerNorm(h), nn.Mish(), nn.Linear(h, h), nn.LayerNorm(h), nn.Mish(),
                         nn.Linear(h, o))


class QEnsemble(nn.Module):
    def __init__(self, dz: int, A: int, n: int = 5):
        super().__init__()
        self.heads = nn.ModuleList([_mlp(dz + A, 1) for _ in range(n)])
        for hd in self.heads:
            nn.init.zeros_(hd[-1].weight), nn.init.zeros_(hd[-1].bias)

    def forward(self, z: Tensor, a: Tensor) -> Tensor:            # (n, B)
        x = torch.cat([z, a], -1)
        return torch.stack([hd(x).squeeze(-1) for hd in self.heads])


class Policy(nn.Module):
    def __init__(self, dz: int, A: int):
        super().__init__()
        self.net = _mlp(dz, 2 * A)

    def forward(self, z: Tensor, sample: bool = True) -> tuple[Tensor, Tensor, Tensor]:
        mu, ls = self.net(z).chunk(2, -1)
        ls = ls.clamp(-5, 1)
        eps = torch.randn_like(mu) if sample else torch.zeros_like(mu)
        u = mu + ls.exp() * eps
        a = torch.tanh(u)
        logp = (-0.5 * eps ** 2 - ls - 0.5 * math.log(2 * math.pi)).sum(-1) - torch.log(1 - a ** 2 + 1e-6).sum(-1)
        return a, logp, torch.tanh(mu)


@torch.no_grad()
def encode(model, obs: Tensor, act: Tensor, nz: dict[str, Tensor], dt: float, dev: torch.device, bs: int = 500):
    """Run the world model over full episodes with every observation visible.
    Returns (z_prior, z_filtered), each (N, T, dz): z_prior[t] = state after evolve(a_{t-1}) (t=0: initial),
    z_filtered[t] = state after assimilate(o_t)."""
    zp, zf = [], []
    for i in range(0, obs.shape[0], bs):
        o = ((obs[i:i + bs].to(dev) - nz["mu"]) / nz["sd"])
        a = ((act[i:i + bs].to(dev) - nz["amu"]) / nz["asd"])
        B, T, K = o.shape[:3]
        st = model.init_state(B, dev)
        vis = torch.ones(B, K, device=dev)
        p, f = [], []
        for t in range(T):
            p.append(model.feat(st))
            st, _ = model.assimilate(st, o[:, t], vis)
            f.append(model.feat(st))
            st, _ = model.evolve(st, a[:, t], dt)
        zp.append(torch.stack(p, 1)), zf.append(torch.stack(f, 1))
    return torch.cat(zp), torch.cat(zf)


class Buffer:
    """Episodes as tensors on the GPU: zp, zf (T, dz); a (T, A) raw in [-1, 1]; r (T,)."""

    def __init__(self, dev):
        self.dev, self.zp, self.zf, self.a, self.r, self.off = dev, [], [], [], [], []

    def add(self, zp: Tensor, zf: Tensor, a: Tensor, r: Tensor, offline: bool):
        n = zp.shape[0] if zp.dim() == 3 else 1
        if zp.dim() == 2:
            zp, zf, a, r = zp[None], zf[None], a[None], r[None]
        self.zp.append(zp.to(self.dev)), self.zf.append(zf.to(self.dev)), self.a.append(a.to(self.dev)), self.r.append(r.to(self.dev))
        self.off.append(torch.full((n,), float(offline), device=self.dev))
        self._cat()

    def _cat(self):
        T = min(x.shape[1] for x in self.zp)          # equal-length episodes in practice
        self.ZP = torch.cat([x[:, :T] for x in self.zp])
        self.ZF = torch.cat([x[:, :T] for x in self.zf])
        self.A = torch.cat([x[:, :T] for x in self.a])
        self.R = torch.cat([x[:, :T] for x in self.r])
        self.OFF = torch.cat(self.off)

    def __len__(self):
        return 0 if not self.zp else self.ZP.shape[0]

    def sample(self, n: int, g: torch.Generator):
        E, T = self.ZP.shape[:2]
        e = torch.randint(0, E, (n,), device=self.dev, generator=g)
        t = torch.randint(1, T - 1, (n,), device=self.dev, generator=g)   # t=0 prior state carries no info
        pick = lambda: torch.rand(n, 1, device=self.dev, generator=g) < 0.5  # noqa: E731
        z = torch.where(pick(), self.ZP[e, t], self.ZF[e, t])
        z2 = torch.where(pick(), self.ZP[e, t + 1], self.ZF[e, t + 1])
        return z, self.A[e, t], self.R[e, t], z2, self.OFF[e]


class ValueAgent:
    def __init__(self, dz: int, A: int, dev: torch.device, z_mu: Tensor, z_sd: Tensor, gamma: float = 0.99,
                 tau: float = 0.005, lr: float = 3e-4, bc: float = 1.0, ent: float = 1e-3, seed: int = 0,
                 r_max: float = 2.0):
        torch.manual_seed(seed)
        self.q, self.pi = QEnsemble(dz, A).to(dev), Policy(dz, A).to(dev)
        self.q_t = copy.deepcopy(self.q).requires_grad_(False)
        self.oq = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.op = torch.optim.Adam(self.pi.parameters(), lr=lr)
        self.g, self.tau, self.bc, self.ent, self.dev = gamma, tau, bc, ent, dev
        self.z_mu, self.z_sd = z_mu.to(dev), z_sd.to(dev)
        self.q_scale = 1.0
        self.r_max = r_max                          # max reward per step -> values in Q units lie in [0, r_max]
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        self.scale = 1.0 / (1.0 - gamma)            # Q units -> return units

    def nzz(self, z: Tensor) -> Tensor:
        return (z - self.z_mu) / self.z_sd

    @torch.no_grad()
    def value(self, z: Tensor) -> Tensor:          # bootstrap in return units, z raw feat (B, dz)
        zn = self.nzz(z)
        _, _, a = self.pi(zn, sample=False)
        return self.q(zn, a).mean(0).clamp(0, self.r_max) * self.scale

    @torch.no_grad()
    def sample_action(self, z: Tensor, sample: bool = True) -> Tensor:
        a, _, mu = self.pi(self.nzz(z), sample=sample)
        return a if sample else mu

    def update(self, buf_off: Buffer, buf_on: Buffer | None, bs: int = 512, frac_on: float = 0.5) -> dict[str, float]:
        n_on = int(bs * frac_on) if buf_on is not None and len(buf_on) else 0
        parts = [buf_off.sample(bs - n_on, self.gen)] + ([buf_on.sample(n_on, self.gen)] if n_on else [])
        z, a, r, z2, off = (torch.cat(x) for x in zip(*parts))
        z, z2 = self.nzz(z), self.nzz(z2)
        with torch.no_grad():
            a2, _, _ = self.pi(z2)
            qt = self.q_t(z2, a2)
            i = torch.randperm(qt.shape[0], device=self.dev, generator=self.gen)[:2]
            y = (1 - self.g) * r + self.g * qt[i].min(0).values.clamp(0, self.r_max)
        qv = self.q(z, a)
        lq = ((qv - y) ** 2).mean()
        self.oq.zero_grad()
        lq.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.oq.step()
        # policy
        ap, logp, mu = self.pi(z)
        qp = self.q(z, ap).mean(0)
        self.q_scale = 0.99 * self.q_scale + 0.01 * float(qp.abs().mean().clamp_min(1e-3))
        lbc = (((mu - a) ** 2).sum(-1) * off).sum() / off.sum().clamp_min(1.0)
        lp = -(2.5 * qp / self.q_scale).mean() + self.ent * logp.mean() + self.bc * lbc
        self.op.zero_grad()
        lp.backward()
        torch.nn.utils.clip_grad_norm_(self.pi.parameters(), 10.0)
        self.op.step()
        with torch.no_grad():
            for p, pt in zip(self.q.parameters(), self.q_t.parameters()):
                pt.lerp_(p, self.tau)
        return {"q_loss": float(lq), "q_mean": float(qv.mean() * self.scale), "bc": float(lbc)}


# =====================================================================================
# state-value only (no Q, no policy): MPC with a learned terminal value (POLO-style)
# =====================================================================================

def sample_nstep(buf: Buffer, n: int, nstep: int, gamma: float, g: torch.Generator):
    """(z_t, discounted sum of r_t..r_{t+k-1}, z_{t+k}, gamma^k) with k = nstep; z picks prior/filtered at random."""
    E, T = buf.ZP.shape[:2]
    dev = buf.ZP.device
    e = torch.randint(0, E, (n,), device=dev, generator=g)
    t = torch.randint(1, T - nstep, (n,), device=dev, generator=g)
    pick = lambda: torch.rand(n, 1, device=dev, generator=g) < 0.5  # noqa: E731
    z = torch.where(pick(), buf.ZP[e, t], buf.ZF[e, t])
    z2 = torch.where(pick(), buf.ZP[e, t + nstep], buf.ZF[e, t + nstep])
    disc = gamma ** torch.arange(nstep, device=dev, dtype=torch.float32)
    rs = (buf.R[e[:, None], t[:, None] + torch.arange(nstep, device=dev)] * disc).sum(-1)
    return z, rs, z2


class VAgent:
    """Ensemble of V heads on the world-model latent, n-step TD on the actions actually taken.
    Values in Q units ((1 - gamma) * return, clipped to [0, r_max]); expectile > 0.5 makes it optimistic."""

    def __init__(self, dz: int, dev: torch.device, z_mu: Tensor, z_sd: Tensor, gamma: float = 0.99,
                 tau: float = 0.005, lr: float = 3e-4, nstep: int = 5, n_heads: int = 2, expectile: float = 0.5,
                 r_max: float = 2.0, seed: int = 0):
        torch.manual_seed(seed)
        self.v = nn.ModuleList([_mlp(dz, 1) for _ in range(n_heads)]).to(dev)
        for hd in self.v:
            nn.init.zeros_(hd[-1].weight), nn.init.zeros_(hd[-1].bias)
        self.v_t = copy.deepcopy(self.v).requires_grad_(False)
        self.opt = torch.optim.Adam(self.v.parameters(), lr=lr)
        self.g, self.tau, self.nstep, self.expectile, self.r_max, self.dev = gamma, tau, nstep, expectile, r_max, dev
        self.z_mu, self.z_sd = z_mu.to(dev), z_sd.to(dev)
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        self.scale = 1.0 / (1.0 - gamma)

    def nzz(self, z):
        return (z - self.z_mu) / self.z_sd

    def _v(self, net, zn):
        return torch.stack([hd(zn).squeeze(-1) for hd in net])

    @torch.no_grad()
    def value(self, z: Tensor) -> Tensor:
        return self._v(self.v, self.nzz(z)).mean(0).clamp(0, self.r_max) * self.scale

    def update(self, buf_off: Buffer, buf_on: Buffer | None, bs: int = 512, frac_on: float = 0.5) -> dict[str, float]:
        n_on = int(bs * frac_on) if buf_on is not None and len(buf_on) else 0
        parts = [sample_nstep(buf_off, bs - n_on, self.nstep, self.g, self.gen)]
        if n_on:
            parts.append(sample_nstep(buf_on, n_on, self.nstep, self.g, self.gen))
        z, rs, z2 = (torch.cat(x) for x in zip(*parts))
        zn, z2n = self.nzz(z), self.nzz(z2)
        with torch.no_grad():
            vt = self._v(self.v_t, z2n).min(0).values.clamp(0, self.r_max)
            y = (1 - self.g) * rs + (self.g ** self.nstep) * vt
        v = self._v(self.v, zn)
        u = y - v
        w = torch.where(u > 0, self.expectile, 1 - self.expectile)
        loss = (w * u ** 2).mean() * 2
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.v.parameters(), 10.0)
        self.opt.step()
        with torch.no_grad():
            for p, pt in zip(self.v.parameters(), self.v_t.parameters()):
                pt.lerp_(p, self.tau)
        return {"q_loss": float(loss), "q_mean": float(v.mean() * self.scale), "bc": 0.0}
