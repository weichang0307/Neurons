#!/usr/bin/env python3
"""[HW chip-constraint copy of scripts/wm_scratch_rl.py, snapshot 2026-12-09; adds R1/R2/R3 flags,
see docs/hw/wm_chip_experiments_v2.md. Original docstring follows.]

Model-based RL from scratch: world model + reward model + V head, all learned online from the planner's
own experience (no offline data, no pretrained weights). Standard (nominal) physics.

    MUJOCO_GL=egl python scripts/wm_scratch_rl.py --domain walker --task stand --episodes 200

Loop per episode:
    act with MPPI over the world model (+ reward model, + V(z_H) bootstrap); first --seed-episodes are random
    then, for --updates per episode: one gradient step each on
        world model  windowed open-loop loss (C observed, B blind, R re-lock), like the benchmark
        reward model r(o_t, a_t, o_{t+1})
        V head       n-step TD on latents re-encoded by the *current* world model (burn-in window)
The planner's state is re-filtered over the last --filter-window steps each step, so acting, world-model
training and V training all see latents from windows of the same length.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from neurons.wm.control import RewardModel, ValuePlanner, run_episode  # noqa: E402
from neurons.wm.datasets import DMC_SPECS  # noqa: E402
from neurons.wm.models import build_model, FlatGRU, soft_ln_penalty  # noqa: E402
from neurons.wm.value import _mlp  # noqa: E402

OUT = ROOT / "outputs" / "wm_chip_v2"
DT = {"humanoid": 0.05, "walker": 0.05, "cheetah": 0.02, "cartpole": 0.02, "pendulum": 0.04, "quadruped": 0.04, "reacher": 0.04,
      "acrobot": 0.02, "finger": 0.04, "hopper": 0.04, "drone": 0.04}


class Replay:
    def __init__(self, dev):
        self.dev, self.O, self.A, self.R = dev, [], [], []
        self.cur_len = 0

    def add(self, o, a, r):
        self.O.append(o.to(self.dev)), self.A.append(a.to(self.dev)), self.R.append(r.to(self.dev))
        self.Ot, self.At, self.Rt = torch.stack(self.O), torch.stack(self.A), torch.stack(self.R)

    def begin_partial(self):
        """Current (unfinished) episode: preallocated like a full episode, filled step by step."""
        self.Oc, self.Ac, self.Rc = torch.zeros_like(self.Ot[0]), torch.zeros_like(self.At[0]), torch.zeros_like(self.Rt[0])
        self.cur_len = 0

    def push(self, o, a, r):
        t = self.cur_len
        self.Oc[t].copy_(o.view_as(self.Oc[t]))
        self.Ac[t].copy_(a.view_as(self.Ac[t]))
        self.Rc[t] = float(r)
        self.cur_len = t + 1

    def windows(self, n, L, g):
        E, T = self.Ot.shape[:2]
        if self.cur_len < L:                                   # whole-episode replay only
            e = torch.randint(0, E, (n,), device=self.dev, generator=g)
            t0 = torch.randint(0, T - L + 1, (n,), device=self.dev, generator=g)
            tt = t0[:, None] + torch.arange(L, device=self.dev)
            return self.Ot[e[:, None], tt], self.At[e[:, None], tt], self.Rt[e[:, None], tt]
        # uniform over all valid (episode, start) pairs, the current episode's completed steps included
        nf, nc = E * (T - L + 1), self.cur_len - L + 1
        k = torch.randint(0, nf + nc, (n,), device=self.dev, generator=g)
        cur = k >= nf
        e = torch.where(cur, torch.full_like(k, E), k // (T - L + 1))
        t0 = torch.where(cur, k - nf, k % (T - L + 1))
        tt = t0[:, None] + torch.arange(L, device=self.dev)
        O, A_, R = (torch.cat([X, Xc[None]]) for X, Xc in ((self.Ot, self.Oc), (self.At, self.Ac), (self.Rt, self.Rc)))
        return O[e[:, None], tt], A_[e[:, None], tt], R[e[:, None], tt]


def relu_mlp(i, h, o, depth, out_gain=None):
    layers, d = [], i
    for _ in range(depth):
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    last = nn.Linear(d, o)
    if out_gain is not None:
        with torch.no_grad():
            nn.init.xavier_uniform_(last.weight, gain=out_gain)
            last.bias.zero_()
    return nn.Sequential(*layers, last)


class ChipFlatGRU(FlatGRU):
    """R2 step 4: FlatGRU at chip size (d, h), ReLU MLPs, soft-LN penalty on the state."""

    def __init__(self, K, D, A, d=128, h=128, ln=0.03):
        nn.Module.__init__(self)
        self.K, self.D, self.A, self.d, self.ln = K, D, A, d, ln
        self.act_proj = nn.Sequential(nn.Linear(A, h), nn.ReLU())
        self.gru = nn.GRUCell(h, d)
        self.dec = relu_mlp(d, h, K * D, 1)
        self.upd = relu_mlp(d + 2 * K * D + K, h, d, 2, out_gain=0.15)

    def assimilate(self, st, obs, vis):
        st, _ = super().assimilate(st, obs, vis)
        return st, self.ln * soft_ln_penalty(st["x"])


class ChipPCN2(nn.Module):
    """2-layer predictive-coding world model.

    L1: n_grp GRUs (d1 each) that split the latent; each sees the full observation/error, the action and the
        detached L2 state (state top-down). The decoder reads all of L1. Trained end-to-end by the obs loss.
    L2: one GRU (d2), stepped once per control step inside assimilate. Trained ONLY by a local PC loss:
        predict L1's change dx = x_t - x_{t-1} from (x_{t-1}, g); its prediction error drives its input.
        No gradient from the obs / reward / V losses reaches L2 (top-down and feat use g.detach()).
    Options: d2=0 -> no L2 (split GRUs only); e2e -> top-down / feat NOT detached (obs loss also trains L2,
    PC loss kept); heads -> each L1 GRU has its own decoder on its own slice (ensemble), each updater gets its
    own head's error, prediction = mean of heads, predict_all() gives every head (train each on its own loss).
    td_bp -> no PC loss: L2 is trained ONLY by the backprop signal arriving through its top-down input to L1
    (top-down not detached, feat keeps g detached); L2's input is [x, dx] (L1 state and its change), detached.
    """

    def __init__(self, K, D, A, n_grp=3, d1=48, d2=64, h=128, pc_w=0.5, hu=None, parts=None, e2e=False, heads=False, td_bp=False):
        hu = hu or h                              # hidden width of the L1 updaters and the L2 predictor
        # parts: optional list of n_grp (lo, hi) ranges over the flattened obs; GRU i's updater then sees only
        # its own part's obs / error (body-part split). Decoder, action input and top-down stay shared.
        super().__init__()
        self.parts, self.e2e, self.heads, self.td_bp = parts, e2e, heads, td_bp
        self.K, self.D, self.A, self.n, self.d1, self.d2, self.pc_w = K, D, A, n_grp, d1, d2, pc_w
        self.dx = n_grp * d1
        self.d = self.dx + d2                     # feat size (planner / V / reward / ensemble input)
        self.act_proj = nn.Sequential(nn.Linear(A, h // 2), nn.ReLU())
        self.grus = nn.ModuleList([nn.GRUCell(h // 2 + d2, d1) for _ in range(n_grp)])
        if heads:
            self.decs = nn.ModuleList([relu_mlp(d1, h, K * D, 1) for _ in range(n_grp)])
        else:
            self.dec = relu_mlp(self.dx, h, K * D, 1)
        o_in = 2 * K * D + K
        o_ins = [2 * (hi - lo) + K for lo, hi in parts] if parts else [o_in] * n_grp
        self.upds = nn.ModuleList([relu_mlp(d1 + o_ins[i] + d2, hu, d1, 2, out_gain=0.15) for i in range(n_grp)])
        if d2 > 0 and not td_bp:
            self.l1_pred = relu_mlp(self.dx + d2, hu, self.dx, 1)      # L2's prediction of dx
        if d2 > 0:
            self.l2_in = nn.Sequential(nn.Linear(2 * self.dx, h // 2), nn.ReLU())
            self.gru2 = nn.GRUCell(h // 2, d2)

    def init_state(self, B, dev):
        z = torch.zeros(B, self.dx, device=dev)
        return {"x": z, "g": torch.zeros(B, self.d2, device=dev), "xp": z}

    def _td(self, g):
        return g if (self.e2e or self.td_bp) else g.detach()

    def feat(self, st):
        g = st["g"].detach() if self.td_bp else self._td(st["g"])
        return torch.cat([st["x"], g], -1)

    def predict_all(self, st):                    # (n_heads, B, K, D)
        if not self.heads:
            return self.predict(st)[None]
        xs = st["x"].split(self.d1, -1)
        return torch.stack([dec(xi).view(-1, self.K, self.D) for xi, dec in zip(xs, self.decs)])

    def predict(self, st):
        if self.heads:
            return self.predict_all(st).mean(0)
        return self.dec(st["x"]).view(-1, self.K, self.D)

    def assimilate(self, st, obs, vis):
        x, g = st["x"], st["g"]
        v = vis.unsqueeze(-1)
        anyv = (vis.sum(1, keepdim=True) > 1e-3).to(x.dtype)
        errs = [v * (obs - p) for p in self.predict_all(st)] if self.heads else [v * (obs - self.predict(st))] * self.n
        td = self._td(g)
        xs = x.split(self.d1, -1)
        of = (obs * v).flatten(1)
        if self.parts:
            os_ = [torch.cat([of[:, lo:hi], e.flatten(1)[:, lo:hi], vis], -1) for (lo, hi), e in zip(self.parts, errs)]
        else:
            os_ = [torch.cat([of, e.flatten(1), vis], -1) for e in errs]
        x = torch.cat([xi + anyv * up(torch.cat([xi, oi, td], -1)) for xi, oi, up in zip(xs, os_, self.upds)], -1)
        if self.d2 == 0:
            return {"x": x, "g": g, "xp": x}, x.new_zeros(())
        # L2: local predictive coding on L1's change since the last control step
        xp, xd = st["xp"].detach(), x.detach()
        if self.td_bp:
            g = self.gru2(self.l2_in(torch.cat([xd, xd - xp], -1)), g)
            return {"x": x, "g": g, "xp": x}, x.new_zeros(())
        pdx = self.l1_pred(torch.cat([xp, g], -1))
        e1 = (xd - xp) - pdx
        aux = self.pc_w * (e1 ** 2).mean()
        g = self.gru2(self.l2_in(torch.cat([xd, e1.detach()], -1)), g)
        return {"x": x, "g": g, "xp": x}, aux

    def evolve(self, st, act, dt):
        x, g = st["x"], st["g"]
        u = torch.cat([self.act_proj(act), self._td(g)], -1)
        xs = x.split(self.d1, -1)
        x = torch.cat([cell(u, xi) for xi, cell in zip(xs, self.grus)], -1)
        return {"x": x, "g": g, "xp": st["xp"]}, x.new_zeros(())


def _pow2_quant(x, bits, stochastic=True):
    """Fake-quantize x to signed `bits` with a per-tensor power-of-two scale (stochastic rounding)."""
    qmax = 2 ** (bits - 1) - 1
    amax = x.abs().max().clamp_min(1e-30)
    scale = torch.exp2(torch.ceil(torch.log2(amax / qmax)))
    y = x / scale
    y = torch.floor(y + torch.rand_like(y)) if stochastic else torch.round(y)
    return y.clamp(-qmax, qmax) * scale


def _pow2_quant_rows(x, bits, stochastic):
    """Block floating point: signed `bits` per value, one power-of-two exponent per vector (last dim)."""
    qmax = 2 ** (bits - 1) - 1
    amax = x.detach().abs().amax(-1, keepdim=True).clamp_min(1e-30)
    scale = torch.exp2(torch.ceil(torch.log2(amax / qmax)))
    y = x / scale
    y = torch.floor(y + torch.rand_like(y)) if stochastic else torch.round(y)
    return y.clamp(-qmax, qmax) * scale


ACTQ = {"a": 0, "g": 0, "s": 0}   # activation / gradient / recurrent-state bits (0 = fp32; s=0 -> use a)


class _QAct(torch.autograd.Function):
    """Forward: round activations to ACTQ['a'] bits (nearest). Backward: round the incoming gradient to ACTQ['g']
    bits (stochastic)."""

    @staticmethod
    def forward(ctx, x, bits):
        return _pow2_quant_rows(x, bits, False) if bits else x

    @staticmethod
    def backward(ctx, g):
        return (_pow2_quant_rows(g, ACTQ["g"], True) if ACTQ["g"] else g), None


def qact(x):
    return _QAct.apply(x, ACTQ["a"]) if (ACTQ["a"] or ACTQ["g"]) else x


def qstate(x):
    """GRU state and gate values: ACTQ['s'] bits if set, else the activation bits."""
    b = ACTQ["s"] or ACTQ["a"]
    return _QAct.apply(x, b) if (b or ACTQ["g"]) else x


def add_act_quant(model):
    """Quantize the inputs and outputs of every Linear / GRU cell in `model` (forward values and their gradients)."""
    def pre(mod, inp):
        return tuple(qact(t) if torch.is_tensor(t) else t for t in inp)

    def post(mod, inp, out):
        return qact(out)

    def pre_s(mod, inp):
        return tuple(qstate(t) if torch.is_tensor(t) else t for t in inp)

    def post_s(mod, inp, out):
        return qstate(out)
    for m in model.modules():
        if isinstance(m, nn.GRUCell):
            m.register_forward_pre_hook(pre_s)
            m.register_forward_hook(post_s)
        elif isinstance(m, nn.Linear):
            m.register_forward_pre_hook(pre)
            m.register_forward_hook(post)


def _pwl_table(fn, lo, hi, n):
    xs = torch.linspace(lo, hi, n + 1)
    return fn(xs)


_TANH_T = {"n": 32, "lo": -4.0, "hi": 4.0, "t": None}


def pwl_tanh(x):
    """tanh as a 32-segment piecewise-linear lookup table on [-4, 4], saturating outside (chip LUT model)."""
    T = _TANH_T
    if T["t"] is None or T["t"].device != x.device:
        T["t"] = _pwl_table(torch.tanh, T["lo"], T["hi"], T["n"]).to(x.device)
    u = (x.clamp(T["lo"], T["hi"]) - T["lo"]) * (T["n"] / (T["hi"] - T["lo"]))
    i = u.detach().floor().clamp(0, T["n"] - 1)
    f = u - i
    i = i.long()
    t = T["t"]
    return t[i] + (t[i + 1] - t[i]) * f


def pwl_sigmoid(x):
    return 0.5 * (1 + pwl_tanh(0.5 * x))


class LutGRUCell(nn.GRUCell):
    """PyTorch GRU cell equations (gate order r, z, n) with LUT sigmoid / tanh and quantized gate pre-activations."""

    def forward(self, x, h):
        gi = qstate(x @ self.weight_ih.t() + self.bias_ih)
        gh = qstate(h @ self.weight_hh.t() + self.bias_hh)
        ir, iz, in_ = gi.chunk(3, -1)
        hr, hz, hn = gh.chunk(3, -1)
        r = qstate(pwl_sigmoid(ir + hr))
        z = qstate(pwl_sigmoid(iz + hz))
        n = qstate(pwl_tanh(in_ + r * hn))
        return (1 - z) * n + z * h


def _log_quant(s, bits=8, frac=4, stochastic=True):
    """Fake-quantize a non-negative tensor to log2 format: `bits` code with `frac` fractional bits, per-tensor
    top-aligned (covers 2**(bits-frac) octaves below the max). Values below the range snap to the floor."""
    lo_oct = 2 ** (bits - frac)
    e = torch.log2(s.clamp_min(1e-30))
    emax = torch.ceil(e.max() * 2 ** frac) / 2 ** frac
    y = (e - emax) * 2 ** frac
    y = torch.floor(y + torch.rand_like(y)) if stochastic else torch.round(y)
    y = y.clamp(-(lo_oct * 2 ** frac - 1), 0)
    return torch.exp2(y / 2 ** frac + emax)


class ChipOpt:
    """R3 optimizers in plain tensor ops (CUDA-graph safe).
    kind: sgdm | lion.  clip: per-element clip value (0 = none).  mom_bits: 0 (fp32) or 8.  w_bits: 0 or 16."""

    def __init__(self, params, kind, lr, beta=1 - 2 ** -4, clip=0.0, mom_bits=0, w_bits=0, wd=0.0, v_fmt="fp32"):
        self.params = [p_ for p_ in params]
        self.v_fmt = v_fmt
        if kind == "adam":
            self.s = [torch.zeros_like(p_) for p_ in self.params]       # sqrt of the 2nd moment (gradient RMS)
            self.t = torch.zeros((), device=self.params[0].device)
        self.kind, self.clip, self.mom_bits, self.w_bits, self.wd = kind, clip, mom_bits, w_bits, wd
        self.lr = torch.tensor(lr, device=self.params[0].device)
        self.beta = beta
        self.m = [torch.zeros_like(p_) for p_ in self.params]
        self.param_groups = [{}]

    def zero_grad(self, set_to_none=False):
        for p_ in self.params:
            if p_.grad is not None:
                p_.grad.zero_()

    @torch.no_grad()
    def step(self):
        if self.kind == "adam":
            return self._adam_step()
        for p_, m in zip(self.params, self.m):
            g = p_.grad
            if self.clip:
                g = g.clamp(-self.clip, self.clip)
            if self.kind == "sgdm":
                m.mul_(self.beta).add_(g, alpha=1 - self.beta)
                upd = m
            else:                                   # lion (beta1=0.9 for the update, self.beta for the memory)
                upd = torch.sign(0.9 * m + 0.1 * g)
                m.mul_(self.beta).add_(g, alpha=1 - self.beta)
            if self.mom_bits:
                m.copy_(_pow2_quant(m, self.mom_bits))
            if self.wd:
                p_.mul_(1 - self.wd * self.lr)
            p_.sub_(self.lr * upd)
            if self.w_bits:
                p_.copy_(_pow2_quant(p_, self.w_bits))

    @torch.no_grad()
    def _adam_step(self, b1=0.9, b2=0.999, eps=1e-8):
        """AdamW with chip-format state: m (signed, mom_bits), s = sqrt(v) (lin8 / log8 / fp32), weights (w_bits)."""
        self.t.add_(1.0)
        c1 = 1 - torch.exp(self.t * math.log(b1))
        c2 = torch.sqrt(1 - torch.exp(self.t * math.log(b2)))
        for p_, m, s in zip(self.params, self.m, self.s):
            g = p_.grad
            if self.clip:
                g = g.clamp(-self.clip, self.clip)
            m.mul_(b1).add_(g, alpha=1 - b1)
            if self.mom_bits:
                m.copy_(_pow2_quant(m, self.mom_bits))
            s.copy_(torch.sqrt(b2 * s * s + (1 - b2) * g * g))
            if self.v_fmt == "lin8":
                s.copy_(_pow2_quant(s, 8))
            elif self.v_fmt == "log8":
                s.copy_(_log_quant(s, 8, 4))
            if self.wd:
                p_.mul_(1 - self.wd * self.lr)
            p_.sub_(self.lr * (m / c1) / (s / c2 + eps))
            if self.w_bits:
                p_.copy_(_pow2_quant(p_, self.w_bits))


class ChipReplay:
    """R1: replay stored in fixed chunks of `chunk` steps. cap_steps=0 -> unlimited. mode fifo|reservoir.
    q8: obs/act/reward stored as int8/uint8 with fixed per-dimension scales (set by set_q8)."""

    def __init__(self, dev, cap_steps=0, mode="fifo", q8=False, chunk=64, seed=0):
        self.dev, self.chunk, self.mode, self.q8 = dev, chunk, mode, q8
        self.cap = cap_steps // chunk if cap_steps else 0
        self.O, self.A, self.R = [], [], []
        self.n_seen = 0
        self.rng = np.random.default_rng(seed + 777)
        self.fifo_ptr = 0

    def set_q8(self, mu, sd, r_max):
        self.mu, self.s = mu.to(self.dev), (4.0 * sd / 127.0).to(self.dev)
        self.r_max = r_max

    def _enc(self, o, a, r):
        if not self.q8:
            return o, a, r
        qo = ((o - self.mu) / self.s).round().clamp(-127, 127).to(torch.int8)
        qa = (a * 127).round().clamp(-127, 127).to(torch.int8)
        qr = (r / self.r_max * 255).round().clamp(0, 255).to(torch.uint8)
        return qo, qa, qr

    def _dec(self, o, a, r):
        if not self.q8:
            return o, a, r
        return o.float() * self.s + self.mu, a.float() / 127, r.float() / 255 * self.r_max

    def add(self, o, a, r):             # one episode (T, K, D), (T, A), (T,)
        o, a, r = o.to(self.dev), a.to(self.dev), r.to(self.dev)
        T, c = o.shape[0], self.chunk
        starts = list(range(0, T - c + 1, c))
        if starts[-1] + c < T:
            starts.append(T - c)        # last chunk overlaps so no step is dropped
        for s0 in starts:
            item = self._enc(o[s0:s0 + c], a[s0:s0 + c], r[s0:s0 + c])
            self.n_seen += 1
            if not self.cap or len(self.O) < self.cap:
                self.O.append(item[0]), self.A.append(item[1]), self.R.append(item[2])
                continue
            if self.mode == "fifo":
                j = self.fifo_ptr
                self.fifo_ptr = (self.fifo_ptr + 1) % self.cap
            else:
                if self.rng.random() >= self.cap / self.n_seen:
                    continue
                j = int(self.rng.integers(self.cap))
            self.O[j], self.A[j], self.R[j] = item
        self.Ot, self.At, self.Rt = torch.stack(self.O), torch.stack(self.A), torch.stack(self.R)

    def windows(self, n, L, g):
        E, T = self.Ot.shape[:2]
        e = torch.randint(0, E, (n,), device=self.dev, generator=g)
        t0 = torch.randint(0, T - L + 1, (n,), device=self.dev, generator=g)
        tt = t0[:, None] + torch.arange(L, device=self.dev)
        return self._dec(self.Ot[e[:, None], tt], self.At[e[:, None], tt], self.Rt[e[:, None], tt])


LAST_DRONE: list = []


def drone_run_episode(domain, controller, seed, steps=400, render=0, on_reward=None, **kw):
    """2D quadrotor with hidden wind (neurons/benchmarks/drone.py), same controller protocol as run_episode.
    Observation: [x/xl, y/yl, sin th, cos th, x_tgt/xl, y_tgt/yl] (no velocities, no wind). Action in [-1, 1]^2 ->
    rotor thrusts (a + 1) / 2 * max_thrust. Reward in [0, 1]: 0.5 exp(-d) + 0.5 exp(-(d / 0.25)^2), 0 when flipped.
    seed < 10000: random start / target / constant wind (training); seed >= 10000: the benchmark's evaluation course
    (4 waypoints, switching crosswind). Leaving the box clamps the drone to the wall (velocity zeroed)."""
    from neurons.benchmarks.drone import (DronePhysicsConfig, step_drone_rk4, sample_drone_init,
                                          make_drone_eval_course)
    cfg = DronePhysicsConfig()
    gen = torch.Generator().manual_seed(int(seed))
    st, tgt, wind = sample_drone_init(1, cfg, "mixed", dtype=torch.float64, generator=gen)
    course = seed >= 10_000
    if course:
        T_, W_ = make_drone_eval_course(steps, cfg.dt, include_wind=True)
        st = torch.zeros(1, 6, dtype=torch.float64)
    controller("reset", None)
    R, rs, frames, traj = 0.0, [], [], []
    for t in range(steps):
        if course:
            tgt = torch.tensor(T_[t:t + 1], dtype=torch.float64)
            wind = torch.tensor(W_[t:t + 1], dtype=torch.float64)
        obs = np.array([st[0, 0] / cfg.x_limit, st[0, 1] / cfg.y_limit, torch.sin(st[0, 4]), torch.cos(st[0, 4]),
                        tgt[0, 0] / cfg.x_limit, tgt[0, 1] / cfg.y_limit], np.float64)
        if render:
            frames.append(_draw_drone(st[0].numpy(), tgt[0].numpy(), wind[0].numpy(), cfg, render))
        controller("observe", obs)
        a = np.clip(np.asarray(controller("act", None), np.float64), -1, 1)
        u = torch.tensor((a + 1) / 2 * cfg.max_thrust, dtype=torch.float64).view(1, 2)
        st = step_drone_rk4(st, u, wind, cfg)
        for i, lim in ((0, cfg.x_limit), (1, cfg.y_limit)):
            if abs(float(st[0, i])) > lim:
                st[0, i] = float(np.sign(float(st[0, i]))) * lim
                st[0, 2 + i] = 0.0
        d = float(torch.linalg.norm(st[0, :2] - tgt[0]))
        r = (0.5 * np.exp(-d) + 0.5 * np.exp(-(d / 0.25) ** 2)) * float(torch.cos(st[0, 4]) > 0)
        traj.append((float(st[0, 0]), float(st[0, 1]), float(tgt[0, 0]), float(tgt[0, 1]), d))
        controller("commit", a)
        if on_reward is not None:
            on_reward(t, r)
        R += r
        rs.append(r)
    dists = np.array([x[4] for x in traj])
    LAST_DRONE.append({"seed": int(seed), "mean_dist": float(dists.mean()), "within_0p25": float((dists <= 0.25).mean())})
    return {"return": R, "rewards": rs, "frames": frames, "traj": traj,
            "mean_dist": float(dists.mean()), "within_0p25": float((dists <= 0.25).mean())}


def _draw_drone(s, tgt, wind, cfg, size):
    import cv2
    img = np.full((size, size, 3), 245, np.uint8)
    sc = size / (2 * cfg.x_limit + 0.4)
    def px(x, y):
        return int(size / 2 + x * sc), int(size / 2 - y * sc)
    cv2.rectangle(img, px(-cfg.x_limit, cfg.y_limit), px(cfg.x_limit, -cfg.y_limit), (180, 180, 180), 1)
    cv2.circle(img, px(*tgt), int(0.25 * sc), (80, 180, 80), 2)
    cv2.drawMarker(img, px(*tgt), (40, 140, 40), cv2.MARKER_CROSS, 12, 2)
    c = px(s[0], s[1])
    w = np.array([np.cos(s[4]), np.sin(s[4])]) * cfg.arm_length * 1.6
    l, r_ = px(s[0] - w[0], s[1] - w[1]), px(s[0] + w[0], s[1] + w[1])
    cv2.line(img, l, r_, (60, 60, 200), 4)
    for q in (l, r_):
        cv2.circle(img, q, 6, (60, 60, 200), -1)
    cv2.circle(img, c, 4, (30, 30, 30), -1)
    o = (size - 60, 50)
    cv2.arrowedLine(img, o, (int(o[0] + wind[0] * 8), int(o[1] - wind[1] * 8)), (200, 120, 40), 2, tipLength=0.3)
    cv2.putText(img, "hidden wind", (size - 110, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 120, 40), 1, cv2.LINE_AA)
    return img


def write_video(args, plan_ctrl, path, size=384):
    """Render args.video evaluation episodes (planner mean action) side by side with a running return overlay."""
    import subprocess
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    fps = int(round(1.0 / DT[args.domain]))
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{size}x{size}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                             "-crf", "20", str(path)], stdin=subprocess.PIPE)
    rets = []
    for k in range(args.video):
        r = run_episode(args.domain, plan_ctrl(), seed=args.video_seed0 + k, steps=args.steps, nominal=True, task=args.task,
                        render=size, camera=0)
        cum = np.cumsum(r["rewards"])
        for t, fr in enumerate(r["frames"]):
            img = np.ascontiguousarray(fr)
            txt = f"{args.domain} {args.task}  ep {k + 1}  t {t:3d}  return {cum[t]:6.1f}"
            cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            proc.stdin.write(img.tobytes())
        rets.append(r["return"])
        print(f"  video episode {k + 1}: return {r['return']:.1f}", flush=True)
    proc.stdin.close(), proc.wait()
    print(f"video -> {path}  returns {[round(x) for x in rets]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="walker")
    ap.add_argument("--task", default="stand")
    ap.add_argument("--model", default="Flat-GRU")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed-episodes", type=int, default=5)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--updates", type=int, default=250, help="gradient steps per model per episode")
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--filter-window", type=int, default=32)
    ap.add_argument("--nstep", type=int, default=5)
    ap.add_argument("--explore", type=float, default=0.2, help="Gaussian action noise in training episodes")
    ap.add_argument("--samples-train", type=int, default=0, help="MPPI samples in training episodes (0 = same as eval)")
    ap.add_argument("--samples-train-end", type=int, default=0,
                    help="if set, training samples ramp geometrically from --samples-train to this over the run")
    ap.add_argument("--sample-elite", action="store_true", help="training episodes execute one weight-sampled elite plan")
    ap.add_argument("--disagree", type=float, default=0.0, help="weight of the ensemble-disagreement bonus (training episodes)")
    ap.add_argument("--n-ens", type=int, default=5)
    ap.add_argument("--no-graph", action="store_true", help="plain eager updates (no CUDA graph)")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    # ---- HW chip constraints ----
    ap.add_argument("--rew-head", action="store_true", help="R2.1: reward head on prior latent (trained in WM loss) instead of r(o,a,o')")
    ap.add_argument("--v-hidden", type=int, default=0, help="R2.2: V = ReLU MLP d->Hv->1 (0 = original 512 LN+Mish)")
    ap.add_argument("--v-heads", type=int, default=2, help="number of V heads (min over targets)")
    ap.add_argument("--chip-wm", action="store_true", help="R2.4: ChipFlatGRU d=128 h=128 ReLU + soft LN")
    ap.add_argument("--wm-d", type=int, default=128)
    ap.add_argument("--pcn2-parts", type=str, default="", help="body-part split of the L1 inputs: obs ranges "
                    "'lo:hi,lo:hi,...' (one per L1 GRU), e.g. walker '0:3,3:9,9:15' = torso / right leg / left leg")
    ap.add_argument("--pcn2", type=str, default="", help="2-layer PCN world model 'n_grp,d1,d2[,hu]' (e.g. 3,48,64; hu = updater/predictor width): "
                    "L1 = n_grp GRUs splitting the latent, L2 = one GRU trained by local PC, state top-down")
    ap.add_argument("--wm-h", type=int, default=128)
    ap.add_argument("--soft-ln", type=float, default=0.03)
    ap.add_argument("--act-bits", type=int, default=0, help="gap 1: activation bits (block FP per vector, 0 = fp32)")
    ap.add_argument("--state-bits", type=int, default=0, help="GRU state/gate bits (0 = same as --act-bits)")
    ap.add_argument("--grad-bits", type=int, default=0, help="gap 1: backprop gradient bits (block FP, stochastic)")
    ap.add_argument("--vtgt-bits", type=int, default=0, help="V target network weight bits after each EMA step (0 = fp32)")
    ap.add_argument("--gru-lut", action="store_true", help="gap 2: GRU with 32-segment PWL sigmoid/tanh")
    ap.add_argument("--vel", action="store_true", help="observe joint velocities too (standard DMC state obs)")
    ap.add_argument("--actor", action="store_true", help="TD-MPC2-style actor: policy prior in MPPI, trained by "
                    "imagined rollouts through the world model + reward/V heads")
    ap.add_argument("--policy", action="store_true", help="act with the imagination-trained actor (no MPPI/top-k "
                    "planning); stochastic in training episodes, mean action in evals. Implies --actor")
    ap.add_argument("--n-pi", type=int, default=24)
    ap.add_argument("--actor-h", type=int, default=5)
    ap.add_argument("--actor-ent", type=float, default=1e-3)
    ap.add_argument("--actor-lam", type=float, default=0.0, help="lambda-return for the actor objective (Dreamer; "
                    "0 = bootstrap from V only at the last imagined step)")
    ap.add_argument("--interleave", type=int, default=0, help="learn DURING episodes: one update after every k-th "
                    "control step (replaces the between-episode updates; current episode's steps are replayable)")
    ap.add_argument("--carry", action="store_true", help="carried filtered state (assimilate/evolve incrementally) "
                    "instead of re-filtering the last 32 steps at every observation")
    ap.add_argument("--refilter", action="store_true", help="with --carry: re-filter the last 32 steps after each update")
    ap.add_argument("--greedy", default="", help="sig0,sig1[,k]: warm-start one-pass planner (train and eval); executes the mean of the top-k plans (k=1: argmax)")
    ap.add_argument("--probe", type=int, default=0, help="with --eval-ckpt: record this many episodes of (latent, true physics) for probing")
    ap.add_argument("--probe-noise", type=float, default=0.0, help="action noise during probe episodes (state diversity)")
    ap.add_argument("--video-seed0", type=int, default=20_000, help="first env seed for --video (eval episodes use 10000+)")
    ap.add_argument("--video", type=int, default=0, help="with --eval-ckpt: render this many episodes to an mp4")
    ap.add_argument("--eval-ckpt", default="", help="gap 3: load this checkpoint, evaluate --eval-grid, exit")
    ap.add_argument("--eval-grid", default="512x3,256x3,256x2,128x3,128x2,64x3,64x2",
                    help="planner samples x iters to evaluate with --eval-ckpt")
    ap.add_argument("--iters", type=int, default=4, help="R2.5: planner iterations")
    ap.add_argument("--replay-cap", type=int, default=-1, help="R1: -1 original episode replay; 0 chunked unlimited; >0 cap in steps")
    ap.add_argument("--replay-mode", default="fifo", choices=["fifo", "reservoir"])
    ap.add_argument("--replay-q8", action="store_true")
    ap.add_argument("--opt", default="adamw", choices=["adamw", "sgdm", "lion", "adamq"], help="R3 optimizer (WM+reward head and V)")
    ap.add_argument("--lr-wm", type=float, default=0.0, help="0 = default for the optimizer")
    ap.add_argument("--lr-v", type=float, default=0.0)
    ap.add_argument("--clip", default="norm", choices=["norm", "elem"], help="R3: global-norm or per-element clipping")
    ap.add_argument("--clip-elem", type=float, default=0.05)
    ap.add_argument("--v-fmt", default="fp32", choices=["fp32", "lin8", "log8"],
                    help="adamq: storage format of sqrt(2nd moment)")
    ap.add_argument("--mom-bits", type=int, default=0, help="R3: 8 = INT8 momentum (stochastic rounding)")
    ap.add_argument("--w-bits", type=int, default=0, help="R3: 16 = INT16 weights after each update (stochastic rounding)")
    ap.add_argument("--wm-bs", type=int, default=64, help="R4b: world-model batch (training lanes)")
    ap.add_argument("--v-shared", action="store_true",
                    help="R4b: V targets from latents of the world-model training pass (no separate V re-encode)")
    ap.add_argument("--v-tmin", type=int, default=16, help="R4b: first window step used for V samples (burn-in)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--wm-acc", type=int, default=0, help="with --eval-ckpt: open-loop accuracy of the WM on this many planner episodes")
    ap.add_argument("--wm-acc-h", type=int, default=30, help="open-loop rollout length for --wm-acc")
    ap.add_argument("--resume-allow", default="", help="comma list of args allowed to differ from the resumed run (e.g. horizon)")
    ap.add_argument("--resume", default="", help="continue training from a full-state file (ckpt/state_*.pt) written by a run with the same args")
    ap.add_argument("--eval-bonus", action="store_true", help="--eval-ckpt: keep the curiosity bonus on (training-episode behaviour)")
    ap.add_argument("--v-curio", action="store_true", help="V target includes the curiosity bonus (Plan2Explore-style "
                    "long-horizon novelty value); needs --disagree > 0 and --v-shared")
    ap.add_argument("--intrinsic", action="store_true", help="no task reward: store zero reward, plan on the curiosity bonus "
                    "(also in evaluation); the logged return is still the task reward, for reference")
    ap.add_argument("--init-parts", default="all", choices=["all", "wm", "wm_weights"],
                    help="with --init-ckpt: 'wm' = world model + normalizers (fresh reward head / V / actor); "
                         "'wm_weights' = world-model weights only, normalizers from this task (cross-body transfer)")
    ap.add_argument("--freeze-wm", action="store_true", help="do not update the world model (only reward head, V, ensemble learn)")
    ap.add_argument("--init-ckpt", default="", help="start training from this checkpoint's WM / reward head / V (transfer)")
    args = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    g = torch.Generator(device=dev).manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.vel and args.domain != "drone":                       # standard RL observation: + joint velocities
        import functools
        globals()["run_episode"] = functools.partial(run_episode, vel=True)
    if args.domain == "drone":
        S = {"rep": 1}
        globals()["run_episode"] = drone_run_episode
        N_ACT = 2
    else:
        S = DMC_SPECS[args.domain]
        from dm_control import suite as _suite
        N_ACT = int(_suite.load(args.domain, args.task).action_spec().shape[0])
    dt, gamma, r_max = DT[args.domain], 0.99, float(S["rep"])
    b_max = 3.0 * args.disagree if args.v_curio else 0.0     # per-step cap on the bonus inside the V target
    v_max = r_max + b_max
    Wf, n = args.filter_window, args.nstep

    # ---------------- seed episodes with random (OU) actions -> normalizer ----------------
    replay = Replay(dev)
    seed_eps = []
    if args.policy:
        args.actor = True
    pol = {"train": False}
    log = {"args": vars(args), "train": [], "evals": []}

    def record_episode(ctrl, seed, explore=0.0):
        rec = {"o": [], "a": []}

        def c(kind, x):
            if kind == "observe":
                rec["o"].append(np.asarray(x, np.float32))
            out = ctrl(kind, x)
            if kind == "act":
                if explore:
                    out = np.clip(out + explore * rng.standard_normal(out.shape), -1, 1)
                rec["a"].append(np.asarray(out, np.float32))
                return out
            return out
        r = run_episode(args.domain, c, seed=seed, steps=args.steps, nominal=True, task=args.task)
        rw = np.asarray(r["rewards"], np.float32)
        if args.intrinsic:        # curiosity only: the agent never sees the task reward (still logged as the return)
            rw = np.zeros_like(rw)
        return np.stack(rec["o"]), np.stack(rec["a"]), rw, r["return"]

    ou = {}

    def random_ctrl(kind, x):
        if kind == "reset":
            ou["a"] = np.zeros(N_ACT)
        elif kind == "act":
            ou["a"] = np.clip(0.8 * ou["a"] + 0.6 * rng.standard_normal(ou["a"].shape), -1, 1)
            return ou["a"]

    seeds_o = []
    for ep in range(args.seed_episodes):
        o, a, r, R = record_episode(random_ctrl, seed=ep)
        seeds_o.append((o, a))
        replay.add(torch.from_numpy(o), torch.from_numpy(a), torch.from_numpy(r))
        seed_eps.append((o, a, r))
        log["train"].append({"episode": ep, "return": R, "random": True})
        print(f"seed ep {ep}: random return {R:.1f}", flush=True)
    O0 = torch.from_numpy(np.stack([x[0] for x in seeds_o]))
    A0 = torch.from_numpy(np.stack([x[1] for x in seeds_o]))
    K, D, A = 1, O0.shape[-1], A0.shape[-1]
    O0 = O0.view(O0.shape[0], O0.shape[1], K, D)
    replay.Ot = replay.Ot.view(*replay.Ot.shape[:2], K, D)
    replay.O = [x.view(-1, K, D) for x in replay.O]
    fake = {"splits": {"train": {"obs": O0, "act": A0, "vis": torch.ones(*O0.shape[:3]), "valid": torch.ones(*O0.shape[:3])}},
            "dt": dt, "K": K, "D": D, "A": A}
    from neurons.wm.protocol import normalizer
    nz = {k: v.to(dev) for k, v in normalizer(fake).items()}
    nz["amu"], nz["asd"] = torch.zeros(A, device=dev), torch.full((A,), 0.6, device=dev)  # fixed action scaling
    init_ck = torch.load(args.init_ckpt, map_location=dev) if args.init_ckpt else None
    if init_ck is not None and args.init_parts != "wm_weights":   # transfer: reuse the source run's observation normalizer
        for k_ in nz:
            nz[k_] = init_ck["nz"][k_].to(dev)
    no = lambda o: (o - nz["mu"]) / nz["sd"]  # noqa: E731
    if args.replay_cap >= 0:
        replay = ChipReplay(dev, args.replay_cap, args.replay_mode, args.replay_q8, seed=args.seed)
        replay.set_q8(nz["mu"].view(1, K, D), nz["sd"].view(1, K, D), r_max)
        for (o_, a_, r_) in seed_eps:
            replay.add(torch.from_numpy(o_).view(-1, K, D), torch.from_numpy(a_), torch.from_numpy(r_))
    na = lambda a: (a - nz["amu"]) / nz["asd"]  # noqa: E731

    # ---------------- models from scratch ----------------
    if args.pcn2:
        pv_ = [int(v_) for v_ in args.pcn2.split(",")]
        wm = ChipPCN2(K, D, A, pv_[0], pv_[1], pv_[2], args.wm_h, hu=pv_[3] if len(pv_) > 3 else None,
                      parts=[tuple(int(u_) for u_ in r_.split(":")) for r_ in args.pcn2_parts.split(",")] if args.pcn2_parts else None).to(dev)
    else:
        wm = (ChipFlatGRU(K, D, A, args.wm_d, args.wm_h, args.soft_ln) if args.chip_wm else build_model(args.model, K, D, A, dt)).to(dev)
    if args.gru_lut:
        lut = LutGRUCell(wm.gru.input_size, wm.gru.hidden_size).to(dev)
        lut.load_state_dict(wm.gru.state_dict())
        wm.gru = lut
    rm = RewardModel(K * D, A).to(dev)
    _dz = wm.d if hasattr(wm, "d") else 128
    if args.v_hidden:
        vnet = nn.ModuleList([nn.Sequential(nn.Linear(_dz, args.v_hidden), nn.ReLU(), nn.Linear(args.v_hidden, 1))
                              for _ in range(args.v_heads)]).to(dev)
    else:
        vnet = nn.ModuleList([_mlp(_dz, 1) for _ in range(args.v_heads)]).to(dev)
    rhead = nn.Sequential(nn.Linear(_dz, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
    for hd in vnet:
        nn.init.zeros_(hd[-1].weight), nn.init.zeros_(hd[-1].bias)
    vtgt = copy.deepcopy(vnet).requires_grad_(False)
    # actor (TD-MPC2 / Dreamer style): pi(z) trained by short imagined rollouts through the world model, reward head
    # and V head; used as a policy prior inside MPPI (n_pi candidate trajectories)
    actor = nn.Sequential(nn.Linear(wm.d, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 2 * A)).to(dev)
    o_pi = torch.optim.Adam(actor.parameters(), lr=3e-4)
    ACTQ["a"], ACTQ["g"], ACTQ["s"] = args.act_bits, args.grad_bits, args.state_bits
    if args.act_bits or args.grad_bits:
        for m_ in (wm, rhead, vnet, vtgt):
            add_act_quant(m_)
    dz = wm.d if hasattr(wm, "d") else 128
    ens = nn.ModuleList([nn.Sequential(nn.Linear(dz + A, 256), nn.Mish(), nn.Linear(256, 256), nn.Mish(), nn.Linear(256, K * D))
                         for _ in range(args.n_ens)]).to(dev)
    o_ens = torch.optim.Adam(ens.parameters(), lr=1e-3)
    dis_stat = {"mean": 1.0}

    @torch.no_grad()
    def disagreement(z, a_n):
        zn = (z - zstat["mu"]) / zstat["sd"]
        x = torch.cat([zn, a_n], -1)
        p = torch.stack([hd(x) for hd in ens])            # (M, N, K*D)
        return p.var(0).mean(-1)

    def bonus_fn(z, a_n):
        return args.disagree * disagreement(z, a_n) / dis_stat["mean"]
    wm_params = ([] if args.freeze_wm else list(wm.parameters())) + (list(rhead.parameters()) if args.rew_head else [])
    if args.opt == "adamw":
        o_wm = torch.optim.AdamW(wm_params, lr=args.lr_wm or 3e-4, weight_decay=1e-4)
    else:
        dlr = {"sgdm": 3e-2, "lion": 3e-5, "adamq": 3e-4}[args.opt]
        kind = "adam" if args.opt == "adamq" else args.opt
        o_wm = ChipOpt(wm_params, kind, args.lr_wm or dlr, clip=args.clip_elem if args.clip == "elem" else 0.0,
                       mom_bits=args.mom_bits, w_bits=args.w_bits, wd=1e-4 if args.opt in ("lion", "adamq") else 0.0,
                       v_fmt=args.v_fmt)
    o_rm = torch.optim.AdamW(rm.parameters(), lr=3e-4, weight_decay=1e-4)
    if args.opt == "adamw":
        o_v = torch.optim.Adam(vnet.parameters(), lr=args.lr_v or 3e-4)
    else:
        dlr = {"sgdm": 3e-2, "lion": 3e-5, "adamq": 3e-4}[args.opt]
        o_v = ChipOpt(vnet.parameters(), "adam" if args.opt == "adamq" else args.opt, args.lr_v or dlr,
                      clip=10 * args.clip_elem if args.clip == "elem" else 0.0,
                      mom_bits=args.mom_bits, w_bits=args.w_bits, v_fmt=args.v_fmt)
    zstat = {"mu": None, "sd": None}
    dis_t = torch.ones((), device=dev)        # dis_stat["mean"] as a tensor for the captured graph

    class VView:                               # what ValuePlanner needs: value(z) in return units
        scale = 1.0 / (1.0 - gamma)

        @torch.no_grad()
        def sample_action(self, z):
            mu, ls = actor((z - zstat["mu"]) / zstat["sd"]).chunk(2, -1)
            return torch.tanh(mu + ls.clamp(-5, 1).exp() * torch.randn_like(mu))

        @torch.no_grad()
        def value(self, z):
            zn = (z - zstat["mu"]) / zstat["sd"]
            return torch.stack([hd(zn).squeeze(-1) for hd in vnet]).mean(0).clamp(0, v_max) * self.scale

    class ChipPlanner(ValuePlanner):
        @torch.no_grad()
        def _returns(self, acts):
            if not args.rew_head:
                return super()._returns(acts)
            N = acts.shape[0]
            st = {k: v.expand(N, *v.shape[1:]).contiguous() for k, v in self.st.items()}
            an = (acts - self.nz["amu"]) / self.nz["asd"]
            blind_o = torch.zeros(N, self.K, self.D, device=self.dev)
            blind_v = torch.zeros(N, self.K, device=self.dev)
            R = torch.zeros(N, device=self.dev)
            for h in range(self.H):
                if h > 0:
                    st, _ = self.m.assimilate(st, blind_o, blind_v)
                z_prev = self.m.feat(st)
                st, _ = self.m.evolve(st, an[:, h], self.dt)
                R = R + (self.gamma ** h) * rhead(self.m.feat(st)).squeeze(-1)
                if self.bonus is not None:   # epistemic term: ensemble disagreement on next obs from (z_h, a_h)
                    R = R + (self.gamma ** h) * self.bonus(z_prev, an[:, h])
            return R + (self.gamma ** self.H) * self.agent.value(self.m.feat(st))

    OUT.mkdir(parents=True, exist_ok=True)
    _np = lambda m: sum(p_.numel() for p_ in m.parameters())  # noqa: E731
    log["params"] = {"wm": _np(wm), "reward": _np(rhead) if args.rew_head else _np(rm), "V": _np(vnet), "V_target": _np(vnet),
                     "ensemble": _np(ens) if args.disagree > 0 else 0}
    print("params", log["params"], "total", sum(log["params"].values()), flush=True)
    ChipPlanner.greedy = tuple(float(v_) for v_ in args.greedy.split(",")) if args.greedy else None
    planner = ChipPlanner(wm, rm, fake, dev, VView(), horizon=args.horizon, n_pi=args.n_pi if args.actor else 0, n_samples=args.samples, iters=args.iters)
    planner.nz = nz

    def filter_window(obs_list, act_list):
        """State after assimilating the last observation, starting from scratch Wf steps back."""
        t = len(obs_list) - 1
        lo = max(0, t - Wf + 1)
        o = no(torch.as_tensor(np.stack(obs_list[lo:]), device=dev).view(-1, 1, K, D))
        a = na(torch.as_tensor(np.stack(act_list[lo:t]), device=dev).view(-1, 1, A)) if t > lo else None
        st = wm.init_state(1, dev)
        vis = torch.ones(1, K, device=dev)
        for i in range(o.shape[0]):
            st, _ = wm.assimilate(st, o[i], vis)
            if i < o.shape[0] - 1:
                st, _ = wm.evolve(st, a[i], dt)
        return st, o[-1]

    def plan_ctrl():
        hist = {"o": [], "a": []}

        def c(kind, x):
            if kind == "reset":
                planner.reset()
                hist["o"], hist["a"] = [], []
            elif kind == "observe":
                hist["o"].append(np.asarray(x, np.float32))
                with torch.no_grad():
                    if args.carry:
                        on = no(torch.as_tensor(hist["o"][-1], device=dev).view(1, K, D))
                        st = hist.get("st") if len(hist["o"]) > 1 else wm.init_state(1, dev)
                        st, _ = wm.assimilate(st, on, torch.ones(1, K, device=dev))
                        planner.st, planner.o_last = st, on
                    else:
                        planner.st, planner.o_last = filter_window(hist["o"], hist["a"])
            elif kind == "act":
                if args.policy:
                    with torch.no_grad():
                        mu, ls = actor((wm.feat(planner.st) - zstat["mu"]) / zstat["sd"]).chunk(2, -1)
                        if pol["train"]:
                            mu = mu + ls.clamp(-5, 1).exp() * torch.randn_like(mu)
                        return torch.tanh(mu)[0].cpu().numpy().astype(np.float64)
                return planner.act()
            elif kind == "commit":
                hist["a"].append(np.asarray(x, np.float32))
                if args.carry:
                    with torch.no_grad():
                        av = na(torch.as_tensor(hist["a"][-1], device=dev).view(1, A))
                        hist["st"], _ = wm.evolve(planner.st, av, dt)
            elif kind == "refilter":                           # after a mid-episode update: rebuild the carried state
                with torch.no_grad():
                    st, _ = filter_window(hist["o"], hist["a"][:-1])
                    av = na(torch.as_tensor(hist["a"][-1], device=dev).view(1, A))
                    hist["st"], _ = wm.evolve(st, av, dt)
        return c

    # ---------------- one update of each model ----------------
    # Everything random (window choice, blind position, prior/filtered picks) is drawn outside and copied into
    # static buffers, so the whole update (world model + reward model + V head + ensemble) can be replayed as one
    # CUDA graph. Optimizers are capturable; the latent normalizer (zstat) is updated in place outside the graph.
    C, B, Rl = 16, 24, 8
    L = C + B + Rl
    bs, bs_v, bs_r = args.wm_bs, 256, 512
    sb = {"wo": torch.zeros(bs, L + 1, K, D, device=dev), "wa": torch.zeros(bs, L + 1, A, device=dev), "wr": torch.zeros(bs, L + 1, device=dev),
          "wvis": torch.ones(bs, L, K, device=dev), "ww": torch.ones(L, device=dev),
          "ro": torch.zeros(bs_r, 2, K, D, device=dev), "ra": torch.zeros(bs_r, 2, A, device=dev), "rr": torch.zeros(bs_r, 2, device=dev),
          "vo": torch.zeros(bs_v, Wf + n, K, D, device=dev), "va": torch.zeros(bs_v, Wf + n, A, device=dev),
          "vr": torch.zeros(bs_v, Wf + n, device=dev), "pick2": torch.zeros(bs_v, 1, device=dev), "picke": torch.zeros(bs_v, 1, device=dev)}
    zstat["mu"], zstat["sd"] = torch.zeros(dz, device=dev), torch.ones(dz, device=dev)
    zb = {"mu": torch.zeros(dz, device=dev), "sd": torch.ones(dz, device=dev), "dis": torch.ones((), device=dev)}
    for p_ in actor.parameters():
        p_.grad = torch.zeros_like(p_)
    for opt in (o_wm, o_rm, o_v, o_ens, o_pi):
        for gr in opt.param_groups:
            gr["capturable"] = True
    disc = gamma ** torch.arange(n, device=dev, dtype=torch.float32)

    def fill_batch():
        o, a, r = replay.windows(bs, L + 1, g)
        sb["wo"].copy_(no(o)), sb["wa"].copy_(na(a)), sb["wr"].copy_(r)
        b0 = int(torch.randint(C // 2, C + 1, (1,)))
        sb["wvis"].fill_(1.0), sb["wvis"][:, b0:b0 + B].fill_(0.0)
        sb["ww"].fill_(1.0), sb["ww"][b0 - 1:b0 + B - 1].fill_(2.5)
        o, a, r = replay.windows(bs_r, 2, g)
        sb["ro"].copy_(no(o)), sb["ra"].copy_(na(a)), sb["rr"].copy_(r)
        o, a, r = replay.windows(bs_v, Wf + n, g)
        sb["vo"].copy_(no(o)), sb["va"].copy_(na(a)), sb["vr"].copy_(r)
        sb["pick2"].copy_((torch.rand(bs_v, 1, device=dev, generator=g) < 0.5).float())
        sb["picke"].copy_((torch.rand(bs_v, 1, device=dev, generator=g) < 0.5).float())

    def step_fn():
        # world model: windowed open-loop loss
        if args.rew_head:
            st = wm.init_state(bs, dev)
            preds, rh, aux, feats = [], [], 0.0, []
            for t in range(L):
                st, a1 = wm.assimilate(st, sb["wo"][:, t], sb["wvis"][:, t])
                feats.append(wm.feat(st))
                st, a2 = wm.evolve(st, sb["wa"][:, t], dt)
                preds.append(wm.predict(st))
                rh.append(rhead(wm.feat(st)).squeeze(-1))
                aux = aux + a1 + a2
            pred, aux = torch.stack(preds, 1), aux / L
            wfeats = torch.stack(feats, 1)
            l_rew = ((torch.stack(rh, 1) - sb["wr"][:, :L]) ** 2).mean()
        else:
            pred, wfeats, aux = wm.forward_sequence(sb["wo"][:, :L], sb["wvis"], sb["wa"][:, :L], dt, return_feats=True)
            l_rew = 0.0
        w = sb["ww"]
        lw = (((pred - sb["wo"][:, 1:]) ** 2).mean((-1, -2)) * w).sum() / (w.sum() * bs) + aux + l_rew
        lw.backward()
        if args.clip == "norm":
            torch.nn.utils.clip_grad_norm_(list(wm.parameters()) + (list(rhead.parameters()) if args.rew_head else []), 1.0, foreach=True)
        o_wm.step()
        # reward model
        ro = sb["ro"].flatten(2)
        if args.rew_head:
            lr_ = l_rew if torch.is_tensor(l_rew) else torch.zeros((), device=dev)
        else:
            lr_ = ((rm(ro[:, 0], sb["ra"][:, 0], ro[:, 1]) - sb["rr"][:, 0]) ** 2).mean()
            lr_.backward()
            o_rm.step()
        # V head on latents from the current world model (burn-in Wf steps, n-step target)
        if args.v_shared:
            # R4b: reuse the world-model pass. z_t = state after step t's assimilate (filtered, or prior inside the
            # blind span, which is what the planner bootstraps from); pairs (t, t+n) with t >= v_tmin.
            with torch.no_grad():
                Z = wfeats.detach()
                T0, T1 = args.v_tmin, L - 1 - n
                z = Z[:, T0:T1 + 1].reshape(-1, Z.shape[-1])
                z2 = Z[:, T0 + n:T1 + n + 1].reshape(-1, Z.shape[-1])
                idx = torch.arange(T0, T1 + 1, device=dev)
                rr = sb["wr"][:, idx[:, None] + torch.arange(n, device=dev)]        # (bs, T, n)
                if args.v_curio:          # intrinsic reward on (z_t, a_t), same as the planner's bonus
                    Zb = Z[:, :L - 1]
                    xb = torch.cat([(Zb - zstat["mu"]) / zstat["sd"], sb["wa"][:, :L - 1]], -1)
                    bb = (args.disagree * torch.stack([hd(xb) for hd in ens]).var(0).mean(-1) / dis_t).clamp(max=b_max)
                    rr = rr + bb[:, idx[:, None] + torch.arange(n, device=dev)]
                rs = (rr * disc).sum(-1).reshape(-1)
                zb["mu"].copy_(z.mean(0)), zb["sd"].copy_(z.std(0) + 1e-3)
                zn, z2n = (z - zstat["mu"]) / zstat["sd"], (z2 - zstat["mu"]) / zstat["sd"]
                vt = torch.stack([hd(z2n).squeeze(-1) for hd in vtgt]).min(0).values.clamp(0, v_max)
                y = (1 - gamma) * rs + gamma ** n * vt
            zs = {"f": z, "p": z}
        else:
          with torch.no_grad():
            st = wm.init_state(bs_v, dev)
            visv = torch.ones(bs_v, K, device=dev)
            zs = {}
            for t in range(Wf + n):
                if t == Wf - 1:
                    zs["p"] = wm.feat(st)
                if t == Wf - 1 + n:
                    zs["prior2"] = wm.feat(st)
                st, _ = wm.assimilate(st, sb["vo"][:, t], visv)
                if t == Wf - 1:
                    zs["f"] = wm.feat(st)
                if t == Wf - 1 + n:
                    zs["f2"] = wm.feat(st)
                st, _ = wm.evolve(st, sb["va"][:, t], dt)
            z = zs["f"]
            zb["mu"].copy_(z.mean(0)), zb["sd"].copy_(z.std(0) + 1e-3)
            z2 = torch.lerp(zs["f2"], zs["prior2"], sb["pick2"])   # planner bootstraps from prior states too
            zn, z2n = (z - zstat["mu"]) / zstat["sd"], (z2 - zstat["mu"]) / zstat["sd"]
            rs = (sb["vr"][:, Wf - 1:Wf - 1 + n] * disc).sum(-1)
            vt = torch.stack([hd(z2n).squeeze(-1) for hd in vtgt]).min(0).values.clamp(0, r_max)
            y = (1 - gamma) * rs + gamma ** n * vt
        v = torch.stack([hd(zn).squeeze(-1) for hd in vnet])
        lv = ((v - y) ** 2).mean()
        lv.backward()
        if args.clip == "norm":
            torch.nn.utils.clip_grad_norm_(vnet.parameters(), 10.0, foreach=True)
        o_v.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(vtgt.parameters()), list(vnet.parameters()), 0.005)
            if args.vtgt_bits:                    # V target copy stored in INT, stochastic rounding
                for p_ in vtgt.parameters():
                    p_.copy_(_pow2_quant(p_, args.vtgt_bits))
        if args.disagree > 0:
            with torch.no_grad():
                if "p" in zs and "f2" in zs:
                    ze = torch.lerp(zs["f"], zs["p"], sb["picke"])
                    xe = torch.cat([(ze - zstat["mu"]) / zstat["sd"], sb["va"][:, Wf - 1]], -1)
                    ye = sb["vo"][:, Wf].flatten(1)
                else:                              # v_shared: (z_t, a_t) -> o_{t+1} from the world-model windows
                    Zw = wfeats.detach()[:, :L - 1]
                    xe = torch.cat([(Zw - zstat["mu"]) / zstat["sd"], sb["wa"][:, :L - 1]], -1).reshape(-1, Zw.shape[-1] + A)
                    ye = sb["wo"][:, 1:L].reshape(xe.shape[0], -1)
            m = xe.shape[0] // args.n_ens
            le = sum(((hd(xe[i * m:(i + 1) * m]) - ye[i * m:(i + 1) * m]) ** 2).mean() for i, hd in enumerate(ens))
            le.backward()
            o_ens.step()
            with torch.no_grad():
                zb["dis"].copy_(torch.stack([hd(xe) for hd in ens]).var(0).mean())
        if args.actor:
            st_ = {"x": z.detach()}
            J, ent, rs_, vs_ = 0.0, 0.0, [], []
            for h in range(args.actor_h):
                if h > 0 and args.policy:        # same imagination as the planner: blind assimilate between steps
                    nb = st_["x"].shape[0]
                    st_, _ = wm.assimilate(st_, torch.zeros(nb, K, D, device=dev), torch.zeros(nb, K, device=dev))
                mu, ls = actor((st_["x"] - zstat["mu"]) / zstat["sd"]).chunk(2, -1)
                ls = ls.clamp(-5, 1)
                a_ = torch.tanh(mu + ls.exp() * torch.randn_like(mu))
                ent = ent + ls.sum(-1)
                an_ = (a_ - nz["amu"]) / nz["asd"]
                r_h = 0.0
                if args.policy and args.disagree > 0:   # differentiable curiosity bonus (Plan2Explore)
                    xb_ = torch.cat([(st_["x"] - zstat["mu"]) / zstat["sd"], an_], -1)
                    r_h = args.disagree * torch.stack([hd(xb_) for hd in ens]).var(0).mean(-1) / dis_t
                st_, _ = wm.evolve(st_, an_, dt)
                r_h = r_h + rhead(wm.feat(st_)).squeeze(-1)
                J = J + gamma ** h * r_h
                if args.actor_lam > 0:
                    zh_ = (wm.feat(st_) - zstat["mu"]) / zstat["sd"]
                    rs_.append(r_h), vs_.append(torch.stack([hd(zh_).squeeze(-1) for hd in vnet]).mean(0))
            if args.actor_lam > 0:                 # G_h = (1-g) r_h + g [(1-lam) V_{h+1} + lam G_{h+1}],  G_H = V_H
                G = vs_[-1]
                for h in reversed(range(args.actor_h)):
                    nxt = G if h == args.actor_h - 1 else (1 - args.actor_lam) * vs_[h] + args.actor_lam * G
                    G = (1 - gamma) * rs_[h] + gamma * nxt
                J = G
            else:
                zH = (wm.feat(st_) - zstat["mu"]) / zstat["sd"]
                vH = torch.stack([hd(zH).squeeze(-1) for hd in vnet]).mean(0)
                J = (1 - gamma) * J + gamma ** args.actor_h * vH
            lpi = -J.mean() - args.actor_ent * ent.mean()
            gr = torch.autograd.grad(lpi, list(actor.parameters()))
            for p_, g_ in zip(actor.parameters(), gr):
                p_.grad.copy_(g_)
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0, foreach=True)
            o_pi.step()
        return torch.stack([lw.detach(), lr_.detach(), lv.detach(), v.detach().mean() / (1 - gamma)])

    def zero_all():
        for opt in (o_wm, o_rm, o_v, o_ens):
            opt.zero_grad(set_to_none=False)
        for p_ in list(rhead.parameters()) + (list(wm.parameters()) if args.freeze_wm else []):
            if p_.grad is not None:
                p_.grad.zero_()

    graph = {"g": None, "out": None, "n": 0}

    def update():
        fill_batch()
        dis_t.fill_(max(dis_stat["mean"], 1e-6))
        if args.no_graph:
            zero_all()
            out = step_fn()
        else:
            if graph["g"] is None:
                capture()
            graph["g"].replay()
            out = graph["out"]
        graph["n"] += 1
        return post_update(out)

    def capture():                                      # warm up on a side stream, then capture
        for p_ in list(wm.parameters()) + list(rm.parameters()) + list(vnet.parameters()) + list(ens.parameters()) + list(rhead.parameters()) + list(actor.parameters()):
            p_.grad = torch.zeros_like(p_)
        s_ = torch.cuda.Stream()
        s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            for _ in range(3):
                zero_all()
                step_fn()
        torch.cuda.current_stream().wait_stream(s_)
        graph["g"] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph["g"]):
            zero_all()
            graph["out"] = step_fn()

    def post_update(out):
        if graph["n"] == 1 or graph["n"] % 20 == 0:   # latent normalizer + disagreement scale, in place
            if graph["n"] == 1:
                if init_ck is None or args.init_parts == "wm_weights":
                    zstat["mu"].copy_(zb["mu"]), zstat["sd"].copy_(zb["sd"])
                dis_stat["mean"] = float(zb["dis"])
            else:
                zstat["mu"].lerp_(zb["mu"], 0.05), zstat["sd"].lerp_(zb["sd"], 0.05)
                dis_stat["mean"] = 0.8 * dis_stat["mean"] + 0.2 * max(float(zb["dis"]), 1e-6)
        return out

    def evaluate(ep):
        rets = []
        if args.intrinsic:
            planner.bonus = bonus_fn
        for s in range(args.n_eval):
            _, _, _, R = record_episode(plan_ctrl(), seed=10_000 + s)
            rets.append(R)
        planner.bonus = None
        log["evals"].append({"episode": ep, "returns": rets})
        if args.domain == "drone":
            dd = LAST_DRONE[-args.n_eval:]
            log["evals"][-1]["course"] = dd
            print(f"  == drone course: mean distance {np.mean([d['mean_dist'] for d in dd]):.3f} m, within 0.25 m "
                  f"{np.mean([d['within_0p25'] for d in dd]):.2f}  (PCN reference 0.727 m / 0.22)", flush=True)
        print(f"  == eval after {ep} episodes: return {np.mean(rets):6.1f} ± {np.std(rets):5.1f}  {[round(x) for x in rets]}", flush=True)

    if args.eval_ckpt:
        ck = torch.load(args.eval_ckpt, map_location=dev)
        wm.load_state_dict(ck["wm"]), rhead.load_state_dict(ck["rhead"]), vnet.load_state_dict(ck["v"])
        if "actor" in ck:
            actor.load_state_dict(ck["actor"])
        for k_ in nz:
            nz[k_] = ck["nz"][k_]
        zstat["mu"], zstat["sd"] = ck["zstat"]["mu"].to(dev), ck["zstat"]["sd"].to(dev)
        if "ens" in ck:
            ens.load_state_dict(ck["ens"]), dis_stat.update(ck["dis_stat"])
        eval_bonus = bonus_fn if (args.intrinsic or args.eval_bonus) else None
        res = {}
        for cell in (args.eval_grid.split(",") if args.eval_grid else []):
            N_, it_ = (int(v_) for v_ in cell.split("x"))
            planner.N, planner.iters, planner.sample_elite, planner.bonus = N_, it_, False, eval_bonus
            t0 = time.time()
            eps_ = [record_episode(plan_ctrl(), seed=10_000 + s_) for s_ in range(args.n_eval)]
            rets = [e_[3] for e_ in eps_]
            jit = np.mean([np.abs(np.diff(e_[1], axis=0)).mean() for e_ in eps_])
            res[cell] = rets
            print(f"  N {N_:4d} iters {it_}: return {np.mean(rets):6.1f} ± {np.std(rets):5.1f}  "
                  f"{[round(x) for x in rets]}  jitter {jit:.3f}  ({time.time()-t0:.0f}s)", flush=True)
        if args.wm_acc:   # open-loop accuracy: filter to t0, then roll the WM forward on the executed actions
            from neurons.wm.control import make_env as _mkenv
            _env = _mkenv(args.domain, 0, args.task)[0]
            _m = _env.physics.model
            names = []
            for j in range(_m.njnt):
                nm_ = _m.id2name(j, "joint")
                if nm_ in DMC_SPECS[args.domain]["excl"] or _m.jnt_type[j] not in (2, 3):
                    continue
                names += [nm_ + ".sin", nm_ + ".cos"] if _m.jnt_type[j] == 3 else [nm_]
            planner.N, planner.iters, planner.sample_elite, planner.bonus = args.samples, args.iters, False, None
            Hm, PO, TO, LO, PR, TR, OBS_LAST = args.wm_acc_h, [], [], [], [], [], []
            for k in range(args.wm_acc):
                o_, a_, r_, R_ = record_episode(plan_ctrl(), seed=20_000 + k)
                print(f"  wm-acc episode {k}: return {R_:.1f}", flush=True)
                on_ = no(torch.as_tensor(o_, device=dev).view(-1, K * D))
                an_ = na(torch.as_tensor(a_, device=dev))
                with torch.no_grad():
                    for t0 in range(Wf, len(a_) - Hm, 4):
                        st_, _ = filter_window(list(o_[:t0 + 1]), list(a_[:t0]))
                        po, pr = [], []
                        for h_ in range(Hm):
                            st_, _ = wm.evolve(st_, an_[t0 + h_].view(1, A), dt)
                            po.append(wm.predict(st_).view(-1)), pr.append(rhead(wm.feat(st_)).view(()))
                        PO.append(torch.stack(po)), TO.append(on_[t0 + 1:t0 + 1 + Hm]), LO.append(on_[t0].expand(Hm, -1))
                        PR.append(torch.stack(pr)), TR.append(torch.as_tensor(r_[t0:t0 + Hm], device=dev))
            PO, TO, LO, PR, TR = (torch.stack(x_).cpu().numpy() for x_ in (PO, TO, LO, PR, TR))
            var_o = TO.reshape(-1, TO.shape[-1]).var(0) + 1e-8
            r2 = 1 - ((PO - TO) ** 2).mean(0) / var_o            # (H, dims)
            r2_last = 1 - ((LO - TO) ** 2).mean(0) / var_o       # "nothing moves" baseline
            r2_r = 1 - ((PR - TR) ** 2).mean(0) / (TR.var() + 1e-8)
            hs = [h_ for h_ in (1, 2, 4, 8, 16, 30) if h_ <= Hm]
            print(f"  {len(PO)} rollouts.  R^2 by steps ahead (model / copy-last-obs baseline):")
            print("  " + "dim".ljust(18) + "".join(f"h={h_:<12d}" for h_ in hs))
            for i_, nm_ in enumerate(names):
                print("  " + nm_.ljust(18) + "".join(f"{r2[h_-1, i_]:5.2f}/{r2_last[h_-1, i_]:5.2f}   " for h_ in hs))
            print("  " + "ALL obs".ljust(18) + "".join(f"{r2[h_-1].mean():5.2f}/{r2_last[h_-1].mean():5.2f}   " for h_ in hs))
            print("  " + "reward".ljust(18) + "".join(f"{r2_r[h_-1]:5.2f}         " for h_ in hs))
            g8 = 0.99 ** np.arange(args.horizon)
            pR, tR = (PR[:, :args.horizon] * g8).sum(1), (TR[:, :args.horizon] * g8).sum(1)
            print(f"  {args.horizon}-step discounted return: predicted {pR.mean():.2f} vs actual {tR.mean():.2f}  "
                  f"(bias {pR.mean() - tR.mean():+.2f}, corr {np.corrcoef(pR, tR)[0, 1]:.2f}, R^2 {1 - ((pR - tR) ** 2).mean() / tR.var():.2f})")
            np.savez(OUT / f"wmacc{args.tag}.npz", PO=PO, TO=TO, PR=PR, TR=TR, names=np.array(names))
        if args.probe:
            import neurons.wm.control as _ctl
            env_box, mk = {}, _ctl.make_env

            def _mk(*a_, **k_):
                out = mk(*a_, **k_)
                env_box["env"] = out[0]
                return out
            _ctl.make_env = _mk

            def phys_now():
                ph = env_box["env"].physics
                if args.domain == "walker":
                    return [ph.horizontal_velocity(), ph.torso_height(), ph.torso_upright()]
                if args.domain == "cheetah":
                    return [ph.speed(), float(ph.named.data.qpos["rootz"]), float(ph.named.data.qpos["rooty"])]
                if args.domain == "quadruped":
                    return [ph.torso_velocity()[0], float(ph.named.data.qpos["root"][2]), ph.torso_upright()]
                return [0.0, 0.0, 0.0]
            planner.N, planner.iters, planner.sample_elite, planner.bonus = args.samples, args.iters, False, None
            P = {"z": [], "zpost": [], "rhat": [], "v": [], "phys": [], "r": [], "o": [], "ep": []}
            for k in range(args.probe):
                base, rec = plan_ctrl(), {}
                rng_p = np.random.default_rng(k)

                def c(kind, x):
                    if kind == "observe":
                        out = base(kind, x)
                        rec["phys"] = phys_now()
                        P["o"].append(np.asarray(x, np.float32)), P["ep"].append(k)
                        P["zpost"].append(wm.feat(planner.st)[0].cpu().numpy())
                        return out
                    if kind == "act":
                        a_ = base(kind, x)
                        if args.probe_noise:
                            a_ = np.clip(a_ + args.probe_noise * rng_p.standard_normal(a_.shape), -1, 1).astype(np.float32)
                        with torch.no_grad():
                            av = na(torch.as_tensor(a_, device=dev).view(1, A))
                            st2, _ = wm.evolve(planner.st, av, dt)
                            f2 = wm.feat(st2)
                            P["z"].append(f2[0].cpu().numpy())
                            P["rhat"].append(float(rhead(f2)))
                            P["v"].append(float(planner.agent.value(f2)))
                        P["phys"].append(rec["phys"])
                        return a_
                    return base(kind, x)
                res = run_episode(args.domain, c, seed=30_000 + k, steps=args.steps, nominal=True, task=args.task)
                P["r"] += list(res["rewards"])
                print(f"  probe episode {k}: return {res['return']:.1f}", flush=True)
            _ctl.make_env = mk
            np.savez(OUT / f"probe{args.tag}.npz", **{k_: np.asarray(v_) for k_, v_ in P.items()})
            print("probe ->", OUT / f"probe{args.tag}.npz")
        if args.video:
            planner.N, planner.iters, planner.sample_elite, planner.bonus = args.samples, args.iters, False, eval_bonus
            write_video(args, plan_ctrl, OUT / "videos" / f"{args.domain}_{args.task}{args.tag}.mp4")
        (OUT / f"planner_grid{args.tag}.json").write_text(json.dumps({"ckpt": args.eval_ckpt, "returns": res}, indent=1))
        return

    def interleaved_episode(ep, n_tr):
        """Act with learning interleaved: after every k-th control step (action sent, reward received) one update,
        windows may come from the current episode's completed steps."""
        st = {"info": None, "o": [], "a": []}
        replay.begin_partial()
        ctrl = plan_ctrl()

        def c(kind, x):
            if kind == "observe":
                st["o"].append(np.asarray(x, np.float32))
            out = ctrl(kind, x)
            if kind == "act":
                st["a"].append(np.asarray(out, np.float32))
            return out

        def on_reward(t, r_):
            replay.push(torch.as_tensor(st["o"][t], device=dev), torch.as_tensor(st["a"][t], device=dev), r_)
            if (t + 1) % args.interleave == 0:
                st["info"] = update()
                if args.carry and args.refilter:
                    ctrl("refilter", None)
        res = run_episode(args.domain, c, seed=ep, steps=args.steps, nominal=True, task=args.task, on_reward=on_reward)
        return {"info": st["info"], "_ep": (np.stack(st["o"]), np.stack(st["a"]), np.asarray(res["rewards"], np.float32),
                                            res["return"])}

    # ---------------- full training state (for --resume) ----------------
    mods = {"wm": wm, "rm": rm, "rhead": rhead, "v": vnet, "vtgt": vtgt, "actor": actor, "ens": ens}
    opts = {"o_wm": o_wm, "o_rm": o_rm, "o_v": o_v, "o_ens": o_ens, "o_pi": o_pi}
    state_path = OUT / "ckpt" / f"state_{args.domain}_{args.task}{args.tag}.pt"

    def save_state(next_ep):
        rp = {"O": replay.O, "A": replay.A, "R": replay.R}
        if isinstance(replay, ChipReplay):
            rp.update(n_seen=replay.n_seen, fifo_ptr=replay.fifo_ptr, rng=replay.rng.bit_generator.state)
        st_ = {"next_ep": next_ep, "args": vars(args), "log": log,
               "mods": {k_: m_.state_dict() for k_, m_ in mods.items()},
               "opts": {k_: o_.state_dict() for k_, o_ in opts.items()},
               "nz": nz, "zstat": zstat, "dis_stat": dict(dis_stat), "graph_n": graph["n"], "replay": rp,
               "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(dev), "g": g.get_state(),
                       "np": rng.bit_generator.state, "planner_g": planner.g.get_state()}}
        tmp = state_path.with_suffix(".tmp")
        torch.save(st_, tmp)
        tmp.replace(state_path)

    def load_state(path):
        S_ = torch.load(path, map_location=dev, weights_only=False)
        diff = {k_: (S_["args"].get(k_), v_) for k_, v_ in vars(args).items()
                if k_ not in ("episodes", "resume", "tag", "resume_allow") + tuple(args.resume_allow.split(","))
                and S_["args"].get(k_, ap.get_default(k_)) != v_}
        if diff:
            raise SystemExit(f"--resume: args differ from the saved run: {diff}")
        rp = S_["replay"]
        replay.O, replay.A, replay.R = list(rp["O"]), list(rp["A"]), list(rp["R"])
        replay.Ot, replay.At, replay.Rt = torch.stack(replay.O), torch.stack(replay.A), torch.stack(replay.R)
        if isinstance(replay, ChipReplay):
            replay.n_seen, replay.fifo_ptr = rp["n_seen"], rp["fifo_ptr"]
            replay.rng.bit_generator.state = rp["rng"]
        if not args.no_graph:      # build the CUDA graph first (its warm-up steps touch the weights) ...
            fill_batch()
            capture()
        for k_, m_ in mods.items():   # ... then overwrite weights and optimizer state in place
            m_.load_state_dict(S_["mods"][k_])
        for k_, o_ in opts.items():
            sd_ = S_["opts"][k_]
            params = [p_ for gr in o_.param_groups for p_ in gr["params"]]
            for i_, p_ in enumerate(params):
                saved = sd_["state"].get(i_)
                if saved is None:
                    continue
                cur = o_.state[p_]
                for kk, vv in saved.items():
                    if kk in cur and torch.is_tensor(cur[kk]):
                        cur[kk].copy_(vv)
                    else:
                        cur[kk] = vv.to(dev) if torch.is_tensor(vv) else vv
        for k_ in nz:
            nz[k_].copy_(S_["nz"][k_])
        zstat["mu"].copy_(S_["zstat"]["mu"]), zstat["sd"].copy_(S_["zstat"]["sd"])
        dis_stat.update(S_["dis_stat"])
        graph["n"] = S_["graph_n"]
        torch.set_rng_state(S_["rng"]["torch"].cpu()), torch.cuda.set_rng_state(S_["rng"]["cuda"].cpu(), dev)
        g.set_state(S_["rng"]["g"].cpu()), planner.g.set_state(S_["rng"]["planner_g"].cpu())
        rng.bit_generator.state = S_["rng"]["np"]
        log.clear(), log.update(S_["log"])
        log["args"] = vars(args)
        print(f"resumed from {path} at episode {S_['next_ep']}", flush=True)
        return S_["next_ep"]

    if init_ck is not None:
        wm.load_state_dict(init_ck["wm"])
        if args.init_parts == "all":
            rhead.load_state_dict(init_ck["rhead"]), vnet.load_state_dict(init_ck["v"]), vtgt.load_state_dict(init_ck["v"])
        if args.init_parts == "all" and "actor" in init_ck:
            actor.load_state_dict(init_ck["actor"])
        if args.init_parts != "wm_weights":
            zstat["mu"].copy_(init_ck["zstat"]["mu"].to(dev)), zstat["sd"].copy_(init_ck["zstat"]["sd"].to(dev))
        print(f"init from {args.init_ckpt} (parts: {args.init_parts}, freeze wm: {args.freeze_wm})", flush=True)
    start_ep = args.seed_episodes
    if args.resume:
        start_ep = load_state(args.resume)
    else:   # warm up on seed data
        t0 = time.time()
        for _ in range(args.updates * args.seed_episodes):
            info = update()
        info = info.tolist()
        print(f"warm-up updates done ({time.time()-t0:.0f}s): wm {info[0]:.3f} rm {info[1]:.4f} V {info[3]:.1f}", flush=True)

    for ep in range(start_ep, args.episodes):
        t0 = time.time()
        n_tr = args.samples_train or args.samples
        if args.samples_train_end:
            f = (ep - args.seed_episodes) / max(1, args.episodes - 1 - args.seed_episodes)
            n_tr = int(round(n_tr * (args.samples_train_end / n_tr) ** f))
        planner.N = n_tr
        planner.sample_elite = args.sample_elite
        planner.bonus = bonus_fn if args.disagree > 0 else None
        if args.interleave:
            info = interleaved_episode(ep, n_tr)
            o, a, r, R = info.pop("_ep")
            planner.N, planner.sample_elite, planner.bonus = args.samples, False, None
            replay.add(torch.from_numpy(o).view(-1, K, D), torch.from_numpy(a), torch.from_numpy(r))
            replay.cur_len = 0
            t1 = time.time()
            info = info["info"].tolist()
        else:
            pol["train"] = True
            o, a, r, R = record_episode(plan_ctrl(), seed=ep, explore=args.explore)
            pol["train"] = False
            planner.N, planner.sample_elite, planner.bonus = args.samples, False, None
            replay.add(torch.from_numpy(o).view(-1, K, D), torch.from_numpy(a), torch.from_numpy(r))
            t1 = time.time()
            for _ in range(args.updates):
                info = update()
            info = info.tolist()
        log["train"].append({"episode": ep, "return": R, "wm_loss": info[0], "rm_loss": info[1], "v_loss": info[2], "V": info[3]})
        print(f"ep {ep:4d}: return {R:6.1f}  wm {info[0]:.3f}  rm {info[1]:.4f}  V {info[3]:6.1f}  dis {dis_stat['mean']:.4f}  N {n_tr}  "
              f"(act {t1-t0:.0f}s, learn {time.time()-t1:.0f}s)", flush=True)
        if (ep + 1) % args.eval_every == 0:
            evaluate(ep + 1)
            path = OUT / f"scratch_rl_{args.domain}_{args.task}{args.tag}.json"
            path.write_text(json.dumps(log, indent=1))
            (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
            torch.save({"wm": wm.state_dict(), "rm": rm.state_dict(), "rhead": rhead.state_dict(), "v": vnet.state_dict(),
                        "nz": nz, "zstat": zstat, "episode": ep + 1, "actor": actor.state_dict(), "ens": ens.state_dict(), "dis_stat": dict(dis_stat)},
                       OUT / "ckpt" / f"scratch_rl_{args.domain}_{args.task}{args.tag}.pt")
            save_state(ep + 1)
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    torch.save({"wm": wm.state_dict(), "rm": rm.state_dict(), "rhead": rhead.state_dict(), "v": vnet.state_dict(), "nz": nz, "zstat": zstat, "actor": actor.state_dict(),
                "ens": ens.state_dict(), "dis_stat": dict(dis_stat)},
               OUT / "ckpt" / f"scratch_rl_{args.domain}_{args.task}{args.tag}.pt")
    print("done")


if __name__ == "__main__":
    main()
