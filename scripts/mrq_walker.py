#!/usr/bin/env python3
"""MR.Q-style agent (Fujimoto et al. 2025, "Towards General-Purpose Model-Free RL") on the same DMC env as
scripts/hw_chip_rl.py: nominal physics, action repeat 2, 250 control steps / episode, positions-only obs.

Encoder f(history) -> z_s, g(z_s, a) -> z_sa. Encoder is trained ONLY by model losses from z_sa through LINEAR
heads (next z_s from a target encoder, two-hot reward), unrolled H steps in latent space. A TD3-style critic
Q(z_sa) and deterministic actor pi(z_s) are trained on real replay transitions (n-step TD, hard target updates).
No planning, no imagination.

Partial observability (no velocities): the encoder sees a window of the last K (obs, prev action) pairs:
    --enc stack : MLP over the flattened window (K=4 default)
    --enc gru   : GRU over the window from a zero state (K=16 default), like the planner's filter window
    --vel       : also observe joint velocities (full-state reference; use with --enc stack --K 1)

    MUJOCO_GL=egl python scripts/mrq_walker.py --enc gru --tag gru_s0 --seed 0
Deviations from the paper (from memory): uniform replay (no LAP), no termination head (walker never terminates).
"""
from __future__ import annotations

import argparse
import copy
import functools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from neurons.wm.control import run_episode  # noqa: E402

OUT = ROOT / "outputs" / "mrq_walker"


def avg_l1(x, eps=1e-8):
    return x / x.abs().mean(-1, keepdim=True).clamp_min(eps)


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ELU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class RSSM(nn.Module):
    """Dreamer-style RSSM: h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}]), prior p(z_t|h_t), posterior q(z_t|h_t, o_t),
    z = cls x cat one-hot categoricals (straight-through, 1% unimix). Optional decoder o_t <- [h_t, z_t]."""

    def __init__(self, D, A, deter=256, cls=16, cat=16, h=256):
        super().__init__()
        self.D, self.deter, self.cls, self.cat = D, deter, cls, cat
        self.emb = nn.Sequential(nn.Linear(D, h), nn.LayerNorm(h), nn.ELU())
        self.inp = nn.Sequential(nn.Linear(cls * cat + A, h), nn.LayerNorm(h), nn.ELU())
        self.cell = nn.GRUCell(h, deter)
        self.prior = mlp(deter, h, cls * cat, 1)
        self.post = mlp(deter + h, h, cls * cat, 1)
        self.dec = mlp(deter + cls * cat, h, D, 1)
        self.out_dim = deter + cls * cat

    def _probs(self, logits):
        p = logits.view(*logits.shape[:-1], self.cls, self.cat).softmax(-1)
        return 0.99 * p + 0.01 / self.cat

    def _sample(self, p):
        idx = torch.multinomial(p.reshape(-1, self.cat), 1).view(*p.shape[:-1])
        oh = F.one_hot(idx, self.cat).float()
        return (oh + p - p.detach()).flatten(-2)

    def forward(self, w, aux=False, free=1.0):
        B, K, _ = w.shape
        o, a = w[..., :self.D], w[..., self.D:]
        e = self.emb(o)
        h = w.new_zeros(B, self.deter)
        z = w.new_zeros(B, self.cls * self.cat)
        feats, pri, pos = [], [], []
        for t in range(K):
            h = self.cell(self.inp(torch.cat([z, a[:, t]], -1)), h)
            qp = self._probs(self.post(torch.cat([h, e[:, t]], -1)))
            z = self._sample(qp)
            if aux:
                feats.append(torch.cat([h, z], -1)); pos.append(qp); pri.append(self._probs(self.prior(h)))
        feat = torch.cat([h, z], -1)
        if not aux:
            return feat, None
        Fs, Q, P = torch.stack(feats, 1), torch.stack(pos, 1), torch.stack(pri, 1)

        def kl(p, q):
            return (p * (p.log() - q.log())).sum(-1).sum(-1)          # sum over cat, then classes
        dyn = kl(Q.detach(), P).clamp_min(free).mean()
        rep = kl(Q, P.detach()).clamp_min(free).mean()
        rec = F.mse_loss(self.dec(Fs), o)
        return feat, {"dyn_kl": dyn, "rep_kl": rep, "rec": rec}


class Encoder(nn.Module):
    def __init__(self, D, A, K, kind, zs=512, za=256, zsa=512, h=512, gru=256, nbins=65):
        super().__init__()
        self.kind, self.K, self.zs_dim = kind, K, zs
        if kind == "gru":
            self.rnn = nn.GRU(D + A, gru, batch_first=True)
            self.f = mlp(gru, h, zs)
        elif kind == "rssm":
            self.rssm = RSSM(D, A, deter=gru)
            self.f = mlp(self.rssm.out_dim, h, zs)
        else:
            self.f = mlp(K * (D + A), h, zs)
        self.ga = nn.Sequential(nn.Linear(A, za), nn.ELU())
        self.g = mlp(zs + za, h, zsa)
        self.head = nn.Linear(zsa, zs + nbins)          # linear model: next z_s, reward logits

    def zs(self, w, aux=False):                        # w [..., K, D+A]
        lead = w.shape[:-2]
        w = w.reshape(-1, *w.shape[-2:])
        ax = None
        if self.kind == "gru":
            _, hN = self.rnn(w)
            x = hN[-1]
        elif self.kind == "rssm":
            x, ax = self.rssm(w, aux=aux)
        else:
            x = w.flatten(1)
        z = avg_l1(self.f(x)).view(*lead, self.zs_dim)
        return (z, ax) if aux else z

    def zsa(self, zs, a):
        return avg_l1(self.g(torch.cat([zs, self.ga(a)], -1)))


class Critic(nn.Module):
    def __init__(self, zsa=512, h=512):
        super().__init__()
        self.q1, self.q2 = mlp(zsa, h, 1, 3), mlp(zsa, h, 1, 3)

    def forward(self, x):
        return torch.cat([self.q1(x), self.q2(x)], -1)


class Actor(nn.Module):
    def __init__(self, zs, A, h=512):
        super().__init__()
        self.net = mlp(zs, h, A)

    def forward(self, zs):
        pre = self.net(zs)
        return torch.tanh(pre), pre


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


class TwoHot:
    def __init__(self, dev, n=65, lo=-10, hi=10):
        self.b = torch.linspace(lo, hi, n, device=dev)

    def encode(self, x):                                # x [B] -> [B, n]
        x = symlog(x).clamp(self.b[0], self.b[-1])
        i = torch.bucketize(x, self.b).clamp(1, len(self.b) - 1)
        lo, hi = self.b[i - 1], self.b[i]
        w = ((x - lo) / (hi - lo)).unsqueeze(-1)
        out = torch.zeros(*x.shape, len(self.b), device=x.device)
        out.scatter_(-1, (i - 1).unsqueeze(-1), 1 - w)
        out.scatter_(-1, i.unsqueeze(-1), w, reduce="add")
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="walker")
    ap.add_argument("--task", default="walk")
    ap.add_argument("--enc", default="gru", choices=["gru", "stack", "rssm"])
    ap.add_argument("--K", type=int, default=None)
    ap.add_argument("--vel", action="store_true")
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--random-episodes", type=int, default=20)
    ap.add_argument("--utd", type=float, default=1.0, help="gradient updates per control step")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--H", type=int, default=5, help="encoder latent unroll horizon")
    ap.add_argument("--nstep", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--target-every", type=int, default=250)
    ap.add_argument("--expl", type=float, default=0.2)
    ap.add_argument("--rew-w", type=float, default=0.1)
    ap.add_argument("--rec-w", type=float, default=1.0, help="rssm: decoder reconstruction weight (0 = decoder-free)")
    ap.add_argument("--kl-w", type=float, default=1.0, help="rssm: scale on 0.5*dyn_kl + 0.1*rep_kl")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    if args.K is None:
        args.K = 16 if args.enc in ("gru", "rssm") else 4
    tag = args.tag or f"{args.enc}_K{args.K}{'_vel' if args.vel else ''}_s{args.seed}"
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    ep_fn = functools.partial(run_episode, vel=args.vel) if args.vel else run_episode

    from dm_control import suite
    A = int(suite.load(args.domain, args.task).action_spec().shape[0])
    probe = {}

    def _probe(kind, x):
        if kind == "observe":
            probe["D"] = len(x)
            raise StopIteration
    try:
        ep_fn(args.domain, _probe, seed=0, steps=1, nominal=True, task=args.task)
    except StopIteration:
        pass
    D, T, K, H, N = probe["D"], args.steps, args.K, args.H, args.nstep
    print(f"[{tag}] D={D} A={A} K={K} enc={args.enc}", flush=True)

    E = args.episodes
    OBS = torch.zeros(E, T, D, device=dev)
    ACT = torch.zeros(E, T, A, device=dev)
    REW = torch.zeros(E, T, device=dev)
    n_ep = 0

    enc = Encoder(D, A, K, args.enc).to(dev)
    critic = Critic().to(dev)
    actor = Actor(enc.zs_dim, A).to(dev)
    enc_t, critic_t, actor_t = copy.deepcopy(enc), copy.deepcopy(critic), copy.deepcopy(actor)
    opt_e = torch.optim.AdamW(enc.parameters(), lr=1e-4, weight_decay=1e-4)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=3e-4, weight_decay=1e-4)
    opt_a = torch.optim.AdamW(actor.parameters(), lr=3e-4, weight_decay=1e-4)
    th = TwoHot(dev)
    rscale = rscale_t = 1.0
    n_upd = 0

    def windows(e, t):
        """e [B], t [B, J] -> [B, J, K, D+A]: obs[t-K+1..t] paired with the action that preceded each obs."""
        off = torch.arange(-K + 1, 1, device=dev)
        ti = t.unsqueeze(-1) + off                     # [B,J,K]
        o = OBS[e[:, None, None], ti.clamp_min(0)]
        a = ACT[e[:, None, None], (ti - 1).clamp_min(0)] * (ti >= 1).unsqueeze(-1)
        return torch.cat([o, a], -1)

    def update():
        nonlocal rscale, rscale_t, n_upd
        B = args.bs
        e = torch.randint(0, n_ep, (B,), device=dev)
        L = max(H, N)
        t0 = torch.randint(0, T - L, (B,), device=dev)
        tt = t0[:, None] + torch.arange(L + 1, device=dev)
        W = windows(e, tt)                                     # [B, L+1, K, D+A]
        a = ACT[e[:, None], tt[:, :L]]                         # actions a_t..a_{t+L-1}
        r = REW[e[:, None], tt[:, :L]]
        # ---- encoder: model losses through linear heads, unrolled in latent space
        with torch.no_grad():
            zs_tgt = enc_t.zs(W[:, 1:H + 1])                   # [B,H,Z]
        aux_l, ax = 0.0, None
        if args.enc == "rssm":
            zs, ax = enc.zs(W[:, 0], aux=True)
            aux_l = args.kl_w * (0.5 * ax["dyn_kl"] + 0.1 * ax["rep_kl"]) + args.rec_w * ax["rec"]
        else:
            zs = enc.zs(W[:, 0])
        zs_first = zs.detach()
        l_dyn = l_rew = 0.0
        for k in range(H):
            out = enc.head(enc.zsa(zs, a[:, k]))
            zp, rl = out[:, :enc.zs_dim], out[:, enc.zs_dim:]
            l_dyn = l_dyn + F.mse_loss(zp, zs_tgt[:, k])
            l_rew = l_rew + -(th.encode(r[:, k]) * F.log_softmax(rl, -1)).sum(-1).mean()
            zs = zp
        loss_e = (l_dyn + args.rew_w * l_rew) / H + aux_l
        opt_e.zero_grad(set_to_none=True)
        loss_e.backward()
        nn.utils.clip_grad_norm_(enc.parameters(), 20.0)
        opt_e.step()
        # ---- critic: n-step TD on real transitions
        with torch.no_grad():
            if args.enc == "rssm":                   # reuse (saves two 16-step RSSM unrolls per update)
                zs0, zsN = zs_first, zs_tgt[:, N - 1]
            else:
                zs0 = enc.zs(W[:, 0])
                zsN = enc_t.zs(W[:, N])
            zsa0 = enc.zsa(zs0, a[:, 0])
            aN, _ = actor_t(zsN)
            aN = (aN + (0.2 * torch.randn_like(aN)).clamp(-0.3, 0.3)).clamp(-1, 1)
            qN = critic_t(enc_t.zsa(zsN, aN)).min(-1).values * rscale_t
            disc = args.gamma ** torch.arange(N, device=dev)
            y = ((r[:, :N] * disc).sum(-1) + args.gamma ** N * qN) / rscale
        q = critic(zsa0)
        loss_c = F.smooth_l1_loss(q, y.unsqueeze(-1).expand_as(q))
        opt_c.zero_grad(set_to_none=True)
        loss_c.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 20.0)
        opt_c.step()
        # ---- actor
        pa, pre = actor(zs0)
        qa = critic(enc.zsa(zs0, pa))
        loss_a = -qa.mean() + 1e-5 * pre.pow(2).mean()
        opt_a.zero_grad(set_to_none=True)
        loss_a.backward()
        opt_a.step()
        n_upd += 1
        if n_upd % args.target_every == 0:
            enc_t.load_state_dict(enc.state_dict())
            critic_t.load_state_dict(critic.state_dict())
            actor_t.load_state_dict(actor.state_dict())
            rscale_t = rscale
            rscale = float(REW[:n_ep].abs().mean().clamp_min(1e-3))
        st = [float(loss_e), float(l_dyn) / H, float(l_rew) / H, float(loss_c), float(q.mean() * rscale)]
        if ax is not None:
            st += [float(ax["dyn_kl"]), float(ax["rec"])]
        return st

    def controller(explore, store_e):
        hist_o, hist_a = [], []
        st = {}

        def c(kind, x):
            if kind == "reset":
                hist_o.clear(); hist_a.clear()
            elif kind == "observe":
                hist_o.append(np.asarray(x, np.float32))
            elif kind == "act":
                if explore is None:
                    return rng.uniform(-1, 1, A).astype(np.float32)
                t = len(hist_o) - 1
                o = np.stack(hist_o[max(0, t - K + 1):t + 1])
                pa = [np.zeros(A, np.float32)] + hist_a           # action preceding obs i is pa[i]
                aa = np.stack(pa[max(0, t - K + 1):t + 1])
                if len(o) < K:                                  # pad like windows(): repeat first obs, zero action
                    pad = K - len(o)
                    o = np.concatenate([np.repeat(o[:1], pad, 0), o])
                    aa = np.concatenate([np.zeros((pad, A), np.float32), aa])
                w = torch.as_tensor(np.concatenate([o, aa], -1), device=dev)[None]
                with torch.no_grad():
                    act, _ = actor(enc.zs(w))
                act = act[0].cpu().numpy()
                if explore > 0:
                    act = np.clip(act + explore * rng.standard_normal(A), -1, 1)
                return act.astype(np.float32)
            elif kind == "commit":
                hist_a.append(np.asarray(x, np.float32))
                st["n"] = st.get("n", 0) + 1
            return None
        return c

    log = {"args": vars(args), "train": [], "evals": []}
    t_start = time.time()
    upd_acc = 0.0
    stats = []
    for ep in range(E):
        rand = ep < args.random_episodes
        ctrl = controller(None if rand else args.expl, ep)
        rs = []

        def on_reward(t, rr):
            nonlocal upd_acc
            rs.append(rr)
            if not rand:
                upd_acc += args.utd
                while upd_acc >= 1:
                    upd_acc -= 1
                    stats.append(update())
        hist = {}
        orig = ctrl

        def ctrl2(kind, x):                                    # capture obs/actions for the replay
            if kind == "observe":
                hist.setdefault("o", []).append(x)
            if kind == "commit":
                hist.setdefault("a", []).append(x)
            return orig(kind, x)
        res = ep_fn(args.domain, ctrl2, seed=ep, steps=T, nominal=True, task=args.task, on_reward=on_reward)
        OBS[ep] = torch.as_tensor(np.array(hist["o"], np.float32), device=dev)
        ACT[ep] = torch.as_tensor(np.array(hist["a"], np.float32), device=dev)
        REW[ep] = torch.as_tensor(np.array(res["rewards"], np.float32), device=dev)
        n_ep = ep + 1
        if ep == args.random_episodes - 1:
            rscale = rscale_t = float(REW[:n_ep].abs().mean().clamp_min(1e-3))
        log["train"].append({"episode": ep, "return": res["return"], "random": rand})
        if stats:
            s = np.mean(stats, 0)
            log["train"][-1]["loss"] = dict(zip(["enc", "dyn", "rew", "critic", "q", "kl", "rec"], map(float, s)))
            stats.clear()
        if (ep + 1) % args.eval_every == 0 and not rand:
            ev = [ep_fn(args.domain, controller(0.0, None), seed=30_000 + k, steps=T, nominal=True, task=args.task)["return"]
                  for k in range(3)]
            log["evals"].append({"episode": ep + 1, "returns": ev})
            torch.save({"enc": enc.state_dict(), "actor": actor.state_dict(), "critic": critic.state_dict()},
                       OUT / f"{tag}.pt")
        if (ep + 1) % 10 == 0:
            R = [x["return"] for x in log["train"][-10:]]
            L_ = log["train"][-1].get("loss", {})
            ev = log["evals"][-1]["returns"] if log["evals"] else []
            print(f"[{tag}] ep {ep+1} ret10 {np.mean(R):.1f} eval {np.round(ev,1).tolist()} "
                  f"dyn {L_.get('dyn',0):.3f} rew {L_.get('rew',0):.3f} crit {L_.get('critic',0):.3f} q {L_.get('q',0):.1f} "
                  f"{'kl %.2f rec %.4f ' % (L_.get('kl',0), L_.get('rec',0)) if args.enc == 'rssm' else ''}upd {n_upd} {time.time()-t_start:.0f}s", flush=True)
            log["time"] = time.time() - t_start
            json.dump(log, open(OUT / f"{tag}.json", "w"))
    json.dump(log, open(OUT / f"{tag}.json", "w"))


if __name__ == "__main__":
    main()
