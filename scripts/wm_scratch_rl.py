#!/usr/bin/env python3
"""Model-based RL from scratch: world model + reward model + V head, all learned online from the planner's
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
from neurons.wm.models import build_model  # noqa: E402
from neurons.wm.value import _mlp  # noqa: E402

OUT = ROOT / "outputs" / "wm_suite_v2"
DT = {"walker": 0.05, "cheetah": 0.02, "cartpole": 0.02, "pendulum": 0.04, "quadruped": 0.04}


class Replay:
    def __init__(self, dev):
        self.dev, self.O, self.A, self.R = dev, [], [], []

    def add(self, o, a, r):
        self.O.append(o.to(self.dev)), self.A.append(a.to(self.dev)), self.R.append(r.to(self.dev))
        self.Ot, self.At, self.Rt = torch.stack(self.O), torch.stack(self.A), torch.stack(self.R)

    def windows(self, n, L, g):
        E, T = self.Ot.shape[:2]
        e = torch.randint(0, E, (n,), device=self.dev, generator=g)
        t0 = torch.randint(0, T - L + 1, (n,), device=self.dev, generator=g)
        tt = t0[:, None] + torch.arange(L, device=self.dev)
        return self.Ot[e[:, None], tt], self.At[e[:, None], tt], self.Rt[e[:, None], tt]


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
    ap.add_argument("--init-ckpt", default="", help="continue from a checkpoint (wm, reward model, V, normalizers);"
                    " replay restarts empty, so the first --refill episodes only collect data")
    ap.add_argument("--refill", type=int, default=10)
    ap.add_argument("--seed-offset", type=int, default=0, help="added to training-episode env seeds")
    ap.add_argument("--eval-elite", action="store_true",
                    help="also evaluate with the training-time inference (sample-elite, --samples-train samples)")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    g = torch.Generator(device=dev).manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    S = DMC_SPECS[args.domain]
    dt, gamma, r_max = DT[args.domain], 0.99, float(S["rep"])
    Wf, n = args.filter_window, args.nstep

    # ---------------- seed episodes with random (OU) actions -> normalizer ----------------
    replay = Replay(dev)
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
        return np.stack(rec["o"]), np.stack(rec["a"]), np.asarray(r["rewards"], np.float32), r["return"]

    ou = {}

    def random_ctrl(kind, x):
        if kind == "reset":
            ou["a"] = np.zeros(6 if args.domain == "walker" else 1)
        elif kind == "act":
            ou["a"] = np.clip(0.8 * ou["a"] + 0.6 * rng.standard_normal(ou["a"].shape), -1, 1)
            return ou["a"]

    seeds_o = []
    for ep in range(args.seed_episodes):
        o, a, r, R = record_episode(random_ctrl, seed=ep)
        seeds_o.append((o, a))
        replay.add(torch.from_numpy(o), torch.from_numpy(a), torch.from_numpy(r))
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
    ck = torch.load(args.init_ckpt, map_location=dev, weights_only=False) if args.init_ckpt else None
    if ck is not None:
        for k in nz:
            nz[k].copy_(ck["nz"][k])
    no = lambda o: (o - nz["mu"]) / nz["sd"]  # noqa: E731
    na = lambda a: (a - nz["amu"]) / nz["asd"]  # noqa: E731

    # ---------------- models from scratch ----------------
    wm = build_model(args.model, K, D, A, dt).to(dev)
    rm = RewardModel(K * D, A).to(dev)
    vnet = nn.ModuleList([_mlp(wm.d if hasattr(wm, "d") else 128, 1) for _ in range(2)]).to(dev)
    for hd in vnet:
        nn.init.zeros_(hd[-1].weight), nn.init.zeros_(hd[-1].bias)
    if ck is not None:
        wm.load_state_dict(ck["wm"]), rm.load_state_dict(ck["rm"]), vnet.load_state_dict(ck["v"])
        print(f"loaded {args.init_ckpt}", flush=True)
    vtgt = copy.deepcopy(vnet).requires_grad_(False)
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
    o_wm = torch.optim.AdamW(wm.parameters(), lr=3e-4, weight_decay=1e-4)
    o_rm = torch.optim.AdamW(rm.parameters(), lr=3e-4, weight_decay=1e-4)
    o_v = torch.optim.Adam(vnet.parameters(), lr=3e-4)
    zstat = {"mu": None, "sd": None}

    class VView:                               # what ValuePlanner needs: value(z) in return units
        scale = 1.0 / (1.0 - gamma)

        @torch.no_grad()
        def value(self, z):
            zn = (z - zstat["mu"]) / zstat["sd"]
            return torch.stack([hd(zn).squeeze(-1) for hd in vnet]).mean(0).clamp(0, r_max) * self.scale

    planner = ValuePlanner(wm, rm, fake, dev, VView(), horizon=args.horizon, n_pi=0, n_samples=args.samples)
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
                    planner.st, planner.o_last = filter_window(hist["o"], hist["a"])
            elif kind == "act":
                return planner.act()
            elif kind == "commit":
                hist["a"].append(np.asarray(x, np.float32))
        return c

    # ---------------- one update of each model ----------------
    # Everything random (window choice, blind position, prior/filtered picks) is drawn outside and copied into
    # static buffers, so the whole update (world model + reward model + V head + ensemble) can be replayed as one
    # CUDA graph. Optimizers are capturable; the latent normalizer (zstat) is updated in place outside the graph.
    C, B, Rl = 16, 24, 8
    L = C + B + Rl
    bs, bs_v, bs_r = 64, 256, 512
    sb = {"wo": torch.zeros(bs, L + 1, K, D, device=dev), "wa": torch.zeros(bs, L + 1, A, device=dev),
          "wvis": torch.ones(bs, L, K, device=dev), "ww": torch.ones(L, device=dev),
          "ro": torch.zeros(bs_r, 2, K, D, device=dev), "ra": torch.zeros(bs_r, 2, A, device=dev), "rr": torch.zeros(bs_r, 2, device=dev),
          "vo": torch.zeros(bs_v, Wf + n, K, D, device=dev), "va": torch.zeros(bs_v, Wf + n, A, device=dev),
          "vr": torch.zeros(bs_v, Wf + n, device=dev), "pick2": torch.zeros(bs_v, 1, device=dev), "picke": torch.zeros(bs_v, 1, device=dev)}
    zstat["mu"], zstat["sd"] = torch.zeros(dz, device=dev), torch.ones(dz, device=dev)
    if ck is not None:
        zstat["mu"].copy_(ck["zstat"]["mu"]), zstat["sd"].copy_(ck["zstat"]["sd"])
    zb = {"mu": torch.zeros(dz, device=dev), "sd": torch.ones(dz, device=dev), "dis": torch.ones((), device=dev)}
    for opt in (o_wm, o_rm, o_v, o_ens):
        for gr in opt.param_groups:
            gr["capturable"] = True
    disc = gamma ** torch.arange(n, device=dev, dtype=torch.float32)

    def fill_batch():
        o, a, _ = replay.windows(bs, L + 1, g)
        sb["wo"].copy_(no(o)), sb["wa"].copy_(na(a))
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
        pred, _, aux = wm.forward_sequence(sb["wo"][:, :L], sb["wvis"], sb["wa"][:, :L], dt)
        w = sb["ww"]
        lw = (((pred - sb["wo"][:, 1:]) ** 2).mean((-1, -2)) * w).sum() / (w.sum() * bs) + aux
        lw.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0, foreach=True)
        o_wm.step()
        # reward model
        ro = sb["ro"].flatten(2)
        lr_ = ((rm(ro[:, 0], sb["ra"][:, 0], ro[:, 1]) - sb["rr"][:, 0]) ** 2).mean()
        lr_.backward()
        o_rm.step()
        # V head on latents from the current world model (burn-in Wf steps, n-step target)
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
        torch.nn.utils.clip_grad_norm_(vnet.parameters(), 10.0, foreach=True)
        o_v.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(vtgt.parameters()), list(vnet.parameters()), 0.005)
        if args.disagree > 0:
            with torch.no_grad():
                ze = torch.lerp(zs["f"], zs["p"], sb["picke"])
                xe = torch.cat([(ze - zstat["mu"]) / zstat["sd"], sb["va"][:, Wf - 1]], -1)
                ye = sb["vo"][:, Wf].flatten(1)
            m = bs_v // args.n_ens
            le = sum(((hd(xe[i * m:(i + 1) * m]) - ye[i * m:(i + 1) * m]) ** 2).mean() for i, hd in enumerate(ens))
            le.backward()
            o_ens.step()
            with torch.no_grad():
                zb["dis"].copy_(torch.stack([hd(xe) for hd in ens]).var(0).mean())
        return torch.stack([lw.detach(), lr_.detach(), lv.detach(), v.detach().mean() / (1 - gamma)])

    def zero_all():
        for opt in (o_wm, o_rm, o_v, o_ens):
            opt.zero_grad(set_to_none=False)

    graph = {"g": None, "out": None, "n": 0}

    def update():
        fill_batch()
        if args.no_graph:
            zero_all()
            out = step_fn()
        else:
            if graph["g"] is None:                      # warm up on a side stream, then capture
                for p_ in list(wm.parameters()) + list(rm.parameters()) + list(vnet.parameters()) + list(ens.parameters()):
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
            graph["g"].replay()
            out = graph["out"]
        graph["n"] += 1
        if graph["n"] == 1 or graph["n"] % 20 == 0:   # latent normalizer + disagreement scale, in place
            if graph["n"] == 1 and ck is None:
                zstat["mu"].copy_(zb["mu"]), zstat["sd"].copy_(zb["sd"])
                dis_stat["mean"] = float(zb["dis"])
            else:
                zstat["mu"].lerp_(zb["mu"], 0.05), zstat["sd"].lerp_(zb["sd"], 0.05)
                dis_stat["mean"] = 0.8 * dis_stat["mean"] + 0.2 * max(float(zb["dis"]), 1e-6)
        return out

    def evaluate(ep):
        modes = [("mean", args.samples, False)]
        if args.eval_elite:
            modes.append(("elite", args.samples_train or args.samples, True))
        entry = {"episode": ep}
        for name, N_, el in modes:
            planner.N, planner.sample_elite = N_, el
            rets = [record_episode(plan_ctrl(), seed=10_000 + s)[3] for s in range(args.n_eval)]
            planner.N, planner.sample_elite = args.samples, False
            entry["returns" if name == "mean" else "returns_elite"] = rets
            print(f"  == eval [{name} {N_}] after {ep} episodes: return {np.mean(rets):6.1f} ± {np.std(rets):5.1f}  {[round(x) for x in rets]}", flush=True)
        log["evals"].append(entry)

    # warm up on seed data (skipped when continuing from a checkpoint)
    t0 = time.time()
    if ck is not None:
        evaluate(0)
    for _ in range(0 if ck is not None else args.updates * args.seed_episodes):
        info = update()
    info = info.tolist() if ck is None else [0.0] * 4
    print(f"warm-up updates done ({time.time()-t0:.0f}s): wm {info[0]:.3f} rm {info[1]:.4f} V {info[3]:.1f}", flush=True)

    for ep in range(args.seed_episodes, args.episodes):
        t0 = time.time()
        n_tr = args.samples_train or args.samples
        if args.samples_train_end:
            f = (ep - args.seed_episodes) / max(1, args.episodes - 1 - args.seed_episodes)
            n_tr = int(round(n_tr * (args.samples_train_end / n_tr) ** f))
        planner.N = n_tr
        planner.sample_elite = args.sample_elite
        planner.bonus = bonus_fn if args.disagree > 0 else None
        o, a, r, R = record_episode(plan_ctrl(), seed=ep + args.seed_offset, explore=args.explore)
        planner.N, planner.sample_elite, planner.bonus = args.samples, False, None
        replay.add(torch.from_numpy(o).view(-1, K, D), torch.from_numpy(a), torch.from_numpy(r))
        t1 = time.time()
        if ck is None or ep >= args.seed_episodes + args.refill:
            for _ in range(args.updates):
                info = update()
            info = info.tolist()
        else:
            info = [0.0] * 4
        log["train"].append({"episode": ep, "return": R, "wm_loss": info[0], "rm_loss": info[1], "v_loss": info[2], "V": info[3]})
        print(f"ep {ep:4d}: return {R:6.1f}  wm {info[0]:.3f}  rm {info[1]:.4f}  V {info[3]:6.1f}  dis {dis_stat['mean']:.4f}  N {n_tr}  "
              f"(act {t1-t0:.0f}s, learn {time.time()-t1:.0f}s)", flush=True)
        if (ep + 1) % args.eval_every == 0:
            evaluate(ep + 1)
            path = OUT / f"scratch_rl_{args.domain}_{args.task}{args.tag}.json"
            path.write_text(json.dumps(log, indent=1))
    torch.save({"wm": wm.state_dict(), "rm": rm.state_dict(), "v": vnet.state_dict(), "nz": nz, "zstat": zstat},
               OUT / "ckpt" / f"scratch_rl_{args.domain}_{args.task}{args.tag}.pt")
    print("done")


if __name__ == "__main__":
    main()
