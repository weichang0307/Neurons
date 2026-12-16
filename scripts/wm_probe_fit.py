#!/usr/bin/env python3
"""Probe world-model latents recorded by `hw_chip_rl.py --eval-ckpt ... --probe N` (outputs/wm_chip_v2/probe_*.npz).

For each target (forward velocity, torso height, uprightness, per-step reward) fit a linear (ridge) and an
MLP probe on several feature sets and report held-out R^2 (split by episode):
    z      prior latent after the action (what the reward head reads)
    zpost  filtered latent at t (what the planner starts from)
    o1     raw observation o_t                     (baseline: what one frame tells)
    o3     o_t, o_{t-1}, o_{t-2} stacked            (baseline: finite differences available)
Also reports R^2 of the reward head's own prediction r_hat against the true reward.

    python3 scripts/wm_probe_fit.py walker_walk walker_run ...
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parents[1] / "outputs" / "wm_chip_v2"
TARGETS = ["fwd velocity", "torso height", "upright", "reward"]


def r2(y, p):
    return 1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def stack3(o, ep):
    prev1 = np.roll(o, 1, 0)
    prev2 = np.roll(o, 2, 0)
    t = np.zeros(len(ep), int)
    for i in range(1, len(ep)):
        t[i] = t[i - 1] + 1 if ep[i] == ep[i - 1] else 0
    prev1[t < 1] = o[t < 1]
    prev2[t < 2] = prev1[t < 2]
    return np.concatenate([o, prev1, prev2], 1)


def ridge(Xtr, ytr, Xva, yva, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    f = lambda X: np.concatenate([(X - mu) / sd, np.ones((len(X), 1))], 1)  # noqa: E731
    A, Av, At = f(Xtr), f(Xva), f(Xte)
    best = None
    for lam in [1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]:
        w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ ytr)
        s = r2(yva, Av @ w)
        if best is None or s > best[0]:
            best = (s, w)
    return At @ best[1]


def mlp(Xtr, ytr, Xva, yva, Xte, seed=0):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    ym, ys = ytr.mean(), ytr.std() + 1e-6
    T = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32)  # noqa: E731
    xt, xv, xe = T(Xtr), T(Xva), T(Xte)
    yt = torch.tensor((ytr - ym) / ys, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(xt.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 256),
                              torch.nn.ReLU(), torch.nn.Linear(256, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, bad = -1e9, None, 0
    for it in range(4000):
        idx = torch.randint(0, len(xt), (256,))
        loss = ((net(xt[idx]).squeeze(-1) - yt[idx]) ** 2).mean()
        opt.zero_grad(), loss.backward(), opt.step()
        if it % 100 == 99:
            with torch.no_grad():
                s = r2(yva, net(xv).squeeze(-1).numpy() * ys + ym)
            if s > best:
                best, best_state, bad = s, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 8:
                    break
    net.load_state_dict(best_state)
    with torch.no_grad():
        return net(xe).squeeze(-1).numpy() * ys + ym


def main():
    names = sys.argv[1:] or ["walker_walk", "walker_walk_noise", "walker_run", "walker_stand", "cheetah_run",
                             "quadruped_walk"]
    for name in names:
        d = np.load(OUT / f"probe_{name}.npz")
        ep = d["ep"]
        n_ep = ep.max() + 1
        tr, va = ep < int(n_ep * 0.7), (ep >= int(n_ep * 0.7)) & (ep < int(n_ep * 0.85))
        te = ep >= int(n_ep * 0.85)
        Y = np.concatenate([d["phys"], d["r"][:, None]], 1)
        feats = {"z": d["z"], "zpost": d["zpost"], "o1": d["o"], "o3": stack3(d["o"], ep)}
        print(f"\n=== {name}   ({len(ep)} steps, {n_ep} episodes; test = last {te.sum()} steps)")
        print(f"    target std (test): " + "  ".join(f"{t} {Y[te, j].std():.3f}" for j, t in enumerate(TARGETS)))
        print(f"    {'feature':6s} {'probe':6s} " + " ".join(f"{t:>13s}" for t in TARGETS))
        for fn, X in feats.items():
            for pn, fit in (("linear", ridge), ("mlp", mlp)):
                row = []
                for j in range(Y.shape[1]):
                    p = fit(X[tr], Y[tr, j], X[va], Y[va, j], X[te])
                    row.append(r2(Y[te, j], p))
                print(f"    {fn:6s} {pn:6s} " + " ".join(f"{v:13.3f}" for v in row), flush=True)
        print(f"    reward head r_hat vs true reward: R2 {r2(d['r'][te], d['rhat'][te]):.3f}   "
              f"(all episodes {r2(d['r'], d['rhat']):.3f})")


if __name__ == "__main__":
    main()
