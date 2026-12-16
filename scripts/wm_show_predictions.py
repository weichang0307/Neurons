#!/usr/bin/env python3
"""Render open-loop (blind) predictions of trained world models next to the true dm_control motion.

    MUJOCO_GL=egl python scripts/wm_show_predictions.py --dataset dmc_walker --models Flat-GRU,Slot-ODE,Slot-RepoPCN

Models are trained with the benchmark protocol (seed 0) and cached in outputs/wm_suite_v2/ckpt/.
Each test episode: C=16 observed steps, then H blind steps (no observations, actions still given).
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from neurons.wm.datasets import DMC_SPECS, load_dataset  # noqa: E402
from neurons.wm.models import build_model  # noqa: E402
from neurons.wm.protocol import C_CTX, _run, normalizer, to_device, train_model  # noqa: E402

OUT = ROOT / "outputs" / "wm_suite_v2"


def get_model(name, d, dev, steps):
    ck = OUT / "ckpt" / f"{d['name']}__{name}__s0.pt"
    model = build_model(name, d["K"], d["D"], d["A"], d["dt"])
    if ck.exists():
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        return model.to(dev).eval()
    torch.manual_seed(0)
    info = train_model(model, d, dev, steps=steps, bs=512, seed=0, val_every=250)
    print(f"  trained {name}: best_it {info.get('best_it')} val {info.get('best_val', float('nan')):.4f} ({info['train_s']:.0f}s)", flush=True)
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ck)
    return model.eval()


def qpos_from_obs(physics, S, o):
    m = physics.model
    q = np.zeros(m.nq)
    i = 0
    for j in range(m.njnt):
        if m.id2name(j, "joint") in S["excl"] or m.jnt_type[j] not in (0, 2, 3):
            continue
        adr = m.jnt_qposadr[j]
        if m.jnt_type[j] == 0:
            q[adr + 2] = o[i]
            R = np.asarray(o[i + 1:i + 10], np.float64)
            U, _, Vt = np.linalg.svd(R.reshape(3, 3))      # project prediction onto a valid rotation
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (U @ Vt).ravel())
            q[adr + 3: adr + 7] = quat
            i += 10
        elif m.jnt_type[j] == 3:
            q[adr] = math.atan2(o[i], o[i + 1])
            i += 2
        else:
            q[adr] = o[i]
            i += 1
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dmc_walker")
    ap.add_argument("--models", default="Flat-GRU,Slot-ODE,Slot-RepoPCN")
    ap.add_argument("--episodes", default="")
    ap.add_argument("--n-episodes", type=int, default=3)
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1500)
    args = ap.parse_args()
    from dm_control import suite

    dev = torch.device("cuda")
    d = load_dataset(args.dataset)
    dom = args.dataset.replace("dmc_", "")
    S = DMC_SPECS[dom]
    nz = normalizer(d)
    te = to_device(d["splits"]["test"], nz, dev)
    C, H = C_CTX, args.H
    n = C + H
    names = args.models.split(",")
    preds = {}
    for nm in names:
        model = get_model(nm, d, dev, args.steps)
        vin = te["vis"][:, :n].clone()
        vin[:, C:] = 0.0
        p, _ = _run(model, {"obs": te["obs"][:, :n], "act": te["act"][:, :n]}, vin, d["dt"])
        preds[nm] = (p[:, C - 1:n - 1] * nz["sd"].to(dev) + nz["mu"].to(dev)).cpu().numpy()[:, :, 0]
    true = d["splits"]["test"]["obs"][:, C:n, 0].numpy()
    err = {nm: ((((preds[nm] - true) / nz["sd"].numpy()) ** 2).mean(-1)) for nm in names}   # (N, H) standardized

    # episodes: agent behaviour, spread over the error distribution of the best model
    beh = d["splits"]["test"]["behaviour"].numpy()
    if args.episodes:
        eps = [int(e) for e in args.episodes.split(",")]
    else:
        cand = np.where(beh == 0)[0]
        order = cand[np.argsort(err[names[0]][cand].mean(1))]
        eps = [int(order[int(q * (len(order) - 1))]) for q in np.linspace(0.2, 0.8, args.n_episodes)]

    env = suite.load(dom, S["task"])
    cam = 2 if dom == "quadruped" else 0
    phys = env.physics

    def render(o):
        with phys.reset_context():
            phys.data.qpos[:] = qpos_from_obs(phys, S, o)
        return phys.render(140, 140, camera_id=cam)

    cols = [0, 4, 8, 12, 16, 20, 24, 31] if H >= 32 else list(range(0, H, max(1, H // 8)))
    rows = ["truth"] + names
    for e in eps:
        fig = plt.figure(figsize=(1.55 * len(cols) + 2.6, 1.6 * len(rows) + 2.2), dpi=110)
        gs = fig.add_gridspec(len(rows) + 1, len(cols), height_ratios=[1] * len(rows) + [1.3])
        for r, nm in enumerate(rows):
            for c, h in enumerate(cols):
                ax = fig.add_subplot(gs[r, c])
                ax.imshow(render(true[e, h] if nm == "truth" else preds[nm][e, h]))
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"blind step {h + 1}\n({(h + 1) * d['dt']:.2f}s)", fontsize=7)
                if c == 0:
                    lab = nm if nm == "truth" else f"{nm}\nerr {err[nm][e].mean():.2f}"
                    ax.set_ylabel(lab, fontsize=7)
        ax = fig.add_subplot(gs[-1, :])
        for nm in names:
            ax.plot(np.arange(1, H + 1), err[nm][e], lw=1.5, label=f"{nm} (this episode)")
            ax.plot(np.arange(1, H + 1), err[nm].mean(0), lw=1, ls=":", color=ax.lines[-1].get_color(), label=f"{nm} (test mean)")
        ax.set_xlabel("blind step")
        ax.set_ylabel("NMSE")
        ax.legend(fontsize=6, ncol=3)
        ph = d["splits"]["test"]["lat"]["phys"][e, 0].numpy()
        fig.suptitle(f"{args.dataset} test episode {e}: {C} observed steps, then {H} blind steps (actions given). "
                     f"Hidden: g x{ph[0]:.2f}, damping x{math.exp(ph[1]):.2f}, torso mass x{ph[2]:.2f}"
                     + (f", friction x{ph[3]:.2f}" if len(ph) > 3 else ""), fontsize=8)
        fig.tight_layout()
        path = OUT / "samples" / f"pred_{args.dataset}_ep{e}.png"
        fig.savefig(path)
        plt.close(fig)
        print("saved", path, flush=True)


if __name__ == "__main__":
    main()
