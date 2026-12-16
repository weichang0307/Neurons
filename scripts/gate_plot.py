#!/usr/bin/env python3
"""Gated-slot PCN ablation: open-loop error vs horizon (vs flat128 / pcn_e2e / pcn_heads), and learned gate maps.
Static gate: softmax(g_logit). Dynamic gate: mean G over filtered test states (+ how much it varies over time)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from wm_ablation import VARIANTS, DT  # noqa: E402

RUNS, OUT = ROOT / "outputs/wm_ablation/runs", ROOT / "outputs/wm_ablation"
BASE = ["flat128", "pcn_e2e", "pcn_heads"]
GATE = ["gate_static", "gate_static_nr", "gate_dyn", "gate_dyn_nr"]
COL = {"flat128": "#222222", "pcn_e2e": "#777777", "pcn_heads": "#bbbbbb", "gate_static": "#1f6fd1",
       "gate_static_nr": "#8fb6e8", "gate_dyn": "#d1501f", "gate_dyn_nr": "#eea98a"}
OBS = ["rootz", "rooty sin", "rooty cos", "R hip s", "R hip c", "R knee s", "R knee c", "R ankle s", "R ankle c",
       "L hip s", "L hip c", "L knee s", "L knee c", "L ankle s", "L ankle c"]


def load(v):
    out = []
    for s in range(3):
        f = RUNS / f"{v}_s{s}.json"
        if f.exists():
            out.append(json.load(open(f)))
    return out


fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
rows = []
for v in BASE + GATE:
    runs = load(v)
    if not runs:
        continue
    m = np.array([r["evals"][-1]["obs_mse"] for r in runs])
    r2 = np.array([r["evals"][-1]["ret8_r2"] for r in runs])
    rows.append((v, len(runs), runs[0]["evals"][-1]["u"], m[:, 0].mean(), m[:, 3].mean(), m[:, 7].mean(), m[:, 15].mean(), r2.mean()))
    ls = "--" if v in BASE else "-"
    axs[0].plot(range(1, 17), m.mean(0), ls, color=COL[v], lw=2, label=f"{v} (n={len(runs)})")
    u = [e["u"] for e in runs[0]["evals"]]
    h8 = np.array([[e["obs_mse"][7] for e in r["evals"]][:len(u)] for r in runs if len(r["evals"]) >= len(u)])
    axs[1].plot(u, h8.mean(0), ls, color=COL[v], lw=2, label=v)
axs[0].set(xlabel="open-loop steps ahead", ylabel="obs MSE (normalized)", title="test error vs horizon (final eval, seed mean)")
axs[1].set(xlabel="update", ylabel="h8 obs MSE", title="h8 error during training", ylim=(0.25, 0.6))
for a in axs:
    a.grid(alpha=0.3)
axs[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "gate_ablation.png", dpi=130)
print(f"{'variant':16s} n   u      h1     h4     h8     h16    R2")
for r in rows:
    print(f"{r[0]:16s} {r[1]}  {r[2]:5d}  {r[3]:.4f} {r[4]:.4f} {r[5]:.4f} {r[6]:.4f} {r[7]:.3f}")

# ---- gate maps
dev = torch.device("cuda")
ds = torch.load(ROOT / "outputs/wm_ablation/walker_walk_dataset.pt", map_location="cpu", weights_only=False)
nz = {k: v.to(dev) for k, v in ds["nz"].items()}
Ote = ((ds["test"]["O"].to(dev) - nz["mu"].view(1, 1, -1)) / nz["sd"].view(1, 1, -1)).unsqueeze(2)
Ate = (ds["test"]["A"].to(dev) - nz["amu"]) / nz["asd"]
fig, axs = plt.subplots(len(GATE), 3, figsize=(11, 3.2 * len(GATE)))
for vi, v in enumerate(GATE):
    for s in range(3):
        ax = axs[vi, s]
        f = RUNS / f"{v}_s{s}.pt"
        if not f.exists():
            ax.axis("off")
            continue
        wm = VARIANTS[v]().to(dev)
        wm.load_state_dict(torch.load(f, map_location=dev)["wm"])
        wm.eval()
        with torch.no_grad():
            n = 64
            st = wm.init_state(n, dev)
            vis = torch.ones(n, 1, device=dev)
            Gs = []
            for t in range(120):
                st, _ = wm.assimilate(st, Ote[:n, t], vis)
                st, _ = wm.evolve(st, Ate[:n, t], DT)
                if t >= 20:
                    Gs.append(wm.gates(st))
            G = torch.stack(Gs)                       # (T, B, J, n)
            Gm, Gsd = G.mean((0, 1)).cpu().numpy(), G.std(0).mean(0).cpu().numpy()
        ax.imshow(Gm, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for j in range(Gm.shape[0]):
            for i in range(Gm.shape[1]):
                ax.text(i, j, f"{Gm[j, i]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if Gm[j, i] < 0.6 else "black")
        ax.set_xticks(range(3), [f"slot {i}" for i in range(3)], fontsize=7)
        ax.set_yticks(range(15), OBS if s == 0 else [""] * 15, fontsize=7)
        extra = f", temporal sd {Gsd.mean():.3f}" if "dyn" in v else ""
        ax.set_title(f"{v} s{s}{extra}", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "gate_maps.png", dpi=130)
print("saved", OUT / "gate_ablation.png", OUT / "gate_maps.png")
