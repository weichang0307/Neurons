#!/usr/bin/env python3
"""MR.Q-style runs vs the top-k planner runs on walker walk (same env: 250 control steps, repeat 2, positions obs)."""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
M, P = ROOT / "outputs" / "mrq_walker", ROOT / "outputs" / "wm_chip_v2"
BASE = {"planner flat GRU (top-k)": "scratch_rl_walker_walk_topk_walker_walk_seed0",
        "planner flat GRU, long run": "scratch_rl_walker_walk_topk_epi05_L3200_walker_walk_seed1",
        "planner PCN2 (best)": "scratch_rl_walker_walk_pcn2st_walker_walk_seed1"}
GROUPS = {"MR.Q gru (K=16)": ("gru_s*", "#1f6fd1"), "MR.Q stack (K=4)": ("stack_s*", "#d1501f"),
          "MR.Q + velocities (oracle)": ("vel_s*", "#2a9d5c"),
          "MR.Q rssm (K=16, +decoder)": ("rssm_s*", "#8e44ad"), "MR.Q rssm, no decoder": ("rssmnorec_s*", "#c0399b"),
          "MR.Q rssm, summed recon (Dreamer-style)": ("rssmsum_s*", "#e0a800")}


def smooth(x, w=20):
    x = np.asarray(x, float)
    return np.array([x[max(0, i - w + 1):i + 1].mean() for i in range(len(x))])


fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
XMAX = 0
for name, (pat, col) in GROUPS.items():
    for i, f in enumerate(sorted(glob.glob(str(M / f"{pat}.json")))):
        d = json.load(open(f))
        R = [t["return"] for t in d["train"]]
        XMAX = max(XMAX, len(R))
        axs[0].plot(smooth(R), color=col, lw=1.8, label=name if i == 0 else None)
        ev = d["evals"]
        if ev:
            axs[1].plot([e["episode"] for e in ev], [np.mean(e["returns"]) for e in ev], "o-", color=col, lw=1.8, ms=4,
                        label=name if i == 0 else None)
grays = ["#555555", "#999999", "#222222"]
for (name, f), c in zip(BASE.items(), grays):
    d = json.load(open(P / f"{f}.json"))
    R = [t["return"] for t in d["train"]]
    n = min(len(R), max(XMAX, 100) * 2)
    axs[0].plot(smooth(R[:n]), color=c, lw=1.4, ls="--", label=name)
    ev = [e for e in d["evals"] if e["episode"] <= n]
    if ev:
        axs[1].plot([e["episode"] for e in ev], [np.mean(e["returns"]) for e in ev], "s--", color=c, lw=1.2, ms=3, label=name)
for ax, t in zip(axs, ["training return (20-episode mean, with exploration noise)", "eval return (3 episodes, no noise)"]):
    ax.set_title(t, fontsize=11)
    ax.set_xlabel("episode (250 control steps = 500 env steps)")
    ax.set_ylabel("return (max ~500)")
    ax.grid(alpha=0.3)
    ax.set_xlim(0, max(XMAX, 100) * 2)
axs[0].legend(fontsize=8, loc="center right")
fig.suptitle("walker walk, positions-only obs: MR.Q-style (no planning) vs top-k planner over the world model", fontsize=12)
fig.tight_layout()
fig.savefig(M / "mrq_vs_planner.png", dpi=130)
print("saved", M / "mrq_vs_planner.png")
