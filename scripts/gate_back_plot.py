#!/usr/bin/env python3
"""Walker -> cheetah -> walker: how much walker skill survives cheetah fine-tuning (zero-shot, u0) and how fast it
comes back when re-trained on 20 walker episodes, vs learning walker from scratch on the same 20 episodes.
Also: do the slot gates return to the walker assignment?"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gate_cheetah_plot import mean_gate, W_OBS, C_OBS  # noqa: E402  (also re-draws the cheetah figures)

A = ROOT / "outputs/wm_ablation"
V = ["flat128", "pcn_e2e", "gate_static", "gate_dyn"]
COL = {"flat128": "#222222", "pcn_e2e": "#888888", "gate_static": "#1f6fd1", "gate_dyn": "#d1501f"}
STY = {"from_cheetah20": ("-", "o", "after cheetah 20 eps"), "from_cheetah760": ("-.", "s", "after cheetah 760 eps"),
       "scratch": ("--", None, "walker scratch")}

fig, axs = plt.subplots(1, 2, figsize=(14, 5))
print(f"{'variant':12s} {'orig walker h8':>14s} | {'start':16s} zero-shot h1   h8  | u3000 h1   h8")
for v in V:
    orig = json.load(open(A / f"runs/{v}_s0.json"))["evals"][-1]["obs_mse"]
    for ax, h in zip(axs, (0, 7)):
        ax.axhline(orig[h], color=COL[v], lw=1, ls=":", alpha=0.8)
    for k, (ls, mk, lab) in STY.items():
        f = A / f"runs_back/{v}_{k}.json"
        if not f.exists():
            continue
        ev = json.load(open(f))["evals"]
        for ax, h in zip(axs, (0, 7)):
            ax.plot([e["u"] for e in ev], [e["obs_mse"][h] for e in ev], ls, color=COL[v], marker=mk, ms=3, lw=1.8,
                    label=f"{v}: {lab}")
        z = ev[0]["obs_mse"] if ev[0]["u"] == 0 else [float("nan")] * 16
        print(f"{v:12s} {orig[7]:14.4f} | {k:16s} {z[0]:8.4f} {z[7]:7.4f} | {ev[-1]['obs_mse'][0]:.4f} {ev[-1]['obs_mse'][7]:.4f}"
              f"  (u{ev[-1]['u']})")
for ax, hn in zip(axs, ("h1", "h8")):
    ax.set(title=f"walker test {hn} error when moved back from cheetah (20 walker eps); dotted = original walker model",
           xlabel="walker re-training update", ylabel=f"{hn} obs MSE")
    ax.title.set_fontsize(9)
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
axs[1].legend(fontsize=6.5, ncol=2)
fig.tight_layout()
fig.savefig(A / "gate_back_walker.png", dpi=130)

cols = [("walker (original)", "runs/{v}_s0.pt", "walker_walk_dataset.pt", W_OBS),
        ("-> cheetah 760 eps", "runs_cheetah/{v}_xfer_n760.pt", "cheetah_run_dataset.pt", C_OBS),
        ("-> back on walker (from c760)", "runs_back/{v}_from_cheetah760.pt", "walker_walk_dataset.pt", W_OBS),
        ("-> back on walker (from c20)", "runs_back/{v}_from_cheetah20.pt", "walker_walk_dataset.pt", W_OBS)]
fig, axs = plt.subplots(2, 4, figsize=(15, 8))
for i, v in enumerate(["gate_static", "gate_dyn"]):
    for j, (name, ck, data, lab) in enumerate(cols):
        ax = axs[i, j]
        f = A / ck.format(v=v)
        if not f.exists():
            ax.axis("off")
            continue
        G = mean_gate(v, f, A / data)
        ax.imshow(G, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for a in range(15):
            for b in range(3):
                ax.text(b, a, f"{G[a, b]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if G[a, b] < 0.6 else "black")
        ax.set_xticks(range(3), [f"slot {k}" for k in range(3)], fontsize=7)
        ax.set_yticks(range(15), lab, fontsize=7)
        ax.set_title(f"{v}: {name}", fontsize=9)
fig.tight_layout()
fig.savefig(A / "gate_back_maps.png", dpi=130)
print("saved", A / "gate_back_walker.png", A / "gate_back_maps.png")
