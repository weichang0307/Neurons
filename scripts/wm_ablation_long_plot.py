"""Plot 20k->50k continuation runs (outputs/wm_ablation/runs_long)."""
import json, glob, sys
from collections import defaultdict
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "outputs/wm_ablation/runs_long"
NAME = {"flat128": "Flat GRU 128", "pcn_e2e": "PCN 3x32 + L2 (end-to-end)", "one96_L2": "1x96 + L2 32 (local)",
        "pcn_state": "PCN 3x32 + L2 32 (local)"}
COL = {"flat128": "#1f77e4", "pcn_e2e": "#0a8a2a", "one96_L2": "#e87aa9", "pcn_state": "#00b894"}
runs = defaultdict(list)
for f in sorted(glob.glob(f"{R}/*.json")):
    d = json.load(open(f)); v = f.split("/")[-1].rsplit("_s", 1)[0]
    if d["evals"][-1]["u"] >= 50000: runs[v].append(d)
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for j, (h, title) in enumerate([(0, "1 step"), (7, "8 steps"), (15, "16 steps")]):
    for v, ds in runs.items():
        us = [e["u"] for e in ds[0]["evals"]]
        Y = np.array([[e["obs_mse"][h] for e in d["evals"]] for d in ds])
        m = Y.mean(0); ax[j].plot(us, m, color=COL[v], lw=2, label=f"{NAME[v]} (n={len(ds)})")
        if len(ds) > 1: ax[j].fill_between(us, Y.min(0), Y.max(0), color=COL[v], alpha=.15)
    ax[j].axvline(20000, color="gray", ls=":", lw=1)
    ax[j].set_title(f"Held-out open-loop obs MSE, {title} ahead"); ax[j].set_xlabel("updates")
    ax[j].grid(alpha=.3); ax[j].spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("obs MSE (normalized)"); ax[0].legend(frameon=False)
fig.suptitle("Longer training (resumed at 20k, dotted line, fresh optimizer)", x=.01, ha="left")
fig.tight_layout(); fig.savefig("outputs/wm_ablation/ablation_long.png", dpi=110)
for v, ds in runs.items():
    Y = np.array([d["evals"][-1]["obs_mse"] for d in ds]); r2 = [d["evals"][-1]["ret8_r2"] for d in ds]
    print(f"{v:10s} n={len(ds)} h1 {Y[:,0].mean():.4f} h4 {Y[:,3].mean():.4f} h8 {Y[:,7].mean():.4f} h16 {Y[:,15].mean():.4f} R2 {np.mean(r2):.3f}")
