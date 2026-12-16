"""Summarize / plot the fixed-dataset world-model ablation (outputs/wm_ablation/runs/*.json)."""
import glob
import json
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = "/home/th12-dv/Neurons/outputs/wm_ablation/"
ORDER = [("flat128", "Flat GRU 128"), ("flat96", "Flat GRU 96"), ("pcn_state", "PCN 3x32 + L2 32 (local)"),
         ("pcn_e2e", "PCN 3x32 + L2 32 (end-to-end)"), ("pcn_heads", "PCN 3x32 own heads + L2 32"),
         ("pcn_parts", "PCN body-part 3x32 + L2 32"), ("split_noL2", "3x32 split, no L2"), ("one96_L2", "1x96 + L2 32")]
COL = ["#257de0", "#84b9f3", "#00b894", "#008a17", "#6a4ce2", "#f2a600", "#f47230", "#ee7fac"]

runs = defaultdict(list)
for f in sorted(glob.glob(R + "runs/*.json")):
    d = json.load(open(f))
    runs[d["args"]["variant"]].append(d)

rows = []
for v, name in ORDER:
    if v not in runs:
        continue
    fin = [d["evals"][-1] for d in runs[v]]
    obs = np.array([e["obs_mse"] for e in fin])
    r2 = np.array([e["ret8_r2"] for e in fin])
    one = np.array([e["filt_1step"] for e in fin])
    rows.append((v, name, runs[v][0]["n_wm"], runs[v][0]["state"], len(fin), fin[0]["u"], obs, r2, one))

print(f"{'variant':12s} {'params':>7s} {'state':>5s} {'n':>2s} {'upd':>6s}  " + "  ".join(f"obs h{h:<2d}       " for h in (1, 4, 8, 16)) + "  ret8 R2        filt1")
for v, name, n_wm, st, n, u, obs, r2, one in rows:
    cells = "  ".join(f"{obs[:, h - 1].mean():.4f}±{obs[:, h - 1].std():.4f}" for h in (1, 4, 8, 16))
    print(f"{v:12s} {n_wm:7d} {st:5d} {n:2d} {u:6d}  {cells}  {r2.mean():.3f}±{r2.std():.3f}  {one.mean():.4f}")

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999",
                     "xtick.color": "#666", "ytick.color": "#666"})
fig, axs = plt.subplots(1, 3, figsize=(17, 5))
H = np.arange(1, 17)
for (v, name, n_wm, st, n, u, obs, r2, one), c in zip(rows, COL):
    m, s = obs.mean(0), obs.std(0)
    axs[0].plot(H, m, color=c, lw=2, label=f"{name} ({n_wm // 1000}k)")
    axs[0].fill_between(H, m - s, m + s, color=c, alpha=0.15, lw=0)
    # test obs MSE at h8 over training
    us = [e["u"] for e in runs[v][0]["evals"]]
    cur = np.array([[e["obs_mse"][7] for e in d["evals"]][:len(us)] for d in runs[v] if len(d["evals"]) >= len(us)])
    axs[1].plot(us, cur.mean(0), color=c, lw=2, label=name)
    curr = np.array([[e["ret8_r2"] for e in d["evals"]][:len(us)] for d in runs[v] if len(d["evals"]) >= len(us)])
    axs[2].plot(us, curr.mean(0), color=c, lw=2, label=name)
axs[0].set_title("Held-out open-loop obs MSE vs steps ahead (mean ± sd, seeds)", loc="left", fontsize=11)
axs[0].set_xlabel("steps predicted ahead (planner-style imagination)")
axs[0].set_ylabel("obs MSE (normalized)")
axs[0].set_xticks([1, 4, 8, 12, 16])
axs[1].set_title("Held-out obs MSE at 8 steps, over training", loc="left", fontsize=11)
axs[1].set_xlabel("updates")
axs[2].set_title("Held-out 8-step discounted-return R², over training", loc="left", fontsize=11)
axs[2].set_xlabel("updates")
axs[0].legend(frameon=False, fontsize=8.5)
for ax in axs:
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
fig.suptitle("Fixed-dataset world-model ablation, walker walk (2000 train / 200 test episodes from 4 runs)",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout()
fig.savefig(R + "ablation_summary.png", dpi=130)
print(R + "ablation_summary.png")
