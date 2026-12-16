#!/usr/bin/env python3
"""Walker -> cheetah adaptation: test error vs fine-tune updates (transfer vs scratch, 20 vs 760 episodes),
and how the learned slot gates change from walker to cheetah."""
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

R = ROOT / "outputs/wm_ablation/runs_cheetah"
OUT = ROOT / "outputs/wm_ablation"
V = ["flat128", "pcn_e2e", "gate_static", "gate_dyn"]
COL = {"flat128": "#222222", "pcn_e2e": "#888888", "gate_static": "#1f6fd1", "gate_dyn": "#d1501f"}
W_OBS = ["rootz", "rooty s", "rooty c", "R hip s", "R hip c", "R knee s", "R knee c", "R ankle s", "R ankle c",
         "L hip s", "L hip c", "L knee s", "L knee c", "L ankle s", "L ankle c"]
C_OBS = ["rootz", "rooty s", "rooty c", "bthigh s", "bthigh c", "bshin s", "bshin c", "bfoot s", "bfoot c",
         "fthigh s", "fthigh c", "fshin s", "fshin c", "ffoot s", "ffoot c"]

fig, axs = plt.subplots(2, 2, figsize=(13, 8.5))
rows = []
for c, n in enumerate([20, 760]):
    for r_, (h, hn) in enumerate([(0, "h1"), (7, "h8")]):
        ax = axs[r_, c]
        for v in V:
            for mode, ls in (("xfer", "-"), ("scratch", "--")):
                f = R / f"{v}_{mode}_n{n}.json"
                if not f.exists():
                    continue
                ev = json.load(open(f))["evals"]
                ax.plot([e["u"] for e in ev], [e["obs_mse"][h] for e in ev], ls, color=COL[v], lw=2,
                        marker="o" if mode == "xfer" else None, ms=3,
                        label=f"{v} {'walker-init' if mode == 'xfer' else 'scratch'}")
                if r_ == 0:
                    best = min(ev, key=lambda e: e["obs_mse"][7])
                    rows.append((n, v, mode, ev[0]["obs_mse"][7] if mode == "xfer" else float("nan"),
                                 ev[-1]["u"], ev[-1]["obs_mse"][0], ev[-1]["obs_mse"][7], ev[-1]["obs_mse"][15],
                                 best["obs_mse"][7], best["u"], ev[-1]["ret8_r2"]))
        ax.set(title=f"cheetah test {hn} error, {n} training episodes", xlabel="fine-tune update", ylabel=f"{hn} obs MSE")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
axs[0, 0].legend(fontsize=7, ncol=2)
fig.suptitle("walker -> cheetah: does walker pretraining (and slot gating) help adapt to a new body?")
fig.tight_layout()
fig.savefig(OUT / "gate_cheetah_adapt.png", dpi=130)
print(f"{'n':>4} {'variant':12s} {'mode':8s} 0shot_h8   u     h1     h8     h16  | best h8 @u    R2")
for r in rows:
    print(f"{r[0]:4d} {r[1]:12s} {r[2]:8s} {r[3]:7.3f}  {r[4]:5d} {r[5]:.4f} {r[6]:.4f} {r[7]:.4f} | {r[8]:.4f} @{r[9]:<5d} {r[10]:.3f}")

dev = torch.device("cuda")


def mean_gate(v, ckpt, data):
    ds = torch.load(data, map_location="cpu", weights_only=False)
    nz = {k: x.to(dev) for k, x in ds["nz"].items()}
    O = ((ds["test"]["O"].to(dev) - nz["mu"].view(1, 1, -1)) / nz["sd"].view(1, 1, -1)).unsqueeze(2)
    A = (ds["test"]["A"].to(dev) - nz["amu"]) / nz["asd"]
    wm = VARIANTS[v]().to(dev)
    wm.load_state_dict(torch.load(ckpt, map_location=dev)["wm"])
    wm.eval()
    with torch.no_grad():
        n = min(40, O.shape[0])
        st, vis, Gs = wm.init_state(n, dev), torch.ones(n, 1, device=dev), []
        for t in range(120):
            st, _ = wm.assimilate(st, O[:n, t], vis)
            st, _ = wm.evolve(st, A[:n, t], DT)
            if t >= 20:
                Gs.append(wm.gates(st))
    return torch.stack(Gs).mean((0, 1)).cpu().numpy()


cols = [("walker model", "runs/{v}_s0.pt", "walker_walk_dataset.pt", W_OBS),
        ("walker-init, cheetah 20 eps", "runs_cheetah/{v}_xfer_n20.pt", "cheetah_run_dataset.pt", C_OBS),
        ("walker-init, cheetah 760 eps", "runs_cheetah/{v}_xfer_n760.pt", "cheetah_run_dataset.pt", C_OBS),
        ("scratch, cheetah 760 eps", "runs_cheetah/{v}_scratch_n760.pt", "cheetah_run_dataset.pt", C_OBS)]
fig, axs = plt.subplots(2, 4, figsize=(15, 8))
for i, v in enumerate(["gate_static", "gate_dyn"]):
    for j, (name, ck, data, lab) in enumerate(cols):
        ax = axs[i, j]
        f = OUT / ck.format(v=v)
        if not f.exists():
            ax.axis("off")
            continue
        G = mean_gate(v, f, OUT / data)
        ax.imshow(G, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for a in range(15):
            for b in range(3):
                ax.text(b, a, f"{G[a, b]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if G[a, b] < 0.6 else "black")
        ax.set_xticks(range(3), [f"slot {k}" for k in range(3)], fontsize=7)
        ax.set_yticks(range(15), lab, fontsize=7)
        ax.set_title(f"{v}: {name}", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "gate_cheetah_maps.png", dpi=130)
print("saved", OUT / "gate_cheetah_adapt.png", OUT / "gate_cheetah_maps.png")
