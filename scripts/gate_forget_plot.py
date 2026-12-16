#!/usr/bin/env python3
"""More slots vs forgetting: walker (ID 0) -> cheetah (ID 1). Walker test error tracked during cheetah fine-tuning
(forgetting curve) + cheetah learning curve; per-slot usage by body (mean gate mass per slot on walker vs cheetah
data) before and after the cheetah stage."""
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

A = ROOT / "outputs/wm_ablation"
F = A / "runs_forget"
V = ["flat128", "gate_qctx", "gate_qctx8", "gate_qctx8k2", "gate_qctx8k2s"]
LAB = {"flat128": "flat128", "gate_qctx": "3 slots", "gate_qctx8": "8 slots", "gate_qctx8k2": "8 slots top-2",
       "gate_qctx8k2s": "8 slots top-2, state-matched"}
COL = {"flat128": "#222222", "gate_qctx": "#2a9d5c", "gate_qctx8": "#1f6fd1", "gate_qctx8k2": "#d1501f",
       "gate_qctx8k2s": "#8e44ad"}

fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
print(f"{'model':30s} walker h8: before  after-cheetah(u0->end)  forgot x | cheetah h8 end")
for v in V:
    fw, fc = F / f"{v}_walker.json", F / f"{v}_cheetah.json"
    if not (fw.exists() and fc.exists()):
        continue
    w0 = json.load(open(fw))["evals"][-1]["obs_mse"]
    ev = json.load(open(fc))["evals"]
    u = [e["u"] for e in ev]
    wh8 = [e["b2"]["obs_mse"][7] for e in ev]
    ch8 = [e["obs_mse"][7] for e in ev]
    axs[0].plot(u, wh8, "o-", color=COL[v], ms=3, lw=1.8, label=LAB[v])
    axs[0].axhline(w0[7], color=COL[v], ls=":", lw=1)
    axs[1].plot(u, [e["b2"]["obs_mse"][0] for e in ev], "o-", color=COL[v], ms=3, lw=1.8, label=LAB[v])
    axs[2].plot(u, ch8, "o-", color=COL[v], ms=3, lw=1.8, label=LAB[v])
    print(f"{LAB[v]:30s} {w0[7]:16.4f}  {wh8[0]:.4f} -> {wh8[-1]:.4f}      {wh8[-1] / w0[7]:5.2f} | {ch8[-1]:.4f}  (u{u[-1]})")
for ax, t in zip(axs, ["walker h8 during cheetah fine-tuning (dotted = before)", "walker h1 during cheetah fine-tuning",
                       "cheetah h8 (learning the new body)"]):
    ax.set(title=t, xlabel="cheetah fine-tune update", ylabel="obs MSE")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
axs[0].legend(fontsize=8)
fig.suptitle("More slots vs forgetting: walker (body ID 0) -> cheetah (body ID 1)")
fig.tight_layout()
fig.savefig(A / "gate_forget.png", dpi=130)

dev = torch.device("cuda")


def gate_on(v, ckpt, data, bid):
    ds = torch.load(A / data, map_location="cpu", weights_only=False)
    nz = {k: x.to(dev) for k, x in ds["nz"].items()}
    O = ((ds["test"]["O"].to(dev) - nz["mu"].view(1, 1, -1)) / nz["sd"].view(1, 1, -1)).unsqueeze(2)
    Ac = (ds["test"]["A"].to(dev) - nz["amu"]) / nz["asd"]
    idv = torch.zeros(*Ac.shape[:-1], 2, device=dev)
    idv[..., bid] = 1.0
    Ac = torch.cat([Ac, idv], -1)
    wm = VARIANTS[v](8).to(dev)
    wm.load_state_dict(torch.load(ckpt, map_location=dev)["wm"])
    wm.eval()
    with torch.no_grad():
        n = 40
        st, vis, Gs = wm.init_state(n, dev), torch.ones(n, 1, device=dev), []
        for t in range(120):
            st, _ = wm.assimilate(st, O[:n, t], vis)
            st, _ = wm.evolve(st, Ac[:n, t], DT)
            if t >= 20:
                Gs.append(wm.gates(st))
    return torch.stack(Gs).mean((0, 1)).cpu().numpy()           # (J, n)


GV = [v for v in V if v != "flat128"]
fig, axs = plt.subplots(len(GV), 3, figsize=(13, 3.0 * len(GV)))
print(f"\n{'model':30s} slot usage overlap walker vs cheetah (1 = same slots, 0 = disjoint)")
for i, v in enumerate(GV):
    fw, fc = F / f"{v}_walker.pt", F / f"{v}_cheetah.pt"
    if not (fw.exists() and fc.exists()):
        continue
    Gw0 = gate_on(v, fw, "walker_walk_dataset.pt", 0)
    Gw1 = gate_on(v, fc, "walker_walk_dataset.pt", 0)
    Gc1 = gate_on(v, fc, "cheetah_run_dataset.pt", 1)
    for j, (G, t) in enumerate(((Gw0, "walker model, on walker"), (Gw1, "after cheetah, on walker (ID 0)"),
                                (Gc1, "after cheetah, on cheetah (ID 1)"))):
        ax = axs[i, j]
        ax.imshow(G, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_title(f"{LAB[v]}: {t}", fontsize=8)
        ax.set_xticks(range(G.shape[1]))
        ax.set_yticks([])
        ax.set_xlabel("slot", fontsize=7)
    uw, uc = Gw1.mean(0), Gc1.mean(0)                              # usage distribution over slots
    ov = float(np.minimum(uw, uc).sum())
    print(f"{LAB[v]:30s} {ov:.3f}   walker usage {np.round(uw, 2)}  cheetah usage {np.round(uc, 2)}")
fig.tight_layout()
fig.savefig(A / "gate_forget_maps.png", dpi=130)
print("saved", A / "gate_forget.png", A / "gate_forget_maps.png")
