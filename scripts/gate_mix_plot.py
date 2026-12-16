#!/usr/bin/env python3
"""Walker + cheetah mixed training: one model for both bodies (no ID / one-hot body ID on the action) vs single-body
models with the same number of samples per body (walker-only and cheetah-only at 10k updates). Gate maps are
computed separately on walker and cheetah test data, to see whether slots are shared or split by body."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from wm_ablation import VARIANTS, DT  # noqa: E402

A = ROOT / "outputs/wm_ablation"
M = A / "runs_mix"
V = ["flat128", "pcn_e2e", "gate_static", "gate_dyn", "gate_qctx", "gate_direct"]
COL = {"flat128": "#222222", "pcn_e2e": "#888888", "gate_static": "#1f6fd1", "gate_dyn": "#d1501f",
       "gate_qctx": "#2a9d5c", "gate_direct": "#8e44ad"}
GV = ["gate_static", "gate_dyn", "gate_qctx", "gate_direct"]
W_OBS = ["rootz", "rooty s", "rooty c", "R hip s", "R hip c", "R knee s", "R knee c", "R ankle s", "R ankle c",
         "L hip s", "L hip c", "L knee s", "L knee c", "L ankle s", "L ankle c"]
C_OBS = ["rootz", "rooty s", "rooty c", "bthigh s", "bthigh c", "bshin s", "bshin c", "bfoot s", "bfoot c",
         "fthigh s", "fthigh c", "fshin s", "fshin c", "ffoot s", "ffoot c"]


def at(ev, u):
    m = [e for e in ev if e["u"] == u]
    return m[0] if m else ev[-1]


print(f"{'variant':12s} {'setting':14s} | walker h1    h8     h16  | cheetah h1   h8     h16")
rows = {}
for v in V:
    fw = A / f"runs/{v}_s0.json"
    if fw.exists():
        w1 = at(json.load(open(fw))["evals"], 10000)
        f = M / f"{v}_cheetah_only.json"
        c1 = at(json.load(open(f))["evals"], 10000) if f.exists() else None
        rows[(v, "single body")] = (w1["obs_mse"], c1["obs_mse"] if c1 else None)
    for k, name in (("mix", "mixed, no ID"), ("mixid", "mixed + ID")):
        f = M / f"{v}_{k}.json"
        if f.exists():
            e = json.load(open(f))["evals"][-1]
            rows[(v, name)] = (e["obs_mse"], e["b2"]["obs_mse"], e["u"])
for (v, name), r in rows.items():
    w, c = r[0], r[1]
    cs = f"{c[0]:.4f} {c[7]:.4f} {c[15]:.4f}" if c else "   -"
    print(f"{v:12s} {name:14s} | {w[0]:.4f} {w[7]:.4f} {w[15]:.4f} | {cs}" + (f"   (u{r[2]})" if len(r) > 2 else ""))

fig, axs = plt.subplots(1, 2, figsize=(14, 5))
for v in V:
    for k, ls in (("mix", "-"), ("mixid", "--")):
        f = M / f"{v}_{k}.json"
        if not f.exists():
            continue
        ev = json.load(open(f))["evals"]
        u = [e["u"] for e in ev]
        lab = f"{v} {'mixed' if k == 'mix' else 'mixed + body ID'}"
        axs[0].plot(u, [e["obs_mse"][7] for e in ev], ls, color=COL[v], lw=1.8, label=lab)
        axs[1].plot(u, [e["b2"]["obs_mse"][7] for e in ev], ls, color=COL[v], lw=1.8, label=lab)
    if (v, "single body") not in rows:
        continue
    axs[0].scatter([20000], [rows[(v, "single body")][0][7]], marker="*", s=120, color=COL[v], zorder=5)
    if rows[(v, "single body")][1]:
        axs[1].scatter([20000], [rows[(v, "single body")][1][7]], marker="*", s=120, color=COL[v], zorder=5)
for ax, b in zip(axs, ("walker", "cheetah")):
    ax.set(title=f"{b} test h8 error (star = {b}-only model, same # {b} samples)", xlabel="update (mixed: half batch per body)",
           ylabel="h8 obs MSE")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
axs[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(A / "gate_mix.png", dpi=130)

dev = torch.device("cuda")


def mean_gate(v, ckpt, data, body_id):
    ds = torch.load(data, map_location="cpu", weights_only=False)
    nz = {k: x.to(dev) for k, x in ds["nz"].items()}
    O = ((ds["test"]["O"].to(dev) - nz["mu"].view(1, 1, -1)) / nz["sd"].view(1, 1, -1)).unsqueeze(2)
    Ac = (ds["test"]["A"].to(dev) - nz["amu"]) / nz["asd"]
    nA = 6
    if body_id is not None:
        idv = torch.zeros(*Ac.shape[:-1], 2, device=dev)
        idv[..., body_id] = 1.0
        Ac, nA = torch.cat([Ac, idv], -1), 8
    wm = VARIANTS[v](nA).to(dev)
    wm.load_state_dict(torch.load(ckpt, map_location=dev)["wm"])
    wm.eval()
    with torch.no_grad():
        n = min(40, O.shape[0])
        st, vis, Gs = wm.init_state(n, dev), torch.ones(n, 1, device=dev), []
        for t in range(120):
            st, _ = wm.assimilate(st, O[:n, t], vis)
            st, _ = wm.evolve(st, Ac[:n, t], DT)
            if t >= 20:
                Gs.append(wm.gates(st))
    G = torch.stack(Gs)                                    # (T, B, J, n)
    return G.mean((0, 1)).cpu().numpy(), float(G.std(0).mean())


cols = [(v, k) for v in GV for k in ("mix", "mixid")]
fig, axs = plt.subplots(2, len(cols), figsize=(3.7 * len(cols), 8))
print(f"\n{'gate':12s} {'setting':6s} | temporal sd walker / cheetah | mean |G_walker - G_cheetah|")
for j, (v, k) in enumerate(cols):
    f = M / f"{v}_{k}.pt"
    Gb, sdb = [], []
    for i, (data, lab, bid) in enumerate((("walker_walk_dataset.pt", W_OBS, 0), ("cheetah_run_dataset.pt", C_OBS, 1))):
        ax = axs[i, j]
        if not f.exists():
            ax.axis("off")
            continue
        G, gsd = mean_gate(v, f, A / data, bid if k == "mixid" else None)
        Gb.append(G), sdb.append(gsd)
        ax.imshow(G, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for a in range(15):
            for b in range(3):
                ax.text(b, a, f"{G[a, b]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if G[a, b] < 0.6 else "black")
        ax.set_xticks(range(3), [f"slot {q}" for q in range(3)], fontsize=7)
        ax.set_yticks(range(15), lab, fontsize=7)
        ax.set_title(f"{v} {'mixed' if k == 'mix' else '+ID'} on {'walker' if i == 0 else 'cheetah'} (sd_t {gsd:.3f})", fontsize=8)
    if len(Gb) == 2:
        print(f"{v:12s} {k:6s} | {sdb[0]:.3f} / {sdb[1]:.3f}                  | {abs(Gb[0] - Gb[1]).mean():.3f}")
fig.tight_layout()
fig.savefig(A / "gate_mix_maps.png", dpi=130)
print("saved", A / "gate_mix.png", A / "gate_mix_maps.png")
