"""Plots for TEM on multi-landscape Eagle -> outputs/tem_eagle/tem_eagle.png, tem_eagle_maps.png."""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, "scripts")
import tem_eagle as T

OUT = Path("outputs/tem_eagle")
V = [("gru", "GRU (no explicit memory)", "#7f7f7f"), ("tem_nocorr", "TEM, no correction", "#e69f00"),
     ("tem", "TEM (full)", "#0072b2"), ("tem_oracle", "TEM, true-pose g (ceiling)", "#009e73")]
logs = {v: json.load(open(OUT / f"{v}.json")) for v, _, _ in V if (OUT / f"{v}.json").exists()}

fig, ax = plt.subplots(1, 4, figsize=(20, 4.6))
# (a) blind error: revisit vs novel
w = 0.2
for i, (v, lab, c) in enumerate(V):
    if v not in logs: continue
    r = logs[v]["evals"][-1]
    ax[0].bar(np.arange(3) + (i - 1.5) * w, [r["blind_rev"], r["blind_nov"], r["vis_rev"] * 10], w, color=c, label=lab)
r = next(iter(logs.values()))["evals"][-1]
ax[0].axhline(r["persist_blind"], ls="--", c="k", lw=1); ax[0].text(2.3, r["persist_blind"] * 1.03, "persistence (blind)", ha="right", fontsize=8)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["in cloud:\nrevisited place", "in cloud:\nnever-seen place", "clear sky, revisit\n(next-step ×10)"])
ax[0].set_ylabel("patch MSE"); ax[0].set_title("Prediction error on NEW landscapes"); ax[0].legend(fontsize=8)
# (b) blind curve
for v, lab, c in V:
    if v in logs: ax[1].plot(np.arange(1, 41), logs[v]["evals"][-1]["blind_curve"], c=c, lw=2, label=lab)
ax[1].set_xlabel("steps into cloud"); ax[1].set_ylabel("patch MSE"); ax[1].set_title("Error while flying blind (40-step cloud)")
# (c) learning curve, blind revisit
for v, lab, c in V:
    if v in logs:
        e = logs[v]["evals"]; ax[2].plot([x["u"] for x in e], [x["blind_rev"] for x in e], c=c, lw=2, label=lab)
ax[2].set_xlabel("update"); ax[2].set_ylabel("blind MSE, revisited"); ax[2].set_title("Learning: memory use on revisits")
# (d) localization probe
for i, (v, lab, c) in enumerate(V):
    if v in logs: ax[3].bar(i, logs[v]["evals"][-1]["probe_err_m"], color=c)
ax[3].set_xticks(range(len(V))); ax[3].set_xticklabels([l.split(" (")[0].replace(", ", "\n") for _, l, _ in V], fontsize=8)
ax[3].set_ylabel("linear probe position error (m)"); ax[3].set_title("Is position readable from latent?")
for a in ax: a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT / "tem_eagle.png", dpi=110)

print("%-12s %8s %8s %8s %8s %8s %8s %6s" % ("model", "vis", "vis_rev", "vis_nov", "bl_all", "bl_rev", "bl_nov", "probe"))
for v, _, _ in V:
    if v in logs:
        r = logs[v]["evals"][-1]
        print("%-12s %8.4f %8.4f %8.4f %8.3f %8.3f %8.3f %6.2f" % (v, r["vis_all"], r["vis_rev"], r["vis_nov"], r["blind_all"], r["blind_rev"], r["blind_nov"], r["probe_err_m"]))
print("persistence: vis %.4f blind %.3f | frac revisited in cloud %.2f" % (r["persist_vis"], r["persist_blind"], r["frac_rev_blind"]))

# ---- rate maps of TEM 'where' units over start-relative position
if (OUT / "tem.pt").exists():
    m = T.make("tem").to(T.dev); m.load_state_dict(torch.load(OUT / "tem.pt")); m.eval()
    te = T.make_test(n=512, T=400, seed=7); te["mask"][:] = True
    G = []
    with torch.no_grad():
        for i in range(0, 512, 128):
            s = slice(i, i + 128); G.append(m(te["xs"][:, s], te["vw"][:, s], te["mask"][:, s])[1])
    g = torch.cat(G, 1).reshape(-1, m.dg).cpu().numpy()
    rp = te["rp"].reshape(-1, 4).cpu().numpy()
    nb, lim = 24, 2.4
    ix = np.clip(((rp[:, 0] + lim) / (2 * lim) * nb).astype(int), 0, nb - 1)
    iy = np.clip(((rp[:, 1] + lim) / (2 * lim) * nb).astype(int), 0, nb - 1)
    cnt = np.zeros((nb, nb)); np.add.at(cnt, (iy, ix), 1)
    var = g.var(0); units = np.argsort(-var)[:16]
    fig, axs = plt.subplots(2, 8, figsize=(20, 5.4))
    for k, u in enumerate(units):
        s = np.zeros((nb, nb)); np.add.at(s, (iy, ix), g[:, u])
        mp = np.where(cnt > 20, s / np.maximum(cnt, 1), np.nan)
        a = axs.flat[k]; a.imshow(mp, origin="lower", extent=[-lim, lim, -lim, lim], cmap="viridis")
        a.set_title(f"unit {u}", fontsize=8); a.set_xticks([]); a.set_yticks([])
    fig.suptitle("TEM 'where' (g) units: mean activity vs start-relative position, 512 new landscapes")
    plt.tight_layout(); plt.savefig(OUT / "tem_eagle_maps.png", dpi=100)
print("saved", OUT / "tem_eagle.png", OUT / "tem_eagle_maps.png")
