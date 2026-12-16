"""Plots for TEM-Hopfield vs baselines on the fixed Eagle benchmark -> outputs/tem_eagle/tem_hop.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("outputs/tem_eagle")
V = [("gru", "GRU", "#7f7f7f"), ("hop", "TEM-Hopfield", "#0072b2"), ("hop_oracle", "TEM-Hopfield, true-pose g", "#009e73")]
MODES = [("ego", "egocentric patch"), ("north", "north-up patch")]
logs = {(v, o): json.load(open(OUT / f"v2_{v}_{o}.json")) for v, _, _ in V for o, _ in MODES if (OUT / f"v2_{v}_{o}.json").exists()}

fig, ax = plt.subplots(2, 3, figsize=(18, 9))
for row, (o, oname) in enumerate(MODES):
    a0, a1, a2 = ax[row]
    w = 0.26
    for i, (v, lab, c) in enumerate(V):
        if (v, o) not in logs: continue
        r = logs[(v, o)]["evals"][-1]
        vals = [r["short"]["blind_rev"], r["short"]["blind_nov"], r["long"]["blind_rev"], r["long"]["blind_nov"]]
        a0.bar(np.arange(4) + (i - 1) * w, vals, w, color=c, label=lab)
        a1.plot(np.arange(1, 41), r["long"]["blind_curve"], c=c, lw=2, label=lab)
        e = logs[(v, o)]["evals"]
        a2.plot([x["u"] for x in e], [x["short"]["blind_rev"] for x in e], c=c, lw=2, label=lab + " (200-step)")
        a2.plot([x["u"] for x in e], [x["long"]["blind_rev"] for x in e], c=c, lw=2, ls="--")
    if logs:
        r = next(x for k, x in logs.items() if k[1] == o)["evals"][-1]
        a0.axhline(r["short"]["persist_blind"], ls=":", c="k", lw=1)
    a0.set_xticks(range(4)); a0.set_xticklabels(["200-step flight\nrevisited", "200-step flight\nnever seen", "400-step flight\nrevisited", "400-step flight\nnever seen"], fontsize=9)
    a0.set_ylabel("patch MSE in cloud"); a0.set_title(f"{oname}: error inside a 40-step cloud (dotted = hold last patch)")
    a1.set_xlabel("steps into cloud (400-step flight)"); a1.set_ylabel("patch MSE"); a1.set_title(f"{oname}: error vs time blind")
    a2.set_xlabel("update"); a2.set_ylabel("cloud MSE at revisited places"); a2.set_title(f"{oname}: learning (solid 200, dashed 400 steps)")
    for a in (a0, a1, a2): a.grid(alpha=0.3)
    a0.legend(fontsize=8); a2.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "tem_hop.png", dpi=105)

print("%-22s %-6s %8s %8s %8s | %8s %8s %8s | probe(m) short/long" % ("model", "flight", "vis", "vis_rev", "vis_nov", "bl_all", "bl_rev", "bl_nov"))
for (v, o), lg in logs.items():
    r = lg["evals"][-1]
    for k in ("short", "long"):
        q = r[k]
        print("%-22s %-6s %8.4f %8.4f %8.4f | %8.3f %8.3f %8.3f | %.2f" % (f"{v}_{o}" if k == "short" else "", k, q["vis_all"], q["vis_rev"], q["vis_nov"], q["blind_all"], q["blind_rev"], q["blind_nov"], q["probe_err_m"]))
    print("%-22s u%d, %.0f min" % ("", r["u"], r["time"] / 60))
print("saved", OUT / "tem_hop.png")
