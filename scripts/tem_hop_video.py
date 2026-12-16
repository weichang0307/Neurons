"""Videos of test flights on NEW landscapes: true patch vs GRU / TEM-Hopfield / true-pose predictions.
Usage: python3 scripts/tem_hop_video.py [n_videos]  -> outputs/tem_eagle/videos/flight_*.mp4"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import numpy as np
import torch

sys.path.insert(0, "scripts")
import tem_eagle as T

T.configure(ripple=0.0, arena=1.0, north=False, land="mosaic", ncell=100, patch=25, fixhead=True)
OUT = Path("outputs/tem_eagle/videos_map"); OUT.mkdir(parents=True, exist_ok=True)
M = [("v6_gru_fixhead", "gru", "GRU", "#7f7f7f"), ("v7_hop256_fixhead", "hop256", "TEM-Hop p=256", "#0072b2"), ("v8_map_fixhead", "map", "Feature-map memory", "#d55e00")]
C0, CL, TT = 300, 40, 400

te = T.make_test(n=256, T=TT, c0=C0, seed=999)
gg = torch.Generator(device=T.dev).manual_seed(999)
land = T.sample_lands(256, gg)            # same generator sequence as make_test -> identical landscapes
assert torch.allclose(T.render(land, te["poses"]), te["xs"], atol=1e-5)

preds, corr = {}, None
with torch.no_grad():
    for tag, v, _, _ in M:
        m = (T.make("hop", 256) if v == "hop256" else T.make(v)).to(T.dev); m.load_state_dict(torch.load(f"outputs/tem_eagle/{tag}.pt")); m.eval()
        P, Cw = [], []
        for i in range(0, 256, 64):
            s = slice(i, i + 64)
            p, _, info = m(te["xs"][:, s], te["vw"][:, s], te["mask"][:, s], te["rp"][:, s])
            P.append(p)
            if v == "hop256": Cw.append(info["corr"])
        preds[v] = torch.cat(P, 1).cpu().numpy()            # (T, N, 25) predictions of x_1..x_T
        if v == "hop256": corr = torch.cat(Cw, 1).cpu().numpy()  # (T, N) correction strength

xs = te["xs"].cpu().numpy(); pos = te["poses"].cpu().numpy()
# pick flights whose cloud segment revisits earlier ground the most
rev = np.zeros(256)
for n in range(256):
    dd = np.linalg.norm(pos[:C0, n, None, :2] - pos[None, C0:C0 + CL, n, :2], axis=-1).min(0)
    rev[n] = (dd < 0.12).mean()
order = np.argsort(-rev)
nvid = int(sys.argv[1]) if len(sys.argv) > 1 else 2
picks = [order[0], order[3], order[len(order) // 2]][:nvid]


def land_grid(n, res=90):
    xs_ = np.linspace(-T.AH * 1.15, T.AH * 1.15, res, dtype=np.float32)
    gx, gy = np.meshgrid(xs_, xs_, indexing="xy")
    pts = torch.tensor(np.stack([gx, gy], -1).reshape(1, -1, 2), device=T.dev)
    one = {k: v[n:n + 1] for k, v in land.items() if torch.is_tensor(v) and k != "img"}
    h = ((T._raw(one, pts) - one["mu"][:, None]) / one["sd"][:, None]).reshape(res, res).cpu().numpy()
    return xs_, h


for vi, n in enumerate(picks):
    gx, H = land_grid(n)
    err = {v: ((preds[v][:, n] - xs[1:, n]) ** 2).mean(-1) for _, v, _, _ in M}
    fig = plt.figure(figsize=(15, 8.2))
    gs = fig.add_gridspec(3, 5, height_ratios=[1, 1, 0.9])
    axm = fig.add_subplot(gs[:2, :2])
    axm.imshow(H, origin="lower", extent=[gx[0], gx[-1], gx[0], gx[-1]], cmap="terrain", vmin=-2.5, vmax=2.5)
    axm.set_title(f"New landscape #{n} (never seen in training)", fontsize=11)
    trail, = axm.plot([], [], c="k", lw=1.2, alpha=0.7)
    ctrail, = axm.plot([], [], c="red", lw=2.0)
    eg, = axm.plot([], [], "o", c="red", ms=8, mec="k")
    arr = [axm.annotate("", xy=(0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2))]
    box, = axm.plot([], [], c="w", lw=1)
    axm.set_xticks([]); axm.set_yticks([])
    titles = ["True patch (next step)"] + [lab for _, _, lab, _ in M]
    ims, axp = [], []
    for k, ttl in enumerate(titles):
        a = fig.add_subplot(gs[k // 2, 2 + k % 2])
        ims.append(a.imshow(np.zeros((T.P, T.P)), cmap="terrain", vmin=-2.5, vmax=2.5))
        a.set_title(ttl, fontsize=10, color=("k" if k == 0 else M[k - 1][3])); a.set_xticks([]); a.set_yticks([])
        axp.append(a)
    axs = fig.add_subplot(gs[:2, 4]); axs.axis("off")
    status = axs.text(0.0, 0.95, "", fontsize=12, va="top", family="monospace", transform=axs.transAxes)
    axe = fig.add_subplot(gs[2, :])
    for _, v, lab, c in M:
        axe.plot(np.arange(1, TT + 1), err[v], c=c, lw=1.4, label=lab)
    axe.axvspan(C0, C0 + CL, color="lightgray", alpha=0.6, label="cloud (blind)")
    axe.set_yscale("log"); axe.set_ylim(1e-4, 5); axe.set_xlim(0, TT)
    axe.set_xlabel("step"); axe.set_ylabel("patch MSE"); axe.legend(loc="upper left", fontsize=8, ncol=4)
    cur = axe.axvline(0, c="k", lw=1)

    frames = list(range(0, 260, 3)) + list(range(260, TT, 1))

    def upd(t):
        trail.set_data(pos[:min(t + 1, C0), n, 0], pos[:min(t + 1, C0), n, 1])
        if t >= C0:
            ctrail.set_data(pos[C0:min(t + 1, C0 + CL), n, 0], pos[C0:min(t + 1, C0 + CL), n, 1])
        else:
            ctrail.set_data([], [])
        x, y, th = pos[t, n]
        eg.set_data([x], [y])
        arr[0].remove()
        arr[0] = axm.annotate("", xy=(x + 0.25 * np.cos(th), y + 0.25 * np.sin(th)), xytext=(x, y), arrowprops=dict(arrowstyle="->", lw=2, color="k"))
        tn = min(t, TT - 1)                     # prediction index tn predicts x_{tn+1}
        ims[0].set_data(xs[tn + 1, n].reshape(T.P, T.P))
        for k, (_, v, _, _) in enumerate(M):
            ims[k + 1].set_data(preds[v][tn, n].reshape(T.P, T.P))
        blind = C0 <= tn + 1 < C0 + CL
        dmin = np.linalg.norm(pos[:max(1, min(tn - 19, C0)), n, :2] - pos[tn + 1, n, :2], axis=-1).min()
        where = "REVISIT" if dmin < 0.12 else ("never seen" if dmin > 0.6 else "near seen")
        lines = [f"step {t:3d}", "CLOUD: flying blind" if blind else "clear sky", f"place: {where}", "", "patch error:"]
        lines += [f"  {lab:<19s}{err[v][tn]:.3f}" for _, v, lab, _ in M]
        lines += ["", f"TEM-Hop correction k: {corr[tn, n]:.2f}"]
        status.set_text("\n".join(lines))
        status.set_color("red" if blind else "k")
        cur.set_xdata([t, t])
        return []

    ani = FuncAnimation(fig, upd, frames=frames, blit=False)
    fp = OUT / f"flight_{vi}_land{n}.mp4"
    ani.save(fp, writer=FFMpegWriter(fps=20, bitrate=2500), dpi=80)
    plt.close(fig)
    print("saved", fp, "revisit frac in cloud %.2f" % rev[n],
          " | cloud MSE: " + ", ".join(f"{lab} {err[v][C0 - 1:C0 + CL - 1].mean():.3f}" for _, v, lab, _ in M))
