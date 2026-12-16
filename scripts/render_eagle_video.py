#!/usr/bin/env python3
"""Render a 1080p video of the Self-Supervised Eagle PCN flying over 2D terrain & clouds with its emergent cognitive map."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, Polygon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurons.benchmarks.eagle_landscape import EagleLandscapeConfig, TopographicLandscape
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from scripts.run_eagle_landscape import eval_eagle_flights


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render 1080p Self-Supervised Eagle Cognitive-Map Video")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--layer", type=str, default="x1", choices=("x1", "x2", "x3"))
    p.add_argument("--steps", type=int, default=200, help="Flight steps (dt=0.05 -> 10.0s)")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--output", type=str, default="outputs/eagle_clouds/eagle_cognitive_map.mp4")
    return p.parse_args()


def _fit_pose_probe(pcn: DeepHierarchicalPCNet, land: TopographicLandscape, layer_key: str) -> torch.nn.Module:
    """Fit a compact 2-layer Tanh probe x_l -> [x, y, sin θ, cos θ] strictly on separate calibration flights."""
    gen = torch.Generator().manual_seed(7777)
    poses, vw, patches = land.sample_flight_batch(48, 100, generator=gen)
    ev = eval_eagle_flights(pcn, land, poses, vw, patches, cloud_range=None)
    burn = 15
    X = torch.tensor(ev[layer_key][burn:].reshape(-1, ev[layer_key].shape[-1]), dtype=torch.float32)
    p = poses[1 + burn :].numpy().reshape(-1, 3)
    Y = torch.tensor(np.column_stack([p[:, 0], p[:, 1], np.sin(p[:, 2]), np.cos(p[:, 2])]), dtype=torch.float32)
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], 128),
        torch.nn.Tanh(),
        torch.nn.Linear(128, 128),
        torch.nn.Tanh(),
        torch.nn.Linear(128, 4),
    )
    opt = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=1e-4)
    for _ in range(260):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(net(X), Y)
        loss.backward()
        opt.step()
    return net


def render_video(args: argparse.Namespace) -> Path:
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg_d = {k: (tuple(v) if isinstance(v, list) else v) for k, v in ckpt["pcn_config"].items()}
    pcn = DeepHierarchicalPCNet(DeepNetworkConfig(**cfg_d))
    pcn.load_state_dict(ckpt["pcn_state_dict"])
    l_cfg = EagleLandscapeConfig(**ckpt["landscape_config"])
    land = TopographicLandscape(l_cfg)

    probe_net = _fit_pose_probe(pcn, land, args.layer)

    # Generate 1 unseen soaring flight with TWO zero-shot cloud banks!
    gen = torch.Generator().manual_seed(2026)
    poses, vw, patches = land.sample_flight_batch(1, args.steps, generator=gen)
    cloud_ranges = [(55, 78), (130, 153)]

    # Run evaluation with both cloud banks
    T = args.steps
    P = l_cfg.patch_grid
    P2 = P * P
    D = pcn.config.layer_dims[0]
    from scripts.run_eagle_landscape import step_eagle_pcn

    st = pcn.init_state(batch_size=1)
    pred_patches = np.empty((T, P, P), dtype=np.float32)
    true_patches = patches[1:, 0, :P2].numpy().reshape(T, P, P)
    feats = np.empty((T, D), dtype=np.float32)
    in_cloud = np.zeros(T, dtype=bool)
    for c0, c1 in cloud_ranges:
        in_cloud[c0:c1] = True

    with torch.no_grad():
        for t in range(T):
            vm = torch.zeros(1, 1) if in_cloud[t] else None
            st, preds, _, posts = step_eagle_pcn(pcn, st, patches[t], vw[t], l_cfg.dt, vis_mask=vm)
            pred_patches[t] = preds[0][0, :P2].numpy().reshape(P, P)
            feats[t] = posts[("x1", "x2", "x3").index(args.layer)][0].numpy()

        dec = probe_net(torch.tensor(feats, dtype=torch.float32)).numpy()  # (T, 4) -> [x, y, sin, cos]
    dec_xy = dec[:, :2]
    dec_th = np.arctan2(dec[:, 2], dec[:, 3])
    true_pose = poses[1:, 0].numpy()  # (T, 3)
    true_xy = true_pose[:, :2]
    true_th = true_pose[:, 2]
    t_all = np.arange(T, dtype=np.float64) * l_cfg.dt
    pos_err = np.linalg.norm(true_xy - dec_xy, axis=-1)
    patch_mse = np.mean((pred_patches - true_patches) ** 2, axis=(1, 2))

    ss_res_x = float(np.sum((true_xy[15:, 0] - dec_xy[15:, 0]) ** 2))
    ss_tot_x = float(np.sum((true_xy[15:, 0] - true_xy[15:, 0].mean()) ** 2)) + 1e-8
    ss_res_y = float(np.sum((true_xy[15:, 1] - dec_xy[15:, 1]) ** 2))
    ss_tot_y = float(np.sum((true_xy[15:, 1] - true_xy[15:, 1].mean()) ** 2)) + 1e-8
    r2_xy = 0.5 * ((1.0 - ss_res_x / ss_tot_x) + (1.0 - ss_res_y / ss_tot_y))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width, height, dpi = 1920, 1080, 120
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#0b0e15")
    gs = fig.add_gridspec(3, 3, width_ratios=[1.65, 0.72, 0.72], height_ratios=[1.05, 0.95, 0.95], wspace=0.22, hspace=0.38)
    fig.subplots_adjust(left=0.04, right=0.97, top=0.84, bottom=0.06)

    ax_map = fig.add_subplot(gs[:, 0])
    ax_p_true = fig.add_subplot(gs[0, 1])
    ax_p_pred = fig.add_subplot(gs[0, 2])
    ax_err = fig.add_subplot(gs[1, 1:])
    ax_mse = fig.add_subplot(gs[2, 1:])

    for ax in (ax_map, ax_p_true, ax_p_pred, ax_err, ax_mse):
        ax.set_facecolor("#121722")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#2e3748")

    # Topographic map background
    xs, ys, H = land.grid_map(res=140)
    ax_map.contourf(xs, ys, H, levels=24, cmap="terrain", alpha=0.84, zorder=1)
    ax_map.contour(xs, ys, H, levels=12, colors="#0f172a", linewidths=0.5, alpha=0.35, zorder=2)
    lim = l_cfg.arena_half * 1.12
    ax_map.set_xlim(-lim, lim)
    ax_map.set_ylim(-lim, lim)
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("World x (m) — NEVER GIVEN TO THE EAGLE!", color="#94a3b8", fontsize=9.5)
    ax_map.set_ylabel("World y (m) — NEVER GIVEN TO THE EAGLE!", color="#94a3b8", fontsize=9.5)
    ax_map.set_title(
        f"Emergent Cognitive Map in {args.layer} (Mean Err: {pos_err[15:].mean():.2f} m | Pose R²: {r2_xy:.2f})",
        color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10,
    )

    true_trail, = ax_map.plot([], [], color="#0f172a", lw=2.6, label="True Eagle Path", zorder=5)
    dec_trail, = ax_map.plot([], [], color="#f43f5e", lw=2.2, ls="--", label=f"Decoded PCN Map ({args.layer})", zorder=6)
    fov_poly = Polygon(np.zeros((4, 2)), closed=True, fc="none", ec="#facc15", lw=1.8, ls=":", zorder=7)
    ax_map.add_patch(fov_poly)
    eagle_tri = Polygon(np.zeros((3, 2)), closed=True, fc="#38bdf8", ec="#0f172a", lw=1.6, zorder=9)
    ax_map.add_patch(eagle_tri)
    dec_dot = Circle((0.0, 0.0), 0.085, fc="#f43f5e", ec="#ffffff", lw=1.6, zorder=10)
    ax_map.add_patch(dec_dot)
    cloud_badge = ax_map.text(0.0, lim * 0.88, "", color="#fb923c", ha="center", fontsize=12.5, fontweight="bold",
                              bbox=dict(fc="#0f172a", ec="#fb923c", alpha=0.85, boxstyle="round,pad=0.3"), zorder=12)
    cloud_badge.set_visible(False)
    ax_map.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=9)

    # 5x5 Egocentric patch views (True vs Predicted)
    vmin, vmax = float(np.percentile(H, 2)), float(np.percentile(H, 98))
    im_true = ax_p_true.imshow(true_patches[0], cmap="terrain", vmin=vmin, vmax=vmax, interpolation="bilinear")
    im_pred = ax_p_pred.imshow(pred_patches[0], cmap="terrain", vmin=vmin, vmax=vmax, interpolation="bilinear")
    ax_p_true.set_title(f"True {P}×{P} Egocentric View", color="#f8fafc", fontsize=10, fontweight="bold")
    ax_p_pred.set_title(f"PCN Predicted {P}×{P} View", color="#f8fafc", fontsize=10, fontweight="bold")
    for ax_p in (ax_p_true, ax_p_pred):
        ax_p.set_xticks([])
        ax_p.set_yticks([])

    # Time series panels
    ax_err.set_title(f"Emergent Cognitive-Map Position Error ||x̂ - x|| (m) — NEVER Supervised on (x, y)!", color="#f8fafc", fontsize=10, fontweight="bold")
    ax_err.set_xlim(0.0, float(t_all[-1]))
    ax_err.set_ylim(0.0, max(1.0, float(np.percentile(pos_err[15:], 99)) * 1.25))
    err_line, = ax_err.plot([], [], color="#f43f5e", lw=2.1)

    ax_mse.set_title(f"Self-Supervised {P}×{P} Landscape Prediction Error (MSE)", color="#f8fafc", fontsize=10, fontweight="bold")
    ax_mse.set_xlabel("Flight Time (s)", color="#94a3b8", fontsize=9)
    ax_mse.set_xlim(0.0, float(t_all[-1]))
    ax_mse.set_ylim(0.0, max(0.35, float(np.percentile(patch_mse[15:], 98)) * 1.35))
    mse_line, = ax_mse.plot([], [], color="#38bdf8", lw=2.0)

    for ax_ts in (ax_err, ax_mse):
        for c0, c1 in cloud_ranges:
            ax_ts.axvspan(c0 * l_cfg.dt, c1 * l_cfg.dt, color="#f97316", alpha=0.20)

    fig.text(
        0.5, 0.955,
        "Self-Supervised Soaring Eagle — Emergent Spatial Cognitive Map from Landscape Vision + [v, ω] ONLY (ZERO GPS!)",
        color="#f8fafc", fontsize=14.0, fontweight="bold", ha="center", va="center",
    )
    status_txt = fig.text(0.5, 0.900, "", color="#cbd5e1", fontsize=11.0, ha="center", va="center")

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(args.fps),
        "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        str(out_path),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    r = l_cfg.patch_radius
    box_loc = np.array([[r, -r], [r, r], [-r, r], [-r, -r]], dtype=np.float32)  # [fwd, right]
    tri_loc = np.array([[0.18, 0.0], [-0.12, 0.13], [-0.12, -0.13]], dtype=np.float32)

    try:
        for i in range(T):
            cx, cy, th = float(true_xy[i, 0]), float(true_xy[i, 1]), float(true_th[i])
            c, s = np.cos(th), np.sin(th)
            # Rotate local [fwd, right] to world [x, y]
            box_w = np.column_stack([cx + box_loc[:, 0] * c + box_loc[:, 1] * s, cy + box_loc[:, 0] * s - box_loc[:, 1] * c])
            tri_w = np.column_stack([cx + tri_loc[:, 0] * c + tri_loc[:, 1] * s, cy + tri_loc[:, 0] * s - tri_loc[:, 1] * c])
            fov_poly.set_xy(box_w)
            eagle_tri.set_xy(tri_w)
            dec_dot.set_center((float(dec_xy[i, 0]), float(dec_xy[i, 1])))

            lo = max(0, i - 70)
            true_trail.set_data(true_xy[lo : i + 1, 0], true_xy[lo : i + 1, 1])
            dec_trail.set_data(dec_xy[lo : i + 1, 0], dec_xy[lo : i + 1, 1])

            if in_cloud[i]:
                im_true.set_data(np.full((P, P), vmin, dtype=np.float32))
                ax_p_true.set_title("True View: CLOUD COVER (BLIND!)", color="#fb923c", fontsize=10, fontweight="bold")
                cloud_badge.set_text("☁ CLOUD BANK — ZERO VISION! PATH-INTEGRATING ON PCN MAP")
                cloud_badge.set_visible(True)
            else:
                im_true.set_data(true_patches[i])
                ax_p_true.set_title(f"True {P}×{P} Egocentric View", color="#f8fafc", fontsize=10, fontweight="bold")
                cloud_badge.set_visible(False)
            im_pred.set_data(pred_patches[i])

            ts = t_all[: i + 1]
            err_line.set_data(ts, pos_err[: i + 1])
            mse_line.set_data(ts, patch_mse[: i + 1])

            mode_lbl = "☁ BLIND IN CLOUDS" if in_cloud[i] else "CLEAR TERRAIN VIEW"
            status_txt.set_text(
                f"t = {t_all[i]:4.2f} s   |   {mode_lbl}   |   True = ({cx:+.2f}, {cy:+.2f}) m   |   Decoded Map = ({dec_xy[i,0]:+.2f}, {dec_xy[i,1]:+.2f}) m   |   Err = {pos_err[i]:.2f} m"
            )
            status_txt.set_color("#fb923c" if in_cloud[i] else "#4ade80")

            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            proc.stdin.write(buf.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
        plt.close(fig)

    print(f"Saved Eagle video to {out_path}")
    return out_path


if __name__ == "__main__":
    render_video(parse_args())
