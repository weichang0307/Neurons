#!/usr/bin/env python3
"""Render a 1080p video comparing Zero-GPS Eagle Navigation: Frozen Self-Supervised PCN+PPO vs Raw-Patch PPO."""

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
from matplotlib.patches import Circle, Polygon, Rectangle

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurons.benchmarks.eagle_landscape import EagleLandscapeConfig, TopographicLandscape
from neurons.bptt_free_control import GaussianActorCritic
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from scripts.run_eagle_navigation import (
    _causal_assimilate_eagle,
    _causal_evolve_eagle,
    action_to_vw,
    eval_navigation,
    extract_obs_feature,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render 1080p Zero-GPS Eagle Navigation Video (Novel Q3 Shortcut + Cloud Bank)")
    p.add_argument("--pcn-nav-ckpt", type=str, required=True)
    p.add_argument("--raw-nav-ckpt", type=str, required=True)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--output", type=str, default="outputs/eagle_nav_x2/eagle_zero_gps_nav.mp4")
    return p.parse_args()


def _load_nav(ckpt_path: str):
    ck = torch.load(ckpt_path, map_location="cpu")
    pcn_ck = torch.load(ck["pcn_checkpoint"], map_location="cpu")
    l_cfg = EagleLandscapeConfig(**pcn_ck["landscape_config"])
    land = TopographicLandscape(l_cfg)
    obs_source = ck["obs_source"]
    pcn = None
    if obs_source != "raw_patch":
        cfg_d = {k: (tuple(v) if isinstance(v, list) else v) for k, v in pcn_ck["pcn_config"].items()}
        pcn = DeepHierarchicalPCNet(DeepNetworkConfig(**cfg_d))
        pcn.load_state_dict(pcn_ck["pcn_state_dict"])
    ac = GaussianActorCritic(in_dim=int(ck["in_dim"]), act_dim=2, hidden_dim=64)
    ac.load_state_dict(ck["ac_state_dict"])
    nest_xy = torch.tensor(ck["nest_xy"], dtype=torch.float32)
    return pcn, ac, land, obs_source, nest_xy


def render_video(args: argparse.Namespace) -> Path:
    pcn, ac_pcn, land, obs_src, nest_xy = _load_nav(args.pcn_nav_ckpt)
    _, ac_raw, _, _, _ = _load_nav(args.raw_nav_ckpt)
    l_cfg = land.cfg
    P = l_cfg.patch_grid
    P2 = P * P

    # Pick a clean start inside Held-Out Quadrant Q3 (NEVER spawned here during PPO training!),
    # facing away from the nest so the Eagle must self-localize, turn around, and fly through a 20-step cloud bank!
    s0 = torch.tensor([[-1.05, 1.05, 2.35]], dtype=torch.float32)
    cloud_range = (14, 34)  # 20 blind steps (1.6s) right across the middle of the valley!

    ev_p = eval_navigation(pcn, ac_pcn, land, obs_src, s0, nest_xy, args.steps, cloud_range=cloud_range)
    ev_r = eval_navigation(None, ac_raw, land, "raw_patch", s0, nest_xy, args.steps, cloud_range=cloud_range)

    tr_p = ev_p["traj"][:, 0, :]  # (T+1, 3)
    tr_r = ev_r["traj"][:, 0, :]
    d_p = ev_p["dists"][:, 0]
    d_r = ev_r["dists"][:, 0]
    T = args.steps
    t_all = np.arange(T + 1, dtype=np.float64) * l_cfg.dt

    # Pre-render the eagle's 3x3 elevation view at every step
    with torch.no_grad():
        patches_p = land.render_egocentric_patch(torch.tensor(tr_p, dtype=torch.float32))[:, :P2].numpy().reshape(T + 1, P, P)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width, height, dpi = 1920, 1080, 120
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#0b0e15")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[0.92, 1.08], wspace=0.20, hspace=0.34)
    fig.subplots_adjust(left=0.04, right=0.97, top=0.84, bottom=0.06)

    ax_map = fig.add_subplot(gs[:, 0])
    ax_fov = fig.add_subplot(gs[0, 1])
    ax_dist = fig.add_subplot(gs[1, 1])

    for ax in (ax_map, ax_fov, ax_dist):
        ax.set_facecolor("#121722")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#2e3748")

    xs, ys, H = land.grid_map(res=140)
    ax_map.contourf(xs, ys, H, levels=24, cmap="terrain", alpha=0.84, zorder=1)
    ax_map.contour(xs, ys, H, levels=12, colors="#0f172a", linewidths=0.5, alpha=0.35, zorder=2)
    lim = l_cfg.arena_half * 1.08
    ax_map.set_xlim(-lim, lim)
    ax_map.set_ylim(-lim, lim)
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("World x (m) — ZERO GPS Given!", color="#94a3b8", fontsize=9.5)
    ax_map.set_ylabel("World y (m) — ZERO GPS Given!", color="#94a3b8", fontsize=9.5)

    # Highlight Held-Out Q3 start zone & Hidden Nest target
    ax_map.add_patch(Rectangle((-1.45, 0.35), 1.15, 1.10, fc="#38bdf8", ec="#38bdf8", alpha=0.20, lw=2.0, ls="--", zorder=3,
                               label="Held-Out Q3 (NEVER spawned in training!)"))
    ax_map.add_patch(Circle((float(nest_xy[0]), float(nest_xy[1])), 0.35, fc="none", ec="#f43f5e", lw=2.2, ls="--", zorder=4))
    ax_map.scatter([float(nest_xy[0])], [float(nest_xy[1])], s=190, marker="*", c="#f43f5e", edgecolors="#fff", lw=1.2, zorder=8,
                   label="Hidden Nest (Zero Target Coords!)")

    p_trail, = ax_map.plot([], [], color="#f43f5e", lw=2.8, label=f"Frozen PCN ({obs_src}) + PPO", zorder=6)
    r_trail, = ax_map.plot([], [], color="#94a3b8", lw=2.0, ls="--", label="Raw-Patch PPO (No PCN)", zorder=5)
    fov_poly = Polygon(np.zeros((4, 2)), closed=True, fc="none", ec="#facc15", lw=1.8, ls=":", zorder=7)
    ax_map.add_patch(fov_poly)
    p_tri = Polygon(np.zeros((3, 2)), closed=True, fc="#38bdf8", ec="#0f172a", lw=1.6, zorder=10)
    r_tri = Polygon(np.zeros((3, 2)), closed=True, fc="#94a3b8", ec="#0f172a", lw=1.2, alpha=0.80, zorder=9)
    ax_map.add_patch(p_tri)
    ax_map.add_patch(r_tri)

    cloud_badge = ax_map.text(
        0.0, lim * 0.88, "", color="#fb923c", ha="center", fontsize=12.5, fontweight="bold",
        bbox=dict(fc="#0f172a", ec="#fb923c", alpha=0.88, boxstyle="round,pad=0.3"), zorder=12,
    )
    cloud_badge.set_visible(False)
    ax_map.set_title(
        f"Novel Q3 Shortcut + 20-Step Cloud Blackout  |  PCN Final Dist: {d_p[-1]:.2f} m vs Raw: {d_r[-1]:.2f} m",
        color="#f8fafc", fontsize=11.0, fontweight="bold", pad=10,
    )
    ax_map.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.5)

    # Top-right: Eagle's 3x3 Egocentric View
    vmin, vmax = float(np.percentile(H, 2)), float(np.percentile(H, 98))
    im_fov = ax_fov.imshow(patches_p[0], cmap="terrain", vmin=vmin, vmax=vmax, interpolation="bilinear")
    ax_fov.set_title(f"Eagle's ONLY Visual Input ({P}×{P} Egocentric Terrain View)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax_fov.set_xticks([])
    ax_fov.set_yticks([])

    # Bottom-right: Distance to Hidden Nest
    ax_dist.set_title("Distance to Hidden Nest ||p(t) - p_nest|| (m)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax_dist.set_xlabel("Flight Time (s)", color="#94a3b8", fontsize=9.5)
    ax_dist.set_xlim(0.0, float(t_all[-1]))
    ax_dist.set_ylim(0.0, max(3.0, float(max(d_p.max(), d_r.max())) * 1.08))
    ax_dist.axhline(0.35, color="#4ade80", ls=":", lw=1.2, label="Nest Capture Radius (0.35 m)")
    ax_dist.axvspan(cloud_range[0] * l_cfg.dt, cloud_range[1] * l_cfg.dt, color="#f97316", alpha=0.20, label="Zero-Shot Cloud Bank (1.6 s)")
    dp_line, = ax_dist.plot([], [], color="#f43f5e", lw=2.4, label=f"Frozen PCN ({obs_src}) + PPO")
    dr_line, = ax_dist.plot([], [], color="#94a3b8", lw=1.8, ls="--", label="Raw-Patch PPO (No PCN)")
    ax_dist.legend(loc="upper right", facecolor="#1a2130", edgecolor="#3b475e", labelcolor="#e2e8f0", fontsize=8.5)

    fig.text(
        0.5, 0.955,
        "Zero-GPS Eagle Navigation — Self-Supervised PCN Cognitive Map Enables Novel Q3 Shortcuts & Blind Cloud Flight!",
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
    box_loc = np.array([[r, -r], [r, r], [-r, r], [-r, -r]], dtype=np.float32)
    tri_loc = np.array([[0.18, 0.0], [-0.12, 0.13], [-0.12, -0.13]], dtype=np.float32)

    try:
        for i in range(T + 1):
            is_cl = (cloud_range[0] <= i < cloud_range[1])
            px, py, pth = float(tr_p[i, 0]), float(tr_p[i, 1]), float(tr_p[i, 2])
            rx, ry, rth = float(tr_r[i, 0]), float(tr_r[i, 1]), float(tr_r[i, 2])
            cp, sp = np.cos(pth), np.sin(pth)
            cr, sr = np.cos(rth), np.sin(rth)

            box_w = np.column_stack([px + box_loc[:, 0] * cp + box_loc[:, 1] * sp, py + box_loc[:, 0] * sp - box_loc[:, 1] * cp])
            ptri_w = np.column_stack([px + tri_loc[:, 0] * cp + tri_loc[:, 1] * sp, py + tri_loc[:, 0] * sp - tri_loc[:, 1] * cp])
            rtri_w = np.column_stack([rx + tri_loc[:, 0] * cr + tri_loc[:, 1] * sr, ry + tri_loc[:, 0] * sr - tri_loc[:, 1] * cr])
            fov_poly.set_xy(box_w)
            p_tri.set_xy(ptri_w)
            r_tri.set_xy(rtri_w)

            p_trail.set_data(tr_p[: i + 1, 0], tr_p[: i + 1, 1])
            r_trail.set_data(tr_r[: i + 1, 0], tr_r[: i + 1, 1])

            if is_cl:
                im_fov.set_data(np.full((P, P), vmin, dtype=np.float32))
                ax_fov.set_title("ZERO-SHOT CLOUD BANK — BLIND FLIGHT!", color="#fb923c", fontsize=10.5, fontweight="bold")
                cloud_badge.set_text("☁ ZERO-SHOT CLOUD BANK — NAVIGATING BLIND ON PCN COGNITIVE MAP!")
                cloud_badge.set_visible(True)
            else:
                im_fov.set_data(patches_p[i])
                ax_fov.set_title(f"Eagle's ONLY Visual Input ({P}×{P} Egocentric Terrain View)", color="#f8fafc", fontsize=10.5, fontweight="bold")
                cloud_badge.set_visible(False)

            dp_line.set_data(t_all[: i + 1], d_p[: i + 1])
            dr_line.set_data(t_all[: i + 1], d_r[: i + 1])

            phase = "☁ BLIND IN CLOUDS" if is_cl else ("NEST REACHED!" if d_p[i] <= 0.35 else "NAVIGATING TO HIDDEN NEST")
            status_txt.set_text(
                f"t = {t_all[i]:4.2f} s   |   {phase}   |   PCN Dist = {d_p[i]:.2f} m   |   Raw-Patch Dist = {d_r[i]:.2f} m"
            )
            status_txt.set_color("#fb923c" if is_cl else ("#4ade80" if d_p[i] <= 0.35 else "#e2e8f0"))

            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            proc.stdin.write(buf.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
        plt.close(fig)

    print(f"Saved Eagle Navigation video to {out_path}")
    return out_path


if __name__ == "__main__":
    render_video(parse_args())
