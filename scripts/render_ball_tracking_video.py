#!/usr/bin/env python3
"""Render side-by-side 1080p video of PCN (pred, no leak) vs. Reactive Stop ball tracking."""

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
from matplotlib.patches import Circle, Rectangle

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurons.benchmarks.ball_tracking import BallTrackingEnv, compute_ball_tracking_metrics
from neurons.control import (
    OnlineTrackingAgent,
    OnlineTrackingConfig,
    ReactiveTrackerBaseline,
    TrackingPolicyHead,
)
from neurons.model import HierarchicalPCNet, NetworkConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render Benchmark 5 Ball Tracking comparison video")
    p.add_argument("--train-steps", type=int, default=8000)
    p.add_argument("--eval-steps", type=int, default=900)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--occ-half-width", type=float, default=0.45)
    p.add_argument("--max-speed", type=float, default=1.6)
    p.add_argument("--capture-radius", type=float, default=0.15)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=str, default="outputs/ball_tracking_pred_noleak/ball_tracking.mp4")
    return p.parse_args()


def _train_and_rollout(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    occ_x = (-args.occ_half_width, args.occ_half_width)

    cfg = NetworkConfig(
        input_dim=2,
        x1_dim=24,
        x2_dim=24,
        f1_hidden_dim=64,
        f2_hidden_dim=64,
        leak1=0.0,
        leak2=0.0,
        top_down_mode="pred",
        top_down_strength=1.0,
        observe_then_evolve=True,
        layer2_horizon=5,
        layer2_coast_on_occlude=True,
    )
    model = HierarchicalPCNet(cfg)
    policy = TrackingPolicyHead(latent_dim=24, hidden_dim=64, max_speed=args.max_speed)
    agent = OnlineTrackingAgent(
        model,
        policy,
        OnlineTrackingConfig(truncation_k=5, lr_pcn1=3e-3, lr_pcn2=3e-3, lr_policy=3e-3, max_speed=args.max_speed),
    )

    tr_env = BallTrackingEnv(
        num_steps=args.train_steps,
        dt=args.dt,
        occluder_x=occ_x,
        max_tracker_speed=args.max_speed,
        capture_radius=args.capture_radius,
        seed=args.seed,
    )
    sample, p0 = tr_env.reset()
    agent.reset(init_pos=p0)
    while sample is not None:
        rec = agent.step(
            sample.u_t,
            sample.u_next,
            dt=sample.dt,
            observed=sample.observed,
            next_observed=sample.next_observed,
            train=True,
        )
        sample, _ = tr_env.step(rec.action)
    agent.flush()

    # Frozen unseen evaluation rollout
    eval_seed = args.seed + 1000
    ev_env = BallTrackingEnv(
        num_steps=args.eval_steps,
        dt=args.dt,
        occluder_x=occ_x,
        max_tracker_speed=args.max_speed,
        capture_radius=args.capture_radius,
        seed=eval_seed,
    )
    base_env = BallTrackingEnv(
        num_steps=args.eval_steps,
        dt=args.dt,
        occluder_x=occ_x,
        max_tracker_speed=args.max_speed,
        capture_radius=args.capture_radius,
        seed=eval_seed,
    )
    baseline = ReactiveTrackerBaseline(mode="stop", max_speed=args.max_speed)

    ev_s, ev_p0 = ev_env.reset()
    bs_s, _ = base_env.reset()
    agent.reset(init_pos=ev_p0)
    baseline.reset()

    n = args.eval_steps
    data = {
        "t": np.empty(n, dtype=np.float64),
        "ball_next": np.empty((n, 2), dtype=np.float32),
        "ball_vel": np.empty((n, 2), dtype=np.float32),
        "u_pred": np.empty((n, 2), dtype=np.float32),
        "tracker_next": np.empty((n, 2), dtype=np.float32),
        "action": np.empty((n, 2), dtype=np.float32),
        "base_tracker": np.empty((n, 2), dtype=np.float32),
        "base_action": np.empty((n, 2), dtype=np.float32),
        "observed": np.empty(n, dtype=bool),
        "next_observed": np.empty(n, dtype=bool),
    }

    while ev_s is not None and bs_s is not None:
        i = ev_s.step
        rec = agent.step(
            ev_s.u_t,
            ev_s.u_next,
            dt=ev_s.dt,
            observed=ev_s.observed,
            next_observed=ev_s.next_observed,
            train=False,
        )
        ev_s, info = ev_env.step(rec.action)

        b_act = baseline.act(bs_s.u_t, base_env.tracker_pos, dt=bs_s.dt, observed=bs_s.observed)
        bs_s, b_info = base_env.step(b_act)

        data["t"][i] = info.t
        data["ball_next"][i] = info.ball_next_true[0].numpy()
        data["ball_vel"][i] = ev_env.ball_bench.velocities[i + 1]
        data["u_pred"][i] = rec.u_pred[0].numpy()
        data["tracker_next"][i] = info.tracker_next[0].numpy()
        data["action"][i] = info.action[0].numpy()
        data["base_tracker"][i] = b_info.tracker_next[0].numpy()
        data["base_action"][i] = b_info.action[0].numpy()
        data["observed"][i] = info.observed
        data["next_observed"][i] = info.next_observed

    pcn_m = compute_ball_tracking_metrics(data, occluder_x=occ_x, capture_radius=args.capture_radius, burn_in=60)
    base_hist = {
        "ball_next": data["ball_next"],
        "tracker_next": data["base_tracker"],
        "action": data["base_action"],
        "observed": data["observed"],
        "next_observed": data["next_observed"],
    }
    base_m = compute_ball_tracking_metrics(base_hist, occluder_x=occ_x, capture_radius=args.capture_radius, burn_in=60)
    return {"data": data, "pcn_m": pcn_m, "base_m": base_m, "occ_x": occ_x}


def render_video(args: argparse.Namespace) -> Path:
    bundle = _train_and_rollout(args)
    d = bundle["data"]
    pcn_m = bundle["pcn_m"]
    base_m = bundle["base_m"]
    occ_lo, occ_hi = bundle["occ_x"]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Render frames starting after short burn-in so tracker is active
    start_idx = 60
    end_idx = len(d["t"])
    width, height = 1920, 1080
    dpi = 120
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#0f1117")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.15, 1.25], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.30)
    fig.subplots_adjust(left=0.04, right=0.97, top=0.845, bottom=0.07)

    ax_pcn = fig.add_subplot(gs[:, 0])
    ax_base = fig.add_subplot(gs[:, 1])
    ax_dist = fig.add_subplot(gs[0, 2])
    ax_vel = fig.add_subplot(gs[1, 2])

    for ax in (ax_pcn, ax_base, ax_dist, ax_vel):
        ax.set_facecolor("#161a23")
        ax.tick_params(colors="#d0d6e0", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#30384a")

    # Setup 2D arenas
    def _setup_arena(ax, title: str):
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_aspect("equal")
        ax.add_patch(Rectangle((-1.0, -1.0), 2.0, 2.0, fill=False, ec="#5a657d", lw=1.8))
        ax.add_patch(Rectangle((occ_lo, -1.0), occ_hi - occ_lo, 2.0, fc="#2d3342", ec="#64708a", alpha=0.82, lw=1.2, zorder=2))
        ax.text(0.0, 0.91, "OPAQUE BLIND SPOT", color="#a9b4c9", ha="center", va="center", fontsize=8.5, fontweight="bold", zorder=3)
        ax.set_title(title, color="#f0f4ff", fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel("x", color="#aeb8cc", fontsize=9)
        ax.set_ylabel("y", color="#aeb8cc", fontsize=9)

    _setup_arena(
        ax_pcn,
        f"PCN (pred, no leak, 24→24) + Policy π(x1, p)\nOcc Skill: {pcn_m['occluded_tracking_skill']:.1%} | Occ Dist: {pcn_m['occluded_mean_dist']:.3f}",
    )
    _setup_arena(
        ax_base,
        f"Reactive Stop Baseline (No Memory)\nOcc Skill: {base_m['occluded_tracking_skill']:.1%} | Occ Dist: {base_m['occluded_mean_dist']:.3f}",
    )

    # PCN arena artists
    pcn_ball_trail, = ax_pcn.plot([], [], color="#4ea8ff", lw=1.8, alpha=0.55, zorder=4)
    pcn_trk_trail, = ax_pcn.plot([], [], color="#ff5d5d", lw=1.8, alpha=0.65, ls="--", zorder=4)
    pcn_pred_dot, = ax_pcn.plot([], [], marker="+", ms=10, mew=2.0, color="#ffb347", ls="none", label="PCN Belief g1(x1)", zorder=6)
    pcn_ball_dot, = ax_pcn.plot([], [], marker="o", ms=9.5, color="#4ea8ff", mec="#ffffff", mew=1.2, ls="none", label="True Ball", zorder=7)
    pcn_trk_dot, = ax_pcn.plot([], [], marker="o", ms=8.5, color="#ff5d5d", mec="#ffffff", mew=1.2, ls="none", label="Tracker p(t)", zorder=8)
    pcn_ring = Circle((0, 0), args.capture_radius, fill=True, fc="#ff5d5d", ec="#ff5d5d", alpha=0.18, lw=1.4, zorder=5)
    ax_pcn.add_patch(pcn_ring)
    pcn_quiver = ax_pcn.quiver([0.0], [0.0], [0.0], [0.0], angles="xy", scale_units="xy", scale=4.5, color="#ffe066", width=0.011, zorder=9)
    ax_pcn.legend(loc="lower left", facecolor="#1d2230", edgecolor="#3a4357", labelcolor="#e2e8f0", fontsize=8.5)

    # Baseline arena artists
    base_ball_trail, = ax_base.plot([], [], color="#4ea8ff", lw=1.8, alpha=0.55, zorder=4)
    base_trk_trail, = ax_base.plot([], [], color="#9aa4b8", lw=1.8, alpha=0.65, ls="--", zorder=4)
    base_ball_dot, = ax_base.plot([], [], marker="o", ms=9.5, color="#4ea8ff", mec="#ffffff", mew=1.2, ls="none", label="True Ball", zorder=7)
    base_trk_dot, = ax_base.plot([], [], marker="o", ms=8.5, color="#cbd5e1", mec="#0f1117", mew=1.2, ls="none", label="Reactive Tracker", zorder=8)
    base_ring = Circle((0, 0), args.capture_radius, fill=True, fc="#9aa4b8", ec="#9aa4b8", alpha=0.16, lw=1.4, zorder=5)
    ax_base.add_patch(base_ring)
    base_quiver = ax_base.quiver([0.0], [0.0], [0.0], [0.0], angles="xy", scale_units="xy", scale=4.5, color="#cbd5e1", width=0.011, zorder=9)
    ax_base.legend(loc="lower left", facecolor="#1d2230", edgecolor="#3a4357", labelcolor="#e2e8f0", fontsize=8.5)

    # Distance plot
    ax_dist.set_title("Tracking Distance ||p(t) - b(t)|| (Gray = Blind Spot)", color="#f0f4ff", fontsize=10.5, fontweight="bold")
    ax_dist.set_ylabel("Distance", color="#aeb8cc", fontsize=9)
    ax_dist.set_ylim(0.0, 1.55)
    ax_dist.axhline(args.capture_radius, color="#4ade80", ls=":", lw=1.2, label=f"Capture r={args.capture_radius:.2f}")
    dist_pcn_line, = ax_dist.plot([], [], color="#ff5d5d", lw=2.0, label="PCN Tracker")
    dist_base_line, = ax_dist.plot([], [], color="#94a3b8", lw=1.4, ls="--", label="Reactive Stop")
    ax_dist.legend(loc="upper right", facecolor="#1d2230", edgecolor="#3a4357", labelcolor="#e2e8f0", fontsize=8)

    # Velocity action plot
    ax_vel.set_title("Action Output (vx, vy) vs. True Ball Velocity", color="#f0f4ff", fontsize=10.5, fontweight="bold")
    ax_vel.set_xlabel("Time (s)", color="#aeb8cc", fontsize=9)
    ax_vel.set_ylabel("Velocity", color="#aeb8cc", fontsize=9)
    ax_vel.set_ylim(-args.max_speed * 1.15, args.max_speed * 1.15)
    vx_true_line, = ax_vel.plot([], [], color="#4ea8ff", lw=1.5, ls="--", alpha=0.85, label="Ball vx")
    vx_act_line, = ax_vel.plot([], [], color="#ffb347", lw=1.8, label="Action vx")
    vy_true_line, = ax_vel.plot([], [], color="#4ade80", lw=1.5, ls="--", alpha=0.85, label="Ball vy")
    vy_act_line, = ax_vel.plot([], [], color="#f472b6", lw=1.8, label="Action vy")
    ax_vel.legend(loc="upper right", ncol=2, facecolor="#1d2230", edgecolor="#3a4357", labelcolor="#e2e8f0", fontsize=7.8)

    # Header (2 rows)
    fig.text(
        0.5,
        0.955,
        "Hierarchical Continuous-Time PCN (pred, no leak) — Occluded 2D Ball Tracking Control",
        color="#f8fafc",
        fontsize=15.5,
        fontweight="bold",
        ha="center",
        va="center",
    )
    status_txt = fig.text(
        0.5,
        0.905,
        "",
        color="#cbd5e1",
        fontsize=11,
        ha="center",
        va="center",
    )

    pcn_dist_all = np.linalg.norm(d["tracker_next"] - d["ball_next"], axis=-1)
    base_dist_all = np.linalg.norm(d["base_tracker"] - d["ball_next"], axis=-1)
    occ_all = ~d["next_observed"]
    t_all = d["t"]

    # Shade blind-spot bands across the full time range once
    for ax_ts in (ax_dist, ax_vel):
        in_occ = False
        s_t = t_all[0]
        for idx in range(len(t_all)):
            if occ_all[idx] and not in_occ:
                s_t = t_all[idx]
                in_occ = True
            elif not occ_all[idx] and in_occ:
                ax_ts.axvspan(s_t, t_all[idx], color="#64748b", alpha=0.22, zorder=0)
                in_occ = False
        if in_occ:
            ax_ts.axvspan(s_t, t_all[-1], color="#64748b", alpha=0.22, zorder=0)

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(args.fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        str(out_path),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    trail_len = 28
    win_sec = 8.0
    try:
        for i in range(start_idx, end_idx):
            lo = max(start_idx, i - trail_len)
            b_pos = d["ball_next"][i]
            p_pos = d["tracker_next"][i]
            p_act = d["action"][i]
            pred_pos = d["u_pred"][i]
            b_trk = d["base_tracker"][i]
            b_act = d["base_action"][i]
            is_occ = bool(occ_all[i])

            pcn_ball_trail.set_data(d["ball_next"][lo : i + 1, 0], d["ball_next"][lo : i + 1, 1])
            pcn_trk_trail.set_data(d["tracker_next"][lo : i + 1, 0], d["tracker_next"][lo : i + 1, 1])
            pcn_pred_dot.set_data([pred_pos[0]], [pred_pos[1]])
            pcn_ball_dot.set_data([b_pos[0]], [b_pos[1]])
            pcn_ball_dot.set_alpha(0.45 if is_occ else 1.0)
            pcn_trk_dot.set_data([p_pos[0]], [p_pos[1]])
            pcn_ring.set_center((float(p_pos[0]), float(p_pos[1])))
            hit = pcn_dist_all[i] <= args.capture_radius
            ring_col = "#4ade80" if hit else "#ff5d5d"
            pcn_ring.set_facecolor(ring_col)
            pcn_ring.set_edgecolor(ring_col)
            pcn_quiver.set_offsets([[p_pos[0], p_pos[1]]])
            pcn_quiver.set_UVC([p_act[0]], [p_act[1]])

            base_ball_trail.set_data(d["ball_next"][lo : i + 1, 0], d["ball_next"][lo : i + 1, 1])
            base_trk_trail.set_data(d["base_tracker"][lo : i + 1, 0], d["base_tracker"][lo : i + 1, 1])
            base_ball_dot.set_data([b_pos[0]], [b_pos[1]])
            base_ball_dot.set_alpha(0.45 if is_occ else 1.0)
            base_trk_dot.set_data([b_trk[0]], [b_trk[1]])
            base_ring.set_center((float(b_trk[0]), float(b_trk[1])))
            b_hit = base_dist_all[i] <= args.capture_radius
            b_col = "#4ade80" if b_hit else "#94a3b8"
            base_ring.set_facecolor(b_col)
            base_ring.set_edgecolor(b_col)
            base_quiver.set_offsets([[b_trk[0], b_trk[1]]])
            base_quiver.set_UVC([b_act[0]], [b_act[1]])

            t_now = float(t_all[i])
            t_lo = max(float(t_all[start_idx]), t_now - win_sec)
            w_idx = max(start_idx, i - int(win_sec / args.dt) - 5)
            ts = t_all[w_idx : i + 1]
            dist_pcn_line.set_data(ts, pcn_dist_all[w_idx : i + 1])
            dist_base_line.set_data(ts, base_dist_all[w_idx : i + 1])
            ax_dist.set_xlim(t_lo, max(t_lo + win_sec, t_now + 0.15))

            vx_true_line.set_data(ts, d["ball_vel"][w_idx : i + 1, 0])
            vx_act_line.set_data(ts, d["action"][w_idx : i + 1, 0])
            vy_true_line.set_data(ts, d["ball_vel"][w_idx : i + 1, 1])
            vy_act_line.set_data(ts, d["action"][w_idx : i + 1, 1])
            ax_vel.set_xlim(t_lo, max(t_lo + win_sec, t_now + 0.15))

            vis_badge = "OCCLUDED (COASTING ON PCN MEMORY)" if is_occ else "VISIBLE"
            status_txt.set_text(
                f"t = {t_now:5.2f} s  |  Status: {vis_badge}  |  "
                f"Action (vx, vy) = ({p_act[0]:+.2f}, {p_act[1]:+.2f})  |  "
                f"PCN Dist = {pcn_dist_all[i]:.3f}  vs  Stop Dist = {base_dist_all[i]:.3f}"
            )
            status_txt.set_color("#fbbf24" if is_occ else "#cbd5e1")

            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            proc.stdin.write(buf.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
        plt.close(fig)

    print(f"Saved video to {out_path}")
    return out_path


if __name__ == "__main__":
    render_video(parse_args())
