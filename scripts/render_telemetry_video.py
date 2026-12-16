#!/usr/bin/env python3
"""Render an MP4 video for Benchmark 3: Irregular 6-DoF Walker Telemetry & Observe-then-Evolve."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurons.benchmarks import IrregularWalkerTelemetry
from neurons.integrators import integrate_step
from neurons.learners import LocalTBPTTConfig, LocalTBPTTLearner
from neurons.metrics import rolling_mean
from neurons.model import HierarchicalPCNet, NetworkConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render Benchmark 3 Walker telemetry video")
    p.add_argument("--num-steps", type=int, default=8000)
    p.add_argument("--eval-steps", type=int, default=1600)
    p.add_argument("--noise-std", type=float, default=0.02)
    p.add_argument("--dropout-prob", type=float, default=0.12)
    p.add_argument("--x1-dim", type=int, default=24)
    p.add_argument("--x2-dim", type=int, default=12)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--max-sub-dt", type=float, default=0.04)
    p.add_argument("--leak1", type=float, default=2.0)
    p.add_argument("--leak2", type=float, default=2.0)
    p.add_argument("--top-down-mode", type=str, default="pc_relax")
    p.add_argument("--top-down-strength", type=float, default=1.0)
    p.add_argument("--l2-horizon", type=int, default=5)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--lr1", type=float, default=3e-3)
    p.add_argument("--lr2", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--output", type=str, default="outputs/telemetry_ct_pcrelax/telemetry_evolution.mp4")
    return p.parse_args()


def _walker_skeleton(u_phys: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Forward kinematics of a 2D planar bipedal walker from 6-DoF joint vector.

    u_phys = [torso_z, torso_pitch, r_hip, r_knee, l_hip, l_knee] in physical units.
    """
    tz, pitch, rh, rk, lh, lk = [float(v) for v in u_phys]
    hip_x, hip_y = 0.0, 1.05 + 0.35 * tz
    l_torso, l_thigh, l_shin = 0.58, 0.52, 0.50

    # Torso & head
    sh_x = hip_x + l_torso * np.sin(pitch)
    sh_y = hip_y + l_torso * np.cos(pitch)
    head_x = hip_x + (l_torso + 0.14) * np.sin(pitch)
    head_y = hip_y + (l_torso + 0.14) * np.cos(pitch)

    def _leg(hip_ang: float, knee_ang: float):
        # Thigh swings forward for positive hip_ang; knee bends backward for positive knee_ang
        th = pitch + 0.85 * hip_ang
        kn_x = hip_x + l_thigh * np.sin(th)
        kn_y = hip_y - l_thigh * np.cos(th)
        bend = max(0.05, 0.65 * (knee_ang + 0.65))
        sh_ang = th - bend
        ft_x = kn_x + l_shin * np.sin(sh_ang)
        ft_y = kn_y - l_shin * np.cos(sh_ang)
        return (np.array([hip_x, kn_x, ft_x]), np.array([hip_y, kn_y, ft_y]))

    r_leg = _leg(rh, rk)
    l_leg = _leg(lh, lk)
    torso = (np.array([hip_x, sh_x]), np.array([hip_y, sh_y]))
    head = (np.array([head_x]), np.array([head_y]))
    return {"torso": torso, "head": head, "r_leg": r_leg, "l_leg": l_leg}


def _fit_pca(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x - m, full_matrices=False)
    return m, vt[:2].T


def collect_telemetry_data(args: argparse.Namespace):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tr_bench = IrregularWalkerTelemetry(
        num_steps=args.num_steps,
        dropout_prob=args.dropout_prob,
        noise_std=args.noise_std,
        seed=args.seed,
    )
    cfg = NetworkConfig(
        input_dim=6,
        x1_dim=args.x1_dim,
        x2_dim=args.x2_dim,
        f1_hidden_dim=args.hidden_dim,
        f2_hidden_dim=args.hidden_dim,
        integrator="rk4",
        max_sub_dt=args.max_sub_dt,
        leak1=args.leak1,
        leak2=args.leak2,
        layer2_causal=True,
        layer2_horizon=args.l2_horizon,
        top_down_mode=args.top_down_mode,
        top_down_strength=args.top_down_strength,
        observe_then_evolve=True,
    )
    model = HierarchicalPCNet(cfg)
    learner = LocalTBPTTLearner(
        model,
        LocalTBPTTConfig(truncation_k=args.k, lr1=args.lr1, lr2=args.lr2, grad_clip=1.0),
    )
    learner.reset(batch_size=1)

    n = len(tr_bench)
    tr = {
        "t": np.empty(n, dtype=np.float64),
        "dt": np.empty(n, dtype=np.float64),
        "u_t": np.empty((n, 6), dtype=np.float32),
        "u_next": np.empty((n, 6), dtype=np.float32),
        "u_pred": np.empty((n, 6), dtype=np.float32),
        "e1": np.empty(n, dtype=np.float64),
        "e2": np.empty(n, dtype=np.float64),
        "x1_prior": np.empty((n, args.x1_dim), dtype=np.float32),
        "x1_post": np.empty((n, args.x1_dim), dtype=np.float32),
        "x1_next": np.empty((n, args.x1_dim), dtype=np.float32),
        "x2": np.empty((n, args.x2_dim), dtype=np.float32),
        "regime": np.empty(n, dtype=np.int64),
        "u_mean": tr_bench.u_mean,
        "u_std": tr_bench.u_std,
    }

    for sample in tr_bench:
        i = sample.step
        assert learner.state is not None
        with torch.no_grad():
            x1_pr = learner.state.x1.detach()
            x1_po = model.layer1.assimilate(x1_pr, sample.u_t.unsqueeze(0))
            tr["x1_prior"][i] = x1_pr[0].numpy()
            tr["x1_post"][i] = x1_po[0].numpy()

        rec = learner.step(sample.u_t, sample.u_next, sample.dt)
        tr["t"][i] = sample.t
        tr["dt"][i] = sample.dt
        tr["u_t"][i] = sample.u_t.numpy()
        tr["u_next"][i] = sample.u_next.numpy()
        tr["u_pred"][i] = rec.u_pred[0].numpy()
        tr["e1"][i] = rec.e1
        tr["e2"][i] = rec.e2
        tr["x1_next"][i] = rec.x1[0].numpy()
        tr["x2"][i] = rec.x2[0].numpy()
        tr["regime"][i] = sample.regime if sample.regime is not None else 0
    learner.flush()

    # Frozen unseen evaluation rollout
    ev_bench = IrregularWalkerTelemetry(
        num_steps=args.eval_steps,
        dropout_prob=args.dropout_prob,
        noise_std=args.noise_std,
        seed=args.seed + 1000,
    )
    ne = len(ev_bench)
    ev = {
        "t": np.empty(ne, dtype=np.float64),
        "dt": np.empty(ne, dtype=np.float64),
        "u_t": np.empty((ne, 6), dtype=np.float32),
        "u_next": np.empty((ne, 6), dtype=np.float32),
        "u_pred": np.empty((ne, 6), dtype=np.float32),
        "e1": np.empty(ne, dtype=np.float64),
        "x1_prior": np.empty((ne, args.x1_dim), dtype=np.float32),
        "x1_post": np.empty((ne, args.x1_dim), dtype=np.float32),
        "x1_next": np.empty((ne, args.x1_dim), dtype=np.float32),
        "x2": np.empty((ne, args.x2_dim), dtype=np.float32),
        "regime": np.empty(ne, dtype=np.int64),
        "u_mean": ev_bench.u_mean,
        "u_std": ev_bench.u_std,
    }
    st = model.init_state(batch_size=1)
    with torch.no_grad():
        for sample in ev_bench:
            i = sample.step
            u_b = sample.u_t.unsqueeze(0)
            ev["x1_prior"][i] = st.x1[0].numpy()
            ev["x1_post"][i] = model.layer1.assimilate(st.x1, u_b)[0].numpy()
            st, out = model.step(st, u_b, sample.dt)
            ev["t"][i] = sample.t
            ev["dt"][i] = sample.dt
            ev["u_t"][i] = sample.u_t.numpy()
            ev["u_next"][i] = sample.u_next.numpy()
            ev["u_pred"][i] = out.u_pred[0].numpy()
            ev["e1"][i] = float(((out.u_pred[0] - sample.u_next) ** 2).mean().item())
            ev["x1_next"][i] = st.x1[0].numpy()
            ev["x2"][i] = st.x2[0].numpy()
            ev["regime"][i] = sample.regime if sample.regime is not None else 0

    return tr, ev


def render_video(tr: dict, ev: dict, args: argparse.Namespace) -> Path:
    n_tr = len(tr["t"])
    n_ev = len(ev["t"])
    burn = 150

    e1_roll = rolling_mean(tr["e1"], window=30)
    e2_roll = rolling_mean(tr["e2"], window=30)
    u_pers = float(np.mean((tr["u_next"][n_tr // 2 :] - tr["u_t"][n_tr // 2 :]) ** 2))
    h = max(1, int(args.l2_horizon))
    x1_pers = float(np.mean((tr["x1_next"][n_tr // 2 + h :] - tr["x1_next"][n_tr // 2 : n_tr - h]) ** 2))

    # PCA basis for x1 fitted on unseen rollout so Observe jump + Evolve arc are crystal clear
    m1, b1 = _fit_pca(ev["x1_next"][burn:])
    tr_pr_2d = (tr["x1_prior"] - m1) @ b1
    tr_po_2d = (tr["x1_post"] - m1) @ b1
    tr_nx_2d = (tr["x1_next"] - m1) @ b1
    ev_pr_2d = (ev["x1_prior"] - m1) @ b1
    ev_po_2d = (ev["x1_post"] - m1) @ b1
    ev_nx_2d = (ev["x1_next"] - m1) @ b1

    # Gap-size curve reference (evaluated on unseen rollout)
    edges = np.array([0.005, 0.02, 0.035, 0.055, 0.08, 0.12, 0.18, 0.25])
    bin_centers, ev_e1_bins, ev_pers_bins = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ev["dt"][burn:] >= lo) & (ev["dt"][burn:] < hi)
        if np.sum(m) >= 5:
            bin_centers.append(0.5 * (lo + hi) * 1000.0)
            ev_e1_bins.append(float(np.mean(ev["e1"][burn:][m])))
            ev_pers_bins.append(float(np.mean((ev["u_next"][burn:][m] - ev["u_t"][burn:][m]) ** 2)))

    # 3-act schedule (~720 frames @ 30 FPS = 24 seconds):
    # Act 1: Early online learning (train 0..840, 3 steps/frame -> 280 frames = 9.3s)
    # Act 2: Fast-forward training (train 840..8000 -> 80 frames = 2.7s)
    # Act 3: Unseen irregular telemetry rollout (eval 150..1230, 3 steps/frame -> 360 frames = 12s)
    schedule: list[tuple[str, int, str]] = []
    for s in range(0, min(840, n_tr), 3):
        schedule.append(("train", s, "ACT 1: EARLY ONLINE LEARNING ON IRREGULAR 6-DoF TELEMETRY"))
    for s in np.linspace(min(840, n_tr - 1), n_tr - 1, 80, dtype=int):
        schedule.append(("train", int(s), "ACT 2: FAST-FORWARD ONLINE TRAINING (K=5 LOCAL TBPTT)"))
    ev_end = min(n_ev, burn + 1080)
    for s in range(burn, ev_end, 3):
        schedule.append(("eval", s, "ACT 3: UNSEEN IRREGULAR TELEMETRY WITH PACKET-DROP GAPS (FROZEN)"))
    if schedule[-1][1] != ev_end - 1:
        schedule.append(("eval", ev_end - 1, "ACT 3: UNSEEN IRREGULAR TELEMETRY WITH PACKET-DROP GAPS (FROZEN)"))

    # Styling
    bg_fig = "#0d1117"
    bg_ax = "#161b22"
    grid_col = "#30363d"
    txt_col = "#e6edf3"
    muted_col = "#8b949e"
    gait_colors = ["#58a6ff", "#ffa657", "#3fb950"]
    gait_names = ["Slow Walk (0.75 Hz)", "Brisk Stride (1.40 Hz)", "Asym Recovery (1.05 Hz)"]

    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=bg_fig)
    gs = gridspec.GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[1.05, 1.0],
        width_ratios=[0.95, 1.05, 1.1],
        left=0.055,
        right=0.945,
        top=0.845,
        bottom=0.07,
        wspace=0.23,
        hspace=0.31,
    )

    ax_walk = fig.add_subplot(gs[0, 0])
    ax_sig = fig.add_subplot(gs[0, 1:3])
    ax_oe = fig.add_subplot(gs[1, 0])
    ax_gap = fig.add_subplot(gs[1, 1])
    ax_loss = fig.add_subplot(gs[1, 2])

    for ax in (ax_walk, ax_sig, ax_oe, ax_gap, ax_loss):
        ax.set_facecolor(bg_ax)
        ax.tick_params(colors=muted_col, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color(grid_col)
        ax.grid(True, color=grid_col, alpha=0.42, lw=0.7)

    # 2-row non-overlapping header
    fig.text(
        0.055,
        0.968,
        "Benchmark 3: Irregular 6-DoF Walker Telemetry [Observe-then-Evolve + pc_relax]",
        color=txt_col,
        fontsize=13.8,
        fontweight="bold",
        va="top",
    )
    step_text = fig.text(
        0.945, 0.965, "", color=txt_col, fontsize=10, family="monospace", ha="right", va="top"
    )
    act_text = fig.text(
        0.055, 0.922, "", color="#d2a8ff", fontsize=10.3, fontweight="bold", va="top"
    )
    regime_badge = fig.text(
        0.945,
        0.924,
        "",
        color="#0d1117",
        fontsize=10,
        fontweight="bold",
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=gait_colors[0], edgecolor="none"),
    )

    # --- Panel 1: 2D Planar Walker Stick Figure ---
    ax_walk.set_title("6-DoF Walker Pose:  True (cyan)  vs.  Pred g1(x1) (orange)", color=txt_col, fontsize=10, pad=8)
    ax_walk.set_xlim(-1.15, 1.15)
    ax_walk.set_ylim(-0.15, 2.05)
    ax_walk.set_aspect("equal")
    ax_walk.axhline(0.0, color="#6e7681", lw=1.6)
    ax_walk.set_xticks([])
    ax_walk.set_yticks([])

    (t_torso,) = ax_walk.plot([], [], color="#58a6ff", lw=3.5, solid_capstyle="round", zorder=4, label="True")
    (t_rleg,) = ax_walk.plot([], [], color="#58a6ff", lw=3.0, solid_capstyle="round", zorder=4)
    (t_lleg,) = ax_walk.plot([], [], color="#58a6ff", lw=2.2, alpha=0.55, solid_capstyle="round", zorder=3)
    (t_head,) = ax_walk.plot([], [], "o", color="#58a6ff", ms=10, zorder=5)

    (p_torso,) = ax_walk.plot([], [], color="#ffa657", lw=2.6, ls="--", zorder=6, label="Pred g1(x1)")
    (p_rleg,) = ax_walk.plot([], [], color="#ffa657", lw=2.3, ls="--", zorder=6)
    (p_lleg,) = ax_walk.plot([], [], color="#ffa657", lw=1.8, ls="--", alpha=0.65, zorder=5)
    (p_head,) = ax_walk.plot([], [], "o", color="#ffa657", ms=7, mec="#0d1117", mew=0.8, zorder=7)
    ax_walk.legend(loc="upper right", facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=8)

    gap_alert = ax_walk.text(
        0.5,
        0.05,
        "",
        transform=ax_walk.transAxes,
        ha="center",
        va="bottom",
        color="#ffd700",
        fontsize=8.5,
        fontweight="bold",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#0d1117", edgecolor="#ffd700", alpha=0.9),
    )

    # --- Panel 2: Irregular Joint Telemetry (r_hip & r_knee) ---
    ax_sig.set_title("Irregular Telemetry Arrivals (dots) & Prediction Across Gaps (yellow ≥100ms)", color=txt_col, fontsize=10.5, pad=8)
    ax_sig.set_xlabel("Time (s)", color=muted_col, fontsize=9.5)
    ax_sig.set_ylabel("Joint Angle (std, offset)", color=muted_col, fontsize=9.5)
    ax_sig.set_ylim(-5.6, 2.5)

    (l_rh_t,) = ax_sig.plot([], [], color="#58a6ff", lw=1.1, alpha=0.55)
    sc_rh_t = ax_sig.scatter([], [], color="#58a6ff", s=18, zorder=5, label="True r_hip (packets)")
    (l_rh_p,) = ax_sig.plot([], [], color="#ffa657", lw=1.5, ls="--", zorder=6, label="Pred r_hip")

    (l_rk_t,) = ax_sig.plot([], [], color="#3fb950", lw=1.1, alpha=0.55)
    sc_rk_t = ax_sig.scatter([], [], color="#3fb950", s=18, zorder=5, label="True r_knee (-3.1)")
    (l_rk_p,) = ax_sig.plot([], [], color="#f78166", lw=1.5, ls="--", zorder=6, label="Pred r_knee")

    ax_sig.legend(loc="upper right", ncol=2, facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=8)
    sig_box = ax_sig.text(
        0.015,
        0.91,
        "",
        transform=ax_sig.transAxes,
        color=txt_col,
        fontsize=8.8,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#0d1117", edgecolor=grid_col, alpha=0.85),
    )
    gap_spans: list = []

    # --- Panel 3: Observe-then-Evolve State Motion in x1 2D PCA ---
    xmax = float(np.percentile(np.abs(ev_nx_2d[:, 0]), 99.5)) * 1.18
    ymax = float(np.percentile(np.abs(ev_nx_2d[:, 1]), 99.5)) * 1.18
    ax_oe.set_title("Observe-then-Evolve in x1 (2D PCA):  Jump + ODE Arc", color=txt_col, fontsize=10, pad=8)
    ax_oe.set_xlabel("PC 1", color=muted_col, fontsize=9)
    ax_oe.set_ylabel("PC 2", color=muted_col, fontsize=9)
    ax_oe.set_xlim(-xmax, xmax)
    ax_oe.set_ylim(-ymax, ymax)
    ax_oe.axhline(0, color=grid_col, lw=0.7, alpha=0.5)
    ax_oe.axvline(0, color=grid_col, lw=0.7, alpha=0.5)

    bg_sc = ax_oe.scatter([], [], s=4, alpha=0.14, linewidths=0)
    lc_evolve = LineCollection([], linewidths=2.2, zorder=4)
    ax_oe.add_collection(lc_evolve)
    (obs_jump_line,) = ax_oe.plot([], [], color="#58a6ff", lw=2.6, zorder=6, label="1. Observe (x⁻→x⁺)")
    (evo_step_line,) = ax_oe.plot([], [], color="#ffd700", lw=2.6, zorder=6, label="2. Evolve ODE (dt)")
    (dot_post,) = ax_oe.plot([], [], "o", color="#58a6ff", ms=6, zorder=7)
    (dot_next,) = ax_oe.plot([], [], "o", color="#ffffff", ms=7.5, mec="#0d1117", mew=1.2, zorder=8)
    ax_oe.legend(loc="lower right", facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=7.8)
    oe_txt = ax_oe.text(
        0.02,
        0.91,
        "",
        transform=ax_oe.transAxes,
        color="#ffd700",
        fontsize=8.3,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117", edgecolor=grid_col, alpha=0.85),
    )

    # --- Panel 4: Error vs Sampling Gap dt_k ---
    ax_gap.set_title("MSE vs. Gap Size dt_k  (Live Gap Highlight)", color=txt_col, fontsize=10.5, pad=8)
    ax_gap.set_xlabel("Sampling Interval dt (ms)", color=muted_col, fontsize=9)
    ax_gap.set_ylabel("MSE", color=muted_col, fontsize=9)
    ax_gap.set_xlim(0, 250)
    ax_gap.set_ylim(0, max(ev_pers_bins) * 1.12)
    ax_gap.plot(bin_centers, ev_pers_bins, "o--", color="#8b949e", lw=1.6, label="Persistence")
    ax_gap.plot(bin_centers, ev_e1_bins, "o-", color="#3fb950", lw=2.2, label="CT PCN (eval)")
    (live_gap_dot,) = ax_gap.plot([], [], "o", color="#ffd700", ms=9, mec="#0d1117", mew=1.2, zorder=7, label="Current step")
    live_gap_vline = ax_gap.axvline(30.0, color="#ffd700", ls=":", lw=1.2, alpha=0.75)
    ax_gap.legend(loc="upper left", facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=8)

    # --- Panel 5: Online Local Losses ---
    ax_loss.set_title("Online Local Losses:  e1, e2  (log MSE)", color=txt_col, fontsize=10.5, pad=8)
    ax_loss.set_xlabel("Online Training Time (s)", color=muted_col, fontsize=9)
    ax_loss.set_ylabel("Rolling MSE (log)", color=muted_col, fontsize=9)
    ax_loss.set_xlim(0.0, float(tr["t"][-1]))
    ax_loss.set_ylim(2e-3, 1.5)
    ax_loss.set_yscale("log")
    ax_loss.axhline(u_pers, color="#58a6ff", ls="--", lw=0.9, alpha=0.55, label="u persist")
    ax_loss.axhline(x1_pers, color="#3fb950", ls="--", lw=0.9, alpha=0.55, label="x1 persist")
    (line_e1,) = ax_loss.plot([], [], color="#58a6ff", lw=1.5, label="e1 (Layer 1)")
    (line_e2,) = ax_loss.plot([], [], color="#3fb950", lw=1.5, label="e2 (Layer 2)")
    (dot_e1,) = ax_loss.plot([], [], "o", color="#58a6ff", ms=5.5, zorder=6)
    (dot_e2,) = ax_loss.plot([], [], "o", color="#3fb950", ms=5.5, zorder=6)
    ax_loss.legend(loc="lower left", ncol=2, facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=7.5)

    sig_win = 150
    trail_len = 45

    def animate(frame_i: int):
        phase, idx, act_label = schedule[frame_i]
        act_text.set_text(act_label)

        if phase == "train":
            src = tr
            pr_2d, po_2d, nx_2d = tr_pr_2d, tr_po_2d, tr_nx_2d
            tr_idx = idx
            start_idx = 0
            step_text.set_text(
                f"train t = {src['t'][idx]:6.2f} s  |  dt = {src['dt'][idx]*1000:5.1f} ms  |  step {idx:4d}/{n_tr}"
            )
            e1_disp = e1_roll[idx]
        else:
            src = ev
            pr_2d, po_2d, nx_2d = ev_pr_2d, ev_po_2d, ev_nx_2d
            tr_idx = n_tr - 1
            start_idx = burn
            step_text.set_text(
                f"eval  t = {src['t'][idx]:6.2f} s  |  dt = {src['dt'][idx]*1000:5.1f} ms  |  unseen (frozen)"
            )
            e1_disp = float(np.mean(ev["e1"][max(burn, idx - 25) : idx + 1]))

        r_now = int(src["regime"][idx])
        r_col = gait_colors[r_now % len(gait_colors)]
        regime_badge.set_text(gait_names[r_now % len(gait_names)])
        regime_badge.set_bbox(dict(boxstyle="round,pad=0.32", facecolor=r_col, edgecolor="none"))

        # 1. Planar Walker Stick Figure (un-standardize u_next & u_pred to physical angles)
        u_true_phys = src["u_next"][idx] * src["u_std"] + src["u_mean"]
        u_pred_phys = src["u_pred"][idx] * src["u_std"] + src["u_mean"]
        sk_t = _walker_skeleton(u_true_phys)
        sk_p = _walker_skeleton(u_pred_phys)

        t_torso.set_data(*sk_t["torso"])
        t_rleg.set_data(*sk_t["r_leg"])
        t_lleg.set_data(*sk_t["l_leg"])
        t_head.set_data(*sk_t["head"])

        p_torso.set_data(*sk_p["torso"])
        p_rleg.set_data(*sk_p["r_leg"])
        p_lleg.set_data(*sk_p["l_leg"])
        p_head.set_data(*sk_p["head"])

        dt_ms = src["dt"][idx] * 1000.0
        if dt_ms >= 100.0:
            gap_alert.set_text(f"DROPOUT GAP: {dt_ms:5.0f} ms (ODE COASTING)")
            gap_alert.set_color("#ffd700")
            gap_alert.set_bbox(dict(boxstyle="round,pad=0.22", facecolor="#0d1117", edgecolor="#ffd700", alpha=0.95))
        else:
            gap_alert.set_text(f"packet interval: {dt_ms:4.1f} ms")
            gap_alert.set_color("#8b949e")
            gap_alert.set_bbox(dict(boxstyle="round,pad=0.22", facecolor="#0d1117", edgecolor=grid_col, alpha=0.85))

        # 2. Irregular telemetry streams (r_hip and r_knee)
        w0 = max(start_idx, idx - sig_win)
        t_w = src["t"][w0 : idx + 1]
        rh_t = src["u_next"][w0 : idx + 1, 2]
        rh_p = src["u_pred"][w0 : idx + 1, 2]
        rk_t = src["u_next"][w0 : idx + 1, 3] - 3.1
        rk_p = src["u_pred"][w0 : idx + 1, 3] - 3.1

        l_rh_t.set_data(t_w, rh_t)
        sc_rh_t.set_offsets(np.column_stack([t_w, rh_t]))
        l_rh_p.set_data(t_w, rh_p)

        l_rk_t.set_data(t_w, rk_t)
        sc_rk_t.set_offsets(np.column_stack([t_w, rk_t]))
        l_rk_p.set_data(t_w, rk_p)

        t_right = max(src["t"][idx] + 0.35, src["t"][w0] + 5.5)
        t_left = max(src["t"][start_idx], t_right - 6.5)
        ax_sig.set_xlim(t_left, t_right)

        for sp in gap_spans:
            sp.remove()
        gap_spans.clear()
        for k_i in range(w0, idx + 1):
            if src["dt"][k_i] >= 0.10:
                gap_spans.append(
                    ax_sig.axvspan(src["t"][k_i], src["t"][k_i] + src["dt"][k_i], color="#ffd700", alpha=0.18)
                )
        sig_box.set_text(f"e1 (roll): {e1_disp:.4f}  |  current dt: {dt_ms:5.1f} ms")

        # 3. Observe-then-Evolve phase-space panel
        h0 = max(start_idx, idx - 800)
        bg_sc.set_offsets(nx_2d[h0 : idx + 1 : 2])
        bg_cols = [gait_colors[int(r) % len(gait_colors)] for r in src["regime"][h0 : idx + 1 : 2]]
        bg_sc.set_color(bg_cols)

        t0 = max(start_idx, idx - trail_len)
        tail = nx_2d[t0 : idx + 1]
        if len(tail) >= 2:
            segs = np.stack([tail[:-1], tail[1:]], axis=1)
            alphas = np.linspace(0.08, 0.9, len(segs))
            rgb = matplotlib.colors.to_rgb(r_col)
            rgba = np.zeros((len(segs), 4))
            rgba[:, :3] = rgb
            rgba[:, 3] = alphas
            lc_evolve.set_segments(segs)
            lc_evolve.set_color(rgba)
        else:
            lc_evolve.set_segments([])

        # Highlight current Observe jump (prior -> post) and Evolve arc (post -> next)
        obs_jump_line.set_data([pr_2d[idx, 0], po_2d[idx, 0]], [pr_2d[idx, 1], po_2d[idx, 1]])
        evo_step_line.set_data([po_2d[idx, 0], nx_2d[idx, 0]], [po_2d[idx, 1], nx_2d[idx, 1]])
        dot_post.set_data([po_2d[idx, 0]], [po_2d[idx, 1]])
        dot_next.set_data([nx_2d[idx, 0]], [nx_2d[idx, 1]])

        obs_mag = float(np.linalg.norm(src["x1_post"][idx] - src["x1_prior"][idx]))
        evo_mag = float(np.linalg.norm(src["x1_next"][idx] - src["x1_post"][idx]))
        oe_txt.set_text(f"Observe Δx={obs_mag:.2f} | Evolve Δx={evo_mag:.2f}")

        # 4. Error vs gap dt_k
        live_gap_dot.set_data([dt_ms], [min(src["e1"][idx], max(ev_pers_bins) * 1.08)])
        live_gap_vline.set_xdata([dt_ms, dt_ms])

        # 5. Online loss curve
        stride_l = max(1, (tr_idx + 1) // 600)
        tl = tr["t"][: tr_idx + 1 : stride_l]
        line_e1.set_data(tl, e1_roll[: tr_idx + 1 : stride_l] + 1e-12)
        line_e2.set_data(tl, e2_roll[: tr_idx + 1 : stride_l] + 1e-12)
        dot_e1.set_data([tr["t"][tr_idx]], [e1_roll[tr_idx] + 1e-12])
        dot_e2.set_data([tr["t"][tr_idx]], [e2_roll[tr_idx] + 1e-12])

        return ()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(
        fps=args.fps,
        codec="libx264",
        bitrate=3500,
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    anim = animation.FuncAnimation(
        fig,
        animate,
        frames=len(schedule),
        interval=1000.0 / args.fps,
        blit=False,
    )
    anim.save(str(out_path), writer=writer, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    args = parse_args()
    print("Collecting Benchmark 3 irregular telemetry + unseen rollout...")
    tr, ev = collect_telemetry_data(args)
    print(f"Rendering Benchmark 3 video to {args.output} ...")
    out = render_video(tr, ev, args)
    print(f"Done! Saved video to {out.resolve()}")


if __name__ == "__main__":
    main()
