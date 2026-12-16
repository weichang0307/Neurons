#!/usr/bin/env python3
"""Render an MP4 video visualizing Benchmark 2 (Partially Observed Lorenz-63)."""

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

from neurons.benchmarks import PartiallyObservedLorenz
from neurons.learners import LocalTBPTTConfig, LocalTBPTTLearner
from neurons.metrics import rolling_mean
from neurons.model import HierarchicalPCNet, NetworkConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render Benchmark 2 Lorenz dynamics & butterfly video")
    p.add_argument("--num-steps", type=int, default=8000)
    p.add_argument("--eval-steps", type=int, default=2600)
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--noise-std", type=float, default=0.0)
    p.add_argument("--x1-dim", type=int, default=24)
    p.add_argument("--x2-dim", type=int, default=12)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--dt-scale1", type=float, default=5.0)
    p.add_argument("--dt-scale2", type=float, default=5.0)
    p.add_argument("--leak1", type=float, default=5.0)
    p.add_argument("--leak2", type=float, default=5.0)
    p.add_argument(
        "--top-down-mode",
        type=str,
        default="pc_relax",
        choices=["none", "pred", "error", "pc_relax"],
    )
    p.add_argument("--top-down-strength", type=float, default=1.0)
    p.add_argument("--l2-horizon", type=int, default=1)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--lr1", type=float, default=3e-3)
    p.add_argument("--lr2", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--output", type=str, default="outputs/lorenz_pcrelax_h1/lorenz_evolution.mp4")
    return p.parse_args()


def _param_vec(params) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in params])


def _fit_quad_decoder(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    reg: float = 1.0,
):
    """Fit quadratic ridge decoder [h, h^2] -> [x, y, z] and return (apply_fn, mean, std, w)."""
    feats_tr = np.hstack([x_tr, x_tr**2]).astype(np.float64)
    mean = feats_tr.mean(axis=0, keepdims=True)
    std = feats_tr.std(axis=0, keepdims=True) + 1e-6
    xn = np.hstack([(feats_tr - mean) / std, np.ones((len(feats_tr), 1))])
    d = xn.shape[1]
    reg_mat = reg * np.eye(d)
    reg_mat[-1, -1] = 0.0
    w = np.linalg.solve(xn.T @ xn + reg_mat, xn.T @ y_tr.astype(np.float64))

    def apply(x_arr: np.ndarray) -> np.ndarray:
        f = np.hstack([x_arr, x_arr**2]).astype(np.float64)
        fn = np.hstack([(f - mean) / std, np.ones((len(f), 1))])
        return fn @ w

    return apply


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-12
    return 1.0 - ss_res / ss_tot


def collect_lorenz_data(args: argparse.Namespace) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_bench = PartiallyObservedLorenz(
        num_steps=args.num_steps,
        dt=args.dt,
        obs_dims=(0,),
        noise_std=args.noise_std,
        seed=args.seed,
    )
    cfg = NetworkConfig(
        input_dim=1,
        x1_dim=args.x1_dim,
        x2_dim=args.x2_dim,
        f1_hidden_dim=args.hidden_dim,
        f2_hidden_dim=args.hidden_dim,
        integrator="rk4",
        dt_scale1=args.dt_scale1,
        dt_scale2=args.dt_scale2,
        leak1=args.leak1,
        leak2=args.leak2,
        layer2_causal=True,
        layer2_horizon=args.l2_horizon,
        top_down_mode=args.top_down_mode,
        top_down_strength=args.top_down_strength,
    )
    model = HierarchicalPCNet(cfg)
    learner = LocalTBPTTLearner(
        model,
        LocalTBPTTConfig(truncation_k=args.k, lr1=args.lr1, lr2=args.lr2, grad_clip=1.0),
    )
    learner.reset(batch_size=1)

    n = len(train_bench)
    tr = {
        "t": np.empty(n, dtype=np.float64),
        "u_t": np.empty(n, dtype=np.float32),
        "u_next": np.empty(n, dtype=np.float32),
        "u_pred": np.empty(n, dtype=np.float32),
        "hidden": np.empty((n, 3), dtype=np.float32),
        "e1": np.empty(n, dtype=np.float64),
        "e2": np.empty(n, dtype=np.float64),
        "x1": np.empty((n, args.x1_dim), dtype=np.float32),
        "x2": np.empty((n, args.x2_dim), dtype=np.float32),
        "dw1": np.zeros(n, dtype=np.float64),
        "dw2": np.zeros(n, dtype=np.float64),
    }

    w1_prev = _param_vec(model.layer1_parameters())
    w2_prev = _param_vec(model.layer2_parameters())

    for sample in train_bench:
        i = sample.step
        rec = learner.step(sample.u_t, sample.u_next, sample.dt)
        tr["t"][i] = sample.t
        tr["u_t"][i] = float(sample.u_t[0].item())
        tr["u_next"][i] = float(sample.u_next[0].item())
        tr["u_pred"][i] = float(rec.u_pred[0, 0].item())
        assert sample.hidden_state is not None
        tr["hidden"][i] = sample.hidden_state.numpy()
        tr["e1"][i] = rec.e1
        tr["e2"][i] = rec.e2
        tr["x1"][i] = rec.x1[0].numpy()
        tr["x2"][i] = rec.x2[0].numpy()
        if rec.updated:
            w1_now = _param_vec(model.layer1_parameters())
            w2_now = _param_vec(model.layer2_parameters())
            tr["dw1"][i] = float((w1_now - w1_prev).norm().item())
            tr["dw2"][i] = float((w2_now - w2_prev).norm().item())
            w1_prev = w1_now
            w2_prev = w2_now
    learner.flush()

    # Frozen-weight unseen evaluation rollout
    eval_bench = PartiallyObservedLorenz(
        num_steps=args.eval_steps,
        dt=args.dt,
        obs_dims=(0,),
        noise_std=args.noise_std,
        seed=args.seed + 1000,
    )
    ne = len(eval_bench)
    ev = {
        "t": np.empty(ne, dtype=np.float64),
        "u_t": np.empty(ne, dtype=np.float32),
        "u_next": np.empty(ne, dtype=np.float32),
        "u_pred": np.empty(ne, dtype=np.float32),
        "hidden": np.empty((ne, 3), dtype=np.float32),
        "e1": np.empty(ne, dtype=np.float64),
        "e2": np.empty(ne, dtype=np.float64),
        "x1": np.empty((ne, args.x1_dim), dtype=np.float32),
        "x2": np.empty((ne, args.x2_dim), dtype=np.float32),
    }
    st = model.init_state(batch_size=1)
    with torch.no_grad():
        for sample in eval_bench:
            i = sample.step
            st, out = model.step(st, sample.u_t.unsqueeze(0), sample.dt)
            ev["t"][i] = sample.t
            ev["u_t"][i] = float(sample.u_t[0].item())
            ev["u_next"][i] = float(sample.u_next[0].item())
            ev["u_pred"][i] = float(out.u_pred[0, 0].item())
            assert sample.hidden_state is not None
            ev["hidden"][i] = sample.hidden_state.numpy()
            ev["e1"][i] = float(((out.u_pred[0] - sample.u_next) ** 2).mean().item())
            ev["e2"][i] = float(((out.x1_pred[0] - out.x1_target[0]) ** 2).mean().item())
            ev["x1"][i] = st.x1[0].numpy()
            ev["x2"][i] = st.x2[0].numpy()

    return tr, ev


def render_video(tr: dict[str, np.ndarray], ev: dict[str, np.ndarray], args: argparse.Namespace) -> Path:
    n_tr = len(tr["t"])
    n_ev = len(ev["t"])
    burn = 200
    fit_end = burn + int((n_ev - burn) * 0.5)  # Fit probe on first half of frozen rollout

    dec_x1 = _fit_quad_decoder(ev["x1"][burn:fit_end], ev["hidden"][burn:fit_end], reg=1.0)
    dec_x2 = _fit_quad_decoder(ev["x2"][burn:fit_end], ev["hidden"][burn:fit_end], reg=1.0)

    # Apply the frozen probe across both training and held-out unseen evaluation rollouts
    tr_rec_x1 = dec_x1(tr["x1"])
    tr_rec_x2 = dec_x2(tr["x2"])
    ev_rec_x1 = dec_x1(ev["x1"])
    ev_rec_x2 = dec_x2(ev["x2"])

    r2_x1 = _r2(ev["hidden"][fit_end:], ev_rec_x1[fit_end:])
    r2_x2 = _r2(ev["hidden"][fit_end:], ev_rec_x2[fit_end:])

    e1_tr_roll = rolling_mean(tr["e1"], window=35)
    e2_tr_roll = rolling_mean(tr["e2"], window=35)
    dw1_smooth = rolling_mean(tr["dw1"], window=35) * args.k
    dw2_smooth = rolling_mean(tr["dw2"], window=35) * args.k

    u_persist = float(np.mean((tr["u_next"][n_tr // 2 :] - tr["u_t"][n_tr // 2 :]) ** 2))
    h = max(1, int(args.l2_horizon))
    x1_persist = float(np.mean((tr["x1"][n_tr // 2 + h :] - tr["x1"][n_tr // 2 : n_tr - h]) ** 2))

    # Build 3-act schedule:
    # Act 1: Early online learning (train steps 0..1200, 4 steps/frame -> 300 frames = 10s)
    # Act 2: Fast-forward online training (train steps 1200..8000 -> 80 frames = 2.7s)
    # Act 3: Unseen frozen-weight butterfly rollout (eval steps fit_end..n_ev, 3 steps/frame -> ~380 frames = 12.7s)
    schedule: list[tuple[str, int, str]] = []
    for s in range(0, min(1200, n_tr), 4):
        schedule.append(("train", s, "ACT 1: EARLY ONLINE LEARNING (1D x-ONLY INPUT)"))
    for s in np.linspace(min(1200, n_tr - 1), n_tr - 1, 80, dtype=int):
        schedule.append(("train", int(s), "ACT 2: FAST-FORWARD ONLINE TRAINING (K=5 LOCAL TBPTT)"))
    for s in range(fit_end, n_ev, 3):
        schedule.append(("eval", s, "ACT 3: HELD-OUT UNSEEN LORENZ TRAJECTORY (WEIGHTS FROZEN)"))
    if schedule[-1][1] != n_ev - 1:
        schedule.append(("eval", n_ev - 1, "ACT 3: HELD-OUT UNSEEN LORENZ TRAJECTORY (WEIGHTS FROZEN)"))

    # High-contrast dark theme
    bg_fig = "#0d1117"
    bg_ax = "#161b22"
    grid_col = "#30363d"
    txt_col = "#e6edf3"
    muted_col = "#8b949e"

    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=bg_fig)
    gs = gridspec.GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[1.0, 1.05],
        width_ratios=[1.05, 1.05, 1.1],
        left=0.055,
        right=0.945,
        top=0.845,
        bottom=0.07,
        wspace=0.23,
        hspace=0.31,
    )

    ax_sig = fig.add_subplot(gs[0, 0:2])
    # Split Top-Right into 2 stacked mini-panels for hidden y(t) and hidden z(t)!
    gs_hid = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], hspace=0.30)
    ax_hy = fig.add_subplot(gs_hid[0, 0])
    ax_hz = fig.add_subplot(gs_hid[1, 0])

    ax_b1 = fig.add_subplot(gs[1, 0])
    ax_b2 = fig.add_subplot(gs[1, 1])
    ax_loss = fig.add_subplot(gs[1, 2])

    for ax in (ax_sig, ax_hy, ax_hz, ax_b1, ax_b2, ax_loss):
        ax.set_facecolor(bg_ax)
        ax.tick_params(colors=muted_col, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color(grid_col)
        ax.grid(True, color=grid_col, alpha=0.42, lw=0.7)

    td_tag = (
        f"Open-Loop, H={args.l2_horizon}"
        if args.top_down_mode == "none"
        else f"Closed-Loop ({args.top_down_mode}, α={args.top_down_strength:g}, H={args.l2_horizon})"
    )
    fig.text(
        0.055,
        0.968,
        f"Benchmark 2: Partially Observed Lorenz-63 [{td_tag}]",
        color=txt_col,
        fontsize=14.0,
        fontweight="bold",
        va="top",
    )
    step_text = fig.text(
        0.945,
        0.965,
        "",
        color=txt_col,
        fontsize=10,
        family="monospace",
        ha="right",
        va="top",
    )
    act_text = fig.text(
        0.055,
        0.922,
        "",
        color="#d2a8ff",
        fontsize=10.5,
        fontweight="bold",
        va="top",
    )
    mode_badge = fig.text(
        0.945,
        0.924,
        "",
        color="#0d1117",
        fontsize=10,
        fontweight="bold",
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#58a6ff", edgecolor="none"),
    )

    # --- Panel 1: Observed x(t + dt) vs g1(x1) ---
    ax_sig.set_title("Observed 1D Input Only:  Pred g1(x1)  vs.  True x(t + dt)", color=txt_col, fontsize=11, pad=8)
    ax_sig.set_xlabel("Time (s)", color=muted_col, fontsize=9.5)
    ax_sig.set_ylabel("x (std)", color=muted_col, fontsize=9.5)
    ax_sig.set_ylim(-2.6, 2.6)
    (l_x_true,) = ax_sig.plot([], [], color="#58a6ff", lw=2.0, label="True x(t + dt)")
    (l_x_pred,) = ax_sig.plot([], [], color="#ffa657", lw=1.7, ls="--", label="Pred g1(x1)")
    (d_x_true,) = ax_sig.plot([], [], "o", color="#58a6ff", ms=6.5, zorder=5)
    (d_x_pred,) = ax_sig.plot([], [], "o", color="#ffa657", ms=5.5, zorder=6)
    ax_sig.legend(loc="upper right", facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=8.5)
    sig_box = ax_sig.text(
        0.015,
        0.90,
        "",
        transform=ax_sig.transAxes,
        color=txt_col,
        fontsize=9,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#0d1117", edgecolor=grid_col, alpha=0.85),
    )
    sig_fill: list = [None]

    # --- Panel 2 (Stacked): Unobserved y(t) and Unobserved z(t) ---
    ax_hy.set_title(
        f"UNOBSERVED y(t)  (R²: x1={r2_x1[1]:.3f}, x2={r2_x2[1]:.3f})",
        color=txt_col,
        fontsize=9.5,
        pad=4,
    )
    ax_hy.set_ylabel("y", color=muted_col, fontsize=8.5)
    ax_hy.set_ylim(-2.8, 2.8)
    (l_hy_true,) = ax_hy.plot([], [], color="#e6edf3", lw=1.6, label="True")
    (l_hy_x1,) = ax_hy.plot([], [], color="#58a6ff", lw=1.2, ls="--", label="x1")
    (l_hy_x2,) = ax_hy.plot([], [], color="#f78166", lw=1.2, ls=":", label="x2")
    ax_hy.legend(loc="upper right", ncol=3, facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=7.5)

    ax_hz.set_title(
        f"UNOBSERVED z(t)  (R²: x1={r2_x1[2]:.3f}, x2={r2_x2[2]:.3f})",
        color=txt_col,
        fontsize=9.5,
        pad=4,
    )
    ax_hz.set_xlabel("Time (s)", color=muted_col, fontsize=8.5)
    ax_hz.set_ylabel("z", color=muted_col, fontsize=8.5)
    ax_hz.set_ylim(-2.4, 2.8)
    (l_hz_true,) = ax_hz.plot([], [], color="#e6edf3", lw=1.6)
    (l_hz_x1,) = ax_hz.plot([], [], color="#58a6ff", lw=1.2, ls="--")
    (l_hz_x2,) = ax_hz.plot([], [], color="#f78166", lw=1.2, ls=":")

    # --- Panel 3 & 4: Reconstructed Butterfly (x, z) from x1 and x2 ---
    def _setup_butterfly(ax, title: str, ghost_xy: np.ndarray, line_color: str):
        ax.set_title(title, color=txt_col, fontsize=10.5, pad=8)
        ax.set_xlabel("x (standardized)", color=muted_col, fontsize=9.5)
        ax.set_ylabel("Hidden z (standardized)", color=muted_col, fontsize=9.5)
        ax.set_xlim(-2.55, 2.55)
        ax.set_ylim(-2.25, 2.65)
        # Faint true butterfly skeleton in the background
        ax.plot(ghost_xy[:, 0], ghost_xy[:, 1], color="#484f58", lw=0.9, alpha=0.45, zorder=1)
        (true_dot,) = ax.plot([], [], "o", color="#e6edf3", ms=5.5, alpha=0.75, zorder=5, label="True (x, z)")
        (hist_line,) = ax.plot([], [], color=line_color, lw=0.9, alpha=0.35, zorder=2)
        lc = LineCollection([], linewidths=2.4, zorder=4)
        ax.add_collection(lc)
        (rec_dot,) = ax.plot(
            [], [], "o", color=line_color, ms=7.5, mec="#ffffff", mew=1.2, zorder=6, label="Decoded (x̂, ẑ)"
        )
        ax.legend(loc="lower right", facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=8)
        return true_dot, hist_line, lc, rec_dot

    ghost_xz = ev["hidden"][burn:, [0, 2]]
    td1, hl1, lc1, rd1 = _setup_butterfly(
        ax_b1,
        f"Layer 1 Reconstructed Butterfly (R²_z = {r2_x1[2]:.3f})",
        ghost_xz,
        "#58a6ff",
    )
    td2, hl2, lc2, rd2 = _setup_butterfly(
        ax_b2,
        f"Layer 2 Reconstructed Butterfly (R²_z = {r2_x2[2]:.3f})",
        ghost_xz,
        "#f78166",
    )

    # --- Panel 5: Online Local Learning Losses ---
    ax_loss.set_title("Online Local Learning:  e1, e2  (log MSE) & ||ΔW||", color=txt_col, fontsize=10.5, pad=8)
    ax_loss.set_xlabel("Online Training Time (s)", color=muted_col, fontsize=9.5)
    ax_loss.set_ylabel("Rolling MSE (log)", color=muted_col, fontsize=9.5)
    ax_loss.set_xlim(0.0, float(tr["t"][-1]))
    ax_loss.set_ylim(3e-5, 1.0)
    ax_loss.set_yscale("log")
    ax_loss.axhline(u_persist, color="#58a6ff", ls="--", lw=0.9, alpha=0.55, label="x persist")
    ax_loss.axhline(x1_persist, color="#3fb950", ls="--", lw=0.9, alpha=0.55, label="x1 persist")

    (line_e1,) = ax_loss.plot([], [], color="#58a6ff", lw=1.5, label="e1 (Layer 1)")
    (line_e2,) = ax_loss.plot([], [], color="#3fb950", lw=1.5, label="e2 (Layer 2)")
    (dot_e1,) = ax_loss.plot([], [], "o", color="#58a6ff", ms=5.5, zorder=6)
    (dot_e2,) = ax_loss.plot([], [], "o", color="#3fb950", ms=5.5, zorder=6)
    ax_loss.legend(loc="lower left", ncol=2, facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=7.5)

    ax_dw = ax_loss.twinx()
    ax_dw.set_ylabel("||ΔW|| / step", color="#d2a8ff", fontsize=8.5)
    ax_dw.tick_params(axis="y", colors="#d2a8ff", labelsize=8)
    ax_dw.spines["right"].set_color("#d2a8ff")
    ax_dw.spines["top"].set_visible(False)
    dw_max = max(float(np.max(dw1_smooth)), float(np.max(dw2_smooth)), 1e-4) * 1.25
    ax_dw.set_ylim(0.0, dw_max)
    (line_dw1,) = ax_dw.plot([], [], color="#d2a8ff", lw=1.0, alpha=0.6)

    loss_info = ax_loss.text(
        0.98,
        0.91,
        "",
        transform=ax_loss.transAxes,
        color="#d2a8ff",
        fontsize=8,
        family="monospace",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117", edgecolor=grid_col, alpha=0.85),
    )

    sig_win = 350  # 7 seconds
    hid_win = 250  # 5 seconds
    trail_len = 85

    def _update_comet(lc: LineCollection, pts_2d: np.ndarray, hex_col: str) -> None:
        if len(pts_2d) >= 2:
            segs = np.stack([pts_2d[:-1], pts_2d[1:]], axis=1)
            alphas = np.linspace(0.08, 0.98, len(segs))
            rgb = matplotlib.colors.to_rgb(hex_col)
            rgba = np.zeros((len(segs), 4))
            rgba[:, :3] = rgb
            rgba[:, 3] = alphas
            lc.set_segments(segs)
            lc.set_color(rgba)
        else:
            lc.set_segments([])

    def animate(frame_i: int):
        phase, idx, act_label = schedule[frame_i]
        act_text.set_text(act_label)

        if phase == "train":
            src = tr
            rec1 = tr_rec_x1
            rec2 = tr_rec_x2
            tr_idx = idx
            wing = "Right Wing (x ≥ 0)" if src["hidden"][idx, 0] >= 0 else "Left Wing (x < 0)"
            badge_col = "#58a6ff" if src["hidden"][idx, 0] >= 0 else "#f78166"
            mode_badge.set_text(f"ONLINE LEARNING  •  {wing}")
            mode_badge.set_bbox(dict(boxstyle="round,pad=0.32", facecolor=badge_col, edgecolor="none"))
            step_text.set_text(
                f"train t = {src['t'][idx]:6.2f} s  |  step {idx:4d}/{n_tr}  |  K={args.k} updates: {idx // args.k:4d}"
            )
            e1_disp = e1_tr_roll[idx]
            b_start = max(0, idx - 600)
        else:
            src = ev
            rec1 = ev_rec_x1
            rec2 = ev_rec_x2
            tr_idx = n_tr - 1
            wing = "Right Wing (x ≥ 0)" if src["hidden"][idx, 0] >= 0 else "Left Wing (x < 0)"
            mode_badge.set_text(f"UNSEEN EVAL (FROZEN)  •  {wing}")
            mode_badge.set_bbox(dict(boxstyle="round,pad=0.32", facecolor="#3fb950", edgecolor="none"))
            step_text.set_text(
                f"eval  t = {src['t'][idx]:6.2f} s  |  unseen step {idx - fit_end:4d}/{n_ev - fit_end}  |  weights frozen"
            )
            e1_disp = float(np.mean(ev["e1"][max(fit_end, idx - 35) : idx + 1]))
            b_start = fit_end

        # 1. Observed x(t + dt) tracking
        w0 = max(0 if phase == "train" else fit_end, idx - sig_win)
        t_w = src["t"][w0 : idx + 1]
        ut_w = src["u_next"][w0 : idx + 1]
        up_w = src["u_pred"][w0 : idx + 1]
        l_x_true.set_data(t_w, ut_w)
        l_x_pred.set_data(t_w, up_w)
        d_x_true.set_data([src["t"][idx]], [src["u_next"][idx]])
        d_x_pred.set_data([src["t"][idx]], [src["u_pred"][idx]])
        t_r = max(src["t"][idx] + 0.3, src["t"][w0] + args.dt * sig_win)
        t_l = max(src["t"][0 if phase == "train" else fit_end], t_r - args.dt * (sig_win + 15))
        ax_sig.set_xlim(t_l, t_r)
        if sig_fill[0] is not None:
            sig_fill[0].remove()
        sig_fill[0] = ax_sig.fill_between(t_w, ut_w, up_w, color="#f85149", alpha=0.25, linewidth=0)
        sig_box.set_text(
            f"e1 (roll): {e1_disp:.5f}  |  |x - x̂|: {abs(src['u_next'][idx] - src['u_pred'][idx]):.3f}"
        )

        # 2. Unobserved y(t) and z(t)
        h0 = max(0 if phase == "train" else fit_end, idx - hid_win)
        t_h = src["t"][h0 : idx + 1]
        ht_r = max(src["t"][idx] + 0.2, src["t"][h0] + args.dt * hid_win)
        ht_l = max(src["t"][0 if phase == "train" else fit_end], ht_r - args.dt * (hid_win + 10))
        l_hy_true.set_data(t_h, src["hidden"][h0 : idx + 1, 1])
        l_hy_x1.set_data(t_h, rec1[h0 : idx + 1, 1])
        l_hy_x2.set_data(t_h, rec2[h0 : idx + 1, 1])
        ax_hy.set_xlim(ht_l, ht_r)

        l_hz_true.set_data(t_h, src["hidden"][h0 : idx + 1, 2])
        l_hz_x1.set_data(t_h, rec1[h0 : idx + 1, 2])
        l_hz_x2.set_data(t_h, rec2[h0 : idx + 1, 2])
        ax_hz.set_xlim(ht_l, ht_r)

        # 3 & 4. Reconstructed butterflies from x1 and x2
        t_true_x, t_true_z = float(src["hidden"][idx, 0]), float(src["hidden"][idx, 2])
        td1.set_data([t_true_x], [t_true_z])
        td2.set_data([t_true_x], [t_true_z])

        hl1.set_data(rec1[b_start : idx + 1, 0], rec1[b_start : idx + 1, 2])
        hl2.set_data(rec2[b_start : idx + 1, 0], rec2[b_start : idx + 1, 2])

        c0 = max(b_start, idx - trail_len)
        _update_comet(lc1, rec1[c0 : idx + 1, [0, 2]], "#58a6ff")
        _update_comet(lc2, rec2[c0 : idx + 1, [0, 2]], "#f78166")
        rd1.set_data([rec1[idx, 0]], [rec1[idx, 2]])
        rd2.set_data([rec2[idx, 0]], [rec2[idx, 2]])

        # 5. Online training loss & weight updates
        stride_l = max(1, (tr_idx + 1) // 600)
        t_l_arr = tr["t"][: tr_idx + 1 : stride_l]
        line_e1.set_data(t_l_arr, e1_tr_roll[: tr_idx + 1 : stride_l] + 1e-12)
        line_e2.set_data(t_l_arr, e2_tr_roll[: tr_idx + 1 : stride_l] + 1e-12)
        dot_e1.set_data([tr["t"][tr_idx]], [e1_tr_roll[tr_idx] + 1e-12])
        dot_e2.set_data([tr["t"][tr_idx]], [e2_tr_roll[tr_idx] + 1e-12])
        line_dw1.set_data(t_l_arr, dw1_smooth[: tr_idx + 1 : stride_l])
        if phase == "train":
            loss_info.set_text(f"||ΔW1||={dw1_smooth[tr_idx]:.4f}  ||ΔW2||={dw2_smooth[tr_idx]:.4f}")
        else:
            loss_info.set_text(f"FROZEN  eval e1={e1_disp:.4f}  R²_z={r2_x2[2]:.3f}")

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
    print("Collecting Lorenz online training + unseen rollout...")
    tr, ev = collect_lorenz_data(args)
    print(f"Rendering Lorenz video to {args.output} ...")
    out = render_video(tr, ev, args)
    print(f"Done! Saved video to {out.resolve()}")


if __name__ == "__main__":
    main()
