#!/usr/bin/env python3
"""Render an MP4 video visualizing state motion, online predictions, and local learning."""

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

from neurons.benchmarks import DEFAULT_REGIMES, RegimeSwitchingSine
from neurons.learners import LocalTBPTTConfig, LocalTBPTTLearner
from neurons.metrics import rolling_mean
from neurons.model import HierarchicalPCNet, NetworkConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render Benchmark 1 dynamics & online learning video")
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--steps-per-regime", type=int, default=300)
    p.add_argument("--num-regimes", type=int, default=24)
    p.add_argument("--x1-dim", type=int, default=16)
    p.add_argument("--x2-dim", type=int, default=8)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--integrator", type=str, default="rk4", choices=["euler", "heun", "rk4"])
    p.add_argument("--dt-scale1", type=float, default=1.0)
    p.add_argument("--dt-scale2", type=float, default=1.0)
    p.add_argument(
        "--top-down-mode",
        type=str,
        default="none",
        choices=["none", "pred", "error", "pc_relax"],
    )
    p.add_argument("--top-down-strength", type=float, default=1.0)
    p.add_argument("--l2-horizon", type=int, default=1, help="Layer 2 prediction horizon H (in steps)")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--lr1", type=float, default=3e-3)
    p.add_argument("--lr2", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument(
        "--l2-proj",
        type=str,
        default="decoded",
        choices=["decoded", "lda", "pca"],
        help="2D projection for Layer 2 state panel: linear decoded (u, du/dt), Fisher LDA, or PCA",
    )
    p.add_argument("--output", type=str, default="outputs/regime_sine/dynamics_evolution.mp4")
    return p.parse_args()


def _param_vec(params) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in params])


def collect_trajectory(args: argparse.Namespace) -> dict[str, np.ndarray]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    bench = RegimeSwitchingSine(
        dt=args.dt,
        steps_per_regime=args.steps_per_regime,
        num_regimes_total=args.num_regimes,
        seed=args.seed,
    )
    net_cfg = NetworkConfig(
        input_dim=bench.input_dim,
        x1_dim=args.x1_dim,
        x2_dim=args.x2_dim,
        f1_hidden_dim=args.hidden_dim,
        f2_hidden_dim=args.hidden_dim,
        integrator=args.integrator,
        dt_scale1=args.dt_scale1,
        dt_scale2=args.dt_scale2,
        layer2_causal=True,
        layer2_horizon=args.l2_horizon,
        top_down_mode=args.top_down_mode,
        top_down_strength=args.top_down_strength,
    )
    model = HierarchicalPCNet(net_cfg)
    learner = LocalTBPTTLearner(
        model,
        LocalTBPTTConfig(truncation_k=args.k, lr1=args.lr1, lr2=args.lr2, grad_clip=1.0),
    )
    learner.reset(batch_size=1)

    n = len(bench)
    hist = {
        "t": np.empty(n, dtype=np.float64),
        "u_t": np.empty(n, dtype=np.float32),
        "u_next": np.empty(n, dtype=np.float32),
        "u_pred": np.empty(n, dtype=np.float32),
        "e1": np.empty(n, dtype=np.float64),
        "e2": np.empty(n, dtype=np.float64),
        "x1": np.empty((n, args.x1_dim), dtype=np.float32),
        "x1_pred": np.empty((n, args.x1_dim), dtype=np.float32),
        "x2": np.empty((n, args.x2_dim), dtype=np.float32),
        "dx1": np.empty((n, args.x1_dim), dtype=np.float32),
        "dx2": np.empty((n, args.x2_dim), dtype=np.float32),
        "dw1": np.zeros(n, dtype=np.float64),
        "dw2": np.zeros(n, dtype=np.float64),
        "updated": np.zeros(n, dtype=bool),
        "regime": np.empty(n, dtype=np.int64),
    }

    w1_prev = _param_vec(model.layer1_parameters())
    w2_prev = _param_vec(model.layer2_parameters())

    for sample in bench:
        i = sample.step
        # Record instantaneous derivatives before state advances via step()
        assert learner.state is not None
        with torch.no_grad():
            u_b = sample.u_t.unsqueeze(0)
            dx1_val = model.layer1_derivative(learner.state, u_b)[0].numpy()
            dx2_val = model.layer2.derivative(
                learner.state.x2.detach(), model.layer2_drive(learner.state)
            )[0].numpy()

        rec = learner.step(sample.u_t, sample.u_next, sample.dt)

        hist["t"][i] = sample.t
        hist["u_t"][i] = float(sample.u_t[0].item())
        hist["u_next"][i] = float(sample.u_next[0].item())
        hist["u_pred"][i] = float(rec.u_pred[0, 0].item())
        hist["e1"][i] = rec.e1
        hist["e2"][i] = rec.e2
        hist["x1"][i] = rec.x1[0].numpy()
        hist["x1_pred"][i] = rec.x1_pred[0].numpy()
        hist["x2"][i] = rec.x2[0].numpy()
        hist["dx1"][i] = dx1_val
        hist["dx2"][i] = dx2_val
        hist["updated"][i] = rec.updated
        hist["regime"][i] = sample.regime if sample.regime is not None else 0

        if rec.updated:
            w1_now = _param_vec(model.layer1_parameters())
            w2_now = _param_vec(model.layer2_parameters())
            hist["dw1"][i] = float((w1_now - w1_prev).norm().item())
            hist["dw2"][i] = float((w2_now - w2_prev).norm().item())
            w1_prev = w1_now
            w2_prev = w2_now

    learner.flush()
    return hist


def fit_pca_basis(x_fit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit 2D PCA mean and projection matrix (D, 2) on settled trajectory."""
    mean = x_fit.mean(axis=0, keepdims=True)
    xc = x_fit - mean
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    basis = vt[:2].T  # (D, 2)
    return mean, basis


def fit_linear_decoded_basis(
    x_fit: np.ndarray,
    u_fit: np.ndarray,
    du_fit: np.ndarray,
    reg: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit linear ridge decoder x -> [u, du/dt]; return (bias (1,2), weights (D,2), r2_u, r2_du)."""
    n, d = x_fit.shape
    x_aug = np.hstack([x_fit, np.ones((n, 1), dtype=np.float64)])
    targets = np.column_stack([u_fit, du_fit]).astype(np.float64)
    reg_mat = reg * np.eye(d + 1)
    reg_mat[-1, -1] = 0.0
    theta = np.linalg.solve(x_aug.T @ x_aug + reg_mat, x_aug.T @ targets)
    w = theta[:-1, :]  # (D, 2)
    b = theta[-1:, :]  # (1, 2)
    pred = x_fit @ w + b
    r2_u = float(1.0 - np.var(targets[:, 0] - pred[:, 0]) / max(np.var(targets[:, 0]), 1e-12))
    r2_du = float(1.0 - np.var(targets[:, 1] - pred[:, 1]) / max(np.var(targets[:, 1]), 1e-12))
    return b, w, r2_u, r2_du


def fit_lda_basis(
    x_fit: np.ndarray,
    regimes_fit: np.ndarray,
    reg: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit regularized 2D Fisher LDA basis maximizing between-regime / within-regime scatter."""
    d = x_fit.shape[1]
    mean = x_fit.mean(axis=0, keepdims=True)
    sb = np.zeros((d, d), dtype=np.float64)
    sw = np.zeros((d, d), dtype=np.float64)
    for r in np.unique(regimes_fit):
        xr = x_fit[regimes_fit == r]
        mr = xr.mean(axis=0, keepdims=True)
        sb += len(xr) * (mr - mean).T @ (mr - mean)
        sw += (xr - mr).T @ (xr - mr)
    sw += reg * np.eye(d)
    vals, vecs = np.linalg.eig(np.linalg.solve(sw, sb))
    order = np.argsort(vals.real)[::-1]
    basis = vecs[:, order[:2]].real
    # Normalize columns to unit Euclidean norm so velocity scale stays well-conditioned
    basis /= np.linalg.norm(basis, axis=0, keepdims=True) + 1e-12
    return mean, basis


def build_frame_schedule(n_steps: int) -> list[tuple[int, str]]:
    """3-act timeline: Early Learning -> Fast-Forward -> Converged Adaptation."""
    frames: list[tuple[int, str]] = []
    # Act 1: Early online learning (first 3.2 regimes = steps 0..960, 3 steps/frame -> 320 frames)
    early_end = min(960, n_steps - 1)
    for s in range(0, early_end, 3):
        frames.append((s, "ACT 1: EARLY ONLINE LEARNING (FROM RANDOM WEIGHTS)"))

    # Act 2: Fast-forward through middle training (90 frames)
    late_start = max(early_end + 1, n_steps - 1020)
    if late_start > early_end + 1:
        ff_steps = np.linspace(early_end, late_start, 90, dtype=int)
        for s in ff_steps:
            frames.append((int(s), "ACT 2: FAST-FORWARD ONLINE TRAINING"))

    # Act 3: Converged online adaptation across final 3.4 regimes (3 steps/frame -> ~340 frames)
    for s in range(late_start, n_steps, 3):
        frames.append((s, "ACT 3: CONVERGED ADAPTATION ACROSS REGIME SWITCHES"))

    if frames[-1][0] != n_steps - 1:
        frames.append((n_steps - 1, "ACT 3: CONVERGED ADAPTATION ACROSS REGIME SWITCHES"))
    return frames


def render_video(hist: dict[str, np.ndarray], args: argparse.Namespace) -> Path:
    n = len(hist["t"])
    t = hist["t"]
    u_next = hist["u_next"]
    u_pred = hist["u_pred"]
    e1_roll = rolling_mean(hist["e1"], window=20)
    e2_roll = rolling_mean(hist["e2"], window=20)
    regimes = hist["regime"]
    switches = np.where(regimes[1:] != regimes[:-1])[0] + 1

    u_persist = float(np.mean((hist["u_next"] - hist["u_t"]) ** 2))
    h = max(1, int(args.l2_horizon))
    x1_persist = float(np.mean((hist["x1"][n // 2 + h :] - hist["x1"][n // 2 : n - h]) ** 2))

    # Project x1 into 2D PCA coordinates fitted on the settled second half.
    m1, b1 = fit_pca_basis(hist["x1"][n // 2 :])
    x1_2d = (hist["x1"] - m1) @ b1
    dx1_2d = hist["dx1"] @ b1

    # Project x2 into the requested 2D subspace (linear decoded factors, Fisher LDA, or PCA).
    du_true = np.gradient(hist["u_t"], args.dt)
    if args.l2_proj == "decoded":
        b2_bias, w2_dec, r2_u, r2_du = fit_linear_decoded_basis(
            hist["x2"][n // 2 :],
            hist["u_t"][n // 2 :],
            du_true[n // 2 :],
        )
        x2_2d = hist["x2"] @ w2_dec + b2_bias
        dx2_2d = hist["dx2"] @ w2_dec
        l2_title = f"Layer 2 Linear Decoded Factors  (R²_u={r2_u:.3f}, R²_du={r2_du:.3f})"
        l2_xlabel = "Decoded û(x2)  [signal]"
        l2_ylabel = "Decoded d̂u/dt(x2)  [velocity]"
    elif args.l2_proj == "lda":
        m2, b2 = fit_lda_basis(hist["x2"][n // 2 :], regimes[n // 2 :])
        x2_2d = (hist["x2"] - m2) @ b2
        dx2_2d = hist["dx2"] @ b2
        l2_title = "Layer 2 State Motion:  x2(t) in Fisher LDA Subspace"
        l2_xlabel = "LD 1 (regime discriminant)"
        l2_ylabel = "LD 2 (regime discriminant)"
    else:
        m2, b2 = fit_pca_basis(hist["x2"][n // 2 :])
        x2_2d = (hist["x2"] - m2) @ b2
        dx2_2d = hist["dx2"] @ b2
        l2_title = "Layer 2 State Motion:  x2(t)  &  dx2/dt (2D PCA)"
        l2_xlabel = "PC 1"
        l2_ylabel = "PC 2"

    # Compute smooth recent parameter update norms for visualization
    dw1_smooth = rolling_mean(hist["dw1"], window=25) * args.k
    dw2_smooth = rolling_mean(hist["dw2"], window=25) * args.k

    # Styling (high-contrast dark theme)
    bg_fig = "#0d1117"
    bg_ax = "#161b22"
    grid_col = "#30363d"
    txt_col = "#e6edf3"
    muted_col = "#8b949e"
    regime_palette = ["#58a6ff", "#f78166", "#3fb950"]
    regime_labels = [
        f"Regime 0: {DEFAULT_REGIMES[0].freq_hz} Hz, A={DEFAULT_REGIMES[0].amplitude}",
        f"Regime 1: {DEFAULT_REGIMES[1].freq_hz} Hz, A={DEFAULT_REGIMES[1].amplitude}",
        f"Regime 2: {DEFAULT_REGIMES[2].freq_hz} Hz, A={DEFAULT_REGIMES[2].amplitude}",
    ]

    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=bg_fig)
    gs = gridspec.GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[1.05, 1.0],
        width_ratios=[1.05, 1.05, 1.1],
        left=0.055,
        right=0.945,
        top=0.845,
        bottom=0.07,
        wspace=0.22,
        hspace=0.31,
    )

    ax_sig = fig.add_subplot(gs[0, 0:2])
    ax_vec = fig.add_subplot(gs[0, 2])
    ax_x1 = fig.add_subplot(gs[1, 0])
    ax_x2 = fig.add_subplot(gs[1, 1])
    ax_loss = fig.add_subplot(gs[1, 2])

    for ax in (ax_sig, ax_vec, ax_x1, ax_x2, ax_loss):
        ax.set_facecolor(bg_ax)
        ax.tick_params(colors=muted_col, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(grid_col)
        ax.grid(True, color=grid_col, alpha=0.45, lw=0.7)

    # Top title & dynamic status banner (2 clean non-overlapping rows)
    td_tag = (
        f"Open-Loop, H={args.l2_horizon}"
        if args.top_down_mode == "none"
        else f"Closed-Loop ({args.top_down_mode}, α={args.top_down_strength:g}, H={args.l2_horizon})"
    )
    fig.text(
        0.055,
        0.968,
        f"Hierarchical Continuous-Time PCN [{td_tag}]  —  Online Dynamics",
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
    regime_badge = fig.text(
        0.945,
        0.924,
        "",
        color="#0d1117",
        fontsize=10,
        fontweight="bold",
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=regime_palette[0], edgecolor="none"),
    )

    # --- Panel 1: Layer 1 Signal Prediction ---
    ax_sig.set_title("Layer 1 Prediction:  g1(x1(t))  vs.  True u(t + dt)", color=txt_col, fontsize=11, pad=8)
    ax_sig.set_xlabel("Time (s)", color=muted_col, fontsize=9.5)
    ax_sig.set_ylabel("Signal u", color=muted_col, fontsize=9.5)
    ax_sig.set_ylim(-2.25, 2.25)

    (line_u_true,) = ax_sig.plot([], [], color="#58a6ff", lw=2.0, label="True u(t + dt)")
    (line_u_pred,) = ax_sig.plot([], [], color="#ffa657", lw=1.8, ls="--", label="Pred g1(x1)")
    (dot_u_true,) = ax_sig.plot([], [], "o", color="#58a6ff", ms=7, zorder=5)
    (dot_u_pred,) = ax_sig.plot([], [], "o", color="#ffa657", ms=6, zorder=6)
    sig_err_box = ax_sig.text(
        0.015,
        0.91,
        "",
        transform=ax_sig.transAxes,
        color=txt_col,
        fontsize=9,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#0d1117", edgecolor=grid_col, alpha=0.85),
    )
    ax_sig.legend(loc="upper right", facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=9)
    sig_fill_holder: list = [None]
    sig_switch_lines: list = []

    # --- Panel 2: Layer 2 Vector Prediction g2(x2) vs x1 ---
    dims = np.arange(args.x1_dim)
    x1_lim = float(np.percentile(np.abs(hist["x1"]), 99.5)) * 1.15
    ax_vec.set_title("Layer 2 Prediction:  g2(x2(t))  matching 16-D  x1(t)", color=txt_col, fontsize=11, pad=8)
    ax_vec.set_xlabel("Layer 1 State Dimension", color=muted_col, fontsize=9.5)
    ax_vec.set_ylabel("Activation", color=muted_col, fontsize=9.5)
    ax_vec.set_xlim(-0.7, args.x1_dim - 0.3)
    ax_vec.set_ylim(-x1_lim, x1_lim)
    ax_vec.axhline(0.0, color=muted_col, lw=0.8, alpha=0.5)

    bars_x1 = ax_vec.bar(dims - 0.18, np.zeros(args.x1_dim), width=0.34, color="#58a6ff", alpha=0.85, label="Actual x1(t)")
    bars_x1_pred = ax_vec.bar(
        dims + 0.18, np.zeros(args.x1_dim), width=0.34, color="#3fb950", alpha=0.85, label="Pred g2(x2)"
    )
    ax_vec.legend(loc="upper right", facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=8.5)
    vec_err_box = ax_vec.text(
        0.02,
        0.90,
        "",
        transform=ax_vec.transAxes,
        color=txt_col,
        fontsize=8.5,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117", edgecolor=grid_col, alpha=0.85),
    )

    # --- Panel 3 & 4: Phase-Space Trajectories for x1 and x2 ---
    def _setup_phase_ax(ax, title: str, pts: np.ndarray, xlabel: str = "PC 1", ylabel: str = "PC 2"):
        pad = 1.15
        xmax = float(np.percentile(np.abs(pts[:, 0]), 99.5)) * pad
        ymax = float(np.percentile(np.abs(pts[:, 1]), 99.5)) * pad
        ax.set_title(title, color=txt_col, fontsize=10.5, pad=8)
        ax.set_xlabel(xlabel, color=muted_col, fontsize=9.5)
        ax.set_ylabel(ylabel, color=muted_col, fontsize=9.5)
        ax.set_xlim(-xmax, xmax)
        ax.set_ylim(-ymax, ymax)
        ax.axhline(0, color=grid_col, lw=0.7, alpha=0.5)
        ax.axvline(0, color=grid_col, lw=0.7, alpha=0.5)
        # Background scatter showing visited manifold
        bg_sc = ax.scatter([], [], s=4, alpha=0.16, linewidths=0)
        # Fading comet trail via LineCollection
        lc = LineCollection([], linewidths=2.2, zorder=4)
        ax.add_collection(lc)
        (dot,) = ax.plot([], [], "o", color="#ffffff", ms=7.5, mec="#0d1117", mew=1.2, zorder=6)
        quiv = ax.quiver(
            [0.0],
            [0.0],
            [0.0],
            [0.0],
            color="#f0e68c",
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.011,
            headwidth=4.0,
            zorder=7,
        )
        vel_txt = ax.text(
            0.02,
            0.91,
            "",
            transform=ax.transAxes,
            color="#f0e68c",
            fontsize=8.5,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117", edgecolor=grid_col, alpha=0.85),
        )
        return bg_sc, lc, dot, quiv, vel_txt, (xmax, ymax)

    bg_x1, lc_x1, dot_x1, quiv_x1, vel_x1_txt, (xlim1, ylim1) = _setup_phase_ax(
        ax_x1, "Layer 1 State Motion:  x1(t)  &  dx1/dt (2D PCA)", x1_2d
    )
    bg_x2, lc_x2, dot_x2, quiv_x2, vel_x2_txt, (xlim2, ylim2) = _setup_phase_ax(
        ax_x2, l2_title, x2_2d, xlabel=l2_xlabel, ylabel=l2_ylabel
    )

    # Overlay exact ground-truth (u, du/dt) reference ellipses when showing linear decoded factors
    if args.l2_proj == "decoded":
        theta = np.linspace(0.0, 2.0 * np.pi, 240)
        for r_idx, spec in enumerate(DEFAULT_REGIMES):
            u_ell = spec.amplitude * np.sin(theta) + spec.offset
            du_ell = spec.amplitude * (2.0 * np.pi * spec.freq_hz) * np.cos(theta)
            ax_x2.plot(
                u_ell,
                du_ell,
                color=regime_palette[r_idx % len(regime_palette)],
                ls=":",
                lw=1.1,
                alpha=0.55,
                zorder=2,
            )

    # Scale arrows cleanly even when x and y axes have different physical units (e.g. u vs du/dt)
    dx1_scale = 0.22 * max(xlim1, ylim1) / max(float(np.percentile(np.linalg.norm(dx1_2d, axis=1), 90)), 1e-6)
    dx2_norm_xy = np.hypot(dx2_2d[:, 0] / max(xlim2, 1e-6), dx2_2d[:, 1] / max(ylim2, 1e-6))
    dx2_scale = 0.22 / max(float(np.percentile(dx2_norm_xy, 90)), 1e-6)

    # --- Panel 5: Online Local Losses & Weight Update Activity ---
    ax_loss.set_title("Online Local Learning:  e1, e2  (log MSE) &  K=5 Updates", color=txt_col, fontsize=11, pad=8)
    ax_loss.set_xlabel("Time (s)", color=muted_col, fontsize=9.5)
    ax_loss.set_ylabel("Rolling MSE (log)", color=muted_col, fontsize=9.5)
    ax_loss.set_xlim(0.0, float(t[-1]))
    ax_loss.set_ylim(2e-5, 2.0)
    ax_loss.set_yscale("log")

    for sw in switches:
        ax_loss.axvline(t[sw], color=grid_col, ls=":", lw=0.7, alpha=0.55)
    ax_loss.axhline(u_persist, color="#58a6ff", ls="--", lw=0.9, alpha=0.55, label="u persist")
    ax_loss.axhline(x1_persist, color="#3fb950", ls="--", lw=0.9, alpha=0.55, label="x1 persist")

    (line_e1,) = ax_loss.plot([], [], color="#58a6ff", lw=1.6, label="e1 (Layer 1)")
    (line_e2,) = ax_loss.plot([], [], color="#3fb950", lw=1.6, label="e2 (Layer 2)")
    (dot_e1,) = ax_loss.plot([], [], "o", color="#58a6ff", ms=5.5, zorder=6)
    (dot_e2,) = ax_loss.plot([], [], "o", color="#3fb950", ms=5.5, zorder=6)
    ax_loss.legend(loc="lower left", ncol=2, facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=7.5)

    # Twin axis showing smooth parameter update magnitude ||ΔW||
    ax_dw = ax_loss.twinx()
    ax_dw.set_ylabel("||ΔW|| / step", color="#d2a8ff", fontsize=8.5)
    ax_dw.tick_params(axis="y", colors="#d2a8ff", labelsize=8)
    ax_dw.spines["right"].set_color("#d2a8ff")
    ax_dw.spines["top"].set_visible(False)
    dw_max = max(float(np.max(dw1_smooth)), float(np.max(dw2_smooth)), 1e-4) * 1.25
    ax_dw.set_ylim(0.0, dw_max)
    (line_dw1,) = ax_dw.plot([], [], color="#d2a8ff", lw=1.0, alpha=0.65)

    loss_info = ax_loss.text(
        0.98,
        0.92,
        "",
        transform=ax_loss.transAxes,
        color="#d2a8ff",
        fontsize=8,
        family="monospace",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117", edgecolor=grid_col, alpha=0.85),
    )

    frame_schedule = build_frame_schedule(n)
    sig_window_steps = 220  # 11 seconds visible
    trail_len = 55

    def _update_phase_panel(
        idx: int,
        pts: np.ndarray,
        vel: np.ndarray,
        vscale: float,
        bg_sc,
        lc: LineCollection,
        dot,
        quiv,
        vel_txt,
        layer_name: str,
    ) -> None:
        # Subsampled history cloud up to idx
        hist_start = max(0, idx - 1200)
        stride = 2 if (idx - hist_start) > 400 else 1
        bg_pts = pts[hist_start : idx + 1 : stride]
        bg_reg = regimes[hist_start : idx + 1 : stride]
        bg_cols = [regime_palette[int(r) % len(regime_palette)] for r in bg_reg]
        bg_sc.set_offsets(bg_pts)
        bg_sc.set_color(bg_cols)

        # Glowing fading comet tail
        t0 = max(0, idx - trail_len)
        tail = pts[t0 : idx + 1]
        if len(tail) >= 2:
            segs = np.stack([tail[:-1], tail[1:]], axis=1)
            alphas = np.linspace(0.08, 0.98, len(segs))
            r_col = matplotlib.colors.to_rgb(regime_palette[int(regimes[idx]) % len(regime_palette)])
            rgba = np.zeros((len(segs), 4))
            rgba[:, :3] = r_col
            rgba[:, 3] = alphas
            lc.set_segments(segs)
            lc.set_color(rgba)
        else:
            lc.set_segments([])

        px, py = float(pts[idx, 0]), float(pts[idx, 1])
        vx, vy = float(vel[idx, 0]) * vscale, float(vel[idx, 1]) * vscale
        dot.set_data([px], [py])
        quiv.set_offsets(np.array([[px, py]]))
        quiv.set_UVC([vx], [vy])

        speed = float(np.linalg.norm(hist[f"dx{layer_name}"][idx]))
        vel_txt.set_text(f"||dx{layer_name}/dt|| = {speed:5.2f}")

    def animate(frame_i: int):
        idx, act_label = frame_schedule[frame_i]
        r_now = int(regimes[idx])
        r_col = regime_palette[r_now % len(regime_palette)]

        # Update top banner
        act_text.set_text(act_label)
        regime_badge.set_text(regime_labels[r_now])
        regime_badge.set_bbox(dict(boxstyle="round,pad=0.35", facecolor=r_col, edgecolor="none"))
        upd_count = int(idx // args.k)
        step_text.set_text(f"t = {t[idx]:6.2f} s  |  step {idx:4d}/{n}  |  K={args.k} updates: {upd_count:4d}")

        # 1. Layer 1 signal tracking
        w0 = max(0, idx - sig_window_steps)
        t_win = t[w0 : idx + 1]
        u_t_win = u_next[w0 : idx + 1]
        u_p_win = u_pred[w0 : idx + 1]
        line_u_true.set_data(t_win, u_t_win)
        line_u_pred.set_data(t_win, u_p_win)
        dot_u_true.set_data([t[idx]], [u_next[idx]])
        dot_u_pred.set_data([t[idx]], [u_pred[idx]])

        t_right = max(t[idx] + 0.6, args.dt * sig_window_steps)
        t_left = max(0.0, t_right - args.dt * (sig_window_steps + 12))
        ax_sig.set_xlim(t_left, t_right)

        if sig_fill_holder[0] is not None:
            sig_fill_holder[0].remove()
        sig_fill_holder[0] = ax_sig.fill_between(
            t_win, u_t_win, u_p_win, color="#f85149", alpha=0.22, linewidth=0
        )

        for ln in sig_switch_lines:
            ln.remove()
        sig_switch_lines.clear()
        for sw in switches:
            if t_left <= t[sw] <= t_right:
                sig_switch_lines.append(
                    ax_sig.axvline(t[sw], color="#d2a8ff", ls=":", lw=1.2, alpha=0.8)
                )

        sig_err_box.set_text(
            f"e1 (roll 20): {e1_roll[idx]:.5f}  |  |err|: {abs(u_next[idx] - u_pred[idx]):.3f}"
        )

        # 2. Layer 2 vector prediction g2(x2) vs x1
        x1_now = hist["x1"][idx]
        x1_p_now = hist["x1_pred"][idx]
        for b, val in zip(bars_x1, x1_now):
            b.set_height(float(val))
        for b, val in zip(bars_x1_pred, x1_p_now):
            b.set_height(float(val))
        vec_err_box.set_text(f"e2 (roll 20): {e2_roll[idx]:.5f}")

        # 3 & 4. Phase-space state motion + velocity arrows
        _update_phase_panel(idx, x1_2d, dx1_2d, dx1_scale, bg_x1, lc_x1, dot_x1, quiv_x1, vel_x1_txt, "1")
        _update_phase_panel(idx, x2_2d, dx2_2d, dx2_scale, bg_x2, lc_x2, dot_x2, quiv_x2, vel_x2_txt, "2")

        # 5. Full-stream loss & weight update curve
        stride_l = max(1, (idx + 1) // 600)
        t_l = t[: idx + 1 : stride_l]
        e1_l = e1_roll[: idx + 1 : stride_l] + 1e-12
        e2_l = e2_roll[: idx + 1 : stride_l] + 1e-12
        dw1_l = dw1_smooth[: idx + 1 : stride_l]

        line_e1.set_data(t_l, e1_l)
        line_e2.set_data(t_l, e2_l)
        dot_e1.set_data([t[idx]], [e1_roll[idx] + 1e-12])
        dot_e2.set_data([t[idx]], [e2_roll[idx] + 1e-12])
        line_dw1.set_data(t_l, dw1_l)
        loss_info.set_text(f"||ΔW1||={dw1_smooth[idx]:.4f}  ||ΔW2||={dw2_smooth[idx]:.4f}")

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
        frames=len(frame_schedule),
        interval=1000.0 / args.fps,
        blit=False,
    )
    anim.save(str(out_path), writer=writer, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    args = parse_args()
    print("Collecting online trajectory...")
    hist = collect_trajectory(args)
    print(f"Rendering video to {args.output} ...")
    out = render_video(hist, args)
    print(f"Done! Saved video to {out.resolve()}")


if __name__ == "__main__":
    main()
