#!/usr/bin/env python3
"""Benchmark & render MP4 video for a 3-Layer PCN (x1 -> x2 -> x3) on Benchmark 3."""

from __future__ import annotations

import argparse
import json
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
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from neurons.learners import DeepLocalTBPTTConfig, DeepLocalTBPTTLearner
from neurons.metrics import _bucket_stats, linear_regime_probe, rolling_mean


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run & render 3-Layer PCN on Benchmark 3 Walker Telemetry")
    p.add_argument("--num-steps", type=int, default=8000)
    p.add_argument("--eval-steps", type=int, default=2500)
    p.add_argument("--noise-std", type=float, default=0.02)
    p.add_argument("--dropout-prob", type=float, default=0.12)
    p.add_argument("--dims", type=int, nargs=3, default=[24, 12, 6])
    p.add_argument("--hiddens", type=int, nargs=3, default=[64, 64, 48])
    p.add_argument("--dt-scales", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    p.add_argument("--leaks", type=float, nargs=3, default=[2.0, 2.0, 1.0])
    p.add_argument("--horizons", type=int, nargs=3, default=[1, 3, 10])
    p.add_argument("--top-down-mode", type=str, default="pc_relax", choices=["none", "pc_relax"])
    p.add_argument("--alphas", type=float, nargs=2, default=[1.0, 1.0])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--output-dir", type=str, default="outputs/telemetry_3layer")
    p.add_argument("--no-video", action="store_true")
    return p.parse_args()


def _walker_skeleton(u_phys: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    tz, pitch, rh, rk, lh, lk = [float(v) for v in u_phys]
    hip_x, hip_y = 0.0, 1.05 + 0.35 * tz
    l_torso, l_thigh, l_shin = 0.58, 0.52, 0.50
    sh_x = hip_x + l_torso * np.sin(pitch)
    sh_y = hip_y + l_torso * np.cos(pitch)
    head_x = hip_x + (l_torso + 0.14) * np.sin(pitch)
    head_y = hip_y + (l_torso + 0.14) * np.cos(pitch)

    def _leg(hip_ang: float, knee_ang: float):
        th = pitch + 0.85 * hip_ang
        kn_x = hip_x + l_thigh * np.sin(th)
        kn_y = hip_y - l_thigh * np.cos(th)
        bend = max(0.05, 0.65 * (knee_ang + 0.65))
        sh_ang = th - bend
        ft_x = kn_x + l_shin * np.sin(sh_ang)
        ft_y = kn_y - l_shin * np.cos(sh_ang)
        return (np.array([hip_x, kn_x, ft_x]), np.array([hip_y, kn_y, ft_y]))

    return {
        "torso": (np.array([hip_x, sh_x]), np.array([hip_y, sh_y])),
        "head": (np.array([head_x]), np.array([head_y])),
        "r_leg": _leg(rh, rk),
        "l_leg": _leg(lh, lk),
    }


def _fit_pca(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x - m, full_matrices=False)
    return m, vt[:2].T


def collect_and_evaluate(args: argparse.Namespace):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tr_bench = IrregularWalkerTelemetry(
        num_steps=args.num_steps,
        dropout_prob=args.dropout_prob,
        noise_std=args.noise_std,
        seed=args.seed,
    )
    cfg = DeepNetworkConfig(
        input_dim=6,
        layer_dims=tuple(args.dims),
        hidden_dims=tuple(args.hiddens),
        dt_scales=tuple(args.dt_scales),
        leaks=tuple(args.leaks),
        horizons=tuple(args.horizons),
        max_sub_dt=0.04,
        top_down_mode=args.top_down_mode,
        top_down_strengths=tuple(args.alphas),
        observe_then_evolve=True,
    )
    model = DeepHierarchicalPCNet(cfg)
    learner = DeepLocalTBPTTLearner(
        model,
        DeepLocalTBPTTConfig(truncation_k=args.k, lrs=(args.lr, args.lr, args.lr), grad_clip=1.0),
    )
    learner.reset(1)

    n = len(tr_bench)
    d1, d2, d3 = args.dims
    tr = {
        "t": np.empty(n, dtype=np.float64),
        "dt": np.empty(n, dtype=np.float64),
        "u_t": np.empty((n, 6), dtype=np.float32),
        "u_next": np.empty((n, 6), dtype=np.float32),
        "u_pred": np.empty((n, 6), dtype=np.float32),
        "e1": np.empty(n, dtype=np.float64),
        "e2": np.empty(n, dtype=np.float64),
        "e3": np.empty(n, dtype=np.float64),
        "x1": np.empty((n, d1), dtype=np.float32),
        "x2": np.empty((n, d2), dtype=np.float32),
        "x3": np.empty((n, d3), dtype=np.float32),
        "d1_norm": np.empty(n, dtype=np.float64),
        "d2_norm": np.empty(n, dtype=np.float64),
        "d3_norm": np.empty(n, dtype=np.float64),
        "x1_norm": np.empty(n, dtype=np.float64),
        "x2_norm": np.empty(n, dtype=np.float64),
        "x3_norm": np.empty(n, dtype=np.float64),
        "regime": np.empty(n, dtype=np.int64),
        "u_mean": tr_bench.u_mean,
        "u_std": tr_bench.u_std,
    }

    for sample in tr_bench:
        i = sample.step
        rec = learner.step(sample.u_t, sample.u_next, sample.dt)
        tr["t"][i] = sample.t
        tr["dt"][i] = sample.dt
        tr["u_t"][i] = sample.u_t.numpy()
        tr["u_next"][i] = sample.u_next.numpy()
        tr["u_pred"][i] = rec.u_pred[0].numpy()
        tr["e1"][i], tr["e2"][i], tr["e3"][i] = rec.errors
        tr["x1"][i] = rec.states[0][0].numpy()
        tr["x2"][i] = rec.states[1][0].numpy()
        tr["x3"][i] = rec.states[2][0].numpy()
        tr["d1_norm"][i], tr["d2_norm"][i], tr["d3_norm"][i] = rec.deriv_norms
        tr["x1_norm"][i], tr["x2_norm"][i], tr["x3_norm"][i] = rec.state_norms
        tr["regime"][i] = sample.regime if sample.regime is not None else 0
    learner.flush()

    # Frozen unseen eval rollout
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
        "e2": np.empty(ne, dtype=np.float64),
        "e3": np.empty(ne, dtype=np.float64),
        "x1": np.empty((ne, d1), dtype=np.float32),
        "x2": np.empty((ne, d2), dtype=np.float32),
        "x3": np.empty((ne, d3), dtype=np.float32),
        "d1_norm": np.empty(ne, dtype=np.float64),
        "d2_norm": np.empty(ne, dtype=np.float64),
        "d3_norm": np.empty(ne, dtype=np.float64),
        "x1_norm": np.empty(ne, dtype=np.float64),
        "x2_norm": np.empty(ne, dtype=np.float64),
        "x3_norm": np.empty(ne, dtype=np.float64),
        "regime": np.empty(ne, dtype=np.int64),
        "u_mean": ev_bench.u_mean,
        "u_std": ev_bench.u_std,
    }
    st = model.init_state(1)
    with torch.no_grad():
        for sample in ev_bench:
            i = sample.step
            st, out = model.step(st, sample.u_t.unsqueeze(0), sample.dt)
            ev["t"][i] = sample.t
            ev["dt"][i] = sample.dt
            ev["u_t"][i] = sample.u_t.numpy()
            ev["u_next"][i] = sample.u_next.numpy()
            ev["u_pred"][i] = out.preds[0][0].numpy()
            ev["e1"][i] = float(((out.preds[0][0] - sample.u_next) ** 2).mean().item())
            assert out.targets[1] is not None and out.targets[2] is not None
            ev["e2"][i] = float(((out.preds[1][0] - out.targets[1][0]) ** 2).mean().item())
            ev["e3"][i] = float(((out.preds[2][0] - out.targets[2][0]) ** 2).mean().item())
            ev["x1"][i] = st.states[0][0].numpy()
            ev["x2"][i] = st.states[1][0].numpy()
            ev["x3"][i] = st.states[2][0].numpy()
            ev["d1_norm"][i] = float(out.derivatives[0].norm(dim=-1).mean().item())
            ev["d2_norm"][i] = float(out.derivatives[1].norm(dim=-1).mean().item())
            ev["d3_norm"][i] = float(out.derivatives[2].norm(dim=-1).mean().item())
            ev["x1_norm"][i] = float(st.states[0].norm(dim=-1).mean().item())
            ev["x2_norm"][i] = float(st.states[1].norm(dim=-1).mean().item())
            ev["x3_norm"][i] = float(st.states[2].norm(dim=-1).mean().item())
            ev["regime"][i] = sample.regime if sample.regime is not None else 0

    # Metrics summary
    s = n // 2
    b = 150
    h2, h3 = args.horizons[1], args.horizons[2]
    u_pers_tr = float(np.mean((tr["u_next"][s:] - tr["u_t"][s:]) ** 2))
    x1_pers_tr = float(np.mean((tr["x1"][s + h2 :] - tr["x1"][s : n - h2]) ** 2))
    x2_pers_tr = float(np.mean((tr["x2"][s + h3 :] - tr["x2"][s : n - h3]) ** 2))

    u_pers_ev = float(np.mean((ev["u_next"][b:] - ev["u_t"][b:]) ** 2))
    e1_ev = float(np.mean(ev["e1"][b:]))

    v1 = float(np.mean(ev["d1_norm"][b:] / (ev["x1_norm"][b:] + 1e-6)))
    v2 = float(np.mean(ev["d2_norm"][b:] / (ev["x2_norm"][b:] + 1e-6)))
    v3 = float(np.mean(ev["d3_norm"][b:] / (ev["x3_norm"][b:] + 1e-6)))

    summary = {
        "params": sum(p.numel() for p in model.parameters()),
        "dims": args.dims,
        "horizons": args.horizons,
        "dt_scales": args.dt_scales,
        "leaks": args.leaks,
        "top_down_mode": args.top_down_mode,
        "e1_mse_tail": float(np.mean(tr["e1"][s:])),
        "e1_skill_tail": 1.0 - float(np.mean(tr["e1"][s:])) / u_pers_tr,
        "e2_mse_tail": float(np.mean(tr["e2"][s:])),
        "e2_skill_tail": 1.0 - float(np.mean(tr["e2"][s:])) / max(x1_pers_tr, 1e-12),
        "e3_mse_tail": float(np.mean(tr["e3"][s:])),
        "e3_skill_tail": 1.0 - float(np.mean(tr["e3"][s:])) / max(x2_pers_tr, 1e-12),
        "eval_e1_mse": e1_ev,
        "eval_e1_skill": 1.0 - e1_ev / max(u_pers_ev, 1e-12),
        "dt_buckets_eval": {
            "short_lt_30ms": _bucket_stats(ev["e1"][b:], ev["u_t"][b:], ev["u_next"][b:], ev["dt"][b:], 0.0, 0.03),
            "med_30_100ms": _bucket_stats(ev["e1"][b:], ev["u_t"][b:], ev["u_next"][b:], ev["dt"][b:], 0.03, 0.10),
            "long_ge_100ms": _bucket_stats(ev["e1"][b:], ev["u_t"][b:], ev["u_next"][b:], ev["dt"][b:], 0.10, 10.0),
        },
        "rel_velocities": {"x1": v1, "x2": v2, "x3": v3},
        "gait_probe_acc": {
            "x1": linear_regime_probe(ev["x1"][b:], ev["regime"][b:], split_frac=0.6, reg=1.0),
            "x2": linear_regime_probe(ev["x2"][b:], ev["regime"][b:], split_frac=0.6, reg=1.0),
            "x3": linear_regime_probe(ev["x3"][b:], ev["regime"][b:], split_frac=0.6, reg=1.0),
        },
    }
    return tr, ev, summary


def render_video(tr: dict, ev: dict, summary: dict, args: argparse.Namespace, out_path: Path) -> Path:
    n_tr = len(tr["t"])
    n_ev = len(ev["t"])
    burn = 150

    e1_r = rolling_mean(tr["e1"], 30)
    e2_r = rolling_mean(tr["e2"], 30)
    e3_r = rolling_mean(tr["e3"], 30)

    # Fit 2D PCA per layer on unseen eval rollout
    m1, b1 = _fit_pca(ev["x1"][burn:])
    m2, b2 = _fit_pca(ev["x2"][burn:])
    m3, b3 = _fit_pca(ev["x3"][burn:])

    tr_2d = ((tr["x1"] - m1) @ b1, (tr["x2"] - m2) @ b2, (tr["x3"] - m3) @ b3)
    ev_2d = ((ev["x1"] - m1) @ b1, (ev["x2"] - m2) @ b2, (ev["x3"] - m3) @ b3)

    # 3-act schedule (~720 frames @ 30 FPS = 24 seconds)
    schedule: list[tuple[str, int, str]] = []
    for s in range(0, min(840, n_tr), 3):
        schedule.append(("train", s, "ACT 1: EARLY ONLINE LEARNING (3-LAYER LOCAL TBPTT)"))
    for s in np.linspace(min(840, n_tr - 1), n_tr - 1, 80, dtype=int):
        schedule.append(("train", int(s), "ACT 2: FAST-FORWARD ONLINE TRAINING (e1, e2, e3 CONVERGING)"))
    ev_end = min(n_ev, burn + 1080)
    for s in range(burn, ev_end, 3):
        schedule.append(("eval", s, "ACT 3: UNSEEN IRREGULAR TELEMETRY — ALL 3 LAYERS IN MOTION (FROZEN)"))
    if schedule[-1][1] != ev_end - 1:
        schedule.append(("eval", ev_end - 1, "ACT 3: UNSEEN IRREGULAR TELEMETRY — ALL 3 LAYERS IN MOTION (FROZEN)"))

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
        height_ratios=[1.02, 1.0],
        width_ratios=[1.0, 1.0, 1.0],
        left=0.05,
        right=0.96,
        top=0.845,
        bottom=0.07,
        wspace=0.22,
        hspace=0.32,
    )

    ax_walk = fig.add_subplot(gs[0, 0])
    ax_sig = fig.add_subplot(gs[0, 1])
    ax_loss = fig.add_subplot(gs[0, 2])
    ax_l1 = fig.add_subplot(gs[1, 0])
    ax_l2 = fig.add_subplot(gs[1, 1])
    ax_l3 = fig.add_subplot(gs[1, 2])

    for ax in (ax_walk, ax_sig, ax_loss, ax_l1, ax_l2, ax_l3):
        ax.set_facecolor(bg_ax)
        ax.tick_params(colors=muted_col, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color(grid_col)
        ax.grid(True, color=grid_col, alpha=0.42, lw=0.7)

    dims_str = "→".join(str(d) for d in args.dims)
    h_str = ",".join(str(h) for h in args.horizons)
    fig.text(
        0.05,
        0.968,
        f"3-Layer Continuous-Time PCN ({dims_str}, H=[{h_str}], {args.top_down_mode})  —  Irregular Walker",
        color=txt_col,
        fontsize=13.5,
        fontweight="bold",
        va="top",
    )
    step_text = fig.text(
        0.96, 0.965, "", color=txt_col, fontsize=9.8, family="monospace", ha="right", va="top"
    )
    act_text = fig.text(0.05, 0.922, "", color="#d2a8ff", fontsize=10.2, fontweight="bold", va="top")
    regime_badge = fig.text(
        0.96,
        0.924,
        "",
        color="#0d1117",
        fontsize=9.8,
        fontweight="bold",
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=gait_colors[0], edgecolor="none"),
    )

    # Top-Left: Planar Walker Stick Figure
    ax_walk.set_title("6-DoF Walker Pose:  True (cyan) vs. g1(x1) (orange)", color=txt_col, fontsize=10, pad=7)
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
        fontsize=8.3,
        fontweight="bold",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#0d1117", edgecolor="#ffd700", alpha=0.9),
    )

    # Top-Middle: Irregular r_hip & r_knee tracking
    ax_sig.set_title("Irregular Joint Tracking (yellow = gaps ≥100ms)", color=txt_col, fontsize=10, pad=7)
    ax_sig.set_xlabel("Time (s)", color=muted_col, fontsize=9)
    ax_sig.set_ylabel("Angle (std, offset)", color=muted_col, fontsize=9)
    ax_sig.set_ylim(-5.6, 2.5)
    (l_rh_t,) = ax_sig.plot([], [], color="#58a6ff", lw=1.0, alpha=0.55)
    sc_rh_t = ax_sig.scatter([], [], color="#58a6ff", s=14, zorder=5, label="r_hip")
    (l_rh_p,) = ax_sig.plot([], [], color="#ffa657", lw=1.4, ls="--", zorder=6, label="Pred")
    (l_rk_t,) = ax_sig.plot([], [], color="#3fb950", lw=1.0, alpha=0.55)
    sc_rk_t = ax_sig.scatter([], [], color="#3fb950", s=14, zorder=5, label="r_knee")
    (l_rk_p,) = ax_sig.plot([], [], color="#f78166", lw=1.4, ls="--", zorder=6)
    ax_sig.legend(loc="upper right", ncol=3, facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=7.5)
    sig_box = ax_sig.text(
        0.02,
        0.90,
        "",
        transform=ax_sig.transAxes,
        color=txt_col,
        fontsize=8.2,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117", edgecolor=grid_col, alpha=0.85),
    )
    gap_spans: list = []

    # Top-Right: All 3 Local Losses e1, e2, e3
    ax_loss.set_title("All 3 Local Predictive Coding Losses: e1, e2, e3", color=txt_col, fontsize=10, pad=7)
    ax_loss.set_xlabel("Online Training Time (s)", color=muted_col, fontsize=9)
    ax_loss.set_ylabel("Rolling MSE (log)", color=muted_col, fontsize=9)
    ax_loss.set_xlim(0.0, float(tr["t"][-1]))
    ax_loss.set_ylim(3e-3, 1.5)
    ax_loss.set_yscale("log")
    (ln_e1,) = ax_loss.plot([], [], color="#58a6ff", lw=1.5, label=f"e1 (L1→u, skill {summary['eval_e1_skill']:.0%})")
    (ln_e2,) = ax_loss.plot([], [], color="#3fb950", lw=1.5, label=f"e2 (L2→x1, H={args.horizons[1]})")
    (ln_e3,) = ax_loss.plot([], [], color="#d2a8ff", lw=1.5, label=f"e3 (L3→x2, H={args.horizons[2]})")
    (dt_e1,) = ax_loss.plot([], [], "o", color="#58a6ff", ms=5, zorder=6)
    (dt_e2,) = ax_loss.plot([], [], "o", color="#3fb950", ms=5, zorder=6)
    (dt_e3,) = ax_loss.plot([], [], "o", color="#d2a8ff", ms=5, zorder=6)
    ax_loss.legend(loc="lower left", facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=7.8)

    # Bottom Row: Layer 1, Layer 2, Layer 3 2D PCA side-by-side!
    layer_axes = [ax_l1, ax_l2, ax_l3]
    layer_titles = [
        f"Layer 1: x1 ({args.dims[0]}D, Fast) — Gait {summary['gait_probe_acc']['x1']:.0%}",
        f"Layer 2: x2 ({args.dims[1]}D, H={args.horizons[1]}) — Gait {summary['gait_probe_acc']['x2']:.0%}",
        f"Layer 3: x3 ({args.dims[2]}D, H={args.horizons[2]}, Top) — Gait {summary['gait_probe_acc']['x3']:.0%}",
    ]
    phase_artists = []
    for l_idx, (ax, title) in enumerate(zip(layer_axes, layer_titles)):
        pts_ref = ev_2d[l_idx][burn:]
        xm = float(np.percentile(np.abs(pts_ref[:, 0]), 99.5)) * 1.18
        ym = float(np.percentile(np.abs(pts_ref[:, 1]), 99.5)) * 1.18
        ax.set_title(title, color=txt_col, fontsize=9.8, pad=7)
        ax.set_xlabel("PC 1", color=muted_col, fontsize=8.8)
        ax.set_ylabel("PC 2", color=muted_col, fontsize=8.8)
        ax.set_xlim(-xm, xm)
        ax.set_ylim(-ym, ym)
        ax.axhline(0, color=grid_col, lw=0.7, alpha=0.5)
        ax.axvline(0, color=grid_col, lw=0.7, alpha=0.5)
        bg = ax.scatter([], [], s=4, alpha=0.14, linewidths=0)
        lc = LineCollection([], linewidths=2.2, zorder=4)
        ax.add_collection(lc)
        (dot,) = ax.plot([], [], "o", color="#ffffff", ms=7.2, mec="#0d1117", mew=1.1, zorder=6)
        vtxt = ax.text(
            0.02,
            0.90,
            "",
            transform=ax.transAxes,
            color="#f0e68c",
            fontsize=8.3,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117", edgecolor=grid_col, alpha=0.85),
        )
        phase_artists.append((bg, lc, dot, vtxt))

    sig_win = 110
    trail_len = 50

    def animate(frame_i: int):
        phase, idx, act_label = schedule[frame_i]
        act_text.set_text(act_label)

        if phase == "train":
            src = tr
            p2d_all = tr_2d
            tr_idx = idx
            start_idx = 0
            step_text.set_text(
                f"train t={src['t'][idx]:6.2f}s | dt={src['dt'][idx]*1000:5.1f}ms | step {idx:4d}/{n_tr}"
            )
            e1_disp = e1_r[idx]
        else:
            src = ev
            p2d_all = ev_2d
            tr_idx = n_tr - 1
            start_idx = burn
            step_text.set_text(
                f"eval  t={src['t'][idx]:6.2f}s | dt={src['dt'][idx]*1000:5.1f}ms | unseen (frozen)"
            )
            e1_disp = float(np.mean(ev["e1"][max(burn, idx - 25) : idx + 1]))

        r_now = int(src["regime"][idx])
        r_col = gait_colors[r_now % len(gait_colors)]
        regime_badge.set_text(gait_names[r_now % len(gait_names)])
        regime_badge.set_bbox(dict(boxstyle="round,pad=0.32", facecolor=r_col, edgecolor="none"))

        # 1. Walker stick figure
        sk_t = _walker_skeleton(src["u_next"][idx] * src["u_std"] + src["u_mean"])
        sk_p = _walker_skeleton(src["u_pred"][idx] * src["u_std"] + src["u_mean"])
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
            gap_alert.set_text(f"DROPOUT GAP: {dt_ms:4.0f} ms (ODE COASTING)")
            gap_alert.set_color("#ffd700")
            gap_alert.set_bbox(dict(boxstyle="round,pad=0.22", facecolor="#0d1117", edgecolor="#ffd700", alpha=0.95))
        else:
            gap_alert.set_text(f"packet interval: {dt_ms:4.1f} ms")
            gap_alert.set_color("#8b949e")
            gap_alert.set_bbox(dict(boxstyle="round,pad=0.22", facecolor="#0d1117", edgecolor=grid_col, alpha=0.85))

        # 2. Irregular telemetry window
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

        t_right = max(src["t"][idx] + 0.3, src["t"][w0] + 4.5)
        t_left = max(src["t"][start_idx], t_right - 5.2)
        ax_sig.set_xlim(t_left, t_right)
        for sp in gap_spans:
            sp.remove()
        gap_spans.clear()
        for k_i in range(w0, idx + 1):
            if src["dt"][k_i] >= 0.10:
                gap_spans.append(
                    ax_sig.axvspan(src["t"][k_i], src["t"][k_i] + src["dt"][k_i], color="#ffd700", alpha=0.18)
                )
        sig_box.set_text(f"e1={e1_disp:.4f} | dt={dt_ms:4.0f}ms")

        # 3. Online local losses e1, e2, e3
        stride_l = max(1, (tr_idx + 1) // 600)
        tl = tr["t"][: tr_idx + 1 : stride_l]
        ln_e1.set_data(tl, e1_r[: tr_idx + 1 : stride_l] + 1e-12)
        ln_e2.set_data(tl, e2_r[: tr_idx + 1 : stride_l] + 1e-12)
        ln_e3.set_data(tl, e3_r[: tr_idx + 1 : stride_l] + 1e-12)
        dt_e1.set_data([tr["t"][tr_idx]], [e1_r[tr_idx] + 1e-12])
        dt_e2.set_data([tr["t"][tr_idx]], [e2_r[tr_idx] + 1e-12])
        dt_e3.set_data([tr["t"][tr_idx]], [e3_r[tr_idx] + 1e-12])

        # 4, 5, 6. All three latent layers x1, x2, x3 side-by-side!
        h0 = max(start_idx, idx - 800)
        bg_cols = [gait_colors[int(r) % len(gait_colors)] for r in src["regime"][h0 : idx + 1 : 2]]
        t0 = max(start_idx, idx - trail_len)
        rgb = matplotlib.colors.to_rgb(r_col)

        for l_idx, (bg, lc, dot, vtxt) in enumerate(phase_artists):
            pts = p2d_all[l_idx]
            bg.set_offsets(pts[h0 : idx + 1 : 2])
            bg.set_color(bg_cols)
            tail = pts[t0 : idx + 1]
            if len(tail) >= 2:
                segs = np.stack([tail[:-1], tail[1:]], axis=1)
                rgba = np.zeros((len(segs), 4))
                rgba[:, :3] = rgb
                rgba[:, 3] = np.linspace(0.08, 0.96, len(segs))
                lc.set_segments(segs)
                lc.set_color(rgba)
            else:
                lc.set_segments([])
            dot.set_data([pts[idx, 0]], [pts[idx, 1]])
            rel_v = src[f"d{l_idx + 1}_norm"][idx] / (src[f"x{l_idx + 1}_norm"][idx] + 1e-6)
            vtxt.set_text(f"||dx{l_idx + 1}/dt|| / ||x{l_idx + 1}|| = {rel_v:5.2f}")

        return ()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(
        fps=args.fps,
        codec="libx264",
        bitrate=3500,
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    anim = animation.FuncAnimation(fig, animate, frames=len(schedule), interval=1000.0 / args.fps, blit=False)
    anim.save(str(out_path), writer=writer, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Running 3-layer PCN on Benchmark 3 irregular walker telemetry...")
    tr, ev, summary = collect_and_evaluate(args)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    if not args.no_video:
        vid_path = out_dir / "telemetry_3layer_evolution.mp4"
        print(f"Rendering 3-layer video to {vid_path} ...")
        render_video(tr, ev, summary, args, vid_path)
        print(f"Done! Saved video to {vid_path.resolve()}")


if __name__ == "__main__":
    main()
