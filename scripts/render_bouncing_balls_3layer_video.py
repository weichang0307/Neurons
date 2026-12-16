#!/usr/bin/env python3
"""Render an MP4 video showing 3-Layer Open-Loop Factorization on Benchmark 4."""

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

from neurons.benchmarks import OccludedBouncingBalls
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from neurons.learners import DeepLocalTBPTTConfig, DeepLocalTBPTTLearner
from neurons.metrics import compute_bouncing_ball_metrics, linear_state_probe


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render 3-Layer Open-Loop Benchmark 4 factorization video")
    p.add_argument("--num-steps", type=int, default=8000)
    p.add_argument("--eval-steps", type=int, default=2000)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--occ-half-width", type=float, default=0.45)
    p.add_argument("--dims", type=int, nargs=3, default=[24, 12, 8])
    p.add_argument("--hiddens", type=int, nargs=3, default=[64, 64, 48])
    p.add_argument("--dt-scales", type=float, nargs=3, default=[1.0, 1.0, 0.5])
    p.add_argument("--leaks", type=float, nargs=3, default=[4.0, 0.5, 0.1])
    p.add_argument("--horizons", type=int, nargs=3, default=[1, 5, 15])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument(
        "--output",
        type=str,
        default="outputs/bb_3L_open_coast/bouncing_balls_3layer_factorization.mp4",
    )
    return p.parse_args()


def _fit_lin_decoder(x_tr: np.ndarray, y_tr: np.ndarray, reg: float = 1.0):
    mean = x_tr.mean(axis=0, keepdims=True)
    std = x_tr.std(axis=0, keepdims=True) + 1e-6
    xn = np.hstack([(x_tr - mean) / std, np.ones((len(x_tr), 1))])
    reg_mat = reg * np.eye(xn.shape[1])
    reg_mat[-1, -1] = 0.0
    w = np.linalg.solve(xn.T @ xn + reg_mat, xn.T @ y_tr.astype(np.float64))

    def apply(x_arr: np.ndarray) -> np.ndarray:
        fn = np.hstack([(x_arr - mean) / std, np.ones((len(x_arr), 1))])
        return fn @ w

    return apply


def collect_data(args: argparse.Namespace):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    occ_x = (-args.occ_half_width, args.occ_half_width)

    tr_bench = OccludedBouncingBalls(num_steps=args.num_steps, dt=args.dt, occluder_x=occ_x, seed=args.seed)
    cfg = DeepNetworkConfig(
        input_dim=2,
        layer_dims=tuple(args.dims),
        hidden_dims=tuple(args.hiddens),
        dt_scales=tuple(args.dt_scales),
        leaks=tuple(args.leaks),
        horizons=tuple(args.horizons),
        max_sub_dt=None,
        top_down_mode="none",
        top_down_strengths=(0.0, 0.0),
        observe_then_evolve=True,
        upper_coast_on_occlude=True,
    )
    model = DeepHierarchicalPCNet(cfg)
    learner = DeepLocalTBPTTLearner(model, DeepLocalTBPTTConfig(truncation_k=5, lrs=(3e-3, 3e-3, 3e-3), grad_clip=1.0))
    learner.reset(1)
    for s in tr_bench:
        learner.step(
            s.u_t,
            s.u_next,
            s.dt,
            observed=s.observed,
            target_observed=s.next_observed,
            train_upper=s.observed,
        )
    learner.flush()

    ev_bench = OccludedBouncingBalls(num_steps=args.eval_steps, dt=args.dt, occluder_x=occ_x, seed=args.seed + 1000)
    ne = len(ev_bench)
    d1, d2, d3 = args.dims
    ev = {
        "t": np.empty(ne, dtype=np.float64),
        "u_t": np.empty((ne, 2), dtype=np.float32),
        "true_u_next": np.empty((ne, 2), dtype=np.float32),
        "u_pred": np.empty((ne, 2), dtype=np.float32),
        "hidden": np.empty((ne, 4), dtype=np.float32),
        "observed": np.empty(ne, dtype=bool),
        "next_observed": np.empty(ne, dtype=bool),
        "x1": np.empty((ne, d1), dtype=np.float32),
        "x2": np.empty((ne, d2), dtype=np.float32),
        "x3": np.empty((ne, d3), dtype=np.float32),
        "v1": np.empty(ne, dtype=np.float64),
        "v2": np.empty(ne, dtype=np.float64),
        "v3": np.empty(ne, dtype=np.float64),
    }
    st = model.init_state(1)
    with torch.no_grad():
        for s in ev_bench:
            i = s.step
            st, out = model.step(st, s.u_t.unsqueeze(0), s.dt, observed=s.observed)
            ev["t"][i] = s.t
            ev["u_t"][i] = s.u_t.numpy()
            assert s.true_u_next is not None and s.hidden_state is not None
            ev["true_u_next"][i] = s.true_u_next.numpy()
            ev["u_pred"][i] = out.preds[0][0].numpy()
            ev["hidden"][i] = s.hidden_state.numpy()
            ev["observed"][i] = s.observed
            ev["next_observed"][i] = s.next_observed
            ev["x1"][i] = st.states[0][0].numpy()
            ev["x2"][i] = st.states[1][0].numpy()
            ev["x3"][i] = st.states[2][0].numpy()
            ev["v1"][i] = float(out.derivatives[0].norm() / (st.states[0].norm() + 1e-6))
            ev["v2"][i] = float(out.derivatives[1].norm() / (st.states[1].norm() + 1e-6))
            ev["v3"][i] = float(out.derivatives[2].norm() / (st.states[2].norm() + 1e-6))

    metrics = compute_bouncing_ball_metrics(ev, occluder_x=occ_x)
    b = 150
    occ_m = ~ev["observed"][b:]
    r2_x3, _, _ = linear_state_probe(ev["x3"][b:][occ_m], ev["hidden"][b:][occ_m], split_frac=0.6, reg=1.0)
    all3_occ = np.hstack([ev["x1"][b:][occ_m], ev["x2"][b:][occ_m], ev["x3"][b:][occ_m]])
    r2_all3, _, _ = linear_state_probe(all3_occ, ev["hidden"][b:][occ_m], split_frac=0.6, reg=1.0)
    metrics["x3_occ_memory_r2"] = {k: float(r2_x3[idx]) for idx, k in enumerate(["x", "y", "vx", "vy"])}
    metrics["all3_occ_memory_r2"] = {k: float(r2_all3[idx]) for idx, k in enumerate(["x", "y", "vx", "vy"])}
    return ev, metrics


def render_video(ev: dict, m: dict, args: argparse.Namespace) -> Path:
    occ_lo, occ_hi = -args.occ_half_width, args.occ_half_width
    burn = 150
    ne = len(ev["t"])
    fit_end = burn + int((ne - burn) * 0.5)

    occ_fit = ~ev["observed"][burn:fit_end]
    all3_full = np.hstack([ev["x1"], ev["x2"], ev["x3"]])
    dec_x1 = _fit_lin_decoder(ev["x1"][burn:fit_end][occ_fit], ev["hidden"][burn:fit_end][occ_fit])
    dec_x2 = _fit_lin_decoder(ev["x2"][burn:fit_end][occ_fit], ev["hidden"][burn:fit_end][occ_fit])
    dec_x3 = _fit_lin_decoder(ev["x3"][burn:fit_end][occ_fit], ev["hidden"][burn:fit_end][occ_fit])
    dec_all3 = _fit_lin_decoder(all3_full[burn:fit_end][occ_fit], ev["hidden"][burn:fit_end][occ_fit])

    h1 = dec_x1(ev["x1"])
    h2 = dec_x2(ev["x2"])
    h3 = dec_x3(ev["x3"])
    h_all3 = dec_all3(all3_full)

    start_f = fit_end
    end_f = min(ne, fit_end + 660)
    frames = list(range(start_f, end_f))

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
        height_ratios=[1.08, 1.0],
        width_ratios=[1.0, 1.0, 1.08],
        left=0.045,
        right=0.96,
        top=0.845,
        bottom=0.07,
        wspace=0.22,
        hspace=0.32,
    )

    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a2 = fig.add_subplot(gs[0, 1])
    ax_a3 = fig.add_subplot(gs[0, 2])
    ax_all = fig.add_subplot(gs[1, 0])
    gs_tr = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], hspace=0.35)
    ax_x = fig.add_subplot(gs_tr[0, 0])
    ax_vx = fig.add_subplot(gs_tr[1, 0])
    ax_bars = fig.add_subplot(gs[1, 2])

    for ax in (ax_a1, ax_a2, ax_a3, ax_all, ax_x, ax_vx, ax_bars):
        ax.set_facecolor(bg_ax)
        ax.tick_params(colors=muted_col, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color(grid_col)
        ax.grid(True, color=grid_col, alpha=0.40, lw=0.7)

    # 2-row non-overlapping header
    fig.text(
        0.045,
        0.968,
        "Benchmark 4 (3-Layer Open-Loop):  Spontaneous Sensory → Trajectory → Momentum Factorization",
        color=txt_col,
        fontsize=13.4,
        fontweight="bold",
        va="top",
    )
    step_text = fig.text(
        0.96, 0.965, "", color=txt_col, fontsize=9.8, family="monospace", ha="right", va="top"
    )
    fig.text(
        0.045,
        0.922,
        f"Unseen Held-Out Rollout  •  No Top-Down Feedback  •  Dims {args.dims}, Horizons {args.horizons}, Leaks {args.leaks}",
        color="#d2a8ff",
        fontsize=9.6,
        fontweight="bold",
        va="top",
    )
    vis_badge = fig.text(
        0.96,
        0.924,
        "",
        color="#0d1117",
        fontsize=9.8,
        fontweight="bold",
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#58a6ff", edgecolor="none"),
    )

    def _setup_arena(ax, title: str, col: str, lbl: str):
        ax.set_title(title, color=txt_col, fontsize=9.8, pad=7)
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_aspect("equal")
        ax.set_xlabel("x", color=muted_col, fontsize=8.5)
        ax.set_ylabel("y", color=muted_col, fontsize=8.5)
        ax.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], color="#6e7681", lw=1.8)
        ax.axvspan(occ_lo, occ_hi, color="#30363d", alpha=0.82, zorder=2)
        ax.axvline(occ_lo, color="#ffd700", ls="--", lw=1.1, alpha=0.8, zorder=3)
        ax.axvline(occ_hi, color="#ffd700", ls="--", lw=1.1, alpha=0.8, zorder=3)
        ax.text(
            0.0,
            0.93,
            "BLIND SPOT\n(NO INPUT)",
            color="#ffd700",
            fontsize=8,
            fontweight="bold",
            ha="center",
            va="top",
            zorder=4,
        )
        (tr_t,) = ax.plot([], [], color="#58a6ff", lw=1.6, alpha=0.75, zorder=4)
        (bd_t,) = ax.plot([], [], "o", color="#58a6ff", ms=10, mec="#ffffff", mew=1.0, zorder=6, label="True Ball")
        lc = LineCollection([], linewidths=2.4, zorder=5)
        ax.add_collection(lc)
        (bd_p,) = ax.plot([], [], "o", color=col, ms=9, mec="#0d1117", mew=1.2, zorder=7, label=lbl)
        ax.legend(loc="lower right", facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=7.8)
        return tr_t, bd_t, lc, bd_p

    v1_m = float(np.mean(ev["v1"][burn:]))
    v2_m = float(np.mean(ev["v2"][burn:]))
    v3_m = float(np.mean(ev["v3"][burn:]))

    tr1, bd1, lc1, pb1 = _setup_arena(
        ax_a1,
        f"Layer 1 Only (x1, vel={v1_m:.1f}) — Blind R²: x={m['x1_occ_memory_r2']['x']:.2f}",
        "#f85149",
        "Pred g1(x1)",
    )
    tr2, bd2, lc2, pb2 = _setup_arena(
        ax_a2,
        f"Layer 2 Only (x2, vel={v2_m:.2f}) — Blind R²: x={m['x2_occ_memory_r2']['x']:.3f}, y={m['x2_occ_memory_r2']['y']:.2f}",
        "#3fb950",
        "Decoded x2 only",
    )
    tr3, bd3, lc3, pb3 = _setup_arena(
        ax_a3,
        f"Layer 3 Only (x3, vel={v3_m:.2f}) — R²: x={m['x3_occ_memory_r2']['x']:.2f}, y={m['x3_occ_memory_r2']['y']:.2f}, vx={m['x3_occ_memory_r2']['vx']:.2f}",
        "#d2a8ff",
        "Decoded x3 only",
    )
    q_l3 = ax_a3.quiver(
        [0.0],
        [0.0],
        [0.0],
        [0.0],
        color="#d2a8ff",
        angles="xy",
        scale_units="xy",
        scale=2.5,
        width=0.015,
        headwidth=4.0,
        zorder=9,
    )
    tr_all, bd_all, lc_all, pb_all = _setup_arena(
        ax_all,
        f"Combined [x1,x2,x3] — Blind R²: x={m['all3_occ_memory_r2']['x']:.3f}, y={m['all3_occ_memory_r2']['y']:.2f}",
        "#ffd700",
        "Decoded [x1,x2,x3]",
    )
    q_all3 = ax_all.quiver(
        [0.0],
        [0.0],
        [0.0],
        [0.0],
        color="#ffd700",
        angles="xy",
        scale_units="xy",
        scale=2.5,
        width=0.014,
        headwidth=4.0,
        zorder=8,
    )

    # Bottom-Middle (stacked): Position x(t) and Velocity vx(t)
    ax_x.set_title("Blind-Spot Position x(t)", color=txt_col, fontsize=9.2, pad=4)
    ax_x.set_ylabel("x", color=muted_col, fontsize=8.5)
    ax_x.set_ylim(-1.18, 1.18)
    (lx_t,) = ax_x.plot([], [], color="#e6edf3", lw=1.8, label="True")
    (lx_1,) = ax_x.plot([], [], color="#f85149", lw=1.0, ls="--", label="L1")
    (lx_2,) = ax_x.plot([], [], color="#3fb950", lw=1.3, label="L2")
    (lx_3,) = ax_x.plot([], [], color="#d2a8ff", lw=1.1, ls=":", label="L3")
    (lx_all,) = ax_x.plot([], [], color="#ffd700", lw=1.5, label="All 3")
    ax_x.legend(loc="upper right", ncol=5, facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=6.2)
    spans_x: list = []

    ax_vx.set_title("Blind-Spot Velocity vx(t) — L3 Holds Square Wave", color=txt_col, fontsize=9.2, pad=4)
    ax_vx.set_xlabel("Time (s)", color=muted_col, fontsize=8.5)
    ax_vx.set_ylabel("vx", color=muted_col, fontsize=8.5)
    ax_vx.set_ylim(-1.45, 1.45)
    (lv_t,) = ax_vx.plot([], [], color="#e6edf3", lw=1.8)
    (lv_1,) = ax_vx.plot([], [], color="#f85149", lw=1.0, ls="--")
    (lv_2,) = ax_vx.plot([], [], color="#3fb950", lw=1.2)
    (lv_3,) = ax_vx.plot([], [], color="#d2a8ff", lw=1.5)
    (lv_all,) = ax_vx.plot([], [], color="#ffd700", lw=1.5)
    spans_vx: list = []

    # Bottom-Right: 4-Bar Factorization Scorecard (L1, L2, L3, All 3)
    ax_bars.set_title("Blind-Spot R² Scorecard:  L1 / L2 / L3 / All 3 Combined", color=txt_col, fontsize=9.8, pad=7)
    keys = ["x", "y", "vx", "vy"]
    xp = np.arange(len(keys))
    r1 = [m["x1_occ_memory_r2"][k] for k in keys]
    r2 = [m["x2_occ_memory_r2"][k] for k in keys]
    r3 = [m["x3_occ_memory_r2"][k] for k in keys]
    ra = [m["all3_occ_memory_r2"][k] for k in keys]
    w_bar = 0.19
    b1 = ax_bars.bar(xp - 1.5 * w_bar, r1, width=w_bar, color="#f85149", label="L1 x1")
    b2 = ax_bars.bar(xp - 0.5 * w_bar, r2, width=w_bar, color="#3fb950", label="L2 x2")
    b3 = ax_bars.bar(xp + 0.5 * w_bar, r3, width=w_bar, color="#d2a8ff", label="L3 x3")
    b4 = ax_bars.bar(xp + 1.5 * w_bar, ra, width=w_bar, color="#ffd700", label="All 3 [x1,x2,x3]")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            hv = bar.get_height()
            ax_bars.text(
                bar.get_x() + bar.get_width() / 2.0,
                hv + 0.018,
                f"{hv:.2f}",
                ha="center",
                va="bottom",
                color=txt_col,
                fontsize=6.5,
            )
    ax_bars.set_xticks(xp)
    ax_bars.set_xticklabels(["Pos x", "Pos y", "Vel vx", "Vel vy"], color=txt_col)
    ax_bars.set_ylim(0.0, 1.22)
    ax_bars.set_ylabel("Held-Out Linear R² (Occluded Only)", color=muted_col, fontsize=8.8)
    ax_bars.legend(loc="upper left", ncol=2, facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=7.0)

    trail_len = 28
    trace_win = 150

    def _set_comet(lc: LineCollection, pts: np.ndarray, hex_col: str) -> None:
        if len(pts) >= 2:
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            rgb = matplotlib.colors.to_rgb(hex_col)
            rgba = np.zeros((len(segs), 4))
            rgba[:, :3] = rgb
            rgba[:, 3] = np.linspace(0.08, 0.95, len(segs))
            lc.set_segments(segs)
            lc.set_color(rgba)
        else:
            lc.set_segments([])

    def animate(fi: int):
        idx = frames[fi]
        t_now = ev["t"][idx]
        is_vis = bool(ev["next_observed"][idx])

        step_text.set_text(f"eval t = {t_now:6.2f} s  |  frame {fi + 1:3d}/{len(frames)}")
        if is_vis:
            vis_badge.set_text("VISIBLE (SENSORY INPUT ACTIVE)")
            vis_badge.set_bbox(dict(boxstyle="round,pad=0.32", facecolor="#58a6ff", edgecolor="none"))
        else:
            vis_badge.set_text("OCCLUDED BLIND SPOT (ZERO INPUT)")
            vis_badge.set_bbox(dict(boxstyle="round,pad=0.32", facecolor="#ffd700", edgecolor="none"))

        t0 = max(start_f, idx - trail_len)
        true_pts = ev["true_u_next"][t0 : idx + 1]
        l1_pts = ev["u_pred"][t0 : idx + 1]
        l2_pts = h2[t0 : idx + 1, :2]
        l3_pts = h3[t0 : idx + 1, :2]
        a3_pts = h_all3[t0 : idx + 1, :2]

        for tr_l, bd_t, lc, bd_p, pts, col in (
            (tr1, bd1, lc1, pb1, l1_pts, "#f85149"),
            (tr2, bd2, lc2, pb2, l2_pts, "#3fb950"),
            (tr3, bd3, lc3, pb3, l3_pts, "#d2a8ff"),
            (tr_all, bd_all, lc_all, pb_all, a3_pts, "#ffd700"),
        ):
            tr_l.set_data(true_pts[:, 0], true_pts[:, 1])
            bd_t.set_data([true_pts[-1, 0]], [true_pts[-1, 1]])
            bd_t.set_alpha(1.0 if is_vis else 0.45)
            _set_comet(lc, pts, col)
            bd_p.set_data([pts[-1, 0]], [pts[-1, 1]])

        # Live velocity arrows on Layer 3 Only (violet) and Combined [x1,x2,x3] (gold)
        q_l3.set_offsets(np.array([[float(l3_pts[-1, 0]), float(l3_pts[-1, 1])]]))
        q_l3.set_UVC([h3[idx, 2]], [h3[idx, 3]])
        q_all3.set_offsets(np.array([[float(a3_pts[-1, 0]), float(a3_pts[-1, 1])]]))
        q_all3.set_UVC([h_all3[idx, 2]], [h_all3[idx, 3]])

        # Scrolling x(t) and vx(t) traces
        w0 = max(start_f, idx - trace_win)
        tw = ev["t"][w0 : idx + 1]
        t_r = max(t_now + 0.4, ev["t"][start_f] + args.dt * trace_win)
        t_l = max(ev["t"][start_f], t_r - args.dt * (trace_win + 10))

        lx_t.set_data(tw, ev["hidden"][w0 : idx + 1, 0])
        lx_1.set_data(tw, h1[w0 : idx + 1, 0])
        lx_2.set_data(tw, h2[w0 : idx + 1, 0])
        lx_3.set_data(tw, h3[w0 : idx + 1, 0])
        lx_all.set_data(tw, h_all3[w0 : idx + 1, 0])
        ax_x.set_xlim(t_l, t_r)

        lv_t.set_data(tw, ev["hidden"][w0 : idx + 1, 2])
        lv_1.set_data(tw, h1[w0 : idx + 1, 2])
        lv_2.set_data(tw, h2[w0 : idx + 1, 2])
        lv_3.set_data(tw, h3[w0 : idx + 1, 2])
        lv_all.set_data(tw, h_all3[w0 : idx + 1, 2])
        ax_vx.set_xlim(t_l, t_r)

        for sp_list in (spans_x, spans_vx):
            for sp in sp_list:
                sp.remove()
            sp_list.clear()

        in_occ = False
        occ_s = 0.0
        for k_i in range(w0, idx + 1):
            occ_now = not bool(ev["next_observed"][k_i])
            if occ_now and not in_occ:
                in_occ = True
                occ_s = ev["t"][k_i]
            elif not occ_now and in_occ:
                in_occ = False
                spans_x.append(ax_x.axvspan(occ_s, ev["t"][k_i], color="#ffd700", alpha=0.16, lw=0))
                spans_vx.append(ax_vx.axvspan(occ_s, ev["t"][k_i], color="#ffd700", alpha=0.16, lw=0))
        if in_occ:
            spans_x.append(ax_x.axvspan(occ_s, t_now + args.dt, color="#ffd700", alpha=0.16, lw=0))
            spans_vx.append(ax_vx.axvspan(occ_s, t_now + args.dt, color="#ffd700", alpha=0.16, lw=0))

        return ()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(
        fps=args.fps,
        codec="libx264",
        bitrate=3500,
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    anim = animation.FuncAnimation(fig, animate, frames=len(frames), interval=1000.0 / args.fps, blit=False)
    anim.save(str(out_path), writer=writer, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    args = parse_args()
    print("Training & evaluating 3-Layer Open-Loop PCN on Benchmark 4...")
    ev, metrics = collect_data(args)
    print(f"Rendering 3-Layer Factorization video to {args.output} ...")
    out = render_video(ev, metrics, args)
    print(f"Done! Saved video to {out.resolve()}")


if __name__ == "__main__":
    main()
