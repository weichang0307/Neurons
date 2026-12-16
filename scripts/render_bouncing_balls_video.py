#!/usr/bin/env python3
"""Render a side-by-side MP4 video for Benchmark 4: Open-Loop vs Closed-Loop (x2 carrying x1)."""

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
from neurons.learners import LocalTBPTTConfig, LocalTBPTTLearner
from neurons.metrics import compute_bouncing_ball_metrics
from neurons.model import HierarchicalPCNet, NetworkConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render side-by-side Benchmark 4 Occluded Bouncing Balls video")
    p.add_argument("--num-steps", type=int, default=8000)
    p.add_argument("--eval-steps", type=int, default=2000)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--occ-half-width", type=float, default=0.45)
    p.add_argument("--leak1", type=float, default=4.0)
    p.add_argument("--leak2", type=float, default=0.2)
    p.add_argument("--alpha", type=float, default=2.0)
    p.add_argument("--l2-horizon", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--output", type=str, default="outputs/bb_fastL1_pcrelax_coast/bouncing_balls_comparison.mp4")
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


def _train_and_eval(args: argparse.Namespace, closed_loop: bool) -> tuple[dict[str, np.ndarray], dict]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    occ_x = (-args.occ_half_width, args.occ_half_width)

    tr_bench = OccludedBouncingBalls(num_steps=args.num_steps, dt=args.dt, occluder_x=occ_x, seed=args.seed)
    cfg = NetworkConfig(
        input_dim=2,
        x1_dim=24,
        x2_dim=12,
        f1_hidden_dim=64,
        f2_hidden_dim=64,
        integrator="rk4",
        leak1=args.leak1,
        leak2=args.leak2,
        layer2_causal=True,
        layer2_horizon=args.l2_horizon,
        top_down_mode="pc_relax" if closed_loop else "none",
        top_down_strength=args.alpha if closed_loop else 0.0,
        observe_then_evolve=True,
        layer2_coast_on_occlude=closed_loop,
    )
    model = HierarchicalPCNet(cfg)
    learner = LocalTBPTTLearner(model, LocalTBPTTConfig(truncation_k=5, lr1=3e-3, lr2=3e-3, grad_clip=1.0))
    learner.reset(1)
    for s in tr_bench:
        learner.step(
            s.u_t,
            s.u_next,
            s.dt,
            observed=s.observed,
            target_observed=s.next_observed,
            train_layer2=(s.observed if closed_loop else True),
        )
    learner.flush()

    ev_bench = OccludedBouncingBalls(num_steps=args.eval_steps, dt=args.dt, occluder_x=occ_x, seed=args.seed + 1000)
    ne = len(ev_bench)
    ev = {
        "t": np.empty(ne, dtype=np.float64),
        "u_t": np.empty((ne, 2), dtype=np.float32),
        "true_u_next": np.empty((ne, 2), dtype=np.float32),
        "u_pred": np.empty((ne, 2), dtype=np.float32),
        "hidden": np.empty((ne, 4), dtype=np.float32),
        "observed": np.empty(ne, dtype=bool),
        "next_observed": np.empty(ne, dtype=bool),
        "x1": np.empty((ne, 24), dtype=np.float32),
        "x2": np.empty((ne, 12), dtype=np.float32),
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
            ev["u_pred"][i] = out.u_pred[0].numpy()
            ev["hidden"][i] = s.hidden_state.numpy()
            ev["observed"][i] = s.observed
            ev["next_observed"][i] = s.next_observed
            ev["x1"][i] = st.x1[0].numpy()
            ev["x2"][i] = st.x2[0].numpy()

    metrics = compute_bouncing_ball_metrics(ev, occluder_x=occ_x)
    return ev, metrics


def render_video(ev_open: dict, m_open: dict, ev_closed: dict, m_closed: dict, args: argparse.Namespace) -> Path:
    occ_lo, occ_hi = -args.occ_half_width, args.occ_half_width
    burn = 150
    ne = len(ev_open["t"])
    fit_end = burn + int((ne - burn) * 0.5)

    # Fit linear decoders strictly on occluded frames in the first half of the frozen eval rollout
    occ_fit = (~ev_open["observed"][burn:fit_end])
    dec_x1_open = _fit_lin_decoder(ev_open["x1"][burn:fit_end][occ_fit], ev_open["hidden"][burn:fit_end][occ_fit])
    dec_x1_cl = _fit_lin_decoder(ev_closed["x1"][burn:fit_end][occ_fit], ev_closed["hidden"][burn:fit_end][occ_fit])
    dec_x2_cl = _fit_lin_decoder(ev_closed["x2"][burn:fit_end][occ_fit], ev_closed["hidden"][burn:fit_end][occ_fit])

    hid_x1_open = dec_x1_open(ev_open["x1"])
    hid_x1_cl = dec_x1_cl(ev_closed["x1"])
    hid_x2_cl = dec_x2_cl(ev_closed["x2"])

    # Play 540 unseen steps from fit_end at 1 step per frame (~18 seconds @ 30 FPS -> smooth 1.5x real-time!)
    # Actually 660 frames @ 30 FPS = 22 seconds (33 seconds of arena bounces = ~15 curtain crossings!)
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

    ax_open = fig.add_subplot(gs[0, 0])
    ax_cl = fig.add_subplot(gs[0, 1])
    ax_xtrace = fig.add_subplot(gs[0, 2])
    ax_vel = fig.add_subplot(gs[1, 0])
    ax_x2mem = fig.add_subplot(gs[1, 1])
    ax_bars = fig.add_subplot(gs[1, 2])

    for ax in (ax_open, ax_cl, ax_xtrace, ax_vel, ax_x2mem, ax_bars):
        ax.set_facecolor(bg_ax)
        ax.tick_params(colors=muted_col, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color(grid_col)
        ax.grid(True, color=grid_col, alpha=0.40, lw=0.7)

    # 2-row non-overlapping header
    fig.text(
        0.045,
        0.968,
        "Benchmark 4: Occluded Bouncing Ball — Does Slow Layer 2 Carry Fast Layer 1 Across Blind Spots?",
        color=txt_col,
        fontsize=13.5,
        fontweight="bold",
        va="top",
    )
    step_text = fig.text(
        0.96, 0.965, "", color=txt_col, fontsize=9.8, family="monospace", ha="right", va="top"
    )
    fig.text(
        0.045,
        0.922,
        f"Unseen Held-Out Rollout (Weights Frozen)  •  Fast L1 (leak={args.leak1:g}) vs. Slow L2 (leak={args.leak2:g}, pc_relax α={args.alpha:g})",
        color="#d2a8ff",
        fontsize=9.8,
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

    def _setup_arena(ax, title: str, pred_col: str, pred_lbl: str):
        ax.set_title(title, color=txt_col, fontsize=10, pad=7)
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_aspect("equal")
        ax.set_xlabel("x", color=muted_col, fontsize=8.5)
        ax.set_ylabel("y", color=muted_col, fontsize=8.5)
        # Arena walls
        ax.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], color="#6e7681", lw=1.8)
        # Opaque blind-spot curtain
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
        (true_trail,) = ax.plot([], [], color="#58a6ff", lw=1.6, alpha=0.75, zorder=4)
        (true_ball,) = ax.plot([], [], "o", color="#58a6ff", ms=10, mec="#ffffff", mew=1.0, zorder=6, label="True Ball")
        lc_pred = LineCollection([], linewidths=2.4, zorder=5)
        ax.add_collection(lc_pred)
        (pred_ball,) = ax.plot(
            [], [], "o", color=pred_col, ms=9, mec="#0d1117", mew=1.2, zorder=7, label=pred_lbl
        )
        ax.legend(loc="lower right", facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=7.8)
        return true_trail, true_ball, lc_pred, pred_ball

    tr_o, tb_o, lc_o, pb_o = _setup_arena(
        ax_open,
        f"Open-Loop Fast L1 Alone  (Re-emerge Skill: {m_open['reemergence_skill']:.0%})",
        "#f85149",
        "Open-Loop g1(x1)",
    )
    tr_c, tb_c, lc_c, pb_c = _setup_arena(
        ax_cl,
        f"Closed-Loop L1 + Slow L2  (Re-emerge Skill: {m_closed['reemergence_skill']:.0%})",
        "#3fb950",
        "Closed-Loop g1(x1)",
    )

    # Top-Right: Scrolling x(t) comparison across gray blind-spot bands
    ax_xtrace.set_title("Horizontal Position x(t) Through Blind Spots (gray = zero input)", color=txt_col, fontsize=10, pad=7)
    ax_xtrace.set_xlabel("Time (s)", color=muted_col, fontsize=9)
    ax_xtrace.set_ylabel("x position", color=muted_col, fontsize=9)
    ax_xtrace.set_ylim(-1.18, 1.18)
    ax_xtrace.axhline(0.0, color=grid_col, lw=0.8, ls=":")
    (lx_true,) = ax_xtrace.plot([], [], color="#e6edf3", lw=2.0, label="True x(t)")
    (lx_open,) = ax_xtrace.plot([], [], color="#f85149", lw=1.5, ls="--", label="Open-Loop (collapses)")
    (lx_cl,) = ax_xtrace.plot([], [], color="#3fb950", lw=1.7, label="Closed-Loop (L2 carries)")
    ax_xtrace.legend(loc="upper right", facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=7.8)
    trace_spans: list = []

    # Bottom-Left: Live Velocity Memory Compass (vx, vy)
    ax_vel.set_title("Live Velocity Memory Compass (vx, vy) During Blind Spots", color=txt_col, fontsize=10, pad=7)
    ax_vel.set_xlim(-1.45, 1.45)
    ax_vel.set_ylim(-1.45, 1.45)
    ax_vel.set_aspect("equal")
    ax_vel.set_xlabel("vx", color=muted_col, fontsize=8.5)
    ax_vel.set_ylabel("vy", color=muted_col, fontsize=8.5)
    theta_c = np.linspace(0, 2 * np.pi, 120)
    ax_vel.plot(np.cos(theta_c), np.sin(theta_c), color=grid_col, ls=":", lw=1.0)
    ax_vel.axhline(0, color=grid_col, lw=0.7)
    ax_vel.axvline(0, color=grid_col, lw=0.7)

    q_true = ax_vel.quiver([0], [0], [0], [0], color="#e6edf3", angles="xy", scale_units="xy", scale=1.0, width=0.018, label="True (vx, vy)", zorder=5)
    q_open = ax_vel.quiver([0], [0], [0], [0], color="#f85149", angles="xy", scale_units="xy", scale=1.0, width=0.015, label="Open-Loop x1", zorder=6)
    q_cl = ax_vel.quiver([0], [0], [0], [0], color="#3fb950", angles="xy", scale_units="xy", scale=1.0, width=0.015, label="Closed-Loop x1", zorder=7)
    q_x2 = ax_vel.quiver([0], [0], [0], [0], color="#d2a8ff", angles="xy", scale_units="xy", scale=1.0, width=0.012, label="Layer 2 (x2)", zorder=8)
    ax_vel.legend(loc="lower right", facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=7.5)

    # Bottom-Middle: Arena decoded PURELY from Layer 2 (x2)
    tr_m, tb_m, lc_m, pb_m = _setup_arena(
        ax_x2mem,
        f"Decoded Purely from Layer 2 (x2)  (Blind R²_x={m_closed['x2_occ_memory_r2']['x']:.2f}, R²_vx={m_closed['x2_occ_memory_r2']['vx']:.3f})",
        "#d2a8ff",
        "Linear Decode x2",
    )

    # Bottom-Right: Blind-Spot Memory R^2 Comparison Bar Chart
    ax_bars.set_title("Layer 1 Blind-Spot Memory R²: Open-Loop vs. Closed-Loop", color=txt_col, fontsize=10, pad=7)
    keys = ["x", "y", "vx", "vy"]
    x_pos = np.arange(len(keys))
    v_open = [m_open["x1_occ_memory_r2"][k] for k in keys]
    v_cl = [m_closed["x1_occ_memory_r2"][k] for k in keys]
    v_x2 = [m_closed["x2_occ_memory_r2"][k] for k in keys]
    b1 = ax_bars.bar(x_pos - 0.25, v_open, width=0.24, color="#f85149", label="Open-Loop x1 (forgets)")
    b2 = ax_bars.bar(x_pos, v_cl, width=0.24, color="#3fb950", label="Closed-Loop x1 (rescued)")
    b3 = ax_bars.bar(x_pos + 0.25, v_x2, width=0.24, color="#d2a8ff", label="Slow Layer 2 x2")
    for bars in (b1, b2, b3):
        for bar in bars:
            h_val = bar.get_height()
            ax_bars.text(
                bar.get_x() + bar.get_width() / 2.0,
                h_val + 0.02,
                f"{h_val:.2f}",
                ha="center",
                va="bottom",
                color=txt_col,
                fontsize=7.5,
            )
    ax_bars.set_xticks(x_pos)
    ax_bars.set_xticklabels(["Pos x", "Pos y", "Vel vx", "Vel vy"], color=txt_col)
    ax_bars.set_ylim(0.0, 1.15)
    ax_bars.set_ylabel("Held-Out R² (Occluded Frames Only)", color=muted_col, fontsize=9)
    ax_bars.legend(loc="upper right", facecolor="#0d1117", edgecolor=grid_col, labelcolor=txt_col, fontsize=7.5)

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
        t_now = ev_open["t"][idx]
        is_vis = bool(ev_open["next_observed"][idx])

        step_text.set_text(f"eval t = {t_now:6.2f} s  |  frame {fi + 1:3d}/{len(frames)}")
        if is_vis:
            vis_badge.set_text("VISIBLE (SENSORY INPUT ACTIVE)")
            vis_badge.set_bbox(dict(boxstyle="round,pad=0.32", facecolor="#58a6ff", edgecolor="none"))
        else:
            vis_badge.set_text("OCCLUDED BLIND SPOT (ZERO SENSORY INPUT)")
            vis_badge.set_bbox(dict(boxstyle="round,pad=0.32", facecolor="#ffd700", edgecolor="none"))

        t0 = max(start_f, idx - trail_len)
        true_pts = ev_open["true_u_next"][t0 : idx + 1]
        open_pts = ev_open["u_pred"][t0 : idx + 1]
        cl_pts = ev_closed["u_pred"][t0 : idx + 1]
        x2_pts = hid_x2_cl[t0 : idx + 1, :2]

        # Arenas A, B, and x2-only
        for tr_l, tb_d, lc, pb_d, p_pts, col in (
            (tr_o, tb_o, lc_o, pb_o, open_pts, "#f85149"),
            (tr_c, tb_c, lc_c, pb_c, cl_pts, "#3fb950"),
            (tr_m, tb_m, lc_m, pb_m, x2_pts, "#d2a8ff"),
        ):
            tr_l.set_data(true_pts[:, 0], true_pts[:, 1])
            tb_d.set_data([true_pts[-1, 0]], [true_pts[-1, 1]])
            tb_d.set_alpha(1.0 if is_vis else 0.45)
            _set_comet(lc, p_pts, col)
            pb_d.set_data([p_pts[-1, 0]], [p_pts[-1, 1]])

        # Scrolling x(t) trace
        w0 = max(start_f, idx - trace_win)
        tw = ev_open["t"][w0 : idx + 1]
        lx_true.set_data(tw, ev_open["true_u_next"][w0 : idx + 1, 0])
        lx_open.set_data(tw, ev_open["u_pred"][w0 : idx + 1, 0])
        lx_cl.set_data(tw, ev_closed["u_pred"][w0 : idx + 1, 0])
        t_r = max(t_now + 0.4, ev_open["t"][start_f] + args.dt * trace_win)
        t_l = max(ev_open["t"][start_f], t_r - args.dt * (trace_win + 10))
        ax_xtrace.set_xlim(t_l, t_r)
        for sp in trace_spans:
            sp.remove()
        trace_spans.clear()
        in_occ = False
        occ_s = 0.0
        for k_i in range(w0, idx + 1):
            occ_now = not bool(ev_open["next_observed"][k_i])
            if occ_now and not in_occ:
                in_occ = True
                occ_s = ev_open["t"][k_i]
            elif not occ_now and in_occ:
                in_occ = False
                trace_spans.append(ax_xtrace.axvspan(occ_s, ev_open["t"][k_i], color="#ffd700", alpha=0.16, lw=0))
        if in_occ:
            trace_spans.append(ax_xtrace.axvspan(occ_s, t_now + args.dt, color="#ffd700", alpha=0.16, lw=0))

        # Live velocity memory compass
        vt = ev_open["hidden"][idx, 2:4]
        vo = hid_x1_open[idx, 2:4]
        vc = hid_x1_cl[idx, 2:4]
        v2 = hid_x2_cl[idx, 2:4]
        q_true.set_UVC([vt[0]], [vt[1]])
        q_open.set_UVC([vo[0]], [vo[1]])
        q_cl.set_UVC([vc[0]], [vc[1]])
        q_x2.set_UVC([v2[0]], [v2[1]])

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
    print("Training & evaluating Open-Loop Fast Layer 1...")
    ev_open, m_open = _train_and_eval(args, closed_loop=False)
    print("Training & evaluating Closed-Loop Fast Layer 1 + Slow Layer 2...")
    ev_closed, m_closed = _train_and_eval(args, closed_loop=True)
    print(f"Rendering side-by-side video to {args.output} ...")
    out = render_video(ev_open, m_open, ev_closed, m_closed, args)
    print(f"Done! Saved video to {out.resolve()}")


if __name__ == "__main__":
    main()
