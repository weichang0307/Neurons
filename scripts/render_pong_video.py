#!/usr/bin/env python3
"""Render a 1080p arcade match video of 3-Layer PCN (BPTT) playing Occluded 1v1 Pong."""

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
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurons.benchmarks.pong import OccludedPongEnv, compute_pong_metrics
from neurons.control import LinearActionX3, PongPCNAgent, PongPCNConfig
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render 1080p Occluded Pong match video")
    p.add_argument("--clear-steps", type=int, default=24000)
    p.add_argument("--occ-steps", type=int, default=0)
    p.add_argument("--eval-steps", type=int, default=1000)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--occ-half-width", type=float, default=0.45)
    p.add_argument("--paddle-half-h", type=float, default=0.18)
    p.add_argument("--max-speed", type=float, default=1.6)
    p.add_argument("--spar-speed", type=float, default=1.45)
    p.add_argument("--opp-mode", type=str, default="reactive", choices=["reactive", "full_vision", "coast"])
    p.add_argument("--opp-speed", type=float, default=1.6)
    p.add_argument("--motor-k", type=int, default=8)
    p.add_argument("--motor-layer", type=int, default=-1)
    p.add_argument("--practice-wall", action="store_true")
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--lr-decay", action="store_true")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=str, default="outputs/pong_zeroshot_24k/pong_pcn_vs_reactive.mp4")
    return p.parse_args()


def _train_and_play(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    occ_x = (-args.occ_half_width, args.occ_half_width)

    pcn = DeepHierarchicalPCNet(
        DeepNetworkConfig(
            input_dim=3,
            layer_dims=(24, 24, 24),
            hidden_dims=(64, 64, 64),
            dt_scales=(1.0, 1.0, 1.0),
            leaks=(0.0, 0.0, 0.0),
            horizons=(1, 1, 1),
            max_sub_dt=None,
            top_down_mode="pred",
            top_down_strengths=(1.0, 1.0),
            observe_then_evolve=True,
            upper_coast_on_occlude=False,
        )
    )
    motor = LinearActionX3(x3_dim=24, action_dim=1)
    agent = PongPCNAgent(
        pcn,
        motor,
        PongPCNConfig(
            motor_truncation_k=args.motor_k,
            pcn_lrs=(args.lr, args.lr, args.lr),
            lr_motor=args.lr,
            max_speed=args.max_speed,
            y_limit=1.0 - args.paddle_half_h,
            motor_layer=args.motor_layer,
        ),
    )

    n_clear = int(args.clear_steps)
    n_occ = int(args.occ_steps)
    n_tot = n_clear + n_occ
    decay_start = n_clear if n_occ > 0 else (n_clear // 3)
    decay_span = max(1, n_tot - decay_start - 1)
    g_idx = 0

    def _set_lr(gs: int) -> None:
        if args.lr_decay and gs >= decay_start:
            frac = min(1.0, (gs - decay_start) / float(decay_span))
            scale = 0.1 + 0.9 * 0.5 * (1.0 + float(np.cos(np.pi * frac)))
        else:
            scale = 1.0
        for pg in agent.motor_opt.param_groups:
            pg["lr"] = args.lr * scale
        for opt in agent.pcn_opts:
            for pg in opt.param_groups:
                pg["lr"] = args.lr * scale

    def _run_stage(steps: int, stage_occ: tuple[float, float], stage_seed: int, practice_wall: bool = False) -> None:
        nonlocal g_idx
        env = OccludedPongEnv(
            num_steps=steps,
            dt=args.dt,
            occluder_x=stage_occ,
            paddle_half_h=args.paddle_half_h,
            max_paddle_speed=args.max_speed,
            opp_mode="full_vision",
            opp_speed=args.spar_speed,
            practice_wall=practice_wall,
            seed=stage_seed,
        )
        sample = env.reset()
        agent.reset(init_y=float(sample.pcn_y.item()))
        while sample is not None:
            _set_lr(g_idx)
            act = agent.act(sample, train=True)
            sample, info = env.step(act)
            agent.observe(info, train=True)
            g_idx += 1
        agent.flush()

    if n_clear > 0:
        _run_stage(n_clear, (10.0, 10.0), args.seed + 100, practice_wall=args.practice_wall)
    if n_occ > 0:
        _run_stage(n_occ, occ_x, args.seed + 200, practice_wall=False)

    eval_seed = args.seed + 1000
    ev_env = OccludedPongEnv(
        num_steps=args.eval_steps,
        dt=args.dt,
        occluder_x=occ_x,
        paddle_half_h=args.paddle_half_h,
        max_paddle_speed=args.max_speed,
        opp_mode=args.opp_mode,
        opp_speed=args.opp_speed,
        seed=eval_seed,
    )
    sample = ev_env.reset()
    agent.reset(init_y=float(sample.pcn_y.item()))

    n = args.eval_steps
    d = {
        "t": np.empty(n, dtype=np.float64),
        "ball_next": np.empty((n, 2), dtype=np.float32),
        "ball_pred": np.empty((n, 2), dtype=np.float32),
        "pcn_y": np.empty(n, dtype=np.float32),
        "opp_y": np.empty(n, dtype=np.float32),
        "action": np.empty(n, dtype=np.float32),
        "next_observed": np.empty(n, dtype=bool),
        "pcn_hit": np.empty(n, dtype=bool),
        "opp_hit": np.empty(n, dtype=bool),
        "scored_pcn": np.empty(n, dtype=bool),
        "scored_opp": np.empty(n, dtype=bool),
        "pcn_score": np.empty(n, dtype=np.int32),
        "opp_score": np.empty(n, dtype=np.int32),
        "rally_len": np.empty(n, dtype=np.int32),
    }

    while sample is not None:
        i = sample.step
        act = agent.act(sample, train=False)
        sample, info = ev_env.step(act)
        rec = agent.observe(info, train=False)

        d["t"][i] = info.t
        d["ball_next"][i] = info.ball_next_true[0].numpy()
        d["ball_pred"][i] = rec.ball_pred[0].numpy()
        d["pcn_y"][i] = float(info.pcn_y_next.item())
        d["opp_y"][i] = float(info.opp_y_next.item())
        d["action"][i] = float(info.action.item())
        d["next_observed"][i] = info.next_observed
        d["pcn_hit"][i] = info.pcn_hit
        d["opp_hit"][i] = info.opp_hit
        d["scored_pcn"][i] = info.scored_by == "pcn"
        d["scored_opp"][i] = info.scored_by == "opp"
        d["pcn_score"][i] = info.pcn_score
        d["opp_score"][i] = info.opp_score
        d["rally_len"][i] = info.rally_len

    metrics = compute_pong_metrics(d)
    return {"data": d, "metrics": metrics, "occ_x": occ_x}


def render_video(args: argparse.Namespace) -> Path:
    bundle = _train_and_play(args)
    d = bundle["data"]
    m = bundle["metrics"]
    occ_lo, occ_hi = bundle["occ_x"]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = 1920, 1080
    dpi = 120
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#0b0e15")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.0, 1.0], wspace=0.18, hspace=0.28)
    fig.subplots_adjust(left=0.04, right=0.97, top=0.79, bottom=0.07)

    ax_court = fig.add_subplot(gs[:, 0])
    ax_y = fig.add_subplot(gs[0, 1])
    ax_act = fig.add_subplot(gs[1, 1])

    for ax in (ax_court, ax_y, ax_act):
        ax.set_facecolor("#121722")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#2e3748")

    opp_label = {
        "reactive": "REACTIVE AI (BLIND)",
        "full_vision": "FULL-VISION AI (NO BLIND SPOT)",
        "coast": "LINEAR COAST AI",
    }[args.opp_mode]

    # Setup Pong arcade court
    ax_court.set_xlim(-1.08, 1.08)
    ax_court.set_ylim(-1.08, 1.08)
    ax_court.set_aspect("equal")
    ax_court.add_patch(Rectangle((-1.0, -1.0), 2.0, 2.0, fill=False, ec="#64748b", lw=2.2, zorder=2))
    ax_court.plot([0.0, 0.0], [-1.0, 1.0], color="#334155", ls="--", lw=1.4, zorder=1)
    ax_court.add_patch(
        Rectangle(
            (occ_lo, -1.0),
            occ_hi - occ_lo,
            2.0,
            fc="#222a3a",
            ec="#60a5fa",
            alpha=0.82,
            lw=1.3,
            ls="--",
            zorder=3,
        )
    )
    ax_court.text(
        0.0,
        0.92,
        "OPAQUE MID-COURT CURTAIN",
        color="#93c5fd",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        zorder=4,
    )
    ax_court.text(-0.98, 1.02, opp_label, color="#38bdf8", ha="left", va="bottom", fontsize=9.0, fontweight="bold")
    ax_court.text(0.98, 1.02, "3-LAYER PCN (25 params)", color="#fb7185", ha="right", va="bottom", fontsize=9.0, fontweight="bold")
    ax_court.set_xlabel("Court x", color="#94a3b8", fontsize=9)
    ax_court.set_ylabel("Court y", color="#94a3b8", fontsize=9)
    ax_court.set_title(
        f"Match Summary — PCN Return Rate: {m['pcn_return_rate']:.1%} vs. Opponent: {m['opp_return_rate']:.1%} | Max Rally: {m['max_rally_len']}",
        color="#e2e8f0",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )

    paddle_w = 0.045
    paddle_h = 2.0 * args.paddle_half_h
    opp_pad = FancyBboxPatch(
        (-0.92 - paddle_w, -args.paddle_half_h),
        paddle_w,
        paddle_h,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        fc="#38bdf8",
        ec="#e0f2fe",
        lw=1.3,
        zorder=7,
    )
    pcn_pad = FancyBboxPatch(
        (0.92, -args.paddle_half_h),
        paddle_w,
        paddle_h,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        fc="#fb7185",
        ec="#ffe4e6",
        lw=1.3,
        zorder=7,
    )
    ax_court.add_patch(opp_pad)
    ax_court.add_patch(pcn_pad)

    ball_trail, = ax_court.plot([], [], color="#fde047", lw=2.2, alpha=0.55, zorder=5)
    pred_dot, = ax_court.plot([], [], marker="+", ms=12, mew=2.4, color="#fb923c", ls="none", label="L1 Ball Belief g1(x1)", zorder=8)
    ball_circle = Circle((0.0, 0.0), 0.038, fc="#fde047", ec="#ffffff", lw=1.3, zorder=9)
    ax_court.add_patch(ball_circle)
    ax_court.plot([], [], marker="o", ms=8, color="#fde047", mec="#ffffff", ls="none", label="True Ball")
    ax_court.legend(loc="lower center", ncol=2, facecolor="#1a2130", edgecolor="#3b475e", labelcolor="#e2e8f0", fontsize=8.8)

    # Right top: vertical tracking alignment
    ax_y.set_title("Vertical Intercept: Ball y vs. PCN Paddle y & L1 Belief", color="#f1f5f9", fontsize=10.5, fontweight="bold")
    ax_y.set_ylabel("y position", color="#94a3b8", fontsize=9)
    ax_y.set_ylim(-1.08, 1.08)
    y_ball_line, = ax_y.plot([], [], color="#fde047", lw=1.8, label="True Ball y")
    y_pred_line, = ax_y.plot([], [], color="#fb923c", lw=1.4, ls=":", label="L1 Belief g1(x1)_y")
    y_pcn_line, = ax_y.plot([], [], color="#fb7185", lw=2.1, label="PCN Paddle y")
    y_opp_line, = ax_y.plot([], [], color="#38bdf8", lw=1.3, ls="--", alpha=0.75, label="Opponent y")
    ax_y.legend(loc="upper right", ncol=2, facecolor="#1a2130", edgecolor="#3b475e", labelcolor="#e2e8f0", fontsize=7.8)

    # Right bottom: paddle action velocity
    ax_act.set_title("25-Param Linear(x3) Paddle Velocity Action (vy)", color="#f1f5f9", fontsize=10.5, fontweight="bold")
    ax_act.set_xlabel("Match Time (s)", color="#94a3b8", fontsize=9)
    ax_act.set_ylabel("vy", color="#94a3b8", fontsize=9)
    ax_act.set_ylim(-args.max_speed * 1.18, args.max_speed * 1.18)
    ax_act.axhline(0.0, color="#475569", lw=0.9, ls=":")
    act_line, = ax_act.plot([], [], color="#fb7185", lw=1.9, label="Linear(x3) vy")
    ax_act.legend(loc="upper right", facecolor="#1a2130", edgecolor="#3b475e", labelcolor="#e2e8f0", fontsize=8.2)

    # Shade blind-spot intervals on time-series axes
    occ_all = ~d["next_observed"]
    t_all = d["t"]
    for ax_ts in (ax_y, ax_act):
        in_occ = False
        s_t = t_all[0]
        for idx in range(len(t_all)):
            if occ_all[idx] and not in_occ:
                s_t = t_all[idx]
                in_occ = True
            elif not occ_all[idx] and in_occ:
                ax_ts.axvspan(s_t, t_all[idx], color="#60a5fa", alpha=0.14, zorder=0)
                in_occ = False
        if in_occ:
            ax_ts.axvspan(s_t, t_all[-1], color="#60a5fa", alpha=0.14, zorder=0)

    train_tag = "Zero-Shot (0 Occluded Training Steps)" if args.occ_steps == 0 else "Clear → Occluded Curriculum"
    fig.text(
        0.5,
        0.955,
        f"Occluded 1v1 Pong — 3-Layer Continuous-Time PCN (BPTT) + 25-Param Linear(x3)  [{train_tag}]",
        color="#f8fafc",
        fontsize=14.8,
        fontweight="bold",
        ha="center",
        va="center",
    )
    score_txt = fig.text(0.5, 0.895, "", color="#f8fafc", fontsize=14.5, fontweight="bold", ha="center", va="center")
    status_txt = fig.text(0.5, 0.850, "", color="#94a3b8", fontsize=10.5, ha="center", va="center")

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(args.fps),
        "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        str(out_path),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    trail_len = 18
    win_sec = 8.0
    last_reset_idx = 0
    try:
        for i in range(len(t_all)):
            if i > 0 and (d["scored_pcn"][i - 1] or d["scored_opp"][i - 1]):
                last_reset_idx = i
            lo = max(last_reset_idx, i - trail_len)
            bx, by = float(d["ball_next"][i, 0]), float(d["ball_next"][i, 1])
            px, py = float(d["ball_pred"][i, 0]), float(d["ball_pred"][i, 1])
            pcn_y = float(d["pcn_y"][i])
            opp_y = float(d["opp_y"][i])
            is_occ = bool(occ_all[i])

            opp_pad.set_y(opp_y - args.paddle_half_h)
            pcn_pad.set_y(pcn_y - args.paddle_half_h)
            pcn_pad.set_facecolor("#4ade80" if d["pcn_hit"][i] else "#fb7185")
            opp_pad.set_facecolor("#4ade80" if d["opp_hit"][i] else "#38bdf8")

            ball_trail.set_data(d["ball_next"][lo : i + 1, 0], d["ball_next"][lo : i + 1, 1])
            ball_circle.set_center((bx, by))
            ball_circle.set_alpha(0.35 if is_occ else 1.0)
            pred_dot.set_data([np.clip(px, -1.04, 1.04)], [np.clip(py, -1.04, 1.04)])

            t_now = float(t_all[i])
            t_lo = max(0.0, t_now - win_sec)
            w_idx = max(0, i - int(win_sec / args.dt) - 5)
            ts = t_all[w_idx : i + 1]
            y_ball_line.set_data(ts, d["ball_next"][w_idx : i + 1, 1])
            y_pred_line.set_data(ts, np.clip(d["ball_pred"][w_idx : i + 1, 1], -1.05, 1.05))
            y_pcn_line.set_data(ts, d["pcn_y"][w_idx : i + 1])
            y_opp_line.set_data(ts, d["opp_y"][w_idx : i + 1])
            ax_y.set_xlim(t_lo, max(t_lo + win_sec, t_now + 0.15))

            act_line.set_data(ts, d["action"][w_idx : i + 1])
            ax_act.set_xlim(t_lo, max(t_lo + win_sec, t_now + 0.15))

            score_txt.set_text(
                f"{opp_label}   {int(d['opp_score'][i])}   :   {int(d['pcn_score'][i])}   3-LAYER PCN"
                f"      |      RALLY: {int(d['rally_len'][i])}"
            )
            vis_str = "OCCLUDED (COASTING ON x1→x2→x3)" if is_occ else "VISIBLE"
            event_str = ""
            if d["scored_pcn"][i]:
                event_str = "   ★ POINT PCN! ★"
            elif d["scored_opp"][i]:
                event_str = "   • POINT OPPONENT"
            elif d["pcn_hit"][i]:
                event_str = "   ⚡ PCN SAVE!"
            status_txt.set_text(
                f"t = {t_now:5.2f} s   |   {vis_str}   |   PCN vy = {d['action'][i]:+.2f}{event_str}"
            )
            status_txt.set_color("#4ade80" if d["scored_pcn"][i] or d["pcn_hit"][i] else ("#fbbf24" if is_occ else "#cbd5e1"))

            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            proc.stdin.write(buf.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
        plt.close(fig)

    print(f"Saved Pong video to {out_path}")
    return out_path


if __name__ == "__main__":
    render_video(parse_args())
