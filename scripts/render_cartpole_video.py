#!/usr/bin/env python3
"""Render a 1080p video of 3-Layer PCN performing Position-Only Cart-Pole Swing-Up & Kick Recovery."""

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
from matplotlib.patches import Circle, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurons.benchmarks.cartpole import (
    CartPolePhysicsConfig,
    compute_cartpole_metrics,
    sample_cartpole_init,
)
from neurons.bptt_free_control import GaussianActorCritic
from neurons.control import (
    CartPoleControlHead,
    CartPolePCNAgent,
    CartPolePCNConfig,
)
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig


class _ActorHeadAdapter(torch.nn.Module):
    """Wraps a deterministic GaussianActorCritic policy to match CartPoleControlHead(z) -> force."""

    def __init__(self, ac: GaussianActorCritic, max_force: float) -> None:
        super().__init__()
        self.ac = ac
        self.max_force = float(max_force)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.max_force * self.ac.act_deterministic(z)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render 1080p Cart-Pole Swing-Up & Impulse Recovery video")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--duration-s", type=float, default=12.4, help="Total rollout duration in seconds")
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--output", type=str, default="outputs/cartpole_linx3/cartpole_swingup.mp4")
    return p.parse_args()


def _fit_hidden_vel_probe(
    agent: CartPolePCNAgent, phys: CartPolePhysicsConfig, layer_key: str
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a simple ridge linear readout x_m -> theta_dot on separate random trials for visualization."""
    gen = torch.Generator().manual_seed(777)
    ev = agent.rollout_eval(sample_cartpole_init(16, mode="mixed", generator=gen), num_steps=int(round(8.0 / phys.dt)))
    X = ev[layer_key][15:].reshape(-1, ev[layer_key].shape[-1])
    y = ev["states"][15:, :, 3].reshape(-1)
    X_aug = np.hstack([X, np.ones((X.shape[0], 1), dtype=np.float32)])
    reg = 1.0 * np.eye(X_aug.shape[1], dtype=np.float32)
    reg[-1, -1] = 0.0
    w = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y)
    return w[:-1], w[-1:]


def render_video(args: argparse.Namespace) -> Path:
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg_d = dict(ckpt["pcn_config"])
    for k in ("layer_dims", "hidden_dims", "dt_scales", "leaks", "horizons", "top_down_strengths"):
        if k in cfg_d:
            cfg_d[k] = tuple(cfg_d[k])
    pcn = DeepHierarchicalPCNet(DeepNetworkConfig(**cfg_d))
    pcn.load_state_dict(ckpt["pcn_state_dict"])

    phys = CartPolePhysicsConfig(**ckpt["physics_config"])
    motor_layer = int(ckpt.get("motor_layer", -1))
    layer_key = ("x1", "x2", "x3")[motor_layer]
    motor_algo = ckpt.get("motor_algo", None)
    if ckpt.get("ac_state_dict") is not None:
        ac = GaussianActorCritic(in_dim=pcn.config.layer_dims[motor_layer], act_dim=1, hidden_dim=64)
        ac.load_state_dict(ckpt["ac_state_dict"])
        head: torch.nn.Module = _ActorHeadAdapter(ac, phys.max_force)
        n_actor_params = sum(p.numel() for p in ac.actor_params())
        algo_tag = (motor_algo or "ppo").upper()
        wm_algo = ckpt.get("wm_algo", "eprop")
        wm_tag = "Local TBPTT PCN" if wm_algo == "tbptt" else "e-prop PCN"
        head_lbl = f"{wm_tag} + {algo_tag} ({layer_key}) [{n_actor_params} actor params]"
        banner_title = (
            f"Black-Box Cart-Pole Swing-Up — Local TBPTT 3-Layer PCN + {algo_tag} (Zero Diff-Sim, Position-Only!)"
            if wm_algo == "tbptt"
            else f"100% BPTT-Free Cart-Pole Swing-Up — e-prop 3-Layer PCN + {algo_tag} (Zero BPTT, Position-Only!)"
        )
    else:
        head_hidden = ckpt.get("head_hidden", 64)
        head = CartPoleControlHead(in_dim=pcn.config.layer_dims[motor_layer], max_force=phys.max_force, hidden_dim=head_hidden)
        head.load_state_dict(ckpt["head_state_dict"])
        n_params = sum(p.numel() for p in head.parameters())
        if motor_algo == "bptt":
            head_lbl = f"e-prop PCN + BPTT ResMLP({layer_key}) [{n_params} params]"
            banner_title = "Hybrid Cart-Pole Swing-Up — e-prop 3-Layer PCN + BPTT Motor Head (Position-Only!)"
        else:
            head_lbl = f"Linear({layer_key}) [{n_params} params]" if head_hidden is None else f"ResMLP({layer_key}) [{n_params} params]"
            banner_title = "Cart-Pole Swing-Up & Kick Recovery — 3-Layer PCN (Position-Only Obs, NO Velocities Given!)"

    agent = CartPolePCNAgent(pcn, head, phys, CartPolePCNConfig(motor_layer=motor_layer))

    # Fit linear velocity decoder on separate validation episodes
    w_vel, b_vel = _fit_hidden_vel_probe(agent, phys, layer_key)

    # Dead-bottom start + two hard impulse kicks while balancing
    num_steps = int(round(args.duration_s / phys.dt))
    kicks = {int(round(5.4 / phys.dt)): 2.2, int(round(8.8 / phys.dt)): -2.4}
    s_init = sample_cartpole_init(1, mode="bottom_exact")
    ev = agent.rollout_eval(s_init, num_steps=num_steps, kicks=kicks)
    st = ev["states"][:, 0, :]
    forces = ev["forces"][:, 0]
    t_all = ev["t"]
    xm_all = ev[layer_key][:, 0, :]
    pred_th_dot = xm_all @ w_vel + b_vel[0]
    true_th_dot = st[:, 3]
    cos_all = np.cos(st[:, 2])
    m = compute_cartpole_metrics(st, forces, dt=phys.dt)

    # Compute R^2 of inferred theta_dot on this trajectory
    ss_res = float(np.sum((true_th_dot[15:] - pred_th_dot[15:]) ** 2))
    ss_tot = float(np.sum((true_th_dot[15:] - true_th_dot[15:].mean()) ** 2)) + 1e-8
    r2_th_dot = 1.0 - ss_res / ss_tot

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = 1920, 1080
    dpi = 120
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#0b0e15")
    gs = fig.add_gridspec(3, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 1.0, 1.0], wspace=0.20, hspace=0.34)
    fig.subplots_adjust(left=0.04, right=0.97, top=0.84, bottom=0.06)

    ax_sim = fig.add_subplot(gs[:, 0])
    ax_cos = fig.add_subplot(gs[0, 1])
    ax_vel = fig.add_subplot(gs[1, 1])
    ax_f = fig.add_subplot(gs[2, 1])

    for ax in (ax_sim, ax_cos, ax_vel, ax_f):
        ax.set_facecolor("#121722")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#2e3748")

    # Setup physical Cart-Pole scene
    pole_draw_len = 2.0 * phys.pole_half_length  # 1.0m visual rod length
    ax_sim.set_xlim(-2.85, 2.85)
    ax_sim.set_ylim(-1.45, 1.55)
    ax_sim.set_aspect("equal")
    ax_sim.axhline(0.0, color="#475569", lw=3.0, zorder=1)
    ax_sim.axvline(-phys.track_limit, color="#ef4444", ls="--", lw=1.4, alpha=0.6)
    ax_sim.axvline(phys.track_limit, color="#ef4444", ls="--", lw=1.4, alpha=0.6)
    ax_sim.axvline(0.0, color="#334155", ls=":", lw=1.2)
    ax_sim.text(0.0, -1.32, "Track Center (x = 0)", color="#64748b", ha="center", fontsize=9)
    ax_sim.set_xlabel("Track Position x (m)", color="#94a3b8", fontsize=9.5)
    ax_sim.set_ylabel("Height y (m)", color="#94a3b8", fontsize=9.5)
    su_str = f"{m['swing_up_time_s']:.2f}s" if m["swing_up_time_s"] is not None else "N/A"
    ax_sim.set_title(
        f"{head_lbl}  |  Swing-Up: {su_str}  |  2nd-Half Upright: {m['second_half_upright_fraction']:.1%}",
        color="#f1f5f9",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )

    cart_w, cart_h = 0.44, 0.22
    cart_patch = FancyBboxPatch(
        (-cart_w / 2, -cart_h / 2),
        cart_w,
        cart_h,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        fc="#38bdf8",
        ec="#e0f2fe",
        lw=1.8,
        zorder=5,
    )
    ax_sim.add_patch(cart_patch)
    wheel_l = Circle((-0.14, -cart_h / 2 - 0.03), 0.06, fc="#94a3b8", ec="#0f172a", lw=1.2, zorder=6)
    wheel_r = Circle((0.14, -cart_h / 2 - 0.03), 0.06, fc="#94a3b8", ec="#0f172a", lw=1.2, zorder=6)
    ax_sim.add_patch(wheel_l)
    ax_sim.add_patch(wheel_r)

    tip_trail, = ax_sim.plot([], [], color="#fb7185", lw=2.0, alpha=0.45, zorder=3)
    pole_line, = ax_sim.plot([], [], color="#fde047", lw=6.0, solid_capstyle="round", zorder=7)
    pivot_dot = Circle((0.0, 0.0), 0.045, fc="#f8fafc", ec="#0f172a", lw=1.2, zorder=8)
    bob_dot = Circle((0.0, -pole_draw_len), 0.09, fc="#fb7185", ec="#ffffff", lw=1.6, zorder=9)
    ax_sim.add_patch(pivot_dot)
    ax_sim.add_patch(bob_dot)

    force_quiver = ax_sim.quiver(
        [0.0], [0.0], [0.0], [0.0], angles="xy", scale_units="xy", scale=15.0, color="#4ade80", width=0.012, zorder=10
    )
    kick_quiver = ax_sim.quiver(
        [0.0], [0.0], [0.0], [0.0], angles="xy", scale_units="xy", scale=4.0, color="#f97316", width=0.016, zorder=11
    )
    kick_badge = ax_sim.text(0.0, 1.32, "", color="#fb923c", ha="center", fontsize=13.0, fontweight="bold", zorder=12)

    # Right panels
    ax_cos.set_title("Pole Upright Alignment cos(θ)  (+1 = Balanced, -1 = Hanging)", color="#f1f5f9", fontsize=10, fontweight="bold")
    ax_cos.set_ylim(-1.15, 1.15)
    ax_cos.set_xlim(0.0, float(t_all[-1]))
    ax_cos.axhline(1.0, color="#4ade80", ls=":", lw=1.1)
    ax_cos.axhline(0.0, color="#475569", ls=":", lw=0.9)
    cos_line, = ax_cos.plot([], [], color="#fb7185", lw=2.2)

    ax_vel.set_title(
        rf"Hidden Angular Velocity $\dot{{\theta}}$ (NEVER Observed!) — {layer_key} Linear Probe $R^2$ = {r2_th_dot:.3f}",
        color="#f1f5f9",
        fontsize=10,
        fontweight="bold",
    )
    v_lim = max(8.0, float(np.max(np.abs(true_th_dot))) * 1.12)
    ax_vel.set_ylim(-v_lim, v_lim)
    ax_vel.set_xlim(0.0, float(t_all[-1]))
    ax_vel.axhline(0.0, color="#475569", ls=":", lw=0.9)
    vel_true_line, = ax_vel.plot([], [], color="#38bdf8", lw=1.8, label=r"True Hidden $\dot{\theta}$")
    vel_pred_line, = ax_vel.plot([], [], color="#fb923c", lw=1.6, ls="--", label=f"Decoded from {layer_key}")
    ax_vel.legend(loc="upper right", ncol=2, facecolor="#1a2130", edgecolor="#3b475e", labelcolor="#e2e8f0", fontsize=8)

    ax_f.set_title("Applied Horizontal Cart Force u(t) (N)", color="#f1f5f9", fontsize=10, fontweight="bold")
    ax_f.set_xlabel("Time (s)", color="#94a3b8", fontsize=9)
    ax_f.set_ylim(-phys.max_force * 1.15, phys.max_force * 1.15)
    ax_f.set_xlim(0.0, float(t_all[-1]))
    ax_f.axhline(0.0, color="#475569", ls=":", lw=0.9)
    f_line, = ax_f.plot([], [], color="#4ade80", lw=1.8)

    for ax_ts in (ax_cos, ax_vel, ax_f):
        for ks in kicks:
            ax_ts.axvline(ks * phys.dt, color="#f97316", ls="--", lw=1.2, alpha=0.75)

    fig.text(
        0.5,
        0.955,
        banner_title,
        color="#f8fafc",
        fontsize=15.0,
        fontweight="bold",
        ha="center",
        va="center",
    )
    status_txt = fig.text(0.5, 0.900, "", color="#cbd5e1", fontsize=11.5, ha="center", va="center")

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(args.fps),
        "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        str(out_path),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    tip_x_all = st[:, 0] + pole_draw_len * np.sin(st[:, 2])
    tip_y_all = pole_draw_len * np.cos(st[:, 2])
    trail_len = 35

    try:
        for i in range(len(t_all)):
            cx = float(st[i, 0])
            th = float(st[i, 2])
            tx, ty = float(tip_x_all[i]), float(tip_y_all[i])
            f_now = float(forces[i])
            lo = max(0, i - trail_len)

            cart_patch.set_x(cx - cart_w / 2)
            wheel_l.set_center((cx - 0.14, -cart_h / 2 - 0.03))
            wheel_r.set_center((cx + 0.14, -cart_h / 2 - 0.03))
            pivot_dot.set_center((cx, 0.0))
            bob_dot.set_center((tx, ty))
            bob_dot.set_facecolor("#4ade80" if cos_all[i] >= 0.92 else "#fb7185")
            pole_line.set_data([cx, tx], [0.0, ty])
            tip_trail.set_data(tip_x_all[lo : i + 1], tip_y_all[lo : i + 1])

            force_quiver.set_offsets([[cx, 0.0]])
            force_quiver.set_UVC([f_now], [0.0])

            # Highlight kick impulse for 12 frames after impact
            active_kick = None
            for ks, kv in kicks.items():
                if 0 <= (i - ks) <= 12:
                    active_kick = kv
            if active_kick is not None:
                # Tangential kick direction on bob
                kx = active_kick * np.cos(th)
                ky = -active_kick * np.sin(th)
                kick_quiver.set_offsets([[tx, ty]])
                kick_quiver.set_UVC([kx], [ky])
                kick_badge.set_text(f"⚡ EXTERNAL IMPULSE KICK ({active_kick:+.1f} rad/s)!")
            else:
                kick_quiver.set_offsets([[0.0, -5.0]])
                kick_quiver.set_UVC([0.0], [0.0])
                kick_badge.set_text("")

            ts = t_all[: i + 1]
            cos_line.set_data(ts, cos_all[: i + 1])
            vel_true_line.set_data(ts, true_th_dot[: i + 1])
            vel_pred_line.set_data(ts, pred_th_dot[: i + 1])
            f_line.set_data(ts, forces[: i + 1])

            phase = "BALANCED UPRIGHT" if cos_all[i] >= 0.92 else "SWINGING UP / RECOVERING"
            status_txt.set_text(
                f"t = {t_all[i]:5.2f} s   |   {phase}   |   cos(θ) = {cos_all[i]:+.3f}   |   x = {cx:+.2f} m   |   Force = {f_now:+.1f} N"
            )
            status_txt.set_color("#4ade80" if cos_all[i] >= 0.92 else "#fbbf24")

            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            proc.stdin.write(buf.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
        plt.close(fig)

    print(f"Saved Cart-Pole video to {out_path}")
    return out_path


if __name__ == "__main__":
    render_video(parse_args())
