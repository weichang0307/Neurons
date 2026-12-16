#!/usr/bin/env python3
"""Render a 1080p video of 3-Layer PCN 2D Quadrotor flying under Hidden Switching Wind & GPS Blackouts."""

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
from matplotlib.patches import Circle, Polygon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurons.benchmarks.drone import (
    DronePhysicsConfig,
    compute_drone_metrics,
    make_drone_eval_course,
    sample_drone_init,
)
from neurons.bptt_free_control import GaussianActorCritic
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from neurons.drone_control import (
    DroneControlHead,
    DronePCNAgent,
    DronePCNConfig,
    MemorylessDroneAgent,
)


class _DroneActorAdapter(torch.nn.Module):
    """Wraps deterministic GaussianActorCritic policy `[a_tot, a_diff] -> [T_left, T_right]`."""

    def __init__(self, ac: GaussianActorCritic, phys: DronePhysicsConfig) -> None:
        super().__init__()
        self.ac = ac
        self.phys = phys

    def forward(self, z_cat: torch.Tensor) -> torch.Tensor:
        a = torch.clamp(self.ac.act_deterministic(z_cat), -1.0, 1.0)
        t_l = self.phys.hover_thrust + 6.0 * a[:, 0:1] - 4.0 * a[:, 1:2]
        t_r = self.phys.hover_thrust + 6.0 * a[:, 0:1] + 4.0 * a[:, 1:2]
        return torch.clamp(torch.cat([t_l, t_r], dim=-1), 0.0, self.phys.max_thrust)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render 1080p 2D Drone Hidden-Wind & GPS-Blackout Video")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--duration-s", type=float, default=16.0)
    p.add_argument("--blackout-s", type=float, default=0.40, help="Duration of each zero-shot GPS blackout (s)")
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--output", type=str, default="outputs/drone_final_x1/drone_pcn_flight.mp4")
    return p.parse_args()


def _fit_wind_probe(agent: DronePCNAgent, phys: DronePhysicsConfig, layer_key: str) -> tuple[np.ndarray, np.ndarray]:
    """Fit ridge linear readout x_m -> [wind_x, wind_y] on separate held-out flights."""
    gen = torch.Generator().manual_seed(888)
    s16, t16, w16 = sample_drone_init(16, phys, mode="mixed", generator=gen)
    steps = 140
    ev = agent.rollout_eval(s16, t16.unsqueeze(0).expand(steps, -1, -1), w16.unsqueeze(0).expand(steps, -1, -1))
    X = ev[layer_key][20:].reshape(-1, ev[layer_key].shape[-1])
    Y = w16.unsqueeze(0).expand(steps - 20, -1, -1).numpy().reshape(-1, 2)
    X_aug = np.hstack([X, np.ones((X.shape[0], 1), dtype=np.float32)])
    reg = 1.0 * np.eye(X_aug.shape[1], dtype=np.float32)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ Y)
    return W[:-1], W[-1:]


def render_video(args: argparse.Namespace) -> Path:
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg_d = {k: (tuple(v) if isinstance(v, list) else v) for k, v in ckpt["pcn_config"].items()}
    pcn = DeepHierarchicalPCNet(DeepNetworkConfig(**cfg_d))
    pcn.load_state_dict(ckpt["pcn_state_dict"])

    phys = DronePhysicsConfig(**ckpt["physics_config"])
    motor_layer = int(ckpt.get("motor_layer", 0))
    layer_key = ("x1", "x2", "x3")[motor_layer]
    if ckpt.get("ac_state_dict") is not None:
        ac = GaussianActorCritic(in_dim=pcn.config.layer_dims[motor_layer] + 2, act_dim=2, hidden_dim=64)
        ac.load_state_dict(ckpt["ac_state_dict"])
        head: torch.nn.Module = _DroneActorAdapter(ac, phys)
        banner_title = f"Black-Box 2D Drone Control — Local TBPTT 3-Layer PCN + PPO ({layer_key}) [Zero Diff-Sim, Zero Wind Sensor!]"
    else:
        head_hidden = ckpt["head_hidden"]
        head = DroneControlHead(in_dim=pcn.config.layer_dims[motor_layer] + 2, physics=phys, hidden_dim=head_hidden)
        head.load_state_dict(ckpt["head_state_dict"])
        banner_title = "2D Quadrotor Drone Control — 3-Layer PCN (No Velocities, No Wind Sensor, Zero-Shot GPS Blackouts!)"
    agent = DronePCNAgent(pcn, head, phys, DronePCNConfig(motor_layer=motor_layer))

    mem_agent = None
    if ckpt.get("mem_state_dict") is not None:
        mem_agent = MemorylessDroneAgent(phys, hidden_dim=64)
        mem_agent.head.load_state_dict(ckpt["mem_state_dict"])

    # Decode invisible crosswind from top layer x3 (where slow wind abstraction peaks at R^2=0.947!)
    wind_probe_key = "x3"
    w_wind, b_wind = _fit_wind_probe(agent, phys, wind_probe_key)

    num_steps = int(round(args.duration_s / phys.dt))
    tgts_np, winds_np = make_drone_eval_course(num_steps, phys.dt, include_wind=True)
    bd = float(args.blackout_s)
    blind_ranges_s = [(5.2, 5.2 + bd), (10.0, 10.0 + bd)] if bd > 0 else []
    blind_steps = set()
    for b0, b1 in blind_ranges_s:
        blind_steps.update(range(int(round(b0 / phys.dt)), int(round(b1 / phys.dt))))

    s0 = torch.zeros(1, 6)
    ev = agent.rollout_eval(s0, torch.tensor(tgts_np), torch.tensor(winds_np), blind_steps=blind_steps)
    st = ev["states"][:, 0, :]
    thrusts = ev["thrusts"][:, 0, :]
    t_all = ev["t"]
    xw_all = ev[wind_probe_key][:, 0, :]
    pred_wind = xw_all @ w_wind + b_wind[0]
    m_pcn = compute_drone_metrics(st, tgts_np, thrusts, phys)

    dist_pcn = np.linalg.norm(st[:, :2] - tgts_np, axis=-1)
    dist_mem = None
    if mem_agent is not None:
        ev_m = mem_agent.rollout_eval(s0, torch.tensor(tgts_np), torch.tensor(winds_np), blind_steps=blind_steps)
        dist_mem = np.linalg.norm(ev_m["states"][:, 0, :2] - tgts_np, axis=-1)

    ss_res = float(np.sum((winds_np[20:, 0] - pred_wind[20:, 0]) ** 2))
    ss_tot = float(np.sum((winds_np[20:, 0] - winds_np[20:, 0].mean()) ** 2)) + 1e-8
    r2_wx = 1.0 - ss_res / ss_tot

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width, height, dpi = 1920, 1080, 120
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#0b0e15")
    gs = fig.add_gridspec(3, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 1.0, 1.0], wspace=0.20, hspace=0.36)
    fig.subplots_adjust(left=0.04, right=0.97, top=0.84, bottom=0.06)

    ax_sim = fig.add_subplot(gs[:, 0])
    ax_dist = fig.add_subplot(gs[0, 1])
    ax_wind = fig.add_subplot(gs[1, 1])
    ax_att = fig.add_subplot(gs[2, 1])

    for ax in (ax_sim, ax_dist, ax_wind, ax_att):
        ax.set_facecolor("#121722")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#2e3748")

    # Arena setup
    ax_sim.set_xlim(-3.2, 3.2)
    ax_sim.set_ylim(-2.2, 2.2)
    ax_sim.set_aspect("equal")
    ax_sim.plot([-3, 3, 3, -3, -3], [-2, -2, 2, 2, -2], color="#334155", ls="--", lw=1.4)
    ax_sim.grid(True, color="#1e293b", alpha=0.5, lw=0.8)
    ax_sim.set_xlabel("Horizontal Position x (m)", color="#94a3b8", fontsize=9.5)
    ax_sim.set_ylabel("Altitude y (m)", color="#94a3b8", fontsize=9.5)
    ax_sim.set_title(
        f"3-Layer PCN ({layer_key})  |  Mean Dist: {m_pcn['mean_dist_m']:.2f} m  |  Upright: {m_pcn['upright_frac']:.0%}",
        color="#f1f5f9",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )

    # Background wind field arrows (grid of 6x4 arrows showing invisible wind direction & magnitude)
    gx, gy = np.meshgrid(np.linspace(-2.5, 2.5, 6), np.linspace(-1.5, 1.5, 4))
    wind_quiver = ax_sim.quiver(
        gx.ravel(), gy.ravel(), np.zeros(24), np.zeros(24),
        angles="xy", scale_units="xy", scale=10.0, color="#38bdf8", alpha=0.28, width=0.005, zorder=1
    )

    # Waypoint bullseye
    tgt_outer = Circle((0.0, 0.0), 0.25, fc="none", ec="#4ade80", lw=1.8, ls="--", alpha=0.7, zorder=3)
    tgt_inner = Circle((0.0, 0.0), 0.07, fc="#4ade80", ec="#ffffff", lw=1.2, zorder=4)
    ax_sim.add_patch(tgt_outer)
    ax_sim.add_patch(tgt_inner)

    trail_line, = ax_sim.plot([], [], color="#f43f5e", lw=2.2, alpha=0.55, zorder=4)
    body_line, = ax_sim.plot([], [], color="#e2e8f0", lw=5.5, solid_capstyle="round", zorder=7)
    rotor_l, = ax_sim.plot([], [], color="#38bdf8", lw=3.2, solid_capstyle="round", zorder=8)
    rotor_r, = ax_sim.plot([], [], color="#38bdf8", lw=3.2, solid_capstyle="round", zorder=8)
    hub_dot = Circle((0.0, 0.0), 0.065, fc="#facc15", ec="#0f172a", lw=1.4, zorder=9)
    ax_sim.add_patch(hub_dot)

    flame_l = Polygon([[0, 0], [0, 0], [0, 0]], closed=True, fc="#fb923c", ec="#fde047", lw=0.8, alpha=0.85, zorder=6)
    flame_r = Polygon([[0, 0], [0, 0], [0, 0]], closed=True, fc="#fb923c", ec="#fde047", lw=0.8, alpha=0.85, zorder=6)
    ax_sim.add_patch(flame_l)
    ax_sim.add_patch(flame_r)

    blind_badge = ax_sim.text(0.0, 1.88, "", color="#fb923c", ha="center", fontsize=12.5, fontweight="bold", zorder=12)

    # Right panel 1: Distance to waypoint
    ax_dist.set_title("Waypoint Tracking Error ||p - p_tgt|| (m)", color="#f1f5f9", fontsize=10, fontweight="bold")
    ax_dist.set_xlim(0.0, float(t_all[-1]))
    ax_dist.set_ylim(0.0, max(2.2, float(np.percentile(dist_pcn, 99)) * 1.25))
    dist_line_pcn, = ax_dist.plot([], [], color="#f43f5e", lw=2.1, label="3-Layer PCN")
    dist_line_mem = None
    if dist_mem is not None:
        dist_line_mem, = ax_dist.plot([], [], color="#94a3b8", lw=1.4, ls="--", label="Memoryless MLP")
    ax_dist.legend(loc="upper right", ncol=2, facecolor="#1a2130", edgecolor="#3b475e", labelcolor="#e2e8f0", fontsize=8)

    # Right panel 2: Hidden horizontal wind decoded from top layer x3
    ax_wind.set_title(
        rf"Hidden Crosswind $w_x$ (NEVER Observed!) — {wind_probe_key} Linear Probe $R^2$ = {r2_wx:.3f}",
        color="#f1f5f9", fontsize=10, fontweight="bold"
    )
    ax_wind.set_xlim(0.0, float(t_all[-1]))
    ax_wind.set_ylim(-5.5, 5.5)
    ax_wind.axhline(0.0, color="#475569", ls=":", lw=0.9)
    wx_true_line, = ax_wind.plot([], [], color="#38bdf8", lw=1.9, label=r"True Hidden $w_x$ (N)")
    wx_pred_line, = ax_wind.plot([], [], color="#fb923c", lw=1.7, ls="--", label=f"Decoded from {wind_probe_key}")
    ax_wind.legend(loc="upper right", ncol=2, facecolor="#1a2130", edgecolor="#3b475e", labelcolor="#e2e8f0", fontsize=8)

    # Right panel 3: Pitch tilt angle (leaning into wind!)
    ax_att.set_title(r"Drone Pitch Angle $\theta$ (deg) — Leaning Into Invisible Crosswind", color="#f1f5f9", fontsize=10, fontweight="bold")
    ax_att.set_xlabel("Flight Time (s)", color="#94a3b8", fontsize=9)
    ax_att.set_xlim(0.0, float(t_all[-1]))
    ax_att.set_ylim(-48.0, 48.0)
    ax_att.axhline(0.0, color="#475569", ls=":", lw=0.9)
    th_line, = ax_att.plot([], [], color="#4ade80", lw=1.9)

    for ax_ts in (ax_dist, ax_wind, ax_att):
        for b0, b1 in blind_ranges_s:
            ax_ts.axvspan(b0, b1, color="#f97316", alpha=0.18)

    fig.text(
        0.5, 0.955,
        banner_title,
        color="#f8fafc", fontsize=14.5, fontweight="bold", ha="center", va="center",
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

    arm_v = 0.34
    th_deg = np.degrees(np.arctan2(np.sin(st[:, 4]), np.cos(st[:, 4])))

    try:
        for i in range(len(t_all)):
            cx, cy = float(st[i, 0]), float(st[i, 1])
            th = float(st[i, 4])
            tl, tr = float(thrusts[i, 0]), float(thrusts[i, 1])
            wx, wy = float(winds_np[i, 0]), float(winds_np[i, 1])
            tx, ty = float(tgts_np[i, 0]), float(tgts_np[i, 1])

            c, s_a = np.cos(th), np.sin(th)
            # Drone body endpoints (left & right rotors)
            lx, ly = cx - arm_v * c, cy - arm_v * s_a
            rx, ry = cx + arm_v * c, cy + arm_v * s_a
            body_line.set_data([lx, rx], [ly, ry])
            hub_dot.set_center((cx, cy))

            # Rotor bars slightly above arm ends (along drone up-vector [-sin, cos])
            ux, uy = -s_a, c
            r_half = 0.13
            rl_c = (lx + 0.06 * ux, ly + 0.06 * uy)
            rr_c = (rx + 0.06 * ux, ry + 0.06 * uy)
            rotor_l.set_data([rl_c[0] - r_half * c, rl_c[0] + r_half * c], [rl_c[1] - r_half * s_a, rl_c[1] + r_half * s_a])
            rotor_r.set_data([rr_c[0] - r_half * c, rr_c[0] + r_half * c], [rr_c[1] - r_half * s_a, rr_c[1] + r_half * s_a])

            # Thrust flames pointing opposite drone up-vector
            fl_len = 0.04 + 0.38 * (tl / phys.max_thrust)
            fr_len = 0.04 + 0.38 * (tr / phys.max_thrust)
            w_f = 0.055
            flame_l.set_xy([
                [lx - w_f * c, ly - w_f * s_a],
                [lx + w_f * c, ly + w_f * s_a],
                [lx - fl_len * ux, ly - fl_len * uy],
            ])
            flame_r.set_xy([
                [rx - w_f * c, ry - w_f * s_a],
                [rx + w_f * c, ry + w_f * s_a],
                [rx - fr_len * ux, ry - fr_len * uy],
            ])

            tgt_outer.set_center((tx, ty))
            tgt_inner.set_center((tx, ty))
            lo = max(0, i - 55)
            trail_line.set_data(st[lo : i + 1, 0], st[lo : i + 1, 1])

            # Update background wind arrows
            wind_quiver.set_UVC(np.full(24, wx), np.full(24, wy))

            is_blind = i in blind_steps
            if is_blind:
                blind_badge.set_text("GPS / ATTITUDE BLACKOUT — COASTING ON PCN ODE!")
            else:
                blind_badge.set_text("")

            ts = t_all[: i + 1]
            dist_line_pcn.set_data(ts, dist_pcn[: i + 1])
            if dist_line_mem is not None and dist_mem is not None:
                dist_line_mem.set_data(ts, dist_mem[: i + 1])
            wx_true_line.set_data(ts, winds_np[: i + 1, 0])
            wx_pred_line.set_data(ts, pred_wind[: i + 1, 0])
            th_line.set_data(ts, th_deg[: i + 1])

            mode_str = "GPS BLACKOUT (BLIND COAST)" if is_blind else "TRACKING WAYPOINT"
            status_txt.set_text(
                f"t = {t_all[i]:5.2f} s   |   {mode_str}   |   Dist = {dist_pcn[i]:.2f} m   |   "
                f"Hidden Wind = ({wx:+.1f}, {wy:+.1f}) N   |   Pitch = {th_deg[i]:+.1f} deg"
            )
            status_txt.set_color("#fb923c" if is_blind else ("#4ade80" if dist_pcn[i] <= 0.30 else "#e2e8f0"))

            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            proc.stdin.write(buf.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
        plt.close(fig)

    print(f"Saved Drone video to {out_path}")
    return out_path


if __name__ == "__main__":
    render_video(parse_args())
