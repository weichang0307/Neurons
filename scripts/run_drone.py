#!/usr/bin/env python3
"""Train & compare 3-Layer Causal PCN vs 1-Layer Wide Neural ODE vs Memoryless MLP on 2D Drone Control."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurons.benchmarks.drone import (
    DronePhysicsConfig,
    compute_drone_metrics,
    drone_position_obs,
    make_drone_eval_course,
    sample_drone_init,
    step_drone_rk4,
)
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from neurons.drone_control import (
    DroneControlHead,
    DronePCNAgent,
    DronePCNConfig,
    MemorylessDroneAgent,
    SingleLayerODEDroneAgent,
)
from neurons.metrics import linear_state_probe


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train 3-Layer PCN on Position-Only 2D Drone with Hidden Wind")
    p.add_argument("--windows", type=int, default=620, help="Total K-step BPTT windows")
    p.add_argument("--warmup-windows", type=int, default=220, help="Local world-model pretraining windows")
    p.add_argument("--windows-per-ep", type=int, default=6, help="Windows before resetting episode")
    p.add_argument("--horizon-k", type=int, default=28, help="BPTT horizon steps per window (dt=0.04 -> 1.12s)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--dims", type=int, nargs=3, default=[24, 24, 24])
    p.add_argument("--hiddens", type=int, nargs=3, default=[64, 64, 64])
    p.add_argument("--dt-scales", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    p.add_argument("--leak", type=float, default=0.2)
    p.add_argument("--motor-layer", type=int, default=0, help="0 = x1, -1 = x3")
    p.add_argument("--head-hidden", type=int, default=64)
    p.add_argument("--lr-pcn", type=float, default=2.5e-3)
    p.add_argument("--adapt-windows", type=int, default=220, help="Co-adaptation windows before freezing world model")
    p.add_argument("--post-warmup-pcn-scale", type=float, default=0.25)
    p.add_argument("--lr-motor", type=float, default=4e-3)
    p.add_argument("--lr-decay", action="store_true")
    p.add_argument("--skip-baselines", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/drone_pcn_x1")
    p.add_argument("--save-checkpoint", type=str, default="")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def _plot_drone_diagnostics(
    hist: dict[str, np.ndarray],
    ev_pcn: dict[str, np.ndarray],
    ev_ode: dict[str, np.ndarray] | None,
    ev_mem: dict[str, np.ndarray] | None,
    targets_np: np.ndarray,
    winds_np: np.ndarray,
    blind_ranges_s: list[tuple[float, float]],
    out_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(13, 10.8), constrained_layout=True)

    # Panel 1: Local PCN losses
    w = np.arange(len(hist["e1"]))
    ax = axes[0]
    ax.plot(w, hist["e1"], color="#1f77b4", lw=1.6, label="e1 (Position + Attitude MSE)")
    ax.plot(w, hist["e2"], color="#2ca02c", lw=1.6, label="e2 (L2 -> x1 MSE)")
    ax.plot(w, hist["e3"], color="#9467bd", lw=1.6, label="e3 (L3 -> x2 MSE)")
    ax.set_yscale("log")
    ax.set_xlabel("Training Window")
    ax.set_ylabel("PCN MSE (log)")
    ax.set_title("Local Predictive Coding Losses (2D Drone — Position & Attitude Only, Hidden Wind & Velocities)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=3, fontsize=9)

    # Panel 2: Online waypoint tracking distance during training
    ax = axes[1]
    ax.plot(w, hist["pcn_dist"], color="#d62728", lw=1.8, label="3-Layer PCN Mean Dist (m)")
    if not np.all(np.isnan(hist["ode_dist"])):
        ax.plot(w, hist["ode_dist"], color="#1f77b4", lw=1.6, ls="-.", label="1-Layer Wide Neural ODE (param-matched)")
    if not np.all(np.isnan(hist["mem_dist"])):
        ax.plot(w, hist["mem_dist"], color="#7f7f7f", lw=1.5, ls="--", label="Memoryless Position-Only MLP")
    ax.set_xlabel("Training Window")
    ax.set_ylabel("Mean Distance to Target (m)")
    ax.set_title("Online Multi-Waypoint Tracking Under Hidden Switching Wind (4.5 N Crosswind Gusts)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)

    # Panel 3: Frozen Eval under Switching Hidden Wind + Zero-Shot GPS Blackouts
    t = ev_pcn["t"]
    ax = axes[2]
    d_pcn = np.linalg.norm(ev_pcn["states"][:, 0, :2] - targets_np, axis=-1)
    ax.plot(t, d_pcn, color="#d62728", lw=2.1, label="3-Layer PCN Dist (m)")
    if ev_ode is not None:
        d_ode = np.linalg.norm(ev_ode["states"][:, 0, :2] - targets_np, axis=-1)
        ax.plot(t, d_ode, color="#1f77b4", lw=1.7, ls="-.", label="1-Layer Wide ODE Dist (m)")
    if ev_mem is not None:
        d_mem = np.linalg.norm(ev_mem["states"][:, 0, :2] - targets_np, axis=-1)
        ax.plot(t, d_mem, color="#7f7f7f", lw=1.5, ls="--", label="Memoryless MLP Dist (m)")
    for b0, b1 in blind_ranges_s:
        ax.axvspan(b0, b1, color="#ff7f0e", alpha=0.22, label="Zero-Shot GPS Blackout" if b0 == blind_ranges_s[0][0] else None)
    ax.set_ylim(0.0, min(3.5, max(1.8, float(np.percentile(d_pcn, 98)) * 1.4)))
    ax.set_xlabel("Flight Time (s) — 4 Waypoints + Switching Hidden Wind (±4.2 N) + Two 0.6s GPS Blackouts")
    ax.set_ylabel("Distance to Waypoint (m)")
    ax.set_title("Frozen Evaluation: Waypoint Tracking Under Hidden Switching Wind & Zero-Shot GPS Blackouts")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_experiment(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    phys = DronePhysicsConfig(dt=0.04, substeps=2)
    dims = tuple(args.dims)
    lk = float(args.leak)
    pcn = DeepHierarchicalPCNet(
        DeepNetworkConfig(
            input_dim=4,
            layer_dims=dims,
            hidden_dims=tuple(args.hiddens),
            dt_scales=tuple(args.dt_scales),
            leaks=(lk, lk, lk),
            horizons=(1, 1, 1),
            max_sub_dt=None,
            top_down_mode="pred",
            top_down_strengths=(1.0, 1.0),
            observe_then_evolve=True,
        )
    )
    head_hidden = None if args.head_hidden <= 0 else int(args.head_hidden)
    motor_dim = dims[args.motor_layer]
    head = DroneControlHead(in_dim=motor_dim + 2, physics=phys, hidden_dim=head_hidden)
    agent = DronePCNAgent(
        pcn,
        head,
        phys,
        DronePCNConfig(
            horizon_k=args.horizon_k,
            pcn_lrs=(args.lr_pcn, args.lr_pcn, args.lr_pcn),
            lr_motor=args.lr_motor,
            motor_layer=args.motor_layer,
            warmup_windows=args.warmup_windows,
        ),
    )

    ode_agent = (
        None
        if args.skip_baselines
        else SingleLayerODEDroneAgent(
            phys,
            state_dim=48,
            hidden_dim=128,
            leak=lk,
            horizon_k=args.horizon_k,
            lr_ode=args.lr_pcn,
            lr_motor=args.lr_motor,
            warmup_windows=args.warmup_windows,
            head_hidden=head_hidden,
        )
    )
    mem_agent = (
        None
        if args.skip_baselines
        else MemorylessDroneAgent(
            phys,
            horizon_k=args.horizon_k,
            hidden_dim=64,
            lr=args.lr_motor,
        )
    )

    gen = torch.Generator().manual_seed(args.seed + 100)
    B = args.batch_size
    n_win = args.windows
    hist = {
        "e1": np.empty(n_win, dtype=np.float64),
        "e2": np.empty(n_win, dtype=np.float64),
        "e3": np.empty(n_win, dtype=np.float64),
        "pcn_dist": np.empty(n_win, dtype=np.float64),
        "ode_dist": np.full(n_win, np.nan, dtype=np.float64),
        "mem_dist": np.full(n_win, np.nan, dtype=np.float64),
    }

    st_pcn = pcn.init_state(batch_size=B)
    st_env, tgt_xy, wind_xy = sample_drone_init(B, phys, mode="mixed", generator=gen)
    u_prev = torch.full((B, 2), phys.hover_thrust)

    st_ode = ode_agent.init_state(B) if ode_agent is not None else None
    st_env_ode = st_env.clone()
    u_prev_ode = u_prev.clone()

    st_env_mem = st_env.clone()
    u_prev_mem = u_prev.clone()

    freeze_at = args.warmup_windows + args.adapt_windows
    motor_wins = max(1, n_win - args.warmup_windows)
    decay_start = max(freeze_at, args.warmup_windows + int(0.50 * motor_wins))
    decay_span = max(1, n_win - decay_start - 1)

    t0 = time.perf_counter()
    for w_idx in range(n_win):
        if args.lr_decay and w_idx >= decay_start:
            frac = min(1.0, (w_idx - decay_start) / float(decay_span))
            scale = 0.08 + 0.92 * 0.5 * (1.0 + float(np.cos(np.pi * frac)))
        else:
            scale = 1.0

        if w_idx < args.warmup_windows:
            w_frac = w_idx / float(max(1, args.warmup_windows - 1))
            wm_lr = args.lr_pcn * (0.25 + 0.75 * 0.5 * (1.0 + float(np.cos(np.pi * w_frac))))
            do_train_wm = True
        elif w_idx < freeze_at and args.post_warmup_pcn_scale > 0.0:
            do_train_wm = True
            wm_lr = args.lr_pcn * args.post_warmup_pcn_scale * scale
        else:
            do_train_wm = False
            wm_lr = 0.0

        for opt in agent.pcn_opts:
            for pg in opt.param_groups:
                pg["lr"] = wm_lr
        for pg in agent.motor_opt.param_groups:
            pg["lr"] = args.lr_motor * scale
        if ode_agent is not None:
            for pg in ode_agent.ode_opt.param_groups:
                pg["lr"] = wm_lr
            for pg in ode_agent.motor_opt.param_groups:
                pg["lr"] = args.lr_motor * scale
        if mem_agent is not None:
            for pg in mem_agent.opt.param_groups:
                pg["lr"] = args.lr_motor * scale

        # Reset episode every windows_per_ep windows; also switch wind/waypoint mid-episode!
        if w_idx > 0 and (w_idx % args.windows_per_ep == 0):
            st_env, tgt_xy, wind_xy = sample_drone_init(B, phys, mode="mixed", generator=gen)
            u_hov = torch.full((B, 2), phys.hover_thrust)
            if w_idx >= args.warmup_windows:
                # 4-step hover burn-in so PCN / 1-Layer ODE observe velocity & wind before motor rollout
                st_pcn = pcn.init_state(batch_size=B)
                st_ode_b = ode_agent.init_state(B) if ode_agent is not None else None
                se_b = st_env.clone()
                with torch.no_grad():
                    for _ in range(4):
                        obs_b = drone_position_obs(se_b, phys)
                        ps_b = agent._causal_assimilate(st_pcn, obs_b, detach_interlayer=True, observed=True)
                        st_pcn, _, _ = agent._causal_evolve(st_pcn, ps_b, u_hov)
                        if ode_agent is not None and st_ode_b is not None:
                            xp_o = ode_agent.layer.assimilate(st_ode_b, obs_b)
                            eff_o = torch.zeros(B, 4)
                            st_ode_b = ode_agent.layer.step(xp_o, eff_o, phys.dt)
                        se_b = step_drone_rk4(se_b, u_hov, wind_xy, phys)
                st_env = se_b.detach()
                st_pcn = st_pcn.detach()
                u_prev = u_hov.clone()
                if ode_agent is not None and st_ode_b is not None:
                    st_ode = st_ode_b.detach()
                    st_env_ode = st_env.clone()
                    u_prev_ode = u_hov.clone()
            else:
                st_pcn = pcn.init_state(batch_size=B)
                u_prev = u_hov.clone()
                if ode_agent is not None:
                    st_ode = ode_agent.init_state(B)
                    st_env_ode = st_env.clone()
                    u_prev_ode = u_hov.clone()
            st_env_mem = st_env.clone()
            u_prev_mem = u_hov.clone()
        elif w_idx > 0 and (w_idx % 3 == 0):
            # Mid-episode waypoint & hidden wind gust switch (forces true online wind re-estimation!)
            _, tgt_new, wind_new = sample_drone_init(B, phys, mode="mixed", generator=gen)
            tgt_xy = tgt_new
            wind_xy = wind_new

        st_pcn, st_env, u_prev, stats = agent.train_window(
            st_pcn, st_env, tgt_xy, wind_xy, u_prev, train_pcn=do_train_wm
        )
        hist["e1"][w_idx] = stats["e1"]
        hist["e2"][w_idx] = stats["e2"]
        hist["e3"][w_idx] = stats["e3"]
        hist["pcn_dist"][w_idx] = stats["mean_dist"]

        if ode_agent is not None and st_ode is not None:
            st_ode, st_env_ode, u_prev_ode, ostats = ode_agent.train_window(
                st_ode, st_env_ode, tgt_xy, wind_xy, u_prev_ode, train_ode=do_train_wm
            )
            hist["ode_dist"][w_idx] = ostats["mean_dist"]
        if mem_agent is not None:
            st_env_mem, u_prev_mem, mstats = mem_agent.train_window(st_env_mem, tgt_xy, wind_xy, u_prev_mem)
            hist["mem_dist"][w_idx] = mstats["mean_dist"]
    train_seconds = float(time.perf_counter() - t0)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_checkpoint:
        ckpt_path = Path(args.save_checkpoint)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "pcn_config": pcn.config.__dict__,
                "pcn_state_dict": pcn.state_dict(),
                "head_state_dict": head.state_dict(),
                "head_hidden": head_hidden,
                "motor_layer": args.motor_layer,
                "physics_config": phys.__dict__,
                "mem_state_dict": mem_agent.head.state_dict() if mem_agent is not None else None,
            },
            ckpt_path,
        )

    # Evaluation courses (16s = 400 steps)
    ev_steps = int(round(16.0 / phys.dt))
    tgts_np, winds_calm_np = make_drone_eval_course(ev_steps, phys.dt, include_wind=False)
    _, winds_gust_np = make_drone_eval_course(ev_steps, phys.dt, include_wind=True)
    tgts_t = torch.tensor(tgts_np)
    winds_calm_t = torch.tensor(winds_calm_np)
    winds_gust_t = torch.tensor(winds_gust_np)
    s0 = torch.zeros(1, 6)

    # Zero-shot GPS blackout intervals: t=[5.2, 5.8]s and t=[10.0, 10.6]s (15 steps = 0.60s each!)
    blind_ranges_s = [(5.2, 5.8), (10.0, 10.6)]
    blind_steps = set()
    for b0, b1 in blind_ranges_s:
        blind_steps.update(range(int(round(b0 / phys.dt)), int(round(b1 / phys.dt))))

    fault_step = int(round(6.0 / phys.dt))

    def _eval_model(ag) -> tuple[dict, dict[str, np.ndarray]]:
        ev_calm = ag.rollout_eval(s0, tgts_t, winds_calm_t)
        ev_wind = ag.rollout_eval(s0, tgts_t, winds_gust_t)
        ev_blind = ag.rollout_eval(s0, tgts_t, winds_gust_t, blind_steps=blind_steps)
        ev_fault = ag.rollout_eval(s0, tgts_t, winds_gust_t, rotor_fault_from=fault_step, rotor_fault_scale=(1.0, 0.80))
        return (
            {
                "calm_course": compute_drone_metrics(ev_calm["states"][:, 0], tgts_np, ev_calm["thrusts"][:, 0], phys),
                "hidden_wind_course": compute_drone_metrics(ev_wind["states"][:, 0], tgts_np, ev_wind["thrusts"][:, 0], phys),
                "wind_plus_gps_blackout": compute_drone_metrics(ev_blind["states"][:, 0], tgts_np, ev_blind["thrusts"][:, 0], phys),
                "wind_plus_rotor_fault": compute_drone_metrics(ev_fault["states"][:, 0], tgts_np, ev_fault["thrusts"][:, 0], phys),
            },
            ev_blind,
        )

    res_pcn, ev_blind_pcn = _eval_model(agent)
    res_ode, ev_blind_ode = _eval_model(ode_agent) if ode_agent is not None else (None, None)
    res_mem, ev_blind_mem = _eval_model(mem_agent) if mem_agent is not None else (None, None)

    # Probe hidden velocities (vx, vy, omega) AND hidden wind (wind_x, wind_y) across 16 unseen episodes
    pgen = torch.Generator().manual_seed(args.seed + 777)
    s16, t16, w16 = sample_drone_init(16, phys, mode="mixed", generator=pgen)
    p_steps = 150
    tgts_16 = t16.unsqueeze(0).expand(p_steps, -1, -1)
    winds_16 = w16.unsqueeze(0).expand(p_steps, -1, -1)
    ev16_pcn = agent.rollout_eval(s16, tgts_16, winds_16)
    burn = 20
    st_bt = np.transpose(ev16_pcn["states"][burn:], (1, 0, 2)).reshape(-1, 6)
    w_bt = np.transpose(winds_16[burn:].numpy(), (1, 0, 2)).reshape(-1, 2)
    probe_tgts = np.column_stack([st_bt[:, 2], st_bt[:, 3], st_bt[:, 5], w_bt[:, 0], w_bt[:, 1]])
    probe_names = ("vx_hidden", "vy_hidden", "omega_hidden", "wind_x_hidden", "wind_y_hidden")
    layer_probes = {}
    for key in ("x1", "x2", "x3"):
        feats = np.transpose(ev16_pcn[key][burn:], (1, 0, 2)).reshape(-1, ev16_pcn[key].shape[-1])
        r2, _, _ = linear_state_probe(feats, probe_tgts, split_frac=0.75, reg=1.0)
        layer_probes[key] = {name: float(r2[j]) for j, name in enumerate(probe_names)}
    if ode_agent is not None:
        ev16_ode = ode_agent.rollout_eval(s16, tgts_16, winds_16)
        st_o = np.transpose(ev16_ode["states"][burn:], (1, 0, 2)).reshape(-1, 6)
        pt_o = np.column_stack([st_o[:, 2], st_o[:, 3], st_o[:, 5], w_bt[:, 0], w_bt[:, 1]])
        fo = np.transpose(ev16_ode["z"][burn:], (1, 0, 2)).reshape(-1, ev16_ode["z"].shape[-1])
        r2_o, _, _ = linear_state_probe(fo, pt_o, split_frac=0.75, reg=1.0)
        layer_probes["ode_1layer"] = {name: float(r2_o[j]) for j, name in enumerate(probe_names)}

    summary = {
        "pcn_world_params": sum(p.numel() for p in pcn.parameters()),
        "pcn_head_params": sum(p.numel() for p in head.parameters()),
        "ode_world_params": sum(p.numel() for p in ode_agent.layer.parameters()) if ode_agent is not None else None,
        "pcn_eval": res_pcn,
        "ode_1layer_eval": res_ode,
        "memoryless_eval": res_mem,
        "hidden_probes_r2": layer_probes,
        "final_train_stats": {
            "e1": float(hist["e1"][-20:].mean()),
            "e2": float(hist["e2"][-20:].mean()),
            "e3": float(hist["e3"][-20:].mean()),
            "pcn_dist": float(hist["pcn_dist"][-20:].mean()),
            "ode_dist": None if ode_agent is None else float(hist["ode_dist"][-20:].mean()),
            "mem_dist": None if mem_agent is None else float(hist["mem_dist"][-20:].mean()),
        },
        "train_wall_seconds": train_seconds,
        "config": vars(args),
    }

    if not args.no_plot:
        plot_path = _plot_drone_diagnostics(
            hist, ev_blind_pcn, ev_blind_ode, ev_blind_mem, tgts_np, winds_gust_np, blind_ranges_s, out_dir / "drone_diagnostics.png"
        )
        summary["plot_path"] = str(plot_path)

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_experiment(parse_args()), indent=2))
