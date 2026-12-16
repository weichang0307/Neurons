#!/usr/bin/env python3
"""Run 4-Layer Sensorimotor PCN (x1 <-> x2 <-> x3 -> x4 -> Linear) on Occluded Ball Tracking."""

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

from neurons.benchmarks.ball_tracking import (
    BallTrackingEnv,
    compute_ball_tracking_metrics,
    plot_ball_tracking_diagnostics,
)
from neurons.control import (
    EPropMotorConfig,
    EPropMotorTrackingAgent,
    HierarchicalMotorConfig,
    HierarchicalMotorTrackingAgent,
    IPCMotorConfig,
    IPCMotorTrackingAgent,
    LinearActionX3,
    MotorLayerX4,
    ReactiveTrackerBaseline,
)
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from neurons.metrics import linear_state_probe


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 4-Layer x4 Linear-Head Occluded Ball Tracking")
    p.add_argument("--pretrain-steps", type=int, default=0)
    p.add_argument("--num-steps", type=int, default=8000)
    p.add_argument("--cycles", type=int, default=1, help="Number of (clear -> occluded) curriculum cycles")
    p.add_argument("--eval-steps", type=int, default=2500)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--occ-half-width", type=float, default=0.45)
    p.add_argument("--gravity", type=float, default=0.0)
    p.add_argument("--max-speed", type=float, default=1.6)
    p.add_argument("--capture-radius", type=float, default=0.15)
    p.add_argument("--dims", type=int, nargs=4, default=[24, 24, 24, 24])
    p.add_argument("--hiddens", type=int, nargs=4, default=[64, 64, 64, 64])
    p.add_argument("--dt-scales", type=float, nargs=4, default=[1.0, 1.0, 1.0, 1.0])
    p.add_argument("--leaks", type=float, nargs=4, default=[0.0, 0.0, 0.0, 0.0])
    p.add_argument("--horizons", type=int, nargs=3, default=[1, 2, 4])
    p.add_argument(
        "--top-down-mode",
        type=str,
        default="pred",
        choices=["none", "pred", "error", "pc_relax"],
    )
    p.add_argument("--alphas", type=float, nargs=2, default=[1.0, 1.0])
    p.add_argument("--pcn-k", type=int, default=5)
    p.add_argument("--motor-k", type=int, default=10)
    p.add_argument("--learner", type=str, default="bptt", choices=["bptt", "ipc", "eprop"])
    p.add_argument("--gamma-pcn", type=float, nargs="+", default=[0.7, 0.7, 0.7])
    p.add_argument("--gamma-motor", type=float, default=0.6)
    p.add_argument("--ipc-infer-steps", type=int, default=0)
    p.add_argument("--ipc-infer-lr", type=float, default=0.05)
    p.add_argument("--update-every", type=int, default=1)
    p.add_argument("--linear-on-x3", action="store_true")
    p.add_argument("--no-x4-obs", action="store_true")
    p.add_argument("--attach-p-bptt", action="store_true")
    p.add_argument("--efference-copy", action="store_true")
    p.add_argument("--motor-warmup", type=int, default=0)
    p.add_argument("--freeze-pcn-after", type=int, default=-1, help="Freeze x1..x3 after this many Phase-2 steps (-1 = never)")
    p.add_argument("--lr-decay", action="store_true", help="Cosine decay motor/PCN LRs to 0.1x during Phase 2")
    p.add_argument("--lr-pcn", type=float, default=3e-3)
    p.add_argument("--lr-motor", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/ball_tracking_x4_linear")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def _rollout_baseline(
    mode: str,
    num_steps: int,
    dt: float,
    occ_x: tuple[float, float],
    gravity: float,
    max_speed: float,
    capture_radius: float,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict]:
    env = BallTrackingEnv(
        num_steps=num_steps,
        dt=dt,
        occluder_x=occ_x,
        gravity=gravity,
        max_tracker_speed=max_speed,
        capture_radius=capture_radius,
        seed=seed,
    )
    ctrl = ReactiveTrackerBaseline(mode=mode, max_speed=max_speed)
    sample, _ = env.reset()
    ctrl.reset()

    hist = {
        "t": np.empty(num_steps, dtype=np.float64),
        "ball_next": np.empty((num_steps, 2), dtype=np.float32),
        "ball_vel": np.empty((num_steps, 2), dtype=np.float32),
        "tracker_next": np.empty((num_steps, 2), dtype=np.float32),
        "action": np.empty((num_steps, 2), dtype=np.float32),
        "observed": np.empty(num_steps, dtype=bool),
        "next_observed": np.empty(num_steps, dtype=bool),
    }
    while sample is not None:
        i = sample.step
        act = ctrl.act(sample.u_t, env.tracker_pos, dt=sample.dt, observed=sample.observed)
        sample, info = env.step(act)
        hist["t"][i] = info.t
        hist["ball_next"][i] = info.ball_next_true[0].numpy()
        hist["ball_vel"][i] = env.ball_bench.velocities[i + 1]
        hist["tracker_next"][i] = info.tracker_next[0].numpy()
        hist["action"][i] = info.action[0].numpy()
        hist["observed"][i] = info.observed
        hist["next_observed"][i] = info.next_observed

    metrics = compute_ball_tracking_metrics(hist, occluder_x=occ_x, capture_radius=capture_radius)
    return hist, metrics


def run_experiment(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    occ_x = (-args.occ_half_width, args.occ_half_width)

    pcn_cfg = DeepNetworkConfig(
        input_dim=6 if args.efference_copy else 4,
        layer_dims=tuple(args.dims[:3]),
        hidden_dims=tuple(args.hiddens[:3]),
        dt_scales=tuple(args.dt_scales[:3]),
        leaks=tuple(args.leaks[:3]),
        horizons=tuple(args.horizons),
        max_sub_dt=None,
        top_down_mode=args.top_down_mode,
        top_down_strengths=tuple(args.alphas),
        observe_then_evolve=True,
        upper_coast_on_occlude=False,
    )
    sensory_pcn = DeepHierarchicalPCNet(pcn_cfg)
    if args.linear_on_x3:
        motor_x4: MotorLayerX4 | LinearActionX3 = LinearActionX3(x3_dim=args.dims[2], action_dim=2)
    else:
        motor_x4 = MotorLayerX4(
            x3_dim=args.dims[2],
            x4_dim=args.dims[3],
            hidden_dim=args.hiddens[3],
            action_dim=2,
            dt_scale=args.dt_scales[3],
            leak=args.leaks[3],
            observe_then_evolve=not args.no_x4_obs,
        )
    if args.learner == "bptt":
        agent: HierarchicalMotorTrackingAgent | IPCMotorTrackingAgent | EPropMotorTrackingAgent = (
            HierarchicalMotorTrackingAgent(
                sensory_pcn,
                motor_x4,
                HierarchicalMotorConfig(
                    pcn_truncation_k=args.pcn_k,
                    motor_truncation_k=args.motor_k,
                    pcn_lrs=(args.lr_pcn, args.lr_pcn, args.lr_pcn),
                    lr_motor=args.lr_motor,
                    max_speed=args.max_speed,
                    attach_p_bptt=args.attach_p_bptt,
                    use_efference_copy=args.efference_copy,
                    motor_warmup_steps=args.motor_warmup,
                ),
            )
        )
    elif args.learner == "ipc":
        agent = IPCMotorTrackingAgent(
            sensory_pcn,
            motor_x4,
            IPCMotorConfig(
                pcn_lrs=(args.lr_pcn, args.lr_pcn, args.lr_pcn),
                lr_motor=args.lr_motor,
                max_speed=args.max_speed,
                infer_steps=args.ipc_infer_steps,
                infer_lr=args.ipc_infer_lr,
                update_every=args.update_every,
                motor_warmup_steps=args.motor_warmup,
            ),
        )
    else:
        assert isinstance(motor_x4, LinearActionX3), "e-prop tracking requires --linear-on-x3"
        gammas = tuple(args.gamma_pcn) if len(args.gamma_pcn) == 3 else (float(args.gamma_pcn[0]),) * 3
        agent = EPropMotorTrackingAgent(
            sensory_pcn,
            motor_x4,
            EPropMotorConfig(
                pcn_lrs=(args.lr_pcn, args.lr_pcn, args.lr_pcn),
                lr_motor=args.lr_motor,
                pcn_gammas=gammas,
                gamma_motor=args.gamma_motor,
                max_speed=args.max_speed,
                update_every=args.update_every,
                motor_warmup_steps=args.motor_warmup,
            ),
        )

    eval_seed = args.seed + 1000

    def _evaluate_frozen() -> tuple[dict, dict]:
        ev_env = BallTrackingEnv(
            num_steps=args.eval_steps,
            dt=args.dt,
            occluder_x=occ_x,
            gravity=args.gravity,
            max_tracker_speed=args.max_speed,
            capture_radius=args.capture_radius,
            seed=eval_seed,
        )
        ev_sample, ev_p0 = ev_env.reset()
        agent.reset(init_pos=ev_p0)

        ne = args.eval_steps
        ev_h = {
            "t": np.empty(ne, dtype=np.float64),
            "ball_next": np.empty((ne, 2), dtype=np.float32),
            "ball_vel": np.empty((ne, 2), dtype=np.float32),
            "ball_pred": np.empty((ne, 2), dtype=np.float32),
            "tracker_next": np.empty((ne, 2), dtype=np.float32),
            "action": np.empty((ne, 2), dtype=np.float32),
            "observed": np.empty(ne, dtype=bool),
            "next_observed": np.empty(ne, dtype=bool),
            "x1": np.empty((ne, args.dims[0]), dtype=np.float32),
            "x2": np.empty((ne, args.dims[1]), dtype=np.float32),
            "x3": np.empty((ne, args.dims[2]), dtype=np.float32),
            "x4": np.empty((ne, args.dims[3]), dtype=np.float32),
        }
        while ev_sample is not None:
            i = ev_sample.step
            rec = agent.step(
                ev_sample.u_t,
                ev_sample.u_next,
                dt=ev_sample.dt,
                observed=ev_sample.observed,
                next_observed=ev_sample.next_observed,
                train=False,
            )
            ev_sample, info = ev_env.step(rec.action)
            ev_h["t"][i] = info.t
            ev_h["ball_next"][i] = info.ball_next_true[0].numpy()
            ev_h["ball_vel"][i] = ev_env.ball_bench.velocities[i + 1]
            ev_h["ball_pred"][i] = rec.ball_pred[0].numpy()
            ev_h["tracker_next"][i] = info.tracker_next[0].numpy()
            ev_h["action"][i] = info.action[0].numpy()
            ev_h["observed"][i] = info.observed
            ev_h["next_observed"][i] = info.next_observed
            ev_h["x1"][i] = rec.states[0][0].numpy()
            ev_h["x2"][i] = rec.states[1][0].numpy()
            ev_h["x3"][i] = rec.states[2][0].numpy()
            ev_h["x4"][i] = rec.states[3][0].numpy()
        return ev_h, compute_ball_tracking_metrics(
            ev_h, occluder_x=occ_x, capture_radius=args.capture_radius
        )

    n_pre = int(args.pretrain_steps)
    n_occ = int(args.num_steps)
    n_cycles = max(1, int(args.cycles))
    n_tot = n_cycles * (n_pre + n_occ)
    train_hist = {
        "t": np.empty(n_tot, dtype=np.float64),
        "ball_next": np.empty((n_tot, 2), dtype=np.float32),
        "tracker_next": np.empty((n_tot, 2), dtype=np.float32),
        "action": np.empty((n_tot, 2), dtype=np.float32),
        "e1": np.empty(n_tot, dtype=np.float64),
        "e2": np.empty(n_tot, dtype=np.float64),
        "e3": np.empty(n_tot, dtype=np.float64),
        "motor_loss": np.empty(n_tot, dtype=np.float64),
        "lr": np.empty(n_tot, dtype=np.float64),
        "observed": np.empty(n_tot, dtype=bool),
        "next_observed": np.empty(n_tot, dtype=bool),
    }

    zero_shot_metrics: dict | None = None
    stage_metrics: list[dict] = []
    stage_boundaries: list[tuple[float, str]] = []
    global_idx = 0
    decay_start = n_pre if n_occ > 0 else (n_pre // 3)
    decay_span = max(1, n_tot - decay_start - 1)

    def _apply_lr(g_step: int) -> None:
        if args.lr_decay and g_step >= decay_start:
            frac = min(1.0, (g_step - decay_start) / float(decay_span))
            scale = 0.1 + 0.9 * 0.5 * (1.0 + float(np.cos(np.pi * frac)))
        else:
            scale = 1.0
        for pg in agent.motor_opt.param_groups:
            pg["lr"] = args.lr_motor * scale
        for opt in agent.pcn_opts:
            for pg in opt.param_groups:
                pg["lr"] = args.lr_pcn * scale

    t_train_start = time.perf_counter()
    for cyc in range(n_cycles):
        # Clear stage
        if n_pre > 0:
            stage_boundaries.append((global_idx * args.dt, f"C{cyc + 1} Clear"))
            pre_env = BallTrackingEnv(
                num_steps=n_pre,
                dt=args.dt,
                occluder_x=(10.0, 10.0),
                gravity=args.gravity,
                max_tracker_speed=args.max_speed,
                capture_radius=args.capture_radius,
                seed=args.seed + 500 + cyc * 10,
            )
            sample, p0 = pre_env.reset()
            agent.reset(init_pos=p0)
            while sample is not None:
                _apply_lr(global_idx)
                rec = agent.step(
                    sample.u_t,
                    sample.u_next,
                    dt=sample.dt,
                    observed=True,
                    next_observed=True,
                    train=True,
                )
                sample, info = pre_env.step(rec.action)
                train_hist["t"][global_idx] = global_idx * args.dt
                train_hist["ball_next"][global_idx] = info.ball_next_true[0].numpy()
                train_hist["tracker_next"][global_idx] = info.tracker_next[0].numpy()
                train_hist["action"][global_idx] = info.action[0].numpy()
                train_hist["e1"][global_idx] = rec.pcn_errors[0]
                train_hist["e2"][global_idx] = rec.pcn_errors[1]
                train_hist["e3"][global_idx] = rec.pcn_errors[2]
                train_hist["motor_loss"][global_idx] = rec.motor_loss
                train_hist["lr"][global_idx] = float(agent.motor_opt.param_groups[0]["lr"])
                train_hist["observed"][global_idx] = True
                train_hist["next_observed"][global_idx] = True
                global_idx += 1
            agent.flush()
            eval_hist, st_m = _evaluate_frozen()
            metrics = st_m
            if cyc == 0:
                zero_shot_metrics = st_m
            stage_metrics.append({"stage": f"cycle{cyc + 1}_clear", "metrics": st_m})

        # Occluded stage
        if n_occ > 0:
            stage_boundaries.append((global_idx * args.dt, f"C{cyc + 1} Occ"))
            tr_env = BallTrackingEnv(
                num_steps=n_occ,
                dt=args.dt,
                occluder_x=occ_x,
                gravity=args.gravity,
                max_tracker_speed=args.max_speed,
                capture_radius=args.capture_radius,
                seed=args.seed + cyc * 10,
            )
            sample, p0 = tr_env.reset()
            agent.reset(init_pos=p0)
            while sample is not None:
                step_p2 = sample.step
                _apply_lr(global_idx)
                do_train_pcn = True if args.freeze_pcn_after < 0 else (step_p2 < args.freeze_pcn_after)
                rec = agent.step(
                    sample.u_t,
                    sample.u_next,
                    dt=sample.dt,
                    observed=sample.observed,
                    next_observed=sample.next_observed,
                    train=True,
                    train_pcn=do_train_pcn,
                )
                sample, info = tr_env.step(rec.action)
                train_hist["t"][global_idx] = global_idx * args.dt
                train_hist["ball_next"][global_idx] = info.ball_next_true[0].numpy()
                train_hist["tracker_next"][global_idx] = info.tracker_next[0].numpy()
                train_hist["action"][global_idx] = info.action[0].numpy()
                train_hist["e1"][global_idx] = rec.pcn_errors[0]
                train_hist["e2"][global_idx] = rec.pcn_errors[1]
                train_hist["e3"][global_idx] = rec.pcn_errors[2]
                train_hist["motor_loss"][global_idx] = rec.motor_loss
                train_hist["lr"][global_idx] = float(agent.motor_opt.param_groups[0]["lr"])
                train_hist["observed"][global_idx] = info.observed
                train_hist["next_observed"][global_idx] = info.next_observed
                global_idx += 1
            agent.flush()
            eval_hist, metrics = _evaluate_frozen()
            stage_metrics.append({"stage": f"cycle{cyc + 1}_occ", "metrics": metrics})
    train_wall_seconds = float(time.perf_counter() - t_train_start)
    stop_hist, stop_metrics = _rollout_baseline(
        "stop", args.eval_steps, args.dt, occ_x, args.gravity, args.max_speed, args.capture_radius, eval_seed
    )
    _, coast_metrics = _rollout_baseline(
        "coast", args.eval_steps, args.dt, occ_x, args.gravity, args.max_speed, args.capture_radius, eval_seed
    )

    # Probe what each layer x1..x4 represents strictly during occluded frames
    b = 150
    occ_m = ~eval_hist["next_observed"][b:]
    targets_occ = np.hstack(
        [eval_hist["ball_next"][b:][occ_m], eval_hist["ball_vel"][b:][occ_m], eval_hist["tracker_next"][b:][occ_m]]
    )
    probe_names = ("bx", "by", "vx", "vy", "px", "py")
    layer_probes = {}
    for key in ("x1", "x2", "x3", "x4"):
        r2, _, _ = linear_state_probe(eval_hist[key][b:][occ_m], targets_occ, reg=1.0)
        layer_probes[key] = {name: float(r2[j]) for j, name in enumerate(probe_names)}

    summary = {
        "x4_linear_tracker": metrics,
        "reactive_stop_baseline": stop_metrics,
        "reactive_coast_baseline": coast_metrics,
        "occluded_layer_r2": layer_probes,
        "train_wall_seconds": train_wall_seconds,
        "config": vars(args),
    }
    if zero_shot_metrics is not None:
        summary["zero_shot_after_pretrain"] = zero_shot_metrics
    if len(stage_metrics) > 1:
        summary["stage_progression"] = [
            {
                "stage": entry["stage"],
                "visible_mean_dist": entry["metrics"]["visible_mean_dist"],
                "occluded_mean_dist": entry["metrics"]["occluded_mean_dist"],
                "occluded_tracking_skill": entry["metrics"]["occluded_tracking_skill"],
                "reemergence_tracking_skill": entry["metrics"]["reemergence_tracking_skill"],
                "visible_capture_rate": entry["metrics"]["visible_capture_rate"],
                "occluded_capture_rate": entry["metrics"]["occluded_capture_rate"],
            }
            for entry in stage_metrics
        ]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_plot:
        plot_path = plot_ball_tracking_diagnostics(
            train_hist,
            eval_hist,
            metrics,
            out_dir / "diagnostics.png",
            baseline_eval_hist=stop_hist,
        )
        summary["plot_path"] = str(plot_path)
        loss_path = _plot_detailed_losses(
            train_hist,
            stage_boundaries,
            args.capture_radius,
            out_dir / "loss_curves.png",
        )
        summary["loss_plot_path"] = str(loss_path)

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(
        out_dir / "train_curves.npz",
        t=train_hist["t"],
        e1=train_hist["e1"],
        e2=train_hist["e2"],
        e3=train_hist["e3"],
        motor_loss=train_hist["motor_loss"],
        dist=np.linalg.norm(train_hist["tracker_next"] - train_hist["ball_next"], axis=-1),
        next_observed=train_hist["next_observed"],
    )
    return summary


def _plot_detailed_losses(
    train_hist: dict[str, np.ndarray],
    stage_boundaries: list[tuple[float, str]],
    capture_radius: float,
    out_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = train_hist["t"]
    e1, e2, e3 = train_hist["e1"], train_hist["e2"], train_hist["e3"]
    ml = train_hist["motor_loss"]
    dist = np.linalg.norm(train_hist["tracker_next"] - train_hist["ball_next"], axis=-1)
    vis = train_hist["next_observed"]
    lr_hist = train_hist["lr"]

    win = max(50, len(t) // 100)
    k = np.ones(win, dtype=np.float64) / win
    ts = t[win - 1 :]

    def _sm(a: np.ndarray) -> np.ndarray:
        return np.convolve(a, k, mode="valid")

    def _sm_mask(a: np.ndarray, m: np.ndarray) -> np.ndarray:
        num = np.convolve(np.where(m, a, 0.0), np.ones(win), mode="valid")
        den = np.convolve(m.astype(np.float64), np.ones(win), mode="valid")
        out = np.full_like(num, np.nan)
        ok = den >= max(3, win // 10)
        out[ok] = num[ok] / den[ok]
        return out

    fig, axes = plt.subplots(3, 1, figsize=(13, 10.5), sharex=True, constrained_layout=True)

    ax = axes[0]
    ax.plot(ts, _sm(e1), color="#1f77b4", lw=1.8, label="e1 (Layer 1 sensory MSE)")
    ax.plot(ts, _sm(e2), color="#2ca02c", lw=1.8, label="e2 (Layer 2 -> x1 MSE)")
    ax.plot(ts, _sm(e3), color="#9467bd", lw=1.8, label="e3 (Layer 3 -> x2 MSE)")
    for b_t, _ in stage_boundaries[1:]:
        ax.axvline(b_t, color="#333333", ls="--", lw=1.3, alpha=0.8)
    ax.set_yscale("log")
    ax.set_ylabel("PCN Local MSE (log)")
    ax.set_title("Local Predictive Coding Losses Across Layers 1 → 2 → 3 (pred, no leak)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=2, fontsize=9)

    ax = axes[1]
    ax.plot(ts, _sm_mask(dist, vis), color="#d62728", lw=1.9, label="Visible Tracking Dist ||p - b||")
    ax.plot(ts, _sm_mask(dist, ~vis), color="#ff7f0e", lw=1.9, ls="--", label="Occluded Tracking Dist ||p - b|| (unsupervised)")
    ax.plot(ts, np.sqrt(np.maximum(_sm_mask(ml, vis), 1e-12)), color="#17becf", lw=1.4, alpha=0.85, label="Motor Loss √L_motor (visible only)")
    for b_t, _ in stage_boundaries[1:]:
        ax.axvline(b_t, color="#333333", ls="--", lw=1.3, alpha=0.8)
    ax.axhline(capture_radius, color="#2ca02c", ls=":", lw=1.1, label=f"Capture r = {capture_radius:.2f}")
    ax.set_yscale("log")
    ax.set_ylabel("Tracking Error (log)")
    ax.set_title("Online Tracking Error — Visible vs. Unsupervised Blind Spot")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=2, fontsize=9)

    ax = axes[2]
    ax.plot(t, lr_hist * 1e3, color="#555555", lw=1.8, label="Adam LR (×10⁻³)")
    t_edges = [bt for bt, _ in stage_boundaries] + [float(t[-1])]
    for idx_b, (b_t, b_lbl) in enumerate(stage_boundaries):
        if idx_b > 0:
            ax.axvline(b_t, color="#333333", ls="--", lw=1.3, alpha=0.8)
        mid_t = 0.5 * (t_edges[idx_b] + t_edges[idx_b + 1])
        col = "#1f77b4" if "Clear" in b_lbl else "#d62728"
        ax.text(mid_t, lr_hist.max() * 880, b_lbl, ha="center", fontsize=9.5, fontweight="bold", color=col)
    ax.set_xlabel("Online Training Time (s)")
    ax.set_ylabel("LR (×10⁻³)")
    ax.set_ylim(0.0, lr_hist.max() * 1150)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=9)

    fig.suptitle("3-Layer PCN (24-24-24, pred, no leak) + Linear(x3) — Multi-Cycle Curriculum Loss Curves", fontsize=13.5, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    result = run_experiment(parse_args())
    print(json.dumps(result, indent=2))
