#!/usr/bin/env python3
"""Run Benchmark 5: Occluded Ball Tracking with Continuous Velocity Actions (vx, vy)."""

from __future__ import annotations

import argparse
import json
import sys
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
    OnlineTrackingAgent,
    OnlineTrackingConfig,
    ReactiveTrackerBaseline,
    TrackingPolicyHead,
)
from neurons.model import HierarchicalPCNet, NetworkConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Benchmark 5: Occluded Ball Tracking Control")
    p.add_argument("--num-steps", type=int, default=8000)
    p.add_argument("--eval-steps", type=int, default=2500)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--occ-half-width", type=float, default=0.45)
    p.add_argument("--max-speed", type=float, default=1.6)
    p.add_argument("--capture-radius", type=float, default=0.15)
    p.add_argument("--x1-dim", type=int, default=24)
    p.add_argument("--x2-dim", type=int, default=24)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--policy-hidden-dim", type=int, default=64)
    p.add_argument("--leak1", type=float, default=0.0)
    p.add_argument("--leak2", type=float, default=0.0)
    p.add_argument(
        "--top-down-mode",
        type=str,
        default="pred",
        choices=["none", "pred", "error", "pc_relax"],
    )
    p.add_argument("--top-down-strength", type=float, default=1.0)
    p.add_argument("--l2-horizon", type=int, default=5)
    p.add_argument("--l2-coast-on-occlude", action="store_true", default=True)
    p.add_argument("--use-imagined-occluded-loss", action="store_true")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr-policy", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/ball_tracking_pred_noleak")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def _rollout_baseline(
    mode: str,
    num_steps: int,
    dt: float,
    occ_x: tuple[float, float],
    max_speed: float,
    capture_radius: float,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict]:
    env = BallTrackingEnv(
        num_steps=num_steps,
        dt=dt,
        occluder_x=occ_x,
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

    cfg = NetworkConfig(
        input_dim=2,
        x1_dim=args.x1_dim,
        x2_dim=args.x2_dim,
        f1_hidden_dim=args.hidden_dim,
        f2_hidden_dim=args.hidden_dim,
        leak1=args.leak1,
        leak2=args.leak2,
        top_down_mode=args.top_down_mode,
        top_down_strength=args.top_down_strength,
        observe_then_evolve=True,
        layer2_horizon=args.l2_horizon,
        layer2_coast_on_occlude=args.l2_coast_on_occlude,
    )
    model = HierarchicalPCNet(cfg)
    policy = TrackingPolicyHead(
        latent_dim=args.x1_dim,
        hidden_dim=args.policy_hidden_dim,
        max_speed=args.max_speed,
    )
    agent = OnlineTrackingAgent(
        model,
        policy,
        OnlineTrackingConfig(
            truncation_k=args.k,
            lr_pcn1=args.lr,
            lr_pcn2=args.lr,
            lr_policy=args.lr_policy,
            max_speed=args.max_speed,
            use_imagined_occluded_loss=args.use_imagined_occluded_loss,
        ),
    )

    # Online training rollout
    tr_env = BallTrackingEnv(
        num_steps=args.num_steps,
        dt=args.dt,
        occluder_x=occ_x,
        max_tracker_speed=args.max_speed,
        capture_radius=args.capture_radius,
        seed=args.seed,
    )
    sample, p0 = tr_env.reset()
    agent.reset(init_pos=p0)

    n = args.num_steps
    train_hist = {
        "t": np.empty(n, dtype=np.float64),
        "ball_next": np.empty((n, 2), dtype=np.float32),
        "tracker_next": np.empty((n, 2), dtype=np.float32),
        "action": np.empty((n, 2), dtype=np.float32),
        "e1": np.empty(n, dtype=np.float64),
        "e2": np.empty(n, dtype=np.float64),
        "observed": np.empty(n, dtype=bool),
        "next_observed": np.empty(n, dtype=bool),
    }
    while sample is not None:
        i = sample.step
        rec = agent.step(
            sample.u_t,
            sample.u_next,
            dt=sample.dt,
            observed=sample.observed,
            next_observed=sample.next_observed,
            train=True,
        )
        sample, info = tr_env.step(rec.action)
        train_hist["t"][i] = info.t
        train_hist["ball_next"][i] = info.ball_next_true[0].numpy()
        train_hist["tracker_next"][i] = info.tracker_next[0].numpy()
        train_hist["action"][i] = info.action[0].numpy()
        train_hist["e1"][i] = rec.e1
        train_hist["e2"][i] = rec.e2
        train_hist["observed"][i] = info.observed
        train_hist["next_observed"][i] = info.next_observed
    agent.flush()

    # Frozen evaluation rollout on unseen ball trajectory
    eval_seed = args.seed + 1000
    ev_env = BallTrackingEnv(
        num_steps=args.eval_steps,
        dt=args.dt,
        occluder_x=occ_x,
        max_tracker_speed=args.max_speed,
        capture_radius=args.capture_radius,
        seed=eval_seed,
    )
    ev_sample, ev_p0 = ev_env.reset()
    agent.reset(init_pos=ev_p0)

    ne = args.eval_steps
    eval_hist = {
        "t": np.empty(ne, dtype=np.float64),
        "ball_next": np.empty((ne, 2), dtype=np.float32),
        "ball_vel": np.empty((ne, 2), dtype=np.float32),
        "u_pred": np.empty((ne, 2), dtype=np.float32),
        "tracker_next": np.empty((ne, 2), dtype=np.float32),
        "action": np.empty((ne, 2), dtype=np.float32),
        "observed": np.empty(ne, dtype=bool),
        "next_observed": np.empty(ne, dtype=bool),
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
        eval_hist["t"][i] = info.t
        eval_hist["ball_next"][i] = info.ball_next_true[0].numpy()
        eval_hist["ball_vel"][i] = ev_env.ball_bench.velocities[i + 1]
        eval_hist["u_pred"][i] = rec.u_pred[0].numpy()
        eval_hist["tracker_next"][i] = info.tracker_next[0].numpy()
        eval_hist["action"][i] = info.action[0].numpy()
        eval_hist["observed"][i] = info.observed
        eval_hist["next_observed"][i] = info.next_observed

    metrics = compute_ball_tracking_metrics(
        eval_hist, occluder_x=occ_x, capture_radius=args.capture_radius
    )
    stop_hist, stop_metrics = _rollout_baseline(
        "stop", args.eval_steps, args.dt, occ_x, args.max_speed, args.capture_radius, eval_seed
    )
    _, coast_metrics = _rollout_baseline(
        "coast", args.eval_steps, args.dt, occ_x, args.max_speed, args.capture_radius, eval_seed
    )

    summary = {
        "pcn_tracker": metrics,
        "reactive_stop_baseline": stop_metrics,
        "reactive_coast_baseline": coast_metrics,
        "config": vars(args),
    }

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

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    result = run_experiment(parse_args())
    print(json.dumps(result, indent=2))
