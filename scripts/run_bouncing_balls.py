#!/usr/bin/env python3
"""CLI runner for Benchmark 4: Occluded Bouncing Balls."""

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

from neurons.benchmarks import OccludedBouncingBalls
from neurons.learners import LocalTBPTTConfig, LocalTBPTTLearner
from neurons.metrics import compute_bouncing_ball_metrics, plot_bouncing_ball_diagnostics
from neurons.model import HierarchicalPCNet, NetworkConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Benchmark 4: Occluded Bouncing Balls")
    p.add_argument("--pretrain-steps", type=int, default=0)
    p.add_argument("--num-steps", type=int, default=8000)
    p.add_argument("--eval-steps", type=int, default=2500)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--occ-half-width", type=float, default=0.35)
    p.add_argument("--noise-std", type=float, default=0.0)
    p.add_argument("--x1-dim", type=int, default=24)
    p.add_argument("--x2-dim", type=int, default=24)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--dt-scale1", type=float, default=1.0)
    p.add_argument("--dt-scale2", type=float, default=1.0)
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
    p.add_argument("--l2-coast-on-occlude", action="store_true")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--lr1", type=float, default=3e-3)
    p.add_argument("--lr2", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/bouncing_balls")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def run_experiment(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    occ_x = (-args.occ_half_width, args.occ_half_width)
    tr_bench = OccludedBouncingBalls(
        num_steps=args.num_steps,
        dt=args.dt,
        occluder_x=occ_x,
        noise_std=args.noise_std,
        seed=args.seed,
    )
    cfg = NetworkConfig(
        input_dim=2,
        x1_dim=args.x1_dim,
        x2_dim=args.x2_dim,
        f1_hidden_dim=args.hidden_dim,
        f2_hidden_dim=args.hidden_dim,
        integrator="rk4",
        dt_scale1=args.dt_scale1,
        dt_scale2=args.dt_scale2,
        leak1=args.leak1,
        leak2=args.leak2,
        layer2_causal=True,
        layer2_horizon=args.l2_horizon,
        top_down_mode=args.top_down_mode,
        top_down_strength=args.top_down_strength,
        observe_then_evolve=True,
        layer2_coast_on_occlude=args.l2_coast_on_occlude,
    )
    model = HierarchicalPCNet(cfg)
    learner = LocalTBPTTLearner(
        model,
        LocalTBPTTConfig(truncation_k=args.k, lr1=args.lr1, lr2=args.lr2, grad_clip=1.0),
    )
    learner.reset(1)

    def _evaluate_frozen() -> tuple[dict, dict]:
        ev_bench = OccludedBouncingBalls(
            num_steps=args.eval_steps,
            dt=args.dt,
            occluder_x=occ_x,
            noise_std=args.noise_std,
            seed=args.seed + 1000,
        )
        ne = len(ev_bench)
        ev_h = {
            "t": np.empty(ne, dtype=np.float64),
            "u_t": np.empty((ne, 2), dtype=np.float32),
            "true_u_next": np.empty((ne, 2), dtype=np.float32),
            "u_pred": np.empty((ne, 2), dtype=np.float32),
            "hidden": np.empty((ne, 4), dtype=np.float32),
            "observed": np.empty(ne, dtype=bool),
            "next_observed": np.empty(ne, dtype=bool),
            "x1": np.empty((ne, args.x1_dim), dtype=np.float32),
            "x2": np.empty((ne, args.x2_dim), dtype=np.float32),
        }
        st = model.init_state(1)
        with torch.no_grad():
            for sample in ev_bench:
                i = sample.step
                st, out = model.step(st, sample.u_t.unsqueeze(0), sample.dt, observed=sample.observed)
                ev_h["t"][i] = sample.t
                ev_h["u_t"][i] = sample.u_t.numpy()
                assert sample.true_u_next is not None and sample.hidden_state is not None
                ev_h["true_u_next"][i] = sample.true_u_next.numpy()
                ev_h["u_pred"][i] = out.u_pred[0].numpy()
                ev_h["hidden"][i] = sample.hidden_state.numpy()
                ev_h["observed"][i] = sample.observed
                ev_h["next_observed"][i] = sample.next_observed
                ev_h["x1"][i] = st.x1[0].numpy()
                ev_h["x2"][i] = st.x2[0].numpy()
        return ev_h, compute_bouncing_ball_metrics(ev_h, occluder_x=occ_x)

    n_pre = int(args.pretrain_steps)
    n_occ = len(tr_bench)
    n_tot = n_pre + n_occ
    tr_hist = {
        "t": np.empty(n_tot, dtype=np.float64),
        "e1_true": np.empty(n_tot, dtype=np.float64),
        "e2": np.empty(n_tot, dtype=np.float64),
        "observed": np.empty(n_tot, dtype=bool),
    }

    zero_shot_metrics: dict | None = None
    if n_pre > 0:
        pre_bench = OccludedBouncingBalls(
            num_steps=n_pre,
            dt=args.dt,
            occluder_x=(10.0, 10.0),  # fully visible (no obstacle)
            noise_std=args.noise_std,
            seed=args.seed + 500,
        )
        for sample in pre_bench:
            i = sample.step
            rec = learner.step(
                sample.u_t,
                sample.u_next,
                sample.dt,
                observed=True,
                target_observed=True,
                train_layer2=True,
            )
            assert sample.true_u_next is not None
            tr_hist["t"][i] = sample.t
            tr_hist["e1_true"][i] = float(((rec.u_pred[0] - sample.true_u_next) ** 2).mean().item())
            tr_hist["e2"][i] = rec.e2
            tr_hist["observed"][i] = True
        learner.flush()
        _, zero_shot_metrics = _evaluate_frozen()
        learner.reset(1)

    t_offset = n_pre * args.dt
    for sample in tr_bench:
        i = n_pre + sample.step
        rec = learner.step(
            sample.u_t,
            sample.u_next,
            sample.dt,
            observed=sample.observed,
            target_observed=sample.next_observed,
            train_layer2=(sample.observed if args.l2_coast_on_occlude else True),
        )
        assert sample.true_u_next is not None
        tr_hist["t"][i] = t_offset + sample.t
        tr_hist["e1_true"][i] = float(((rec.u_pred[0] - sample.true_u_next) ** 2).mean().item())
        tr_hist["e2"][i] = rec.e2
        tr_hist["observed"][i] = sample.observed
    learner.flush()

    ev_hist, metrics = _evaluate_frozen()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(metrics)
    if zero_shot_metrics is not None:
        summary["zero_shot_after_pretrain"] = zero_shot_metrics
    summary["config"] = vars(args)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if not args.no_plot:
        plot_path = plot_bouncing_ball_diagnostics(
            tr_hist, ev_hist, metrics, output_path=out_dir / "diagnostics.png"
        )
        summary["plot_path"] = str(plot_path)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_experiment(parse_args())
