#!/usr/bin/env python3
"""CLI runner for Benchmark 2: Partially Observed Lorenz-63."""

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

from neurons.benchmarks import PartiallyObservedLorenz
from neurons.learners import LocalTBPTTConfig, LocalTBPTTLearner
from neurons.metrics import compute_lorenz_metrics, plot_lorenz_diagnostics
from neurons.model import HierarchicalPCNet, NetworkConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Benchmark 2: Partially Observed Lorenz-63")
    p.add_argument("--num-steps", type=int, default=8000)
    p.add_argument("--eval-steps", type=int, default=3000)
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--noise-std", type=float, default=0.0)
    p.add_argument("--x1-dim", type=int, default=24)
    p.add_argument("--x2-dim", type=int, default=12)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--integrator", type=str, default="rk4", choices=["euler", "heun", "rk4"])
    p.add_argument("--dt-scale1", type=float, default=5.0)
    p.add_argument("--dt-scale2", type=float, default=5.0)
    p.add_argument("--leak1", type=float, default=5.0)
    p.add_argument("--leak2", type=float, default=5.0)
    p.add_argument(
        "--top-down-mode",
        type=str,
        default="none",
        choices=["none", "pred", "error", "pc_relax"],
    )
    p.add_argument("--top-down-strength", type=float, default=1.0)
    p.add_argument("--l2-horizon", type=int, default=1)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--lr1", type=float, default=3e-3)
    p.add_argument("--lr2", type=float, default=3e-3)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/lorenz")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def run_experiment(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    bench = PartiallyObservedLorenz(
        num_steps=args.num_steps,
        dt=args.dt,
        obs_dims=(0,),
        noise_std=args.noise_std,
        seed=args.seed,
    )

    net_cfg = NetworkConfig(
        input_dim=bench.input_dim,
        x1_dim=args.x1_dim,
        x2_dim=args.x2_dim,
        f1_hidden_dim=args.hidden_dim,
        f2_hidden_dim=args.hidden_dim,
        integrator=args.integrator,
        dt_scale1=args.dt_scale1,
        dt_scale2=args.dt_scale2,
        leak1=args.leak1,
        leak2=args.leak2,
        layer2_causal=True,
        layer2_horizon=args.l2_horizon,
        top_down_mode=args.top_down_mode,
        top_down_strength=args.top_down_strength,
    )
    model = HierarchicalPCNet(net_cfg).to(device)
    learner = LocalTBPTTLearner(
        model,
        LocalTBPTTConfig(
            truncation_k=args.k,
            lr1=args.lr1,
            lr2=args.lr2,
            grad_clip=args.grad_clip,
        ),
    )
    learner.reset(batch_size=1, device=device)

    n = len(bench)
    history = {
        "t": np.empty(n, dtype=np.float64),
        "u_t": np.empty((n, bench.input_dim), dtype=np.float32),
        "u_next": np.empty((n, bench.input_dim), dtype=np.float32),
        "u_pred": np.empty((n, bench.input_dim), dtype=np.float32),
        "hidden": np.empty((n, 3), dtype=np.float32),
        "e1": np.empty(n, dtype=np.float64),
        "e2": np.empty(n, dtype=np.float64),
        "x1": np.empty((n, args.x1_dim), dtype=np.float32),
        "x2": np.empty((n, args.x2_dim), dtype=np.float32),
        "dx1_norm": np.empty(n, dtype=np.float64),
        "dx2_norm": np.empty(n, dtype=np.float64),
        "x1_norm": np.empty(n, dtype=np.float64),
        "x2_norm": np.empty(n, dtype=np.float64),
    }

    for sample in bench:
        rec = learner.step(sample.u_t, sample.u_next, sample.dt)
        i = sample.step
        history["t"][i] = sample.t
        history["u_t"][i] = sample.u_t.numpy()
        history["u_next"][i] = sample.u_next.numpy()
        history["u_pred"][i] = rec.u_pred[0].numpy()
        assert sample.hidden_state is not None
        history["hidden"][i] = sample.hidden_state.numpy()
        history["e1"][i] = rec.e1
        history["e2"][i] = rec.e2
        history["x1"][i] = rec.x1[0].numpy()
        history["x2"][i] = rec.x2[0].numpy()
        history["dx1_norm"][i] = rec.dx1_norm
        history["dx2_norm"][i] = rec.dx2_norm
        history["x1_norm"][i] = rec.x1_norm
        history["x2_norm"][i] = rec.x2_norm

    learner.flush()

    # Frozen-weight evaluation on an unseen Lorenz trajectory (seed + 1000)
    eval_bench = PartiallyObservedLorenz(
        num_steps=args.eval_steps,
        dt=args.dt,
        obs_dims=(0,),
        noise_std=args.noise_std,
        seed=args.seed + 1000,
    )
    ne = len(eval_bench)
    eval_hist = {
        "t": np.empty(ne, dtype=np.float64),
        "u_t": np.empty((ne, eval_bench.input_dim), dtype=np.float32),
        "u_next": np.empty((ne, eval_bench.input_dim), dtype=np.float32),
        "hidden": np.empty((ne, 3), dtype=np.float32),
        "e1": np.empty(ne, dtype=np.float64),
        "x1": np.empty((ne, args.x1_dim), dtype=np.float32),
        "x2": np.empty((ne, args.x2_dim), dtype=np.float32),
        "dx1_norm": np.empty(ne, dtype=np.float64),
        "dx2_norm": np.empty(ne, dtype=np.float64),
        "x1_norm": np.empty(ne, dtype=np.float64),
        "x2_norm": np.empty(ne, dtype=np.float64),
    }
    ev_state = model.init_state(batch_size=1, device=device)
    with torch.no_grad():
        for sample in eval_bench:
            i = sample.step
            u_b = sample.u_t.unsqueeze(0).to(device)
            u_nb = sample.u_next.unsqueeze(0).to(device)
            ev_state, out = model.step(ev_state, u_b, sample.dt)
            eval_hist["t"][i] = sample.t
            eval_hist["u_t"][i] = sample.u_t.numpy()
            eval_hist["u_next"][i] = sample.u_next.numpy()
            assert sample.hidden_state is not None
            eval_hist["hidden"][i] = sample.hidden_state.numpy()
            eval_hist["e1"][i] = float(((out.u_pred - u_nb) ** 2).mean().item())
            eval_hist["x1"][i] = ev_state.x1[0].cpu().numpy()
            eval_hist["x2"][i] = ev_state.x2[0].cpu().numpy()
            eval_hist["dx1_norm"][i] = float(out.dx1_dt.norm(dim=-1).mean().item())
            eval_hist["dx2_norm"][i] = float(out.dx2_dt.norm(dim=-1).mean().item())
            eval_hist["x1_norm"][i] = float(ev_state.x1.norm(dim=-1).mean().item())
            eval_hist["x2_norm"][i] = float(ev_state.x2.norm(dim=-1).mean().item())

    metrics = compute_lorenz_metrics(
        history,
        dt=args.dt,
        layer2_horizon=args.l2_horizon,
        eval_history=eval_hist,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {k: v for k, v in metrics.items() if not k.startswith("_")}
    summary["config"] = {
        "num_steps": args.num_steps,
        "dt": args.dt,
        "noise_std": args.noise_std,
        "x1_dim": args.x1_dim,
        "x2_dim": args.x2_dim,
        "hidden_dim": args.hidden_dim,
        "integrator": args.integrator,
        "dt_scale1": args.dt_scale1,
        "dt_scale2": args.dt_scale2,
        "leak1": args.leak1,
        "leak2": args.leak2,
        "top_down_mode": args.top_down_mode,
        "top_down_strength": args.top_down_strength,
        "layer2_horizon": args.l2_horizon,
        "k": args.k,
        "lr1": args.lr1,
        "lr2": args.lr2,
        "seed": args.seed,
        "device": str(device),
    }

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if not args.no_plot:
        plot_path = plot_lorenz_diagnostics(
            history,
            metrics,
            dt=args.dt,
            output_path=out_dir / "diagnostics.png",
        )
        summary["plot_path"] = str(plot_path)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_experiment(parse_args())
