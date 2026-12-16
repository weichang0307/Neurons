#!/usr/bin/env python3
"""Run 3-Layer PCN (x1 -> x2 -> x3) on Benchmark 4 (Occluded Bouncing Balls)."""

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
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from neurons.learners import DeepLocalTBPTTConfig, DeepLocalTBPTTLearner
from neurons.metrics import compute_bouncing_ball_metrics, linear_state_probe


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 3-Layer PCN on Benchmark 4 (Occluded Bouncing Balls)")
    p.add_argument("--pretrain-steps", type=int, default=0)
    p.add_argument("--num-steps", type=int, default=8000)
    p.add_argument("--eval-steps", type=int, default=2500)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--occ-half-width", type=float, default=0.45)
    p.add_argument("--dims", type=int, nargs=3, default=[24, 24, 24])
    p.add_argument("--hiddens", type=int, nargs=3, default=[64, 64, 64])
    p.add_argument("--dt-scales", type=float, nargs=3, default=[1.0, 1.0, 0.5])
    p.add_argument("--leaks", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    p.add_argument("--horizons", type=int, nargs=3, default=[1, 5, 15])
    p.add_argument("--top-down-mode", type=str, default="pred", choices=["none", "pred", "error", "pc_relax"])
    p.add_argument("--alphas", type=float, nargs=2, default=[1.0, 1.0])
    p.add_argument("--upper-coast-on-occlude", action="store_true")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/bb_3layer_open")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def plot_3layer_bb(eval_hist: dict, summary: dict, occ_x: tuple[float, float], out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = 150
    u_true = eval_hist["true_u_next"][b:]
    u_pred = eval_hist["u_pred"][b:]
    occ_lo, occ_hi = occ_x

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)

    # 1. 2D Arena path
    ax = axes[0]
    w = min(220, len(u_true))
    ax.axvspan(occ_lo, occ_hi, color="gray", alpha=0.35, label="Occluder")
    ax.plot(u_true[:w, 0], u_true[:w, 1], color="#1f77b4", lw=1.6, label="True Ball")
    ax.plot(u_pred[:w, 0], u_pred[:w, 1], color="#ff7f0e", lw=1.3, ls="--", label="Pred g1(x1)")
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.set_title(
        f"3L ({summary['config']['top_down_mode']}) — Occ: {summary['occluded_skill']:.1%}, Re-em: {summary['reemergence_skill']:.1%}"
    )
    ax.legend(loc="upper right", fontsize=8)

    # 2. Blind-spot memory R^2 across ALL 3 LAYERS (x1, x2, x3)
    ax = axes[1]
    keys = ["x", "y", "vx", "vy"]
    idx = np.arange(len(keys))
    v1 = [summary["x1_occ_memory_r2"][k] for k in keys]
    v2 = [summary["x2_occ_memory_r2"][k] for k in keys]
    v3 = [summary["x3_occ_memory_r2"][k] for k in keys]
    ax.bar(idx - 0.25, v1, width=0.24, color="#1f77b4", label="Layer 1 (x1)")
    ax.bar(idx, v2, width=0.24, color="#2ca02c", label="Layer 2 (x2)")
    ax.bar(idx + 0.25, v3, width=0.24, color="#9467bd", label="Layer 3 (x3)")
    ax.set_xticks(idx)
    ax.set_xticklabels(keys)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Held-Out Linear R² (Occluded Only)")
    ax.set_title("Blind-Spot Trajectory Memory Across Layers 1 → 2 → 3")
    ax.legend(fontsize=8)

    # 3. Relative state speeds across the 3 layers
    ax = axes[2]
    rv = summary["rel_velocities"]
    ax.bar(["Layer 1 (x1)", "Layer 2 (x2)", "Layer 3 (x3)"], [rv["x1"], rv["x2"], rv["x3"]], color=["#1f77b4", "#2ca02c", "#9467bd"])
    ax.set_ylabel("Mean ||dx/dt|| / ||x||")
    ax.set_title("Timescale Hierarchy (State Velocity)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_experiment(args: argparse.Namespace) -> dict:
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
        top_down_mode=args.top_down_mode,
        top_down_strengths=tuple(args.alphas),
        observe_then_evolve=True,
        upper_coast_on_occlude=args.upper_coast_on_occlude,
    )
    model = DeepHierarchicalPCNet(cfg)
    learner = DeepLocalTBPTTLearner(
        model,
        DeepLocalTBPTTConfig(truncation_k=args.k, lrs=(args.lr, args.lr, args.lr), grad_clip=1.0),
    )
    learner.reset(1)

    def _evaluate_frozen() -> tuple[dict, dict]:
        ev_bench = OccludedBouncingBalls(
            num_steps=args.eval_steps, dt=args.dt, occluder_x=occ_x, seed=args.seed + 1000
        )
        ne = len(ev_bench)
        d1, d2, d3 = args.dims
        ev_h = {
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
            "d1": np.empty(ne, dtype=np.float64),
            "d2": np.empty(ne, dtype=np.float64),
            "d3": np.empty(ne, dtype=np.float64),
            "n1": np.empty(ne, dtype=np.float64),
            "n2": np.empty(ne, dtype=np.float64),
            "n3": np.empty(ne, dtype=np.float64),
        }
        st = model.init_state(1)
        with torch.no_grad():
            for s in ev_bench:
                i = s.step
                st, out = model.step(st, s.u_t.unsqueeze(0), s.dt, observed=s.observed)
                ev_h["t"][i] = s.t
                ev_h["u_t"][i] = s.u_t.numpy()
                assert s.true_u_next is not None and s.hidden_state is not None
                ev_h["true_u_next"][i] = s.true_u_next.numpy()
                ev_h["u_pred"][i] = out.preds[0][0].numpy()
                ev_h["hidden"][i] = s.hidden_state.numpy()
                ev_h["observed"][i] = s.observed
                ev_h["next_observed"][i] = s.next_observed
                ev_h["x1"][i] = st.states[0][0].numpy()
                ev_h["x2"][i] = st.states[1][0].numpy()
                ev_h["x3"][i] = st.states[2][0].numpy()
                ev_h["d1"][i] = float(out.derivatives[0].norm(dim=-1).mean().item())
                ev_h["d2"][i] = float(out.derivatives[1].norm(dim=-1).mean().item())
                ev_h["d3"][i] = float(out.derivatives[2].norm(dim=-1).mean().item())
                ev_h["n1"][i] = float(st.states[0].norm(dim=-1).mean().item())
                ev_h["n2"][i] = float(st.states[1].norm(dim=-1).mean().item())
                ev_h["n3"][i] = float(st.states[2].norm(dim=-1).mean().item())
        s_out = compute_bouncing_ball_metrics(ev_h, occluder_x=occ_x)
        b = 150
        occ_m = ~ev_h["observed"][b:]
        r2_x3, _, _ = linear_state_probe(ev_h["x3"][b:][occ_m], ev_h["hidden"][b:][occ_m], split_frac=0.6, reg=1.0)
        all3 = np.hstack([ev_h["x1"][b:][occ_m], ev_h["x2"][b:][occ_m], ev_h["x3"][b:][occ_m]])
        r2_all3, _, _ = linear_state_probe(all3, ev_h["hidden"][b:][occ_m], split_frac=0.6, reg=1.0)
        s_out["x3_occ_memory_r2"] = {k: float(r2_x3[i]) for i, k in enumerate(["x", "y", "vx", "vy"])}
        s_out["all3_occ_memory_r2"] = {k: float(r2_all3[i]) for i, k in enumerate(["x", "y", "vx", "vy"])}
        s_out["rel_velocities"] = {
            "x1": float(np.mean(ev_h["d1"][b:] / (ev_h["n1"][b:] + 1e-6))),
            "x2": float(np.mean(ev_h["d2"][b:] / (ev_h["n2"][b:] + 1e-6))),
            "x3": float(np.mean(ev_h["d3"][b:] / (ev_h["n3"][b:] + 1e-6))),
        }
        return ev_h, s_out

    zero_shot_metrics: dict | None = None
    if args.pretrain_steps > 0:
        pre_bench = OccludedBouncingBalls(
            num_steps=args.pretrain_steps, dt=args.dt, occluder_x=(10.0, 10.0), seed=args.seed + 500
        )
        for s in pre_bench:
            learner.step(s.u_t, s.u_next, s.dt, observed=True, target_observed=True, train_upper=True)
        learner.flush()
        _, zero_shot_metrics = _evaluate_frozen()
        learner.reset(1)

    for s in tr_bench:
        learner.step(
            s.u_t,
            s.u_next,
            s.dt,
            observed=s.observed,
            target_observed=s.next_observed,
            train_upper=(s.observed if args.upper_coast_on_occlude else True),
        )
    learner.flush()

    ev, summary = _evaluate_frozen()
    if zero_shot_metrics is not None:
        summary["zero_shot_after_pretrain"] = zero_shot_metrics
    summary["config"] = vars(args)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if not args.no_plot:
        p = plot_3layer_bb(ev, summary, occ_x, out_dir / "diagnostics.png")
        summary["plot_path"] = str(p)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_experiment(parse_args())
