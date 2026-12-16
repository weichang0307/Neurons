#!/usr/bin/env python3
"""Train and evaluate 3-Layer PCN (BPTT) + 25-param Linear(x3) on Occluded 1v1 Pong."""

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

from neurons.benchmarks.pong import OccludedPongEnv, PongPaddleAI, compute_pong_metrics
from neurons.control import LinearActionX3, PongPCNAgent, PongPCNConfig
from neurons.deep_model import DeepHierarchicalPCNet, DeepNetworkConfig
from neurons.metrics import linear_state_probe


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train 3-Layer PCN (BPTT) to play Occluded 1v1 Pong")
    p.add_argument("--clear-steps", type=int, default=24000)
    p.add_argument("--occ-steps", type=int, default=0)
    p.add_argument("--eval-steps", type=int, default=4000)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--occ-half-width", type=float, default=0.45)
    p.add_argument("--paddle-half-h", type=float, default=0.18)
    p.add_argument("--max-speed", type=float, default=1.6)
    p.add_argument("--spar-speed", type=float, default=1.45, help="Sparring AI speed during training")
    p.add_argument("--boss-speed", type=float, default=1.35, help="Full-vision AI speed for Boss Match")
    p.add_argument("--dims", type=int, nargs=3, default=[24, 24, 24])
    p.add_argument("--hiddens", type=int, nargs=3, default=[64, 64, 64])
    p.add_argument("--horizons", type=int, nargs=3, default=[1, 1, 1])
    p.add_argument("--motor-k", type=int, default=8)
    p.add_argument("--motor-layer", type=int, default=-1, help="-1 for Linear(x3), 0 for Linear(x1)")
    p.add_argument("--practice-wall", action="store_true", help="Keep ball rallying off back walls during clear training")
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--lr-decay", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/pong_zeroshot_24k")
    p.add_argument("--save-checkpoint", type=str, default="", help="Optional path to save trained model weights (.pt)")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def _eval_pcn_match(
    agent: PongPCNAgent,
    num_steps: int,
    dt: float,
    occ_x: tuple[float, float],
    paddle_half_h: float,
    max_speed: float,
    opp_mode: str,
    opp_speed: float,
    seed: int,
    dims: tuple[int, int, int],
) -> tuple[dict[str, np.ndarray], dict]:
    env = OccludedPongEnv(
        num_steps=num_steps,
        dt=dt,
        occluder_x=occ_x,
        paddle_half_h=paddle_half_h,
        max_paddle_speed=max_speed,
        opp_mode=opp_mode,
        opp_speed=opp_speed,
        seed=seed,
    )
    sample = env.reset()
    agent.reset(init_y=float(sample.pcn_y.item()))

    hist = {
        "t": np.empty(num_steps, dtype=np.float64),
        "ball_next": np.empty((num_steps, 2), dtype=np.float32),
        "ball_vel": np.empty((num_steps, 2), dtype=np.float32),
        "ball_pred": np.empty((num_steps, 2), dtype=np.float32),
        "pcn_y": np.empty(num_steps, dtype=np.float32),
        "opp_y": np.empty(num_steps, dtype=np.float32),
        "action": np.empty(num_steps, dtype=np.float32),
        "observed": np.empty(num_steps, dtype=bool),
        "next_observed": np.empty(num_steps, dtype=bool),
        "pcn_hit": np.empty(num_steps, dtype=bool),
        "opp_hit": np.empty(num_steps, dtype=bool),
        "scored_pcn": np.empty(num_steps, dtype=bool),
        "scored_opp": np.empty(num_steps, dtype=bool),
        "rally_len": np.empty(num_steps, dtype=np.int32),
        "x1": np.empty((num_steps, dims[0]), dtype=np.float32),
        "x2": np.empty((num_steps, dims[1]), dtype=np.float32),
        "x3": np.empty((num_steps, dims[2]), dtype=np.float32),
    }

    while sample is not None:
        i = sample.step
        act = agent.act(sample, train=False)
        sample, info = env.step(act)
        rec = agent.observe(info, train=False)

        hist["t"][i] = info.t
        hist["ball_next"][i] = info.ball_next_true[0].numpy()
        hist["ball_vel"][i] = info.ball_vel_next[0].numpy()
        hist["ball_pred"][i] = rec.ball_pred[0].numpy()
        hist["pcn_y"][i] = float(info.pcn_y_next.item())
        hist["opp_y"][i] = float(info.opp_y_next.item())
        hist["action"][i] = float(info.action.item())
        hist["observed"][i] = info.observed
        hist["next_observed"][i] = info.next_observed
        hist["pcn_hit"][i] = info.pcn_hit
        hist["opp_hit"][i] = info.opp_hit
        hist["scored_pcn"][i] = info.scored_by == "pcn"
        hist["scored_opp"][i] = info.scored_by == "opp"
        hist["rally_len"][i] = info.rally_len
        hist["x1"][i] = rec.states[0][0].numpy()
        hist["x2"][i] = rec.states[1][0].numpy()
        hist["x3"][i] = rec.states[2][0].numpy()

    return hist, compute_pong_metrics(hist)


def _eval_ai_baseline_match(
    right_mode: str,
    num_steps: int,
    dt: float,
    occ_x: tuple[float, float],
    paddle_half_h: float,
    max_speed: float,
    opp_mode: str,
    opp_speed: float,
    seed: int,
) -> dict:
    env = OccludedPongEnv(
        num_steps=num_steps,
        dt=dt,
        occluder_x=occ_x,
        paddle_half_h=paddle_half_h,
        max_paddle_speed=max_speed,
        opp_mode=opp_mode,
        opp_speed=opp_speed,
        seed=seed,
    )
    right_ai = PongPaddleAI(mode=right_mode, max_speed=max_speed)
    sample = env.reset()
    right_ai.reset()

    hist = {
        "ball_next": np.empty((num_steps, 2), dtype=np.float32),
        "pcn_y": np.empty(num_steps, dtype=np.float32),
        "action": np.empty(num_steps, dtype=np.float32),
        "next_observed": np.empty(num_steps, dtype=bool),
        "pcn_hit": np.empty(num_steps, dtype=bool),
        "opp_hit": np.empty(num_steps, dtype=bool),
        "scored_pcn": np.empty(num_steps, dtype=bool),
        "scored_opp": np.empty(num_steps, dtype=bool),
        "rally_len": np.empty(num_steps, dtype=np.int32),
    }
    while sample is not None:
        i = sample.step
        act = right_ai.act(sample.ball_obs, sample.ball_true, sample.pcn_y, dt=sample.dt, observed=sample.observed)
        sample, info = env.step(act)
        if info.scored_by is not None:
            right_ai.reset()
        hist["ball_next"][i] = info.ball_next_true[0].numpy()
        hist["pcn_y"][i] = float(info.pcn_y_next.item())
        hist["action"][i] = float(info.action.item())
        hist["next_observed"][i] = info.next_observed
        hist["pcn_hit"][i] = info.pcn_hit
        hist["opp_hit"][i] = info.opp_hit
        hist["scored_pcn"][i] = info.scored_by == "pcn"
        hist["scored_opp"][i] = info.scored_by == "opp"
        hist["rally_len"][i] = info.rally_len
    return compute_pong_metrics(hist)


def _plot_pong_losses(
    train_hist: dict[str, np.ndarray],
    stage_split_t: float | None,
    out_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = train_hist["t"]
    win = max(50, len(t) // 100)
    k = np.ones(win, dtype=np.float64) / win
    ts = t[win - 1 :]
    sm = lambda a: np.convolve(a, k, mode="valid")

    fig, axes = plt.subplots(3, 1, figsize=(13, 10.0), sharex=True, constrained_layout=True)

    ax = axes[0]
    ax.plot(ts, sm(train_hist["e1"]), color="#1f77b4", lw=1.8, label="e1 (Layer 1 sensory MSE)")
    ax.plot(ts, sm(train_hist["e2"]), color="#2ca02c", lw=1.8, label="e2 (Layer 2 -> x1 MSE)")
    ax.plot(ts, sm(train_hist["e3"]), color="#9467bd", lw=1.8, label="e3 (Layer 3 -> x2 MSE)")
    if stage_split_t is not None:
        ax.axvline(stage_split_t, color="#333333", ls="--", lw=1.3)
    ax.set_yscale("log")
    ax.set_ylabel("PCN MSE (log)")
    ax.set_title("Local Predictive Coding Losses Across Layers 1 → 2 → 3 (Occluded Pong)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=3, fontsize=9)

    ax = axes[1]
    ax.plot(ts, sm(train_hist["y_err"]), color="#d62728", lw=1.9, label="Online |y_paddle - y_ball|")
    ax.axhline(0.18, color="#2ca02c", ls=":", lw=1.2, label="Paddle half-height = 0.18")
    if stage_split_t is not None:
        ax.axvline(stage_split_t, color="#333333", ls="--", lw=1.3)
    ax.set_yscale("log")
    ax.set_ylabel("Vertical Alignment Error (log)")
    ax.set_title("Online Pong Paddle Alignment Error |y_pcn - y_ball|")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)

    ax = axes[2]
    ax.plot(t, train_hist["lr"] * 1e3, color="#555555", lw=1.8, label="Adam LR (×10⁻³)")
    if stage_split_t is not None:
        ax.axvline(stage_split_t, color="#333333", ls="--", lw=1.3)
    ax.set_xlabel("Online Training Time (s)")
    ax.set_ylabel("LR (×10⁻³)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=9)

    fig.suptitle("3-Layer PCN (24-24-24, BPTT) + 25-param Linear(x3) — Occluded Pong Training Curves", fontsize=13.5, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_experiment(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    occ_x = (-args.occ_half_width, args.occ_half_width)
    dims = tuple(args.dims)

    pcn = DeepHierarchicalPCNet(
        DeepNetworkConfig(
            input_dim=3,
            layer_dims=dims,
            hidden_dims=tuple(args.hiddens),
            dt_scales=(1.0, 1.0, 1.0),
            leaks=(0.0, 0.0, 0.0),
            horizons=tuple(args.horizons),
            max_sub_dt=None,
            top_down_mode="pred",
            top_down_strengths=(1.0, 1.0),
            observe_then_evolve=True,
            upper_coast_on_occlude=False,
        )
    )
    motor = LinearActionX3(x3_dim=dims[2], action_dim=1)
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
    train_hist = {
        "t": np.empty(n_tot, dtype=np.float64),
        "e1": np.empty(n_tot, dtype=np.float64),
        "e2": np.empty(n_tot, dtype=np.float64),
        "e3": np.empty(n_tot, dtype=np.float64),
        "y_err": np.empty(n_tot, dtype=np.float64),
        "lr": np.empty(n_tot, dtype=np.float64),
    }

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

    t0 = time.perf_counter()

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
            rec = agent.observe(info, train=True)
            train_hist["t"][g_idx] = g_idx * args.dt
            train_hist["e1"][g_idx] = rec.pcn_errors[0]
            train_hist["e2"][g_idx] = rec.pcn_errors[1]
            train_hist["e3"][g_idx] = rec.pcn_errors[2]
            train_hist["y_err"][g_idx] = abs(float(info.pcn_y_next.item()) - float(info.ball_next_true[0, 1].item()))
            train_hist["lr"][g_idx] = float(agent.motor_opt.param_groups[0]["lr"])
            g_idx += 1
        agent.flush()

    if n_clear > 0:
        _run_stage(n_clear, (10.0, 10.0), args.seed + 100, practice_wall=args.practice_wall)
    if n_occ > 0:
        _run_stage(n_occ, occ_x, args.seed + 200, practice_wall=False)
    train_seconds = float(time.perf_counter() - t0)

    if args.save_checkpoint:
        ckpt_path = Path(args.save_checkpoint)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "pcn_config": pcn.config.__dict__,
                "pcn_state_dict": pcn.state_dict(),
                "motor_state_dict": motor.state_dict(),
                "motor_layer": args.motor_layer,
                "max_speed": args.max_speed,
                "paddle_half_h": args.paddle_half_h,
                "occ_half_width": args.occ_half_width,
                "dt": args.dt,
            },
            ckpt_path,
        )

    eval_seed = args.seed + 1000
    # Match 1: Fair symmetric match — both PCN and Reactive AI are blind in [-0.45, +0.45], same speed 1.6
    sym_hist, pcn_vs_reactive = _eval_pcn_match(
        agent, args.eval_steps, args.dt, occ_x, args.paddle_half_h, args.max_speed,
        opp_mode="reactive", opp_speed=args.max_speed, seed=eval_seed, dims=dims,
    )
    # Match 2: Boss match — blind PCN vs Full-Vision AI (no blind spot!)
    _, pcn_vs_full_vision = _eval_pcn_match(
        agent, args.eval_steps, args.dt, occ_x, args.paddle_half_h, args.max_speed,
        opp_mode="full_vision", opp_speed=args.boss_speed, seed=eval_seed + 1, dims=dims,
    )
    # Reference baselines on identical seeds
    reactive_vs_reactive = _eval_ai_baseline_match(
        "reactive", args.eval_steps, args.dt, occ_x, args.paddle_half_h, args.max_speed,
        opp_mode="reactive", opp_speed=args.max_speed, seed=eval_seed,
    )
    coast_vs_reactive = _eval_ai_baseline_match(
        "coast", args.eval_steps, args.dt, occ_x, args.paddle_half_h, args.max_speed,
        opp_mode="reactive", opp_speed=args.max_speed, seed=eval_seed,
    )
    reactive_vs_full_vision = _eval_ai_baseline_match(
        "reactive", args.eval_steps, args.dt, occ_x, args.paddle_half_h, args.max_speed,
        opp_mode="full_vision", opp_speed=args.boss_speed, seed=eval_seed + 1,
    )

    # Probe what x1, x2, x3 encode strictly inside the opaque curtain during Match 1
    occ_m = ~sym_hist["next_observed"]
    targets_occ = np.hstack(
        [sym_hist["ball_next"][occ_m], sym_hist["ball_vel"][occ_m], sym_hist["pcn_y"][occ_m, None], sym_hist["opp_y"][occ_m, None]]
    )
    probe_names = ("bx", "by", "vx", "vy", "pcn_y", "opp_y")
    layer_probes = {}
    for key in ("x1", "x2", "x3"):
        r2, _, _ = linear_state_probe(sym_hist[key][occ_m], targets_occ, reg=1.0)
        layer_probes[key] = {name: float(r2[j]) for j, name in enumerate(probe_names)}

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "pcn_vs_reactive_symmetric": pcn_vs_reactive,
        "reactive_vs_reactive_baseline": reactive_vs_reactive,
        "coast_vs_reactive_baseline": coast_vs_reactive,
        "pcn_vs_full_vision_boss": pcn_vs_full_vision,
        "reactive_vs_full_vision_baseline": reactive_vs_full_vision,
        "occluded_layer_r2": layer_probes,
        "train_wall_seconds": train_seconds,
        "config": vars(args),
    }

    if not args.no_plot:
        split_t = (n_clear * args.dt) if (n_clear > 0 and n_occ > 0) else None
        loss_path = _plot_pong_losses(train_hist, split_t, out_dir / "loss_curves.png")
        summary["loss_plot_path"] = str(loss_path)

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_experiment(parse_args()), indent=2))
