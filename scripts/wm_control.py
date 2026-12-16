#!/usr/bin/env python3
"""Model-based control with learned world models (MPPI), compared with simple references.

    MUJOCO_GL=egl python scripts/wm_control.py --domain pendulum --episodes 6

Controllers:
    random        smooth random actions (same OU process as the dataset)
    agent         pretrained TD-MPC2 policy prior (trained on nominal physics; reference only)
    <WM name>     MPPI with that world model + the shared learned reward model
World models are trained with the benchmark protocol (seed 0) and cached in outputs/wm_suite_v2/ckpt/.
Every controller sees the same per-episode hidden physics (same seeds).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from neurons.wm.control import OnlineLearner, WMPlanner, refilter, run_episode, train_reward_model  # noqa: E402
from neurons.wm.datasets import load_dataset  # noqa: E402
from neurons.wm.models import build_model  # noqa: E402
from neurons.wm.protocol import train_model  # noqa: E402
from neurons.wm.tdmpc2_policy import flat_obs, load_agents  # noqa: E402

OUT = ROOT / "outputs" / "wm_suite_v2"
HORIZON = {"pendulum": 25, "cartpole": 40, "acrobot": 40, "reacher": 20, "cheetah": 30, "walker": 20, "quadruped": 25}


def get_model(name, d, dev, steps=1500):
    ck = OUT / "ckpt" / f"{d['name']}__{name}__s0.pt"
    model = build_model(name, d["K"], d["D"], d["A"], d["dt"])
    if ck.exists():
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        return model.to(dev).eval()
    torch.manual_seed(0)
    info = train_model(model, d, dev, steps=steps, bs=512, seed=0, val_every=250)
    print(f"  trained {name}: best_it {info.get('best_it')} val {info.get('best_val', float('nan')):.4f} ({info['train_s']:.0f}s)", flush=True)
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ck)
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="")
    ap.add_argument("--domain", default="pendulum")
    ap.add_argument("--models", default="Flat-GRU,Slot-RepoPCN")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--horizon", type=int, default=0)
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--ood", action="store_true")
    ap.add_argument("--controllers", default="random,agent,models")
    ap.add_argument("--online", default="off", help="off | on | both: keep training the world model while acting")
    ap.add_argument("--online-every", type=int, default=10)
    ap.add_argument("--online-steps", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--nominal", action="store_true", help="standard physics (no randomization)")
    args = ap.parse_args()
    dev = torch.device("cuda")
    d = load_dataset(f"dmc_{args.domain}")
    H = args.horizon or HORIZON[args.domain]
    from neurons.wm.datasets import DMC_SPECS
    task = args.task or DMC_SPECS[args.domain]["task"]
    rkey = "reward" if task == DMC_SPECS[args.domain]["task"] else f"reward_{task}"
    rm, r2 = train_reward_model(d, dev, key=rkey)
    print(f"reward model test R2 {r2:.3f}", flush=True)

    ctrls = {}
    want = args.controllers.split(",")
    if "random" in want:
        st = {}

        def random_ctrl(kind, x, st=st):
            if kind == "reset":
                st["rng"] = np.random.default_rng(0)
                st["a"] = np.zeros(d["A"])
            elif kind == "act":
                st["a"] = np.clip(0.9 * st["a"] + math.sqrt(1 - 0.81) * 0.5 * st["rng"].standard_normal(d["A"]) * 1.5, -1, 1)
                return st["a"]
        ctrls["random"] = random_ctrl
    if "agent" in want:
        name, pol = [x for x in load_agents(args.domain) if x[0].startswith(f"{args.domain}-{task}-")][0]

        def agent_ctrl(kind, x, pol=pol):
            if kind == "act":
                return pol.act(flat_obs(x.observation))
        ctrls[f"agent ({name})"] = agent_ctrl
    if "models" in want:
        modes = {"off": [False], "on": [True], "both": [False, True]}[args.online]
        for nm in args.models.split(","):
            for online in modes:
                model = get_model(nm, d, dev)                     # fresh copy of the offline-trained weights
                pl = WMPlanner(model, rm, d, dev, horizon=H, n_samples=args.samples, iters=args.iters)
                ln = OnlineLearner(model, d, dev) if online else None
                hist = {"o": [], "a": [], "loss": []}

                def wm_ctrl(kind, x, pl=pl, ln=ln, hist=hist):
                    if kind == "reset":
                        if ln is not None and len(hist["o"]) > ln.L:       # finished episode -> experience buffer
                            ln.episodes.append(ln.norm(hist["o"], hist["a"]))
                        hist["o"], hist["a"] = [], []
                        pl.reset()
                    elif kind == "observe":
                        hist["o"].append(x)
                        pl.observe(x)
                    elif kind == "act":
                        return pl.act()
                    elif kind == "commit":
                        hist["a"].append(np.asarray(x, np.float32))
                        pl.commit(x)
                        if ln is not None and len(hist["a"]) % args.online_every == 0:
                            cur = ln.norm(hist["o"], hist["a"]) if len(hist["o"]) > ln.L else None
                            hist["loss"].append(ln.update(cur, args.online_steps))
                            refilter(pl, hist["o"], hist["a"])
                ctrls[f"MPPI + {nm}" + (" + online" if online else "")] = wm_ctrl

    results = {}
    for cname, c in ctrls.items():
        rets, t0 = [], time.time()
        for ep in range(args.episodes):
            r = run_episode(args.domain, c, seed=ep, steps=args.steps, ood=args.ood, task=task, nominal=args.nominal)
            rets.append(r["return"])
        results[cname] = rets
        print(f"{cname:<32} return {np.mean(rets):7.1f} ± {np.std(rets):5.1f}  per-episode {[round(x) for x in rets]}  "
              f"({(time.time()-t0)/args.episodes:.0f}s/episode)", flush=True)
    path = OUT / f"control_{args.domain}_{task}{'_ood' if args.ood else ''}{args.tag}.json"
    path.write_text(json.dumps({"domain": args.domain, "horizon": H, "steps": args.steps, "reward_r2": r2,
                                "max_return": 2 * args.steps, "results": results}, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
