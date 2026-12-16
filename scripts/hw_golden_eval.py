"""Run the bit-exact golden model (neurons/hw/golden.py) as the controller in the environment.

The golden model does all of the chip's work: OBSERVE (incremental filtering), PLAN (fixed-point MPPI) and the
commit step. On the first episode it also runs the float model (exact tanh/sigmoid, fp32) on the same
observations and actions and reports how far the golden latent state drifts from it.

Usage:
  python3 scripts/hw_golden_eval.py --ckpt outputs/wm_chip_v2/ckpt/<run>.pt --samples 128 --episodes 10
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from neurons.hw import golden as G  # noqa: E402
from neurons.wm.control import run_episode  # noqa: E402
from neurons.wm.datasets import DMC_SPECS  # noqa: E402


def float_model(ck, dev):
    from hw_chip_rl import ChipFlatGRU
    wm = ChipFlatGRU(1, 15, 6).to(dev)
    wm.load_state_dict(ck["wm"])
    rh = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
    rh.load_state_dict(ck["rhead"])
    v = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)).to(dev)
    v.load_state_dict({k[2:]: t for k, t in ck["v"].items()})
    return wm, rh, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=10_000)
    ap.add_argument("--sample-elite", action="store_true", help="training-mode action pick")
    ap.add_argument("--domain", default="walker")
    ap.add_argument("--task", default="stand")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=dev)
    S = DMC_SPECS[args.domain]
    gw = G.GoldenWM.from_ckpt(ck, dev, gamma=0.99, r_max=float(S["rep"]))
    pl = G.GoldenPlanner(gw, horizon=args.horizon, n_samples=args.samples, iters=args.iters, seed=0)
    pl.sample_elite = args.sample_elite
    pl.use_graph = True                                  # bit-identical to eager, much faster
    fwm, frh, fv = float_model(ck, dev)
    nz = {k: t.to(dev) for k, t in ck["nz"].items()}
    zs = {k: t.to(dev) for k, t in ck["zstat"].items()}

    drift = []
    st = {"xf": None, "track": False}

    def ctrl(kind, x):
        if kind == "reset":
            pl.reset()
            st["xf"] = fwm.init_state(1, dev)
        elif kind == "observe":
            pl.observe(np.asarray(x, np.float64))
            if st["track"]:
                with torch.no_grad():
                    on = (torch.as_tensor(x, dtype=torch.float32, device=dev).view(1, 1, 15) - nz["mu"]) / nz["sd"]
                    st["xf"], _ = fwm.assimilate(st["xf"], on, torch.ones(1, 1, device=dev))
                    xf, xg = st["xf"]["x"].double(), pl.x.float()
                    rf = float(frh(st["xf"]["x"]))
                    vf = float(fv((st["xf"]["x"] - zs["mu"]) / zs["sd"]))
                    rg = float(gw.reward(pl.x).float())
                    vg = float(gw.value(pl.x).float())
                    drift.append({"x_rel": float((xg - xf).norm() / xf.norm().clamp_min(1e-9)),
                                  "r_f": rf, "r_g": rg, "v_f": vf, "v_g": vg})
        elif kind == "act":
            a = pl.act()
            return (a.double() / 2 ** G.Q_ACT).cpu().numpy()
        elif kind == "commit":
            aq = torch.as_tensor(np.floor(np.asarray(x, np.float64) * 2 ** G.Q_ACT + 0.5), dtype=torch.int64, device=dev)
            pl.commit(aq)
            if st["track"]:
                with torch.no_grad():
                    an = (torch.as_tensor(x, dtype=torch.float32, device=dev).view(1, -1) - nz["amu"]) / nz["asd"]
                    st["xf"], _ = fwm.evolve(st["xf"], an, 0.04)

    rets = []
    for i in range(args.episodes):
        st["track"] = i == 0
        t0 = time.time()
        r = run_episode(args.domain, ctrl, seed=args.seed0 + i, steps=250, nominal=True, task=args.task)
        rets.append(r["return"])
        line = f"episode {i}: return {r['return']:6.1f}  ({time.time() - t0:.0f}s)"
        if i == 0:
            xr = np.array([d["x_rel"] for d in drift])
            rf, rg = np.array([d["r_f"] for d in drift]), np.array([d["r_g"] for d in drift])
            vf, vg = np.array([d["v_f"] for d in drift]), np.array([d["v_g"] for d in drift])
            line += (f"  | golden vs float latent rel err: median {np.median(xr):.3f}, p90 {np.percentile(xr, 90):.3f}, "
                     f"max {xr.max():.3f}; reward corr {np.corrcoef(rf, rg)[0, 1]:.3f}, value corr {np.corrcoef(vf, vg)[0, 1]:.3f}")
        print(line, flush=True)
    print(f"golden N {args.samples} x {args.iters}: return {np.mean(rets):6.1f} ± {np.std(rets):5.1f}  "
          f"{[round(x) for x in rets]}  accumulator saturations: {G.STATS['acc_sat']}", flush=True)
    out = ROOT / "outputs" / "wm_chip_v2" / f"golden_eval{args.tag}.json"
    out.write_text(json.dumps({"args": vars(args), "returns": rets, "drift_ep0": drift, "acc_sat": G.STATS["acc_sat"]}, indent=1))


if __name__ == "__main__":
    main()
