"""From-scratch RL with the bit-exact golden chip model (walker stand).

Chip side (neurons/hw/golden.py, golden_train.py): OBSERVE / PLAN / commit while acting (MPPI 64x3, elite sampled
by weight), TRAIN between episodes (125 updates, 8 windows of 49 steps). Host side: environment, replay buffer,
window sampling, observation normalizer from the 5 random seed episodes. Same recipe as the passing float run
gap12_s16_full (scripts/hw_chip_rl.py).

  python3 scripts/hw_golden_train.py --episodes 200 --tag _seed0
"""
from __future__ import annotations

import argparse
import copy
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
from neurons.hw.golden_train import GoldenTrainer  # noqa: E402
from neurons.wm.control import run_episode  # noqa: E402
from neurons.wm.datasets import DMC_SPECS  # noqa: E402

OUT = ROOT / "outputs" / "wm_chip_v2"


def init_float(seed: int, K=1, D=15, A=6):
    """Same initialization as the float run: ChipFlatGRU + reward head + V head (last layer zero)."""
    from hw_chip_rl import ChipFlatGRU
    torch.manual_seed(seed)
    wm = ChipFlatGRU(K, D, A)
    vnet = nn.ModuleList([nn.Sequential(nn.Linear(wm.d, 128), nn.ReLU(), nn.Linear(128, 1))])
    rhead = nn.Sequential(nn.Linear(wm.d, 64), nn.ReLU(), nn.Linear(64, 1))
    nn.init.zeros_(vnet[0][-1].weight), nn.init.zeros_(vnet[0][-1].bias)
    return {"wm": wm.state_dict(), "rhead": rhead.state_dict(), "v": vnet.state_dict()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed-episodes", type=int, default=5)
    ap.add_argument("--updates", type=int, default=125)
    ap.add_argument("--samples-train", type=int, default=64)
    ap.add_argument("--samples-eval", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=5)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    dev = torch.device("cuda")
    S = DMC_SPECS["walker"]
    rng = np.random.default_rng(args.seed)
    G.STATS["check_sat"] = False
    log = {"args": vars(args), "train": [], "evals": []}
    out_json = OUT / f"golden_train{args.tag}.json"

    # ---------------- host: random seed episodes -> replay + observation normalizer
    replay = {"o": [], "a": [], "r": []}

    def record(ctrl, seed):
        rec = {"o": [], "a": []}

        def c(kind, x):
            if kind == "observe":
                rec["o"].append(np.asarray(x, np.float64))
            out = ctrl(kind, x)
            if kind == "act":
                out = np.floor(np.clip(out, -1, 1) * 2 ** 14 + 0.5) / 2 ** 14      # chip actions are Q14
                rec["a"].append(out)
            return out
        r = run_episode("walker", c, seed=seed, steps=250, nominal=True, task="stand")
        return np.stack(rec["o"]), np.stack(rec["a"]), np.asarray(r["rewards"]), r["return"]

    ou = {}

    def random_ctrl(kind, x):
        if kind == "reset":
            ou["a"] = np.zeros(6)
        elif kind == "act":
            ou["a"] = np.clip(0.8 * ou["a"] + 0.6 * rng.standard_normal(6), -1, 1)
            return ou["a"]

    for ep in range(args.seed_episodes):
        o, a, r, R = record(random_ctrl, ep)
        replay["o"].append(o), replay["a"].append(a), replay["r"].append(r)
        log["train"].append({"episode": ep, "return": R, "random": True})
        print(f"seed ep {ep}: random return {R:.1f}", flush=True)
    O0 = np.concatenate(replay["o"])
    obs_mu = torch.tensor(O0.mean(0))
    obs_sd = torch.tensor(O0.std(0)).clamp_min(1e-3)

    # ---------------- chip: INT16 weights from the float init
    fl = init_float(args.seed)
    fl["nz"] = {"amu": torch.zeros(6), "asd": torch.full((6,), 0.6)}
    P = {k: G.QTensor.from_float(v) for k, v in G.float_params(fl).items()}
    tr = GoldenTrainer(P, obs_mu, obs_sd, dev, r_max=float(S["rep"]), seed=args.seed)
    pl_tr = G.GoldenPlanner(tr, n_samples=args.samples_train, seed=args.seed)
    pl_tr.sample_elite, pl_tr.use_graph = True, True
    pl_ev = G.GoldenPlanner(tr, n_samples=args.samples_eval, seed=args.seed + 1)
    pl_ev.use_graph = True

    def chip_ctrl(pl):
        def c(kind, x):
            if kind == "reset":
                pl.reset()
            elif kind == "observe":
                pl.observe(np.asarray(x, np.float64))
            elif kind == "act":
                return (pl.act().double() / 2 ** 14).cpu().numpy()
            elif kind == "commit":
                pl.commit(torch.as_tensor(np.floor(np.asarray(x) * 2 ** 14 + 0.5), dtype=torch.int64, device=dev))
        return c

    g = np.random.default_rng(args.seed + 1)

    def train(n_upd):
        Os, As, Rs = (np.stack(replay[k]) for k in ("o", "a", "r"))
        E, T = Os.shape[:2]
        info = None
        for _ in range(n_upd):
            e = g.integers(0, E, 8)
            t0 = g.integers(0, T - 49 + 1, 8)
            tt = t0[:, None] + np.arange(49)
            o = torch.tensor(Os[e[:, None], tt])
            a = torch.tensor(np.floor(As[e[:, None], tt] * 2 ** 14 + 0.5), dtype=torch.int64)
            r = torch.tensor(np.floor(Rs[e[:, None], tt] * 2 ** 16 + 0.5), dtype=torch.int64)
            b0 = int(g.integers(8, 17))
            info = tr.update(o, a, r, b0)
        return {k: float(v) for k, v in info.items()}

    def evaluate(ep):
        rets = [record(chip_ctrl(pl_ev), 10_000 + s)[3] for s in range(args.n_eval)]
        log["evals"].append({"episode": ep, "returns": rets})
        print(f"  == eval after {ep} episodes: return {np.mean(rets):6.1f} ± {np.std(rets):5.1f}  {[round(x) for x in rets]}", flush=True)

    t0 = time.time()
    info = train(args.updates * args.seed_episodes)
    print(f"warm-up updates done ({time.time() - t0:.0f}s): obs {info['obs']:.3f} rew {info['rew']:.4f} V {info['V']:.1f}", flush=True)
    for ep in range(args.seed_episodes, args.episodes):
        t0 = time.time()
        o, a, r, R = record(chip_ctrl(pl_tr), ep)
        replay["o"].append(o), replay["a"].append(a), replay["r"].append(r)
        t1 = time.time()
        info = train(args.updates)
        log["train"].append({"episode": ep, "return": R, **info})
        print(f"ep {ep:4d}: return {R:6.1f}  obs {info['obs']:.3f}  rew {info['rew']:.4f}  V {info['V']:6.1f}  "
              f"(act {t1 - t0:.0f}s, learn {time.time() - t1:.0f}s)", flush=True)
        if (ep + 1) % args.eval_every == 0:
            evaluate(ep + 1)
            out_json.write_text(json.dumps(log, indent=1))
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    torch.save({k: (v.m.cpu(), int(v.e)) for k, v in tr.P.items()} | {"z_mu": tr.z_mu.cpu(), "z_sd": tr.z_sd.cpu()},
               OUT / "ckpt" / f"golden_train{args.tag}.pt")
    out_json.write_text(json.dumps(log, indent=1))
    print("done", flush=True)


def _spec_flags(argv):
    """--arx (streams 3,4 use the ARX hash) and --gblock B (gradient-buffer exponent per B-element block)."""
    from neurons.hw import golden as G
    if "--arx" in argv:
        G.CFG["arx_streams"] = (3, 4)
        argv.remove("--arx")
    if "--gblock" in argv:
        i = argv.index("--gblock")
        G.CFG["gbuf_block"] = int(argv[i + 1])
        del argv[i:i + 2]


if __name__ == "__main__":
    _spec_flags(sys.argv)
    main()
