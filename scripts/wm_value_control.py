#!/usr/bin/env python3
"""World model + learned value function + MPPI (TD-MPC2 style) on dm_control, with online fine-tuning.

    MUJOCO_GL=egl python scripts/wm_value_control.py --domain walker --task stand

1. encode the offline dataset with the frozen world model (latent z per step)
2. pretrain Q-ensemble + policy offline (TD learning on dataset rewards)
3. evaluate on fixed episodes (seeds 0..n_eval-1, randomized physics): policy alone, MPPI + value
4. online: collect episodes with MPPI + value on fresh seeds, keep training Q / policy on a 50/50 mix of
   online and offline data, re-evaluate every --eval-every episodes
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from neurons.wm.control import ValuePlanner, run_episode, train_reward_model  # noqa: E402
from neurons.wm.datasets import DMC_SPECS, load_dataset  # noqa: E402
from neurons.wm.protocol import normalizer  # noqa: E402
from neurons.wm.value import Buffer, ValueAgent, VAgent, encode  # noqa: E402
from wm_control import get_model  # noqa: E402

OUT = ROOT / "outputs" / "wm_suite_v2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="walker")
    ap.add_argument("--task", default="stand")
    ap.add_argument("--model", default="Flat-GRU")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--pretrain", type=int, default=20000)
    ap.add_argument("--online-episodes", type=int, default=40)
    ap.add_argument("--updates-per-step", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--n-eval", type=int, default=10)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--tag", default="")
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--frac-online", type=float, default=0.5)
    ap.add_argument("--agent", default="q", help="q: Q-ensemble + policy (TD-MPC2 style) | v: state-value head only")
    ap.add_argument("--nstep", type=int, default=5)
    ap.add_argument("--expectile", type=float, default=0.5)
    args = ap.parse_args()
    dev = torch.device("cuda")
    d = load_dataset(f"dmc_{args.domain}")
    S = DMC_SPECS[args.domain]
    rkey = "reward" if args.task == S["task"] else f"reward_{args.task}"
    rm, r2 = train_reward_model(d, dev, key=rkey)
    model = get_model(args.model, d, dev).requires_grad_(False)
    nz = {k: v.to(dev) for k, v in normalizer(d).items()}
    dt = float(d["dt"])
    print(f"reward model R2 {r2:.3f}", flush=True)

    # 1. offline latents
    t0 = time.time()
    tr = d["splits"]["train"]
    zp, zf = encode(model, tr["obs"], tr["act"], nz, dt, dev)
    z_all = zf[:, 1:].reshape(-1, zf.shape[-1])
    z_mu, z_sd = z_all.mean(0), z_all.std(0) + 1e-3
    off = Buffer(dev)
    off.add(zp, zf, tr["act"].to(dev), tr[rkey].to(dev), offline=True)
    on = Buffer(dev)
    print(f"encoded {zp.shape[0]} offline episodes x {zp.shape[1]} steps ({time.time()-t0:.0f}s)", flush=True)

    # 2. offline pretraining
    r_max = float(S["rep"])                       # dm_control rewards are in [0, 1] per physics-control step
    if args.agent == "v":
        agent = VAgent(zp.shape[-1], dev, z_mu, z_sd, tau=args.tau, r_max=r_max, nstep=args.nstep, expectile=args.expectile)
    else:
        agent = ValueAgent(zp.shape[-1], d["A"], dev, z_mu, z_sd, tau=args.tau, r_max=r_max)
    t0 = time.time()
    for it in range(args.pretrain):
        info = agent.update(off, None)
        if (it + 1) % 5000 == 0:
            print(f"  pretrain {it+1}: q_loss {info['q_loss']:.4f}  Q {info['q_mean']:.1f}  bc {info['bc']:.3f}", flush=True)
    print(f"pretrained ({time.time()-t0:.0f}s)", flush=True)

    planner = ValuePlanner(model, rm, d, dev, agent, horizon=args.horizon, n_pi=0 if args.agent == "v" else 24)

    def make_ctrl(mode, rec=None):
        def ctrl(kind, x):
            if kind == "reset":
                planner.reset()
            elif kind == "observe":
                if rec is not None:
                    rec["zp"].append(model.feat(planner.st)[0].clone())
                planner.observe(x)
                if rec is not None:
                    rec["zf"].append(model.feat(planner.st)[0].clone())
            elif kind == "act":
                if mode == "policy":
                    return agent.sample_action(model.feat(planner.st), sample=False)[0].cpu().numpy()
                return planner.act()
            elif kind == "commit":
                if rec is not None:
                    rec["a"].append(torch.as_tensor(np.asarray(x, np.float32), device=dev))
                planner.commit(x)
        return ctrl

    def evaluate(label):
        res = {}
        for mode in (("mppi",) if args.agent == "v" else ("policy", "mppi")):
            t0 = time.time()
            rets, qp, mc = [], [], []
            for s in range(args.n_eval):
                rec = {"zp": [], "zf": [], "a": []}
                r = run_episode(args.domain, make_ctrl(mode, rec), seed=s, steps=args.steps, task=args.task)
                rets.append(r["return"])
                # value calibration on the first 100 steps: predicted Q(z_t, a_t) vs realized discounted return
                R = np.array(r["rewards"])
                disc = 0.99 ** np.arange(len(R))
                mc += [float((R[t:] * disc[:len(R) - t]).sum()) for t in range(100)]
                with torch.no_grad():
                    Z, Aa = torch.stack(rec["zf"][:100]), torch.stack(rec["a"][:100])
                    qp += (agent.value(Z) if args.agent == "v" else agent.q(agent.nzz(Z), Aa).mean(0) * agent.scale).tolist()
            res[mode] = rets
            res[mode + "_calib"] = [float(np.mean(qp)), float(np.mean(mc))]
            print(f"  [{label}] {mode:<7} return {np.mean(rets):6.1f} ± {np.std(rets):5.1f}  {[round(r) for r in rets]}"
                  f"  Q-pred {np.mean(qp):6.1f} vs actual {np.mean(mc):6.1f}  ({(time.time()-t0)/args.n_eval:.1f}s/ep)", flush=True)
        return res

    log = {"args": vars(args), "reward_r2": r2, "evals": []}
    log["evals"].append({"episodes": 0, **evaluate("offline")})

    # 3. online
    train_rets = []
    for ep in range(args.online_episodes):
        rec = {"zp": [], "zf": [], "a": []}
        t0 = time.time()
        r = run_episode(args.domain, make_ctrl("mppi", rec), seed=1000 + ep, steps=args.steps, task=args.task)
        on.add(torch.stack(rec["zp"]), torch.stack(rec["zf"]), torch.stack(rec["a"]),
               torch.tensor(r["rewards"], dtype=torch.float32, device=dev), offline=False)
        n_up = int(args.updates_per_step * args.steps)
        for _ in range(n_up):
            info = agent.update(off, on, frac_on=args.frac_online)
        train_rets.append(r["return"])
        print(f"online ep {ep+1:3d}: return {r['return']:6.1f}  Q {info['q_mean']:6.1f}  ({time.time()-t0:.0f}s)", flush=True)
        if (ep + 1) % args.eval_every == 0:
            log["evals"].append({"episodes": ep + 1, **evaluate(f"after {ep+1} online episodes")})
    log["train_returns"] = train_rets
    path = OUT / f"value_control_{args.domain}_{args.task}{args.tag}.json"
    path.write_text(json.dumps(log, indent=1))
    torch.save(({"v": agent.v.state_dict()} if args.agent == "v" else {"q": agent.q.state_dict(), "pi": agent.pi.state_dict()}) | {"z_mu": z_mu, "z_sd": z_sd},
               OUT / "ckpt" / f"value_{args.domain}_{args.task}{args.tag}.pt")
    print("saved", path)


if __name__ == "__main__":
    main()
