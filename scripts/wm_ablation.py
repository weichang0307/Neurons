"""Fixed-dataset world-model ablation (walker walk).

Trains one world-model variant + reward head on a shared offline dataset with the same windowed loss as the
online RL script (hw_chip_rl.py, rew-head branch): 48-step windows, a blind span of 24 steps starting in
[8, 16] (vis = 0, weight 2.5), obs MSE + model aux loss + reward MSE, AdamW 3e-4 / wd 1e-4, grad-norm clip 1.

Evaluates on held-out episodes with planner-style imagination (blind assimilate between imagined steps):
open-loop obs MSE at 1..16 steps ahead, per-step reward MSE, and the 8-step discounted-return R^2.

    python scripts/wm_ablation.py --variant pcn_state --seed 0 --updates 100000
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hw_chip_rl import ChipFlatGRU, ChipPCN2  # noqa: E402
from hier_pcn import HierPCN  # noqa: E402
from gated_pcn import GatedPCN2  # noqa: E402

PARTS = [(0, 3), (3, 9), (9, 15)]            # walker: torso / right leg / left leg
VARIANTS = {
    "flat128":    lambda A=6: ChipFlatGRU(1, 15, A, 128, 128, 0),
    "flat96":     lambda A=6: ChipFlatGRU(1, 15, A, 96, 128, 0),
    "pcn_state":  lambda A=6: ChipPCN2(1, 15, A, 3, 32, 32, 128),
    "pcn_parts":  lambda A=6: ChipPCN2(1, 15, A, 3, 32, 32, 128, parts=PARTS),
    "split_noL2": lambda: ChipPCN2(1, 15, 6, 3, 32, 0, 128),
    "one96_L2":   lambda: ChipPCN2(1, 15, 6, 1, 96, 32, 128),
    "pcn_e2e":    lambda A=6: ChipPCN2(1, 15, A, 3, 32, 32, 128, e2e=True),
    "pcn_heads":  lambda A=6: ChipPCN2(1, 15, A, 3, 32, 32, 128, heads=True),
    "pcn_tdbp":   lambda A=6: ChipPCN2(1, 15, A, 3, 32, 32, 128, td_bp=True),
    "flat128_lin": lambda A=6: ChipFlatGRU(1, 15, A, 128, 128, 0),       # *_lin: linear obs decoder + linear reward
    "pcn_e2e_lin": lambda A=6: ChipPCN2(1, 15, A, 3, 32, 32, 128, e2e=True),  # head (MR.Q-style), set in main()
    "gate_static":   lambda A=6: GatedPCN2(1, 15, A, gate="static", route=True),
    "gate_static_nr": lambda A=6: GatedPCN2(1, 15, A, gate="static", route=False),
    "gate_dyn":      lambda A=6: GatedPCN2(1, 15, A, gate="dyn", route=True),
    "gate_dyn_nr":   lambda A=6: GatedPCN2(1, 15, A, gate="dyn", route=False),
    "gate_qctx":     lambda A=6: GatedPCN2(1, 15, A, gate="qctx", route=True, ent_w=0.002),
    "gate_direct":   lambda A=6: GatedPCN2(1, 15, A, gate="direct", route=True, ent_w=0.002),
    "gate_qctx8":    lambda A=6: GatedPCN2(1, 15, A, n_grp=8, gate="qctx", route=True, ent_w=0.002),
    "gate_qctx8k2":  lambda A=6: GatedPCN2(1, 15, A, n_grp=8, gate="qctx", route=True, ent_w=0.002, topk=2),
    "gate_qctx8k2s": lambda A=6: GatedPCN2(1, 15, A, n_grp=8, d1=12, gate="qctx", route=True, ent_w=0.002, topk=2),
    "hier_local": lambda A=6: HierPCN(1, 15, A, mode="local"),
    "hier_l1e2e": lambda A=6: HierPCN(1, 15, A, mode="l1e2e"),
    "hier_e2e":   lambda A=6: HierPCN(1, 15, A, mode="e2e"),
}
DT, GAMMA = 0.05, 0.99
C, B, RL = 16, 24, 8
L = C + B + RL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--updates", type=int, default=100_000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--data", default="outputs/wm_ablation/walker_walk_dataset.pt")
    ap.add_argument("--out", default="outputs/wm_ablation/runs")
    ap.add_argument("--stream", action="store_true",
                    help="online-like: at update u sample only episodes [0, E*u/updates) in collection order")
    ap.add_argument("--data2", default="", help="second dataset (other body): batches are half/half, eval on both")
    ap.add_argument("--body-id", action="store_true",
                    help="append a one-hot body ID ([1,0] = --data, [0,1] = --data2) to the action input")
    ap.add_argument("--id0", type=int, default=0, help="body ID index for --data (--data2 gets the other one)")
    ap.add_argument("--data2-eval-only", action="store_true", help="use --data2 only for evaluation (e.g. forgetting)")
    ap.add_argument("--init", default="", help="checkpoint (.pt with wm/rhead) to start from, e.g. a walker model")
    ap.add_argument("--n-eps", type=int, default=0, help="use only the first N training episodes (0 = all)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", default="", help="dir with {tag}.json/.pt to continue from (fresh optimizer)")
    args = ap.parse_args()
    torch.manual_seed(args.seed), np.random.seed(args.seed)
    dev = torch.device("cuda")
    def prep(ds, split):                       # each dataset normalized with its own statistics
        nz = {k: v.to(dev) for k, v in ds["nz"].items()}
        d = ds[split]
        o = (d["O"].to(dev) - nz["mu"].view(1, 1, -1)) / nz["sd"].view(1, 1, -1)
        return o.unsqueeze(2), (d["A"].to(dev) - nz["amu"]) / nz["asd"], d["R"].to(dev)
    ds = torch.load(args.data, map_location="cpu", weights_only=False)
    Otr, Atr, Rtr = prep(ds, "train")          # (E, T, 1, 15), (E, T, 6), (E, T)
    if args.n_eps:
        Otr, Atr, Rtr = Otr[:args.n_eps], Atr[:args.n_eps], Rtr[:args.n_eps]
    Ote_, Ate_, Rte_ = Ote, Ate, Rte = prep(ds, "test")
    E, T = Otr.shape[:2]
    TR2 = TE2 = None
    if args.data2:
        ds2 = torch.load(args.data2, map_location="cpu", weights_only=False)
        TR2, TE2 = prep(ds2, "train"), prep(ds2, "test")
    if args.body_id:                           # one-hot body ID rides on the action (present at every step)
        def tag_id(x, k):
            o_, a_, r_ = x
            idv = torch.zeros(*a_.shape[:-1], 2, device=dev)
            idv[..., k] = 1.0
            return o_, torch.cat([a_, idv], -1), r_
        Otr, Atr, Rtr = tag_id((Otr, Atr, Rtr), args.id0)
        Ote, Ate, Rte = tag_id((Ote, Ate, Rte), args.id0)
        Ote_, Ate_, Rte_ = Ote, Ate, Rte
        if TR2 is not None:
            TR2, TE2 = tag_id(TR2, 1 - args.id0), tag_id(TE2, 1 - args.id0)

    wm = VARIANTS[args.variant](Atr.shape[-1]).to(dev)
    dz = wm.d
    rhead = nn.Sequential(nn.Linear(dz, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
    if args.variant.endswith("_lin"):          # linear readouts: latent must make obs and reward linearly decodable
        wm.dec = nn.Linear(wm.dec[0].in_features, wm.dec[-1].out_features).to(dev)
        rhead = nn.Linear(dz, 1).to(dev)
    if args.init:
        ck0 = torch.load(args.init, map_location=dev)
        wm.load_state_dict(ck0["wm"]), rhead.load_state_dict(ck0["rhead"])
    params = list(wm.parameters()) + list(rhead.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
    n_wm = sum(p.numel() for p in wm.parameters())
    g = torch.Generator(device=dev).manual_seed(args.seed + (1000 if args.resume else 0))
    heads = getattr(wm, "heads", False)

    def sample(O_, A_, R_, n, hi):
        e = torch.randint(0, hi, (n,), device=dev, generator=g)
        t0 = torch.randint(0, O_.shape[1] - (L + 1) + 1, (n,), device=dev, generator=g)
        tt = t0[:, None] + torch.arange(L + 1, device=dev)
        return O_[e[:, None], tt], A_[e[:, None], tt], R_[e[:, None], tt]

    def batch(u):
        hi = max(5, min(E, int(E * u / args.updates) + 1)) if args.stream else E
        if TR2 is None or args.data2_eval_only:
            o, a, r = sample(Otr, Atr, Rtr, args.bs, hi)
        else:                                  # half body 1, half body 2
            h1 = args.bs // 2
            x1, x2 = sample(Otr, Atr, Rtr, h1, hi), sample(*TR2, args.bs - h1, TR2[0].shape[0])
            o, a, r = (torch.cat([p, q]) for p, q in zip(x1, x2))
        b0 = int(torch.randint(C // 2, C + 1, (1,), device=dev, generator=g))
        vis = torch.ones(args.bs, L, 1, device=dev)
        vis[:, b0:b0 + B] = 0.0
        w = torch.ones(L, device=dev)
        w[b0 - 1:b0 + B - 1] = 2.5
        return o, a, r, vis, w

    def step(u):
        o, a, r, vis, w = batch(u)
        st = wm.init_state(args.bs, dev)
        lo, rh, aux = [], [], 0.0
        for t in range(L):
            st, a1 = wm.assimilate(st, o[:, t], vis[:, t])
            st, a2 = wm.evolve(st, a[:, t], DT)
            p = wm.predict_all(st) if heads else wm.predict(st)[None]     # (H, B, K, D)
            lo.append(((p - o[:, t + 1][None]) ** 2).mean((0, 2, 3)))     # each head on its own loss
            rh.append(rhead(wm.feat(st)).squeeze(-1))
            aux = aux + a1 + a2
        lo = torch.stack(lo, 1)                                          # (B, L)
        l_obs = (lo * w).sum() / (w.sum() * args.bs)
        l_rew = ((torch.stack(rh, 1) - r[:, :L]) ** 2).mean()
        loss = l_obs + aux / L + l_rew
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        return float(l_obs), float(l_rew)

    @torch.no_grad()
    def evaluate(H=16, stride=8, Wf=32, test=None):
        """Planner-style: for each start t0, filter from scratch over the last Wf steps (as the online planner's
        filter_window), then imagine H steps open loop with blind assimilates in between."""
        Ote, Ate, Rte = test if test is not None else (Ote_, Ate_, Rte_)
        n = Ote.shape[0]
        starts = list(range(Wf - 1, T - H - 1, stride))
        e = torch.arange(n, device=dev).repeat_interleave(len(starts))
        t0 = torch.tensor(starts, device=dev).repeat(n)
        N = e.shape[0]
        st = wm.init_state(N, dev)
        vis1, vis0 = torch.ones(N, 1, device=dev), torch.zeros(N, 1, device=dev)
        one = []
        for j in range(Wf):                                  # filter: assimilate t0-Wf+1 .. t0
            t = t0 - Wf + 1 + j
            st, _ = wm.assimilate(st, Ote[e, t], vis1)
            if j < Wf - 1:
                st, _ = wm.evolve(st, Ate[e, t], DT)
                if j >= Wf // 2:                             # filtered 1-step prediction
                    one.append(((wm.predict(st) - Ote[e, t + 1]) ** 2).mean())
        zero_o = torch.zeros_like(Ote[e, t0])
        se_o, se_r, pr = [], [], []
        for k in range(1, H + 1):
            if k > 1:
                st, _ = wm.assimilate(st, zero_o, vis0)
            st, _ = wm.evolve(st, Ate[e, t0 + k - 1], DT)
            se_o.append(float(((wm.predict(st) - Ote[e, t0 + k]) ** 2).mean()))
            rr = rhead(wm.feat(st)).squeeze(-1)
            se_r.append(float(((rr - Rte[e, t0 + k - 1]) ** 2).mean()))
            pr.append(rr)
        disc = GAMMA ** torch.arange(8, device=dev)
        pR = (torch.stack(pr[:8], 1) * disc).sum(1)
        tR = (Rte[e[:, None], t0[:, None] + torch.arange(8, device=dev)] * disc).sum(1)
        r2 = 1 - ((pR - tR) ** 2).mean() / tR.var()
        return {"obs_mse": se_o, "rew_mse": se_r, "ret8_r2": float(r2), "filt_1step": float(torch.stack(one).mean())}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.variant}_s{args.seed}"
    log = {"args": vars(args), "n_wm": n_wm, "state": dz, "evals": [], "train": []}
    u_start = 1
    if args.resume:
        ck = torch.load(Path(args.resume) / f"{tag}.pt", map_location=dev)
        wm.load_state_dict(ck["wm"]), rhead.load_state_dict(ck["rhead"])
        old = json.load(open(Path(args.resume) / f"{tag}.json"))
        log["evals"], log["train"] = old["evals"], old["train"]
        u_start = old["evals"][-1]["u"] + 1
        print(f"{tag}: resumed at update {u_start - 1}", flush=True)
    print(f"{tag}: wm params {n_wm}, state {dz}", flush=True)
    t0, lo_acc, lr_acc = time.time(), 0.0, 0.0
    if args.init and not args.resume:                       # zero-shot eval of the transferred model
        wm.eval()
        ev = evaluate()
        if TE2 is not None:
            ev["b2"] = evaluate(test=TE2)
        wm.train()
        ev["u"], ev["time"] = 0, 0.0
        log["evals"].append(ev)
    for u in range(u_start, args.updates + 1):
        a_, b_ = step(u)
        lo_acc += a_
        lr_acc += b_
        if u % 500 == 0:
            log["train"].append({"u": u, "obs": lo_acc / 500, "rew": lr_acc / 500})
            lo_acc = lr_acc = 0.0
        if u % args.eval_every == 0 or u == args.updates:
            wm.eval()
            ev = evaluate()
            if TE2 is not None:
                ev["b2"] = evaluate(test=TE2)
            wm.train()
            ev["u"], ev["time"] = u, time.time() - t0
            log["evals"].append(ev)
            m = ev["obs_mse"]
            print(f"{tag} u {u}: obs h1 {m[0]:.4f} h4 {m[3]:.4f} h8 {m[7]:.4f} h16 {m[15]:.4f}  ret8 R2 {ev['ret8_r2']:.3f}  "
                  f"({ev['time'] / 60:.1f} min)" + (f"  | body2 h1 {ev['b2']['obs_mse'][0]:.4f} h8 {ev['b2']['obs_mse'][7]:.4f} "
                  f"h16 {ev['b2']['obs_mse'][15]:.4f} R2 {ev['b2']['ret8_r2']:.3f}" if "b2" in ev else ""), flush=True)
            json.dump(log, open(out / f"{tag}.json", "w"))
            torch.save({"wm": wm.state_dict(), "rhead": rhead.state_dict()}, out / f"{tag}.pt")


if __name__ == "__main__":
    main()
