"""RTL test vectors from the bit-exact golden model.

Runs a fixed command sequence (eager, no CUDA graphs) and records, in execution order:
  - every rounding point: requant (input mantissas/exponents, bits, nearest/stochastic -> output),
  - every Linear accumulator (input vector, raw 40-bit accumulator + exponent, before rounding),
  - every LUT call (tanh / sigmoid: input, output, slope; exp: input, output), isqrt,
  - every RNG call (stream, counter before the call, number of draws),
with the scope stack (command / method / layer name) of each record. A full state snapshot (weights, AdamW state,
gradient buffers, registers, RNG counters, planner state) is written before and after each command, so any
command can be simulated on its own.

Command sequence: OBSERVE, PLAN, COMMIT (x3, training-mode planner with elite sampling), PLAN in evaluation mode,
TRAIN (first update: fresh AdamW path), TRAIN (steady path), OBSERVE + PLAN after training, IMAGINE (8 lanes x 16
steps, payload latents, latents returned), ENCODE (8 windows x 49 steps from x = 0, heads returned).

Output: outputs/wm_chip_v2/vectors<tag>/
  NN_<command>.npz     arrays, keys "<record>_<field>" (int64)
  NN_<command>.jsonl   one line per record: {"i", "op", "scope", scalars..., "fields": {name: shape}}
  NN_<command>_state_{pre,post}.npz
  config.json          formats, CFG, seeds, tables

  python3 scripts/hw_golden_vectors.py [--arx] [--gblock 16] [--tag _v1]
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurons.hw import golden as G  # noqa: E402
from neurons.hw import golden_train as GT  # noqa: E402

OUT = ROOT / "outputs" / "wm_chip_v2"


class Recorder:
    def __init__(self):
        self.scope: list[str] = []
        self.recs: list[dict] = []
        self.arrays: dict[str, np.ndarray] = {}
        self.on = False

    def start(self):
        self.recs, self.arrays, self.on = [], {}, True

    def add(self, op: str, scalars: dict, fields: dict):
        if not self.on:
            return
        i = len(self.recs)
        shapes = {}
        for k, v in fields.items():
            a = (v if torch.is_tensor(v) else torch.as_tensor(v)).detach().to(torch.int64).cpu().numpy()
            self.arrays[f"{i:06d}_{k}"] = a
            shapes[k] = list(a.shape)
        sc = list(self.scope)
        if GT.PHASE["label"] and sc:                         # TRAIN: phase and time step after the command name
            sc.insert(1, GT.PHASE["label"])
        self.recs.append({"i": i, "op": op, "scope": "/".join(sc), **scalars, "fields": shapes})

    def save(self, stem: Path):
        np.savez_compressed(f"{stem}.npz", **self.arrays)
        with open(f"{stem}.jsonl", "w") as f:
            for r in self.recs:
                f.write(json.dumps(r) + "\n")
        self.on = False
        return len(self.recs)


REC = Recorder()


def _patch_fn(name: str, wrap):
    orig = getattr(G, name)
    new = wrap(orig)
    for mod in (G, GT):
        if getattr(mod, name, None) is orig:
            setattr(mod, name, new)


def install_hooks():
    def w_requant(f):
        @functools.wraps(f)
        def g(m, e, bits, rng=None):
            out = f(m, e, bits, rng)
            REC.add("requant", {"bits": bits, "stochastic": rng is not None,
                                "stream": None if rng is None else REC_STREAM.get(id(rng))},
                    {"in_m": m, "in_e": e if torch.is_tensor(e) else torch.tensor(e), "out_m": out.m, "out_e": out.e})
            return out
        return g

    def w_linear(f):
        @functools.wraps(f)
        def g(W, b, x, Wd=None):
            out = f(W, b, x, Wd)
            REC.add("linear_acc", {}, {"x_m": x.m, "x_e": x.e, "acc_m": out.m, "acc_e": out.e})
            return out
        return g

    def w_lut(kind):
        def w(f):
            @functools.wraps(f)
            def g(x, *a, **k):
                y, slope = f(x, *a, **k)
                REC.add(kind, {"pre_shift": (a[0] if a else k.get("pre_shift", 0))},
                        {"in_m": x.m, "in_e": x.e, "out_m": y.m, "out_e": y.e, "slope": slope})
                return y, slope
            return g
        return w

    def w_simple(kind):
        def w(f):
            @functools.wraps(f)
            def g(z):
                y = f(z)
                REC.add(kind, {}, {"in": z, "out": y})
                return y
            return g
        return w

    _patch_fn("requant", w_requant)
    _patch_fn("linear", w_linear)
    _patch_fn("tanh_q", w_lut("tanh"))
    _patch_fn("sigmoid_q", w_lut("sigmoid"))
    _patch_fn("exp_q", w_simple("exp"))
    _patch_fn("isqrt", w_simple("isqrt"))

    orig_u32 = G.RNG.u32

    def u32(self, *shape):
        REC.add("rng", {"stream": REC_STREAM.get(id(self)), "ctr": int(self.ctr), "n": int(np.prod(shape))}, {})
        return orig_u32(self, *shape)
    G.RNG.u32 = u32

    def scoped(cls, meth, label_arg=False):
        orig = getattr(cls, meth)

        @functools.wraps(orig)
        def g(self, *a, **k):
            lab = meth + (f"[{a[0]}]" if label_arg and a and isinstance(a[0], (str, tuple)) else "")
            REC.scope.append(lab)
            try:
                return orig(self, *a, **k)
            finally:
                REC.scope.pop()
        setattr(cls, meth, g)

    for m in ("gru", "evolve", "predict", "norm_obs", "assimilate", "reward", "znorm", "value", "heads", "imagine", "encode"):
        scoped(G.GoldenWM, m)
    scoped(G.GoldenWM, "lin", True)
    for m in ("observe", "commit", "_act", "returns", "_eps"):
        scoped(G.GoldenPlanner, m)
    for m in ("_fwdbwd", "gru_b", "_optimize", "_vtarget", "_zstat", "_prep"):
        scoped(GT.GoldenTrainer, m)
    for m in ("lin_b", "_acc_grad", "mlp2_b", "_apply"):
        scoped(GT.GoldenTrainer, m, True)


REC_STREAM: dict[int, int] = {}


def snapshot(tr: GT.GoldenTrainer, pls: dict, path: Path):
    a = {}
    for k, v in tr.P.items():
        a[f"W.{k}.m"], a[f"W.{k}.e"] = v.m, v.e
    for k, s in tr.adam.items():
        a[f"adam.{k}.m"], a[f"adam.{k}.m_e"], a[f"adam.{k}.c"], a[f"adam.{k}.T"] = s.m.m, s.m.e, s.c, s.T
    for k, gb in tr.grads.items():
        a[f"grad.{k}.m"], a[f"grad.{k}.e_block"] = gb.mp, gb.eb
    for nm in ("obs_mu", "obs_isd", "z_mu", "z_sd"):
        v = getattr(tr, nm, None)
        if isinstance(v, G.QTensor):
            a[f"reg.{nm}.m"], a[f"reg.{nm}.e"] = v.m, v.e
        elif torch.is_tensor(v):
            a[f"reg.{nm}"] = v
    for g in ("wm", "v"):
        a[f"reg.beta1_pow.{g}"], a[f"reg.beta2_pow.{g}"] = torch.tensor(tr.p1[g]), torch.tensor(tr.p2[g])
    a["reg.n_upd"] = torch.tensor(tr.n_upd)
    for nm, pl in pls.items():
        a[f"plan.{nm}.x.m"], a[f"plan.{nm}.x.e"], a[f"plan.{nm}.mean"] = pl.x.m, pl.x.e, pl.mean
    for r, s in REC_STREAM.items():
        pass
    for nm, rng in RNGS.items():
        a[f"rng.{nm}.ctr"] = rng.ctr
    np.savez_compressed(path, **{k: (v if torch.is_tensor(v) else torch.as_tensor(v)).to(torch.int64).cpu().numpy()
                                 for k, v in a.items()})


RNGS: dict[str, G.RNG] = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(OUT / "ckpt" / "scratch_rl_walker_stand_gap12_s16_full_seed0.pt"))
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--arx", action="store_true")
    ap.add_argument("--gblock", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.arx:
        G.CFG["arx_streams"] = (3, 4)
    G.CFG["gbuf_block"] = args.gblock
    G.STATS["check_sat"] = True
    dev = torch.device("cuda")
    out = OUT / f"vectors{args.tag}"
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location=dev)
    P = {k: G.QTensor.from_float(v).to(dev) for k, v in G.float_params(ck).items()}
    tr = GT.GoldenTrainer(P, ck["nz"]["mu"], ck["nz"]["sd"], dev)
    tr.use_graph = False
    pl = G.GoldenPlanner(tr, n_samples=args.samples, seed=0)
    pl.sample_elite = True
    for nm, rng in (("planner_eps", pl.rng_eps), ("planner_pick", pl.rng_pick), ("backward", tr.rng_b), ("optimizer", tr.rng_o)):
        RNGS[nm] = rng
    for s, rng in zip((1, 2, 3, 4), (pl.rng_eps, pl.rng_pick, tr.rng_b, tr.rng_o)):
        REC_STREAM[id(rng)] = s
    install_hooks()

    g = np.random.default_rng(123)
    D, A = 15, 6
    obs = g.standard_normal((8, D)) * ck["nz"]["sd"].cpu().numpy() + ck["nz"]["mu"].cpu().numpy()
    O = torch.tensor(g.standard_normal((8, 49, D)) * ck["nz"]["sd"].cpu().numpy() + ck["nz"]["mu"].cpu().numpy())
    Aq = torch.tensor(np.floor(np.clip(g.standard_normal((8, 49, A)) * 0.5, -1, 1) * 2 ** 14 + 0.5), dtype=torch.int64)
    Rq = torch.tensor(np.floor(g.uniform(0, 1, (8, 49)) * 2 ** 16 + 0.5), dtype=torch.int64)

    seq = []
    for k in range(3):
        seq += [("OBSERVE", lambda k=k: pl.observe(obs[k])), ("PLAN_train", lambda: pl.act()),
                ("COMMIT", None)]
    seq += [("PLAN_eval", None), ("TRAIN_fresh", lambda: tr.update(O, Aq, Rq, 8)),
            ("TRAIN", lambda: tr.update(O, Aq, Rq, 13)), ("OBSERVE", lambda: pl.observe(obs[3])), ("PLAN_eval", None)]
    # external actor-critic commands (io spec §5.5-5.6): IMAGINE n=8, H=16 from payload latents (taken from an
    # ENCODE-like spread of states), RET_LATENTS; ENCODE T=49 from x = 0 with RET_HEADS
    x_im = G.BV(pl.x.m.expand(8, -1).clone(), pl.x.e.expand(8, -1).clone())
    x_im.m[1:] = (x_im.m[1:] * torch.arange(7, 0, -1, device=dev).view(-1, 1)) // 8      # 8 distinct start latents
    A_im = torch.tensor(np.floor(np.clip(g.standard_normal((8, 16, A)) * 0.5, -1, 1) * 2 ** 14 + 0.5), dtype=torch.int64)
    res = {}
    seq += [("IMAGINE", lambda: res.update(im=tr.imagine(x_im, A_im, ret_latents=True))),
            ("ENCODE", lambda: res.update(en=tr.encode(O, Aq, 49, ret_heads=True)))]
    last = {"a": None}
    index = []
    for n, (name, fn) in enumerate(seq):
        stem = out / f"{n:02d}_{name}"
        snapshot(tr, {"main": pl}, Path(f"{stem}_state_pre.npz"))
        REC.start()
        REC.scope = [name]
        inputs = {}
        if name == "COMMIT":
            pl.commit(last["a"])
            inputs["action_q14"] = last["a"].tolist()
        elif name.startswith("PLAN"):
            pl.sample_elite = name == "PLAN_train"
            last["a"] = pl.act()
            inputs["result_action_q14"] = last["a"].tolist()
        else:
            fn()
            if name == "IMAGINE":
                np.savez_compressed(f"{stem}_io.npz", start_m=x_im.m.cpu().numpy(), start_e=x_im.e.cpu().numpy(),
                                    act_q14=A_im.numpy(), **{k: v.cpu().numpy() for k, v in res["im"].items()})
                inputs.update(n=8, H=16, RET_LATENTS=True, START_FROM_X=False, io="<stem>_io.npz: inputs + outputs")
            elif name == "ENCODE":
                np.savez_compressed(f"{stem}_io.npz", obs=O.numpy(), act_q14=Aq.numpy(),
                                    **{k: v.cpu().numpy() for k, v in res["en"].items()})
                inputs.update(T=49, RET_HEADS=True, start="x = 0", io="<stem>_io.npz: inputs + outputs")
            elif name == "OBSERVE":
                inputs["obs_bv16"] = "first requant record (host conversion of the raw observation)"
            else:
                inputs["windows"] = "obs/act/reward arrays saved as <stem>_inputs.npz"
                b0 = 8 if name == "TRAIN_fresh" else 13
                inputs["b0"] = b0
                np.savez_compressed(f"{stem}_inputs.npz", obs=O.numpy(), act_q14=Aq.numpy(), rew_q16=Rq.numpy())
        REC.scope = []
        nrec = REC.save(stem)
        snapshot(tr, {"main": pl}, Path(f"{stem}_state_post.npz"))
        index.append({"n": n, "command": name, "records": nrec, **inputs})
        print(f"{n:02d} {name:12s} {nrec:7d} records", flush=True)

    cfg = {"CFG": {k: list(v) if isinstance(v, tuple) else v for k, v in G.CFG.items()},
           "bits": {"weights": 16, "mlp_act": G.A_BITS, "state": G.S_BITS, "grad": GT.G_BITS, "adam_m": GT.M_BITS,
                    "acc": G.ACC_BITS},
           "rng": {nm: {"stream": REC_STREAM[id(r)], "base": r.base, "arx_keys": getattr(r, "keys", None)}
                   for nm, r in RNGS.items()},
           "tables": {"tanh_q14": G.TANH_T if hasattr(G, "TANH_T") else None, "exp2_q15": G.E2_T,
                      "P8": GT.P8, "N16": GT.N16, "LG64": GT.LG64},
           "ckpt": args.ckpt, "planner_samples": args.samples, "commands": index,
           "accumulator_saturations": G.STATS["acc_sat"]}
    (out / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
    print("written", out)


if __name__ == "__main__":
    main()
