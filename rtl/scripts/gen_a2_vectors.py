"""Acceptance test A2 (spec 12): a 250-step episode and 125 TRAIN updates, the chip bit-exact against the golden
model, everything through the AXI host interface (tb/top/tb_top.sv, +prog=a2_seq).

The host side follows scripts/hw_golden_train.py (walker stand, seed 0): 5 random seed episodes fill the replay
buffer and give the observation normalizer; the chip starts from the INT16 initial weights; one acting episode with
the training-mode planner (OBSERVE, PLAN N = 64, COMMIT per step, environment in the loop through the golden model);
then 125 TRAIN updates on windows sampled from the replay buffer, each batch received into the free stage slot while
the previous TRAIN runs. The golden model runs the same command stream; the script checks every PLAN action, the
latent every 25 steps, the optimizer registers after every TRAIN and the full chip state (READ 0x7F) at the start,
after the episode, every 25 updates and at the end. (The warm-up updates of the training recipe are left out.)

  python3 scripts/gen_a2_vectors.py [--steps 250] [--updates 125] [--tag a2_seq]
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import wmcfg  # noqa: E402
from wmasm import Program  # noqa: E402
from wmchip import NL, OP, T_FULL, T_MEAN, T_OBSNORM, T_OPT, T_RNG, T_X, TNAMES, Chip  # noqa: E402
from wmhost import (E_OK, M32, Script, act_words, batch_words, full_words, latent_words, obs_words,  # noqa: E402
                    rng_of_golden, snapshot, target_words, x_of)

from neurons.hw import golden as G  # noqa: E402
from neurons.hw.golden_train import GoldenTrainer  # noqa: E402
from neurons.wm.control import run_episode  # noqa: E402

G.CFG["arx_streams"] = (3, 4)
G.CFG["gbuf_block"] = 16
G.STATS["check_sat"] = True
G.STATS["acc_sat"] = 0
OUT = ROOT / "rtl/build/vec"

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=250)
ap.add_argument("--updates", type=int, default=125)
ap.add_argument("--full-every", type=int, default=25)
ap.add_argument("--tag", default="a2_seq")
args = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
seed = 0
rng = np.random.default_rng(seed)
t_start = time.time()

# ---------------------------------------------------------------- host: random seed episodes (as hw_golden_train)
replay = {"o": [], "a": [], "r": []}


def record(ctrl, ep_seed, steps):
    rec = {"o": [], "a": []}

    def c(kind, x):
        if kind == "observe":
            rec["o"].append(np.asarray(x, np.float64))
        out = ctrl(kind, x)
        if kind == "act":
            out = np.floor(np.clip(out, -1, 1) * 2 ** 14 + 0.5) / 2 ** 14
            rec["a"].append(out)
        return out
    r = run_episode("walker", c, seed=ep_seed, steps=steps, nominal=True, task="stand")
    return np.stack(rec["o"]), np.stack(rec["a"]), np.asarray(r["rewards"]), r["return"]


ou = {}


def random_ctrl(kind, x):
    if kind == "reset":
        ou["a"] = np.zeros(6)
    elif kind == "act":
        ou["a"] = np.clip(0.8 * ou["a"] + 0.6 * rng.standard_normal(6), -1, 1)
        return ou["a"]


for ep in range(5):
    o, a, r, _ = record(random_ctrl, ep, 250)
    replay["o"].append(o), replay["a"].append(a), replay["r"].append(r)
O0 = np.concatenate(replay["o"])
obs_mu, obs_sd = torch.tensor(O0.mean(0)), torch.tensor(O0.std(0)).clamp_min(1e-3)

# ---------------------------------------------------------------- golden chip from the INT16 initial weights
from hw_golden_train import init_float  # noqa: E402

fl = init_float(seed)
fl["nz"] = {"amu": torch.zeros(6), "asd": torch.full((6,), 0.6)}
P = {k: G.QTensor.from_float(v) for k, v in G.float_params(fl).items()}
tr = GoldenTrainer(P, obs_mu, obs_sd, dev, r_max=2.0, seed=seed)
tr.use_graph = False
pl = G.GoldenPlanner(tr, n_samples=64, seed=seed)
pl.sample_elite = True
RNG = rng_of_golden(pl, tr)
cv, ix = wmcfg.defaults(), wmcfg.CFG_IDX
assert [cv[ix["G_H"] + h] for h in range(8)] == [int(v) for v in pl.g_h] and cv[ix["R_MAX"]] == int(pl.r_max)
assert [cv[ix["G_K"] + k] for k in range(5)] == [int(v) for v in tr.G_k]

# ---------------------------------------------------------------- script: boot
pg = Program(NL)
img = Chip(pg).build().image()
s = Script()
uw = []
for w in img:
    uw += [w & M32, w >> 32]
s.run(OP["LOAD"], 0x60, len(img), payload=uw, cid=0x60)
s.run(OP["INIT"], cid=0x01)
st = snapshot(tr, pl)
for tid in range(2 * len(TNAMES)):
    s.run(OP["LOAD"], tid, payload=target_words(st, tid, RNG))
s.run(OP["LOAD"], T_OBSNORM, payload=target_words(st, T_OBSNORM, RNG))
s.run(OP["READ"], T_FULL, out=full_words(st, RNG))
print(f"boot: {len(s.lines)} lines ({time.time() - t_start:.0f}s)", flush=True)

# ---------------------------------------------------------------- one acting episode, chip in the loop
step = {"t": 0}
zero_x = G.BV(torch.zeros(1, 128, dtype=torch.int64), torch.zeros(1, 1, dtype=torch.int64))


def chip_ctrl(kind, x):
    if kind == "reset":
        pl.reset()
        s.run(OP["LOAD"], T_X, payload=latent_words(zero_x), cid=0x22)
        s.run(OP["LOAD"], T_MEAN, payload=[0] * 24, cid=0x23)
    elif kind == "observe":
        o = G.from_float(torch.as_tensor(np.asarray(x, np.float64)).view(1, -1), G.S_BITS)
        pl.observe(np.asarray(x, np.float64))
        s.run(OP["OBSERVE"], payload=obs_words(o), cid=step["t"])
    elif kind == "act":
        a = pl.act()
        s.run(OP["PLAN"], 1, 64, out=act_words(a.tolist()), cid=step["t"])
        return (a.double() / 2 ** 14).cpu().numpy()
    elif kind == "commit":
        aq = torch.as_tensor(np.floor(np.asarray(x) * 2 ** 14 + 0.5), dtype=torch.int64, device=dev)
        pl.commit(aq)
        s.run(OP["COMMIT"], payload=act_words(aq.tolist()), cid=step["t"])
        step["t"] += 1
        if step["t"] % 25 == 0:
            s.run(OP["READ_LATENT"], out=latent_words(G.BV(pl.x.m.cpu(), pl.x.e.cpu())))


o, a, r, R = record(chip_ctrl, 5, args.steps)
if args.steps == 250:                                                  # (short smoke runs: replay unchanged)
    replay["o"].append(o), replay["a"].append(a), replay["r"].append(r)
st = snapshot(tr, pl)
s.run(OP["READ"], T_FULL, out=full_words(st, RNG))
print(f"episode: {args.steps} steps, return {R:.1f}, {len(s.lines)} lines ({time.time() - t_start:.0f}s)", flush=True)

# ---------------------------------------------------------------- TRAIN updates; batch k + 1 received during TRAIN k
g = np.random.default_rng(seed + 1)
Os, As, Rs = (np.stack(replay[k]) for k in ("o", "a", "r"))
E, Tn = Os.shape[:2]
plan = []
for _ in range(args.updates):
    e = g.integers(0, E, 8)
    t0 = g.integers(0, Tn - 49 + 1, 8)
    tt = t0[:, None] + np.arange(49)
    ob = torch.tensor(Os[e[:, None], tt])
    ac = torch.tensor(np.floor(As[e[:, None], tt] * 2 ** 14 + 0.5), dtype=torch.int64)
    rw = torch.tensor(np.floor(Rs[e[:, None], tt] * 2 ** 16 + 0.5), dtype=torch.int64)
    plan.append((ob, ac, rw, int(g.integers(8, 17))))
s.run(OP["LOAD_BATCH"], 0, payload=batch_words(*plan[0][:3]), cid=0x5B)
for k, (ob, ac, rw, b0) in enumerate(plan):
    tr.update(ob, ac, rw, b0)
    s.cmd(OP["TRAIN"], k % 2, b0, cid=0x1000 + k)
    if k + 1 < len(plan):
        s.cmd(OP["LOAD_BATCH"], (k + 1) % 2, 0)
        s.fin(batch_words(*plan[k + 1][:3]))
    s.wait()
    s.status(done=1, err=E_OK, op=OP["TRAIN"])
    st = snapshot(tr, pl)
    s.run(OP["READ"], T_OPT, out=target_words(st, T_OPT, RNG))
    if (k + 1) % args.full_every == 0 or k + 1 == len(plan):
        s.run(OP["READ"], T_FULL, out=full_words(st, RNG))
        print(f"  update {k + 1}: {len(s.lines)} lines ({time.time() - t_start:.0f}s)", flush=True)
s.run(OP["READ"], T_RNG, out=target_words(st, T_RNG, RNG))
s.run(OP["READ_LATENT"], out=latent_words(x_of(st)))
assert G.STATS["acc_sat"] == 0, G.STATS["acc_sat"]
s.status(done=1, sat=0)                                                # A4: no accumulator saturation
s.write(OUT / f"{args.tag}.hex")
print(f"{args.tag}: {args.steps} steps, {args.updates} updates, {len(s.lines)} lines ({time.time() - t_start:.0f}s)")
