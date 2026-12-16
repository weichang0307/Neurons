"""Command test: OBSERVE (0x02), PLAN (0x03) and COMMIT (0x04) as microcode programs, run on the golden vector
sequence outputs/wm_chip_v2/vectors_arx_gb16 (00 OBSERVE, 01 PLAN_train, 02 COMMIT, ..., 09 PLAN_eval).

The chip state after every command is checked against the golden snapshot <NN>_<cmd>_state_post.npz: x, and for
PLAN the plan mean, the stream-1/2 counters and the returned action. Commands stop before the first TRAIN.
PLAN runs N / 8 batches of 8 samples (one per lane) through H = 8 imagined steps, 3 iterations.
The raw observation of an OBSERVE is not stored; it is reconstructed exactly from the first record
(norm_obs product (o - mu) * isd) and checked by recomputing norm_obs.
"""
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rtl/scripts"))
from neurons.hw import golden as G  # noqa: E402
from wmasm import Program  # noqa: E402
from wmchip import NL, OP, TNAMES, Chip, latent_bytes, to_words, vec_bytes  # noqa: E402

G.CFG["arx_streams"] = (3, 4)
G.CFG["gbuf_block"] = 16
VDIR = ROOT / "outputs/wm_chip_v2/vectors_arx_gb16"
OUT = ROOT / "rtl/build/vec"
T = lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731
OP_OBSERVE, OP_PLAN, OP_COMMIT = OP["OBSERVE"], OP["PLAN"], OP["COMMIT"]
cfg = json.loads((VDIR / "config.json").read_text())
cmds = cfg["commands"]
# commands up to the first one that changes the weights (TRAIN); later ones need phase-6 TRAIN on chip
NCMD = next(i for i, c in enumerate(cmds) if c["command"].startswith("TRAIN"))


def load_state(stem):
    st = np.load(VDIR / f"{stem}_state_pre.npz")
    P = {}
    for k in st.files:
        if k.startswith("W.") and k.endswith(".m"):
            nm = k[2:-2]
            P[nm] = G.QTensor(torch.from_numpy(st[k]).to(torch.int64), int(st[f"W.{nm}.e"]))
    reg = {k: st[k] for k in st.files if k.startswith("reg.")}
    return P, reg


def x_of(path):
    st = np.load(path)
    return G.BV(torch.from_numpy(st["plan.main.x.m"]).to(torch.int64).view(1, -1),
                torch.from_numpy(st["plan.main.x.e"]).to(torch.int64).view(1, 1))


def stem(i):
    c = cmds[i]
    return f"{c['n']:02d}_{c['command']}"


P, reg = load_state(stem(0))
wm = G.GoldenWM({k: v for k, v in P.items() if not k.startswith("vt")}, torch.zeros(15), torch.ones(15),
                torch.zeros(128), torch.ones(128), "cpu")
wm.z_mu = torch.from_numpy(reg["reg.z_mu"]).to(torch.int64)
wm.z_sd = torch.from_numpy(reg["reg.z_sd"]).to(torch.int64).clamp_min(1)
wm.obs_mu = G.QTensor(torch.from_numpy(reg["reg.obs_mu.m"]).to(torch.int64), int(reg["reg.obs_mu.e"]))
wm.obs_isd = G.QTensor(torch.from_numpy(reg["reg.obs_isd.m"]).to(torch.int64), int(reg["reg.obs_isd.e"]))


def reconstruct_obs(rec: np.lib.npyio.NpzFile) -> G.BV:
    """o (BV16) from the norm_obs product record: in = align(o - mu) * isd exactly."""
    in_m, in_e = torch.from_numpy(rec["000000_in_m"]).to(torch.int64), int(rec["000000_in_e"].reshape(-1)[0])
    isd, mu = wm.obs_isd, wm.obs_mu
    assert torch.all(in_m % isd.m.view(1, -1) == 0)
    dlt = in_m // isd.m.view(1, -1)
    er = in_e - int(isd.e)
    o_er = dlt + G.shift(mu.m.view(1, -1), int(mu.e) - er)
    for t in range(0, 40):
        if torch.all(o_er % (1 << t) == 0) and int((o_er >> t).abs().max()) <= 32767:
            o = G.BV(o_er >> t, T([[er + t]]))
            if torch.equal(wm.norm_obs(o).m, torch.from_numpy(rec["000000_out_m"]).to(torch.int64)):
                return o
    raise RuntimeError("observation not reconstructible")


# ---------------------------------------------------------------- unified chip image and layout
pg = Program(NL)
chip = Chip(pg)
for nm in TNAMES:
    pg.load_tensor(chip.Tn[nm], P[nm + ".w"], P[nm + ".b"], clear_grads=False)
uc = chip.build()
img = uc.image()
V, X, ZR = chip.V, chip.P["X"], chip.ZR


def plan_state(stem_, post=False):
    st = np.load(VDIR / f"{stem_}_state_{'post' if post else 'pre'}.npz")
    return int(st["rng.planner_eps.ctr"]), int(st["rng.planner_pick.ctr"]), torch.from_numpy(st["plan.main.mean"]).to(torch.int64)

# ---------------------------------------------------------------- script
pg.comment(0, 1)
pg.load_ucode(img)
x = x_of(VDIR / f"{stem(0)}_state_pre.npz")
pg.load_vec(X, x.m, x.e)
pg.load_vec(chip.P["MU"], wm.obs_mu.m.view(1, -1), T([[int(wm.obs_mu.e)]]))
pg.load_vec(chip.P["ISD"], wm.obs_isd.m.view(1, -1), T([[int(wm.obs_isd.e)]]))
pg.load_vec(chip.P["ONE"], T([[1]]), T([[0]]))
# planner configuration and state, z normalizer registers ({hi, lo} 16-bit halves)
gp = G.GoldenPlanner(wm, n_samples=64, seed=0)
rc = cfg["rng"]
assert gp.rng_eps.base == rc["planner_eps"]["base"] and gp.rng_pick.base == rc["planner_pick"]["base"]
pg.plan_cfg(gp.rng_eps.base, gp.rng_pick.base, gp.g_h, gp.c_v, gp.r_max, gp.std_init, gp.std_min, gp.tau_shift)
pg.plan_state(*plan_state(stem(0)))
zi = wm.z_isd()
assert int(zi.max()) < (1 << 32) and int(wm.z_mu.abs().max()) < (1 << 31)
pg.load_vec(ZR[0], (wm.z_mu >> 16).view(1, -1), T([[0]]))
pg.load_vec(ZR[1], (wm.z_mu & 0xFFFF).view(1, -1), T([[0]]))
pg.load_vec(ZR[2], (zi >> 16).view(1, -1), T([[0]]))
pg.load_vec(ZR[3], (zi & 0xFFFF).view(1, -1), T([[0]]))
n_run = 0
import os  # noqa: E402
for i, c in enumerate(cmds[:int(os.environ.get("NCMD_DBG", NCMD))]):
    pre, post = x_of(VDIR / f"{stem(i)}_state_pre.npz"), x_of(VDIR / f"{stem(i)}_state_post.npz")
    Pi, _ = load_state(stem(i))
    assert all(torch.equal(Pi[k].m, P[k].m) and int(Pi[k].e) == int(P[k].e) for k in P), "weights changed"
    assert torch.equal(pre.m, x.m) and torch.equal(pre.e, x.e), f"state chain broken before {stem(i)}"
    if c["command"] == "OBSERVE":
        o = reconstruct_obs(np.load(VDIR / f"{stem(i)}.npz"))
        assert torch.equal(wm.assimilate(x, wm.norm_obs(o)).m, post.m)
        pg.comment(c["n"], OP_OBSERVE)
        pg.fifo_in(to_words(latent_bytes(o.m[0].tolist(), int(o.e[0, 0]))))
        pg.command(OP_OBSERVE)
        pg.check_vec(V["o"], o.m, o.e)                                    # payload unpacked by the DMA
        pg.check_vec(V["on"], wm.norm_obs(o).m, wm.norm_obs(o).e)
    elif c["command"] == "COMMIT":
        a = T([c["action_q14"]])
        assert torch.equal(wm.evolve(x, G.BV(a, T([[-14]]))).m, post.m)
        pg.comment(c["n"], OP_COMMIT)
        pg.fifo_in(to_words(vec_bytes(a[0].tolist())))
        pg.command(OP_COMMIT)
    else:                                                                # PLAN_train / PLAN_eval
        assert torch.equal(pre.m, post.m), f"{stem(i)} changed x"
        train = c["command"] == "PLAN_train"
        N = cfg["planner_samples"]
        c1, c2, mean = plan_state(stem(i))
        gp.N, gp.E = N, min(64, max(2, N // 4))
        gp.x, gp.sample_elite = x, train
        gp.mean.copy_(mean), gp.rng_eps.ctr.fill_(c1), gp.rng_pick.ctr.fill_(c2)
        act = gp.act()
        c1p, c2p, meanp = plan_state(stem(i), post=True)
        assert torch.equal(gp.mean, meanp) and int(gp.rng_eps.ctr) == c1p and int(gp.rng_pick.ctr) == c2p
        if "result_action_q14" in c:
            assert act.tolist() == c["result_action_q14"], (act.tolist(), c["result_action_q14"])
        pg.comment(c["n"], OP_PLAN, int(train), N)
        pg.command(OP_PLAN, int(train), N)
        pg.fifo_out(to_words(vec_bytes(act.tolist())))
        pg.check_vec(V["pa"], act.view(1, -1), T([[-14]]))
        pg.plan_state(c1p, c2p, meanp, check=True)
    pg.fifo_drained()
    pg.check_vec(X, post.m, post.e)
    x = post
    n_run += 1
# extra: evaluation PLAN with N = 128 (E = 32) from the final state; golden planner only (not in the vectors)
c1, c2, mean = plan_state(stem(NCMD - 1), post=True)
gp.N, gp.E, gp.x, gp.sample_elite = 128, 32, x, False
gp.mean.copy_(mean), gp.rng_eps.ctr.fill_(c1), gp.rng_pick.ctr.fill_(c2)
act = gp.act()
pg.comment(99, OP_PLAN, 0, 128)
pg.command(OP_PLAN, 0, 128)
pg.fifo_out(to_words(vec_bytes(act.tolist())))
pg.check_vec(V["pa"], act.view(1, -1), T([[-14]]))
pg.plan_state(int(gp.rng_eps.ctr), int(gp.rng_pick.ctr), gp.mean, check=True)
n_run += 1
pg.fifo_drained()
pg.write(OUT / "cmd_seq.hex")
print(f"cmd_seq: {n_run} commands, microcode {len(img)} words (code {len(uc.code)}, descriptors "
      f"{sum(len(d) for d in uc.descs)}), {len(pg.lines)} lines")
