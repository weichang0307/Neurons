"""Phase-7 system test of wm_top through the AXI4-Lite host interface only (tb/top/tb_top.sv).

  boot       ID / CFG_INFO, NOT_READY before microcode, LOAD 0x60 (microcode image), CONFIG writes, INIT and its
             reset state read back (READ 0x21, 0x22, 0x23, 0x50, 0x51), LOAD of every tensor (0x00-0x1B) and the
             observation normalizer (0x20), READ round trips
  00-09      golden OBSERVE / PLAN_train / COMMIT x 3, PLAN_eval: payloads into FIFO_IN, the PLAN action out of
             FIFO_OUT, x (READ_LATENT), plan mean and RNG counters checked after every command
  interface  error codes (opcode, length, target, not ready, busy), the busy rule with a LOAD_BATCH received
             during PLAN, CONFIG write while busy, IRQ enable / W1C, SNAPSHOT / RESTORE
  12-15      post-TRAIN state loaded through LOAD (weights, normalizers, x, plan mean, RNG, optimizer registers);
             golden OBSERVE, PLAN_eval, IMAGINE (14) and ENCODE (15, the batch received during PLAN)
  abort      ABORT of a running PLAN, SOFT_RESET, chip usable afterwards
TRAIN through the host interface needs AdamW state transfer (phase 8); TRAIN itself is tested in run_trn.
"""
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import wmcfg  # noqa: E402
from wmhost import (A_CTRL, A_FIL, A_FOL, A_ID, A_INFO, A_IEN, A_IST, E_ABRT, E_BUSY, E_LEN, E_NRDY,  # noqa: E402
                    E_OK, E_OPC, E_TGT, M32, Script, act_words, batch_words, full_words, latent_words, mean_bytes,
                    rng_of_config, target_words, x_of)
from wmasm import Program  # noqa: E402
from wmchip import (NL, OP, T_FULL, T_MEAN, T_OBSNORM, T_OPT, T_RNG, T_X,  # noqa: E402
                    TNAMES, Chip, latent_bytes, q32_bytes, to_words, vec_bytes)

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from neurons.hw import golden as G  # noqa: E402

G.CFG["arx_streams"] = (3, 4)
G.CFG["gbuf_block"] = 16
VDIR = ROOT / "outputs/wm_chip_v2/vectors_arx_gb16"
OUT = ROOT / "rtl/build/vec"
T = lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731
cfg = json.loads((VDIR / "config.json").read_text())
cmds = cfg["commands"]
RC = cfg["rng"]
def st_load(stem):
    st = np.load(VDIR / f"{stem}_state_pre.npz")
    P = {}
    for k in st.files:
        if k.startswith("W.") and k.endswith(".m"):
            nm = k[2:-2]
            P[nm] = G.QTensor(torch.from_numpy(st[k]).to(torch.int64), int(st[f"W.{nm}.e"]))
    return st, P


def st_post(stem):
    return np.load(VDIR / f"{stem}_state_post.npz")


def golden_wm(st, P):
    wm = G.GoldenWM({k: v for k, v in P.items() if not k.startswith("vt")}, torch.zeros(15), torch.ones(15),
                    torch.zeros(128), torch.ones(128), "cpu")
    wm.z_mu = torch.from_numpy(st["reg.z_mu"]).to(torch.int64)
    wm.z_sd = torch.from_numpy(st["reg.z_sd"]).to(torch.int64).clamp_min(1)
    wm.obs_mu = G.QTensor(torch.from_numpy(st["reg.obs_mu.m"]).to(torch.int64), int(st["reg.obs_mu.e"]))
    wm.obs_isd = G.QTensor(torch.from_numpy(st["reg.obs_isd.m"]).to(torch.int64), int(st["reg.obs_isd.e"]))
    return wm


def stem(i):
    return f"{i:02d}_{cmds[i]['command']}"                   # (IMAGINE's "n" is its lane count)


def reconstruct_obs(wm, rec):
    """o (BV16) from the norm_obs product record: in = align(o - mu) * isd exactly (as gen_cmd_vectors)."""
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


# ---------------------------------------------------------------- chip image and golden constants
pg = Program(NL)
chip = Chip(pg)
img = chip.build().image()
cv = wmcfg.defaults()
ix = wmcfg.CFG_IDX
s = Script()
S0, P0 = st_load(stem(0))
wm = golden_wm(S0, P0)
gp = G.GoldenPlanner(wm, n_samples=64, seed=0)
assert gp.rng_eps.base == RC["planner_eps"]["base"] and gp.rng_pick.base == RC["planner_pick"]["base"]
assert [cv[ix["G_H"] + h] for h in range(8)] == [int(v) for v in gp.g_h]
assert (cv[ix["C_V"]], cv[ix["R_MAX"]], cv[ix["STD_INIT"]], cv[ix["STD_MIN"]], cv[ix["TAU_SHIFT"]]) == \
       (int(gp.c_v), int(gp.r_max), int(gp.std_init), int(gp.std_min), int(gp.tau_shift))

# ================================================================ boot
s.rd(A_ID, 0x574D0002)
s.rd(A_INFO, 1 << 28 | 128 << 20 | 6 << 16 | 15 << 8 | 128)
s.status(busy=0, done=0, err=0, ucode=0, rx=0, free=3)
s.rd(A_FIL, 64)
s.refuse(OP["INIT"], 0, 0, E_NRDY)                                    # no microcode yet
s.refuse(OP["LOAD"], 0x60, 0, E_LEN)                                  # zero-length image
uw = []
for w in img:
    uw += [w & M32, w >> 32]
s.run(OP["LOAD"], 0x60, len(img), payload=uw, cid=0x60)
s.status(ucode=1)
for i, v in enumerate(cv):                                            # CONFIG: write all, read back
    s.wr(0x100 + 4 * i, v)
for i, v in enumerate(cv):
    s.rd(0x100 + 4 * i, v)
s.wr(A_IEN, 0x7)
s.run(OP["INIT"], cid=0x01)
s.irq(1)
s.rd(A_IST, 0x1, 0x1)
s.wr(A_IST, 0x7)
s.irq(0)
s.wr(A_IEN, 0x0)
RNG = rng_of_config(cfg)
assert int(x_of(S0).m.abs().max()) == 0 and int(S0["reg.n_upd"]) == 0


def load_tensors(st, readback=()):
    for tid in range(2 * len(TNAMES)):
        words = target_words(st, tid, RNG)
        s.run(OP["LOAD"], tid, payload=words)
        if tid in readback:
            s.run(OP["READ"], tid, out=words)


# INIT state (RNG from the seed, counters 0, x 0, plan mean 0, z normalizer mu 0 / sd 1, beta powers 1, empty
# gradient buffers, AdamW state 0 and fresh) + the tensors and observation normalizer = golden 00 pre-state
load_tensors(S0, readback={0x00, 0x01, 0x08, 0x0A, 0x13, 0x1A})
s.run(OP["LOAD"], T_OBSNORM, payload=target_words(S0, T_OBSNORM, RNG))
s.run(OP["READ"], T_OBSNORM, out=target_words(S0, T_OBSNORM, RNG))
s.run(OP["READ"], T_FULL, out=full_words(S0, RNG))


def plan_regs(stp):
    return (int(stp["rng.planner_eps.ctr"]), int(stp["rng.planner_pick.ctr"]),
            torch.from_numpy(stp["plan.main.mean"]).to(torch.int64))


def train_batch(stem_):
    z = np.load(VDIR / f"{stem_}_inputs.npz")
    return batch_words(torch.from_numpy(z["obs"]), torch.from_numpy(z["act_q14"]), torch.from_numpy(z["rew_q16"]))


N = cfg["planner_samples"]
assert N == 64
# spec A3 at 200 MHz: PLAN N = 128 <= 20 ms, N = 64 <= 10 ms, TRAIN <= 20 ms, OBSERVE + COMMIT <= 0.2 ms
BUDGET = {"PLAN128": 4_000_000, "PLAN64": 2_000_000, "TRAIN": 4_000_000, "OBSERVE": 20_000, "COMMIT": 20_000}
enc = np.load(VDIR / "15_ENCODE_io.npz")
batch15 = batch_words(torch.from_numpy(enc["obs"]), torch.from_numpy(enc["act_q14"]), torch.zeros(NL, 49, dtype=torch.int64))
b0_of = {"10_TRAIN_fresh": 8, "11_TRAIN": 13}
batches = {k: train_batch(k) for k in b0_of}

# ================================================================ golden commands 00-15, chained
x = x_of(S0)
for i, c in enumerate(cmds):
    nm = stem(i)
    Si, _ = st_load(nm)
    post = st_post(nm)
    assert torch.equal(x_of(Si).m, x.m), f"state chain broken before {nm}"
    xp = x_of(post)
    if c["command"] == "OBSERVE":
        wmi = golden_wm(Si, st_load(nm)[1])
        o = reconstruct_obs(wmi, np.load(VDIR / f"{nm}.npz"))
        assert torch.equal(wmi.assimilate(x, wmi.norm_obs(o)).m, xp.m)
        s.run(OP["OBSERVE"], payload=to_words(latent_bytes(o.m[0].tolist(), int(o.e[0, 0]))), cid=i)
        s.budget(BUDGET["OBSERVE"])
    elif c["command"] == "COMMIT":
        s.run(OP["COMMIT"], payload=act_words(c["action_q14"]), cid=i)
        s.budget(BUDGET["COMMIT"])
    elif c["command"].startswith("PLAN"):
        train = c["command"] == "PLAN_train"
        gpi = G.GoldenPlanner(golden_wm(Si, st_load(nm)[1]), n_samples=N, seed=0)
        c1, c2, mean = plan_regs(Si)
        gpi.N, gpi.E, gpi.x, gpi.sample_elite = N, min(64, max(2, N // 4)), x, train
        gpi.mean.copy_(mean), gpi.rng_eps.ctr.fill_(c1), gpi.rng_pick.ctr.fill_(c2)
        act = gpi.act()
        if "result_action_q14" in c:
            assert act.tolist() == c["result_action_q14"]
        c1p, c2p, meanp = plan_regs(post)
        assert torch.equal(gpi.mean, meanp) and int(gpi.rng_eps.ctr) == c1p and int(gpi.rng_pick.ctr) == c2p
        if i == 9:
            # ---- busy rule while this PLAN runs: refused commands, CONFIG write, LOAD_BATCH of TRAIN 10's batch
            s.cmd(OP["PLAN"], int(train), N, cid=i)
            s.status(busy=1, err=E_OK, op=OP["PLAN"])
            s.refuse(OP["OBSERVE"], 0, 0, E_BUSY, busy=1)
            s.refuse(OP["READ_LATENT"], 0, 0, E_BUSY, busy=1)
            s.wr(0x100, 5)                                            # CONFIG while busy: refused
            s.status(busy=1, err=E_BUSY)
            s.rd(0x100, 0)
            s.refuse(OP["LOAD_BATCH"], 2, 0, E_TGT, busy=1)
            s.cmd(OP["LOAD_BATCH"], 0, 0)                             # accepted: receive runs during PLAN
            s.status(busy=1, err=E_OK, rx=1, op=OP["PLAN"])
            s.refuse(OP["LOAD_BATCH"], 1, 0, E_BUSY, busy=1)          # one receive at a time
            s.fin(batches["10_TRAIN_fresh"])
            s.status(busy=1, err=E_BUSY, rx=0, free=2)                # slot 0 full, PLAN still running; ERR
                                                                      # holds until the next CMD write
            s.fout(act_words(act.tolist()))
            s.wait()
            s.status(done=1, err=E_BUSY, op=OP["PLAN"], free=2)
        elif i == 13:                                            # ENCODE's batch arrives during this PLAN
            s.cmd(OP["PLAN"], int(train), N, cid=i)
            s.cmd(OP["LOAD_BATCH"], 0, 0)
            s.fin(batch15)
            s.fout(act_words(act.tolist()))
            s.wait()
            s.status(done=1, err=E_OK, free=2)
        else:
            s.run(OP["PLAN"], int(train), N, out=act_words(act.tolist()), cid=i)
            s.budget(BUDGET["PLAN64"])
        s.run(OP["READ"], T_MEAN, out=to_words(mean_bytes(meanp)))
        s.run(OP["READ"], T_RNG, out=target_words(post, T_RNG, RNG))
    elif c["command"].startswith("TRAIN"):
        b0, slot = b0_of[nm], (0 if i == 10 else 1)
        assert all(np.array_equal(Si[k], st_post(stem(i - 1))[k]) for k in Si.files if not k.startswith("grad."))
        s.cmd(OP["TRAIN"], slot, b0, cid=i)
        s.status(busy=1, err=E_OK, op=OP["TRAIN"])
        if i == 10:                                              # 11's batch into slot 1 during TRAIN 10
            s.refuse(OP["LOAD_BATCH"], 0, 0, E_BUSY, busy=1)          # the slot TRAIN reads
            s.cmd(OP["LOAD_BATCH"], 1, 0)
            s.fin(batches["11_TRAIN"])
            s.status(busy=1, err=E_OK, rx=0, free=0)                  # both slots full
        s.wait()
        s.budget(BUDGET["TRAIN"])
        s.status(done=1, err=E_OK, op=OP["TRAIN"], free=1 if i == 10 else 3)   # TRAIN frees its slot
        s.rd(A_IST, 0x5, 0x5)                                         # DONE and STAGE_FREE events
        s.wr(A_IST, 0x7)
        s.run(OP["READ"], T_OPT, out=target_words(post, T_OPT, RNG))
        s.run(OP["READ"], T_RNG, out=target_words(post, T_RNG, RNG))
        if i == 11:
            s.run(OP["READ"], T_FULL, out=full_words(post, RNG))           # full post-state of the second TRAIN
    elif c["command"] == "IMAGINE":
        io = np.load(VDIR / "14_IMAGINE_io.npz")
        x0 = G.BV(torch.from_numpy(io["start_m"]), torch.from_numpy(io["start_e"]))
        acts = torch.from_numpy(io["act_q14"])
        n, H = acts.shape[:2]
        pin = b"".join(latent_bytes(x0.m[k].tolist(), int(x0.e[k, 0])) for k in range(n))
        pin += b"".join(vec_bytes(acts[k, h].tolist()) for k in range(n) for h in range(H))
        pout = to_words(b"".join(q32_bytes([int(io["r"][k, h]), int(io["v"][k, h])]) for k in range(n) for h in range(H)))
        pout += to_words(b"".join(latent_bytes(io["z_m"][k, h].tolist(), int(io["z_e"][k, h, 0]))
                                  for k in range(n) for h in range(H)))
        s.run(OP["IMAGINE"], n | 0x10, H, payload=to_words(pin), out=pout, cid=i)
    elif c["command"] == "ENCODE":
        pout = to_words(b"".join(latent_bytes(enc["z_m"][k, t].tolist(), int(enc["z_e"][k, t, 0]))
                                 for k in range(NL) for t in range(49)))
        pout += to_words(b"".join(q32_bytes([int(enc["r"][k, t]), int(enc["v"][k, t])])
                                  for k in range(NL) for t in range(49)))
        s.run(OP["ENCODE"], 0 | 0x02, 49, out=pout, cid=i)
        s.status(free=2)                                              # ENCODE leaves the batch in place
    else:
        raise ValueError(c["command"])
    s.run(OP["READ_LATENT"], out=latent_words(xp))
    x = xp
S_END = st_post(stem(len(cmds) - 1))
s.run(OP["READ"], T_FULL, out=full_words(S_END, RNG))                     # A1: full state after the 16 commands
s.status(done=1, sat=0)                                                # A4: no accumulator saturation

# ================================================================ interface checks (idle chip)
s.refuse(0x00, 0, 0, E_OPC)
s.refuse(0x0E, 0, 0, E_OPC)
s.refuse(0x7F, 0, 0, E_OPC)
s.refuse(OP["PLAN"], 0, 32, E_LEN)
s.refuse(OP["PLAN"], 2, 64, E_TGT)
s.refuse(OP["TRAIN"], 1, 13, E_NRDY)                                  # slot 1 empty
s.refuse(OP["TRAIN"], 0, 7, E_LEN)
s.refuse(OP["TRAIN"], 0, 17, E_LEN)
s.refuse(OP["IMAGINE"], 0, 16, E_LEN)
s.refuse(OP["IMAGINE"], 9, 16, E_LEN)
s.refuse(OP["IMAGINE"], 8, 65, E_LEN)
s.refuse(OP["ENCODE"], 1, 49, E_NRDY)
s.refuse(OP["ENCODE"], 0, 50, E_LEN)
s.refuse(OP["SNAPSHOT"], 4, 0, E_TGT)
for tid in (0x24, 0x48, 0x4A, 0x60 + 1, 0x7E):                       # targets without a program (0x48-0x4B: the V
    for op in (OP["LOAD"], OP["READ"]):                              # target has no AdamW state)
        s.cmd(op, tid, 0)
        s.wait()
        s.status(done=0, err=E_TGT)
x15, mean15 = x_of(S_END), plan_regs(S_END)[2]
s.run(OP["SNAPSHOT"], 2)                                              # slot 2 = state after 15
# evaluation PLAN with N = 128 (E = 32) from the final state against the golden planner; budget A3
gpe = G.GoldenPlanner(golden_wm(S_END, st_load("15_ENCODE")[1]), n_samples=128, seed=0)
c1, c2, mean = plan_regs(S_END)
gpe.N, gpe.E, gpe.x, gpe.sample_elite = 128, 32, x15, False
gpe.mean.copy_(mean), gpe.rng_eps.ctr.fill_(c1), gpe.rng_pick.ctr.fill_(c2)
act = gpe.act()
s.run(OP["PLAN"], 0, 128, out=act_words(act.tolist()), cid=0x128)
s.budget(BUDGET["PLAN128"])
s.run(OP["READ"], T_MEAN, out=to_words(mean_bytes(gpe.mean)))

# ================================================================ full-state LOAD: TRAIN 11 again from its pre-state
S11 = st_load("11_TRAIN")[0]
s.run(OP["LOAD"], T_FULL, payload=full_words(S11, RNG))
s.run(OP["READ"], T_FULL, out=full_words(S11, RNG))
s.run(OP["LOAD_BATCH"], 1, payload=batches["11_TRAIN"], cid=0x111)
s.run(OP["TRAIN"], 1, 13, cid=0x11B)
s.run(OP["READ"], T_FULL, out=full_words(st_post("11_TRAIN"), RNG))
# SNAPSHOT / RESTORE: slot 2 still holds the state after 15
x11 = x_of(st_post("11_TRAIN"))
s.run(OP["SNAPSHOT"], 1)
s.run(OP["RESTORE"], 2)
s.run(OP["READ_LATENT"], out=latent_words(x15))
s.run(OP["READ"], T_MEAN, out=to_words(mean_bytes(mean15)))
s.run(OP["RESTORE"], 1)
s.run(OP["READ"], T_X, out=latent_words(x11))

# ================================================================ ABORT and SOFT_RESET
s.run(OP["LOAD_BATCH"], 0, payload=batch15, cid=0x5B)
s.cmd(OP["PLAN"], 0, 128, cid=0xA0)
s.idle(20000)
s.wr(A_CTRL, 0x2)                                                      # ABORT
s.wait()
s.status(busy=0, done=0, err=E_ABRT, free=2)
s.rd(A_FOL, 0)
s.wr(A_CTRL, 0x1)                                                      # SOFT_RESET: clears status and stage
s.status(busy=0, done=0, err=E_OK, free=3, ucode=1)
s.run(OP["READ_LATENT"], out=latent_words(x11))
s.run(OP["RESTORE"], 2)
s.run(OP["READ_LATENT"], out=latent_words(x15))
s.write(OUT / "sys_seq.hex")
print(f"sys_seq: microcode {len(img)} words, {len(s.lines)} lines")
