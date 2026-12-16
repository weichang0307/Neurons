"""Host side of the WM chip (spec 9.5, 9.6): payload bytes of every LOAD / READ target and command, built from a
chip state given as a dict of int64 arrays with the golden snapshot keys (scripts/hw_golden_vectors.py):
  W.<t>.{w,b}.{m,e}, adam.<t>.{w,b}.{m,m_e,c,T}, reg.{obs_mu,obs_isd}.{m,e}, reg.{z_mu,z_sd}, reg.beta{1,2}_pow.{wm,v},
  reg.n_upd, plan.main.{x.m,x.e,mean}, rng.<stream>.ctr
plus the RNG bases and ARX keys (rng = {name: (base, keys)}, names planner_eps, planner_pick, backward, optimizer).
"""
from __future__ import annotations

import pathlib
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from wmchip import (FULL_STATE, NL, T_ADAM, T_MEAN, T_OBSNORM, T_OPT, T_RNG, T_X, T_ZNORM, TNAMES,  # noqa: E402
                    latent_bytes, pack_batch, q32_bytes, tensor_bytes, to_words, vec_bytes)

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from neurons.hw import golden as G  # noqa: E402

M32 = 0xFFFFFFFF
STREAMS = ("planner_eps", "planner_pick", "backward", "optimizer")


def rng_of_config(cfg):
    return {nm: (cfg["rng"][nm]["base"], cfg["rng"][nm]["arx_keys"]) for nm in STREAMS}


def rng_of_golden(pl, tr):
    return {nm: (int(r.base), list(getattr(r, "keys", None) or [])) for nm, r in
            zip(STREAMS, (pl.rng_eps, pl.rng_pick, tr.rng_b, tr.rng_o))}


def snapshot(tr, pl) -> dict:
    """Chip state of a golden trainer + planner, as int64 numpy arrays (golden snapshot keys)."""
    a = {}
    for k, v in tr.P.items():
        a[f"W.{k}.m"], a[f"W.{k}.e"] = v.m, v.e
    for k, s in tr.adam.items():
        a[f"adam.{k}.m"], a[f"adam.{k}.m_e"], a[f"adam.{k}.c"], a[f"adam.{k}.T"] = s.m.m, s.m.e, s.c, s.T
    for nm in ("obs_mu", "obs_isd"):
        v = getattr(tr, nm)
        a[f"reg.{nm}.m"], a[f"reg.{nm}.e"] = v.m, v.e
    a["reg.z_mu"], a["reg.z_sd"] = tr.z_mu, tr.z_sd
    for g in ("wm", "v"):
        a[f"reg.beta1_pow.{g}"], a[f"reg.beta2_pow.{g}"] = torch.tensor(tr.p1[g]), torch.tensor(tr.p2[g])
    a["reg.n_upd"] = torch.tensor(tr.n_upd)
    a["plan.main.x.m"], a["plan.main.x.e"], a["plan.main.mean"] = pl.x.m, pl.x.e, pl.mean
    for nm, r in zip(STREAMS, (pl.rng_eps, pl.rng_pick, tr.rng_b, tr.rng_o)):
        a[f"rng.{nm}.ctr"] = r.ctr
    return {k: (v if torch.is_tensor(v) else torch.as_tensor(v)).to(torch.int64).cpu().numpy() for k, v in a.items()}


def x_of(st) -> G.BV:
    return G.BV(torch.from_numpy(np.asarray(st["plan.main.x.m"])).to(torch.int64).view(1, -1),
                torch.from_numpy(np.asarray(st["plan.main.x.e"])).to(torch.int64).view(1, 1))


def latent_words(xs: G.BV, k=0):
    return to_words(latent_bytes(xs.m[k].tolist(), int(xs.e[k, 0])))


def act_words(a):
    return to_words(vec_bytes([int(v) for v in a]))


def obs_words(o: G.BV):
    return to_words(latent_bytes(o.m[0].tolist(), int(o.e[0, 0])))


def mean_bytes(mean):
    return vec_bytes(torch.as_tensor(np.asarray(mean)).reshape(-1).tolist())


def rng_words(rng, ctrs):
    w = []
    for nm, c in zip(STREAMS, ctrs):
        w += [rng[nm][0], int(c) & M32]
    k3, k4 = rng["backward"][1], rng["optimizer"][1]
    return w + [k3[2 * i] | k3[2 * i + 1] << 16 for i in range(3)] + [k4[2 * i] | k4[2 * i + 1] << 16 for i in range(3)]


def opt_words(st):
    w = []
    for k in ("beta1_pow.wm", "beta2_pow.wm", "beta1_pow.v", "beta2_pow.v"):
        p = int(st[f"reg.{k}"])
        w += [p & M32, p >> 32]
    return w + [int(st["reg.n_upd"])]


def adam_words(st, key):
    m = np.asarray(st[f"adam.{key}.m"]).reshape(-1)
    c = np.asarray(st[f"adam.{key}.c"]).reshape(-1)
    hdr = struct.pack("<hBxi", int(st[f"adam.{key}.m_e"]), int(st["reg.n_upd"]) == 0, int(st[f"adam.{key}.T"]))
    return to_words(hdr) + to_words(bytes(int(v) & 0xFF for v in m)) + to_words(bytes(int(v) & 0xFF for v in c))


def target_words(st, tid, rng):
    """Host bytes of LOAD / READ target tid (32-bit words; every DMA section word-aligned)."""
    if tid < 2 * len(TNAMES):
        key = f"{TNAMES[tid >> 1]}.{('w', 'b')[tid & 1]}"
        return to_words(tensor_bytes(torch.from_numpy(np.asarray(st[f"W.{key}.m"])), int(st[f"W.{key}.e"])))
    if tid == T_OBSNORM:
        return to_words(b"".join(vec_bytes(np.asarray(st[f"reg.obs_{k}.m"]).reshape(-1).tolist(), int(st[f"reg.obs_{k}.e"]),
                                           exp_first=True) for k in ("mu", "isd")))
    if tid == T_ZNORM:
        return to_words(q32_bytes(np.asarray(st["reg.z_mu"]).tolist())) + to_words(q32_bytes(np.asarray(st["reg.z_sd"]).tolist()))
    if tid == T_X:
        return latent_words(x_of(st))
    if tid == T_MEAN:
        return to_words(mean_bytes(st["plan.main.mean"]))
    if T_ADAM <= tid < T_ADAM + 2 * len(TNAMES):
        k = tid - T_ADAM
        return adam_words(st, f"{TNAMES[k >> 1]}.{('w', 'b')[k & 1]}")
    if tid == T_OPT:
        return opt_words(st)
    if tid == T_RNG:
        return rng_words(rng, [st[f"rng.{nm}.ctr"] for nm in STREAMS])
    raise ValueError(tid)


def full_words(st, rng):
    return [w for tid in FULL_STATE for w in target_words(st, tid, rng)]


def batch_words(obs, act_q14, rew_q16):
    """LOAD_BATCH payload: observations (float, host conversion from_float(o, 16) per vector), actions Q14,
    rewards Q16; shorter arrays are zero-padded to 49 steps."""
    obs = torch.as_tensor(obs)
    om, oe = torch.zeros(NL, 49, 15, dtype=torch.int64), torch.zeros(NL, 49, dtype=torch.int64)
    for t in range(obs.shape[1]):
        o_ = G.from_float(obs[:, t].cpu(), 16)
        om[:, t], oe[:, t] = o_.m, o_.e.view(-1)
    a = torch.zeros(NL, 49, 6, dtype=torch.int64)
    act_q14 = torch.as_tensor(act_q14).to(torch.int64).cpu()
    a[:, :act_q14.shape[1]] = act_q14[:, :49]
    r = torch.zeros(NL, 49, dtype=torch.int64)
    rew_q16 = torch.as_tensor(rew_q16).to(torch.int64).cpu()
    r[:, :rew_q16.shape[1]] = rew_q16[:, :49]
    return pack_batch(om, oe, a, r)


# ================================================================ AXI script (tb/top/tb_top.sv)
A_ID, A_INFO, A_CTRL, A_STAT, A_CMD, A_IEN, A_IST, A_FIL, A_FOL = 0x0, 0x4, 0x8, 0xC, 0x10, 0x14, 0x18, 0x1C, 0x20
E_OK, E_OPC, E_LEN, E_BUSY, E_TGT, E_NRDY, E_ABRT = range(7)


class Script:
    def __init__(self):
        self.lines = []
        self.cid = 0

    def wr(self, a, d):
        self.lines.append(f"1 {a:x} {d & M32:x}")

    def rd(self, a, exp, mask=M32):
        self.lines.append(f"2 {a:x} {mask:x} {exp & mask:x}")

    def wait(self):
        self.lines.append("3")

    def fin(self, words):
        for i in range(0, len(words), 32):
            ch = words[i:i + 32]
            self.lines.append(f"4 {len(ch):x} " + " ".join(f"{w:x}" for w in ch))

    def fout(self, words):
        for i in range(0, len(words), 32):
            ch = words[i:i + 32]
            self.lines.append(f"5 {len(ch):x} " + " ".join(f"{w:x}" for w in ch))

    def idle(self, n):
        self.lines.append(f"6 {n:x}")

    def budget(self, n):
        """The last waited-for command took at most n cycles from its CMD write."""
        self.lines.append(f"9 {n:x}")

    def irq(self, v):
        self.lines.append(f"7 {int(v):x}")

    def cmd(self, op, a0=0, a1=0, cid=None):
        self.cid = cid if cid is not None else self.cid + 1
        self.lines.append(f"8 {self.cid:x} {op:x} {a0:x} {a1:x}")
        self.wr(A_CMD, op | a0 << 8 | a1 << 16)

    def status(self, busy=0, done=None, err=E_OK, op=None, ucode=None, rx=None, free=None, sat=None):
        """Check STATUS fields (None = don't care)."""
        m, e = 0x1 | 0xF0, busy | err << 4
        for v, sh, w in ((done, 1, 1), (op, 16, 8), (ucode, 11, 1), (rx, 10, 1), (free, 8, 2), (sat, 12, 1)):
            if v is not None:
                m |= ((1 << w) - 1) << sh
                e |= v << sh
        self.rd(A_STAT, e, m)

    def run(self, op, a0=0, a1=0, payload=(), out=(), cid=None):
        """A command that succeeds: payload, completion, outputs, then STATUS (done, no error, FIFOs empty)."""
        self.cmd(op, a0, a1, cid)
        self.fin(list(payload))
        self.fout(list(out))
        self.wait()
        self.status(done=1, err=E_OK, op=op)
        self.rd(A_FOL, 0)

    def refuse(self, op, a0, a1, err, busy=0):
        self.cmd(op, a0, a1)
        self.status(busy=busy, err=err)

    def write(self, path):
        path.write_text("\n".join(self.lines + ["0"]) + "\n")
