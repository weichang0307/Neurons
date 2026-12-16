"""Phase-7 command test: IMAGINE (golden command 14) and ENCODE (15) from their snapshot pre-states.

IMAGINE: n = 8 lanes, H = 16, start latents in the payload, RET_LATENTS. ENCODE: 8 windows x 49 steps from a
stage slot (the host batch layout; ENCODE uses observations and actions), x = 0, RET_HEADS. The host payloads
and every result word (FIFO_OUT) are checked against the golden io file, which the generator first reproduces
with the golden model. Extra cases: IMAGINE with START_FROM_X and n = 3, ENCODE from the live x with T = 20
(golden model only).
"""
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import wmcfg  # noqa: E402
from wmasm import Program  # noqa: E402
from wmchip import NL, OP, TNAMES, Chip, latent_bytes, pack_batch, q32_bytes, to_words, vec_bytes  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from neurons.hw import golden as G  # noqa: E402

G.CFG["arx_streams"] = (3, 4)
G.CFG["gbuf_block"] = 16
VDIR = ROOT / "outputs/wm_chip_v2/vectors_arx_gb16"
OUT = ROOT / "rtl/build/vec"
T = lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731


def golden_wm(stem):
    st = np.load(VDIR / f"{stem}_state_pre.npz")
    P = {}
    for k in st.files:
        if k.startswith("W.") and k.endswith(".m"):
            nm = k[2:-2]
            P[nm] = G.QTensor(torch.from_numpy(st[k]).to(torch.int64), int(st[f"W.{nm}.e"]))
    wm = G.GoldenWM({k: v for k, v in P.items() if not k.startswith("vt")}, torch.zeros(15), torch.ones(15),
                    torch.zeros(128), torch.ones(128), "cpu")
    wm.z_mu = torch.from_numpy(st["reg.z_mu"]).to(torch.int64)
    wm.z_sd = torch.from_numpy(st["reg.z_sd"]).to(torch.int64).clamp_min(1)
    wm.obs_mu = G.QTensor(torch.from_numpy(st["reg.obs_mu.m"]).to(torch.int64), int(st["reg.obs_mu.e"]))
    wm.obs_isd = G.QTensor(torch.from_numpy(st["reg.obs_isd.m"]).to(torch.int64), int(st["reg.obs_isd.e"]))
    x = G.BV(torch.from_numpy(st["plan.main.x.m"]).to(torch.int64).view(1, -1),
             torch.from_numpy(st["plan.main.x.e"]).to(torch.int64).view(1, 1))
    return wm, P, x


def load_state(pg, chip, wm, P, x):
    for nm in TNAMES:
        pg.load_tensor(chip.Tn[nm], P[nm + ".w"], P[nm + ".b"], clear_grads=False)
    rep = lambda q: (q.m.view(1, -1).expand(NL, -1), T([[int(q.e)]] * NL))  # noqa: E731
    pg.load_vec(chip.P["MU"], *rep(wm.obs_mu))
    pg.load_vec(chip.P["ISD"], *rep(wm.obs_isd))
    pg.load_vec(chip.P["ONE"], T([[1]] * NL), T([[0]] * NL))
    pg.load_vec(chip.P["X"], x.m, x.e)
    zi = wm.z_isd()
    for k, v in enumerate((wm.z_mu >> 16, wm.z_mu & 0xFFFF, zi >> 16, zi & 0xFFFF, wm.z_sd >> 16, wm.z_sd & 0xFFFF)):
        pg.load_vec(chip.ZR[k], v.view(1, -1), T([[0]]))


def imagine_io(x0, acts, out, ret_latents, payload_x=True):
    n, H = acts.shape[:2]
    b = b""
    if payload_x:
        for i in range(n):
            b += latent_bytes(x0.m[i].tolist(), int(x0.e[i, 0]))
    for i in range(n):
        for h in range(H):
            b += vec_bytes(acts[i, h].tolist())
    res = b"".join(q32_bytes([int(out["r"][i, h]), int(out["v"][i, h])]) for i in range(n) for h in range(H))
    words = to_words(res)
    if ret_latents:
        words += to_words(b"".join(latent_bytes(out["z_m"][i, h].tolist(), int(out["z_e"][i, h, 0]))
                                   for i in range(n) for h in range(H)))
    return to_words(b), words


def encode_out(out, T_, ret_heads):
    words = to_words(b"".join(latent_bytes(out["z_m"][i, t].tolist(), int(out["z_e"][i, t, 0]))
                              for i in range(NL) for t in range(T_)))
    if ret_heads:
        words += to_words(b"".join(q32_bytes([int(out["r"][i, t]), int(out["v"][i, t])])
                                   for i in range(NL) for t in range(T_)))
    return words


def batch_of(obs, acts):
    om, oe = torch.zeros(NL, 49, 15, dtype=torch.int64), torch.zeros(NL, 49, dtype=torch.int64)
    for t in range(49):
        o_ = G.from_float(obs[:, t], 16)
        om[:, t], oe[:, t] = o_.m, o_.e.view(-1)
    return pack_batch(om, oe, acts, torch.zeros(NL, 49, dtype=torch.int64))


pg = Program(NL)
chip = Chip(pg)
img = chip.build().image()
pg.load_ucode(img)
cv = wmcfg.defaults()
ix = wmcfg.CFG_IDX
pg.add(30, *[(cv[ix["G_K"] + k], 32) for k in range(5)], (cv[ix["C1G"]], 32), (cv[ix["GN"]], 32), (cv[ix["R_MAX"]], 32))
# ---------------------------------------------------------------- 14 IMAGINE
wm, P, x = golden_wm("14_IMAGINE")
io = np.load(VDIR / "14_IMAGINE_io.npz")
x0 = G.BV(torch.from_numpy(io["start_m"]), torch.from_numpy(io["start_e"]))
acts = torch.from_numpy(io["act_q14"])
out = wm.imagine(x0, acts, ret_latents=True)
for k in ("r", "v", "z_m", "z_e"):
    assert np.array_equal(out[k].numpy(), io[k]), f"golden imagine differs in {k}"
n, H = acts.shape[:2]
load_state(pg, chip, wm, P, x)
pin, pout = imagine_io(x0, acts, out, True)
pg.comment(14, OP["IMAGINE"], n | 0x10, H)
pg.fifo_in(pin)
pg.command(OP["IMAGINE"], n | 0x10, H)
pg.fifo_out(pout)
pg.fifo_drained()
pg.check_vec(chip.P["X"], x.m, x.e)                                    # live state unchanged
# extra: START_FROM_X, n = 3, H = 5, no latents
n2, H2 = 3, 5
acts2 = acts[:n2, :H2]
out2 = wm.imagine(G.BV(x.m.expand(n2, -1), x.e.expand(n2, -1)), acts2)
pin, pout = imagine_io(None, acts2, out2, False, payload_x=False)
pg.comment(141, OP["IMAGINE"], n2 | 0x20, H2)
pg.fifo_in(pin)
pg.command(OP["IMAGINE"], n2 | 0x20, H2)
pg.fifo_out(pout)
pg.fifo_drained()
# ---------------------------------------------------------------- 15 ENCODE
wm, P, x = golden_wm("15_ENCODE")
io = np.load(VDIR / "15_ENCODE_io.npz")
obs, acts = torch.from_numpy(io["obs"]), torch.from_numpy(io["act_q14"])
out = wm.encode(obs, acts, 49, ret_heads=True)
for k in ("r", "v", "z_m", "z_e"):
    assert np.array_equal(out[k].numpy(), io[k]), f"golden encode differs in {k}"
load_state(pg, chip, wm, P, x)
pg.stage(1, batch_of(obs, acts))
pg.comment(15, OP["ENCODE"], 1 | 0x02, 49)
pg.command(OP["ENCODE"], 1 | 0x02, 49)
pg.fifo_out(encode_out(out, 49, True))
pg.fifo_drained()
# extra: live x as the start (broadcast), T = 20, latents only
out2 = wm.encode(obs, acts, 20, x0=G.BV(x.m.expand(NL, -1), x.e.expand(NL, -1)))
pg.comment(151, OP["ENCODE"], 1 | 0x04, 20)
pg.command(OP["ENCODE"], 1 | 0x04, 20)
pg.fifo_out(encode_out(out2, 20, False))
pg.fifo_drained()
pg.write(OUT / "ie_seq.hex")
print(f"ie_seq: microcode {len(img)} words, {len(pg.lines)} lines")
