"""Phase-3 program: one assimilate + evolve step (8 lanes) and the GRU backward pass on trained weights,
built from matrix and elementwise operations and checked against the golden model at every intermediate.

Weights and observation normalizer: outputs/wm_chip_v2/vectors_arx_gb16/11_TRAIN_state_pre.npz.
States: each lane runs a real TRAIN window (11_TRAIN_inputs.npz) for T0 steps with the golden model; the chip
program then does step T0: OBSERVE math (norm_obs, predict, assimilate) and COMMIT math (evolve), then the
backward pass of that evolve (golden GoldenTrainer.gru_b) for a random upstream gradient.
"""
import pathlib
import sys
import types

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rtl/scripts"))
from neurons.hw import golden as G  # noqa: E402

G.CFG["arx_streams"] = (3, 4)
G.CFG["gbuf_block"] = 16
from neurons.hw import golden_train as GT  # noqa: E402
from wmasm import Program  # noqa: E402

VDIR = ROOT / "outputs/wm_chip_v2/vectors_arx_gb16"
OUT = ROOT / "rtl/build/vec"
OUT.mkdir(parents=True, exist_ok=True)
T = lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731
torch.manual_seed(3)
B, T0 = 8, 12

# ---------------------------------------------------------------- golden model from the snapshot
st = np.load(VDIR / "11_TRAIN_state_pre.npz")
P = {}
for k in st.files:
    if k.startswith("W.") and k.endswith(".m"):
        nm = k[2:-2]
        P[nm] = G.QTensor(torch.from_numpy(st[k]).to(torch.int64), int(st[f"W.{nm}.e"]))
wm = G.GoldenWM({k: v for k, v in P.items() if not k.startswith("vt")}, torch.zeros(15), torch.ones(15),
                torch.zeros(128), torch.ones(128), "cpu")
wm.obs_mu = G.QTensor(torch.from_numpy(st["reg.obs_mu.m"]).to(torch.int64), int(st["reg.obs_mu.e"]))
wm.obs_isd = G.QTensor(torch.from_numpy(st["reg.obs_isd.m"]).to(torch.int64), int(st["reg.obs_isd.e"]))
inp = np.load(VDIR / "11_TRAIN_inputs.npz")
obs, act = torch.from_numpy(inp["obs"]), torch.from_numpy(inp["act_q14"]).to(torch.int64)
em = torch.full((B, 1), -14, dtype=torch.int64)
x = wm.init_state(B)
for t in range(T0):
    x = wm.assimilate(x, wm.norm_obs(G.from_float(obs[:, t], 16)))
    x = wm.evolve(x, G.BV(act[:, t], em))

# ---------------------------------------------------------------- golden step T0 with all intermediates
o = G.from_float(obs[:, T0], 16)
a = G.BV(act[:, T0], em)
on = wm.norm_obs(o)
cp = {}
p = wm.predict(x, cache=cp)
err = G.add(on, p, 16, sub=True)
one = G.BV(torch.ones(B, 1, dtype=torch.int64), torch.zeros(B, 1, dtype=torch.int64))
h0 = G.concat([x, on, err, one], 8)
ca = {}
x1 = wm.assimilate(x, on, p, cache=ca)
h3 = wm.lin("upd2", ca["h2"])[0]
assert torch.equal(G.add(x, h3, 16).m, x1.m)
cg = {}
x2 = wm.gru(x1, a, cache=cg)
gi = wm.lin("gi", cg["u"], 16, 16)[0]
gh = wm.lin("gh", x1, 16, 16)[0]

# ---------------------------------------------------------------- golden backward of the evolve (stream 3)
dxn = G.BV((torch.randn(B, 128) * 6000).round().clamp(-32767, 32767).to(torch.int64), T(
    [[-24 + int(i % 3)] for i in range(B)]))
rng = G.RNG(11, 3, "cpu")
rng.ctr.fill_(123456)
calls = []
_u32 = rng.u32
def rec(*shape):  # noqa: E302
    calls.append((int(rng.ctr), int(np.prod(shape))))
    return _u32(*shape)
rng.u32 = rec
def make_grads():  # noqa: E302
    return {f"{k}.{s_}": GT.GradBuf(tuple(P[f"{k}.{s_}"].m.shape), "cpu") for k in ("act", "gi", "gh") for s_ in "wb"}
tr = types.SimpleNamespace(P=P, rng_b=rng, d=128, grads=make_grads())
for meth in ("_acc_grad", "lin_b", "_g", "_gmul", "_gadd"):
    setattr(tr, meth, types.MethodType(getattr(GT.GoldenTrainer, meth), tr))
tr._mask = GT.GoldenTrainer._mask
# intermediates, recomputed exactly as gru_b does (the final result is checked against gru_b itself)
c = cg
I = {}
I["dn"] = tr._gmul(dxn, c["one_m_z"])
I["dz"] = tr._gmul(dxn, G.add(c["x"], c["n"], None, sub=True))
I["dh"] = tr._gmul(dxn, c["z"])
I["dan"] = tr._g(I["dn"].m * c["sn"], I["dn"].e - 14)
I["dghn"] = tr._gmul(I["dan"], c["r"])
I["dr"] = tr._gmul(I["dan"], c["ghn"])
I["daz"] = tr._g(I["dz"].m * c["sz"], I["dz"].e - 16)
I["dar"] = tr._g(I["dr"].m * c["sr"], I["dr"].e - 16)
I["dgi"] = G.concat([I["dar"], I["daz"], I["dan"]], 16, rng)
I["dgh"] = G.concat([I["dar"], I["daz"], I["dghn"]], 16, rng)
I["dh2"] = tr.lin_b("gh", I["dgh"], c["hq"])
I["du"] = tr.lin_b("gi", I["dgi"], c["uq"])
I["dum"] = tr._mask(I["du"], c["u"])
tr.lin_b("act", I["dum"], c["aq"], need_dx=False)
I["dxo"] = tr._gadd(I["dh"], I["dh2"])
grads = {k: (tr.grads[k + ".w"], tr.grads[k + ".b"]) for k in ("act", "gi", "gh")}
# the same pass through gru_b itself must give the same result and the same draws
calls_ref = list(calls)
rng.ctr.fill_(123456); calls.clear()
tr2 = types.SimpleNamespace(**{k: v for k, v in vars(tr).items()})
tr2.grads = make_grads()
for meth in ("_acc_grad", "lin_b", "_g", "_gmul", "_gadd"):
    setattr(tr2, meth, types.MethodType(getattr(GT.GoldenTrainer, meth), tr2))
dxo_ref = GT.GoldenTrainer.gru_b(tr2, dxn, c)
assert torch.equal(dxo_ref.m, I["dxo"].m) and calls == calls_ref, "intermediate replay differs from gru_b"
for k in grads:
    assert torch.equal(tr2.grads[k + ".w"].mp, grads[k][0].mp)
names = ["dn", "dz", "dh", "dan", "dghn", "dr", "daz", "dar", "dgi", "dgh", "gh.w", "gh.b", "dh2", "gi.w", "gi.b",
         "du", "act.w", "act.b", "dxo"]
assert len(calls) == len(names), (len(calls), len(names))
ctr = {nm: cs[0] for nm, cs in zip(names, calls)}

# ---------------------------------------------------------------- chip program
pg = Program(B)
pg.comment(0, B, T0)
pg.add(6, *[(k_, 16) for k_ in rng.keys])
Tn = {}
for nm in ("act", "gi", "gh", "dec0", "dec1", "upd0", "upd1", "upd2"):
    Tn[nm] = pg.tensor(nm, P[nm + ".w"], P[nm + ".b"], grads=nm in ("act", "gi", "gh"))
V = {}
def vec(nm, n):  # noqa: E302
    V[nm] = pg.vec(nm, n)
    return V[nm]
rep = lambda q: (q.m.view(1, -1).expand(B, -1), T([[int(q.e)]] * B))  # noqa: E731
for nm, val in (("o", o), ("x", x), ("a", a), ("one", one), ("dxn", dxn)):
    pg.load_vec(vec(nm, val.m.shape[1]), val.m, val.e)
pg.load_vec(vec("mu", 15), *rep(wm.obs_mu))
pg.load_vec(vec("isd", 15), *rep(wm.obs_isd))
for nm, n in (("on", 15), ("xq8", 128), ("h", 128), ("p", 15), ("err", 15), ("h0", 159), ("h1", 128), ("h2", 128),
              ("h3", 128), ("x1", 128), ("aq", 6), ("u", 128), ("gi", 384), ("gh", 384), ("r", 128), ("z", 128),
              ("n", 128), ("sr", 128), ("sz", 128), ("sn", 128), ("x2", 128), ("dn", 128), ("dz", 128), ("dh", 128),
              ("dan", 128), ("dghn", 128), ("dr", 128), ("daz", 128), ("dar", 128), ("dgi", 384), ("dgh", 384),
              ("dh2", 128), ("du", 128), ("dum", 128), ("dxo", 128)):
    vec(nm, n)
chk = lambda nm, bv: pg.check_vec(V[nm], bv.m, bv.e)  # noqa: E731
chk_s = lambda nm, m, e: pg.check_vec(V[nm], m, torch.full((B, 1), e, dtype=torch.int64))  # noqa: E731

# OBSERVE: norm_obs, predict, assimilate
pg.ew("NORM", 15, [V["o"], V["mu"], V["isd"]], [V["on"]], rnd="near"); chk("on", on)
pg.ew("COPY", 128, [V["x"]], [V["xq8"]], rnd="near", bits=8); chk("xq8", cp["xq"])
pg.mx("F", Tn["dec0"], x=V["xq8"], out=V["h"], relu=True); chk("h", cp["h"])
pg.mx("F", Tn["dec1"], x=V["h"], out=V["p"]); chk("p", p)
pg.ew("ADD", 15, [V["on"], V["p"]], [V["err"]], rnd="near", neg=True); chk("err", err)
pg.ew("CONCAT", 159, [(V["x"], 0, 128), (V["on"], -128, 15), (V["err"], -143, 15), (V["one"], -158, 1)], [V["h0"]],
      rnd="near", bits=8); chk("h0", h0)
pg.mx("F", Tn["upd0"], x=V["h0"], out=V["h1"], relu=True); chk("h1", ca["h1"])
pg.mx("F", Tn["upd1"], x=V["h1"], out=V["h2"], relu=True); chk("h2", ca["h2"])
pg.mx("F", Tn["upd2"], x=V["h2"], out=V["h3"]); chk("h3", h3)
pg.ew("ADD", 128, [V["x"], V["h3"]], [V["x1"]], rnd="near"); chk("x1", x1)
# COMMIT: evolve
pg.ew("COPY", 6, [V["a"]], [V["aq"]], rnd="near", bits=8); chk("aq", cg["aq"])
pg.mx("F", Tn["act"], x=V["aq"], out=V["u"], relu=True); chk("u", cg["u"])
pg.mx("F", Tn["gi"], x=V["u"], out=V["gi"], out_bits=16); chk("gi", gi)
pg.mx("F", Tn["gh"], x=V["x1"], out=V["gh"], out_bits=16); chk("gh", gh)
gsrc = [(V["gi"], 0, 384), (V["gi"], 128, 384), (V["gi"], 256, 384), (V["gh"], 0, 384), (V["gh"], 128, 384),
        (V["gh"], 256, 384)]
pg.ew("GATES", 128, gsrc, [V["r"], V["z"], V["n"], V["sr"], V["sz"], V["sn"]])
chk("r", cg["r"]); chk("z", cg["z"]); chk("n", cg["n"])
chk_s("sr", cg["sr"], 0); chk_s("sz", cg["sz"], 0); chk_s("sn", cg["sn"], 0)
pg.ew("GRUOUT", 128, [V["z"], V["n"], V["x1"]], [V["x2"]], rnd="near"); chk("x2", x2)
# backward of the evolve (stream 3, draw indices from the golden call order)
S = dict(rnd="stoch")
pg.ew("MULOMZ", 128, [V["dxn"], V["z"]], [V["dn"]], rng=ctr["dn"], **S); chk("dn", I["dn"])
pg.ew("MULDIFF", 128, [V["dxn"], V["x1"], V["n"]], [V["dz"]], rng=ctr["dz"], **S); chk("dz", I["dz"])
pg.ew("MUL", 128, [V["dxn"], V["z"]], [V["dh"]], rng=ctr["dh"], **S); chk("dh", I["dh"])
pg.ew("MUL", 128, [V["dn"], V["sn"]], [V["dan"]], eoff=-14, rng=ctr["dan"], **S); chk("dan", I["dan"])
pg.ew("MUL", 128, [V["dan"], V["r"]], [V["dghn"]], rng=ctr["dghn"], **S); chk("dghn", I["dghn"])
pg.ew("MUL", 128, [V["dan"], (V["gh"], 256, 384)], [V["dr"]], rng=ctr["dr"], **S); chk("dr", I["dr"])
pg.ew("MUL", 128, [V["dz"], V["sz"]], [V["daz"]], eoff=-16, rng=ctr["daz"], **S); chk("daz", I["daz"])
pg.ew("MUL", 128, [V["dr"], V["sr"]], [V["dar"]], eoff=-16, rng=ctr["dar"], **S); chk("dar", I["dar"])
pg.ew("CONCAT", 384, [(V["dar"], 0, 128), (V["daz"], -128, 128), (V["dan"], -256, 128)], [V["dgi"]],
      rng=ctr["dgi"], **S); chk("dgi", I["dgi"])
pg.ew("CONCAT", 384, [(V["dar"], 0, 128), (V["daz"], -128, 128), (V["dghn"], -256, 128)], [V["dgh"]],
      rng=ctr["dgh"], **S); chk("dgh", I["dgh"])
pg.mx("G", Tn["gh"], x=V["x1"], d=V["dgh"], rng0=ctr["gh.w"], rng1=ctr["gh.b"])
pg.mx("B", Tn["gh"], d=V["dgh"], out=V["dh2"], out_bits=16, stoch=True, rng0=ctr["dh2"]); chk("dh2", I["dh2"])
pg.mx("G", Tn["gi"], x=V["u"], d=V["dgi"], rng0=ctr["gi.w"], rng1=ctr["gi.b"])
pg.mx("B", Tn["gi"], d=V["dgi"], out=V["du"], out_bits=16, stoch=True, rng0=ctr["du"]); chk("du", I["du"])
pg.ew("MASK", 128, [V["du"], V["u"]], [V["dum"]]); chk("dum", I["dum"])
pg.mx("G", Tn["act"], x=V["aq"], d=V["dum"], rng0=ctr["act.w"], rng1=ctr["act.b"])
pg.ew("ADD", 128, [V["dh"], V["dh2"]], [V["dxo"]], rng=ctr["dxo"], **S); chk("dxo", I["dxo"])
for k in ("act", "gi", "gh"):
    pg.check_gbuf(Tn[k], *grads[k])
pg.write(OUT / "core_step.hex")
print(f"core_step: {len(pg.lines)} lines, lane words {pg.l_next}, weight words {pg.w_next}, "
      f"gradient blocks {pg.g_next}")
