"""Phase-6 TRAIN test: golden commands 10 (TRAIN_fresh, b0 = 8) and 11 (TRAIN, b0 = 13) end to end as one microcode
program (op 0x06, arg1 = b0), from the snapshot pre-state and the host batch (8 windows x 49 steps).

Program (spec 8.4):
  NORM    49 observations -> normalized observations
  FWD     t = 0..47: [assimilate] -> checkpoint Z[t] -> evolve; three loops (visible, blind span, visible)
  BWD     t = 47..0 in seven step classes (visibility of t and t + 1, loss weight, first step, t = 0): recompute
          the step from Z[t-1] / Z[t], loss deltas, heads, GRU and assimilate backward, weight gradients;
          then the predict(0) backward of the first error term
  VTRAIN  27 batches of 8 pairs (t, t + 5): targets from the V target net, V head forward, loss delta;
          V-head gradients summed over all 216 rows (batched G mode); dx of v1 per batch
  OPT     CLIP, ALPHA per group, ADAM per tensor, V-target EMA, ZSTAT
Every stochastic operation takes its draw index from the golden call order (stream 3), recorded per step.

Usage: gen_train_vectors.py [stop] with stop in fwd, bwd, v, all (default): the program ends after that phase and
the test checks that phase's results (debug); "all" checks the complete post-state.
"""
import json
import math
import pathlib
import sys
from fractions import Fraction

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from trainer_state import G, GT, ROOT, inputs, load_trainer  # noqa: E402
from wmasm import EW, Program, Vec, cdiv, wlayout  # noqa: E402
from wmchip import (B, L, NL, OFFSETS_JSON, OP, TNAMES, V_GROUP, WM_GROUP, Chip, classes, pack_batch,  # noqa: E402
                    train_consts)

OUT = ROOT / "rtl/build/vec"
STOP = sys.argv[1] if len(sys.argv) > 1 else "all"
VDBG = len(sys.argv) > 2
assert STOP in ("fwd", "bwd", "v", "all")
ALL = GT.WM_GROUP + GT.V_GROUP
T = lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731
CASES = (("10_TRAIN_fresh", 8), ("11_TRAIN", 13))


# ================================================================ golden run with the stream-3 call record
def golden(stem, b0):
    tr = load_trainer(stem)
    pre = load_trainer(stem)
    o, a, r = inputs(stem)
    calls = []
    u32 = tr.rng_b.u32

    def rec(*shape):
        calls.append((GT.PHASE["label"], int(tr.rng_b.ctr), math.prod(shape)))
        return u32(*shape)
    tr.rng_b.u32 = rec
    tr._sb = {"o": o.double(), "a": a, "r": r}
    out = tr._fwdbwd(b0)
    tr.rng_b.u32 = u32
    G0 = {k: (g.mp.clone(), g.eb.clone()) for k, g in tr.grads.items()}
    # V-head intermediates (debug checks): normalized latents and masked v1 deltas
    vc = {}
    pre.value(out["z"], cache=vc)
    cs = [c for c in calls if c[0] == "V"]
    rb = G.RNG(0, 3, "cpu")
    rb.keys = tr.rng_b.keys
    rb.ctr.fill_(cs[0][1])
    z = out["z"]
    T0_, T1_, k_ = pre.v_tmin, L - 1 - pre.nstep, pre.nstep
    rr_ = torch.stack([r[:, t:t + k_] for t in range(T0_, T1_ + 1)]).reshape(-1, k_)
    rs_ = sum(G.rshift_round(rr_[:, j] * pre.G_k[j], 16) for j in range(k_))
    dvv = (rb, rs_)
    ctr_v = int(tr.rng_b.ctr)
    tr._prep("wm", GT.WM_GROUP), tr._prep("v", GT.V_GROUP)
    tr._optimize()
    tr._zstat(out["z"])
    tr.n_upd += 1
    # forward checkpoints Z[t] (x after assimilate), recomputed with the golden model
    Z, x = [], pre.init_state(NL)
    on = [pre.norm_obs(G.from_float(o[:, t], 16)) for t in range(L + 1)]
    em = torch.full((NL, 1), -14, dtype=torch.int64)
    for t in range(L):
        if not (b0 <= t < b0 + B):
            x = pre.assimilate(x, on[t])
        Z.append(x)
        x = pre.gru(x, G.BV(a[:, t], em))
    # finish the V-head reference with the forward checkpoints
    z2 = G.BV(torch.cat([Z[t + k_].m for t in range(T0_, T1_ + 1)]), torch.cat([Z[t + k_].e for t in range(T0_, T1_ + 1)]))
    vt = G.to_fixed(pre.value(z2, prefix="vt"), 16).squeeze(-1).clamp(0, int(pre.r_max * 2 ** 16))
    y = G.rshift_round(rs_ * pre.c1g, 16) + G.rshift_round(vt * pre.gn, 16)
    v = pre.value(z)
    dv_ = G.add(v, G.BV(y.view(-1, 1), torch.full((216, 1), -16, dtype=torch.int64)), None, sub=True)
    dy = GT._scale(dv_, pre._qconst(2.0 / 216), rb)
    W = pre.P["v1.w"]
    rb.ctr.fill_(cs[3][1])
    dh = G.requant((dy.m.double() @ W.m.double()).to(torch.int64), dy.e + W.e, 16, rb)
    dhm = GT.GoldenTrainer._mask(dh, vc["h"])
    return dict(tr=tr, pre=pre, calls=calls, G0=G0, ctr_v=ctr_v, Z=Z, on=on, o=o, a=a, r=r, zq=vc["xq"], dy=dy,
                dhm=dhm, hv=vc["h"])


GL = [golden(s, b0) for s, b0 in CASES]
for (stem, b0), g in zip(CASES, GL):
    from trainer_state import compare
    assert not compare(g["tr"], stem), f"golden replay of {stem} differs from its post-state"
    for k, gb in g["pre"].grads.items():
        assert int(gb.mp.abs().max()) == 0 and int(gb.eb.max()) == GT.E_ZERO, f"{stem}: gradient {k} not empty"


def step_calls(g, label):
    cs = [c for c in g["calls"] if c[0] == label]
    assert cs, label
    return [(ctr - cs[0][1], n) for _, ctr, n in cs], cs[0][1]


# ================================================================ draw offsets (golden call order)
def golden_class_offsets(g, b0):
    """Per class: draw offsets of one step and the step's total draws; checks every step of the class agrees."""
    res = {}
    span = {"A": [47], "B": range(b0 + 24, 47), "C": [b0 + 23], "D": range(b0, b0 + 23), "E": [b0 - 1],
            "F": range(1, b0 - 1), "T0": [0]}
    for nm, *_ in classes(b0):
        ref = None
        for t in span[nm]:
            cs, c0 = step_calls(g, f"bwd[t={t}]")
            nxt = [c for c in g["calls"] if c[1] >= c0 + sum(n for _, n in cs)]
            tot = (nxt[0][1] if nxt else g["ctr_v"]) - c0
            key = ([o for o, _ in cs], tot)
            assert ref is None or key == ref, f"class {nm} step {t} differs"
            ref = key
        res[nm] = ref
    return res


def train_offsets(g, b0):
    cs, c0 = step_calls(g, "V")
    assert [n for _, n in cs][:1] == [216] and len(cs) == 6, [n for _, n in cs]
    rel = [o for o, _ in cs]
    return {"classes": golden_class_offsets(g, b0), "v_rel": rel, "v_tail": g["ctr_v"] - c0 - rel[4]}


offs = [train_offsets(g, b0) for (_, b0), g in zip(CASES, GL)]
assert offs[0] == offs[1], "draw layout differs between the two golden cases"
offs = json.loads(json.dumps(offs[0]))
if not OFFSETS_JSON.exists() or json.loads(OFFSETS_JSON.read_text()) != offs:
    OFFSETS_JSON.write_text(json.dumps(offs, indent=1) + "\n")
    print("wrote", OFFSETS_JSON)

# ================================================================ chip layout and image
assert GT.WM_GROUP == WM_GROUP and GT.V_GROUP == V_GROUP
pg = Program(NL)
chip = Chip(pg)
Tn = chip.Tn
g0 = GL[0]
tr0 = g0["tr"]
q = tr0._qconst
Wsum = sum(2.5 if (CASES[0][1] - 1 <= t < CASES[0][1] + B - 1) else 1.0 for t in range(L))
consts = train_consts()
for nm, x in (("CT1", 2.0 * 1.0 / (15 * Wsum * NL)), ("CT25", 2.0 * 2.5 / (15 * Wsum * NL)), ("CR", 2.0 / (NL * L)),
              ("CV", 2.0 / 216)):
    assert consts[nm] == (int(q(x).m[0]), int(q(x).e)), nm
stop = "vdbg" if VDBG else STOP
imgs = []
for (stem, b0), g in zip(CASES, GL):
    imgs.append(chip.build(offs, stop=stop, consts=consts).image())
assert imgs[0] == imgs[1]
img = imgs[0]
TR, P, ZR = chip.TR, chip.P, chip.ZR
pg.load_ucode(img)
fr = Fraction(tr0.lr)
lr_e = -int(math.log2(fr.denominator))
lw = tr0._qconst(tr0.lr * tr0.wd)
pg.add(19, (fr.numerator >> 32, 32), (fr.numerator & 0xFFFFFFFF, 32), (lr_e, 32), (int(lw.m[0]), 32),
       (int(lw.e), EW), (int(tr0.clip["wm"]), 32), (int(tr0.clip["v"]), 32), *[(k, 32) for k in tr0.rng_o.keys])
pg.add(30, *[(v, 32) for v in tr0.G_k], (tr0.c1g, 32), (tr0.gn, 32), (int(tr0.r_max * 2 ** 16), 32))
pg.add(6, *[(k_, 16) for k_ in tr0.rng_b.keys])
rep = lambda q_, n=NL: (q_.m.view(1, -1).expand(n, -1), T([[int(q_.e)]] * n))  # noqa: E731
pg.load_vec(P["ONE"], T([[1]] * NL), T([[0]] * NL))


def u32(v):
    return [(int(v) >> 32) & 1, int(v) & 0xFFFFFFFF]


def blocks(nm, s):
    t = Tn[nm]
    return (t.M, t.K, t.g_base, t.ti) if s == "w" else (1, t.M, t.gb_base, t.ti + 1)


def adam_words(st, rows, cols, rr, j):
    nb = cdiv(cols, 16)
    mm = torch.zeros(rows, nb * 16, dtype=torch.int64)
    cc = torch.zeros(rows, nb * 16, dtype=torch.int64)
    mm[:, :cols], cc[:, :cols] = st.m.m.view(rows, cols), st.c.view(rows, cols)
    by = [int(v) & 0xFF for v in mm[rr, 16 * j:16 * j + 16]] + [int(v) & 0xFF for v in cc[rr, 16 * j:16 * j + 16]]
    return [sum(by[4 * i + q_] << (8 * q_) for q_ in range(4)) for i in range(8)]


def zregs(mu, sd, check=False):
    isd = ((1 << 32) + sd // 2) // sd
    for k, v in enumerate((mu >> 16, mu & 0xFFFF, isd >> 16, isd & 0xFFFF, sd >> 16, sd & 0xFFFF)):
        pg.load_vec(ZR[k], v.view(1, -1), T([[0]]), check=check)


def batch_words(g):
    """Host LOAD_BATCH payload of the golden inputs (observations converted to BV16 per vector)."""
    om, oe = torch.zeros(NL, 49, 15, dtype=torch.int64), torch.zeros(NL, 49, dtype=torch.int64)
    for t in range(L + 1):
        o_ = G.from_float(g["o"][:, t], 16)
        om[:, t], oe[:, t] = o_.m, o_.e.view(-1)
    a = torch.zeros(NL, 49, 6, dtype=torch.int64)
    a[:, :L] = g["a"][:, :L]
    return pack_batch(om, oe, a, g["r"][:, :49])


for case, ((stem, b0), g) in enumerate(zip(CASES, GL)):
    pre, tr = g["pre"], g["tr"]
    pg.comment(case, b0)
    for nm in TNAMES:                                        # weights, exponents, empty gradient buffers
        pg.load_tensor(Tn[nm], pre.P[nm + ".w"], pre.P[nm + ".b"])
    # registers and optimizer state
    pg.load_vec(P["MU"], *rep(pre.obs_mu))
    pg.load_vec(P["ISD"], *rep(pre.obs_isd))
    zregs(pre.z_mu, pre.z_sd)
    pg.add(28, (pre.n_upd, 32))
    pg.add(31, (int(pre.rng_b.ctr), 32))
    pg.add(22, *[(v, 32) for v in u32(pre.p1["wm"]) + u32(pre.p2["wm"]) + u32(pre.p1["v"]) + u32(pre.p2["v"])],
           (int(pre.rng_o.ctr), 32))
    for nm in ALL:
        for s in ("w", "b"):
            rows, cols, gbase, ti = blocks(nm, s)
            st = pre.adam[f"{nm}.{s}"]
            pg.add(20, (ti, 8), (int(st.m.e), EW), (int(st.T), 32), (int(st.fresh), 8))
            for rr in range(rows):
                for j in range(cdiv(cols, 16)):
                    pg.add(21, (gbase + rr * cdiv(cols, 16) + j, 16), *[(w_, 32) for w_ in adam_words(st, rows, cols, rr, j)])
    # host batch in stage slot (case % 2), unpacked by the TRAIN program
    slot = case % 2
    pg.stage(slot, batch_words(g))
    pg.command(OP["TRAIN"], slot, b0)

    # ---------------------------------------------------------------- checks
    for t in range(L + 1 if STOP in ("fwd", "bwd") else 0):    # later phases reuse this area
        pg.check_vec(Vec("on", 15, TR["ON"].addr + t), g["on"][t].m, g["on"][t].e)
    for t in range(L):
        pg.check_vec(Vec("z", 128, TR["Z"].addr + 8 * t), g["Z"][t].m, g["Z"][t].e)
    if STOP in ("bwd", "v"):
        names = GT.WM_GROUP + (GT.V_GROUP if STOP == "v" else [])
        for nm in names:
            for s in ("w", "b"):
                rows, cols, gbase, ti = blocks(nm, s)
                mp, eb = g["G0"][f"{nm}.{s}"]
                nb = cdiv(cols, 16)
                for i in range(rows * nb):
                    rr, j = divmod(i, nb)
                    pg.add(9, (gbase + i, 16), (int(eb[i, 0]), EW), *[(int(v), 16) for v in mp[rr, 16 * j:16 * j + 16]])
        if STOP == "v":
            pg.add(32, (g["ctr_v"], 32))
            vb = TR["DXN"].addr
            for k in range(27):
                sl = slice(8 * k, 8 * k + 8)
                pg.check_vec(Vec("zq", 128, vb + 8 * k), g["zq"].m[sl], g["zq"].e[sl])
                hv = g["hv"] if VDBG else g["dhm"]
                pg.check_vec(Vec("dhm", 128, vb + 216 + 8 * k), hv.m[sl], hv.e[sl])
                pg.check_vec(Vec("dv", 1, vb + 432 + k), g["dy"].m[sl], g["dy"].e[sl])
    if STOP != "all":
        continue
    pg.add(32, (int(tr.rng_b.ctr), 32))
    pg.add(25, *[(v, 32) for v in u32(tr.p1["wm"]) + u32(tr.p2["wm"]) + u32(tr.p1["v"]) + u32(tr.p2["v"])],
           (int(tr.rng_o.ctr), 32))
    zregs(tr.z_mu, tr.z_sd, check=True)
    pg.add(29, (tr.n_upd, 32))
    for nm in TNAMES:
        t = Tn[nm]
        for s in ("w", "b"):
            rows, cols, gbase, ti = blocks(nm, s)
            W = tr.P[f"{nm}.{s}"]
            st = tr.adam.get(f"{nm}.{s}")
            pg.add(24, (ti, 8), (int(W.e), EW), (int(st.m.e) if st else 0, EW), (int(st.T) if st else 0, 32))
            if s == "w":
                for a_, row in wlayout(W.m).items():
                    tt, rr = divmod(a_, rows)
                    mask = sum(1 << ((rr % 16 + c_) % 16) for c_ in range(16) if 16 * tt + c_ < cols)
                    pg.add(26, (t.w_base + a_, 16), (mask, 16), *[(x, 16) for x in row])
            else:
                bp = torch.zeros(cdiv(cols, 16) * 16, dtype=torch.int64)
                bp[:cols] = W.m.view(-1)
                for a_, row in wlayout(bp.view(-1, 16)).items():
                    mask = sum(1 << ((a_ % 16 + c_) % 16) for c_ in range(16) if 16 * a_ + c_ < cols)
                    pg.add(26, (t.b_base + a_, 16), (mask, 16), *[(x, 16) for x in row])
            if nm.startswith("vt"):
                continue
            nb = cdiv(cols, 16)
            for rr in range(rows):
                for j in range(nb):
                    mask = sum(1 << c_ for c_ in range(16) if 16 * j + c_ < cols)
                    pg.add(23, (gbase + rr * nb + j, 16), (mask, 16), *[(w_, 32) for w_ in adam_words(st, rows, cols, rr, j)])
                    if rr % 7 == 0:
                        pg.add(9, (gbase + rr * nb + j, 16), (GT.E_ZERO, EW), *[(0, 16)] * 16)
name = "trn_seq" if STOP == "all" else f"trn_{STOP}"
pg.write(OUT / f"{name}.hex")
print(f"{name}: microcode {len(img)} words, TRAIN scratch {chip.scr}..{getattr(chip, 'bwd_top', chip.scr)}, "
      f"V top {getattr(chip, 'v_top', 0)}, IMAGINE top {chip.im_top}, ENCODE top {chip.en_top}, {len(pg.lines)} lines")
