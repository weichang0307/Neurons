"""Phase-6 optimizer test: the golden TRAIN commands 10 (first update) and 11, from their pre-state, with the
gradient buffers produced by the golden forward/backward pass loaded into the chip. One microcoded command
(0x0E) then runs the optimizer part of TRAIN: CLIP and ALPHA per group, ADAM per tensor (world model + reward
head, then V head), V-target EMA, latent normalizer (planner ZSTAT). Checked: every weight word, the Adam moments and log8 codes, tensor exponents,
log8 tops, beta powers, stream-4 counter, the cleared gradient buffers, the clip/alpha scalars, the latent
normalizer registers (mean, std, reciprocal std) and the update count.
"""
import math
import pathlib
import sys
from fractions import Fraction

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from trainer_state import GT, ROOT, inputs, load_trainer  # noqa: E402
from wmasm import EW, Microcode, Program, cdiv, wlayout  # noqa: E402

OUT = ROOT / "rtl/build/vec"
OP_OPT = 0xE
ALL = GT.WM_GROUP + GT.V_GROUP
T = lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731


def u32(v):
    return [(int(v) >> 32) & 1, int(v) & 0xFFFFFFFF]


pg = Program(8)
pg.texp_ops = True
uc = Microcode(8)
first = True
for case, (stem, b0) in enumerate((("10_TRAIN_fresh", 8), ("11_TRAIN", 13))):
    tr = load_trainer(stem)
    o, a, r = inputs(stem)
    tr._sb = {"o": o.double(), "a": a, "r": r}
    out = tr._fwdbwd(b0)
    z = out["z"]                                                                 # V latents, 216 x 128
    G0 = {k: (g.mp.clone(), g.eb.clone()) for k, g in tr.grads.items()}       # gradients entering the optimizer
    pre = load_trainer(stem)                                                     # optimizer state before
    tr._prep("wm", GT.WM_GROUP), tr._prep("v", GT.V_GROUP)
    sc = {g: {k: int(v) for k, v in tr._sc[g].items()} for g in ("wm", "v")}
    assert tr.n_upd == pre.n_upd
    tr._optimize()
    tr._zstat(z)
    tr.n_upd += 1

    pg.comment(case, b0)
    if first:
        # tensors: world model group, V group (with gradient buffers), V target; all in one tensor table
        Tn = {}
        for nm in ALL + ["vt0", "vt1"]:
            Tn[nm] = pg.tensor(nm, pre.P[nm + ".w"], pre.P[nm + ".b"], grads=not nm.startswith("vt"))
        g_wm = (0, Tn["v0"].g_base)
        g_v = (Tn["v0"].g_base, pg.g_next - Tn["v0"].g_base)
        ZC = [pg.vec(f"zc{i}", 128) for i in range(27)]
        ZR = [pg.vec(f"zr{i}", 128) for i in range(6)]       # mu hi, mu lo, isd hi, isd lo, sd hi, sd lo
        assert all(ZC[i].addr == ZC[0].addr + 8 * i for i in range(27))
        assert all(ZR[i].addr == ZR[0].addr + 8 * i for i in range(6))
        uc.begin(OP_OPT)
        uc.opt("CLIP", grp=0, g_range=g_wm)
        uc.opt("CLIP", grp=1, g_range=g_v)
        uc.opt("ALPHA", grp=0)
        uc.opt("ALPHA", grp=1)
        for nm in ALL:
            for bias in (False, True):
                uc.opt("ADAM", Tn[nm], bias=bias, grp=int(nm in GT.V_GROUP))
        for k in ("0", "1"):
            for bias in (False, True):
                uc.opt("VTGT", Tn["vt" + k], bias=bias, src=Tn["v" + k], grp=1)
        uc.pl("ZSTAT", ZC[0], ZR[0])
        uc.end()
        img = uc.image()
        pg.load_ucode(img)
        rtl = pathlib.Path(__file__).resolve().parents[1] / "src/opt/wm_opt.sv"
        src = rtl.read_text()
        for nm, v in (("B1_16", tr.B1_16), ("B2_24", tr.B2_24), ("B1_32", tr.B1_32), ("B2_32", tr.B2_32),
                      ("TAU", tr.tau_q16)):
            assert f"{nm} = {v}" in src or f"{nm} = 32'd{v}" in src, f"wm_opt.sv constant {nm} != {v}"
        fr = Fraction(tr.lr)
        lr_e = -int(math.log2(fr.denominator))
        assert fr.denominator == 1 << -lr_e and fr.numerator < (1 << 53)
        lw = tr._qconst(tr.lr * tr.wd)
        pg.add(19, (fr.numerator >> 32, 32), (fr.numerator & 0xFFFFFFFF, 32), (lr_e, 32), (int(lw.m[0]), 32),
               (int(lw.e), EW), (int(tr.clip["wm"]), 32), (int(tr.clip["v"]), 32), *[(k, 32) for k in tr.rng_o.keys])
        first = False
    else:                                                                        # weights of this case
        for nm in ALL + ["vt0", "vt1"]:
            t = Tn[nm]
            for s, base, W in (("w", t.w_base, pre.P[nm + ".w"].m), ("b", t.b_base, None)):
                if s == "w":
                    for a_, row in wlayout(W).items():
                        pg.add(2, (base + a_, 16), *[(x, 16) for x in row])
                else:
                    M = t.M
                    bp = torch.zeros(cdiv(M, 16) * 16, dtype=torch.int64)
                    bp[:M] = pre.P[nm + ".b"].m.view(-1)
                    for a_, row in wlayout(bp.view(-1, 16)).items():
                        pg.add(2, (base + a_, 16), *[(x, 16) for x in row])
            pg.add(18, (t.ti, 8), (int(pre.P[nm + ".w"].e), EW))
            pg.add(18, (t.ti + 1, 8), (int(pre.P[nm + ".b"].e), EW))

    # optimizer state, gradients
    pg.add(22, *[(v, 32) for v in u32(pre.p1["wm"]) + u32(pre.p2["wm"]) + u32(pre.p1["v"]) + u32(pre.p2["v"])],
           (int(pre.rng_o.ctr), 32))

    def blocks(nm, s):
        t = Tn[nm]
        if s == "w":
            return t.M, t.K, t.g_base, t.ti
        return 1, t.M, t.gb_base, t.ti + 1

    for nm in ALL:
        for s in ("w", "b"):
            rows, cols, gbase, ti = blocks(nm, s)
            nb = cdiv(cols, 16)
            st = pre.adam[f"{nm}.{s}"]
            pg.add(20, (ti, 8), (int(st.m.e), EW), (int(st.T), 32), (int(st.fresh), 8))
            mp, eb = G0[f"{nm}.{s}"]
            mm = torch.zeros(rows, nb * 16, dtype=torch.int64)
            cc = torch.zeros(rows, nb * 16, dtype=torch.int64)
            mm[:, :cols], cc[:, :cols] = st.m.m.view(rows, cols), st.c.view(rows, cols)
            for rr in range(rows):
                for j in range(nb):
                    blk = rr * nb + j
                    pg.add(5, (gbase + blk, 16), (int(eb[blk, 0]), EW),
                           *[(int(v), 16) for v in mp[rr, 16 * j:16 * j + 16]])
                    by = [int(v) & 0xFF for v in mm[rr, 16 * j:16 * j + 16]] + \
                         [int(v) & 0xFF for v in cc[rr, 16 * j:16 * j + 16]]
                    words = [sum(by[4 * i + q] << (8 * q) for q in range(4)) for i in range(8)]
                    pg.add(21, (gbase + blk, 16), *[(w, 32) for w in reversed(words)][::-1])
    zm, ze = z.m.view(216, -1), z.e.reshape(216, -1)[:, :1]
    for i in range(27):
        pg.load_vec(ZC[i], zm[8 * i:8 * i + 8], ze[8 * i:8 * i + 8])

    def zregs(mu, sd, check=False):
        isd = ((1 << 32) + sd // 2) // sd
        for k, v in enumerate((mu >> 16, mu & 0xFFFF, isd >> 16, isd & 0xFFFF, sd >> 16, sd & 0xFFFF)):
            pg.load_vec(ZR[k], v.view(1, -1), T([[0]]), check=check)

    zregs(pre.z_mu, pre.z_sd)
    pg.add(28, (pre.n_upd, 32))
    pg.command(OP_OPT)
    zregs(tr.z_mu, tr.z_sd, check=True)
    pg.add(29, (tr.n_upd, 32))

    # checks
    pg.add(27, (sc["wm"]["cm"], 32), (sc["wm"]["ce"], EW), (sc["v"]["cm"], 32), (sc["v"]["ce"], EW),
           (sc["wm"]["am"], 32), (sc["wm"]["ae"], EW), (sc["v"]["am"], 32), (sc["v"]["ae"], EW))
    pg.add(25, *[(v, 32) for v in u32(tr.p1["wm"]) + u32(tr.p2["wm"]) + u32(tr.p1["v"]) + u32(tr.p2["v"])],
           (int(tr.rng_o.ctr), 32))
    for nm in ALL + ["vt0", "vt1"]:
        t = Tn[nm]
        for s in ("w", "b"):
            rows, cols, gbase, ti = blocks(nm, s)
            W = tr.P[f"{nm}.{s}"]
            st = tr.adam.get(f"{nm}.{s}")
            pg.add(24, (ti, 8), (int(W.e), EW), (int(st.m.e) if st else 0, EW), (int(st.T) if st else 0, 32))
            # weight words
            if s == "w":
                for a_, row in wlayout(W.m).items():
                    tt, rr = divmod(a_, rows)
                    mask = sum(1 << ((rr % 16 + c) % 16) for c in range(16) if 16 * tt + c < cols)
                    pg.add(26, (t.w_base + a_, 16), (mask, 16), *[(x, 16) for x in row])
            else:
                bp = torch.zeros(cdiv(cols, 16) * 16, dtype=torch.int64)
                bp[:cols] = W.m.view(-1)
                for a_, row in wlayout(bp.view(-1, 16)).items():
                    mask = sum(1 << ((a_ % 16 + c) % 16) for c in range(16) if 16 * a_ + c < cols)
                    pg.add(26, (t.b_base + a_, 16), (mask, 16), *[(x, 16) for x in row])
            if nm.startswith("vt"):
                continue
            nb = cdiv(cols, 16)
            mm = torch.zeros(rows, nb * 16, dtype=torch.int64)
            cc = torch.zeros(rows, nb * 16, dtype=torch.int64)
            mm[:, :cols], cc[:, :cols] = st.m.m.view(rows, cols), st.c.view(rows, cols)
            for rr in range(rows):
                for j in range(nb):
                    blk = rr * nb + j
                    mask = sum(1 << c for c in range(16) if 16 * j + c < cols)
                    by = [int(v) & 0xFF for v in mm[rr, 16 * j:16 * j + 16]] + \
                         [int(v) & 0xFF for v in cc[rr, 16 * j:16 * j + 16]]
                    words = [sum(by[4 * i + q] << (8 * q) for q in range(4)) for i in range(8)]
                    pg.add(23, (gbase + blk, 16), (mask, 16), *[(w, 32) for w in words])
                    if rr % 7 == 0:                                              # cleared gradient block
                        pg.add(9, (gbase + blk, 16), (-(1 << 20), EW), *[(0, 16)] * 16)
pg.write(OUT / "opt_seq.hex")
print(f"opt_seq: microcode {len(img)} words, {len(pg.lines)} lines, gradient blocks {pg.g_next}")
