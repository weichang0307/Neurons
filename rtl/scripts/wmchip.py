"""The WM-chip microcode image: one lane-memory layout and every command's program (spec 8, 9).

Lane memory (1024 words x 8 lanes, 16 elements per word):
  persistent   X (live latent, lane 0), MU / ISD (observation normalizer, all lanes), ONE (all lanes),
               ZR (latent normalizer registers, lane 0: mu hi, mu lo, isd hi, isd lo, sd hi, sd lo, 8 words each),
               PM (plan mean transfer, lane 0), SNAP (4 snapshot slots: x, plan mean)
  per command  each command's working vectors start at P_TOP; commands never overlap in time.
Stage memory: 2 slots of the host's packed TRAIN batch (LOAD_BATCH); TRAIN and ENCODE unpack it with DMA.

Program pieces built on symbolic vectors (Body) get scratch addresses from a liveness allocator. Stochastic
operations of TRAIN take their draw offsets from the golden call order (train offsets, see gen_train_vectors).
"""
from __future__ import annotations

import json
import pathlib
import sys


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from wmasm import Microcode, Program, Vec, cdiv  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OFFSETS_JSON = pathlib.Path(__file__).resolve().parent / "train_offsets.json"

NL, L, B = 8, 48, 24
OP = dict(INIT=0x1, OBSERVE=0x2, PLAN=0x3, COMMIT=0x4, LOAD_BATCH=0x5, TRAIN=0x6, READ_LATENT=0x7, LOAD=0x8,
          READ=0x9, SNAPSHOT=0xA, RESTORE=0xB, IMAGINE=0xC, ENCODE=0xD)
# tensors in LOAD / READ target order (spec appendix A): target 2 i = weights, 2 i + 1 = bias; tensor table the same
TNAMES = ["act", "gi", "gh", "dec0", "dec1", "upd0", "upd1", "upd2", "rew0", "rew1", "v0", "v1", "vt0", "vt1"]
SHAPES = {"act": (128, 6), "gi": (384, 128), "gh": (384, 128), "dec0": (128, 128), "dec1": (15, 128),
          "upd0": (128, 159), "upd1": (128, 128), "upd2": (128, 128), "rew0": (64, 128), "rew1": (1, 64),
          "v0": (128, 128), "v1": (1, 128), "vt0": (128, 128), "vt1": (1, 128)}
WM_GROUP, V_GROUP = TNAMES[:10], ["v0", "v1"]
T_OBSNORM, T_ZNORM, T_X, T_MEAN, T_ADAM, T_OPT, T_RNG, T_FULL = 0x20, 0x21, 0x22, 0x23, 0x30, 0x50, 0x51, 0x7F
# LOAD / READ targets with a program (AdamW state 0x30 + 2 i (+1): tensors with gradients, i.e. not the V target)
FULL_STATE = (list(range(2 * len(TNAMES))) + [T_OBSNORM, T_ZNORM, T_X, T_MEAN]
              + [T_ADAM + k for k in range(2 * len(TNAMES)) if not TNAMES[k >> 1].startswith("vt")] + [T_OPT, T_RNG])
# packed TRAIN batch (18,428 bytes): word offsets of its arrays in a stage slot
SB_OBS_M, SB_OBS_E, SB_ACT, SB_REW, SB_WORDS = 0, 2940, 3038, 4214, 4607
SR_P, SR_NUPD = 16, 24
LTOP = 1024


# ================================================================ symbolic program pieces
class Tmp:
    def __init__(self, name, n):
        self.name, self.n = name, n


class AR:
    """Element t + dt of an array (word stride s), addressed through the time-step register r1."""
    def __init__(self, base, dt, s, n):
        self.base, self.dt, self.s, self.n = base, dt, s, n


def arr(v, s, n):
    return lambda dt=0: AR(v.addr, dt, s, n)


class Body:
    """Operations on symbolic vectors; temporaries get scratch addresses by liveness."""
    def __init__(self):
        self.ops = []                          # (kind, args, kwargs, draws)

    def mx(self, mode, t, draws=0, **k):
        self.ops.append(("mx", (mode, t), k, draws))

    def ew(self, op, n, srcs, dsts, draws=0, **k):
        self.ops.append(("ew", (op, n, srcs, dsts), k, draws))

    def ins(self, fn, *a, **k):
        self.ops.append(("ins", (fn,) + a, k, 0))

    def ndraws(self):
        return sum(o[3] for o in self.ops)


def tmps_of(op):
    kind, a, k, _ = op
    vs = []
    if kind == "mx":
        vs = [k.get("x"), k.get("d"), k.get("out")]
    elif kind == "ew":
        vs = [s[0] if isinstance(s, tuple) else s for s in a[2]] + list(a[3])
    return [v for v in vs if isinstance(v, Tmp)]


def allocate(body, base, top):
    first, last = {}, {}
    for i, op in enumerate(body.ops):
        for v in tmps_of(op):
            first.setdefault(v, i)
            last[v] = i
    addr, live = {}, []                       # live: (last, start, size)
    for v in sorted(first, key=lambda v: first[v]):
        live = [x for x in live if x[0] >= first[v]]
        size = cdiv(v.n, 16)
        a = base
        for _, s, sz in sorted(live, key=lambda x: x[1]):
            if a + size <= s:
                break
            a = max(a, s + sz)
        assert a + size <= top, f"scratch overflow at {v.name}: {a + size} > {top}"
        addr[v] = a
        live.append((last[v], a, size))
    return addr, max([addr[v] + cdiv(v.n, 16) for v in addr] or [base])


def emit(uc, body, offsets, base, top=LTOP):
    """offsets: draw offsets (relative to the stream-3 counter at body start), in golden call order."""
    addr, hi = allocate(body, base, top)
    oi = 0

    def res(v, fid, patches):
        if isinstance(v, Tmp):
            return Vec(v.name, v.n, addr[v])
        if isinstance(v, AR):
            patches.append((1, fid, v.s))
            return Vec("ar", v.n, (v.base + v.dt * v.s) & 0x3FF)
        return v
    for kind, a, k, draws in body.ops:
        rng = list(offsets[oi:oi + draws])
        oi += draws
        if kind == "ins":
            getattr(uc, a[0])(*a[1:], **k)
            continue
        patches = []
        if kind == "mx":
            mode = a[0]
            k = dict(k)
            fid = {"x": 1, "d": 2 if mode == "G" else 1, "out": 3}
            for key in ("x", "d", "out"):
                if key in k:
                    k[key] = res(k[key], fid[key], patches)
            if draws == 2:
                k["rng0"], k["rng1"] = rng
            elif draws == 1:
                k["rng0"] = rng[0]
            assert len(patches) <= 3
            uc.mx(mode, a[1], patches=patches, **k)
        else:
            op, n, srcs, dsts = a
            S = []
            for i, s in enumerate(srcs):
                if isinstance(s, tuple):
                    S.append((res(s[0], 1 + i, patches), s[1], s[2]))
                else:
                    S.append(res(s, 1 + i, patches))
            sp = [x for x in patches if x[1] <= 6]
            if len(sp) > 1 and len(sp) == len(srcs) and len({x[2] for x in sp}) == 1:
                patches = [(1, 13, sp[0][2])]                # one patch moves every source
            D = [res(d_, 7 + i, patches) for i, d_ in enumerate(dsts)]
            if draws:
                k = dict(k, rng=rng[0])
            assert len(patches) <= 3, (op, patches)
            uc.ew(op, n, S, D, patches=patches, **k)
    assert oi == len(offsets), (oi, len(offsets))
    return hi


S16 = dict(rnd="stoch")


# ================================================================ the chip
class Chip:
    """Layout (lane memory, weight memory, gradient buffer, tensor table) and microcode of every command."""

    def __init__(self, pg: Program | None = None):
        self.pg = pg or Program(NL)
        pg = self.pg
        pg.texp_ops = True
        assert pg.l_next == 0 and pg.w_next == 0
        self.Tn = {nm: pg.tensor_alloc(nm, *SHAPES[nm], grads=not nm.startswith("vt")) for nm in TNAMES}
        # ---- persistent lane memory
        P = {}
        for nm, n in (("X", 128), ("MU", 15), ("ISD", 15), ("ONE", 1)):
            P[nm] = pg.vec(nm, n)
        self.ZR = [pg.vec(f"zr{i}", 128) for i in range(6)]
        P["PM"] = pg.vec("PM", 48)
        self.SNAP = pg.vec("SNAP", 16 * 11 * 4)          # slot k: x at + 11 k, plan mean at + 11 k + 8
        self.P = P
        self.P_TOP = pg.l_next
        assert all(self.ZR[i].addr == self.ZR[0].addr + 8 * i for i in range(6))
        assert P["ISD"].addr == P["MU"].addr + 1

    # ------------------------------------------------------------ per-command region allocator
    def region(self, spec):
        """Vectors from P_TOP up: spec = [(name, elements)]; returns (dict, next free word)."""
        a, out = self.P_TOP, {}
        for nm, n in spec:
            out[nm] = Vec(nm, n, a)
            a += cdiv(n, 16)
        assert a <= LTOP
        return out, a

    # ------------------------------------------------------------ shared pieces
    def gru_fwd(self, bd, x_in, a_in, out, c):
        """x_out = gru(x_in, a); c: cache dict of temporaries."""
        Tn = self.Tn
        c.update({nm: Tmp(nm, n) for nm, n in (("aq", 6), ("u", 128), ("gi", 384), ("gh", 384), ("r", 128),
                                               ("z", 128), ("n", 128), ("sr", 128), ("sz", 128), ("sn", 128))})
        bd.ew("COPY", 6, [a_in], [c["aq"]], rnd="near", bits=8)
        bd.mx("F", Tn["act"], x=c["aq"], out=c["u"], relu=True)
        bd.mx("F", Tn["gi"], x=c["u"], out=c["gi"], out_bits=16)
        bd.mx("F", Tn["gh"], x=x_in, out=c["gh"], out_bits=16)
        bd.ew("GATES", 128, [(c["gi"], 0, 384), (c["gi"], 128, 384), (c["gi"], 256, 384), (c["gh"], 0, 384),
                             (c["gh"], 128, 384), (c["gh"], 256, 384)], [c[k] for k in ("r", "z", "n", "sr", "sz", "sn")])
        bd.ew("GRUOUT", 128, [c["z"], c["n"], x_in], [out], rnd="near")

    def assim_fwd(self, bd, x_in, t_on, c, xp_out=None):
        """predict(x_in) and the assimilate layers; xp_out: also the updated latent."""
        Tn, P = self.Tn, self.P
        c.update({nm: Tmp(nm, n) for nm, n in (("xq", 128), ("hd", 128), ("pin", 15), ("err", 15), ("h0", 159),
                                               ("h1", 128), ("h2", 128))})
        bd.ew("COPY", 128, [x_in], [c["xq"]], rnd="near", bits=8)
        bd.mx("F", Tn["dec0"], x=c["xq"], out=c["hd"], relu=True)
        bd.mx("F", Tn["dec1"], x=c["hd"], out=c["pin"])
        bd.ew("ADD", 15, [t_on, c["pin"]], [c["err"]], rnd="near", neg=True)
        bd.ew("CONCAT", 159, [(x_in, 0, 128), (t_on, -128, 15), (c["err"], -143, 15), (P["ONE"], -158, 1)],
              [c["h0"]], rnd="near", bits=8)
        bd.mx("F", Tn["upd0"], x=c["h0"], out=c["h1"], relu=True)
        bd.mx("F", Tn["upd1"], x=c["h1"], out=c["h2"], relu=True)
        if xp_out is not None:
            h3 = Tmp("h3", 128)
            bd.mx("F", Tn["upd2"], x=c["h2"], out=h3)
            bd.ew("ADD", 128, [x_in, h3], [xp_out], rnd="near")

    def heads(self, bd, x, out):
        """out = {r hi, r lo, v hi, v lo}: golden GoldenWM.heads (reward head, V head on the normalized latent)."""
        Tn = self.Tn
        xq, hr, rr, zq, hv, vv = (Tmp("hxq", 128), Tmp("hhr", 64), Tmp("hrr", 1), Tmp("hzq", 128), Tmp("hhv", 128),
                                  Tmp("hvv", 1))
        bd.ew("COPY", 128, [x], [xq], rnd="near", bits=8)
        bd.mx("F", Tn["rew0"], x=xq, out=hr, relu=True)
        bd.mx("F", Tn["rew1"], x=hr, out=rr)
        bd.ew("ZNORM", 128, [x] + self.ZR[:4], [zq], rnd="near", bits=8)
        bd.mx("F", Tn["v0"], x=zq, out=hv, relu=True)
        bd.mx("F", Tn["v1"], x=hv, out=vv)
        bd.ew("HEADS", 4, [rr, vv], [out])

    def batch_dma(self, uc, on, a, r=None, nv=49):
        """Unpack the stage slot (command arg0 bit 0): observations -> on[t] (mantissas, exponents), actions ->
        a[t] (exponent -14), rewards -> r[t] = {hi, lo}."""
        uc.dma("VEC", stage=True, soff=SB_OBS_M, nl=NL, nv=nv, n=15, addr=on.addr, vs=1)
        uc.dma("EXP", stage=True, soff=SB_OBS_E, nl=NL, nv=nv, addr=on.addr, vs=1)
        uc.dma("VEC", stage=True, soff=SB_ACT, nl=NL, nv=nv, n=6, addr=a.addr, vs=1, expm=3, ti=-14 & 63)
        if r is not None:
            uc.dma("Q32", stage=True, soff=SB_REW, nl=NL, nv=nv, n=1, addr=r.addr, vs=1)

    # ------------------------------------------------------------ programs
    def build(self, offs=None, stop="all", consts=None):
        """offs: TRAIN draw offsets (train_offsets.json); consts: TRAIN loss-scale constants {name: (m, e)}."""
        if offs is None:
            offs = json.loads(OFFSETS_JSON.read_text())
        if consts is None:
            consts = train_consts()
        uc = Microcode(NL)
        self.prog_init(uc)
        self.prog_step(uc)
        self.prog_train(uc, offs, stop, consts)
        self.prog_imagine(uc)
        self.prog_encode(uc)
        self.prog_data(uc)
        return uc

    def prog_init(self, uc):
        P, ZR = self.P, self.ZR
        zero = (P["ONE"], 0, 0)
        uc.begin(OP["INIT"])
        uc.sys("RNGINIT")
        uc.sys("OPTINIT")
        uc.opt("CLR", g_range=(0, self.pg.g_next))                    # empty gradient buffer, AdamW state 0
        uc.setm(0xFF, P["ONE"].addr, 1, 1)
        uc.setexp(0xFF, P["ONE"], 0)
        uc.ew("COPY", 128, [zero], [P["X"]], nl=1)                     # x = 0 (exponent 0)
        uc.ew("COPY", 48, [zero], [P["PM"]], nl=1)
        uc.pl("MLOAD", P["PM"])                                        # plan mean = 0
        for k in (0, 1, 4):                                            # latent normalizer: mu = 0, sd = 1 (Q12)
            uc.ew("COPY", 128, [zero], [ZR[k]], nl=1)
        for w in range(8):
            uc.setm(0x01, ZR[5].addr + w, 16, 1 << 12)
        uc.pl("ZISD", None, ZR[0])
        uc.end()

    def prog_step(self, uc):
        """OBSERVE, COMMIT (1 lane) and PLAN (8 lanes): the phase-4/5 programs with their host transfers."""
        P, Tn, ZR = self.P, self.Tn, self.ZR
        V, _ = self.region([("o", 15), ("a", 6), ("on", 15), ("xq8", 128), ("h", 128), ("p", 15), ("err", 15),
                            ("h0", 159), ("h1", 128), ("h2", 128), ("h3", 128), ("aq", 6), ("u", 128), ("gi", 384),
                            ("gh", 384), ("r", 128), ("z", 128), ("n", 128), ("sr", 128), ("sz", 128), ("sn", 128),
                            ("acts", 128), ("xr", 128), ("hr", 64), ("rr", 1), ("zq", 128), ("hv", 128), ("vv", 1),
                            ("pa", 6)])
        self.V = V
        uc.begin(OP["OBSERVE"])
        uc.dma("VEC", nl=1, n=15, addr=V["o"].addr, expm=2, pad=3)    # 15 x int16, int8 exponent, 3 pad
        uc.ew("NORM", 15, [V["o"], P["MU"], P["ISD"]], [V["on"]], rnd="near", nl=1)
        uc.ew("COPY", 128, [P["X"]], [V["xq8"]], rnd="near", bits=8, nl=1)
        uc.mx("F", Tn["dec0"], x=V["xq8"], out=V["h"], relu=True, nl=1)
        uc.mx("F", Tn["dec1"], x=V["h"], out=V["p"], nl=1)
        uc.ew("ADD", 15, [V["on"], V["p"]], [V["err"]], rnd="near", neg=True, nl=1)
        uc.ew("CONCAT", 159, [(P["X"], 0, 128), (V["on"], -128, 15), (V["err"], -143, 15), (P["ONE"], -158, 1)],
              [V["h0"]], rnd="near", bits=8, nl=1)
        uc.mx("F", Tn["upd0"], x=V["h0"], out=V["h1"], relu=True, nl=1)
        uc.mx("F", Tn["upd1"], x=V["h1"], out=V["h2"], relu=True, nl=1)
        uc.mx("F", Tn["upd2"], x=V["h2"], out=V["h3"], nl=1)
        uc.ew("ADD", 128, [P["X"], V["h3"]], [P["X"]], rnd="near", nl=1)
        uc.end()
        uc.begin(OP["COMMIT"])
        uc.dma("VEC", nl=1, n=6, addr=V["a"].addr, expm=3, ti=-14 & 63)  # 6 x Q14 (exponent -14)
        self.evolve_ops(uc, V["a"], P["X"], 1)
        uc.end()
        uc.begin(OP["PLAN"])
        uc.pl("INIT")
        uc.loop(3, 2)                                                    # iterations
        uc.pl("ITER")
        uc.loop(0, 1, from_arg=True)                                     # N / 8 batches, one sample per lane
        uc.pl("SAMPLE", V["acts"])
        uc.ew("BCAST", 128, [P["X"]], [V["xr"]], nl=NL)
        uc.loop(8, 0)                                                    # horizon
        self.evolve_ops(uc, V["acts"], V["xr"], NL, patches=[(0, 1, 1)])  # action of step r0 at acts + r0
        uc.ew("COPY", 128, [V["xr"]], [V["xq8"]], rnd="near", bits=8, nl=NL)
        uc.mx("F", Tn["rew0"], x=V["xq8"], out=V["hr"], relu=True, nl=NL)
        uc.mx("F", Tn["rew1"], x=V["hr"], out=V["rr"], nl=NL)
        uc.pl("RET", V["rr"])
        uc.endloop()
        uc.ew("ZNORM", 128, [V["xr"]] + ZR[:4], [V["zq"]], rnd="near", bits=8, nl=NL)
        uc.mx("F", Tn["v0"], x=V["zq"], out=V["hv"], relu=True, nl=NL)
        uc.mx("F", Tn["v1"], x=V["hv"], out=V["vv"], nl=NL)
        uc.pl("VAL", V["vv"])
        uc.endloop()
        uc.pl("REFIT")
        uc.endloop()
        uc.pl("PICK", V["pa"])
        uc.dma("VEC", dir_out=True, nl=1, n=6, addr=V["pa"].addr)      # 6 x int16 Q14
        uc.end()

    def evolve_ops(self, uc, a, x, nl, patches=()):
        """x = evolve(x, a) in place (fixed scratch of prog_step)."""
        V, Tn = self.V, self.Tn
        uc.ew("COPY", 6, [a], [V["aq"]], rnd="near", bits=8, nl=nl, patches=patches)
        uc.mx("F", Tn["act"], x=V["aq"], out=V["u"], relu=True, nl=nl)
        uc.mx("F", Tn["gi"], x=V["u"], out=V["gi"], out_bits=16, nl=nl)
        uc.mx("F", Tn["gh"], x=x, out=V["gh"], out_bits=16, nl=nl)
        uc.ew("GATES", 128, [(V["gi"], 0, 384), (V["gi"], 128, 384), (V["gi"], 256, 384), (V["gh"], 0, 384),
                             (V["gh"], 128, 384), (V["gh"], 256, 384)],
              [V["r"], V["z"], V["n"], V["sr"], V["sz"], V["sn"]], nl=nl)
        uc.ew("GRUOUT", 128, [V["z"], V["n"], x], [x], rnd="near", nl=nl)

    # ------------------------------------------------------------ IMAGINE (0x0C)
    def prog_imagine(self, uc):
        """arg0 [3:0] n lanes, bit 4 RET_LATENTS, bit 5 START_FROM_X; arg1 = H. All 8 lanes compute; the transfers
        move n. Payload: n latents (unless START_FROM_X), actions [n][H][6]. Output [n][H] x (r, v), then [n][H]
        latents if RET_LATENTS."""
        P = self.P
        R, top = self.region([("XI", 128), ("AI", 16 * 64), ("RV", 16 * 64), ("ZI", 128 * 64)])
        self.IM = R
        uc.begin(OP["IMAGINE"])
        uc.loop(1, 3, flag=5, inv=True)
        uc.dma("VEC", nl_arg=True, n=128, addr=R["XI"].addr, expm=2, pad=3)
        uc.endloop()
        uc.loop(1, 3, flag=5)
        uc.ew("BCAST", 128, [P["X"]], [R["XI"]], nl=NL)
        uc.endloop()
        uc.dma("VEC", nl_arg=True, nv_arg=True, n=6, addr=R["AI"].addr, vs=1, expm=3, ti=-14 & 63)
        uc.setidx(1, 0)
        uc.loop(0, 0, arg=1)                                             # H steps
        bd = Body()
        self.gru_fwd(bd, R["XI"], arr(R["AI"], 1, 6)(), R["XI"], {})
        self.heads(bd, R["XI"], arr(R["RV"], 1, 4)())
        bd.ins("loop", 1, 3, flag=4)
        bd.ew("COPY", 128, [R["XI"]], [arr(R["ZI"], 8, 128)()])
        bd.ins("endloop")
        bd.ins("idxadd", 1, 1)
        self.im_top = emit(uc, bd, [], base=top)
        uc.endloop()
        uc.dma("Q32", dir_out=True, nl_arg=True, nv_arg=True, n=2, addr=R["RV"].addr, vs=1)
        uc.loop(1, 3, flag=4)
        uc.dma("VEC", dir_out=True, nl_arg=True, nv_arg=True, n=128, addr=R["ZI"].addr, vs=8, expm=2, pad=3)
        uc.endloop()
        uc.end()

    # ------------------------------------------------------------ ENCODE (0x0D)
    def prog_encode(self, uc):
        """arg0 bit 0 slot, bit 1 RET_HEADS, bits 2-3 start (0: x = 0, 1: live x); arg1 = T. Every step visible:
        assimilate -> z_t -> evolve (+ heads). Output [8][T] latents, then [8][T] x (r, v) if RET_HEADS."""
        P = self.P
        R, top = self.region([("ON", 16 * 49), ("A", 16 * 49), ("ZE", 128 * 49), ("RV", 16 * 49), ("XE", 128)])
        self.EN = R
        ONt, At, ZEt, RVt = arr(R["ON"], 1, 15), arr(R["A"], 1, 6), arr(R["ZE"], 8, 128), arr(R["RV"], 1, 4)
        uc.begin(OP["ENCODE"])
        self.batch_dma(uc, R["ON"], R["A"])
        bd = Body()
        bd.ins("setidx", 1, 0)
        bd.ins("loop", 0, 0, arg=1)
        bd.ew("NORM", 15, [ONt(), P["MU"], P["ISD"]], [ONt()], rnd="near")      # in place
        bd.ins("idxadd", 1, 1)
        bd.ins("endloop")
        bd.ew("COPY", 128, [(P["ONE"], 0, 0)], [R["XE"]])                       # x = 0
        bd.ins("loop", 1, 3, flag=2)
        bd.ew("BCAST", 128, [P["X"]], [R["XE"]])                                # start = live x
        bd.ins("endloop")
        bd.ins("setidx", 1, 0)
        bd.ins("loop", 0, 0, arg=1)                                             # T steps
        self.assim_fwd(bd, R["XE"], ONt(), {}, xp_out=ZEt())
        self.gru_fwd(bd, ZEt(), At(), R["XE"], {})
        bd.ins("loop", 1, 3, flag=1)
        self.heads(bd, R["XE"], RVt())
        bd.ins("endloop")
        bd.ins("idxadd", 1, 1)
        bd.ins("endloop")
        self.en_top = emit(uc, bd, [], base=top)
        uc.dma("VEC", dir_out=True, nl=NL, nv_arg=True, n=128, addr=R["ZE"].addr, vs=8, expm=2, pad=3)
        uc.loop(1, 3, flag=1)
        uc.dma("Q32", dir_out=True, nl=NL, nv_arg=True, n=2, addr=R["RV"].addr, vs=1)
        uc.endloop()
        uc.end()

    # ------------------------------------------------------------ data movement
    def target_body(self, uc, tid, rd):
        """Microcode of LOAD (rd = False) / READ target tid without begin / end (reused by the full state 0x7F)."""
        P, ZR, Tn = self.P, self.ZR, self.Tn
        if tid < 2 * len(TNAMES):                                       # tensors 0x00-0x1B
            t, bias = Tn[TNAMES[tid >> 1]], bool(tid & 1)
            if bias:
                uc.dma("TEN", dir_out=rd, bias=True, n=t.M, ti=t.ti + 1, w_base=t.b_base)
            else:
                uc.dma("TEN", dir_out=rd, ti=t.ti, w_base=t.w_base, rows=t.M, cols=t.K)
        elif tid == T_OBSNORM:                                          # observation normalizer: 2 QTensors
            uc.dma("VEC", dir_out=rd, nl=1, nv=2, n=15, addr=P["MU"].addr, vs=1, expm=1)
            if not rd:
                for v in (P["MU"], P["ISD"]):
                    uc.ew("BCAST", 15, [v], [v], nl=NL)
        elif tid == T_ZNORM:                                            # latent normalizer mu, sd (int32 Q12)
            uc.dma("Q32", dir_out=rd, nl=1, n=128, addr=ZR[0].addr, hoff=8)
            uc.dma("Q32", dir_out=rd, nl=1, n=128, addr=ZR[4].addr, hoff=8)
            if not rd:
                uc.pl("ZISD", None, ZR[0])
        elif tid == T_X:
            uc.dma("VEC", dir_out=rd, nl=1, n=128, addr=P["X"].addr, expm=2, pad=3)
        elif tid == T_MEAN:                                             # plan mean [8][6] Q14
            if rd:
                uc.pl("MSAVE", P["PM"])
            uc.dma("VEC", dir_out=rd, nl=1, n=48, addr=P["PM"].addr)
            if not rd:
                uc.pl("MLOAD", P["PM"])
        elif T_ADAM <= tid < T_ADAM + 2 * len(TNAMES):                  # AdamW state: header, m bytes, codes
            t, bias = Tn[TNAMES[(tid - T_ADAM) >> 1]], bool((tid - T_ADAM) & 1)
            assert t.grads
            rows, cols, gb, ti = (1, t.M, t.gb_base, t.ti + 1) if bias else (t.M, t.K, t.g_base, t.ti)
            uc.dma("AHD", dir_out=rd, n=2, ti=ti)
            for half in (0, 1):
                uc.dma("ADM", dir_out=rd, expm=half, w_base=gb, rows=rows, cols=cols)
        elif tid == T_OPT:                                              # beta powers {lo, hi} x 4, update count
            uc.dma("REG", dir_out=rd, n=9, addr=SR_P)
        elif tid == T_RNG:                                              # 4 x (base, counter), ARX keys
            uc.dma("REG", dir_out=rd, n=14, addr=0)
        else:
            raise ValueError(tid)

    def prog_data(self, uc):
        P = self.P
        uc.begin(OP["READ_LATENT"])
        uc.dma("VEC", dir_out=True, nl=1, n=128, addr=P["X"].addr, expm=2, pad=3)
        uc.end()
        for rd in (False, True):
            for tid in FULL_STATE:
                uc.begin_target(tid, rd)
                self.target_body(uc, tid, rd)
                uc.end()
            uc.begin_target(T_FULL, rd)                                 # full state: every target in id order
            for tid in FULL_STATE:
                self.target_body(uc, tid, rd)
            uc.end()
        S = self.SNAP.addr
        for op, save in (("SNAPSHOT", True), ("RESTORE", False)):
            uc.begin(OP[op])
            uc.setidx(0, 11, arg0=True)
            if save:
                uc.pl("MSAVE", P["PM"])
                uc.ew("COPY", 128, [P["X"]], [Vec("sx", 128, S)], nl=1, patches=[(0, 7, 1)])
                uc.ew("COPY", 48, [P["PM"]], [Vec("sm", 48, S + 8)], nl=1, patches=[(0, 7, 1)])
            else:
                uc.ew("COPY", 128, [Vec("sx", 128, S)], [P["X"]], nl=1, patches=[(0, 1, 1)])
                uc.ew("COPY", 48, [Vec("sm", 48, S + 8)], [P["PM"]], nl=1, patches=[(0, 1, 1)])
                uc.pl("MLOAD", P["PM"])
            uc.end()

    # ------------------------------------------------------------ TRAIN (0x06)
    def prog_train(self, uc, offs, stop, consts):
        P, ZR, Tn = self.P, self.ZR, self.Tn
        R, scr = self.region([("Z", 128 * L), ("R", 16 * 49), ("CT1", 15), ("CT25", 15), ("CR", 1), ("CV", 1),
                              ("DXN", 128), ("DH0", 159), ("X", 128), ("ON", 16 * 49), ("A", 16 * 49)])
        self.TR = R
        v_base = R["DXN"].addr                                            # V-phase arrays (fwd/bwd data dead)
        F = dict(R, MU=P["MU"], ISD=P["ISD"], ONE=P["ONE"])
        self.F = F
        Zt, ONt, At, Rt = arr(R["Z"], 8, 128), arr(R["ON"], 1, 15), arr(R["A"], 1, 6), arr(R["R"], 1, 2)
        self.scr = scr
        uc.begin(OP["TRAIN"])
        self.batch_dma(uc, R["ON"], R["A"], R["R"])
        for nm in ("CT1", "CT25", "CR", "CV"):                            # loss scales (golden _qconst)
            m, e = consts[nm]
            uc.setm(0xFF, R[nm].addr, R[nm].n, m)
            uc.setexp(0xFF, R[nm], e)
        # ---- NORM (in place) and x = 0
        bd = Body()
        bd.ins("setidx", 1, 0)
        bd.ins("loop", 49, 0)
        bd.ew("NORM", 15, [ONt(), F["MU"], F["ISD"]], [ONt()], rnd="near")
        bd.ins("idxadd", 1, 1)
        bd.ins("endloop")
        bd.ew("COPY", 128, [(F["ONE"], 0, 0)], [F["X"]])
        bd.ins("setidx", 1, 0)
        emit(uc, bd, [], base=scr)
        # ---- FWD
        for vis, cnt in ((True, (0, 1)), (False, (24, 0)), (True, (24, -1))):
            uc.loop(cnt[0], 0, arg=cnt[1])
            bd = Body()
            if vis:
                self.assim_fwd(bd, F["X"], ONt(), {}, xp_out=Zt())
            else:
                bd.ew("COPY", 128, [F["X"]], [Zt()])
            self.gru_fwd(bd, Zt(), At(), F["X"], {})
            bd.ins("idxadd", 1, 1)
            emit(uc, bd, [], base=scr)
            uc.endloop()
        if stop == "fwd":
            uc.end()
            return
        # ---- BWD
        uc.setidx(1, L - 1)
        hi = 0
        for nm, vis, dpe, dxn, w25, xin, _, cnt in classes(0):
            if cnt:
                uc.loop(cnt[0] & 0xFFFF, 0, arg=cnt[1])
            body = self.bwd_body(vis, dpe, dxn, w25, xin, Zt, ONt, At, Rt, last=(nm == "T0"))
            o, tot = offs["classes"][nm]
            hi = max(hi, emit(uc, body, o, base=scr))
            uc.idxadd(1, -1)
            uc.rngadv(tot)
            if cnt:
                uc.endloop()
        self.bwd_top = hi
        if stop == "bwd":
            uc.end()
            return
        # ---- VTRAIN
        rel, tail = offs["v_rel"], offs["v_tail"]
        vb = v_base
        ZQ, HV, DV = Vec("ZQ", 128, vb), Vec("HV", 128, vb + 216), Vec("DV", 1, vb + 432)
        self.VA = (ZQ, HV, DV)
        vtop = vb + 459
        ZQt = lambda: AR(ZQ.addr - 16 * 8, 0, 8, 128)  # noqa: E731
        HVt = lambda: AR(HV.addr - 16 * 8, 0, 8, 128)  # noqa: E731
        DVt = lambda: AR(DV.addr - 16, 0, 1, 1)        # noqa: E731
        zr = ZR[:4]
        bd = Body()
        bd.ins("setidx", 1, 16)
        bd.ins("loop", 27, 0)
        zqt, ht, vt, rs, vv = Tmp("zqt", 128), Tmp("ht", 128), Tmp("vt", 1), Tmp("rs", 2), Tmp("vv", 1)
        bd.ew("ZNORM", 128, [Zt(5)] + zr, [zqt], rnd="near", bits=8)
        bd.mx("F", Tn["vt0"], x=zqt, out=ht, relu=True)
        bd.mx("F", Tn["vt1"], x=ht, out=vt)
        bd.ew("RSUM", 2, [(Rt(j), 0, 2) for j in range(5)], [rs])
        bd.ew("ZNORM", 128, [Zt()] + zr, [ZQt()], rnd="near", bits=8)
        bd.mx("F", Tn["v0"], x=ZQt(), out=HVt(), relu=True)
        bd.mx("F", Tn["v1"], x=HVt(), out=vv)
        bd.ew("VTD", 1, [F["CV"], vv, vt, (rs, 0, 2)], [DVt()], draws=1, **S16)
        bd.ins("idxadd", 1, 1)
        bd.ins("rngadv", 8)
        bd.ins("endloop")
        self.v_top = emit(uc, bd, [0], base=vtop)
        uc.mx("G", Tn["v1"], x=HV, d=DV, rng0=rel[1] - 216, rng1=rel[2] - 216, nbat=27, xs=8, ds=1)
        uc.rngadv(rel[3] - 216)
        if stop == "vdbg":
            uc.end()
            return
        bd = Body()
        bd.ins("setidx", 1, 16)
        bd.ins("loop", 27, 0)
        dhv = Tmp("dhv", 128)
        bd.mx("B", Tn["v1"], d=DVt(), out=dhv, out_bits=16, stoch=True, draws=1)
        bd.ew("MASK", 128, [dhv, HVt()], [HVt()])                 # masked deltas in place over the hidden layer
        bd.ins("idxadd", 1, 1)
        bd.ins("rngadv", 1024)
        bd.ins("endloop")
        self.v_top = max(self.v_top, emit(uc, bd, [0], base=vtop))
        assert rel[4] - rel[3] == 216 * 128
        uc.mx("G", Tn["v0"], x=ZQ, d=HV, rng0=0, rng1=rel[5] - rel[4], nbat=27, xs=8, ds=8)
        uc.rngadv(tail)
        if stop == "v":
            uc.end()
            return
        # ---- OPT
        g_v0 = Tn["v0"].g_base
        g_end = Tn["v1"].gb_base + 1
        uc.opt("CLIP", grp=0, g_range=(0, g_v0))
        uc.opt("CLIP", grp=1, g_range=(g_v0, g_end - g_v0))
        uc.opt("ALPHA", grp=0)
        uc.opt("ALPHA", grp=1)
        for nm in WM_GROUP + V_GROUP:
            for bias in (False, True):
                uc.opt("ADAM", Tn[nm], bias=bias, grp=int(nm in V_GROUP))
        for k in ("0", "1"):
            for bias in (False, True):
                uc.opt("VTGT", Tn["vt" + k], bias=bias, src=Tn["v" + k], grp=1)
        uc.pl("ZSTAT", Vec("zc", 128, R["Z"].addr + 8 * 16), ZR[0])
        uc.end()

    def bwd_body(self, vis, dpe, dxn, w25, xin, Zt, ONt, At, Rt, last=False):
        """One backward step at t = r1. xin: 'gru' (recompute from Z[t-1]) or 'zero' (t = 0)."""
        F, Tn = self.F, self.Tn
        bd = Body()
        rc, c = {}, {}

        def lin_b(name, dy, xq, dx=None):
            bd.mx("G", Tn[name], x=xq, d=dy, draws=2)
            if dx is not None:
                bd.mx("B", Tn[name], d=dy, out=dx, out_bits=16, stoch=True, draws=1)
        if vis:
            x_in = Tmp("xin", 128)
            if xin == "gru":
                self.gru_fwd(bd, Zt(-1), At(-1), x_in, {})
            else:
                bd.ew("COPY", 128, [(F["ONE"], 0, 0)], [x_in])
            self.assim_fwd(bd, x_in, ONt(), rc)
        xo = Tmp("xo", 128)
        self.gru_fwd(bd, Zt(), At(), xo, c)
        for nm, n in (("xq", 128), ("hd", 128), ("p", 15), ("hr", 64), ("rh", 1)):
            c[nm] = Tmp("c" + nm, n)
        bd.ew("COPY", 128, [xo], [c["xq"]], rnd="near", bits=8)
        bd.mx("F", Tn["dec0"], x=c["xq"], out=c["hd"], relu=True)
        bd.mx("F", Tn["dec1"], x=c["hd"], out=c["p"])
        bd.mx("F", Tn["rew0"], x=c["xq"], out=c["hr"], relu=True)
        bd.mx("F", Tn["rew1"], x=c["hr"], out=c["rh"])
        dp = Tmp("dp", 15)
        bd.ew("MULDIFF", 15, [F["CT25" if w25 else "CT1"], c["p"], ONt(1)], [dp], draws=1, **S16)
        if dpe:
            dp2 = Tmp("dp2", 15)
            bd.ew("ADD", 15, [dp, (F["DH0"], 143, 159)], [dp2], draws=1, neg=True, **S16)
            dp = dp2
        drh = Tmp("drh", 1)
        bd.ew("MULDQ", 1, [F["CR"], c["rh"], (Rt(), 0, 2)], [drh], draws=1, **S16)
        dhd, dhdm, dxd = Tmp("dhd", 128), Tmp("dhdm", 128), Tmp("dxd", 128)
        lin_b("dec1", dp, c["hd"], dhd)
        bd.ew("MASK", 128, [dhd, c["hd"]], [dhdm])
        lin_b("dec0", dhdm, c["xq"], dxd)
        dhr, dhrm, dxr = Tmp("dhr", 64), Tmp("dhrm", 64), Tmp("dxr", 128)
        lin_b("rew1", drh, c["hr"], dhr)
        bd.ew("MASK", 64, [dhr, c["hr"]], [dhrm])
        lin_b("rew0", dhrm, c["xq"], dxr)
        dxm = Tmp("dxm", 128)
        bd.ew("ADD", 128, [dxd, dxr], [dxm], draws=1, **S16)
        if dxn:
            dxm2 = Tmp("dxm2", 128)
            bd.ew("ADD", 128, [dxm, F["DXN"]], [dxm2], draws=1, **S16)
            dxm = dxm2
        D = {nm: Tmp(nm, n) for nm, n in (("dn", 128), ("dz", 128), ("dh", 128), ("dan", 128), ("dghn", 128),
                                          ("dr", 128), ("daz", 128), ("dar", 128), ("dgi", 384), ("dgh", 384),
                                          ("dh2", 128), ("du", 128), ("dum", 128))}
        bd.ew("MULOMZ", 128, [dxm, c["z"]], [D["dn"]], draws=1, **S16)
        bd.ew("MULDIFF", 128, [dxm, Zt(), c["n"]], [D["dz"]], draws=1, **S16)
        bd.ew("MUL", 128, [dxm, c["z"]], [D["dh"]], draws=1, **S16)
        bd.ew("MUL", 128, [D["dn"], c["sn"]], [D["dan"]], eoff=-14, draws=1, **S16)
        bd.ew("MUL", 128, [D["dan"], c["r"]], [D["dghn"]], draws=1, **S16)
        bd.ew("MUL", 128, [D["dan"], (c["gh"], 256, 384)], [D["dr"]], draws=1, **S16)
        bd.ew("MUL", 128, [D["dz"], c["sz"]], [D["daz"]], eoff=-16, draws=1, **S16)
        bd.ew("MUL", 128, [D["dr"], c["sr"]], [D["dar"]], eoff=-16, draws=1, **S16)
        bd.ew("CONCAT", 384, [(D["dar"], 0, 128), (D["daz"], -128, 128), (D["dan"], -256, 128)], [D["dgi"]], draws=1,
              **S16)
        bd.ew("CONCAT", 384, [(D["dar"], 0, 128), (D["daz"], -128, 128), (D["dghn"], -256, 128)], [D["dgh"]], draws=1,
              **S16)
        lin_b("gh", D["dgh"], Zt(), D["dh2"])
        lin_b("gi", D["dgi"], c["u"], D["du"])
        bd.ew("MASK", 128, [D["du"], c["u"]], [D["dum"]])
        lin_b("act", D["dum"], c["aq"])
        if vis:
            dxp = Tmp("dxp", 128)
            bd.ew("ADD", 128, [D["dh"], D["dh2"]], [dxp], draws=1, **S16)
            u2, u2m, u1, u1m = Tmp("du2", 128), Tmp("du2m", 128), Tmp("du1", 128), Tmp("du1m", 128)
            lin_b("upd2", dxp, rc["h2"], u2)
            bd.ew("MASK", 128, [u2, rc["h2"]], [u2m])
            lin_b("upd1", u2m, rc["h1"], u1)
            bd.ew("MASK", 128, [u1, rc["h1"]], [u1m])
            lin_b("upd0", u1m, rc["h0"], F["DH0"])
            bd.ew("ADD", 128, [dxp, (F["DH0"], 0, 159)], [F["DXN"]], draws=1, **S16)
        else:
            bd.ew("ADD", 128, [D["dh"], D["dh2"]], [F["DXN"]], draws=1, **S16)
        if last:                                   # predict(0) backward: dp_from_e of step 0 into dec1, dec0
            dpe_, dhe, dhem = Tmp("dpe", 15), Tmp("dhe", 128), Tmp("dhem", 128)
            bd.ew("COPY", 15, [(F["DH0"], 143, 159)], [dpe_], neg=True)
            lin_b("dec1", dpe_, rc["hd"], dhe)
            bd.ew("MASK", 128, [dhe, rc["hd"]], [dhem])
            lin_b("dec0", dhem, rc["xq"])
        return bd


# backward step classes: (name, vis, dp_from_e, dx_next, weight 2.5, x_in, representative t, loop count (const, arg))
def classes(b0):
    return [("A", True, False, False, False, "gru", 47, None),
            ("B", True, True, True, False, "gru", 46, (23, -1)),
            ("C", False, True, True, False, None, b0 + 23, None),
            ("D", False, False, True, True, None, b0 + 22, (23, 0)),
            ("E", True, False, True, True, "gru", b0 - 1, None),
            ("F", True, True, True, False, "gru", b0 - 2, (-2, 1)),
            ("T0", True, True, True, False, "zero", 0, None)]


def train_consts():
    """TRAIN loss scales as 16-bit block-FP constants (golden GoldenTrainer._qconst): {name: (m, e)}."""
    from neurons.hw import golden_train as GT
    wsum = 2.5 * B + 1.0 * (L - B)                 # loss weights: 2.5 on 24 steps, 1 elsewhere (any b0)
    out = {}
    for nm, x in (("CT1", 2.0 * 1.0 / (15 * wsum * NL)), ("CT25", 2.0 * 2.5 / (15 * wsum * NL)),
                  ("CR", 2.0 / (NL * L)), ("CV", 2.0 / 216)):
        q = GT._q16(x)
        out[nm] = (int(q.m[0]), int(q.e))
    return out


def pack_batch(om, oe, a, r):
    """Host LOAD_BATCH payload (spec 9.5) as 4607 little-endian 32-bit words. om [8][49][15] int16 mantissas,
    oe [8][49] int8 exponents, a [8][49][6] int16 Q14, r [8][49] int32 Q16."""
    import struct
    b = bytearray()
    b += struct.pack("<%dh" % (8 * 49 * 15), *[int(v) for v in om.reshape(-1).tolist()])
    b += struct.pack("<%db" % (8 * 49), *[int(v) for v in oe.reshape(-1).tolist()])
    b += struct.pack("<%dh" % (8 * 49 * 6), *[int(v) for v in a.reshape(-1).tolist()])
    b += struct.pack("<%di" % (8 * 49), *[int(v) for v in r.reshape(-1).tolist()])
    b += bytes(4)
    assert len(b) == 18428
    return list(struct.unpack("<%dI" % (len(b) // 4), bytes(b)))


# ================================================================ host payload encoding (spec 9.5)
def to_words(b: bytes) -> list[int]:
    """Little-endian 32-bit words; the last word is zero-padded."""
    import struct
    b = bytes(b) + bytes(-len(b) % 4)
    return list(struct.unpack("<%dI" % (len(b) // 4), b))


def vec_bytes(m, e=None, exp_first=False, pad=0) -> bytes:
    """int16 mantissas (+ int8 exponent after them, or before with exp_first) + pad bytes."""
    import struct
    b = struct.pack("<%dh" % len(m), *[int(v) for v in m])
    if e is not None:
        eb = struct.pack("<b", int(e))
        b = eb + b if exp_first else b + eb
    return b + bytes(pad)


def latent_bytes(m, e) -> bytes:
    """Latent / observation layout: mantissas, int8 exponent, 3 pad."""
    return vec_bytes(m, e, pad=3)


def q32_bytes(vals) -> bytes:
    import struct
    return struct.pack("<%di" % len(vals), *[int(v) for v in vals])


def tensor_bytes(Wm, e) -> bytes:
    """LOAD / READ tensor: int8 exponent, then row-major int16 mantissas."""
    return vec_bytes([int(v) for v in Wm.reshape(-1).tolist()], e, exp_first=True)
