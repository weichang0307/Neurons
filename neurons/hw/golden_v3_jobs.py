"""WM-chip v3 job lists (hardware report G3, H9) and their interpreter.

Each command is an explicit list of coarse jobs (H9.2) with Loop blocks. The interpreter runs a list on a model
of the core: the SRAM image (port B), the lane memory (8 lanes, named vector slots of 16-bit values and staging
slots of 40-bit values, one exponent per slot and lane in the exponent file), and the per-lane max registers.
The same lists will be turned into the RTL step table; `golden_v3` (the functions) is the reference, and
tests/test_golden_v3_jobs.py requires bit-identical results (report G14).

Vector references are (slot, lo, hi) or a bare slot name (the whole slot).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from . import golden_v3 as g


# ------------------------------------------------------------------------------------------------
# job records
# ------------------------------------------------------------------------------------------------
@dataclass
class Job:
    cond: str = ""              # "", "first", "not_first", "v" (lanes with v_t = 1 only)


@dataclass
class Load(Job):
    """Record field (port B) -> lane-memory slot. field: name in the command's record map."""
    field_: str = ""
    dst: str = ""


@dataclass
class Store(Job):
    """Lane-memory slot -> record field (port B)."""
    src: object = ""
    field_: str = ""


@dataclass
class Zero(Job):
    """Write the zero state (mantissas 0, exponent ZERO_EXP) to a slot (report G8)."""
    dst: str = ""
    n: int = 128


@dataclass
class MatVec(Job):
    """MAC job: tensor, mode 1 (W x, bias blocks first) or 2 (W^T x); 40-bit result to a staging slot."""
    tensor: str = ""
    mode: int = 1
    src: object = ""
    dst: str = ""


@dataclass
class VPass(Job):
    """One vector-unit pass (H5.6): op over up to two sources into dst.
    Ops: MAX (record the source's top bit; acc=True adds to the running maximum, for joined vectors),
    ROUND (bits, sto; to the exponent set by the last MAX), RELU, ADD / SUB (sum rule, H5.2), MUL (exact),
    ONE_MINUS (2**15 - x, Q15), TO_Q12, SIGMOID / TANH (PWL; dst2 gets the slope), CONST (a constant vector)."""
    op: str = ""
    a: object = None
    b: object = None
    dst: object = None
    bits: int = 0
    sto: bool = False
    acc: bool = False
    dst2: object = None
    reg: str = ""               # SCALE: register name
    k: int = 0                  # MUL by a constant mantissa / CONST value / NEG output length
    ke: int = 0                 # its exponent


@dataclass
class EgMax(Job):
    """E_g tracking (H6.5): E_g[tensor] = max(E_g, e_delta + e_input) over the enabled lanes; input None = 1."""
    tensor: str = ""
    d: str = ""
    x: object = None


@dataclass
class Loop:
    var: str
    n: int
    body: list = field(default_factory=list)
    rev: bool = False           # count down (n-1 .. 0), as the backward pass


# ------------------------------------------------------------------------------------------------
# interpreter
# ------------------------------------------------------------------------------------------------
class Core:
    """The core's state while a command runs. Slots: name -> [m (8, n), e (8, 1)]."""

    def __init__(self, img: Tensor, P: g.Params, rng: g.Rng | None = None, lanes_on: Tensor | None = None):
        self.img, self.P, self.rng = img, P, rng
        self.slot: dict[str, list] = {}
        self.top = torch.zeros(8, 1, dtype=torch.int64)           # MAX register: top bit position e + bitlen
        self.lanes_on = torch.ones(8, dtype=torch.bool) if lanes_on is None else lanes_on
        self.flags: dict[str, Tensor] = {}                        # per-lane condition flags (first, v)
        self.fields: dict = {}                                    # record map of the command
        self.eg: dict[str, int] = {}                              # E_g registers (TRAIN_A)
        self.regs: dict[str, tuple[int, int]] = {}                # SF16 registers (M, E)

    # -- vector references
    def get(self, ref) -> tuple[Tensor, Tensor]:
        name, lo, hi = (ref, None, None) if isinstance(ref, str) else ref
        m, e = self.slot[name]
        return (m if lo is None else m[:, lo:hi]), e

    def put(self, ref, m: Tensor, e: Tensor, en: Tensor):
        """Write m, e into a slot (or part of it) for the enabled lanes; masked lanes keep their old values.
        e is one exponent per lane (8, 1) or, in TRAIN_B, one per element."""
        name, lo, hi = (ref, None, None) if isinstance(ref, str) else ref
        en2 = en[:, None]
        e = e.expand(8, e.shape[-1])
        if name not in self.slot:
            n = m.shape[1] if lo is None else hi
            self.slot[name] = [torch.zeros(8, n, dtype=torch.int64), torch.zeros(8, 1, dtype=torch.int64)]
        cur_m, cur_e = self.slot[name]
        if lo is None:
            if cur_m.shape != m.shape:
                cur_m = torch.zeros_like(m)
            self.slot[name][0] = torch.where(en2, m, cur_m)
        else:
            if cur_m.shape[1] < hi:
                cur_m = torch.nn.functional.pad(cur_m, (0, hi - cur_m.shape[1]))
                self.slot[name][0] = cur_m
            cur_m[:, lo:hi] = torch.where(en2, m, cur_m[:, lo:hi])
        if cur_e.shape[-1] != e.shape[-1]:
            cur_e = cur_e[:, :1].expand(8, e.shape[-1]) if e.shape[-1] > 1 else cur_e[:, :1]
        self.slot[name][1] = torch.where(en2, e, cur_e)

    def enabled(self, job: Job) -> Tensor:
        en = self.lanes_on.clone()
        if job.cond == "v":
            en &= self.flags["v"]
        elif job.cond == "first":
            en &= self.flags["first"]
        elif job.cond == "not_first":
            en &= ~self.flags["first"]
        return en

    # -- run
    def run(self, jobs: list, env: dict | None = None):
        env = {} if env is None else env
        for j in jobs:
            if isinstance(j, Loop):
                for i in (range(j.n - 1, -1, -1) if j.rev else range(j.n)):
                    self.run(j.body, {**env, j.var: i})
            else:
                self.step(j, env)

    def step(self, j: Job, env: dict):
        en = self.enabled(j)
        if isinstance(j, Load):
            m, e = self.fields[j.field_][0](self, env)
            self.put(j.dst, m, e, en)
        elif isinstance(j, Store):
            m, e = self.get(j.src)
            self.fields[j.field_][1](self, env, m, e, en)
        elif isinstance(j, Zero):
            self.put(j.dst, torch.zeros(8, j.n, dtype=torch.int64), torch.full((8, 1), g.ZERO_EXP), en)
        elif isinstance(j, MatVec):
            xm, xe = self.get(j.src)
            P = self.P
            if j.mode == 1:
                b = "b" + j.tensor[1:]
                acc, gg = g.matvec(P.m[j.tensor], P.e[j.tensor], P.et[j.tensor], g._pad16(xm), xe, False,
                                   P.m[b], P.e[b].reshape(-1))
            else:
                acc, gg = g.matvec(P.m[j.tensor], P.e[j.tensor], P.et[j.tensor], g._pad16(xm), xe, True)
            self.put(j.dst, acc, gg, en)
        elif isinstance(j, VPass):
            self.vpass(j, en)
        elif isinstance(j, EgMax):
            ed = self.get(j.d)[1]
            ex = torch.zeros_like(ed) if j.x is None else self.get(j.x)[1]
            v = (ed + ex)[en]
            if v.numel():
                self.eg[j.tensor] = max(self.eg.get(j.tensor, -(1 << 30)), int(v.max()))
        else:
            raise ValueError(j)

    def vpass(self, j: VPass, en: Tensor):
        op = j.op
        if op == "MAX":
            m, e = self.get(j.a)
            t = e + g.bitlen(m.abs().amax(-1, keepdim=True))
            if j.acc:
                self.top, self.emin = torch.maximum(self.top, t), torch.minimum(self.emin, e)
            else:
                self.top, self.emin = t, e
        elif op == "ROUND":
            m, e = self.get(j.a)
            E = torch.maximum(self.emin, self.top - (j.bits - 1))
            k = E - e
            if j.sto:
                r = self.rng.take(m.shape[1], 8)
                right = (m + (r & ((torch.ones_like(k) << k.clamp(0, 32)) - 1))) >> k.clamp_min(0)
            else:
                right = g.rsr(m, k.clamp_min(0))
            out = torch.where(k >= 0, right, m << (-k).clamp(0, 40))
            self.put(j.dst, g.saturate(out, j.bits), E, en)
        elif op == "RELU":
            m, e = self.get(j.a)
            self.put(j.dst, m.clamp_min(0), e, en)
        elif op in ("ADD", "SUB"):
            m1, e1 = self.get(j.a)
            m2, e2 = self.get(j.b)
            self.put(j.dst, *g.sum2(m1, e1, -m2 if op == "SUB" else m2, e2), en)
        elif op == "MUL":
            m1, e1 = self.get(j.a)
            if j.b is None:
                self.put(j.dst, m1 * j.k, e1 + j.ke, en)
            else:
                m2, e2 = self.get(j.b)
                self.put(j.dst, m1 * m2, e1 + e2, en)
        elif op == "ONE_MINUS":
            m, e = self.get(j.a)                                  # Q15 operand
            self.put(j.dst, (1 << 15) - m, torch.full((8, 1), -15), en)
        elif op == "TO_Q12":
            m, e = self.get(j.a)
            self.put(j.dst, g.to_q12(m, e), torch.full((8, 1), -12), en)
        elif op in ("SIGMOID", "TANH"):
            m, _ = self.get(j.a)
            y, sl = (g.pwl_sigmoid if op == "SIGMOID" else g.pwl_tanh)(m)
            self.put(j.dst, y, torch.full((8, 1), -15 if op == "SIGMOID" else -14), en)
            if j.dst2 is not None:
                self.put(j.dst2, sl, torch.full((8, 1), -16 if op == "SIGMOID" else -14), en)
        elif op == "MASK":                                        # a * [b > 0]
            m, e = self.get(j.a)
            mb, _ = self.get(j.b)
            self.put(j.dst, m * (mb > 0), e, en)
        elif op == "NEG":                                         # -a, zero-padded to j.k values
            m, e = self.get(j.a)
            m = torch.nn.functional.pad(-m, (0, max(0, j.k - m.shape[1])))
            self.put(j.dst, m, e, en)
        elif op == "COPY":
            m, e = self.get(j.a)
            self.put(j.dst, m, e, en)
        elif op == "SCALE":                                       # by an SF16 register
            m, e = self.get(j.a)
            M, E = self.regs[j.reg]
            self.put(j.dst, m * M, e + E, en)
        elif op == "CONST":
            self.put(j.dst, torch.full((8, 1), j.k, dtype=torch.int64), torch.full((8, 1), j.ke), en)
        else:
            raise ValueError(op)


# ------------------------------------------------------------------------------------------------
# shared job blocks (lists of jobs, the order the golden functions use)
# ------------------------------------------------------------------------------------------------
def rnd(src, dst, bits, sto=False, cond=""):
    """MAX pass, then ROUND pass (H5.3)."""
    return [VPass(op="MAX", a=src, cond=cond), VPass(op="ROUND", a=src, dst=dst, bits=bits, sto=sto, cond=cond)]


def layer8(tensor, src, dst, relu, cond=""):
    """Linear layer with an 8-bit input: MATVEC, round to 8 bits, then ReLU (G6)."""
    out = [MatVec(tensor=tensor, src=src, dst="ACC", cond=cond)] + rnd("ACC", dst, 8, cond=cond)
    return out + ([VPass(op="RELU", a=dst, dst=dst, cond=cond)] if relu else [])


def evolve_jobs(c="x", a="a14", out="x", cond=""):
    """s' = evolve(c, a) (golden_v3.evolve); writes the new state to `out` (may equal c)."""
    H = 128
    return (rnd(a, "a8", 8, cond=cond)
            + layer8("W_a", "a8", "u", True, cond)
            + [MatVec(tensor="W_ih", src="u", dst="ACC", cond=cond)] + rnd("ACC", "gi", 16, cond=cond)
            + [MatVec(tensor="W_hh", src=c, dst="ACC", cond=cond)] + rnd("ACC", "gh", 16, cond=cond)
            + [VPass(op="ADD", a=("gi", 0, H), b=("gh", 0, H), dst="T1", cond=cond),
               VPass(op="TO_Q12", a="T1", dst="a_r", cond=cond),
               VPass(op="ADD", a=("gi", H, 2 * H), b=("gh", H, 2 * H), dst="T1", cond=cond),
               VPass(op="TO_Q12", a="T1", dst="a_z", cond=cond),
               VPass(op="SIGMOID", a="a_r", dst="r", cond=cond),
               VPass(op="SIGMOID", a="a_z", dst="z", cond=cond),
               VPass(op="MUL", a="r", b=("gh", 2 * H, 3 * H), dst="T1", cond=cond),
               VPass(op="ADD", a=("gi", 2 * H, 3 * H), b="T1", dst="T2", cond=cond),
               VPass(op="TO_Q12", a="T2", dst="a_n", cond=cond),
               VPass(op="TANH", a="a_n", dst="n", cond=cond),
               VPass(op="ONE_MINUS", a="z", dst="omz", cond=cond),
               VPass(op="MUL", a="omz", b="n", dst="T1", cond=cond),
               VPass(op="MUL", a="z", b=c, dst="T2", cond=cond),
               VPass(op="ADD", a="T1", b="T2", dst="T3", cond=cond)]
            + rnd("T3", out, 16, cond=cond))


def heads_jobs(x="x", cond=""):
    return (rnd(x, "s8", 8, cond=cond)
            + layer8("W_d1", "s8", "m", True, cond) + layer8("W_d2", "m", "o_hat", False, cond)
            + layer8("W_r1", "s8", "j", True, cond) + layer8("W_r2", "j", "r_hat", False, cond))


def assimilate_jobs(x="x", obs="obs", cond="v", s8_done=False):
    """c = assimilate(x, obs), written over x (lanes not enabled keep c = x). s8_done: s8a already formed."""
    return ((rnd(x, "s8a", 8, cond=cond) if not s8_done else [])
            + layer8("W_d1", "s8a", "h", True, cond) + layer8("W_d2", "h", "p", False, cond)
            + [VPass(op="SUB", a=obs, b=("p", 0, 15), dst="err", cond=cond),
               VPass(op="CONST", dst="one", k=1, ke=0, cond=cond),
               # q = [x, obs, err, 1] rounded once (G7): joined MAX, then one ROUND per part
               VPass(op="MAX", a=x, cond=cond), VPass(op="MAX", a=obs, acc=True, cond=cond),
               VPass(op="MAX", a="err", acc=True, cond=cond), VPass(op="MAX", a="one", acc=True, cond=cond),
               VPass(op="ROUND", a=x, dst=("q", 0, 128), bits=8, cond=cond),
               VPass(op="ROUND", a=obs, dst=("q", 128, 143), bits=8, cond=cond),
               VPass(op="ROUND", a="err", dst=("q", 143, 158), bits=8, cond=cond),
               VPass(op="ROUND", a="one", dst=("q", 158, 159), bits=8, cond=cond)]
            + layer8("W_u1", "q", "k1", True, cond) + layer8("W_u2", "k1", "k2", True, cond)
            + [MatVec(tensor="W_u3", src="k2", dst="ACC", cond=cond),
               VPass(op="ADD", a=x, b="ACC", dst="T1", cond=cond)]
            + rnd("T1", x, 16, cond=cond))


# ------------------------------------------------------------------------------------------------
# INFER (spec 4.2): lane 0 only
# ------------------------------------------------------------------------------------------------
INFER = ([Load(field_="hdr", dst="hdr"), Load(field_="a", dst="a14"), Load(field_="obs", dst="obs"),
          Load(field_="c", dst="x"),
          Zero(dst="x", cond="first")]
         + evolve_jobs(cond="not_first") + heads_jobs(cond="not_first")
         + [Store(src="o_hat", field_="o_hat", cond="not_first"), Store(src="r_hat", field_="r_hat", cond="not_first")]
         + assimilate_jobs(cond="v")
         + [Store(src="x", field_="c")])


def _infer_fields(base: int):
    """Record map of INFER_IO (spec 7.3) for the interpreter: field -> (load, store)."""
    def ld_hdr(core, env):
        h = g.unpack16(core.img[base:base + 1])
        flags = int(h[0])
        core.flags["v"] = torch.tensor([bool(flags & 1)] + [False] * 7)
        core.flags["first"] = torch.tensor([bool(flags & 2)] + [False] * 7)
        core.e_obs = int(h[1])
        return torch.zeros(8, 4, dtype=torch.int64), torch.zeros(8, 1, dtype=torch.int64)

    def ld(o, n, e_fn):
        def f(core, env):
            m = torch.zeros(8, n, dtype=torch.int64)
            m[0] = g.unpack16(core.img[base + o:base + o + (n + 3) // 4])[:n]
            return m, torch.full((8, 1), e_fn(core))
        return f

    def st_o(core, env, m, e, en):
        if en[0]:
            core.o_e = int(e[0])
            core.img[base + 41:base + 45] = g.pack16(torch.cat([m[0, :15], m.new_zeros(1)]))

    def st_r(core, env, m, e, en):
        if en[0]:
            core.img[base + 40:base + 41] = g.pack16(torch.tensor([[core.o_e, int(m[0, 0]), int(e[0]), 0]]))[0]

    def st_c(core, env, m, e, en):
        core.img[base + 7:base + 8] = g.pack16(torch.tensor([[int(e[0]), 0, 0, 0]]))[0]
        core.img[base + 8:base + 40] = g.pack16(m[0])

    return {"hdr": (ld_hdr, None), "a": (ld(1, 6, lambda c: -14), None),
            "obs": (ld(3, 15, lambda c: c.e_obs), None),
            "c": (ld(8, 128, lambda c: int(g.unpack16(c.img[base + 7:base + 8])[0])), st_c),
            "o_hat": (None, st_o), "r_hat": (None, st_r)}


def _cls(base, mixin):
    """The core class, optionally with a mixin in front (tracing, the lane-memory model of v3_steps)."""
    return base if mixin is None else type(mixin.__name__ + base.__name__, (mixin, base), {})


def run_infer(img: Tensor, base: int, P: g.Params, mixin=None) -> Core:
    core = _cls(Core, mixin)(img, P, lanes_on=torch.tensor([True] + [False] * 7))
    core.fields = _infer_fields(base)
    core.run(INFER)
    return core


# ------------------------------------------------------------------------------------------------
# REFRESH (spec 4.4): 8 lanes x 4 steps
# ------------------------------------------------------------------------------------------------
REFRESH = ([Load(field_="x0", dst="x")]
           + [Loop("i", 4, [Load(field_="obs", dst="obs"), Load(field_="a", dst="a14")]
                   + assimilate_jobs(cond="")
                   + [Store(src="x", field_="out")]
                   + evolve_jobs())]
           + [Store(src="x", field_="x0")])


def _refresh_fields(bi: int, bx: int, bo: int):
    def ld_x0(core, env):
        xs = [g._read_state(core.img, bx + 33 * l) for l in range(8)]
        return torch.stack([v[0] for v in xs]), torch.stack([v[1] for v in xs])

    def ld_obs(core, env):
        recs = [bi + 7 * (4 * l + env["i"]) for l in range(8)]
        return (torch.stack([g.unpack16(core.img[o + 1:o + 5])[:15] for o in recs]),
                torch.stack([g.unpack16(core.img[o:o + 1])[:1] for o in recs]))

    def ld_a(core, env):
        recs = [bi + 7 * (4 * l + env["i"]) for l in range(8)]
        return torch.stack([g.unpack16(core.img[o + 5:o + 7])[:6] for o in recs]), torch.full((8, 1), -14)

    def st_out(core, env, m, e, en):
        for l in range(8):
            g._write_state(core.img, bo + 33 * (4 * l + env["i"]), m[l], int(e[l]))

    def st_x0(core, env, m, e, en):
        for l in range(8):
            g._write_state(core.img, bx + 33 * l, m[l], int(e[l]))

    return {"x0": (ld_x0, st_x0), "obs": (ld_obs, None), "a": (ld_a, None), "out": (None, st_out)}


def run_refresh(img: Tensor, bi: int, bx: int, bo: int, P: g.Params, mixin=None) -> Core:
    core = _cls(Core, mixin)(img, P)
    core.fields = _refresh_fields(bi, bx, bo)
    core.run(REFRESH)
    return core


# ------------------------------------------------------------------------------------------------
# TRAIN_A (spec 4.3.2-4.3.4): forward over t, then backward over t = 23 .. 0
# ------------------------------------------------------------------------------------------------
H = 128
ACT_FIELDS = {      # SCR_ACT record: field -> (word offset, values, header exponent index or None)
    "s8": (3, 128, 0), "h": (35, 128, 1), "q": (67, 160, 2), "k1": (107, 128, 3), "k2": (139, 128, 4),
    "c": (171, 128, 5), "u": (203, 128, 6), "a_r": (235, 128, None), "a_z": (267, 128, None),
    "a_n": (299, 128, None), "eta": (331, 128, 7), "m": (363, 128, 8), "j": (395, 64, 9),
    "o_hat": (411, 16, ("w415", 0)), "r_hat": (415, 1, ("w415", 2))}
DLT_OFF = {}
_o = 3
for _i, (_k, _n) in enumerate(g.DLT_FIELDS):
    DLT_OFF[_k] = (_o, {"d_o": 15, "d_r": 1, "dp": 15}.get(_k, _n * 4), _i)
    _o += _n


def _set16(img: Tensor, o: int, k: int, v: int):
    """Write one 16-bit field k (0..3) of word o."""
    w = int(img[o]) & ((1 << 64) - 1)
    w = (w & ~(0xFFFF << (16 * k))) | ((v & 0xFFFF) << (16 * k))
    img[o] = w - (1 << 64) if w >= 1 << 63 else w


def _get16(img: Tensor, o: int, k: int) -> int:
    v = (int(img[o]) >> (16 * k)) & 0xFFFF
    return v - 0x10000 if v >= 0x8000 else v


def _train_a_fields(bases: dict):
    ba, bd, bt = bases["SACT"], bases["SDLT"], bases["TIN"]
    act = lambda b, t: ba + g.ACT_WIN * b + g.ACT_REC * t            # noqa: E731
    tin = lambda b, t: bt + 7 * (25 * b + t)                          # noqa: E731
    dlt = lambda b, t: bd + g.DLT_REC * (24 * b + t)                  # noqa: E731

    def act_ld(name, dt=0):
        off, n, ex = ACT_FIELDS[name]

        def f(core, env):
            t = env["t"] + dt
            m = torch.zeros(8, n, dtype=torch.int64)
            e = torch.zeros(8, 1, dtype=torch.int64)
            for b in range(8):
                o = act(b, t)
                if name == "s8" and t == 24:
                    m[b] = g.unpack16(core.img[o + 1:o + 33]); e[b] = _get16(core.img, o, 0)
                    continue
                m[b] = g.unpack16(core.img[o + off:o + off + (n + 3) // 4])[:n]
                if name == "r_hat":
                    m[b, 0] = _get16(core.img, o + 415, 1); e[b] = _get16(core.img, o + 415, 2)
                elif isinstance(ex, tuple):
                    e[b] = _get16(core.img, o + 415, ex[1])
                elif ex is not None:
                    e[b] = _get16(core.img, o + ex // 4, ex % 4)
                else:
                    e[b] = -12
            return m, e
        return f

    def act_st(name, tail=False):
        off, n, ex = ACT_FIELDS[name]

        def f(core, env, m, e, en):
            for b in range(8):
                if not en[b]:
                    continue
                o = act(b, 24) if tail else act(b, env["t"])
                if tail:
                    _set16(core.img, o, 0, int(e[b])); core.img[o + 1:o + 33] = g.pack16(m[b]); continue
                if name == "r_hat":
                    _set16(core.img, o + 415, 1, int(m[b, 0])); _set16(core.img, o + 415, 2, int(e[b])); continue
                mm = torch.nn.functional.pad(m[b], (0, 4 * ((n + 3) // 4) - m.shape[1]))
                core.img[o + off:o + off + (n + 3) // 4] = g.pack16(mm)
                if isinstance(ex, tuple):
                    _set16(core.img, o + 415, ex[1], int(e[b]))
                elif ex is not None:
                    _set16(core.img, o + ex // 4, ex % 4, int(e[b]))
        return f

    def dlt_st(name):
        off, n, ex = DLT_OFF[name]
        words = dict(g.DLT_FIELDS)[name]

        def f(core, env, m, e, en):
            for b in range(8):
                if not en[b]:
                    continue
                o = dlt(b, env["t"])
                mm = torch.nn.functional.pad(m[b, :n], (0, 4 * words - min(n, m.shape[1])))
                core.img[o + off:o + off + words] = g.pack16(mm)
                _set16(core.img, o + ex // 4, ex % 4, int(e[b]))
        return f

    def tin_ld(what, dt=0):
        def f(core, env):
            t = env["t"] + dt
            if what == "obs":
                m = torch.stack([g.unpack16(core.img[tin(b, t) + 1:tin(b, t) + 5])[:15] for b in range(8)])
                e = torch.tensor([[_get16(core.img, tin(b, t), 0)] for b in range(8)])
                return m, e
            if what == "a":
                return (torch.stack([g.unpack16(core.img[tin(b, t) + 5:tin(b, t) + 7])[:6] for b in range(8)]),
                        torch.full((8, 1), -14))
            vw = [_get16(core.img, tin(b, t), 1) & 0xFFFF for b in range(8)]
            core.flags["v"] = torch.tensor([bool(x >> 15) for x in vw])
            if what == "w":
                return torch.tensor([[x & 0xFF] for x in vw]), torch.full((8, 1), -4)
            if what == "r":
                return torch.tensor([[_get16(core.img, tin(b, t), 2)] for b in range(8)]), torch.full((8, 1), -14)
            return torch.zeros(8, 1, dtype=torch.int64), torch.zeros(8, 1, dtype=torch.int64)   # "v": flags only
        return f

    def eg_st(core, env, m, e, en):
        v = torch.tensor([core.eg.get(n, 0) for n, _ in g.TENSORS])
        g._vec(core.img, bd + g.DLT_REC * 192, v, 8)

    F = {"obs": (tin_ld("obs"), None), "obs1": (tin_ld("obs", 1), None), "a": (tin_ld("a"), None),
         "v": (tin_ld("v"), None), "w": (tin_ld("w"), None), "r": (tin_ld("r"), None),
         "s8_tail": (None, act_st("s8", tail=True)), "s8_next": (act_ld("s8", 1), None), "Eg": (None, eg_st)}
    for k in ACT_FIELDS:
        F["act_" + k] = (act_ld(k), act_st(k))
    for k, _ in g.DLT_FIELDS:
        F["dlt_" + k] = (None, dlt_st(k))
    return F


def _st(src, name, cond=""):
    return Store(src=src, field_=name, cond=cond)


def _names(ref) -> set:
    return set() if ref is None else {ref if isinstance(ref, str) else ref[0]}


def _rw(j) -> tuple[set, set]:
    """Static reads and writes of a job (slot names)."""
    if isinstance(j, Load):
        return set(), _names(j.dst)
    if isinstance(j, Store):
        return _names(j.src), set()
    if isinstance(j, Zero):
        return set(), _names(j.dst)
    if isinstance(j, MatVec):
        return _names(j.src), _names(j.dst)
    if isinstance(j, EgMax):
        return _names(j.d) | _names(j.x), set()
    if isinstance(j, VPass):
        return _names(j.a) | _names(j.b), _names(j.dst) | _names(j.dst2)
    return set(), set()


def schedule(body: list) -> list:
    """Move every record Load to just before the first job that reads it, and every Store and E_g update to just
    after the job that last wrote what it reads (H4: keeps the live set in the lane memory small). Loads of the
    v_t word stay first (they set the lane mask). Pure reordering: no value and no random draw changes."""
    fixed = [j for j in body if not ((isinstance(j, Load) and j.field_ != "v") or isinstance(j, (Store, EgMax)))]
    out = list(fixed)
    for j in body:                                            # loads, in their original order
        if isinstance(j, Load) and j.field_ != "v":
            d = _names(j.dst)
            k = next((i for i, x in enumerate(out) if _rw(x)[0] & d and x is not j), len(out))
            out.insert(k, j)
    pos_in_body = {id(x): i for i, x in enumerate(body)}
    for j in body:                                            # stores and E_g, in their original order
        if isinstance(j, (Store, EgMax)):
            r = _rw(j)[0]
            orig = pos_in_body[id(j)]
            last = -1
            for i, x in enumerate(out):
                if pos_in_body.get(id(x), -1) < orig and _rw(x)[1] & r:
                    last = i
            while last + 1 < len(out) and isinstance(out[last + 1], VPass) and out[last + 1].op == "RELU" \
                    and _rw(out[last + 1])[1] & r:
                last += 1
            out.insert(last + 1, j)
    return out


TRAIN_A_FWD = ([Zero(dst="x")]
               + [Loop("t", 24, schedule([Load(field_="v", dst="_"), Load(field_="obs", dst="obs"), Load(field_="a", dst="a14")]
                       + rnd("x", "s8a", 8)
                       + [_st("s8a", "act_s8")]
                       + assimilate_jobs(cond="v", s8_done=True)
                       + [_st("h", "act_h", "v"), _st("q", "act_q", "v"), _st("k1", "act_k1", "v"),
                          _st("k2", "act_k2", "v"), _st("x", "act_c")]
                       + evolve_jobs()
                       + [_st("u", "act_u"), _st("a_r", "act_a_r"), _st("a_z", "act_a_z"), _st("a_n", "act_a_n"),
                          _st(("gh", 2 * H, 3 * H), "act_eta")]
                       + heads_jobs()
                       + [_st("m", "act_m"), _st("j", "act_j"), _st("o_hat", "act_o_hat"),
                          _st("r_hat", "act_r_hat")]))]
               + rnd("x", "s8a", 8) + [_st("s8a", "s8_tail")])


def _sto(src, dst, cond=""):
    return rnd(src, dst, 16, sto=True, cond=cond)


def _n16(src, dst):
    return rnd(src, dst, 16)


def _join_sto(parts, dst):
    out = [VPass(op="MAX", a=parts[0])] + [VPass(op="MAX", a=p, acc=True) for p in parts[1:]]
    o = 0
    for p in parts:
        out.append(VPass(op="ROUND", a=p, dst=(dst, o, o + H), bits=16, sto=True))
        o += H
    return out


BWD_STEP = ([Load(field_="v", dst="_"), Load(field_="act_o_hat", dst="o_hat"), Load(field_="act_r_hat", dst="r_hat"),
             Load(field_="obs1", dst="obs1"), Load(field_="w", dst="w"), Load(field_="r", dst="rt"),
             Load(field_="act_m", dst="m"), Load(field_="act_j", dst="j"), Load(field_="act_a_r", dst="a_r"),
             Load(field_="act_a_z", dst="a_z"), Load(field_="act_a_n", dst="a_n"), Load(field_="act_c", dst="c"),
             Load(field_="act_eta", dst="eta"), Load(field_="act_u", dst="u"), Load(field_="act_k2", dst="k2"),
             Load(field_="act_k1", dst="k1"), Load(field_="act_h", dst="h"), Load(field_="act_s8", dst="s8t"),
             Load(field_="s8_next", dst="s8n"), Load(field_="act_q", dst="q"), Load(field_="a", dst="a14")]
            + rnd("a14", "a8", 8)
            # output errors (spec 9.3)
            + [VPass(op="SCALE", a="w", dst="T1", reg="K_OBS")] + _n16("T1", "kw")
            + [VPass(op="SUB", a=("o_hat", 0, 15), b="obs1", dst="T1")] + _n16("T1", "dd")
            + [VPass(op="MUL", a="dd", b="kw", dst="T1")] + _sto("T1", "d_o")
            + [VPass(op="SUB", a=("r_hat", 0, 1), b="rt", dst="T1")] + _n16("T1", "dr")
            + [VPass(op="SCALE", a="dr", dst="T1", reg="K_REW")] + _sto("T1", "d_r")
            # 1. heads
            + [MatVec(tensor="W_d2", mode=2, src="d_o", dst="ACC"), VPass(op="MASK", a=("ACC", 0, H), b="m", dst="T1")]
            + _sto("T1", "dm")
            + [MatVec(tensor="W_r2", mode=2, src="d_r", dst="ACC"), VPass(op="MASK", a=("ACC", 0, 64), b="j", dst="T1")]
            + _sto("T1", "dj")
            + [MatVec(tensor="W_d1", mode=2, src="dm", dst="ACC"), MatVec(tensor="W_r1", mode=2, src="dj", dst="ACC2"),
               VPass(op="ADD", a="ACC", b="ACC2", dst="T1"), VPass(op="ADD", a="dsc", b="T1", dst="T2")]
            + _sto("T2", "ds")
            # 2. GRU
            + [VPass(op="SIGMOID", a="a_z", dst="z", dst2="slz"), VPass(op="SIGMOID", a="a_r", dst="r", dst2="slr"),
               VPass(op="TANH", a="a_n", dst="n", dst2="sln"),
               VPass(op="ONE_MINUS", a="z", dst="omz"), VPass(op="MUL", a="ds", b="omz", dst="T1")] + _n16("T1", "dn")
            + [VPass(op="MUL", a="dn", b="sln", dst="T1")] + _n16("T1", "g_n")
            + [VPass(op="SUB", a="c", b="n", dst="T1")] + _n16("T1", "cn")
            + [VPass(op="MUL", a="ds", b="cn", dst="T1")] + _n16("T1", "dz")
            + [VPass(op="MUL", a="dz", b="slz", dst="T1")] + _n16("T1", "g_z")
            + [VPass(op="MUL", a="g_n", b="eta", dst="T1")] + _n16("T1", "gne")
            + [VPass(op="MUL", a="gne", b="slr", dst="T1")] + _n16("T1", "g_r")
            + [VPass(op="MUL", a="g_n", b="r", dst="T1")] + _n16("T1", "gnr")
            + _join_sto(["g_r", "g_z", "g_n"], "dgi") + _join_sto(["g_r", "g_z", "gnr"], "dgh")
            + [MatVec(tensor="W_ih", mode=2, src="dgi", dst="ACC"), VPass(op="MASK", a="ACC", b="u", dst="T1")]
            + _sto("T1", "du")
            + [VPass(op="MUL", a="ds", b="z", dst="T1"), MatVec(tensor="W_hh", mode=2, src="dgh", dst="ACC"),
               VPass(op="ADD", a="T1", b="ACC", dst="T2")] + _sto("T2", "dc")
            + [VPass(op="COPY", a="dc", dst="dsc")]
            # 3. assimilate (all lanes run and draw; v_t lanes keep the result)
            + [MatVec(tensor="W_u3", mode=2, src="dc", dst="ACC"), VPass(op="MASK", a="ACC", b="k2", dst="T1")]
            + _sto("T1", "dk2")
            + [MatVec(tensor="W_u2", mode=2, src="dk2", dst="ACC"), VPass(op="MASK", a="ACC", b="k1", dst="T1")]
            + _sto("T1", "dk1")
            + [MatVec(tensor="W_u1", mode=2, src="dk1", dst="ACCQ"), VPass(op="NEG", a=("ACCQ", 143, 158), dst="T1", k=16),
               VPass(op="ADD", a="dc", b=("ACCQ", 0, H), dst="dsp")]          # first part of dsc, early (H4 room)
            + _sto("T1", "dp")
            + [MatVec(tensor="W_d2", mode=2, src="dp", dst="ACC"), VPass(op="MASK", a="ACC", b="h", dst="T1")]
            + _sto("T1", "dh")
            + [MatVec(tensor="W_d1", mode=2, src="dh", dst="ACC"),
               VPass(op="ADD", a="dsp", b="ACC", dst="dsc", cond="v")]
            # records and E_g
            + [_st(("d_o", 0, 15), "dlt_d_o"), _st("d_r", "dlt_d_r"), _st("dm", "dlt_dm"), _st("dj", "dlt_dj"),
               _st("dgi", "dlt_dgi"), _st("dgh", "dlt_dgh"), _st("du", "dlt_du"), _st("dc", "dlt_dc"),
               _st("dk2", "dlt_dk2", "v"), _st("dk1", "dlt_dk1", "v"), _st(("dp", 0, 15), "dlt_dp", "v"),
               _st("dh", "dlt_dh", "v")]
            + [EgMax(tensor=t, d=d, x=x, cond=c) for t, d, x, c in (
                ("W_d2", "d_o", "m", ""), ("W_d2", "dp", "h", "v"), ("W_d1", "dm", "s8n", ""), ("W_d1", "dh", "s8t", "v"),
                ("W_r2", "d_r", "j", ""), ("W_r1", "dj", "s8n", ""), ("W_ih", "dgi", "u", ""), ("W_hh", "dgh", "c", ""),
                ("W_a", "du", "a8", ""), ("W_u3", "dc", "k2", "v"), ("W_u2", "dk2", "k1", "v"), ("W_u1", "dk1", "q", "v"),
                ("b_d2", "d_o", None, ""), ("b_d2", "dp", None, "v"), ("b_d1", "dm", None, ""), ("b_d1", "dh", None, "v"),
                ("b_r2", "d_r", None, ""), ("b_r1", "dj", None, ""), ("b_ih", "dgi", None, ""), ("b_hh", "dgh", None, ""),
                ("b_a", "du", None, ""), ("b_u3", "dc", None, "v"), ("b_u2", "dk2", None, "v"), ("b_u1", "dk1", None, "v"))])


TRAIN_A = TRAIN_A_FWD + [Zero(dst="dsc", n=H), Loop("t", 24, schedule(BWD_STEP), rev=True), Store(src="dsc", field_="Eg")]


def run_train_a(img: Tensor, bases: dict, regs: dict, rng: g.Rng, mixin=None) -> Core:
    P = g.read_w(img, bases["W"])
    core = _cls(Core, mixin)(img, P, rng)
    core.regs = regs
    core.fields = _train_a_fields(bases)
    core.run(TRAIN_A)
    return core


# ------------------------------------------------------------------------------------------------
# TRAIN_B (spec 4.3.5, 4.3.6, 9.3): pass 1 (gradient norm), the clip factor, pass 2 (AdamW), unit by unit.
# A unit's n elements are spread over the lanes: element i = 8k + l sits in lane l, position k (H7.1).
# ------------------------------------------------------------------------------------------------
@dataclass
class GradUnit(Job):
    """TRAIN_B tile walk (coarse, H9.2): the unit's Delta-W from the records, rounded to 16 bits (spec 9.3)."""
    dst: str = "dW"


@dataclass
class NormAcc(Job):
    """Sum of squares of a unit (vector-unit multipliers + adder tree, H6.1), kept per unit (H6.2)."""
    src: str = "dW"


@dataclass
class Clip(Job):
    """Scalar-unit job (H6.2, H6.3): exact norm, GNORM and the clip factor c into register C."""


@dataclass
class UnitIO(Job):
    """Load (store=False) or store one unit's W and OPT state: slots W, m, code; registers we, me, Tu."""
    store: bool = False


def _lanes(v: Tensor) -> Tensor:
    """(n,) unit elements -> (8, n/8): element 8k + l at [l, k]."""
    return v.reshape(-1, 8).t()


def _unlanes(v: Tensor) -> Tensor:
    return v.t().reshape(-1)


class CoreB(Core):
    """The core for TRAIN_B: adds unit-wide reductions and per-element exponents."""

    def __init__(self, img, bases, P, rng):
        super().__init__(img, P, rng)
        self.bases = bases
        self.grads = None
        self.sums, self.sexp = [], []
        self.et = {}

    def unit(self, env):
        ti, i, j = g.LAYOUT.units[env["u"]]
        return g.TENSORS[ti][0], i, j

    def step(self, j, env):
        if isinstance(j, GradUnit):
            if self.grads is None:
                recs, deltas, eg = g.read_records(self.img, self.bases)
                self.grads = {n: g.weight_grad(recs, deltas, n, eg[n])[:2] for n, _ in g.TENSORS}
            name, ui, uj = self.unit(env)
            gm, ge = self.grads[name]
            self.put(j.dst, _lanes(g._unit_view(gm, ui, uj)), torch.full((8, 1), int(ge[ui, uj])), self.lanes_on)
        elif isinstance(j, NormAcc):
            m, e = self.get(j.src)
            self.sums.append(int((m * m).sum()))
            self.sexp.append(2 * int(e[0, 0]))
        elif isinstance(j, Clip):
            gn, c, _ = g.clip_from_sums(torch.tensor(self.sums), torch.tensor(self.sexp), self.regs["CLIP"])
            self.regs["C"], self.gnorm = c, gn
        elif isinstance(j, UnitIO):
            self.unit_io(j, env)
        else:
            super().step(j, env)

    def unit_io(self, j, env):
        L, img, u = g.LAYOUT, self.img, env["u"]
        name, ui, uj = self.unit(env)
        bw, bo = self.bases["W"], self.bases["OPT"]
        tile = L.is_tile[u]
        n = 256 if tile else 16
        ow, om, oc = bw + L.w_off[u], bo + L.o_m_off[u], bo + L.o_v_off[u]
        full = lambda v: torch.full((8, 1), int(v))                  # noqa: E731
        if not j.store:
            self.put("W", _lanes(g.unpack16(img[ow:ow + n // 4])), full(_get16(img, bw + L.w_exp_off + u // 4, u % 4)),
                     self.lanes_on)
            self.put("m", _lanes(g.unpack8(img[om:om + n // 8], True)),
                     full(_get16(img, bo + L.o_mexp_off + u // 4, u % 4)), self.lanes_on)
            self.put("code", _lanes(g.unpack8(img[oc:oc + n // 8], False)), full(0), self.lanes_on)
            self.Tu = _get16(img, bo + L.o_top_off + u // 4, u % 4)
            return
        wm, we = self.get("Wn")
        mm, me = self.get("mn")
        cm, _ = self.get("coden")
        img[ow:ow + n // 4] = g.pack16(_unlanes(wm))
        g.set16(img, bw + L.w_exp_off + u // 4, u % 4, int(we[0, 0]))
        img[om:om + n // 8] = g.pack8(_unlanes(mm))
        g.set16(img, bo + L.o_mexp_off + u // 4, u % 4, int(me[0, 0]))
        img[oc:oc + n // 8] = g.pack8(_unlanes(cm))
        g.set16(img, bo + L.o_top_off + u // 4, u % 4, self.Tn)
        self.et[name] = max(self.et.get(name, -(1 << 30)), int(we[0, 0]))

    def vpass(self, j, en):
        op = j.op
        if op == "MAXU":                       # unit-wide maximum of e + bitlen (per-element exponents allowed)
            m, e = self.get(j.a)
            e = e.expand_as(m)
            nz = m != 0
            top = torch.where(nz, e + g.bitlen(m.abs()), torch.full_like(e, -(1 << 20)))
            self.top = top.max().reshape(1, 1).expand(8, 1)
            self.emin = e.min().reshape(1, 1).expand(8, 1)
        elif op == "ADDF":                     # AdamW sum (G11); j.k / j.ke are the widths of a / b
            m1, e1 = self.get(j.a)
            m2, e2 = self.get(j.b)
            m2 = -m2 if j.sto else m2          # sto doubles as "subtract" for ADDF
            mm, ee = g.sum_fine(m1, e1.expand_as(m1), j.k, m2, e2.expand_as(m2), j.ke)
            self.put(j.dst, mm, ee, en)
        elif op == "MULK":                     # by a constant: mantissa j.k, exponent j.ke
            m, e = self.get(j.a)
            self.put(j.dst, m * j.k, e + j.ke, en)
        elif op == "RSR":                      # fixed right shift by j.k, round half up
            m, e = self.get(j.a)
            self.put(j.dst, g.rsr(m, torch.full_like(m, j.k)), e + j.k, en)
        elif op == "DEC":                      # log8 decode: code -> sqrt(v)^2 = P8[Ls & 7] * 2**((Ls >> 3) - 14)
            c, _ = self.get(j.a)
            Ls = self.Tu - c
            vd = torch.where(c == g.CODE_ZERO, torch.zeros_like(c), torch.tensor(g.P8)[Ls & 7])
            self.put(j.dst, vd, (Ls >> 3) - 14, en)
        elif op == "ENC":                      # log8 encode, stochastic with 5 random bits
            m, e = self.get(j.a)
            r5 = self.rng.take(m.shape[1], 8) >> 27
            k = g.bitlen(m.clamp_min(1)) - 1
            mc = m.clamp_min(1)
            f6 = torch.where(k >= 6, mc >> (k - 6).clamp_min(0), mc << (6 - k).clamp_min(0)) & 63
            Lv = (e.expand_as(m) + k) * 256 + torch.tensor(g.LG64)[f6]
            self.put(j.dst, (Lv + r5) >> 5, torch.zeros(8, 1, dtype=torch.int64), en)
            self.put("vnz", (m > 0).long(), torch.zeros(8, 1, dtype=torch.int64), en)
        elif op == "CODE":                     # unit top T and the codes
            L_, _ = self.get(j.a)
            nz = self.get("vnz")[0].bool()
            self.Tn = int(L_[nz].max()) if bool(nz.any()) else 0
            self.put(j.dst, torch.where(nz, (self.Tn - L_).clamp(0, 254), torch.full_like(L_, g.CODE_ZERO)),
                     torch.zeros(8, 1, dtype=torch.int64), en)
        elif op == "MULN16":                   # (m * N16[Ls & 15]) >> 8 with exponent e_m - 6 - (Ls >> 4)
            m, e = self.get(j.a)
            c, _ = self.get(j.b)
            Ls = self.Tn - c
            p = g.rsr(m * torch.tensor(g.N16)[Ls & 15], torch.full_like(m, 8))
            self.put(j.dst, p, e - 6 - (Ls >> 4), en)
        else:
            super().vpass(j, en)


def _vp(op, a=None, b=None, dst=None, **kw):
    return VPass(op=op, a=a, b=b, dst=dst, **kw)


ADAMW = ([_vp("SCALE", "dW", dst="T1", reg="C"), _vp("MAXU", "T1"), _vp("ROUND", "T1", dst="g", bits=16, sto=True),
          # m <- m - (1-b1) m + (1-b1) g  -> INT8
          _vp("MULK", "m", dst="T1", k=g.B1C, ke=-g.B1S), _vp("ADDF", "m", "T1", "T2", k=8, ke=21, sto=True),
          _vp("MULK", "g", dst="T3", k=g.B1C, ke=-g.B1S), _vp("ADDF", "T2", "T3", "T4", k=24, ke=29),
          _vp("MAXU", "T4"), _vp("ROUND", "T4", dst="mn", bits=8, sto=True),
          # v <- vd - (1-b2) vd + h^2, h = (g * 2072) >> 12
          _vp("DEC", "code", dst="vd"), _vp("MULK", "vd", dst="T1", k=g.B2C, ke=-g.B2S),
          _vp("ADDF", "vd", "T1", "T2", k=16, ke=31, sto=True),
          _vp("MULK", "g", dst="T3", k=g.SQ1B2, ke=-16), _vp("RSR", "T3", dst="hh", k=12),
          _vp("MUL", "hh", "hh", "T4"), _vp("ADDF", "T2", "T4", "v", k=39, ke=29),
          _vp("ENC", "v", dst="L"), _vp("CODE", "L", dst="coden"),
          # W <- W - ALPHA (m N16)' 2^-(Ls>>4) - LRWD W  -> INT16
          _vp("MULN16", "mn", "coden", "T1"), _vp("SCALE", "T1", dst="upd", reg="ALPHA"),
          _vp("ADDF", "W", "upd", "T2", k=16, ke=32, sto=True), _vp("SCALE", "W", dst="T3", reg="LRWD"),
          _vp("ADDF", "T2", "T3", "T4", k=40, ke=32, sto=True),
          _vp("MAXU", "T4"), _vp("ROUND", "T4", dst="Wn", bits=16, sto=True)])

N_UNITS = len(g.LAYOUT.units)
TRAIN_B = ([Loop("u", N_UNITS, [GradUnit(), NormAcc()]), Clip()]
           + [Loop("u", N_UNITS, [GradUnit(), UnitIO()] + ADAMW + [UnitIO(store=True)])])


def run_train_b(img: Tensor, bases: dict, regs: dict, rng: g.Rng, mixin=None) -> CoreB:
    P = g.read_w(img, bases["W"])
    core = _cls(CoreB, mixin)(img, bases, P, rng)
    core.regs = dict(regs)
    core.run(TRAIN_B)
    L = g.LAYOUT
    g._vec(img, bases["W"] + L.w_et_off, torch.tensor([core.et[n] for n, _ in g.TENSORS]), L.w_size - L.w_et_off)
    return core
