"""Minimal program builder for the WM-chip core (phase 3; the seed of the phase-4 microcode assembler).

Allocates tensors in the weight memory and gradient buffer, vectors in lane memory (word addresses + exponent
slots), and emits a test script for tb/core/tb_prog.v: memory loads, matrix (op 1) and elementwise (op 11)
operations, and checks against golden values. Field encodings follow mx_desc_t in wm_pkg.v / ew_desc_t.
"""
from __future__ import annotations

import torch

EW = 24
cdiv = lambda a, b: -(-a // b)  # noqa: E731
EW_OPS = {"COPY": 0, "ADD": 1, "MUL": 2, "MULOMZ": 3, "MULDIFF": 4, "MASK": 5, "CONCAT": 6, "GATES": 7,
          "GRUOUT": 8, "NORM": 9, "BCAST": 10, "ZNORM": 11, "MULDQ": 12, "RSUM": 13, "VTD": 14, "HEADS": 15}
RND = {None: 0, "near": 1, "stoch": 2}


def hx(v, bits):
    return f"{int(v) & ((1 << bits) - 1):x}"


def wlayout(Wm: torch.Tensor) -> dict[int, list[int]]:
    """Skewed column-tile-major layout of an R x C matrix: {relative addr: [bank 0..15 words]}."""
    R, C = Wm.shape
    words = {}
    for t in range(cdiv(C, 16)):
        for r in range(R):
            row = [0] * 16
            for cc in range(16):
                c = 16 * t + cc
                row[(r % 16 + cc) % 16] = int(Wm[r, c]) if c < C else 0
            words[t * R + r] = row
    return words


def mx_fields(nl, mode, t, x=None, out=None, d=None, out_bits=8, stoch=False, relu=False, bias=True, rng0=0, rng1=0,
              tindex=False, nbat=1, xs=0, ds=0):
    """mx_desc_t fields (value, width), declaration order = MSB first. tindex: exponent fields carry the tensor
    table indices (microcode; the core substitutes the current exponents)."""
    m = {"F": 0, "B": 1, "G": 2}[mode]
    inv = x if mode != "B" else d
    we, be = (t.ti, t.ti + 1) if tindex else (t.w_e, t.b_e)
    return [(m, 2), (t.M, 10), (t.K, 10), (nl, 4), (t.w_base, 14), (we, EW), (int(bias and mode == "F"), 1),
            (t.b_base, 14), (be, EW), (inv.addr, 10), (d.addr if d else 0, 10), (out.addr if out else 0, 10),
            (int(out_bits == 16), 1), (int(stoch), 1), (rng0, 32), (rng1, 32), (t.g_base, 15), (t.gb_base, 15),
            (int(relu), 1), (nbat - 1, 5), (xs, 10), (ds, 10)]


def ew_fields(nl, op, n, srcs, dsts, rnd=None, bits=16, neg=False, eoff=0, rng=0, packed=False):
    """ew_desc_t fields. srcs: Vec or (Vec, off, n_valid); dsts: Vec. packed=True gives the bit order of the packed
    struct (src[5] .. src[0], dst[5] .. dst[0]); otherwise index order (testbench op 11)."""
    S = []
    for s in srcs:
        v, off, nv = (s, 0, s.n) if isinstance(s, Vec) else s
        S.append((v.addr, off, nv))
    nsrc = len(S)
    S += [(0, 0, 0)] * (6 - nsrc)
    D = [v.addr for v in dsts] + [0] * (6 - len(dsts))
    if packed:
        S, D = S[::-1], D[::-1]
    f = [(EW_OPS[op], 4), (n, 10), (nl, 4), (RND[rnd], 2), (int(bits == 16), 1), (int(neg), 1), (eoff, 8), (nsrc, 3)]
    for a, off, nv in S:
        f += [(a, 10), (off, 11), (nv, 10)]
    for a in D:
        f += [(a, 10)]
    f.append((rng, 32))
    return f


def pack(fields) -> int:
    v = 0
    for val, w in fields:
        v = (v << w) | (int(val) & ((1 << w) - 1))
    return v


UOP = {"NOP": 0, "END": 1, "MX": 2, "EW": 3, "LOOP": 4, "ENDLOOP": 5, "RNGADV": 6, "SETIDX": 7, "SETEXP": 8, "PL": 9,
       "OPT": 10, "IDXADD": 11, "DMA": 12, "SETM": 13, "SYS": 14}
OPT_BITS = 95
DMA_BITS = 110
ENTRY_WORDS = 16 + 2 * 128          # opcode entries, then LOAD / READ target entries (ENTRY_WORDS in wm_pkg.v)
PL_OPS = {"INIT": 0, "ITER": 1, "SAMPLE": 2, "RET": 3, "VAL": 4, "REFIT": 5, "PICK": 6, "ZSTAT": 7, "ZISD": 8,
          "MSAVE": 9, "MLOAD": 10}
DK = {"VEC": 0, "EXP": 1, "Q32": 2, "TEN": 3, "REG": 4, "AHD": 5, "ADM": 6}
SYS_OPS = {"RNGINIT": 0, "OPTINIT": 1}
MX_PATCH = {"in": 1, "d": 2, "out": 3, "w": 4, "g": 5, "gb": 6}
MX_BITS, EW_BITS = 255, 311


class Microcode:
    """Programs for the sequencer: entry table at 0..ENTRY_WORDS-1 (opcodes, then LOAD / READ targets),
    instructions after it, then the descriptors."""

    def __init__(self, nl):
        self.nl = nl
        self.code: list = []          # ("I", word), ("D", op, desc index, patches) or ("L", operand, endloop index)
        self.descs: list[list[int]] = []
        self.entry: dict[int, int] = {}
        self._lstack: list[int] = []

    def begin(self, cmd_op: int):
        assert cmd_op not in self.entry
        self.entry[cmd_op] = ENTRY_WORDS + len(self.code)

    def begin_target(self, tid: int, read: bool):
        """LOAD (read = False) or READ program of target id tid."""
        self.begin(16 + 2 * tid + int(read))

    def _desc(self, value: int, nbits: int) -> int:
        """Descriptor index; identical descriptors are stored once."""
        nw = -(-nbits // 64)
        words = [(value >> (64 * i)) & ((1 << 64) - 1) for i in range(nw)]
        key = (nw, tuple(words))
        if not hasattr(self, "_dmap"):
            self._dmap = {}
        if key not in self._dmap:
            self.descs.append(words)
            self._dmap[key] = len(self.descs) - 1
        return self._dmap[key]

    @staticmethod
    def _patches(patches):
        """patches: list of (reg, field id, stride) -> 45-bit field [45:1]."""
        v = 0
        for i, (reg, fid, stride) in enumerate(patches[:3]):
            pf = (reg & 3) << 13 | (fid & 15) << 9 | (stride & 0x1FF)
            v |= pf << (31 - 15 * i)
        return v

    def mx(self, *a, patches=(), nl=None, **k):
        di = self._desc(pack(mx_fields(nl or self.nl, *a, tindex=True, **k)), MX_BITS)
        self.code.append(("D", UOP["MX"], di, list(patches)))

    def ew(self, *a, patches=(), nl=None, **k):
        di = self._desc(pack(ew_fields(nl or self.nl, *a, packed=True, **k)), EW_BITS)
        self.code.append(("D", UOP["EW"], di, list(patches)))

    def opt(self, op, t=None, bias=False, grp=0, src=None, g_range=(0, 0)):
        """Optimizer operation. op: CLIP / ALPHA (grp, g_range = (first block, count) of the group), ADAM (tensor t,
        weights or bias), VTGT (target t, source src)."""
        o = {"CLIP": 0, "ALPHA": 1, "ADAM": 2, "VTGT": 3, "CLR": 4}[op]
        rows = cols = wb = w2 = gb = ti = ti2 = 0
        if t is not None:
            rows, cols = (1, t.M) if bias else (t.M, t.K)
            wb, gb, ti = (t.b_base, t.gb_base, t.ti + 1) if bias else (t.w_base, t.g_base, t.ti)
        if src is not None:
            w2, ti2 = (src.b_base, src.ti + 1) if bias else (src.w_base, src.ti)
        if op in ("CLIP", "ALPHA", "CLR"):
            gb, gc = g_range
        else:
            gc = 0
        f = [(o, 3), (grp, 1), (int(bias), 1), (ti, 6), (ti2, 6), (rows, 10), (cols, 10), (wb, 14), (w2, 14), (gb, 15),
             (gc, 15)]
        di = self._desc(pack(f), OPT_BITS)
        self.code.append(("D", UOP["OPT"], di, []))

    def _ins(self, op, operand=0):
        self.code.append(("I", UOP[op] << 58 | operand))

    def end(self):
        self._ins("END")

    def loop(self, count, reg, from_arg=False, arg=0, flag=None, inv=False):
        """from_arg: count = command arg1 / 8 (PLAN batches). arg = +1 / -1: count = count +- arg1 (TRAIN).
        flag = k: count = bit k of command arg0 (inv: its complement); the body runs once or not at all.
        A zero count skips the body."""
        op = (count & 0xFFFF) << 42 | (reg & 3) << 40 | int(from_arg) << 39 | int(arg > 0) << 38 | int(arg < 0) << 37
        if flag is not None:
            op |= 1 << 36 | int(inv) << 35 | (flag & 7) << 32
        self._lstack.append(len(self.code))
        self.code.append(["L", UOP["LOOP"] << 58 | op, None])

    def idxadd(self, reg, val):
        self._ins("IDXADD", (reg & 3) << 56 | (val & 0xFFFF))

    def pl(self, op, vec=None, vec2=None):
        self._ins("PL", PL_OPS[op] << 54 | ((vec.addr if vec else 0) & 0x3FF) << 44 | ((vec2.addr if vec2 else 0) & 0x3FF) << 34)

    def endloop(self):
        self.code[self._lstack.pop()][2] = len(self.code)
        self._ins("ENDLOOP")

    def rngadv(self, n, stream=3):
        self._ins("RNGADV", (stream == 4) << 57 | (n & 0xFFFFFFFF))

    def setidx(self, reg, val, arg0=False):
        """arg0: index = val * command arg0."""
        self._ins("SETIDX", (reg & 3) << 56 | int(arg0) << 55 | (val & 0xFFFF))

    def setm(self, lanes_mask, addr, n, m):
        """Word at addr (lanes in the mask) = n copies of the 16-bit mantissa m, the rest 0."""
        self._ins("SETM", (lanes_mask & 0xFF) << 50 | (addr & 0x3FF) << 40 | (n & 31) << 32 | (m & 0xFFFF))

    def sys(self, op):
        self._ins("SYS", SYS_OPS[op] << 54)

    def dma(self, kind, dir_out=False, stage=False, soff=0, nl=1, nl_arg=False, nv=1, nv_arg=False, n=0, addr=0,
            vs=0, expm=0, pad=0, hoff=0, bias=False, ti=0, w_base=0, rows=0, cols=0):
        """dma_desc_t (wm_pkg), fields MSB first."""
        f = [(int(dir_out), 1), (int(stage), 1), (soff, 13), (DK[kind], 3), (nl, 4), (int(nl_arg), 1), (nv, 7),
             (int(nv_arg), 1), (n, 10), (addr, 10), (vs, 10), (expm, 2), (pad, 2), (hoff, 4), (int(bias), 1), (ti, 6),
             (w_base, 14), (rows, 10), (cols, 10)]
        assert sum(w for _, w in f) == DMA_BITS
        di = self._desc(pack(f), DMA_BITS)
        self.code.append(("D", UOP["DMA"], di, []))

    def setexp(self, lanes_mask, vec, e):
        self._ins("SETEXP", (lanes_mask & 0xFF) << 50 | (vec.addr & 0x3FF) << 40 | (e & 0xFFFFFF))

    def image(self) -> list[int]:
        assert not self._lstack, "unclosed loop"
        dbase = ENTRY_WORDS + len(self.code)
        daddr, a = [], dbase
        for d in self.descs:
            daddr.append(a)
            a += len(d)
        words = [0] * ENTRY_WORDS
        for op, ent in self.entry.items():
            words[op] = ent
        for c in self.code:
            if c[0] == "I":
                words.append(c[1])
            elif c[0] == "L":
                words.append(c[1] | (ENTRY_WORDS + c[2]))
            else:
                _, op, di, patches = c
                words.append(op << 58 | daddr[di] << 46 | self._patches(patches))
        for d in self.descs:
            words += d
        assert len(words) <= 4096
        return words


class Vec:
    def __init__(self, name, n, addr):
        self.name, self.n, self.addr = name, n, addr


class Tensor_:
    def __init__(self, name, M, K, w_base, w_e, b_base, b_e, g_base, gb_base, ti=0):
        self.name, self.M, self.K, self.ti = name, M, K, ti     # tensor table: ti = weights, ti + 1 = bias
        self.w_base, self.w_e, self.b_base, self.b_e = w_base, w_e, b_base, b_e
        self.g_base, self.gb_base = g_base, gb_base


class Program:
    def __init__(self, lanes: int):
        self.lines: list[str] = []
        self.nl = lanes
        self.l_next, self.w_next, self.g_next = 0, 0, 0
        self.vecs: dict[str, Vec] = {}
        self.tens: dict[str, Tensor_] = {}
        self.t_next, self.texp_ops = 0, False

    def add(self, op, *fields):
        self.lines.append(" ".join([str(op)] + [hx(v, b) for v, b in fields]))

    def comment(self, cid, a=0, b=0, c=0):
        self.add(10, (cid, 16), (a, 16), (b, 16), (c, 8))

    # ---------------------------------------------------------------- allocation and loads
    def vec(self, name, n) -> Vec:
        v = Vec(name, n, self.l_next)
        self.l_next += cdiv(n, 16)
        assert self.l_next <= 1024
        self.vecs[name] = v
        return v

    def load_vec(self, v: Vec, m: torch.Tensor, e: torch.Tensor, check=False):
        """m: (lanes, n) mantissas, e: (lanes, 1) exponents."""
        for b in range(m.shape[0]):
            pad = torch.zeros(cdiv(v.n, 16) * 16, dtype=torch.int64)
            pad[:v.n] = m[b, :v.n]
            for i, w in enumerate(pad.view(-1, 16).tolist()):
                self.add(7 if check else 3, (b, 8), (v.addr + i, 16), *[(x, 16) for x in w])
            self.add(8 if check else 4, (b, 8), (v.addr, 16), (int(e[b].reshape(-1)[0]), EW))

    def check_vec(self, v: Vec, m, e):
        self.load_vec(v, m, e, check=True)

    def tensor_alloc(self, name, M, K, grads=False) -> Tensor_:
        """Weight-memory, gradient-buffer and tensor-table allocation only (no loads)."""
        mt, kt = cdiv(M, 16), cdiv(K, 16)
        w_base = self.w_next
        b_base = w_base + kt * M
        self.w_next = b_base + mt
        g_base = gb_base = 0
        if grads:
            g_base, gb_base = self.g_next, self.g_next + M * kt
            self.g_next = gb_base + mt
        t = Tensor_(name, M, K, w_base, 0, b_base, 0, g_base, gb_base, self.t_next)
        t.grads = grads
        self.t_next += 2
        self.tens[name] = t
        return t

    def load_tensor(self, t: Tensor_, W, bias, clear_grads=True):
        """Backdoor load of a tensor's skewed weights and bias (and empty gradient buffers)."""
        M, K = W.m.shape
        assert (M, K) == (t.M, t.K)
        mt = cdiv(M, 16)
        for a, row in wlayout(W.m).items():
            self.add(2, (t.w_base + a, 16), *[(x, 16) for x in row])
        bpad = torch.zeros(mt * 16, dtype=torch.int64)
        bpad[:M] = bias.m.view(-1)
        for a, row in wlayout(bpad.view(mt, 16)).items():
            self.add(2, (t.b_base + a, 16), *[(x, 16) for x in row])
        if t.grads and clear_grads:
            for a in range(t.g_base, t.gb_base + mt):              # empty buffers: m = 0, e = E_ZERO
                self.add(5, (a, 16), (-(1 << 20), EW), *[(0, 16)] * 16)
        t.w_e, t.b_e = int(W.e), int(bias.e)
        if self.texp_ops:                                         # tensor exponent table (microcoded core)
            self.add(18, (t.ti, 8), (int(W.e), EW))
            self.add(18, (t.ti + 1, 8), (int(bias.e), EW))

    def tensor(self, name, W, bias, grads=False) -> Tensor_:
        """W, bias: golden QTensors. Allocates, loads the skewed weights and bias; reserves gradient blocks."""
        M, K = W.m.shape
        t = self.tensor_alloc(name, M, K, grads)
        self.load_tensor(t, W, bias)
        return t

    def check_gbuf(self, t: Tensor_, gw, gb):
        for base, g in ((t.g_base, gw), (t.gb_base, gb)):
            for i in range(g.rows * g.nb):
                self.add(9, (base + i, 16), (int(g.eb[i, 0]), EW), *[(int(v), 16) for v in g.bm[i]])

    # ---------------------------------------------------------------- operations
    def mx(self, *a, **k):
        """Direct matrix operation (tb op 1), fields in mx_desc_t order."""
        self.add(1, *mx_fields(self.nl, *a, **k))

    def ew(self, *a, **k):
        """Direct elementwise operation (tb op 11), sources/destinations in index order 0..5."""
        self.add(11, *ew_fields(self.nl, *a, **k))

    def load_ucode(self, words):
        for a, w in enumerate(words):
            self.add(12, (a, 16), (w >> 32, 32), (w & 0xFFFFFFFF, 32))

    def command(self, op, arg0=0, arg1=0):
        self.add(13, (op, 4), (arg0, 8), (arg1, 16))

    def fifo_in(self, words):
        """Words for FIFO_IN (tb op 34), consumed by the next command's DMA."""
        for i in range(0, len(words), 32):
            chunk = words[i:i + 32]
            self.add(34, (len(chunk), 8), *[(w, 32) for w in chunk])

    def fifo_out(self, words):
        """Expected FIFO_OUT words (tb op 35), in order."""
        for i in range(0, len(words), 32):
            chunk = words[i:i + 32]
            self.add(35, (len(chunk), 8), *[(w, 32) for w in chunk])

    def fifo_drained(self):
        """Check: every FIFO_IN word consumed, no FIFO_OUT word left (tb op 36)."""
        self.add(36)

    def stage(self, slot, words):
        """Backdoor stage-slot load (tb op 33)."""
        for i, w in enumerate(words):
            self.add(33, (slot, 8), (i, 16), (w, 32))

    def plan_cfg(self, base1, base2, g_h, c_v, r_max, std_init, std_min, tau_shift):
        self.add(14, (base1, 32), (base2, 32), *[(g, 32) for g in g_h], (c_v, 32), (r_max, 32), (std_init, 32),
                 (std_min, 32), (tau_shift, 32))

    def plan_state(self, ctr1, ctr2, mean, check=False):
        self.add(16 if check else 15, (ctr1, 32), (ctr2, 32), *[(int(v), 32) for v in mean.reshape(-1).tolist()])

    def write(self, path):
        with open(path, "w") as fh:
            fh.write("\n".join(self.lines) + "\n")
