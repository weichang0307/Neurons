"""WM-chip v3 step table generator (hardware report H9, G17).

From the four job lists of `golden_v3_jobs` this module
  1. traces each command once (which slots every job reads and writes, and how many values),
  2. splits every slot name into lifetimes ("versions") and assigns each a fixed place in the lane memory
     (spec 7.1b: vector values 0..2047 = words 0..511, staging values 0..511 = words 512..1023) and, for
     per-lane exponents, an entry in the exponent file,
  3. encodes every job as one step-table entry with resolved addresses, and writes the table as Verilog.

`PhysMixin` runs the job lists on a model of the real lane memory at the assigned addresses; the tests require
the same bit-exact results as the golden functions, which shows the slot map keeps every value alive as long as
it is needed.

    python -m neurons.hw.v3_steps          # print the slot-map summary, write rtl/v3/src/ctrl/wm3_step_rom.v
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from . import golden_v3 as g
from . import golden_v3_jobs as J

N_VEC, N_STG = 2048, 512                      # values per lane (spec 7.1b; staging = words 512-1023, G18)
STG_LIMIT = {"TRAIN_B": 384}                 # TRAIN_B keeps the 802 unit sums in words 896-1023 (H6.2)


def stg_limit(cmd: str) -> int:
    return STG_LIMIT.get(cmd, N_STG)
WIDE_OPS = {"ADD", "SUB", "MUL", "SCALE", "MULK", "ADDF", "RSR", "MULN16"}
INHERIT_OPS = {"MASK", "NEG", "COPY", "RELU"}
ELEMENTWISE = WIDE_OPS | INHERIT_OPS | {"ONE_MINUS", "TO_Q12", "SIGMOID", "TANH", "DEC", "ENC", "CODE"}


# ------------------------------------------------------------------------------------------------
# 1. representative runs (the access pattern does not depend on the data)
# ------------------------------------------------------------------------------------------------
def _params(seed=1):
    gen = torch.Generator().manual_seed(seed)
    fp = {n: (torch.rand(s, generator=gen, dtype=torch.float64) * 2 - 1) / math.sqrt(s[1] if len(s) == 2 else 128)
          for n, s in g.TENSORS}
    return g.quantize_params(fp)


def _window(seed=2):
    gen = torch.Generator().manual_seed(seed)
    win = {"o_m": torch.randint(-6000, 6000, (25, 8, 15), generator=gen), "o_e": torch.full((25, 8, 1), -12),
           "a": torch.randint(-16384, 16385, (24, 8, 6), generator=gen), "v": torch.ones(24, 8, dtype=torch.int64),
           "w": torch.full((24, 8), 16), "r": torch.randint(-8000, 8000, (24, 8), generator=gen)}
    for b in range(8):
        b0 = 4 + b % 5
        win["v"][b0:b0 + 12, b] = 0
        win["w"][b0 - 1:b0 + 11, b] = 40
    return win


BASES = {"W": 0, "OPT": 46000, "SACT": 93000, "SDLT": 174000, "TIN": 254000}


def run_command(cmd: str, mixin=None, seed=1):
    """Run one command's job list on a fresh representative image; returns (core, image)."""
    P = _params(seed)
    gen = torch.Generator().manual_seed(seed + 10)
    if cmd == "INFER":
        img = torch.zeros(60, dtype=torch.int64)
        hdr = torch.tensor([[1, -12, 0, 0]])
        img[5:6] = g.pack16(hdr)
        img[6:8] = g.pack16(torch.cat([torch.randint(-16384, 16385, (6,), generator=gen), torch.zeros(2, dtype=torch.int64)]))
        img[8:12] = g.pack16(torch.cat([torch.randint(-8000, 8000, (15,), generator=gen), torch.zeros(1, dtype=torch.int64)]))
        img[12:13] = g.pack16(torch.tensor([[-15, 0, 0, 0]]))
        img[13:45] = g.pack16(torch.randint(-30000, 30000, (128,), generator=gen))
        return J.run_infer(img, 5, P, mixin), img
    if cmd == "REFRESH":
        img = torch.zeros(3000, dtype=torch.int64)
        bi, bx, bo = 10, 300, 600
        for l in range(8):
            for i in range(4):
                o = bi + 7 * (4 * l + i)
                img[o:o + 1] = g.pack16(torch.tensor([[-12, 0, 0, 0]]))[0]
                img[o + 1:o + 5] = g.pack16(torch.cat([torch.randint(-8000, 8000, (15,), generator=gen),
                                                       torch.zeros(1, dtype=torch.int64)]))
                img[o + 5:o + 7] = g.pack16(torch.cat([torch.randint(-16384, 16385, (6,), generator=gen),
                                                       torch.zeros(2, dtype=torch.int64)]))
            g._write_state(img, bx + 33 * l, torch.randint(-30000, 30000, (128,), generator=gen), -15)
        return J.run_refresh(img, bi, bx, bo, P, mixin), img
    win = _window(seed + 1)
    img = torch.zeros(256000, dtype=torch.int64)
    g.write_w(img, BASES["W"], P)
    g.write_opt(img, BASES["OPT"], g.Opt())
    g.write_train_in(img, BASES["TIN"], win)
    regs = {"K_OBS": g.sf16(2 / (15 * float(win["w"].sum()) / 16)), "K_REW": g.sf16(2 / 192),
            "CLIP": (16384, -14), "ALPHA": g.sf16(1e-4), "LRWD": g.sf16(1e-7)}
    if cmd == "TRAIN_A":
        return J.run_train_a(img, BASES, regs, g.Rng(5), mixin), img
    g.train_a_cmd(img, BASES, regs, g.Rng(5))
    return J.run_train_b(img, BASES, regs, g.Rng(6), mixin), img


COMMANDS = {"INFER": J.INFER, "REFRESH": J.REFRESH, "TRAIN_A": J.TRAIN_A, "TRAIN_B": J.TRAIN_B}


# ------------------------------------------------------------------------------------------------
# 2. trace
# ------------------------------------------------------------------------------------------------
class TraceMixin:
    """Records, per job, its slot accesses in order: (kind 'r'/'w', name, lo, hi, n, per-element exponents, wide)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.acc: dict[int, dict] = {}
        self.cur = None

    def step(self, j, env):
        self.cur = j
        self.acc.setdefault(id(j), {})
        super().step(j, env)

    def _rec(self, kind, ref, m, e):
        name, lo, hi = (ref, None, None) if isinstance(ref, str) else ref
        d = self.acc[id(self.cur)]
        key = (kind, name, lo, hi)
        n = m.shape[1] if lo is None else hi - lo
        old = d.get(key)
        d[key] = (max(n, old[0]) if old else n, bool(e.shape[-1] > 1) or (old[1] if old else False))

    def get(self, ref):
        m, e = super().get(ref)
        self._rec("r", ref, m, e)
        return m, e

    def put(self, ref, m, e, en):
        self._rec("w", ref, m, e)
        super().put(ref, m, e, en)


def trace(cmd: str) -> dict:
    core, _ = run_command(cmd, TraceMixin)
    return core.acc


# ------------------------------------------------------------------------------------------------
# 3. lifetimes and the slot map
# ------------------------------------------------------------------------------------------------
@dataclass
class Version:
    name: str
    length: int = 0
    wide: bool = False
    per_elem: bool = False
    pts: list = field(default_factory=list)
    parent: int = -1


@dataclass
class Slot:
    """A merged lifetime with its place: cls 'V' (vector values) or 'S' (staging values)."""
    names: set
    cls: str
    base: int
    length: int
    eidx: int                   # exponent-file entry (-1: per-element exponents, kept beside the staging value)
    span: tuple


def _wide_write(j, name) -> bool | None:
    """Whether job j writes a value wider than 16 bits into `name` (None: same as its source)."""
    if isinstance(j, J.MatVec):
        return True
    if isinstance(j, J.VPass):
        if j.op in WIDE_OPS:
            return True
        if j.op in INHERIT_OPS:
            return None
    return False


def _flatten(prog):
    """Jobs in program order with the ids of the loops around them; loops[id] = (first, last) position."""
    flat, loops = [], []

    def walk(lst, stack):
        for x in lst:
            if isinstance(x, J.Loop):
                lid = len(loops)
                loops.append(None)
                s = len(flat)
                walk(x.body, stack + (lid,))
                loops[lid] = (s, len(flat) - 1)
            else:
                flat.append((x, stack))
    walk(prog, ())
    return flat, loops


def _accesses(acc, j):
    """A job's accesses in order, reads first (the hardware reads its sources before it writes)."""
    d = acc.get(id(j), {})
    return [(k, v) for k, v in d.items() if k[0] == "r"] + [(k, v) for k, v in d.items() if k[0] == "w"]


def allocate(cmd: str, acc: dict | None = None):
    """Slot map of one command: returns (slots, rmap, wmap, flat) where rmap/wmap[id(job)][name] -> slot index."""
    acc = trace(cmd) if acc is None else acc
    prog = COMMANDS[cmd]
    flat, loops = _flatten(prog)
    V: list[Version] = []
    cur: dict[str, int] = {}

    def new(name):
        V.append(Version(name))
        return len(V) - 1

    def find(i):
        while V[i].parent >= 0:
            i = V[i].parent
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            V[b].parent = a
        return a

    def seq_after(p):
        """The jobs that may run after flat position p (one loop wrap, then what follows)."""
        st = flat[p][1]
        if not st:
            return list(range(p + 1, len(flat)))
        s, e = loops[st[-1]]
        return list(range(p + 1, e + 1)) + list(range(s, p + 1)) + list(range(e + 1, len(flat)))

    def needs_old(p, name, cond):
        """A masked write keeps the old values of masked lanes: needed if a later read uses another mask."""
        covered = {cond}                     # masks whose lanes have been rewritten since p
        for q in seq_after(p):
            jq = flat[q][0]
            for (k, nm, lo, hi), _ in _accesses(acc, jq):
                if nm != name:
                    continue
                if k == "r":
                    if jq.cond not in covered:
                        return True
                elif lo is None or lo == 0:
                    if jq.cond == "":
                        return False
                    covered.add(jq.cond)
        return False

    entry: dict[int, dict] = {}
    livein: dict[int, set] = {}
    wdone: dict[int, set] = {}
    rmap: dict[int, dict] = {}
    wmap: dict[int, dict] = {}
    span_loops: list[tuple[int, int]] = []          # (version, loop id): version spans the whole loop
    for p, (j, st) in enumerate(flat):
        for lid in st:                               # entering a loop body
            if lid not in entry and loops[lid][0] == p:
                entry[lid], livein[lid], wdone[lid] = dict(cur), set(), set()
        acs = _accesses(acc, j)
        wnames = {k[1] for k, _ in acs if k[0] == "w"}
        rmap[id(j)], wmap[id(j)] = {}, {}
        wide_src = False
        for (k, nm, lo, hi), (n, pe) in acs:
            end = n if lo is None else hi
            if k == "r":
                if nm not in cur:
                    cur[nm] = new(nm)
                v = cur[nm]
                for lid in st:                       # read before this iteration writes it: carried
                    if entry[lid].get(nm, -1) == v or (nm not in entry[lid] and nm not in wdone[lid]):
                        if nm not in entry[lid]:
                            entry[lid][nm] = v
                        livein[lid].add(nm)
                inplace = nm in wnames and isinstance(j, J.VPass)
                V[v].pts.append(2 * p - (1 if inplace else 0))
                V[v].length = max(V[v].length, end)
                V[v].per_elem |= pe
                wide_src |= V[find(v)].wide
                rmap[id(j)][nm] = v
            else:
                cond = getattr(j, "cond", "")
                fresh = (lo is None or lo == 0) and not (cond != "" and needs_old(p, nm, cond))
                if fresh or nm not in cur:
                    v = new(nm)
                    cur[nm] = v
                else:
                    v = cur[nm]
                w = _wide_write(j, nm)
                V[v].wide |= wide_src if w is None else w
                V[v].pts.append(2 * p)
                V[v].length = max(V[v].length, end)
                V[v].per_elem |= pe
                wmap[id(j)][nm] = v
                for lid in st:
                    wdone[lid].add(nm)
        for lid in st:                               # leaving a loop body
            s, e = loops[lid]
            if e == p:
                for nm in livein[lid]:
                    a = union(entry[lid][nm], cur[nm])
                    span_loops.append((a, lid))
    # in place: an elementwise pass may write its result over a source it reads for the last time, at the same
    # address (never shifted, so a pipelined lane never overwrites a value it has not read yet)
    def vcls(i):
        r = find(i)
        return "S" if any(V[k].wide or V[k].per_elem for k in range(len(V)) if find(k) == r) else "V"
    for p, (j, st) in enumerate(flat):
        if not (isinstance(j, J.VPass) and j.op in ELEMENTWISE and j.dst is not None):
            continue
        dn = j.dst if isinstance(j.dst, str) else j.dst[0]
        if not isinstance(j.dst, str) and j.dst[1] != 0:
            continue
        w = wmap[id(j)].get(dn)
        if w is None or min(V[w].pts) < 2 * p:
            continue
        for ref in (j.a, j.b):
            if ref is None or (not isinstance(ref, str) and ref[1] != 0):
                continue
            rn = ref if isinstance(ref, str) else ref[0]
            r = rmap[id(j)].get(rn)
            if r is None or find(r) == find(w):
                continue
            rpts = [q for k in range(len(V)) if find(k) == find(r) for q in V[k].pts]
            carried = any(find(v_) == find(r) for v_, _ in span_loops)
            if max(rpts) <= 2 * p and not carried and vcls(r) == vcls(w):
                union(r, w)
                break
    # merge into slots
    roots: dict[int, dict] = {}
    for i, v in enumerate(V):
        r = find(i)
        R = roots.setdefault(r, {"names": set(), "pts": [], "len": 0, "wide": False, "pe": False, "members": []})
        R["names"].add(v.name)
        R["pts"] += v.pts
        R["len"] = max(R["len"], v.length)
        R["wide"] |= v.wide
        R["pe"] |= v.per_elem
        R["members"].append(i)
    for r, R in roots.items():                       # segments: (first, last, length) of each lifetime
        R["segs"] = [(min(V[k].pts), max(V[k].pts), V[k].length) for k in R["members"] if V[k].pts]
    for v, lid in span_loops:
        s, e = loops[lid]
        R = roots[find(v)]
        R["pts"] += [2 * s, 2 * e]
        R["segs"].append((2 * s, 2 * e, R["len"]))
    order = sorted(roots, key=lambda r: min(roots[r]["pts"]) if roots[r]["pts"] else 0)
    slots: list[Slot] = []
    vid2slot = {}
    placed = {"V": [], "S": []}
    eplaced: list[tuple[int, int, int]] = []
    for r in order:
        R = roots[r]
        if not R["pts"]:
            continue
        cls = "S" if (R["wide"] or R["pe"]) else "V"
        lo, hi = min(R["pts"]), max(R["pts"])
        n = R["len"]
        align = 4 if cls == "V" else 1
        segs = R["segs"]

        def clashes(base):
            return [b + ln for (s_, e_, b, ln) in placed[cls] for (a_, z_, n_) in segs
                    if not (e_ < a_ or s_ > z_) and b < base + n_ and base < b + ln]
        base = 0
        while (c := clashes(base)):
            base = (max(c) + align - 1) // align * align
        placed[cls] += [(a_, z_, base, n_) for (a_, z_, n_) in segs]
        eidx = -1
        if not R["pe"]:
            eidx = 0
            while any(not (e_ < lo or s_ > hi) and x == eidx for (s_, e_, x) in eplaced):
                eidx += 1
            eplaced.append((lo, hi, eidx))
        slots.append(Slot(R["names"], cls, base, n, eidx, (lo, hi)))
        for m in R["members"]:
            vid2slot[m] = len(slots) - 1
    rmap = {jid: {nm: vid2slot[v] for nm, v in d.items()} for jid, d in rmap.items()}
    wmap = {jid: {nm: vid2slot[v] for nm, v in d.items()} for jid, d in wmap.items()}
    return slots, rmap, wmap, flat


def usage(slots) -> dict:
    """Peak values in use per class and the exponent-file entries needed."""
    out = {}
    for cls in "VS":
        out[cls] = max([s.base + s.length for s in slots if s.cls == cls] or [0])
    out["E"] = max([s.eidx for s in slots] or [-1]) + 1
    return out


# ------------------------------------------------------------------------------------------------
# 4. the lane-memory model: run a job list at the assigned addresses
# ------------------------------------------------------------------------------------------------
class PhysMixin:
    """Slots live in a model of the lane memory: vec (8, 2048) 16-bit values, stg (8, 512) 40-bit values with
    an optional per-value exponent beside them, and the exponent file (8, n_E). Values must fit their class."""

    SLOTS = None                # set per command: (slots, rmap, wmap)

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.slots, self.rmap, self.wmap = self.SLOTS
        z = lambda n: torch.full((8, n), 0x5A5A, dtype=torch.int64)       # noqa: E731  stale contents
        self.mem = {"V": z(N_VEC), "S": z(N_STG)}
        self.stg_e = z(N_STG)
        self.efile = z(max(1, usage(self.slots)["E"]))
        self.cur = None
        self.curlen: dict[int, int] = {}          # values written to a slot by its latest full write

    def step(self, j, env):
        self.cur = j
        super().step(j, env)

    def _slot(self, which, name):
        return self.slots[(self.rmap if which == "r" else self.wmap)[id(self.cur)][name]]

    def get(self, ref):
        name, lo, hi = (ref, None, None) if isinstance(ref, str) else ref
        s = self._slot("r", name)
        n = self.curlen.get(id(s), s.length)
        a, b = (s.base, s.base + n) if lo is None else (s.base + lo, s.base + hi)
        m = self.mem[s.cls][:, a:b].clone()
        e = self.stg_e[:, a:b].clone() if s.eidx < 0 else self.efile[:, s.eidx:s.eidx + 1].clone()
        return m, e

    def put(self, ref, m, e, en):
        name, lo, hi = (ref, None, None) if isinstance(ref, str) else ref
        s = self._slot("w", name)
        a = s.base + (lo or 0)
        n = m.shape[1]
        self.curlen[id(s)] = n if lo is None else max(self.curlen.get(id(s), 0), hi)
        assert a + n <= s.base + s.length, (name, a, n, s)
        ok = m[en]
        lim = (1 << 15) if s.cls == "V" else (1 << 39)
        assert ok.numel() == 0 or (int(ok.min()) >= -lim and int(ok.max()) < lim), (name, s.cls, ok.abs().max())
        en2 = en[:, None]
        self.mem[s.cls][:, a:a + n] = torch.where(en2, m, self.mem[s.cls][:, a:a + n])
        if s.eidx < 0:
            self.stg_e[:, a:a + n] = torch.where(en2, e.expand(8, n), self.stg_e[:, a:a + n])
        else:
            if s.cls == "S":                    # bits 40-55 of a staging word are 0 unless per-element
                self.stg_e[:, a:a + n] = torch.where(en2, torch.zeros_like(m), self.stg_e[:, a:a + n])
            self.efile[:, s.eidx:s.eidx + 1] = torch.where(en2, e[:, :1], self.efile[:, s.eidx:s.eidx + 1])


def phys_mixin(cmd: str):
    """A PhysMixin class bound to the slot map of one command."""
    return type("Phys" + cmd, (PhysMixin,), {"SLOTS": allocate(cmd)[:3]})


# ------------------------------------------------------------------------------------------------
# 5. the step table: one entry per job (H9.2), resolved addresses, Verilog
# ------------------------------------------------------------------------------------------------
ENTRY = [("kind", 4), ("cond", 2), ("op", 5), ("tensor", 5), ("mode", 1), ("field", 6), ("sto", 1), ("acc", 1),
         ("rev", 1), ("store", 1), ("ulen", 1), ("bsc", 1), ("d2v", 1), ("bits", 6), ("reg", 3), ("k", 16), ("ke", 8), ("len", 9),
         ("jmp", 10), ("a", 12), ("ea", 4), ("b", 12), ("eb", 4), ("d", 12), ("ed", 4), ("d2", 12), ("ed2", 4)]
SIGNED = {"k", "ke"}
ENTRY_BITS = sum(w for _, w in ENTRY)
KINDS = ["END", "LOOP", "ENDLOOP", "LOAD", "STORE", "ZERO", "MATVEC", "VPASS", "EGMAX", "GRADUNIT", "NORMACC",
         "CLIP", "UNITIO"]
OPS = ["NOP", "MAX", "ROUND", "RELU", "ADD", "SUB", "MUL", "ONE_MINUS", "TO_Q12", "SIGMOID", "TANH", "MASK", "NEG",
       "COPY", "SCALE", "CONST", "MAXU", "ADDF", "MULK", "RSR", "DEC", "ENC", "CODE", "MULN16", "SQSUM"]
CONDS = ["", "first", "not_first", "v"]
REGS = ["", "K_OBS", "K_REW", "CLIP", "ALPHA", "LRWD", "C"]
TENSOR_IDS = [n for n, _ in g.TENSORS]
E_PER_ELEM = 15                 # exponent-file index meaning "per-element exponents beside the staging values"
ORDER = ["INFER", "REFRESH", "TRAIN_A", "TRAIN_B"]


def _field_ids() -> list[str]:
    names = set()
    for cmd in ORDER:
        for j, _ in _flatten(COMMANDS[cmd])[0]:
            if isinstance(j, (J.Load, J.Store)):
                names.add(j.field_)
    return [""] + sorted(names)


def encode(f: dict) -> int:
    x, sh = 0, 0
    for name, w in ENTRY:
        v = int(f.get(name, 0))
        lim = 1 << w
        assert (-(lim >> 1) <= v < (lim >> 1)) if name in SIGNED else (0 <= v < lim), (name, v)
        x |= (v & (lim - 1)) << sh
        sh += w
    return x


def decode(x: int) -> dict:
    f, sh = {}, 0
    for name, w in ENTRY:
        v = (x >> sh) & ((1 << w) - 1)
        if name in SIGNED and v >> (w - 1):
            v -= 1 << w
        f[name] = v
        sh += w
    return f


JOBROW: dict[int, dict] = {}       # id(job) -> its table fields (filled by build_table)


def build_table():
    """All four commands in one table. Returns (rows, starts): rows = [(fields, comment)], starts[cmd] = pc."""
    fids = _field_ids()
    rows, starts = [], {}
    for cmd in ORDER:
        acc = trace(cmd)
        slots, rmap, wmap, _ = allocate(cmd, acc)
        starts[cmd] = len(rows)

        def opnd(j, which, ref):
            if ref is None:
                return 0, 0, ""
            name, lo = (ref, 0) if isinstance(ref, str) else (ref[0], ref[1])
            s = slots[(rmap if which == "r" else wmap)[id(j)][name]]
            addr = s.base + lo + (N_VEC if s.cls == "S" else 0)
            return addr, (E_PER_ELEM if s.eidx < 0 else s.eidx), f"{name}{'' if isinstance(ref, str) else list(ref[1:])}@{s.cls}{s.base + lo}"

        def emit(lst):
            for x in lst:
                if isinstance(x, J.Loop):
                    pc = len(rows)
                    rows.append(({"kind": 1, "k": x.n, "rev": int(x.rev)}, f"LOOP {x.var} x{x.n}{' down' if x.rev else ''}"))
                    emit(x.body)
                    rows.append(({"kind": 2, "jmp": pc + 1}, f"ENDLOOP {x.var}"))
                    rows[pc][0]["jmp"] = len(rows) - 1
                    continue
                f = {"cond": CONDS.index(getattr(x, "cond", ""))}
                d = acc.get(id(x), {})
                rl = [n for (k_, nm, lo, hi), (n, _) in d.items() if k_ == "r"]
                wl = [n for (k_, nm, lo, hi), (n, _) in d.items() if k_ == "w"]
                f["len"] = rl[0] if rl else (max(wl) if wl else 0)      # values per lane read (NEG writes k)
                if len(rl) == 2 and rl[1] == 1 and rl[0] > 1:
                    f["bsc"] = 1                                       # b is one value per lane, used for all
                ops = []                         # (operand field, kind r/w, ref)
                if isinstance(x, J.VPass):
                    f.update(kind=KINDS.index("VPASS"), op=OPS.index(x.op), sto=int(x.sto), acc=int(x.acc),
                             bits=x.bits, reg=REGS.index(x.reg), k=x.k, ke=x.ke)
                    ops = [("a", "r", x.a), ("b", "r", x.b), ("d", "w", x.dst), ("d2", "w", x.dst2)]
                    extra = [k_ for k_ in d if k_[1] not in {(r if isinstance(r, str) else r[0])
                                                             for r in (x.a, x.b, x.dst, x.dst2) if r is not None}]
                    for k_ in extra:                       # implicit slots (ENC writes vnz, CODE reads it)
                        free = "d2" if k_[0] == "w" else "b"
                        ops = [q for q in ops if q[0] != free] + [(free, k_[0], k_[1])]
                    desc = f"VPASS {x.op}"
                elif isinstance(x, J.MatVec):
                    f.update(kind=KINDS.index("MATVEC"), tensor=TENSOR_IDS.index(x.tensor), mode=x.mode - 1)
                    ops = [("a", "r", x.src), ("d", "w", x.dst)]
                    desc = f"MATVEC {x.tensor} mode {x.mode}"
                elif isinstance(x, J.Load):
                    f.update(kind=KINDS.index("LOAD"), field=fids.index(x.field_))
                    ops = [("d", "w", x.dst)]
                    desc = f"LOAD {x.field_}"
                elif isinstance(x, J.Store):
                    f.update(kind=KINDS.index("STORE"), field=fids.index(x.field_))
                    ops = [("a", "r", x.src)]
                    desc = f"STORE {x.field_}"
                elif isinstance(x, J.Zero):
                    f.update(kind=KINDS.index("ZERO"), len=x.n)
                    ops = [("d", "w", x.dst)]
                    desc = "ZERO"
                elif isinstance(x, J.EgMax):
                    f.update(kind=KINDS.index("EGMAX"), tensor=TENSOR_IDS.index(x.tensor))
                    ops = [("a", "r", x.d), ("b", "r", x.x)]
                    desc = f"EGMAX {x.tensor}"
                else:                                      # TRAIN_B unit jobs: operands in trace order
                    kind = type(x).__name__.upper()
                    f.update(kind=KINDS.index(kind), store=int(getattr(x, "store", False)))
                    names = [k_ for k_ in d if k_[0] == "r"] + [k_ for k_ in d if k_[0] == "w"]
                    ops = [(o, k_[0], k_[1]) for o, k_ in zip(("a", "b", "d", "d2"), names)]
                    desc = kind + (" store" if f["store"] else "")
                if cmd == "TRAIN_B" and f["kind"] in (KINDS.index("VPASS"), KINDS.index("GRADUNIT"),
                                                      KINDS.index("NORMACC"), KINDS.index("UNITIO")):
                    f["ulen"] = 1                          # length = the unit's (256 or 16 elements / 8 lanes)
                parts = []
                for o, kd, ref in ops:
                    addr, e, txt = opnd(x, kd, ref)
                    if txt:
                        f[o], f["e" + o] = addr, e
                        if o == "d2":
                            f["d2v"] = 1
                        parts.append(f"{o}={txt}")
                cond = f" if {x.cond}" if getattr(x, "cond", "") else ""
                rows.append((f, f"{desc}{cond} " + " ".join(parts)))
                JOBROW[id(x)] = f
        emit(COMMANDS[cmd])
        rows.append(({"kind": 0}, f"END {cmd}"))
    return rows, starts


def write_verilog(path) -> tuple[int, dict]:
    rows, starts = build_table()
    W = ENTRY_BITS
    pcw = max(1, (len(rows) - 1).bit_length())
    L = ["// Generated by neurons/hw/v3_steps.py from the job lists of neurons/hw/golden_v3_jobs.py. Do not edit.",
         "// WM-chip v3 step table (hardware report H9): one entry per coarse job; constant logic, no microcode.",
         "`timescale 1ns/1ps", "", "module wm3_step_rom (", f"    input  wire [{pcw - 1}:0] pc,",
         f"    output reg  [{W - 1}:0] entry", ");", ""]
    H = ["// Generated by neurons/hw/v3_steps.py. Do not edit. Step-table entry fields and codes (hardware report H9).",
         f"localparam integer STEP_W = {W}, STEP_PC_W = {pcw};"]
    sh = 0
    for name, w in ENTRY:
        H.append(f"localparam integer F_{name.upper()}_LSB = {sh}, F_{name.upper()}_W = {w};")
        sh += w
    H += [f"localparam [3:0] K_{k} = 4'd{i};" for i, k in enumerate(KINDS)]
    H += [f"localparam [4:0] OP_{o} = 5'd{i};" for i, o in enumerate(OPS)]
    H += [f"localparam [2:0] REG_{r} = 3'd{i};" for i, r in enumerate(REGS) if r]
    H += [f"localparam [{pcw - 1}:0] PC_{c} = {pcw}'d{starts[c]};" for c in ORDER]
    H += [f"localparam [3:0] E_PER_ELEM = 4'd{E_PER_ELEM};", f"localparam integer LANE_STG_BASE = {N_VEC};", ""]
    L += ["", "    always @(*) begin", "        case (pc)"]
    for pc, (f, txt) in enumerate(rows):
        L.append(f"            {pcw}'d{pc}: entry = {W}'h{encode(f):0{(W + 3) // 4}x};  // {txt}")
    L += [f"            default: entry = {W}'h0;", "        endcase", "    end", "", "endmodule", ""]
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L))
    Path(path).with_name("wm3_step_defs.vh").write_text("\n".join(H))
    return len(rows), starts


def write_vec_tables(path):
    """Constant tables of the vector unit (H5.7, H7), from the golden model: tanh (Q14, 33), 2**(j/8) (P8),
    2**(-j/16) (N16), log2(1 + f/64) (LG64), the ARX32 round keys."""
    from pathlib import Path

    def fn(name, w_in, w_out, vals):
        L = [f"function signed [{w_out - 1}:0] {name};", f"    input [{w_in - 1}:0] i;", "    begin",
             "        case (i)"]
        L += [f"            {w_in}'d{k}: {name} = {'-' if v < 0 else ''}{w_out}'sd{abs(v)};" for k, v in enumerate(vals)]
        L += [f"            default: {name} = {w_out}'sd0;", "        endcase", "    end", "endfunction", ""]
        return L
    L = ["// Generated by neurons/hw/v3_steps.py from neurons/hw/golden_v3.py. Do not edit.",
         "// Constant tables of the vector unit (hardware report H5.7, H7). Include inside a module.", ""]
    L += fn("tanh_t", 6, 16, g.TANH_T) + fn("p8_t", 3, 16, g.P8) + fn("n16_t", 4, 16, g.N16)
    L += fn("lg64_t", 6, 16, g.LG64)
    L += [f"localparam [15:0] ARX_K{i} = 16'h{k:04x};" for i, k in enumerate(g.ARX_KEYS)] + [""]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L))


if __name__ == "__main__":
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    for cmd in ORDER:
        sl, _, _, flat = allocate(cmd)
        u = usage(sl)
        print(f"{cmd:8s} {len(flat):4d} jobs {len(sl):4d} slots  vector {u['V']:5d}/{N_VEC}  "
              f"staging {u['S']:4d}/{stg_limit(cmd)}  exponent file {u['E']:3d}")
        assert u["V"] <= N_VEC and u["S"] <= stg_limit(cmd), (cmd, u)
    n, starts = write_verilog(root / "rtl/v3/src/ctrl/wm3_step_rom.v")
    write_vec_tables(root / "rtl/v3/src/vec/wm3_vec_tables.vh")
    print(f"step table: {n} entries x {ENTRY_BITS} bits, starts {starts}")
