#!/usr/bin/env python3
"""Reference model of the address generators (hardware report H8.1: dedicated counters per access pattern).

Each generator turns one job into a stream of port-B accesses (and, where data goes to or from the lane memory,
the lane-memory word and bank). An entry is a tuple
    (kind, sub, sel, we, be, addr, laddr, lane)
  kind  0 data word, 1 exponent-table / header entry, 2 E_T entry, 3 E_g entry, 4 TRAIN_IN header (the v_t flag)
  sub   what the word is for (tile: 0 tile, 1 bias; grad: 0 delta, 1 input; unit: 0 W, 1 m, 2 code)
  sel   the 16-bit field of an exponent entry (0..3)
  we, be   write, byte enables (8 bits)
  addr  port-B word address (relative to the region base, which the generator adds)
  laddr, lane   lane-memory word and bank (field transfers), or the gather position (unit I/O)

Generators (the RTL is rtl/v3/src/agen/):
  tile   P1 / P2  MATVEC weight stream: E_T, then per output block the bias (mode 1) and per tile its exponent
                  entry and 64 words; mode 1 row-block major, mode 2 (W^T) column-block major
  field  P3       LOAD / STORE of a record field, lane by lane: the exponent entry (if any), then the words
  grad   P4       GRADUNIT: the TRAIN_B record walk of one unit: E_g, then per window, per step, per gradient pair
                  the v_t flag (assimilate pairs), the delta row block and the input column block
  unit   P5       UNITIO: one unit's W, m and sqrt(v) code words and their exponent entries (load or store)

Every stream is checked against the golden model: the words it reads must hold exactly the values the golden
job uses, and the bytes it writes must be exactly the bytes the golden job writes.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import neurons.hw.golden_v3 as g  # noqa: E402
import neurons.hw.golden_v3_jobs as J  # noqa: E402

L = g.LAYOUT
TI = {n: i for i, (n, _) in enumerate(g.TENSORS)}
FULL = 0xFF


def be16(field):
    return 0x3 << (2 * field)


# ------------------------------------------------------------------------------------------------ P1 / P2
def gen_tile(name, mode2):
    """MATVEC weight stream of W tensor `name` (addresses relative to the W base)."""
    rb, cb = L.grid[name]
    u0 = L.first[name]
    out = [(2, 0, TI[name] % 4, 0, 0, L.w_et_off + TI[name] // 4, 0, 0)]
    tile = lambda R, C: [(1, 0, (u0 + R * cb + C) % 4, 0, 0, L.w_exp_off + (u0 + R * cb + C) // 4, 0, 0)] + \
        [(0, 0, 0, 0, 0, L.w_off[u0 + R * cb + C] + w, 0, 0) for w in range(64)]          # noqa: E731
    if not mode2:
        bn = "b" + name[1:]
        b0 = L.first[bn]
        for R in range(rb):
            out.append((1, 1, (b0 + R) % 4, 0, 0, L.w_exp_off + (b0 + R) // 4, 0, 0))
            out += [(0, 1, 0, 0, 0, L.w_off[b0 + R] + w, 0, 0) for w in range(4)]
            for C in range(cb):
                out += tile(R, C)
    else:
        for C in range(cb):
            for R in range(rb):
                out += tile(R, C)
    return out


def check_tile(img, base, P, name, mode2, ent):
    """The stream's words hold P's tiles, unit exponents, E_T and (mode 1) the bias blocks, in loop order."""
    rd = lambda a: int(img[base + a])                                                    # noqa: E731
    f16 = lambda w, s: ((w >> (16 * s)) & 0xFFFF) - (0x10000 if (w >> (16 * s)) & 0x8000 else 0)  # noqa: E731
    rb, cb = L.grid[name]
    k = 0
    assert ent[k][0] == 2 and f16(rd(ent[k][5]), ent[k][2]) == P.et[name]
    k += 1
    order = [(R, C) for R in range(rb) for C in range(cb)] if not mode2 else [(R, C) for C in range(cb) for R in range(rb)]
    bn = "b" + name[1:]
    for R, C in order:
        if not mode2 and C == 0:
            assert f16(rd(ent[k][5]), ent[k][2]) == int(P.e[bn][R, 0])
            words = torch.tensor([rd(e[5]) for e in ent[k + 1:k + 5]])
            assert torch.equal(g.unpack16(words), P.m[bn][16 * R:16 * R + 16])
            k += 5
        assert f16(rd(ent[k][5]), ent[k][2]) == int(P.e[name][R, C])
        words = torch.tensor([rd(e[5]) for e in ent[k + 1:k + 65]])
        assert torch.equal(g.unpack16(words).reshape(16, 16), P.m[name][16 * R:16 * R + 16, 16 * C:16 * C + 16])
        k += 65
    assert k == len(ent)


# ------------------------------------------------------------------------------------------------ P3
ACT_LS, DLT_LS, TIN_LS = g.ACT_WIN, 24 * g.DLT_REC, 7 * 25


def field_desc(cmd, name):
    """Record field -> dict(region, ls lane stride, rs record stride, var, dt, off, nw words, exp (word, field,
    full word or one field) or None, lanes 'en' / 'lane0' / 'one', tail (record 24 has s8 at word 1), rec24,
    be of the data words)."""
    d = dict(ls=0, rs=0, var=None, dt=0, exp=None, lanes="en", tail=False, rec24=False, be=FULL)
    if cmd == "INFER":
        d.update(region="IO", lanes="lane0")
        d.update({"hdr": dict(off=0, nw=1), "a": dict(off=1, nw=2), "obs": dict(off=3, nw=4),
                  "c": dict(off=8, nw=32, exp=(7, 0, True)), "o_hat": dict(off=41, nw=4),
                  "r_hat": dict(off=40, nw=1)}[name])
        return d
    if cmd == "REFRESH":
        d.update({"x0": dict(region="RX0", ls=33, off=1, nw=32, exp=(0, 0, True)),
                  "obs": dict(region="RIN", ls=28, rs=7, var="i", off=1, nw=4, exp=(0, 0, True)),
                  "a": dict(region="RIN", ls=28, rs=7, var="i", off=5, nw=2),
                  "out": dict(region="ROUT", ls=132, rs=33, var="i", off=1, nw=32, exp=(0, 0, True))}[name])
        return d
    if name in ("v", "w", "r", "obs", "obs1", "a"):
        d.update(region="TIN", ls=TIN_LS, rs=7, var="t")
        d.update({"v": dict(off=0, nw=1), "w": dict(off=0, nw=1), "r": dict(off=0, nw=1),
                  "obs": dict(off=1, nw=4, exp=(0, 0, False)), "obs1": dict(off=1, nw=4, exp=(0, 0, False), dt=1),
                  "a": dict(off=5, nw=2)}[name])
        return d
    if name == "Eg":
        d.update(region="SDLT", lanes="one", off=g.DLT_REC * 192, nw=8)
        return d
    if name.startswith("dlt_"):
        off, n, i = J.DLT_OFF[name[4:]]
        d.update(region="SDLT", ls=DLT_LS, rs=g.DLT_REC, var="t", off=off, nw=dict(g.DLT_FIELDS)[name[4:]],
                 exp=(i // 4, i % 4, False))
        return d
    d.update(region="SACT", ls=ACT_LS, rs=g.ACT_REC, var="t")
    if name in ("s8_next", "s8_tail"):
        d.update(off=3, nw=32, exp=(0, 0, False), tail=True, dt=1 if name == "s8_next" else 0,
                 rec24=name == "s8_tail")
        return d
    key = name[4:]
    off, n, ex = J.ACT_FIELDS[key]
    d.update(off=off, nw=(n + 3) // 4)
    if key == "r_hat":
        d.update(off=415, nw=1, be=be16(1) | be16(2))
    elif key == "s8":
        d.update(exp=(0, 0, False), tail=True)
    elif isinstance(ex, tuple):
        d.update(exp=(415, ex[1], False))
    elif ex is not None:
        d.update(exp=(ex // 4, ex % 4, False))
    return d


def gen_field(cmd, name, store, var, en, slot_word):
    """One LOAD / STORE (addresses relative to the region base)."""
    d = field_desc(cmd, name)
    rec = 24 if d["rec24"] else (var + d["dt"] if d["var"] else 0)
    off = 1 if d["tail"] and rec == 24 else d["off"]
    lanes = [0] if d["lanes"] in ("lane0", "one") else [b for b in range(8) if en[b]]
    out = []
    for b in lanes:
        r = b * d["ls"] + rec * d["rs"]
        if d["exp"] is not None:
            w, f, full = d["exp"]
            out.append((1, 0, f, int(store), (FULL if full else be16(f)) if store else 0, r + w, 0, b))
        for w in range(d["nw"]):
            out.append((0, 0, 0, int(store), d["be"] if store else 0, r + off + w,
                        0 if d["lanes"] == "one" else slot_word + w, b))
    return out


# ------------------------------------------------------------------------------------------------ P4
DLT_IDX = {k: i for i, (k, _) in enumerate(g.DLT_FIELDS)}
# gradient pairs of spec 7.2 in table order: (delta field, input (region, field, record offset), assimilate)
PAIRS = {"W_d2": [("d_o", ("SACT", "m", 0), False), ("dp", ("SACT", "h", 0), True)],
         "W_d1": [("dm", ("SACT", "s8", 1), False), ("dh", ("SACT", "s8", 0), True)],
         "W_r2": [("d_r", ("SACT", "j", 0), False)], "W_r1": [("dj", ("SACT", "s8", 1), False)],
         "W_ih": [("dgi", ("SACT", "u", 0), False)], "W_hh": [("dgh", ("SACT", "c", 0), False)],
         "W_a": [("du", ("TIN", "a", 0), False)],
         "W_u3": [("dc", ("SACT", "k2", 0), True)], "W_u2": [("dk2", ("SACT", "k1", 0), True)],
         "W_u1": [("dk1", ("SACT", "q", 0), True)]}


def input_desc(region, field):
    """(word offset, words, exponent (word, field) or None) of an input field."""
    if region == "TIN":
        return 5, 2, None
    off, n, ex = J.ACT_FIELDS[field]
    return off, (n + 3) // 4, (ex // 4, ex % 4)


def gen_grad(u, vbit):
    """GRADUNIT of unit u. vbit(b, t) gives v_t (the RTL reads it from the TRAIN_IN header word). Addresses are
    absolute here (three regions): returned as (entry, region) pairs."""
    ti, R, C = L.units[u]
    name = g.TENSORS[ti][0]
    key = "W" + name[1:] if name.startswith("b_") else name
    bias = name.startswith("b_")
    out = [((3, 0, ti % 4, 0, 0, g.DLT_REC * 192 + ti // 4, 0, 0), "SDLT")]
    asm = any(a for _, _, a in PAIRS[key])
    for b in range(8):
        for t in range(24):
            v = None
            if asm:
                out.append(((4, 0, 1, 0, 0, b * TIN_LS + t * 7, 0, b), "TIN"))
                v = vbit(b, t)
            for dname, (reg, xf, dt), a in PAIRS[key]:
                if a and not v:
                    continue
                i = DLT_IDX[dname]
                rd = b * DLT_LS + t * g.DLT_REC
                doff = J.DLT_OFF[dname][0]
                dw = dict(g.DLT_FIELDS)[dname]
                out.append(((1, 0, i % 4, 0, 0, rd + i // 4, 0, b), "SDLT"))
                out += [((0, 0, 0, 0, 0, rd + doff + 4 * R + w, 0, b), "SDLT") for w in range(min(4, dw - 4 * R))]
                if bias:
                    continue
                off, nw, ex = input_desc(reg, xf)
                if reg == "TIN":
                    rx = b * TIN_LS + t * 7
                else:
                    rec = t + dt
                    rx = b * ACT_LS + rec * g.ACT_REC
                    if rec == 24:
                        off = 1
                if ex is not None:
                    out.append(((1, 1, ex[1], 0, 0, rx + ex[0], 0, b), reg))
                out += [((0, 1, 0, 0, 0, rx + off + 4 * C + w, 0, b), reg) for w in range(min(4, nw - 4 * C))]
    return out


# ------------------------------------------------------------------------------------------------ P5
def gen_unit(u, store, slots):
    """UNITIO of unit u: W words and exponent (W region), m words and exponent, code words, top (OPT region).
    slots: lane-memory words of the W, m, code slots. laddr = the lane word, lane = the gather position: W
    (16 bit, element i = 8k + l): SRAM word w fills lanes 4(w mod 2) .. +3 at position k = w // 2, lane word
    slot + w // 8, position w mod 8; m and code (8 bit): SRAM word w = position w of all 8 lanes, lane word
    slot + w // 4, position w mod 4."""
    tile = L.is_tile[u]
    nw, no = (64, 32) if tile else (4, 2)
    we, be = int(store), lambda b: b if store else 0                                       # noqa: E731
    out = [((1, 0, u % 4, we, be(be16(u % 4)), L.w_exp_off + u // 4, 0, 0), "W")]
    out += [((0, 0, 0, we, be(FULL), L.w_off[u] + w, slots[0] + w // 8, w % 8), "W") for w in range(nw)]
    out.append(((1, 1, u % 4, we, be(be16(u % 4)), L.o_mexp_off + u // 4, 0, 0), "OPT"))
    out += [((0, 1, 0, we, be(FULL), L.o_m_off[u] + w, slots[1] + w // 4, w % 4), "OPT") for w in range(no)]
    out += [((0, 2, 0, we, be(FULL), L.o_v_off[u] + w, slots[2] + w // 4, w % 4), "OPT") for w in range(no)]
    out.append(((1, 2, u % 4, we, be(be16(u % 4)), L.o_top_off + u // 4, 0, 0), "OPT"))
    return out


def check_unit(img, bases, P, O, u, ent):
    rd = lambda e: int(img[bases[e[1]] + e[0][5]])                                        # noqa: E731
    f16 = lambda w, s: ((w >> (16 * s)) & 0xFFFF) - (0x10000 if (w >> (16 * s)) & 0x8000 else 0)  # noqa: E731
    ti, i, j = L.units[u]
    name = g.TENSORS[ti][0]
    part = lambda k, s: [e for e in ent if e[0][0] == k and e[0][1] == s]                 # noqa: E731
    assert f16(rd(part(1, 0)[0]), part(1, 0)[0][0][2]) == int(P.e[name][i, j])
    assert f16(rd(part(1, 1)[0]), part(1, 1)[0][0][2]) == int(O.me[name][i, j])
    assert f16(rd(part(1, 2)[0]), part(1, 2)[0][0][2]) == int(O.T[name][i, j])
    W = g.unpack16(torch.tensor([rd(e) for e in part(0, 0)]))
    assert torch.equal(W, g._unit_view(P.m[name], i, j))
    m = g.unpack8(torch.tensor([rd(e) for e in part(0, 1)]), True)
    assert torch.equal(m, g._unit_view(O.m[name], i, j))
    c = g.unpack8(torch.tensor([rd(e) for e in part(0, 2)]), False)
    assert torch.equal(c, g._unit_view(O.code[name], i, j))
