#!/usr/bin/env python3
"""Test vectors for wm3_mac (rtl/v3/src/mac/wm3_mac.v).

A cycle-accurate Python model of the MAC engine runs a list of issue cycles; the testbench replays the same
cycles and compares every drained row. Scenarios:
  A  mode 1: y = W x + b for a 16 x 48 block (3 tiles, own exponent shift each), 8 lanes, some lanes masked
  B  mode 2: d_in = W^T d over 2 tiles of a column block, issued column-wise (two rows per cycle)
  C  mode 3: dW tile += d input^T over 40 records with a per-record shift
  D  mode 3 extremes: +-32767 / -32768 operands, accumulators preloaded near the limit -> saturation; shift 62 / 63
  E  random mix with idle cycles, inits and drains at any time (also while accumulates are in flight)
Scenarios A, B and C are also checked against a direct formula (the matrix product or outer-product sum written
out), so the model is tied to the intended math, not only to itself.

Writes build/vec/mac_stim.hex (1024-bit words), mac_exp.hex (640-bit rows) and mac_meta.hex (counts).
"""
import random
from pathlib import Path

AW, PW = 40, 38
LIM = (1 << (AW - 1)) - 1
OUT = Path(__file__).resolve().parents[1] / "build" / "vec"


def rsr(x, s):
    if s == 0:
        return x
    s = min(s, 62)
    return (x + (1 << (s - 1))) >> s


def sat(x):
    return max(-LIM, min(LIM, x))


def wrap(x, n=PW):
    """two's-complement wrap to n bits (the RTL partial-sum register)"""
    return ((x + (1 << (n - 1))) & ((1 << n) - 1)) - (1 << (n - 1))


def s16(v):
    return ((v + 0x8000) & 0xFFFF) - 0x8000


class Op(dict):
    """One issue cycle; missing fields are 0."""


def idle():
    return Op()


# ------------------------------------------------------------------ cycle-accurate model
def simulate(cycles):
    acc = [[0] * 16 for _ in range(16)]
    psum = [0] * 8
    writes = {}                       # edge -> list of (row, cols{j: addend})
    outs = []
    for t, op in enumerate(cycles):
        # stage 2 compute happens one cycle after issue; order is issue order, so compute it now
        if op.get("v"):
            a = [s16(op["a"][0]), s16(op["a"][1])]
            b = [s16(x) for x in op["b"]]
            if op.get("outer"):
                prod = [a[0] * b[j] for j in range(16)]
                cols = {j: rsr(prod[j], op.get("shift", 0)) for j in range(16)}
                writes.setdefault(t + 2, []).append((op.get("sel", 0), cols))
            else:
                prod = [(a[i & 1]) * b[i] for i in range(16)]
                lane = [wrap(psum[k] + prod[2 * k] + prod[2 * k + 1]) for k in range(8)]
                if op.get("last"):
                    cols = {k: rsr(lane[k], op.get("shift", 0)) for k in range(8) if (op.get("lane", 0) >> k) & 1}
                    writes.setdefault(t + 2, []).append((op.get("sel", 0), cols))
                    psum = [0] * 8
                else:
                    psum = lane
        # edge t: drain samples the array; every write reads the pre-edge array; as in the RTL's always
        # block, a later assignment wins: clr, then init, then accumulate
        if op.get("drain"):
            outs.append(list(acc[op["dsel"]]))
        old = [list(r) for r in acc]
        if op.get("clr"):
            acc = [[0] * 16 for _ in range(16)]
        if op.get("init"):
            acc[op["isel"]] = list(op["idata"])
        for row, cols in writes.pop(t, []):
            for j, v in cols.items():
                acc[row][j] = sat(old[row][j] + v)
    assert not writes, "pipeline not flushed"
    return outs


def pack(op):
    w = 0
    f = [(op.get("v", 0), 1), (op.get("outer", 0), 1), (op.get("last", 0), 1),
         (op.get("sel", 0), 4), (op.get("shift", 0), 6), (op.get("lane", 0), 8),
         (op.get("init", 0), 1), (op.get("isel", 0), 4), (op.get("clr", 0), 1),
         (op.get("drain", 0), 1), (op.get("dsel", 0), 4)]
    pos = 0
    for val, n in f:
        w |= (val & ((1 << n) - 1)) << pos
        pos += n
    assert pos == 32
    a = op.get("a", [0, 0])
    w |= (a[0] & 0xFFFF) << 32 | (a[1] & 0xFFFF) << 48
    for j, x in enumerate(op.get("b", [0] * 16)):
        w |= (x & 0xFFFF) << (64 + 16 * j)
    for j, x in enumerate(op.get("idata", [0] * 16)):
        w |= (x & ((1 << AW) - 1)) << (320 + AW * j)
    return w


def drain_rows(rows):
    return [Op(drain=1, dsel=r) for r in rows]


# ------------------------------------------------------------------ scenarios
def scen_a(rng):
    """mode 1: 16 rows x 48 cols, 3 tiles with their own shift, bias init, 8 lanes, mask some lanes."""
    W = [[rng.randint(-32768, 32767) for _ in range(48)] for _ in range(16)]
    X = [[rng.randint(-128, 127) for _ in range(48)] for _ in range(8)]       # 8-bit activations
    sh = [3, 0, 7]
    bias = [rng.randint(-(1 << 30), 1 << 30) for _ in range(16)]
    lane = 0b11011111                                                         # lane 5 masked
    cyc = [Op(clr=1)]
    cyc += [Op(init=1, isel=r, idata=[bias[r]] * 8 + [0] * 8) for r in range(16)]
    for t in range(3):
        for r in range(16):
            for c in range(0, 16, 2):
                cc = 16 * t + c
                b = []
                for l in range(8):
                    b += [X[l][cc], X[l][cc + 1]]
                cyc.append(Op(v=1, a=[W[r][cc], W[r][cc + 1]], b=b, sel=r, shift=sh[t],
                              lane=lane, last=int(c == 14)))
    cyc += [idle()] * 2
    cyc += drain_rows(range(16))
    # direct formula
    exp = []
    for r in range(16):
        row = []
        for l in range(8):
            if not (lane >> l) & 1:
                row.append(bias[r])
                continue
            v = bias[r]
            for t in range(3):
                v = sat(v + rsr(sum(W[r][16 * t + c] * X[l][16 * t + c] for c in range(16)), sh[t]))
            row.append(v)
        exp.append(row + [0] * 8)
    return cyc, exp


def scen_b(rng):
    """mode 2: d_in = W^T d, tiles of rows 0..31 x cols 0..15, issued column-wise (W[r][c], W[r+1][c])."""
    W = [[rng.randint(-32768, 32767) for _ in range(16)] for _ in range(32)]
    D = [[rng.randint(-32768, 32767) for _ in range(32)] for _ in range(8)]   # 16-bit deltas
    sh = [12, 9]
    cyc = [Op(clr=1)]
    for t in range(2):
        for c in range(16):
            for r in range(0, 16, 2):
                rr = 16 * t + r
                b = []
                for l in range(8):
                    b += [D[l][rr], D[l][rr + 1]]
                cyc.append(Op(v=1, a=[W[rr][c], W[rr + 1][c]], b=b, sel=c, shift=sh[t],
                              lane=0xFF, last=int(r == 14)))
    cyc += [idle()] * 2
    cyc += drain_rows(range(16))
    exp = []
    for c in range(16):
        row = []
        for l in range(8):
            v = 0
            for t in range(2):
                v = sat(v + rsr(sum(W[16 * t + r][c] * D[l][16 * t + r] for r in range(16)), sh[t]))
            row.append(v)
        exp.append(row + [0] * 8)
    return cyc, exp


def scen_c(rng):
    """mode 3: one dW tile over 40 records, a random shift per record; checked against the formula."""
    cyc = [Op(clr=1)]
    exp = [[0] * 16 for _ in range(16)]
    for _ in range(40):
        d = [rng.randint(-32768, 32767) for _ in range(16)]
        x = [rng.randint(-32768, 32767) for _ in range(16)]
        s = rng.randint(0, 24)
        for r in range(16):
            cyc.append(Op(v=1, outer=1, a=[d[r], rng.randint(-32768, 32767)], b=x, sel=r, shift=s))
            for j in range(16):
                exp[r][j] = sat(exp[r][j] + rsr(d[r] * x[j], s))
    cyc += [idle()] * 2
    cyc += drain_rows(range(16))
    return cyc, exp


def scen_d(rng):
    """mode 3 extremes; accumulators preloaded near the 40-bit limits so they saturate both ways."""
    cyc = [Op(clr=1)]
    cyc += [Op(init=1, isel=r, idata=[(LIM - (1 << 29)) * (1 if (r + j) % 2 else -1) for j in range(16)])
            for r in range(16)]
    ext = [32767, -32768, -32767, 1, -1, 0, 32767, -32768] * 2
    for rec in range(12):
        s = [0, 0, 0, 62, 63, 1, 0, 0, 2, 0, 0, 0][rec]
        for r in range(16):
            cyc.append(Op(v=1, outer=1, a=[ext[(r + rec) % 16], 0], b=ext[rec % 16:] + ext[:rec % 16], sel=r, shift=s))
    cyc += [idle()] * 2
    cyc += drain_rows(range(16))
    return cyc


def scen_e(rng):
    """random DOT and OUTER traffic with idle cycles, inits and drains at any time."""
    cyc = [Op(clr=1)]
    for _ in range(600):
        p = rng.random()
        if p < 0.15:
            cyc.append(idle())
            continue
        op = Op(v=1, outer=int(rng.random() < 0.5), sel=rng.randint(0, 15),
                shift=rng.choice([0, 1, 5, 17, 33, 61, 63]), lane=rng.randint(0, 255), last=int(rng.random() < 0.3),
                a=[rng.randint(-32768, 32767) for _ in range(2)], b=[rng.randint(-32768, 32767) for _ in range(16)])
        if rng.random() < 0.2:
            op.update(drain=1, dsel=rng.randint(0, 15))
        if rng.random() < 0.03:
            op.update(init=1, isel=rng.randint(0, 15),
                      idata=[rng.randint(-LIM, LIM) for _ in range(16)])
        cyc.append(op)
    cyc.append(Op(v=1, last=1, lane=0xFF, sel=3, a=[0, 0], b=[0] * 16))     # flush any open DOT partial
    cyc += [idle()] * 3
    cyc += drain_rows(range(16))
    return cyc


def main():
    rng = random.Random(3)
    a_cyc, a_exp = scen_a(rng)
    b_cyc, b_exp = scen_b(rng)
    c_cyc, c_exp = scen_c(rng)
    cyc = (a_cyc + [idle()] * 3 + b_cyc + [idle()] * 3 + c_cyc + [idle()] * 3 + scen_d(rng) + [idle()] * 3
           + scen_e(rng) + [idle()] * 2)
    outs = simulate(cyc)
    assert outs[:16] == a_exp, "model != formula (mode 1)"
    assert outs[16:32] == b_exp, "model != formula (mode 2)"
    assert outs[32:48] == c_exp, "model != formula (mode 3)"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mac_stim.hex").write_text("".join(f"{pack(op):0256x}\n" for op in cyc))
    m = (1 << AW) - 1
    (OUT / "mac_exp.hex").write_text("".join(
        "".join(f"{v & m:010x}" for v in reversed(row)) + "\n" for row in outs))
    (OUT / "mac_meta.hex").write_text(f"{len(cyc):08x}\n{len(outs):08x}\n")
    nsat = sum(abs(v) == LIM for row in outs for v in row)
    print(f"mac vectors: {len(cyc)} cycles, {len(outs)} drained rows, {nsat} saturated values")


if __name__ == "__main__":
    main()
