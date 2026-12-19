#!/usr/bin/env python3
"""Integer model of the vector unit wm3_vec as the RTL computes it: per pass, per lane, per element, plain
Python ints, in the RTL's order (a pass runs in groups of 4 elements: reads, lane pipeline, writes).
`check()` runs it on the captured passes of gen_vec_vectors.py and compares with the golden results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import neurons.hw.golden_v3 as g  # noqa: E402
import neurons.hw.v3_steps as S  # noqa: E402

VEC = Path(__file__).resolve().parents[1] / "build" / "vec"
OPS = S.OPS
M40 = (1 << 40) - 1
LIM40 = (1 << 39) - 1


def sx(v, w):
    v &= (1 << w) - 1
    return v - (1 << w) if v >> (w - 1) else v


def rsr(x, s):
    s = max(0, min(s, 62))
    return x if s == 0 else (x + (1 << (s - 1))) >> s


def sat(x, bits):
    lim = (1 << (bits - 1)) - 1
    return max(-lim, min(lim, x))


def bitlen(x):
    return abs(x).bit_length()


def arx(x):
    L, R = (x >> 16) & 0xFFFF, x & 0xFFFF
    for k in g.ARX_KEYS:
        L = ((((L >> 7) | (L << 9)) & 0xFFFF) + R) & 0xFFFF ^ k
        R = (((R << 2) | (R >> 14)) & 0xFFFF) ^ L
    return (L << 16) | R


def pwl_tanh(x):
    x = max(-16384, min(16384, x))
    uu = x + 16384
    i = min(uu >> 10, 31)
    f = uu - (i << 10)
    t0, t1 = g.TANH_T[i], g.TANH_T[i + 1]
    y = t0 + rsr((t1 - t0) * f, 10)
    return y, (0 if abs(x) >= 16384 else (t1 - t0) << 2)


def lane_op(P, A, ea, B, eb, i, lane, E):
    """One element: returns (d, ed, d2, ed2)."""
    op = P["op"]
    if op in ("ADD", "SUB"):
        e = max(ea, eb)
        bb = -B if op == "SUB" else B
        return sat(rsr(A, e - ea) + rsr(bb, e - eb), 40), e, 0, 0
    if op == "ADDF":
        w1, w2 = P["k"], P["ke"]
        bb = -B if P["sto"] else B
        ec = max(ea, eb)
        wc = w1 if ea >= eb else w2
        if w1 != w2 and ea == eb:
            wc = max(w1, w2)
        e = max(min(ea, eb), ec - max(0, 39 - wc))

        def sh(m, ei):
            k = ei - e
            return m << min(k, 39) if k >= 0 else rsr(m, -k)
        return sat(sh(A, ea) + sh(bb, eb), 40), e, 0, 0
    if op == "MUL":
        return A * B, ea + eb, 0, 0
    if op == "MULK":
        return A * P["k"], ea + P["ke"], 0, 0
    if op == "SCALE":
        return A * P["regm"], ea + P["rege"], 0, 0
    if op == "MASK":
        return (A if B > 0 else 0), ea, 0, 0
    if op == "RELU":
        return max(A, 0), ea, 0, 0
    if op == "NEG":
        return (-A if i < P["len"] else 0), ea, 0, 0
    if op == "COPY":
        return A, ea, 0, 0
    if op == "ONE_MINUS":
        return 32768 - A, -15, 0, 0
    if op == "TO_Q12":
        k = ea + 12
        v = max(-(1 << 20), min(1 << 20, A)) << min(k, 20) if k >= 0 else rsr(A, -k)
        return max(-16384, min(16384, v)), -12, 0, 0
    if op == "TANH":
        y, s = pwl_tanh(A)
        return y, -14, s, -14
    if op == "SIGMOID":
        y, s = pwl_tanh(rsr(A, 1))
        return y + 16384, -15, s, -16
    if op == "CONST":
        return P["k"], P["ke"], 0, 0
    if op == "ROUND":
        k = E - ea
        if k >= 0:
            if P["sto"]:
                r = arx((P["ctr"] + 8 * i + lane) & 0xFFFFFFFF)
                v = (A + (r & ((1 << min(k, 32)) - 1))) >> min(k, 63)
            else:
                v = rsr(A, k)
        else:
            v = A << min(-k, 40)
        return sat(v, P["bits"]), E, 0, 0
    if op == "RSR":
        return rsr(A, P["k"]), ea + P["k"], 0, 0
    if op == "DEC":
        Ls = P["Tu"] - A
        return (0 if A == 255 else g.P8[Ls & 7]), (Ls >> 3) - 14, 0, 0
    if op == "ENC":
        r5 = arx((P["ctr"] + 8 * i + lane) & 0xFFFFFFFF) >> 27
        mc = max(A, 1)
        kb = bitlen(mc) - 1
        f6 = (mc >> (kb - 6) if kb >= 6 else mc << (6 - kb)) & 63
        Lv = (ea + kb) * 256 + g.LG64[f6]
        return (Lv + r5) >> 5, 0, int(A > 0), 0
    if op == "CODE":
        return (min(254, max(0, P["Tn"] - A)) if B != 0 else 255), 0, 0, 0
    if op == "MULN16":
        Ls = P["Tn"] - B
        return rsr(A * g.N16[Ls & 15], 8), ea - 6 - (Ls >> 4), 0, 0
    raise ValueError(op)


def unpack_hdr(h):
    fields = [("op", 8, 0), ("len", 9, 0), ("a", 12, 0), ("b", 12, 0), ("d", 12, 0), ("d2", 12, 0), ("ea", 4, 0),
              ("eb", 4, 0), ("ed", 4, 0), ("ed2", 4, 0), ("bits", 6, 0), ("sto", 1, 0), ("acc", 1, 0),
              ("k", 16, 1), ("ke", 8, 1), ("regm", 16, 1), ("rege", 16, 1), ("lane_en", 8, 0), ("Tu", 16, 1),
              ("Tn", 16, 1), ("ctr", 32, 0)]
    P, sh = {}, 0
    for n, w, s in fields:
        v = (h >> sh) & ((1 << w) - 1)
        P[n] = sx(v, w) if s else v
        sh += w
    for n, w, cnt in (("top", 24, 8), ("emin", 24, 8), ("efa", 16, 8), ("efb", 16, 8)):
        P[n] = [sx(h >> (sh + w * l), w) for l in range(cnt)]
        sh += w * cnt
    P["op"] = OPS[P["op"]]
    P["bsc"] = (h >> 1000) & 1
    P["d2v"] = (h >> 1001) & 1
    return P


def run_pass(P, mem):
    """mem: word -> [8 lane words]; modified in place. Returns (efd, efd2, top, emin, Tn, ctr)."""
    op, n = P["op"], P["len"]
    nd = P["k"] if op == "NEG" else (1 if op == "CONST" else n)
    top, emin, Tn = list(P["top"]), list(P["emin"]), P["Tn"]

    def rd(addr, i, l, efl):
        if addr < 2048:
            w = mem[(addr + i) >> 2][l]
            return sx(w >> (16 * ((addr + i) & 3)), 16), efl
        w = mem[512 + addr - 2048 + i][l]
        return sx(w, 40), (sx(w >> 40, 16) if efl is None else efl)

    def wr(addr, i, l, v, e, per_elem):
        if addr < 2048:
            wd = (addr + i) >> 2
            sh = 16 * ((addr + i) & 3)
            mem[wd][l] = (mem[wd][l] & ~(0xFFFF << sh)) | ((v & 0xFFFF) << sh)
        else:
            mem[512 + addr - 2048 + i][l] = (v & M40) | (((e & 0xFFFF) << 40) if per_elem else 0)

    ea_l = [None if P["ea"] == 15 else P["efa"][l] for l in range(8)]
    eb_l = [None if P["eb"] == 15 else P["efb"][l] for l in range(8)]
    en = [(P["lane_en"] >> l) & 1 for l in range(8)]
    if op == "MAX":
        for l in range(8):
            o = 0
            for i in range(n):
                o |= abs(rd(P["a"], i, l, ea_l[l])[0])
            t = ea_l[l] + bitlen(o)
            top[l], emin[l] = (max(top[l], t), min(emin[l], ea_l[l])) if P["acc"] else (t, ea_l[l])
        return None, None, top, emin, Tn, P["ctr"]
    if op == "MAXU":
        T, Em = -(1 << 20), 1 << 23
        for l in range(8):
            for i in range(n):
                m, e = rd(P["a"], i, l, ea_l[l])
                Em = min(Em, e)
                if m:
                    T = max(T, e + bitlen(m))
        return None, None, [T] * 8, [Em] * 8, Tn, P["ctr"]
    if op == "SQSUM":                           # NormAcc (H6.1): unit sum of squares over the enabled lanes
        sq = sum(rd(P["a"], i, l, ea_l[l])[0] ** 2 for l in range(8) if (P["lane_en"] >> l) & 1 for i in range(n))
        return [2 * ea_l[l] for l in range(8)], None, top, emin, Tn, P["ctr"], sq
    if op == "CODE":
        best = None
        for l in range(8):
            for i in range(n):
                if rd(P["b"], i, l, 0)[0] != 0:
                    v = rd(P["a"], i, l, 0)[0]
                    best = v if best is None else max(best, v)
        Tn = 0 if best is None else best
        P = dict(P, Tn=Tn)
    E = [max(emin[l], top[l] - (P["bits"] - 1)) for l in range(8)]
    efd, efd2 = [0] * 8, [0] * 8
    uses_b = op in ("ADD", "SUB", "MUL", "MASK", "ADDF", "MULN16", "CODE")
    for l in range(8):
        for i in range(nd):
            A, ea = rd(P["a"], i, l, ea_l[l]) if (op != "CONST" and i < n) else (0, ea_l[l] or 0)
            B, eb = rd(P["b"], 0 if P["bsc"] else i, l, eb_l[l]) if uses_b else (0, 0)
            d, ed, d2, ed2 = lane_op(P, A, ea, B, eb, i, l, E[l])
            if en[l]:
                wr(P["d"], i, l, d, ed, P["ed"] == 15)
                if P["d2v"]:
                    wr(P["d2"], i, l, d2, ed2, P["ed2"] == 15)
            efd[l], efd2[l] = ed, ed2
    ctr = P["ctr"]
    if (op == "ROUND" and P["sto"]) or op == "ENC":
        ctr = (ctr + 8 * n) & 0xFFFFFFFF
    return efd, efd2, top, emin, Tn, ctr


def check():
    meta = [int(x, 16) for x in (VEC / "vec_meta.hex").read_text().split()]
    H1 = [int(x, 16) for x in (VEC / "vec_hdr.hex").read_text().split()]
    H2 = [int(x, 16) for x in (VEC / "vec_hdr2.hex").read_text().split()]
    WI = [int(x, 16) for x in (VEC / "vec_win.hex").read_text().split()]
    WO = [int(x, 16) for x in (VEC / "vec_wout.hex").read_text().split()]
    unw = lambda x: (x & 1023, [(x >> (10 + 64 * l)) & ((1 << 64) - 1) for l in range(8)])  # noqa: E731
    bad = 0
    for p in range(meta[0]):
        P = unpack_hdr(H1[p])
        h2 = H2[p]
        sh = 0
        efd = [sx(h2 >> (16 * l), 16) for l in range(8)]
        efd2 = [sx(h2 >> (128 + 16 * l), 16) for l in range(8)]
        sh = 256
        top2 = [sx(h2 >> (sh + 24 * l), 24) for l in range(8)]
        emin2 = [sx(h2 >> (sh + 192 + 24 * l), 24) for l in range(8)]
        sh += 384
        tn2 = sx(h2 >> sh, 16)
        ctr2 = (h2 >> (sh + 16)) & 0xFFFFFFFF
        wi0, nwi = (h2 >> (sh + 48)) & 0xFFFFFF, (h2 >> (sh + 72)) & 0xFFFF
        wo0, nwo = (h2 >> (sh + 88)) & 0xFFFFFF, (h2 >> (sh + 112)) & 0xFFFF
        mem = dict(unw(x) for x in WI[wi0:wi0 + nwi])
        r = run_pass(P, mem)
        errs = []
        for x in WO[wo0:wo0 + nwo]:
            w, exp = unw(x)
            for l in range(8):
                if mem[w][l] != exp[l]:
                    errs.append(("word", w, l, hex(mem[w][l]), hex(exp[l])))
        en = [(P["lane_en"] >> l) & 1 for l in range(8)]
        if r[0] is not None and P["ed"] != 15:
            errs += [("efd", l, r[0][l], efd[l]) for l in range(8) if en[l] and r[0][l] != efd[l]]
        if r[1] is not None and P["ed2"] != 15 and P["d2v"]:
            errs += [("efd2", l, r[1][l], efd2[l]) for l in range(8) if en[l] and r[1][l] != efd2[l]]
        if r[2] != top2 or r[3] != emin2:
            errs.append(("top/emin", r[2], top2, r[3], emin2))
        if P["op"] == "SQSUM" and r[6] != (h2 >> 768) & ((1 << 48) - 1):
            errs.append(("sq", r[6], (h2 >> 768) & ((1 << 48) - 1)))
        if r[4] != tn2 or r[5] != ctr2:
            errs.append(("Tn/ctr", r[4], tn2, r[5], ctr2))
        if errs:
            bad += 1
            if bad <= 5:
                print(p, P["op"], errs[:3])
    print(f"model: {meta[0] - bad} of {meta[0]} passes match")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if check() else 1)
