#!/usr/bin/env python3
"""Test vectors for the address generators (rtl/v3/src/agen/), hardware report H8.

1. Runs the golden job lists and checks the reference streams of scripts/agen_model.py against them:
   every LOAD reads words that hold exactly the loaded values, every STORE writes exactly the bytes the golden
   job writes, every MATVEC tile stream holds the tensor's tiles, every GRADUNIT walk holds the gradient pairs
   of the golden weight_grad (with the same v_t skips), every UNITIO stream holds the unit's W, m and codes.
2. Writes the commands and expected streams for tb_agen.v (build/agen/), and the layout header
   src/agen/wm3_layout.vh (tensor shapes, field descriptors, gradient pairs) for the RTL.
"""
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import agen_model as A  # noqa: E402
import neurons.hw.golden_v3 as g  # noqa: E402
import neurons.hw.golden_v3_jobs as J  # noqa: E402
import neurons.hw.v3_steps as S  # noqa: E402

V3 = Path(__file__).resolve().parents[1]
OUT = V3 / "build" / "agen"
L = g.LAYOUT
BASE = {"INFER": {"IO": 5}, "REFRESH": {"RIN": 10, "RX0": 300, "ROUT": 600},
        "TRAIN_A": {"SACT": S.BASES["SACT"], "SDLT": S.BASES["SDLT"], "TIN": S.BASES["TIN"]}}
REGIONS = ["IO", "TIN", "SACT", "SDLT", "RIN", "RX0", "ROUT"]
CMDS = ["INFER", "REFRESH", "TRAIN_A", "TRAIN_B"]
FIDS = None


def f16(w, s):
    v = (int(w) >> (16 * s)) & 0xFFFF
    return v - 0x10000 if v & 0x8000 else v


# ------------------------------------------------------------------------------------------------ fields
class FieldCheck:
    CMD = None
    LOG = []

    def step(self, j, env):
        if isinstance(j, (J.Load, J.Store)):
            self.check_field(j, env)
        return super().step(j, env)

    def check_field(self, j, env):
        cmd, name, store = self.CMD, j.field_, isinstance(j, J.Store)
        en = [bool(x) for x in self.enabled(j)]
        var = env.get("t", env.get("i", 0))
        f = S.JOBROW[id(j)]
        slot = (f["a"] if store else f["d"]) >> 2
        d = A.field_desc(cmd, name)
        base = BASE[cmd][d["region"]]
        ent = A.gen_field(cmd, name, store, var, en, slot)
        if d["lanes"] == "lane0" and not en[0]:
            ent = []
        if not store:
            m, e = self.fields[name][0](self, env)
            for b in range(8):
                eb = [x for x in ent if x[7] == b]
                if not eb:
                    continue
                words = [int(self.img[base + x[5]]) for x in eb if x[0] == 0]
                ex = [x for x in eb if x[0] == 1]
                if name in ("v", "w", "r", "hdr"):
                    w0 = words[0]
                    if name == "w":
                        assert (f16(w0, 1) & 0xFF) == int(m[b, 0])
                    if name == "r":
                        assert f16(w0, 2) == int(m[b, 0])
                    if name == "v":
                        assert bool((f16(w0, 1) >> 15) & 1) == bool(self.flags["v"][b])
                    continue
                if name == "act_r_hat":
                    assert f16(words[0], 1) == int(m[b, 0]) and f16(words[0], 2) == int(e[b, 0])
                    continue
                vals = g.unpack16(torch.tensor(words))
                n = m.shape[1]
                assert torch.equal(vals[:n], m[b]), (cmd, name, b)
                if ex:
                    assert f16(self.img[base + ex[0][5]], ex[0][2]) == int(e[b, 0]), (cmd, name, b)
        else:
            m, e = self.get(j.src)
            masks = []
            keep = self.img
            for fill in (0, -1):
                self.img = torch.full_like(keep, fill)
                self.fields[name][1](self, env, m, e, torch.tensor(en))
                masks.append(self.img.clone())
            self.img = keep
            want = {}
            diff = (masks[0] ^ masks[1])
            for w in torch.nonzero((masks[0] != 0) | (masks[1] != -1)).reshape(-1).tolist():
                x = int(diff[w]) & ((1 << 64) - 1)
                be = sum(1 << k for k in range(8) if ((x >> (8 * k)) & 0xFF) == 0)
                if be:
                    want[w] = be
            got = {}
            for x in ent:
                got[base + x[5]] = got.get(base + x[5], 0) | x[4]
            assert got == want, (cmd, name, sorted(got.items())[:4], sorted(want.items())[:4])
        self.LOG.append((cmd, name, store, var, sum(1 << b for b in range(8) if en[b]), slot, ent, base))


def run_fields():
    log = []
    for cmd in ("INFER", "REFRESH", "TRAIN_A"):
        cls = type("FC" + cmd, (FieldCheck,), {"CMD": cmd, "LOG": []})
        S.run_command(cmd, cls)
        log += cls.LOG
    return log


# ------------------------------------------------------------------------------------------------ grad, unit, tile
def run_grad(img):
    bases = S.BASES
    recs, deltas, eg = g.read_records(img, bases)
    win = g.read_train_in(img, bases["TIN"])
    vbit = lambda b, t: (int(img[bases["TIN"] + b * A.TIN_LS + t * 7]) >> 31) & 1        # noqa: E731
    out = {}
    for u in range(len(L.units)):
        ti, R, C = L.units[u]
        name = g.TENSORS[ti][0]
        ent = A.gen_grad(u, vbit)
        rd = lambda e: int(img[bases[e[1]] + e[0][5]])                                    # noqa: E731
        assert f16(rd(ent[0]), ent[0][0][2]) == eg[name]
        pairs = g.grad_pairs(recs, deltas, name)
        exp = []
        for b in range(8):
            for d, x, ok in pairs:
                if ok[b]:
                    exp.append((b, d, x))
        k, n = 1, 0
        while k < len(ent):
            (kind, sub, sel, _, _, addr, _, b), reg = ent[k]
            if kind == 4:
                k += 1
                continue
            bb, d, x = exp[n]
            assert bb == b
            assert f16(rd(ent[k]), sel) == int(d[1][b, 0])
            k += 1
            dw = []
            while k < len(ent) and ent[k][0][0] == 0 and ent[k][0][1] == 0:
                dw.append(rd(ent[k]))
                k += 1
            dv = g._pad16(d[0][b:b + 1])[0]
            dv = torch.nn.functional.pad(dv, (0, max(0, 16 * (R + 1) - dv.shape[0])))[16 * R:16 * R + 16]
            got = g.unpack16(torch.tensor(dw))
            assert torch.equal(torch.nn.functional.pad(got, (0, 16 - got.shape[0])), dv), (u, b)
            if x is not None:
                if k < len(ent) and ent[k][0][0] == 1:
                    assert f16(rd(ent[k]), ent[k][0][2]) == int(x[1][b, 0])
                    k += 1
                xw = []
                while k < len(ent) and ent[k][0][0] == 0 and ent[k][0][1] == 1:
                    xw.append(rd(ent[k]))
                    k += 1
                got = g.unpack16(torch.tensor(xw))
                if name == "W_a":                                   # raw TRAIN_IN a; the data path rounds it
                    t = (ent[k - 1][0][5] - b * A.TIN_LS) // 7
                    assert torch.equal(got[:6], win["a"][t, b])
                else:
                    xv = torch.nn.functional.pad(x[0][b], (0, max(0, 16 * (C + 1) - x[0].shape[1])))[16 * C:16 * C + 16]
                    assert torch.equal(torch.nn.functional.pad(got, (0, 16 - got.shape[0])), xv), (u, b)
            n += 1
        assert n == len(exp), (u, n, len(exp))
        out[u] = ent
    return out


def run_units(img):
    P, O = g.read_w(img, S.BASES["W"]), g.read_opt(img, S.BASES["OPT"])
    bases = {"W": S.BASES["W"], "OPT": S.BASES["OPT"]}
    slots = (8, 16, 24)
    out = {}
    for u in range(len(L.units)):
        ent = A.gen_unit(u, False, slots)
        A.check_unit(img, bases, P, O, u, ent)
        out[u] = ent
    return out


def run_tiles(img, P0):
    out = {}
    for name, shp in g.TENSORS:
        if name.startswith("W_"):
            for mode2 in (False, True):
                ent = A.gen_tile(name, mode2)
                A.check_tile(img, S.BASES["W"], P0, name, mode2, ent)
                out[(name, mode2)] = ent
    return out


# ------------------------------------------------------------------------------------------------ layout header
ESRC = {"entry": 0, -14: 1, -4: 2, -12: 3, 0: 4, "e_obs": 5}
SPEC = {"none": 0, "infer_hdr": 1, "tin_v": 2, "tin_w": 3, "tin_r": 4, "act_r_hat": 5, "infer_o_hat": 6,
        "infer_r_hat": 7}


def data_desc(cmd, name):
    """What the load / store data path needs beyond the addresses (golden_v3_jobs field loaders and storers):
    esrc  where a load's exponent comes from (the exponent entry, a constant, or INFER's header field 1)
    nval  values of the field (a store writes zeros from min(nval, len) on; a load's values beyond are unused)
    spec  a special word format (header words, the 8-bit w, r in field 2, r_hat beside its exponent)"""
    d = A.field_desc(cmd, name)
    esrc, spec = ("entry" if d["exp"] is not None else 0), "none"
    if cmd == "INFER":
        nval = {"hdr": 4, "a": 6, "obs": 15, "c": 128, "o_hat": 15, "r_hat": 1}[name]
        esrc = {"hdr": 0, "a": -14, "obs": "e_obs", "c": "entry"}.get(name, 0)
        spec = {"hdr": "infer_hdr", "o_hat": "infer_o_hat", "r_hat": "infer_r_hat"}.get(name, "none")
    elif cmd == "REFRESH":
        nval = {"x0": 128, "obs": 15, "a": 6, "out": 128}[name]
        esrc = -14 if name == "a" else "entry"
    elif name in ("v", "w", "r", "obs", "obs1", "a"):
        nval = {"v": 1, "w": 1, "r": 1, "obs": 15, "obs1": 15, "a": 6}[name]
        esrc = {"v": 0, "w": -4, "r": -14, "a": -14}.get(name, "entry")
        spec = {"v": "tin_v", "w": "tin_w", "r": "tin_r"}.get(name, "none")
    elif name == "Eg":
        nval = 20
    elif name.startswith("dlt_"):
        nval = J.DLT_OFF[name[4:]][1]
    elif name in ("s8_next", "s8_tail"):
        nval = 128
    else:
        key = name[4:]
        nval = J.ACT_FIELDS[key][1]
        if key in ("a_r", "a_z", "a_n"):
            esrc = -12
        if key == "r_hat":                            # exponent in field 2 of the value's own word
            spec, esrc = "act_r_hat", "entry"
    return dict(esrc=ESRC[esrc], nval=nval, spec=SPEC[spec])


def write_vh(path):
    T = g.TENSORS
    lines = ["// Generated by rtl/v3/scripts/gen_agen_vectors.py from neurons/hw/golden_v3.py: do not edit.",
             "// SRAM layout constants, record field descriptors and the gradient pairs (spec 7.2, 7.3).",
             f"localparam [17:0] W_EXP_OFF = 18'd{L.w_exp_off};", f"localparam [17:0] W_ET_OFF = 18'd{L.w_et_off};",
             f"localparam [17:0] O_V0 = 18'd{L.o_m_off[-1]};", f"localparam [17:0] O_MEXP_OFF = 18'd{L.o_mexp_off};",
             f"localparam [17:0] O_TOP_OFF = 18'd{L.o_top_off};", f"localparam [17:0] EG_OFF = 18'd{g.DLT_REC * 192};",
             f"localparam [17:0] ACT_REC = 18'd{g.ACT_REC};", f"localparam [17:0] DLT_REC = 18'd{g.DLT_REC};",
             f"localparam [17:0] ACT_LS = 18'd{A.ACT_LS};", f"localparam [17:0] DLT_LS = 18'd{A.DLT_LS};",
             f"localparam [17:0] TIN_LS = 18'd{A.TIN_LS};", f"localparam [9:0] N_UNITS = 10'd{len(L.units)};", ""]

    def fn(name, width, arg, argw, cases, default=0):
        s = [f"function [{width - 1}:0] {name};", f"    input [{argw - 1}:0] {arg};", f"    begin", f"        case ({arg})"]
        s += [f"        {argw}'d{k}: {name} = {width}'d{v};" for k, v in cases]
        s += [f"        default: {name} = {width}'d{default};", "        endcase", "    end", "endfunction", ""]
        return s
    u0 = [(i, L.first[n]) for i, (n, _) in enumerate(T)] + [(len(T), len(L.units))]
    lines += fn("t_u0", 10, "f_ti", 5, u0)
    lines += fn("t_uoff", 18, "f_ti", 5, [(i, L.w_off[L.first[n]]) for i, (n, _) in enumerate(T)])
    lines += fn("t_omoff", 18, "f_ti", 5, [(i, L.o_m_off[L.first[n]]) for i, (n, _) in enumerate(T)])
    lines += fn("t_rb", 5, "f_ti", 5, [(i, L.grid[n][0]) for i, (n, _) in enumerate(T)])
    lines += fn("t_cb", 5, "f_ti", 5, [(i, L.grid[n][1]) for i, (n, _) in enumerate(T)])
    lines += fn("t_tile", 1, "f_ti", 5, [(i, int(len(s) == 2)) for i, (n, s) in enumerate(T)])
    lines += fn("t_bias", 5, "f_ti", 5, [(i, A.TI["b" + n[1:]]) for i, (n, _) in enumerate(T) if n.startswith("W_")])
    lines += fn("t_key", 5, "f_ti", 5, [(i, A.TI["W" + n[1:]]) for i, (n, _) in enumerate(T)])
    # field descriptors: {region 3, ls 14, rs 9, var 2, dt 1, off 17, nw 7, exp_v 1, exp_w 9, exp_f 2, exp_full 1,
    #                     lanes 2, tail 1, rec24 1, be 8}  (low bits first)
    FD = [("region", 3), ("ls", 14), ("rs", 9), ("var", 2), ("dt", 1), ("off", 17), ("nw", 7), ("exp_v", 1),
          ("exp_w", 9), ("exp_f", 2), ("exp_full", 1), ("lanes", 2), ("tail", 1), ("rec24", 1), ("be", 8),
          ("esrc", 3), ("nval", 9), ("spec", 3)]
    cases = []
    used = {}
    for cmd in ("INFER", "REFRESH", "TRAIN_A"):
        for name in FIDS[1:]:
            try:
                d = A.field_desc(cmd, name)
            except (KeyError, TypeError):
                continue
            v = dict(region=REGIONS.index(d["region"]), ls=d["ls"], rs=d["rs"],
                     var={None: 0, "t": 1, "i": 2}[d["var"]], dt=d["dt"], off=d["off"], nw=d["nw"],
                     exp_v=int(d["exp"] is not None), exp_w=d["exp"][0] if d["exp"] else 0,
                     exp_f=d["exp"][1] if d["exp"] else 0, exp_full=int(bool(d["exp"] and d["exp"][2])),
                     lanes={"en": 0, "lane0": 1, "one": 2}[d["lanes"]], tail=int(d["tail"]), rec24=int(d["rec24"]),
                     be=d["be"], **data_desc(cmd, name))
            x, sh = 0, 0
            for k, w in FD:
                assert 0 <= v[k] < (1 << w), (cmd, name, k, v[k])
                x |= v[k] << sh
                sh += w
            key = (CMDS.index(cmd) << 6) | FIDS.index(name)
            cases.append((key, x))
            used[(cmd, name)] = x
    lines.append(f"// field descriptor: {', '.join(f'{k} {w}' for k, w in FD)} (low bits first)")
    lines += fn("fdesc", sum(w for _, w in FD), "key", 8, cases)
    sh = 0
    for k, w in FD:
        lines.append(f"localparam integer FD_{k.upper()} = {sh}, FD_{k.upper()}_W = {w};")
        sh += w
    lines.append("")
    # gradient pairs: {valid 1, asm 1, didx 4, doff 9, dw 7, xreg 1 (0 SACT, 1 TIN), xoff 9, xnw 6, xexp_v 1, xexp_w 9,
    #                  xexp_f 2, xdt 1}
    GP = [("valid", 1), ("asm", 1), ("didx", 4), ("doff", 9), ("dw", 7), ("xreg", 1), ("xoff", 9), ("xnw", 6),
          ("xexp_v", 1), ("xexp_w", 9), ("xexp_f", 2), ("xdt", 1)]
    cases = []
    for key, prs in A.PAIRS.items():
        for p, (dn, (reg, xf, dt), asm) in enumerate(prs):
            off, nw, ex = A.input_desc(reg, xf)
            v = dict(valid=1, asm=int(asm), didx=A.DLT_IDX[dn], doff=J.DLT_OFF[dn][0], dw=dict(g.DLT_FIELDS)[dn],
                     xreg=int(reg == "TIN"), xoff=off, xnw=nw, xexp_v=int(ex is not None), xexp_w=ex[0] if ex else 0,
                     xexp_f=ex[1] if ex else 0, xdt=dt)
            x, sh = 0, 0
            for k, w in GP:
                x |= v[k] << sh
                sh += w
            cases.append(((A.TI[key] << 1) | p, x))
    lines.append(f"// gradient pair: {', '.join(f'{k} {w}' for k, w in GP)} (low bits first)")
    lines += fn("gpair", sum(w for _, w in GP), "key", 6, cases)
    sh = 0
    for k, w in GP:
        lines.append(f"localparam integer GP_{k.upper()} = {sh}, GP_{k.upper()}_W = {w};")
        sh += w
    Path(path).write_text("\n".join(lines) + "\n")
    return used


# ------------------------------------------------------------------------------------------------ vectors
def ent_word(e, last):
    kind, sub, sel, we, be, addr, laddr, lane = e
    x, sh = 0, 0
    for v, w in ((kind, 3), (sub, 2), (sel, 2), (we, 1), (be, 8), (addr, 18), (laddr, 10), (lane, 3), (last, 1)):
        x |= (int(v) & ((1 << w) - 1)) << sh
        sh += w
    return x


def main():
    global FIDS
    S.build_table()
    FIDS = S._field_ids()
    OUT.mkdir(parents=True, exist_ok=True)
    write_vh(V3 / "src" / "agen" / "wm3_layout.vh")
    fl = run_fields()
    _, img_a = S.run_command("TRAIN_A")
    P0 = S._params(1)
    tiles = run_tiles(img_a, P0)
    grads = run_grad(img_a)
    _, img_b = S.run_command("TRAIN_B")
    units = run_units(img_b)
    print(f"checked: {len(fl)} field transfers, {len(tiles)} tile streams, {len(grads)} grad walks, "
          f"{len(units)} unit I/O streams")
    # commands: {gen 3, a 5 (cmd / tensor), b 6 (field), store 1, var 5, en 8, slot 10, mode2 1, u 10, ti 5, R 5,
    #            C 5, slots 3 x 10, n_ent 20, ent0 24}
    C, E = [], []

    def cmd(gen, ents, **k):
        f = [(gen, 3), (k.get("a", 0), 5), (k.get("b", 0), 6), (k.get("store", 0), 1), (k.get("var", 0), 5),
             (k.get("en", 0), 8), (k.get("slot", 0), 10), (k.get("mode2", 0), 1), (k.get("u", 0), 10),
             (k.get("ti", 0), 5), (k.get("R", 0), 5), (k.get("C", 0), 5), (8, 10), (16, 10), (24, 10),
             (len(ents), 20), (len(E), 24)]
        x, sh = 0, 0
        for v, w in f:
            x |= (int(v) & ((1 << w) - 1)) << sh
            sh += w
        C.append(x)
        E.extend(ent_word(e, i == len(ents) - 1) for i, e in enumerate(ents))

    def absolute(ents, base):
        return [e[:5] + (base + e[5],) + e[6:] for e in ents]
    for cmd_, name, store, var, en, slot, ent, base in fl:
        if not ent:
            continue
        cmd(1, absolute(ent, base), a=CMDS.index(cmd_), b=FIDS.index(name), store=int(store), var=var, en=en,
            slot=slot)
    for (name, mode2), ent in tiles.items():
        cmd(0, absolute(ent, S.BASES["W"]), a=A.TI[name], mode2=int(mode2))
    rnd = random.Random(3)
    pick = sorted(set(list(range(0, len(L.units), 37)) + [L.first[n] for n, _ in g.TENSORS] + [801]))
    for u in pick:
        ti, R, Cc = L.units[u]
        cmd(2, [e[:5] + (S.BASES[r] + e[5],) + e[6:] for e, r in grads[u]], u=u, ti=ti, R=R, C=Cc)
    for u in pick:
        ti, R, Cc = L.units[u]
        store = rnd.random() < 0.5
        ent = A.gen_unit(u, store, (8, 16, 24))
        cmd(3, [e[:5] + (S.BASES[r] + e[5],) + e[6:] for e, r in ent], u=u, ti=ti, R=R, C=Cc, store=int(store))
    # the unit counter: u = 0 .. 801 -> (ti, R, C)
    cmd(4, [(0, 0, 0, 0, R, u, ti | (Cc << 5), 0) for u, (ti, R, Cc) in enumerate(L.units)])
    # TRAIN_IN headers for the v_t reads of GRADUNIT
    tin = [(S.BASES["TIN"] + w, int(img_a[S.BASES["TIN"] + w]) & ((1 << 64) - 1)) for w in range(8 * A.TIN_LS)]
    (OUT / "agen_cmd.hex").write_text("".join(f"{x:064x}\n" for x in C))
    (OUT / "agen_exp.hex").write_text("".join(f"{x:016x}\n" for x in E))
    (OUT / "agen_tin.hex").write_text("".join(f"{a:05x}{d:016x}\n" for a, d in tin))
    (OUT / "agen_meta.hex").write_text(f"{len(C):08x}\n{len(E):08x}\n{len(tin):08x}\n")
    print(f"agen vectors: {len(C)} commands, {len(E)} expected accesses")


if __name__ == "__main__":
    main()
