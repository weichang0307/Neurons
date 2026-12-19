"""Tests of the golden_v3 number primitives against exact rational references."""
import math
import random
from fractions import Fraction

import torch

from neurons.hw import golden_v3 as g

T = lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731


def _rhu(x: Fraction) -> int:
    """Round half up of an exact rational."""
    return math.floor(x + Fraction(1, 2))


def test_rsr_matches_round_half_up():
    rng = random.Random(1)
    for _ in range(5000):
        x = rng.randint(-(1 << 39), 1 << 39)
        s = rng.randint(0, 45)
        assert int(g.rsr(T([x]), s)[0]) == _rhu(Fraction(x, 1 << s))
        assert int(g.rsr(T([x]), T([s]))[0]) == _rhu(Fraction(x, 1 << s))
    assert int(g.rsr(T([(1 << 39) - 1]), 62)[0]) == 0 and int(g.rsr(T([-(1 << 39)]), 99)[0]) == 0


def test_round_bfp_nearest():
    rng = random.Random(2)
    for _ in range(2000):
        bits = rng.choice([8, 16])
        m = [rng.randint(-(1 << 39), 1 << 39) >> rng.randint(0, 39) for _ in range(16)]
        mo, eo = g.round_bfp(T([m]), T([[3]]), bits)
        s = max(0, max(abs(v) for v in m).bit_length() - (bits - 1))
        lim = (1 << (bits - 1)) - 1
        assert int(eo[0, 0]) == 3 + s
        assert [int(v) for v in mo[0]] == [max(-lim, min(lim, _rhu(Fraction(v, 1 << s)))) for v in m]


def test_round_bfp_stochastic_formula_and_bias():
    rng = random.Random(3)
    m = [rng.randint(-(1 << 30), 1 << 30) for _ in range(64)]
    r = [rng.getrandbits(32) for _ in range(64)]
    mo, eo = g.round_bfp(T([m]), T([[0]]), 16, T([r]))
    s = max(abs(v) for v in m).bit_length() - 15
    assert [int(v) for v in mo[0]] == [max(-32767, min(32767, (v + (q & ((1 << s) - 1))) >> s)) for v, q in zip(m, r)]
    # unbiased on average: E[(x + U) >> s] = x / 2**s
    x = torch.full((1, 200000), 12345, dtype=torch.int64)
    x[0, 0] = 1 << 20                                         # sets s = 21 - 15 = 6
    rr = torch.randint(0, 1 << 32, x.shape, dtype=torch.int64)
    mo, _ = g.round_bfp(x, T([[0]]), 16, rr)
    assert abs(mo[0, 1:].double().mean().item() - 12345 / 64) < 0.01


def test_sum2_lines_up_on_coarser_term():
    rng = random.Random(4)
    for _ in range(3000):
        m1, m2 = rng.randint(-(1 << 38), 1 << 38), rng.randint(-(1 << 31), 1 << 31)
        e1, e2 = rng.randint(-40, 10), rng.randint(-40, 10)
        mo, eo = g.sum2(T([[m1]]), T([[e1]]), T([[m2]]), T([[e2]]))
        e = max(e1, e2)
        ref = _rhu(Fraction(m1 * 2 ** e1) / 2 ** e) + _rhu(Fraction(m2 * 2 ** e2) / 2 ** e)
        lim = (1 << 39) - 1
        assert int(eo[0, 0]) == e and int(mo[0, 0]) == max(-lim, min(lim, ref))


def test_to_q12():
    for m, e, ref in [(3, -12, 3), (1, 0, 4096), (5, 2, 16384), (-7, 3, -16384), (3, -13, 2), (-3, -13, -1),
                      (1 << 30, 5, 16384), (12345, -20, _rhu(Fraction(12345, 256)))]:
        assert int(g.to_q12(T([m]), T([e]))[0]) == ref, (m, e)


def test_pwl_tanh_close_to_tanh_and_exact_at_knots():
    x = torch.arange(-4 * 4096, 4 * 4096 + 1, dtype=torch.int64)
    y, slope = g.pwl_tanh(x)
    err = (y.double() / 2 ** 14 - torch.tanh(x.double() / 4096)).abs().max().item()
    assert err < 0.0065                     # chord error of 0.25-wide segments: max|tanh"| h^2/8 = 0.006
    knots = torch.arange(0, 33) * 1024 - 4 * 4096
    assert torch.equal(g.pwl_tanh(knots)[0], torch.tensor(g.TANH_T))
    assert int(slope[0]) == 0 and int(slope[-1]) == 0 and int(slope[4 * 4096]) > 0
    s, _ = g.pwl_sigmoid(x)
    assert (s.double() / 2 ** 15 - torch.sigmoid(x.double() / 4096)).abs().max().item() < 0.0033   # half the tanh chord error


def test_lane_draw_numbering():
    keys = [0x1234, 0x5678, 0x9ABC, 0xDEF0, 0x1357, 0x2468]
    d = g.lane_draws(100, 5, keys)
    assert d.shape == (8, 5)
    for l in range(8):
        for k in range(5):
            assert int(d[l, k]) == int(g.arx32(T([100 + 8 * k + l]), keys)[0])


def test_fixed_round_keys():
    def h(x):
        x &= 0xFFFFFFFF; x ^= x >> 16; x = (x * 0x7FEB352D) & 0xFFFFFFFF; x ^= x >> 15
        x = (x * 0x846CA68B) & 0xFFFFFFFF; return x ^ (x >> 16)
    assert g.ARX_KEYS == [h(0x57A30000 + i) & 0xFFFF for i in range(6)]
    assert torch.equal(g.lane_draws(0, 3), g.lane_draws(0, 3, g.ARX_KEYS))


def test_layout_counts_match_spec():
    L = g.LAYOUT
    assert len(L.units) == 802
    assert L.w_off[-1] == 45688 and L.w_size == 45688 + 201 + 5
    assert L.o_size == 46090


def test_pack_roundtrip():
    v = torch.randint(-32768, 32768, (3, 16))
    assert torch.equal(g.unpack16(g.pack16(v)), v)
    b = torch.randint(-128, 128, (2, 32))
    assert torch.equal(g.unpack8(g.pack8(b), True), b)
    w = g.pack16(T([[1, -1, 0x1234, -32768]]))
    assert int(w[0]) & 0xFFFF == 1 and (int(w[0]) >> 16) & 0xFFFF == 0xFFFF


def test_w_region_roundtrip():
    L = g.LAYOUT
    m, e = {}, {}
    gen = torch.Generator().manual_seed(5)
    for name, shp in g.TENSORS:
        rb, cb = L.grid[name]
        full = torch.zeros(rb * 16, cb * 16 if len(shp) == 2 else 1, dtype=torch.int64)
        full[:shp[0], :(shp[1] if len(shp) == 2 else 1)] = torch.randint(-32767, 32768, (shp[0], shp[1] if len(shp) == 2 else 1), generator=gen)
        m[name] = full if len(shp) == 2 else full[:, 0]
        e[name] = torch.randint(-30, 5, (rb, cb), generator=gen)
    et = {name: int(e[name].max()) for name, _ in g.TENSORS}
    img = torch.zeros(L.w_size + 10, dtype=torch.int64)
    g.write_w(img, 7, g.Params(m, e, et))
    P = g.read_w(img, 7)
    for name, _ in g.TENSORS:
        assert torch.equal(P.m[name], m[name]) and torch.equal(P.e[name], e[name]) and P.et[name] == et[name]
    # tile (0, 1) of W_ih starts at word 64 of the tensor, row 0 holds columns 16..19 in its first word
    o = 7 + L.w_off[L.first["W_ih"] + 1]
    assert torch.equal(g.unpack16(img[o:o + 1]), m["W_ih"][0, 16:20])


def _matvec_ref(Wm, We, ET, xm, xe, transpose, bm=None, be=None):
    """Plain-integer reference of the MAC engine's matrix-vector product (one output at a time)."""
    rb, cb = len(We), len(We[0])
    out = []
    for l in range(len(xm)):
        g = xe[l] + ET
        row = []
        for o in range((cb if transpose else rb) * 16):
            ob, oi = divmod(o, 16)
            if bm is not None:
                k = be[ob] - g
                acc = max(-(2**39 - 1), min(2**39 - 1, bm[o] << min(k, 40))) if k >= 0 else _rhu(Fraction(bm[o], 1 << -k))
            else:
                acc = 0
            for t in range(rb if transpose else cb):
                R, C = (t, ob) if transpose else (ob, t)
                if transpose:
                    p = sum(Wm[R * 16 + r][C * 16 + oi] * xm[l][R * 16 + r] for r in range(16))
                else:
                    p = sum(Wm[R * 16 + oi][C * 16 + c] * xm[l][C * 16 + c] for c in range(16))
                s = ET - We[R][C]
                acc += 0 if s > 30 else _rhu(Fraction(p, 1 << s))
                acc = max(-(2**39 - 1), min(2**39 - 1, acc))
            row.append(acc)
        out.append(row)
    return out


def test_matvec_matches_reference_both_modes():
    gen = torch.Generator().manual_seed(6)
    rb, cb, lanes = 3, 2, 8
    Wm = torch.randint(-32767, 32768, (rb * 16, cb * 16), generator=gen)
    We = torch.tensor([[-15, -18], [-40, -16], [-15, -15]])          # one tile shifted out entirely (> 30)
    ET = int(We.max())
    bm = torch.randint(-32767, 32768, (rb * 16,), generator=gen)
    be = torch.tensor([-20, -3, -12])
    for transpose in (False, True):
        n_in = (rb if transpose else cb) * 16
        xm = torch.randint(-127, 128, (lanes, n_in), generator=gen)
        xe = torch.randint(-12, -2, (lanes, 1), generator=gen)
        kw = {} if transpose else {"bm": bm, "be": be}
        acc, gg = g.matvec(Wm, We, ET, xm, xe, transpose, **kw)
        ref = _matvec_ref(Wm.tolist(), We.tolist(), ET, xm.tolist(), xe[:, 0].tolist(), transpose,
                          *( (None, None) if transpose else (bm.tolist(), be.tolist()) ))
        assert acc.tolist() == ref, transpose
        assert torch.equal(gg, xe + ET)


def test_matvec_exact_when_no_shift():
    W = torch.randint(-100, 100, (32, 48))
    x = torch.randint(-100, 100, (8, 48))
    acc, _ = g.matvec(W, torch.zeros(2, 3, dtype=torch.int64), 0, x, torch.zeros(8, 1, dtype=torch.int64))
    assert torch.equal(acc, x @ W.t())
    accT, _ = g.matvec(W, torch.zeros(2, 3, dtype=torch.int64), 0, x[:, :32], torch.zeros(8, 1, dtype=torch.int64), True)
    assert torch.equal(accT, x[:, :32] @ W)


def _rand_float_params(seed=7):
    gen = torch.Generator().manual_seed(seed)
    fp = {}
    for name, shp in g.TENSORS:
        fan = shp[1] if len(shp) == 2 else 128
        fp[name] = (torch.rand(shp, generator=gen, dtype=torch.float64) * 2 - 1) / math.sqrt(fan)
    return fp


def _deq(P, name, shp):
    rb, cb = g.LAYOUT.grid[name]
    if len(shp) == 2:
        sc = torch.exp2(P.e[name].double()).repeat_interleave(16, 0).repeat_interleave(16, 1)
        return (P.m[name].double() * sc)[:shp[0], :shp[1]]
    return (P.m[name].double() * torch.exp2(P.e[name].double()).reshape(-1).repeat_interleave(16))[:shp[0]]


def test_quantize_params_unit_exponents():
    fp = _rand_float_params()
    P = g.quantize_params(fp)
    for name, shp in g.TENSORS:
        assert P.m[name].abs().max() <= 32767
        assert (_deq(P, name, shp) - fp[name]).abs().max() <= torch.exp2(P.e[name].double()).max() / 2 + 1e-12
        assert P.et[name] == int(P.e[name].max())


def test_evolve_and_heads_close_to_float():
    fp = _rand_float_params()
    P = g.quantize_params(fp)
    W = {n: _deq(P, n, s) for n, s in g.TENSORS}
    gen = torch.Generator().manual_seed(8)
    c = (torch.rand(8, 128, generator=gen, dtype=torch.float64) * 2 - 1) * 0.8
    a = torch.rand(8, 6, generator=gen, dtype=torch.float64) * 2 - 1
    cq = g.round_bfp(torch.round(c * 2 ** 20).to(torch.int64), torch.full((8, 1), -20), 16)
    aq = torch.round(a * 2 ** 14).to(torch.int64)
    ev = g.evolve(P, cq, aq)
    # float reference on the same quantized inputs and weights
    cf = cq[0].double() * torch.exp2(cq[1].double())
    af = aq.double() / 2 ** 14
    u = torch.relu(af @ W["W_a"].t() + W["b_a"])
    gi = u @ W["W_ih"].t() + W["b_ih"]
    gh = cf @ W["W_hh"].t() + W["b_hh"]
    r = torch.sigmoid((gi[:, :128] + gh[:, :128]).clamp(-4, 4))
    z = torch.sigmoid((gi[:, 128:256] + gh[:, 128:256]).clamp(-4, 4))
    n = torch.tanh((gi[:, 256:] + r * gh[:, 256:]).clamp(-4, 4))
    x = (1 - z) * n + z * cf
    xg = ev["x"][0].double() * torch.exp2(ev["x"][1].double())
    assert (xg - x).abs().max().item() < 0.05
    hd = g.heads(P, ev["x"])
    m = torch.relu(x @ W["W_d1"].t() + W["b_d1"])
    o = m @ W["W_d2"].t() + W["b_d2"]
    og = hd["o_hat"][0].double() * torch.exp2(hd["o_hat"][1].double())
    assert (og - o).abs().max().item() < 0.05 * max(1.0, o.abs().max().item())


def test_round_parts_single_rounding():
    s = (T([[1000, -3000]]), T([[-10]]))          # values  0.98, -2.93
    o = (T([[5]]), T([[0]]))                      # 5
    one = (T([[1]]), T([[0]]))
    m, E = g.round_parts([s, o, one], 8)
    # largest top bit: 5 -> bitlen 3 at e=0 -> 3; s: bitlen(3000)=12 at -10 -> 2. E = 3 - 7 = -4
    assert int(E) == -4
    assert m.tolist() == [[g.rsr(T(1000), 6).item(), g.rsr(T(-3000), 6).item(), 80, 16]]
    # one part only: the same as round_bfp
    r = torch.randint(-40000, 40000, (8, 20))
    e = torch.randint(-20, 0, (8, 1))
    m1, E1 = g.round_parts([(r, e)], 8)
    m2, E2 = g.round_bfp(r, e, 8)
    assert torch.equal(m1, m2) and torch.equal(E1, E2)


def test_assimilate_close_to_float():
    fp = _rand_float_params(9)
    P = g.quantize_params(fp)
    W = {n: _deq(P, n, s) for n, s in g.TENSORS}
    gen = torch.Generator().manual_seed(10)
    x = g.round_bfp(torch.round((torch.rand(8, 128, generator=gen, dtype=torch.float64) * 2 - 1) * 2 ** 14)
                    .to(torch.int64), torch.full((8, 1), -14), 16)
    ob = (torch.round((torch.rand(8, 15, generator=gen, dtype=torch.float64) * 4 - 2) * 2 ** 12).to(torch.int64),
          torch.full((8, 1), -12))
    out = g.assimilate(P, x, ob)
    xf = x[0].double() * torch.exp2(x[1].double())
    of = ob[0].double() / 2 ** 12
    h = torch.relu(xf @ W["W_d1"].t() + W["b_d1"])
    p = h @ W["W_d2"].t() + W["b_d2"]
    q = torch.cat([xf, of, of - p, torch.ones(8, 1, dtype=torch.float64)], 1)
    k1 = torch.relu(q @ W["W_u1"].t() + W["b_u1"])
    k2 = torch.relu(k1 @ W["W_u2"].t() + W["b_u2"])
    c = xf + k2 @ W["W_u3"].t() + W["b_u3"]
    cg = out["c"][0].double() * torch.exp2(out["c"][1].double())
    assert (cg - c).abs().max().item() < 0.05 * max(1.0, c.abs().max().item())


def _infer_record(flags, a14, obs_m, e_obs, c):
    rec = torch.zeros(45, dtype=torch.int64)
    rec[0:1] = g.pack16(T([[flags, e_obs, 0, 0]]))[0]
    rec[1:3] = g.pack16(torch.cat([a14, a14.new_zeros(2)]))
    rec[3:7] = g.pack16(torch.cat([obs_m, obs_m.new_zeros(1)]))
    rec[7:8] = g.pack16(T([[int(c[1]), 0, 0, 0]]))[0]
    rec[8:40] = g.pack16(c[0][0])
    return rec


def test_infer_matches_composition():
    P = g.quantize_params(_rand_float_params(11))
    gen = torch.Generator().manual_seed(12)
    a = torch.randint(-16384, 16385, (6,), generator=gen)
    om = torch.randint(-8000, 8000, (15,), generator=gen)
    c = (torch.randint(-30000, 30000, (1, 128), generator=gen), T([[-15]]))
    for flags in (0, 1, 2, 3):
        img = torch.zeros(60, dtype=torch.int64)
        img[5:50] = _infer_record(flags, a, om, -12, c)
        g.infer(img, 5, P)
        x = g.zero_state(1) if flags & 2 else g.evolve(P, c, a[None])["x"]
        want = g.assimilate(P, x, (om[None], T([[-12]])))["c"] if flags & 1 else x
        got = g.unpack16(img[13:45])[None], g.unpack16(img[12:13])[:1][None]
        assert torch.equal(got[0], want[0]) and int(got[1]) == int(want[1]), flags
        if flags & 2:
            assert int(img[45:50].abs().sum()) == 0          # heads not written when first
        else:
            hd = g.heads(P, x)
            assert torch.equal(g.unpack16(img[46:50])[:15], hd["o_hat"][0][0])
            assert g.unpack16(img[45:46]).tolist() == [int(hd["o_hat"][1]), int(hd["r_hat"][0]), int(hd["r_hat"][1]), 0]


def test_zero_state_keeps_delta():
    P = g.quantize_params(_rand_float_params(13))
    om = torch.randint(-8000, 8000, (1, 15))
    asm = g.assimilate(P, g.zero_state(1), (om, T([[-12]])))
    dacc, dg = g._lin(P, "W_u3", "b_u3", *asm["k2"])
    assert torch.equal(asm["c"][0], g.round_bfp(dacc, dg, 16)[0])


def _rand_window(seed):
    gen = torch.Generator().manual_seed(seed)
    win = {"o_m": torch.randint(-6000, 6000, (25, 8, 15), generator=gen), "o_e": torch.full((25, 8, 1), -12),
           "a": torch.randint(-16384, 16385, (24, 8, 6), generator=gen), "v": torch.ones(24, 8, dtype=torch.int64),
           "w": torch.full((24, 8), 16), "r": torch.randint(-8000, 8000, (24, 8), generator=gen)}
    for b in range(8):
        b0 = 4 + b % 5
        win["v"][b0:b0 + 12, b] = 0
        win["w"][b0 - 1:b0 + 11, b] = 40
    return win


def _float_ref_grads(P, win, k_obs, k_rew):
    """Float64 forward + autograd on the dequantized weights: grads of the loss w.r.t. every state s_t."""
    W = {n: _deq(P, n, s) for n, s in g.TENSORS}
    s = torch.zeros(8, 128, dtype=torch.float64, requires_grad=True)
    states, loss = [s], 0
    for t in range(24):
        o = win["o_m"][t].double() / 4096
        h = torch.relu(s @ W["W_d1"].t() + W["b_d1"])
        p = h @ W["W_d2"].t() + W["b_d2"]
        q = torch.cat([s, o, o - p, torch.ones(8, 1, dtype=torch.float64)], 1)
        k1 = torch.relu(q @ W["W_u1"].t() + W["b_u1"])
        k2 = torch.relu(k1 @ W["W_u2"].t() + W["b_u2"])
        ca = s + k2 @ W["W_u3"].t() + W["b_u3"]
        vt = win["v"][t].double()[:, None]
        c = vt * ca + (1 - vt) * s
        u = torch.relu(win["a"][t].double() / 16384 @ W["W_a"].t() + W["b_a"])
        gi = u @ W["W_ih"].t() + W["b_ih"]
        gh = c @ W["W_hh"].t() + W["b_hh"]
        r = torch.sigmoid((gi[:, :128] + gh[:, :128]).clamp(-4, 4))
        z = torch.sigmoid((gi[:, 128:256] + gh[:, 128:256]).clamp(-4, 4))
        n = torch.tanh((gi[:, 256:] + r * gh[:, 256:]).clamp(-4, 4))
        s = (1 - z) * n + z * c
        s.retain_grad()
        states.append(s)
        m = torch.relu(s @ W["W_d1"].t() + W["b_d1"])
        oh = m @ W["W_d2"].t() + W["b_d2"]
        j = torch.relu(s @ W["W_r1"].t() + W["b_r1"])
        rh = j @ W["W_r2"].t() + W["b_r2"]
        wt = win["w"][t].double()[:, None] / 16
        loss = loss + k_obs / 2 * (wt * (oh - win["o_m"][t + 1].double() / 4096) ** 2).sum() \
            + k_rew / 2 * ((rh[:, 0] - win["r"][t].double() / 16384) ** 2).sum()
    states[0].retain_grad()
    loss.backward()
    return [st.grad for st in states]


def test_train_a_backward_close_to_float():
    P = g.quantize_params(_rand_float_params(14))
    win = _rand_window(15)
    ko, kr = 2 / (15 * float(win["w"].sum()) / 16), 2 / (8 * 24)
    recs = g.train_forward(P, win)
    rng = g.Rng(123)
    deltas = g.train_backward(P, rng, recs, win, g.sf16(ko), g.sf16(kr))
    assert rng.ctr == 123 + 8 * 24 * (15 + 1 + 128 + 64 + 128 + 384 + 384 + 128 + 128 + 128 + 128 + 16 + 128)
    # (1) every delta equals the spec 4.3.4 formulas evaluated in float on the golden's own forward values
    W = {n: _deq(P, n, sh) for n, sh in g.TENSORS}
    F = lambda x: x[0].double() * torch.exp2(x[1].double())
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    for t in (23, 9, 0):
        R, D = recs[t], deltas[t]
        ds = ((F(D["d_o"]) @ W["W_d2"]) * (R["hd"]["m"][0] > 0)) @ W["W_d1"] \
            + ((F(D["d_r"]) @ W["W_r2"]) * (R["hd"]["j"][0] > 0)) @ W["W_r1"]
        if t < 23:
            ds = ds + F(deltas[t + 1]["ds_t"])
        assert rel(F(D["ds"]), ds) < 1e-3
        ds = F(D["ds"])
        z, slz = g.pwl_sigmoid(R["ev"]["a_z"]); r, slr = g.pwl_sigmoid(R["ev"]["a_r"]); n, sln = g.pwl_tanh(R["ev"]["a_n"])
        z, r, n = z.double() / 2 ** 15, r.double() / 2 ** 15, n.double() / 2 ** 14
        gn = ds * (1 - z) * sln.double() / 2 ** 14
        gz = ds * (F(R["c"]) - n) * slz.double() / 2 ** 16
        gr = gn * F(R["ev"]["eta"]) * slr.double() / 2 ** 16
        dgi, dgh = torch.cat([gr, gz, gn], 1), torch.cat([gr, gz, gn * r], 1)
        assert rel(F(D["dgi"]), dgi) < 1e-3 and rel(F(D["dgh"]), dgh) < 1e-3
        dc = ds * z + dgh @ W["W_hh"]
        assert rel(F(D["dc"]), dc) < 1e-3
        assert rel(F(D["du"]), (dgi @ W["W_ih"]) * (R["ev"]["u"][0] > 0)) < 1e-3
        A = R["asm"]
        dk2 = (dc @ W["W_u3"]) * (A["k2"][0] > 0)
        dk1 = (dk2 @ W["W_u2"]) * (A["k1"][0] > 0)
        dq = dk1 @ W["W_u1"]
        dh = (-dq[:, 143:158] @ W["W_d2"]) * (A["h"][0] > 0)
        v = R["v"].double()[:, None]
        dst = v * (dc + dq[:, :128] + dh @ W["W_d1"]) + (1 - v) * dc
        assert rel(F(D["ds_t"]), dst) < 1e-3
    # (2) the total delta_s_{t+1} is near the float64 autograd gradient (8-bit activations and their ReLU
    #     masks make the forward differ, so the bound is loose)
    ref = _float_ref_grads(P, win, ko, kr)
    for t in range(24):
        assert rel(F(deltas[t]["ds"]), ref[t + 1]) < 0.25, t


def test_weight_grads_close_to_autograd():
    P = g.quantize_params(_rand_float_params(16))
    win = _rand_window(17)
    ko, kr = 2 / (15 * float(win["w"].sum()) / 16), 2 / (8 * 24)
    recs = g.train_forward(P, win)
    deltas = g.train_backward(P, g.Rng(5), recs, win, g.sf16(ko), g.sf16(kr))
    F = lambda x: x[0].double() * torch.exp2(x[1].double())
    for name in ("W_hh", "W_u1", "b_d2", "W_a", "W_r2"):
        m, e, Eg = g.weight_grad(recs, deltas, name)
        rb, cb = g.LAYOUT.grid[name]
        shp = dict(g.TENSORS)[name]
        sc = torch.exp2(e.double()).repeat_interleave(16, 0)
        sc = sc.repeat_interleave(16, 1) if len(shp) == 2 else sc[:, 0]
        got = (m.double() * sc)
        # float reference from the same records: sum of delta * input^T
        ref = torch.zeros_like(got)
        for d, x, ok in g.grad_pairs(recs, deltas, name):
            dd = F(d) * ok.double()[:, None]
            dd = torch.nn.functional.pad(dd, (0, rb * 16 - dd.shape[1]))
            if x is None:
                ref += dd.sum(0)
            else:
                xx = torch.nn.functional.pad(F(x), (0, got.shape[1] - x[0].shape[1]))
                ref += dd.t() @ xx
        assert ((got - ref).norm() / ref.norm()).item() < 1e-3, name


def test_sum_fine_keeps_small_terms():
    # m - (1-b1) m with g = 0: the finer grid keeps 0.1 m exactly
    m, e = g.sum_fine(T([5]), T([0]), 8, -T([5 * 6554]), T([-16]), 21)
    assert int(m) == 5 * 65536 - 5 * 6554 and int(e) == -16
    # a 16-bit coarser term is shifted left by at most 23
    m, e = g.sum_fine(T([20000]), T([0]), 16, -T([3000]), T([-40]), 32)
    assert int(e) == -23 and int(m) == (20000 << 23) - g.rsr(T([3000]), 17).item()
    # a wide coarser product: cap 39 - 29 = 10
    m, e = g.sum_fine(T([3]), T([-30]), 24, T([1 << 28]), T([0]), 29)
    assert int(e) == -10 and int(m) == (1 << 38) + g.rsr(T([3]), 20).item()


def test_grad_norm_exact():
    gen = torch.Generator().manual_seed(18)
    G = {}
    tot = Fraction(0)
    for name, shp in g.TENSORS:
        rb, cb = g.LAYOUT.grid[name]
        full = (rb * 16, cb * 16) if len(shp) == 2 else (rb * 16,)
        m = torch.randint(-32767, 32768, full, generator=gen)
        e = torch.randint(-40, -20, (rb, cb), generator=gen)
        G[name] = (m, e)
        for i in range(rb):
            for j in range(cb):
                u = g._unit_view(m, i, j)
                tot += Fraction(int((u * u).sum())) * Fraction(2) ** (2 * int(e[i, j]))
    gn, c, norm = g.grad_norm_clip(G, (16384, -14))
    assert abs(float(norm) / math.sqrt(float(tot)) - 1) < 1e-9
    cv = c[0] * 2.0 ** c[1]
    assert abs(cv - min(1, 1 / float(norm))) <= 2.0 ** c[1] / 2 + 1e-300


def test_adamw_unit_tracks_float_adamw():
    gen = torch.Generator().manual_seed(19)
    n, lr, wd = 256, 3e-4, 1e-4
    w0 = (torch.rand(n, generator=gen, dtype=torch.float64) - 0.5) * 0.2
    wm, we = g.round_bfp(torch.round(w0 * 2 ** 18).to(torch.int64)[None], T([[-18]]), 16)
    w = (wm[0], int(we))
    m, code, Tt = (torch.zeros(n, dtype=torch.int64), 0), torch.full((n,), 255), 0
    wf, mf, vf = w[0].double() * 2.0 ** w[1], torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)
    rng = g.Rng(7)
    lrwd = g.frac16(Fraction(lr * wd))
    for k in range(1, 61):
        gf = torch.randn(n, generator=gen, dtype=torch.float64) * 1e-3 + 2e-4
        gq = g.round_bfp(torch.round(gf * 2 ** 26).to(torch.int64)[None], T([[-26]]), 16)
        gq = (gq[0][0], int(gq[1]))
        gfq = gq[0].double() * 2.0 ** gq[1]
        alpha = g.frac16(Fraction(lr * math.sqrt(1 - 0.999 ** k) / (1 - 0.9 ** k)))
        r = g.adamw_unit(rng, gq, w, m, code, Tt, (16384, -14), alpha, lrwd)
        w, m, code, Tt = r["w"], r["m"], r["code"], r["T"]
        mf = 0.9 * mf + 0.1 * gfq
        vf = 0.999 * vf + 0.001 * gfq ** 2
        wf = wf - lr * math.sqrt(1 - 0.999 ** k) / (1 - 0.9 ** k) * mf / vf.sqrt() - lr * wd * wf
    wq = w[0].double() * 2.0 ** w[1]
    w0q = wm[0].double() * 2.0 ** int(we)
    moved_f, moved_q = wf - w0q, wq - w0q
    assert ((moved_q - moved_f).norm() / moved_f.norm()).item() < 0.1
    assert rng.ctr == 7 + 60 * 4 * 256


def test_small_gradients_get_nonzero_v():
    g_ = torch.tensor([30000, 1, -1, 2, 0, -5] + [0] * 10)
    r = g.adamw_unit(g.Rng(0), (g_, -30), (torch.zeros(16, dtype=torch.int64), -20),
                     (torch.zeros(16, dtype=torch.int64), 0), torch.full((16,), 255), 0,
                     (16384, -14), (16384, -24), (0, 0))
    assert ((r["code"] == 255) == (g_ == 0)).all()


def test_one_update_steps_are_adam_sized():
    P = g.quantize_params(_rand_float_params(20))
    W0 = {n: _deq(P, n, s).clone() for n, s in g.TENSORS}
    win = _rand_window(21)
    ko, kr = 2 / (15 * float(win["w"].sum()) / 16), 2 / (8 * 24)
    rng = g.Rng(1)
    recs = g.train_forward(P, win)
    deltas = g.train_backward(P, rng, recs, win, g.sf16(ko), g.sf16(kr))
    lr = 1e-3
    regs = {"CLIP": (16384, -14), "ALPHA": g.frac16(Fraction(lr * math.sqrt(1 - 0.999) / 0.1)),
            "LRWD": g.frac16(Fraction(lr * 1e-4))}
    g.train_b(P, g.Opt(), rng, recs, deltas, regs)
    d = torch.cat([(_deq(P, n, s) - W0[n]).abs().reshape(-1) for n, s in g.TENSORS])
    assert 0.5 * lr < d.mean().item() < 2 * lr
    assert (d > 10 * lr).double().mean().item() < 0.005


def test_refresh_matches_composition():
    P = g.quantize_params(_rand_float_params(22))
    gen = torch.Generator().manual_seed(23)
    om = torch.randint(-8000, 8000, (8, 4, 15), generator=gen)
    a = torch.randint(-16384, 16385, (8, 4, 6), generator=gen)
    img = torch.zeros(3000, dtype=torch.int64)
    bi, bx, bo = 10, 300, 600
    for l in range(8):
        for i in range(4):
            o = bi + 7 * (4 * l + i)
            img[o:o + 1] = g.pack16(T([[-12, 0, 0, 0]]))[0]
            img[o + 1:o + 5] = g.pack16(torch.cat([om[l, i], T([0])]))
            img[o + 5:o + 7] = g.pack16(torch.cat([a[l, i], T([0, 0])]))
    x0 = (torch.randint(-30000, 30000, (8, 128), generator=gen), torch.full((8, 1), -15))
    x0[0][3] = 0; x0[1][3] = g.ZERO_EXP                       # lane 3 starts a new episode
    for l in range(8):
        g._write_state(img, bx + 33 * l, x0[0][l], int(x0[1][l]))
    g.refresh(img, bi, bx, bo, P)
    x = x0
    for i in range(4):
        x = g.assimilate(P, x, (om[:, i], torch.full((8, 1), -12)))["c"]
        for l in range(8):
            m, e = g._read_state(img, bo + 33 * (4 * l + i))
            assert torch.equal(m, x[0][l]) and int(e) == int(x[1][l])
        x = g.evolve(P, x, a[:, i])["x"]
    for l in range(8):
        m, e = g._read_state(img, bx + 33 * l)
        assert torch.equal(m, x[0][l]) and int(e) == int(x[1][l])


def test_opt_and_train_in_roundtrip():
    gen = torch.Generator().manual_seed(24)
    O = g.Opt()
    for n, _ in g.TENSORS:
        O.m[n] = torch.randint(-127, 128, O.m[n].shape, generator=gen)
        O.code[n] = torch.randint(0, 256, O.code[n].shape, generator=gen)
        O.me[n] = torch.randint(-40, 0, O.me[n].shape, generator=gen)
        O.T[n] = torch.randint(-300, 0, O.T[n].shape, generator=gen)
    img = torch.zeros(g.LAYOUT.o_size + 3, dtype=torch.int64)
    g.write_opt(img, 3, O)
    R = g.read_opt(img, 3)
    for n, _ in g.TENSORS:
        for a, b in ((R.m, O.m), (R.code, O.code), (R.me, O.me), (R.T, O.T)):
            assert torch.equal(a[n], b[n]), n
    win = _rand_window(25)
    img = torch.zeros(1400, dtype=torch.int64)
    g.write_train_in(img, 0, win)
    W2 = g.read_train_in(img, 0)
    for k in win:
        assert torch.equal(W2[k], win[k]), k


def test_train_commands_on_memory_image():
    P = g.quantize_params(_rand_float_params(26))
    win = _rand_window(27)
    bases = {"W": 0, "OPT": 46000, "SACT": 93000, "SDLT": 174000, "TIN": 254000}
    img = torch.zeros(256000, dtype=torch.int64)
    g.write_w(img, bases["W"], P)
    g.write_opt(img, bases["OPT"], g.Opt())
    g.write_train_in(img, bases["TIN"], win)
    regs = {"K_OBS": g.sf16(2 / (15 * float(win["w"].sum()) / 16)), "K_REW": g.sf16(2 / 192),
            "CLIP": (16384, -14), "ALPHA": g.sf16(3e-4 * math.sqrt(0.001) / 0.1), "LRWD": g.sf16(3e-8)}
    recs, deltas = g.train_a_cmd(img, bases, regs, g.Rng(9))
    # SCR_ACT and SCR_DELTA hold the record values
    b, t = 5, 17
    o = bases["SACT"] + g.ACT_WIN * b + g.ACT_REC * t
    assert torch.equal(g.unpack16(img[o + 171:o + 203]), recs[t]["c"][0][b])
    o = bases["SDLT"] + g.DLT_REC * (24 * b + t)
    assert torch.equal(g.unpack16(img[o + 3 + 4 + 1 + 32 + 16:o + 3 + 4 + 1 + 32 + 16 + 96]), deltas[t]["dgi"][0][b])
    rng = g.Rng(100)
    out = g.train_b_cmd(img, bases, regs, rng)
    P2 = g.read_w(img, bases["W"])
    P3 = g.quantize_params(_rand_float_params(26))
    g.train_b(P3, g.Opt(), g.Rng(100), recs, deltas, regs)
    for n, _ in g.TENSORS:
        assert torch.equal(P2.m[n], P3.m[n]) and torch.equal(P2.e[n], P3.e[n]) and P2.et[n] == P3.et[n]
    assert out["GNORM"][0] <= 32767


def test_train_b_from_memory_records():
    P = g.quantize_params(_rand_float_params(28))
    win = _rand_window(29)
    bases = {"W": 0, "OPT": 46000, "SACT": 93000, "SDLT": 174000, "TIN": 254000}
    img = torch.full((256000,), 12345, dtype=torch.int64)          # stale memory everywhere
    g.write_w(img, bases["W"], P)
    g.write_opt(img, bases["OPT"], g.Opt())
    g.write_train_in(img, bases["TIN"], win)
    regs = {"K_OBS": g.sf16(2 / (15 * float(win["w"].sum()) / 16)), "K_REW": g.sf16(2 / 192),
            "CLIP": (16384, -14), "ALPHA": g.sf16(3e-4 * math.sqrt(0.001) / 0.1), "LRWD": g.sf16(3e-8)}
    recs, deltas = g.train_a_cmd(img, bases, regs, g.Rng(9))
    r2, d2, eg = g.read_records(img, bases)
    for n, _ in g.TENSORS:
        a = g.weight_grad(recs, deltas, n)
        b = g.weight_grad(r2, d2, n, eg[n])
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2], n


def test_train_b_fast_is_identical():
    import copy
    P = g.quantize_params(_rand_float_params(30))
    win = _rand_window(31)
    ko, kr = 2 / (15 * float(win["w"].sum()) / 16), 2 / (8 * 24)
    regs = {"CLIP": (16384, -14), "ALPHA": g.sf16(1e-3 * math.sqrt(0.001) / 0.1), "LRWD": g.sf16(1e-7)}
    O = g.Opt()
    for step in range(2):
        recs = g.train_forward(P, win)
        deltas = g.train_backward(P, g.Rng(3 + step), recs, win, g.sf16(ko), g.sf16(kr))
        P2, O2 = copy.deepcopy(P), copy.deepcopy(O)
        r1, r2 = g.Rng(500 + step), g.Rng(500 + step)
        g.train_b(P, O, r1, recs, deltas, regs)
        g.train_b_fast(P2, O2, r2, recs, deltas, regs)
        assert r1.ctr == r2.ctr
        for n, _ in g.TENSORS:
            assert torch.equal(P.m[n], P2.m[n]) and torch.equal(P.e[n], P2.e[n]) and P.et[n] == P2.et[n], n
            assert torch.equal(O.m[n], O2.m[n]) and torch.equal(O.me[n], O2.me[n]), n
            assert torch.equal(O.code[n], O2.code[n]) and torch.equal(O.T[n], O2.T[n]), n
