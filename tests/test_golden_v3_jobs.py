"""The job lists must match the golden_v3 functions bit for bit (hardware report G14)."""
import torch

import neurons.hw.golden_v3 as g
import neurons.hw.golden_v3_jobs as J
from test_golden_v3 import _rand_float_params, _infer_record

T = lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731


def test_infer_list_matches_function():
    for seed in range(3):
        P = g.quantize_params(_rand_float_params(30 + seed))
        gen = torch.Generator().manual_seed(40 + seed)
        a = torch.randint(-16384, 16385, (6,), generator=gen)
        om = torch.randint(-8000, 8000, (15,), generator=gen)
        c = (torch.randint(-30000, 30000, (1, 128), generator=gen), T([[-15]]))
        for flags in (0, 1, 2, 3):
            ref = torch.zeros(60, dtype=torch.int64)
            ref[5:50] = _infer_record(flags, a, om, -12, c)
            got, before = ref.clone(), ref.clone()
            g.infer(ref, 5, P)
            J.run_infer(got, 5, P)
            assert torch.equal(ref, got), (seed, flags)
            assert not torch.equal(got, before)                # the command did write


def test_refresh_list_matches_function():
    P = g.quantize_params(_rand_float_params(50))
    gen = torch.Generator().manual_seed(51)
    img = torch.zeros(3000, dtype=torch.int64)
    bi, bx, bo = 10, 300, 600
    for l in range(8):
        for i in range(4):
            o = bi + 7 * (4 * l + i)
            img[o:o + 1] = g.pack16(T([[-12, 0, 0, 0]]))[0]
            img[o + 1:o + 5] = g.pack16(torch.cat([torch.randint(-8000, 8000, (15,), generator=gen), T([0])]))
            img[o + 5:o + 7] = g.pack16(torch.cat([torch.randint(-16384, 16385, (6,), generator=gen), T([0, 0])]))
    for l in range(8):
        if l == 2:
            g._write_state(img, bx + 33 * l, torch.zeros(128, dtype=torch.int64), g.ZERO_EXP)
        else:
            g._write_state(img, bx + 33 * l, torch.randint(-30000, 30000, (128,), generator=gen), -15)
    ref, got = img.clone(), img.clone()
    g.refresh(ref, bi, bx, bo, P)
    J.run_refresh(got, bi, bx, bo, P)
    assert torch.equal(ref, got) and not torch.equal(got, img)


def test_train_a_list_matches_function():
    import math
    from test_golden_v3 import _rand_window
    P = g.quantize_params(_rand_float_params(60))
    win = _rand_window(61)
    bases = {"W": 0, "OPT": 46000, "SACT": 93000, "SDLT": 174000, "TIN": 254000}
    img = torch.zeros(256000, dtype=torch.int64)
    g.write_w(img, bases["W"], P)
    g.write_train_in(img, bases["TIN"], win)
    regs = {"K_OBS": g.sf16(2 / (15 * float(win["w"].sum()) / 16)), "K_REW": g.sf16(2 / 192)}
    ref, got = img.clone(), img.clone()
    r1, r2 = g.Rng(77), g.Rng(77)
    g.train_a_cmd(ref, bases, regs, r1)
    J.run_train_a(got, bases, regs, r2)
    assert r1.ctr == r2.ctr
    for name, lo, hi in (("SACT", 93000, 174000), ("SDLT", 174000, 254000)):
        d = (ref[lo:hi] != got[lo:hi]).nonzero()
        assert d.numel() == 0, (name, d[:5].flatten().tolist())
    assert torch.equal(ref, got)


def test_train_b_list_matches_function():
    import math
    from test_golden_v3 import _rand_window
    P = g.quantize_params(_rand_float_params(62))
    win = _rand_window(63)
    bases = {"W": 0, "OPT": 46000, "SACT": 93000, "SDLT": 174000, "TIN": 254000}
    img = torch.zeros(256000, dtype=torch.int64)
    g.write_w(img, bases["W"], P)
    g.write_opt(img, bases["OPT"], g.Opt())
    g.write_train_in(img, bases["TIN"], win)
    regs = {"K_OBS": g.sf16(2 / (15 * float(win["w"].sum()) / 16)), "K_REW": g.sf16(2 / 192),
            "CLIP": (16384, -14), "ALPHA": g.sf16(1e-3 * math.sqrt(0.001) / 0.1), "LRWD": g.sf16(1e-7)}
    g.train_a_cmd(img, bases, regs, g.Rng(5))
    for step in range(2):                                   # the second update starts from nonzero m, v
        ref, got = img.clone(), img.clone()
        r1, r2 = g.Rng(1000 + step), g.Rng(1000 + step)
        o1 = g.train_b_cmd(ref, bases, regs, r1)
        core = J.run_train_b(got, bases, regs, r2)
        assert r1.ctr == r2.ctr and o1["GNORM"] == core.gnorm and o1["c"] == core.regs["C"]
        d = (ref != got).nonzero().flatten()
        assert d.numel() == 0, d[:8].tolist()
        assert not torch.equal(got, img)
        img = got
