"""The slot map of the step-table generator (hardware report H9, G17): every command fits the lane memory, and
the job lists run on a model of the real lane memory at the assigned addresses give bit-identical results."""
import pytest
import torch

import neurons.hw.v3_steps as S


@pytest.mark.parametrize("cmd", list(S.COMMANDS))
def test_fits_lane_memory(cmd):
    u = S.usage(S.allocate(cmd)[0])
    assert u["V"] <= S.N_VEC and u["S"] <= S.stg_limit(cmd) and u["E"] <= 16, u


@pytest.mark.parametrize("cmd", list(S.COMMANDS))
def test_lane_memory_model_is_bit_exact(cmd):
    for seed in (1, 2):
        ref_core, ref = S.run_command(cmd, None, seed)
        got_core, got = S.run_command(cmd, S.phys_mixin(cmd), seed)
        assert torch.equal(ref, got), (cmd, seed, (ref != got).nonzero()[:5].flatten().tolist())
        if getattr(ref_core, "rng", None) is not None:
            assert ref_core.rng.ctr == got_core.rng.ctr


def test_table_encodes_and_decodes():
    rows, starts = S.build_table()
    assert len(rows) < 512 and starts["INFER"] == 0
    for f, _ in rows:
        d = S.decode(S.encode(f))
        assert all(d[k] == v for k, v in f.items()), (f, d)
    kinds = [S.KINDS[f["kind"]] for f, _ in rows]
    assert kinds.count("END") == 4 and kinds.count("LOOP") == kinds.count("ENDLOOP") == 5
    for pc, (f, _) in enumerate(rows):                       # loops jump to their partner
        if S.KINDS[f["kind"]] == "LOOP":
            assert S.KINDS[rows[f["jmp"]][0]["kind"]] == "ENDLOOP" and rows[f["jmp"]][0]["jmp"] == pc + 1


def test_generated_rom_is_current():
    from pathlib import Path
    import tempfile
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as d:
        S.write_verilog(Path(d) / "rom.v")
        for a, b in (("rom.v", "wm3_step_rom.v"), ("wm3_step_defs.vh", "wm3_step_defs.vh")):
            assert (Path(d) / a).read_text() == (root / "rtl/v3/src/ctrl" / b).read_text(), \
                "run: python -m neurons.hw.v3_steps"
