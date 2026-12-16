# WM-chip v2: architecture spec (draft 1, 2026-12-10)

Hardware architecture for the frozen algorithm. Sources, in priority order:
1. golden model code: `neurons/hw/golden.py`, `neurons/hw/golden_train.py` (bit-exact reference);
2. [wm_chip_golden_v2.md](wm_chip_golden_v2.md);
3. [wm_chip_algorithm_v2.md](wm_chip_algorithm_v2.md);
4. the software session's design brief (2026-12-10).

This document owns timing, parallelism, SRAM, scheduling and the host protocol. It must never change a value
the golden model computes.

Target: 65 nm, 200 MHz, a single clock domain (plus the host link clock).

## 1. Top level

```
              host bus (AXI4-Lite slave, 32-bit registers + FIFOs; see wm_chip_io_v2.md)
                         │
                ┌────────┴─────────┐
                │ command decoder  │──► microcode sequencer (32 KB store, loops, address generators)
                └────────┬─────────┘                 │ controls everything below
    ┌────────────────────┼─────────────────────────────────────────────────────┐
    │  SRAM banks: W | m | code | gradbuf | ckpt | step cache | deltas | stage | scratch
    │        │                                     │
    │  ┌─────▼──────────────┐   ┌──────────────────▼─────┐   ┌────────────────┐
    │  │ matrix engine      │──►│ requant / reduce unit  │──►│ elementwise    │
    │  │ 16 weight × 8 lane │   │ vector max, LOD, shift,│   │ unit (32 elem/ │
    │  │ INT16×16 → 40 b    │   │ round (nearest / SR)   │   │ cycle) + LUTs  │
    │  └────────────────────┘   └────────────────────────┘   └────────────────┘
    │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐
    │  │ RNG (4 str.) │  │ planner unit │  │ optimizer    │  │ scalar SFU    │
    │  │ counter hash │  │ top-E, w, μ/σ│  │ pipeline     │  │ isqrt, div    │
    │  └──────────────┘  └──────────────┘  └──────────────┘  └───────────────┘
    └──────────────────────────────────────────────────────────────────────────┘
```

## 2. Matrix engine

- **128 MACs:** 16 weight lanes (output rows) × 8 batch lanes (trajectories or windows).
  - Multiplier: INT16 weight × 16-bit activation (8-bit activations are sign-extended).
  - Accumulator: 40-bit, saturating (never saturates in the golden runs).
- **Mode F (W·x):** each cycle reads one 16-element column slice of W (16 rows, input k) and broadcasts
  x_b[k] to the 8 lanes. An M×K layer takes ⌈M/16⌉·K cycles for 8 lanes.
- **Mode B (Wᵀ·δ):** the same array with the weight slice read as a row slice (row i, columns k..k+15)
  and δ_b[i] broadcast. Same cycle count.
- **Mode G (Σ_b δ'_b ⊗ x_b):** MAC(i, j) accumulates over b = 0..7 in 8 cycles. The 16 weight lanes take
  16 columns j (x_b[j]) and the 8 batch lanes take 8 rows i (δ_b[i]), so each tile is 8 rows × 16 columns:
  exactly 8 gradient-buffer blocks (one exponent per 16-element block), each rounded as soon as it completes.
  An M×K layer takes M·K/16 cycles, and the output is 16 results per cycle. Lanes are pre-shifted to
  e_r = max_b(e_δ,b + e_x,b) − 4 by a barrel shifter on the δ input (golden §8).
- **Weight layout:** 16×16 tiles in 16 SRAM banks with a diagonal skew, so a tile row and a tile column are
  both one conflict-free read of 16 words. This serves modes F and B without a transposed copy.
- **Exactness:** each 40-bit output is exact. The bias is aligned and added in the requant unit (golden §4).

## 3. Requant / reduce unit

Block FP needs the **whole vector** before rounding: the exponent comes from max |m| over the vector.
Matrix outputs are written to an **accumulator scratch** (384 rows × 8 lanes × 40 bit = 15 KB SRAM).
A second sweep then:
1. reads the vector max (already tracked while writing, one comparator per lane);
2. applies the leading-one detect → shift → round (nearest or stochastic) → saturate;
3. writes 8- or 16-bit mantissas plus one exponent per vector.

Throughput is 16 elements per cycle. This adds ⌈M/16⌉ cycles per layer, which is small next to K.

## 4. Elementwise unit

- **Width:** 32 elements per cycle (4 per lane).
- **Operations:** align/add/sub, multiply, ReLU and its mask, GRU gating, tanh/sigmoid via the 33-entry
  PWL table (value plus slope output for backward), and copy/concat with re-alignment.
- **Adders:** 64-bit. Golden `align` allows tops up to 60 bits.
- **Rounding:** the vector-max-then-round flow goes through the requant unit, the same as for matrix outputs.
- **Tables** (ROM): TANH_T 33, E2_T 65, P8 8, N16 16, LG64 64 entries, all ≤16 bits. About 0.4 KB.

## 5. RNG

- The golden hash32 is counter based. Draw i of a call = hash32(base + ctr + i), so any element can be
  generated in any order as long as its **row-major index** is used. The hardware generates draws in tile
  order with computed indices. No buffering is needed.
- **Streams 3–4 (backward, optimizer): Speck32-style ARX, 6 rounds** (golden `CFG["arx_streams"]`):
  L = (rotr16(L,7) + R) ^ k_i; R = rotl16(R,2) ^ L; output (L<<16)|R, with 6 key registers per stream.
  At 16 draws per cycle in mode G that is 96 16-bit adders in a 6-stage pipeline, against ≈32 32-bit
  multipliers for hash32 (resolved flag 1, §10).
- **Streams 1–2 (planner): hash32**, 1 draw per cycle, so 2 32-bit multipliers, shared.
- **Streams:** 1 planner noise, 2 elite pick, 3 backward, 4 optimizer. Each has its own base and ctr register.
- **Grouped passes:** the stream-3 ctr is saved at TRAIN start and restored at every pass. Rows outside the
  current group advance the index without drawing.

## 6. Planner unit

Per iteration, for N = 64 or 128 (8 trajectories at a time through the matrix engine):
- **noise:** Irwin–Hall(4) from 4 draws (stream 1) → ε (Q12) → acts (Q14), computed on the fly.
  The acts are **not stored**: they are regenerated from the RNG index when the elite refit needs them.
- **returns:** Q16 accumulators, one per lane, with γ^h constants in a 9-entry register table.
- **top E:** stable descending insertion list, E ≤ 32, 48-bit entries (R, index). Each return is inserted as
  its lane finishes, hidden behind the rollouts.
- **refit:** μ_R, var, isqrt (scalar SFU); z = −((R_max − R)·2^11)/sd needs **one reciprocal per iteration**,
  then multiplies; exp via E2_T; S = Σw, 2^40/S (one divide); weighted mean/std over E × 8 × 6 values;
  isqrt per (h, a) = 48 isqrt per iteration (scalar SFU, ~40 cycles each).
- **elite pick (training):** cumsum compare against (u32·S) >> 32 (stream 2).
- **Cycles:** ≈6.8K MAC cycles per imagined step per 8 lanes (act_proj, W_ih, W_hh, reward), ×1.25 for
  elementwise work. Totals per plan: **≈8 ms at N=64, ≈17 ms at N=128**, inside the 50 ms control period.

## 7. Scalar SFU

Serial units, low rate:
- **isqrt:** up to 96-bit operand, 1 result bit per cycle;
- **divide:** 2^40/S and similar, restoring, ~48 cycles.

Users:
- planner: ~50 isqrt + 2 divides per iteration;
- TRAIN: the exact clip factor ‖g‖ (one isqrt plus one divide per group) and α_t (one isqrt plus one divide
  per group);
- the latent normalizer every 20 updates (128 isqrt).

The clip and α_t scalars are computed **on chip**, not by the host. That avoids a host round trip per update.

## 8. Optimizer pipeline

- **Streaming:** 16 weights per cycle. Per weight it reads g, m, code and W and writes m, code and W.
- **Per-tensor exponents** (W, m) and the log8 top T need the tensor max before any element is rounded.
  The microcode therefore runs **4 sweeps per tensor**:
  1. exact m → max_m;
  2. round m (SR) + v/L_s → T;
  3. write code, exact W → max_W;
  4. round W (SR).

  Each sweep recomputes from the stored operands. RNG indices are reused, so the values are identical to
  the golden model's single pass.
- **Cost:** 4 × 197K / 16 ≈ 50K cycles ≈ 0.25 ms per update. Negligible.
- **Then:** the V-target EMA (2 sweeps) and the latent-normalizer statistics.

## 9. Memory

Bytes per item; KB = 1024 B. These replace the earlier `storage_budget.py` estimates, now that the formats are
final and Dobs = 15.

| Bank | Contents | Size |
|---|---|---:|
| W | 196,881 trained params, INT16 + per-tensor exponents | 385 KB |
| V target | 16,641 × INT16 | 33 KB |
| m | INT8 per weight | 192 KB |
| code | log8 √v per weight | 192 KB |
| **gradbuf** | 16-bit per weight (rows padded to a multiple of 16) + 1 exponent per 16-element block (≈12.4K) | 130–397 KB |
| ckpt | x⁺_t, 8 windows × 48 steps × 128 × 16 bit (also the z_t for V) | 96 KB |
| step cache | one step × 8 lanes of everything backward needs (layer inputs, masks, slopes, gates) | 32 KB |
| deltas | δ vectors in flight, 8 lanes | 16 KB |
| acc scratch | 384 × 8 × 40 bit (§3) | 15 KB |
| stage | TRAIN batch: obs 8×49×15, act 8×49×6, rew 8×49, double-buffered | 36 KB |
| planner | returns, top-E list, mean/std, 8 trajectory states | 4 KB |
| microcode + tables + regs | | 34 KB |

| Gradient scheme | gradbuf | **Total** | Area at 0.12 MB/mm² | TRAIN pause per episode |
|---|---:|---:|---:|---:|
| **G=1, full buffer (baseline)** | 387 KB | **≈1.40 MB** | ≈11.7 mm² | **≈1.8 s** |
| G=2, exact norm (4 passes) | 208 KB | ≈1.23 MB | ≈10.2 mm² | ≈4.9 s |
| G=4, exact norm (8 passes) | 130 KB | ≈1.15 MB | ≈9.6 mm² | ≈8.4 s |

Pause = 125 updates. Per update at G=1: forward 11.2K MAC cycles per step × (forward + recompute + Wᵀδ + Wgrad)
× 1.3 for elementwise work × 48 steps ≈ 2.8M cycles, plus V training ≈0.12M and the optimizer ≈0.05M
→ ≈15 ms at 200 MHz. The acting time per episode is 12.5 s (250 steps at 20 Hz).

**Decision for this draft: G=1 (full buffer).**
- It is the simplest control: one backward pass, no RNG counter restore, and the schedule is the golden model's.
- It is the fastest: 1.8 s pause, against 8.4 s at G=4.
- The cost is ≈2 mm² more SRAM than G=4.

The microcode keeps G as a parameter. If floorplanning needs the area back, G=2 or G=4 needs no RTL change.
Only the gradbuf instance shrinks.

**Banking:**
- W: 16 banks × 16-bit, skewed (§2).
- m, code and gradbuf: 16 banks each, matched to the 16 weights per cycle of mode G and the optimizer.
  gradbuf is read and written every cycle in mode G, so it is split into even/odd tile banks (ping-pong)
  rather than using dual-port cells.
- Activations: 8 lane-banks, so each batch lane has its own port.
- Every macro is 8–32 KB (§ storage_v2.md: many small macros, not one large array).

## 10. Spec choices that were expensive in hardware

**Status (2026-12-10):** flags 1 and 2 are implemented in the golden model (`--arx`, `--gblock 16`). Gradient cosines
are unchanged to 3–4 digits. A from-scratch training confirmation (`golden_train_arx_gb16_noln_seed0`) is queued.
Padding columns (act.w, upd0.w) take part in rounding and consume draws. The hardware keeps them: tiles are always
16 wide, a zero rounds to zero for any draw, and draw indices are positional, so this costs nothing.


1. **RNG hash with 2 32-bit multiplies per draw at 16 draws per cycle** ≈ 32 multipliers, about the size of
   the MAC array. Proposal: an add-rotate-xor counter hash with no multiplies. Stochastic rounding only needs
   the dropped bits to be uniform. The planner streams (1, 2) can keep hash32 at 1 draw per cycle.
2. **One exponent per gradient-buffer ROW:** the new row exponent depends on the whole row's exact sum, so
   mode G must hold a full 16-row stripe at 40 bits (13 KB scratch plus a second sweep). Proposal: one exponent
   per 16-element block of a row (one tile row). That rounds per tile with no stripe scratch and costs ≈10×
   more exponent bits (≈25 KB total at 1 B each; acceptable, or 0 net if the 13 KB scratch goes).
3. **Per-tensor exponents for W and m after each update:** 4 optimizer sweeps. Cheap in time (0.25 ms per
   update), so **no change requested**. Noted only for completeness.

Everything else in the brief maps cleanly:
- the PWL tables, log8 √v, Irwin–Hall noise and inverse-CDF pick: no per-element sqrt, log or divide;
- the per-vector block FP: covered by the requant unit;
- the 40-bit accumulators.

## 11. Commands and microcode

| Command | Work | Time |
|---|---|---:|
| `LOAD`/`READ` (W, normalizer, x, registers) | DMA between host FIFO and SRAM | link-bound |
| `OBSERVE(o)` | norm_obs, predict, e, upd MLP, x ← x⁺ (1 lane) | ≈10K cycles, 50 µs |
| `PLAN(train/eval)` | §6 | 8–17 ms |
| `COMMIT(a)` | evolve x with a (1 lane) | ≈7K cycles, 35 µs |
| `TRAIN(b0)` | forward + checkpoints, BPTT, gradbuf, clip, AdamW, V, V target, normalizer | ≈15 ms (G=1) |
| `SNAPSHOT/RESTORE` | copy x and the plan mean in and out | tiny |

The host streams the next TRAIN batch into the idle stage buffer during the current TRAIN
(≈18 KB per 15 ms ≈ 1.2 MB/s, well within AXI4-Lite).

The microcode is a VLIW-style word per macro-op:
- matrix-engine op (mode, layer descriptor, lanes);
- requant/elementwise op;
- RNG stream and index base;
- loop counters (step t, pass k, lane block).

The 32 KB store = 4K 64-bit words. The full TRAIN program is an estimated ~1–2K words.

**Decision (user, 2026-12-10): the host calls programs, not ops.** Each host command runs one fixed microcode
program on chip; the host never issues fine-grained operations. A general `RUN(id)` / `LOAD_UCODE` program-table
extension was considered and not adopted.

**Command FSM:** Idle → Decode (opcode, length; bad opcode → Error) → Receive (payload to SRAM; skipped
if there's no payload) → Execute (run the command's microcode program) → Send result (skipped if there's no output)
→ Done (raise IRQ) → Idle. During `TRAIN` Execute, the only transfer allowed is loading the next batch into the idle
stage buffer; any other command gets a busy status.

**Microcode instruction classes** (internal to the sequencer; bit encoding fixed at RTL):
- matrix: `MV` (mode F), `MVT` (mode B), `OUTER` (mode G into gradbuf);
- rounding: `RQ` (8/16 bit, nearest/stochastic);
- elementwise: `ADD`, `SUB`, `MUL`, `RELU`, `RELU_B`, `TANH`, `SIG`, `GRU_F`, `GRU_B`, `CAT`, `COPY`;
- planner: `SAMPLE`, `RET`, `TOPK`, `REFIT`, `PICK`;
- training: `LOSS`, `NORM2`, `OPT`, `EMA`, `ZSTAT`;
- scalar: `ISQRT`, `DIV`;
- RNG: `RNG_SET` (stream select, counter save/restore);
- control: `LOOP`/`ENDLOOP`, `CALL`/`RET_SUB`, `IF`, `DMA_IN`/`DMA_OUT`, `END`.

**Programs, with estimated words:**
- `OBSERVE` ~25, `COMMIT` ~15, `PLAN` ~80;
- `TRAIN` ~600–900 = `FWD` + `BWD` + `VTRAIN` + `CLIP` + `ADAMW` + `TAIL`;
- `LOAD`/`READ` ~10, `SNAPSHOT`/`RESTORE` ~10, `INIT` ~15;
- `IMAGINE` ~40 (PLAN's rollout loop with host actions and per-step outputs), `ENCODE` ~40 (reuses TRAIN's `FWD`
  with all steps visible and latents streamed to FIFO_OUT); added 2026-12-10 for external actor-critic use.

Total about 1–1.5K of the 4K words.

## 12. Verification plan

1. **Test vectors** from the golden model for each command: OBSERVE, PLAN (train and eval), COMMIT, TRAIN.
   Every intermediate BV (mantissas and exponents) is dumped per layer and step. The software session offered
   to write the dump script.
2. **Unit tests** against golden primitives: requant (nearest, SR), align/add, tanh/sigmoid with slope, exp,
   log8 encode/decode, hash32, Irwin–Hall, isqrt, divide.
3. **Block tests:** the matrix engine in modes F, B and G against golden layer calls; the optimizer pipeline
   against `_apply`; the planner refit against golden §7.
4. **System test:** RTL simulation of a full episode's OBSERVE/PLAN/COMMIT sequence plus one TRAIN, compared
   bit for bit. Then co-simulation: Verilator RTL as the controller in the golden RL loop for a few episodes.

## 13. Open items

- Training confirmation of flags 1 and 2 (`golden_train_arx_gb16_noln_seed0`, ~3.5 h).
- RTL targets the `vectors_arx_gb16` set (`outputs/wm_chip_v2/`); `vectors_base` is kept for reference.
- Confirmation from `gap13_noln` (no soft LN) and the from-scratch golden RL run.
- Real SRAM compiler data (density, access time at 200 MHz) and standard-cell numbers for the 65 nm PDK.
- ~~Host link choice~~: resolved, AXI4-Lite (wm_chip_io_v2.md).
