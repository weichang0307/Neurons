# WM-chip v3: hardware design report (in progress, started 2026-12-18)

This report designs the hardware of the v3 core **from scratch**, one decision at a time. Nothing is carried over
from the v2 RTL. Each decision records the options, the numbers behind them and the choice.

The **specification** (`wm_chip_v3_spec.md`) stays the contract: what the chip computes (algorithm, commands,
number formats), the memory layout and the registers. This report decides **how** the core does it. Where the
report finds an error in the spec, the spec is corrected (see §3.4).

**Status**

| # | Decision | Status |
|---|---|---|
| H1 | Multiplier count and width | **decided:** 16 multipliers, 16 × 16 bit, 40-bit accumulators |
| H2 | MAC engine: arrangement, ports, pipeline | **decided and implemented:** 2 × 8 lanes (DOT) / 1 × 16 (OUTER), one accumulator bank (revised after H3), `rtl/v3/src/mac/wm3_mac.v`, tested |
| H3 | Dataflow and loop order per command | **decided:** the simplest loops (§6.3); worst step ≈ 25 ms of 45 ms |
| H4 | On-chip buffers | **decided:** tile, record and exponent buffers in the core (flip-flops); vector slots and staging in one off-core **lane memory** (8 × 1024 × 64 bit) on **port L** |
| H5 | Vector unit (rounding, gates, sums, loss between layers) | **decided:** 8 lane copies in step, each with a multiplier, adder, tanh table, rounder and ARX32; generic one-operation passes; sum rule in spec §9.1 (§8.9) |
| H6 | Scalar unit (gradient norm, clip factor, exponent bookkeeping) | **decided:** norm squares in the vector unit + adder tree, exact combine at the end, bit-serial square root and division, losses on the host, E_g tracked in TRAIN_A (§9.7) |
| H7 | AdamW unit | **decided:** on the vector unit as passes (3 more operations per lane); products kept to 16 × 16 by rounding between them (spec §9.3) (§10.4) |
| H8 | Memory interface (address generation, port B scheduling) | **decided:** dedicated address counters per pattern; read latency fixed at 2 on both ports; no arbiter needed (§11.4) |
| H9 | Control (command FSM, loop sequencer) | **decided:** step sequencer + constant step table generated with the golden model's order; coarse entries, two loop levels (§12.4) |
| H10 | Timing, cycle count and area check | **cycles checked:** worst step 26.5 ms of 45 ms at 200 MHz; timing and area deferred to synthesis (§13.6) |

The order matters: each step depends on the ones before it.

---

## 1. Fixed inputs from the specification

These are not reopened here.

| Item | Value | Spec |
|---|---|---|
| Commands | INFER, TRAIN_A, TRAIN_B, REFRESH; one at a time, run to completion | §6, D6, D14 |
| Memory | no memory in the core; dual-port SRAM, core on port B: 64 bit, one access per cycle, fixed read latency | §7, D8, D9 |
| Formats | INT16 weights (per-tile exponent), 16/8-bit block FP activations, 16-bit δ, INT8 m, log8 √v, 40-bit accumulators | §9, D11 |
| Clock, process | 200 MHz, ICLAB 40 nm library | §10 |
| Time budget | 50 ms control step, 45 ms usable; the worst step is INFER + TRAIN_A + REFRESH | §5 |
| Lanes | TRAIN: 8 windows; REFRESH: 8 lanes; INFER: 1 lane | §4 |

---

## 2. What the MAC engine must do

Every multiply-accumulate in the chip is matrix work on the 20 weight tensors, in one of three modes.

![The three MAC engine modes](img/v3hw_mac_modes.svg)

### 2.1 Mode 1: matrix × vector, y = W·x (forward: INFER, REFRESH, TRAIN_A)

Per lane, per filter step. MACs = out × in; the bias is added once into the accumulator.

| Phase | Use | W shape (out × in) | Input x | x format | MACs |
|---|---|---|---|---|---:|
| assimilate | h = W_d1 s8 | 128 × 128 | s8 (state) | 8-bit | 16,384 |
| | p = W_d2 h | 15 × 128 | h | 8-bit | 1,920 |
| | k1 = W_u1 q | 128 × 159 | q = [s, õ, e, 1] | 8-bit | 20,352 |
| | k2 = W_u2 k1 | 128 × 128 | k1 | 8-bit | 16,384 |
| | Δ = W_u3 k2 | 128 × 128 | k2 | 8-bit | 16,384 |
| evolve | u = W_a a | 128 × 6 | a | Q14 (16-bit) | 768 |
| | gi = W_ih u | 384 × 128 | u | 8-bit | 49,152 |
| | gh = W_hh c | 384 × 128 | c | 16-bit | 49,152 |
| heads | m = W_d1 s8' | 128 × 128 | s8' (new state) | 8-bit | 16,384 |
| | ô = W_d2 m | 15 × 128 | m | 8-bit | 1,920 |
| | j = W_r1 s8' | 64 × 128 | s8' | 8-bit | 8,192 |
| | r̂ = W_r2 j | 1 × 64 | j | 8-bit | 64 |

Subtotals per lane-step: **assimilate 71,424**, **evolve 99,072**, **heads 26,560**.

### 2.2 Mode 2: transposed matrix × vector, δ_in = Wᵀ·δ_out (backward: TRAIN_A)

The same weight tiles, but each column becomes an output. All δ are 16-bit. Per window-step:

| Phase | Use | Wᵀ shape | MACs | Runs on |
|---|---|---|---:|---|
| heads | W_d2ᵀ δô | 128 × 15 | 1,920 | every step |
| | W_r2ᵀ δr̂ | 64 × 1 | 64 | every step |
| | W_d1ᵀ δm | 128 × 128 | 16,384 | every step |
| | W_r1ᵀ δj | 128 × 64 | 8,192 | every step |
| GRU | W_ihᵀ δgi | 128 × 384 | 49,152 | every step |
| | W_hhᵀ δgh | 128 × 384 | 49,152 | every step |
| assimilate | W_u3ᵀ δc | 128 × 128 | 16,384 | visible steps |
| | W_u2ᵀ δk2 | 128 × 128 | 16,384 | visible steps |
| | W_u1ᵀ δk1 | 159 × 128 | 20,352 | visible steps |
| | W_d2ᵀ δp | 128 × 15 | 1,920 | visible steps |
| | W_d1ᵀ δh | 128 × 128 | 16,384 | visible steps |

W_aᵀ is never needed (the action has no gradient).

### 2.3 Mode 3: outer-product accumulate, ΔW += δ·inputᵀ (TRAIN_B, twice)

No weights are read: δ and input slices stream from the records and accumulate into a weight-shaped 16×16 tile
accumulator, over all window-steps that use the weight. The same work runs in the norm pass and the update pass.

| Tensors | δ × input | Window-steps (of 192) | MACs per pass |
|---|---|---:|---:|
| W_a, W_ih, W_hh | δu·aᵀ, δgi·uᵀ, δgh·cᵀ | 192 | 19,021,824 |
| W_d1, W_d2, W_r1, W_r2 (head use) | δm·s8'ᵀ, δô·mᵀ, δj·s8'ᵀ, δr̂·jᵀ | 192 | 5,099,520 |
| W_d1, W_d2, W_u1, W_u2, W_u3 (assimilate use) | δh·s8ᵀ, δp·hᵀ, δk1·qᵀ, δk2·k1ᵀ, δc·k2ᵀ | 96 (visible) | 6,856,704 |
| biases | Σ δ (adds only) | 192 | 0 |
| **per pass** | | | **30,978,048** |

### 2.4 Not on the MAC engine

Elementwise products (r⊙η, z⊙c, (1−z)⊙n, δ⊙(1−z), …), the loss and AdamW: about 0.3M multiplies per update in
total, handled by the vector, scalar and AdamW units (H5–H7). If those units turn out expensive, AdamW's per-weight
multiplies are the candidate to move onto the MAC engine.

---

## 3. Workload

### 3.1 Per command

| Command | Work | Mode | Lanes | MACs |
|---|---|---|---:|---:|
| INFER | evolve + heads + assimilate, 1 step | 1 | 1 | **196,056** |
| REFRESH | (assimilate + evolve) × 4 steps | 1 | 8 | **5,455,872** |
| TRAIN_A forward | 192 window-steps; assimilate on the 96 visible | 1 | 8 | 30,978,048 |
| TRAIN_A backward | 192 window-steps; assimilate part on the 96 visible | 2 | 8 | 30,830,592 |
| **TRAIN_A** | | | | **61.8M** |
| TRAIN_B norm pass | every weight × its window-steps | 3 | — | 30,978,048 |
| TRAIN_B update pass | the same again, then AdamW | 3 | — | 30,978,048 |
| **TRAIN_B** | | | | **62.0M** |

![MAC workload per command](img/v3hw_workload.svg)

### 3.2 Per control step

| Step | Commands | MACs |
|---|---|---:|
| odd | INFER + TRAIN_A + REFRESH | **67.5M** (worst) |
| even | INFER + TRAIN_B + REFRESH | 67.6M + AdamW (≈ 180K element updates) |

The two step types are about equal: the split of one update into TRAIN_A and TRAIN_B is balanced.

### 3.3 Memory traffic on port B

| Command | Words moved | What |
|---|---:|---|
| TRAIN_A | ≈ 2.32M | weights read once per time step in forward and backward (8 lanes share each read), assimilate weights only at the 16 time steps where some window is visible: ≈ 1.04M each way; records: SCR_ACT written and read, SCR_DELTA written: ≈ 0.24M |
| TRAIN_B, per pass | ≈ 0.97M | per tile and window-step: 4 words of δ + 4 words of input for 256 MACs |
| TRAIN_B, update pass extra | ≈ 0.18M | W and OPT read and written |
| REFRESH | ≈ 0.18M | weights once per step (4 steps), lane records |
| INFER | ≈ 49K | all weights once, 1 lane |

### 3.4 Correction to the spec

The spec (draft 0.2) counted assimilate on all 24 steps of a window. It runs only on the 12 visible steps, so its
MACs count 96 times per update, not 192. Corrected in the spec on 2026-12-18:

| | Before | Corrected |
|---|---:|---:|
| TRAIN_A | 76M | 61.8M |
| TRAIN_B | 68M | 62.0M |
| Worst control step | 82M | 67.5M |

---

## 4. H1: multiplier count and width (decided 2026-12-18)

### 4.1 Constraints

1. **Deadline.** The worst step (67.5M MACs) must finish in 45 ms = 9.0M cycles at 200 MHz. Real designs keep
   their multipliers busy about 70–80% of the time (pipeline fill and drain, elementwise phases, requantization,
   AdamW, memory stalls).
2. **Memory bandwidth.** Port B delivers 4 weights (one 64-bit word) per cycle. With 8 lanes sharing each weight,
   N multipliers need N/8 weights per cycle, plus the records (§3.3).
3. **Lanes.** 8 lanes share each weight read, so N should be a multiple of 8.

### 4.2 Options

| Multipliers | Utilization needed | Worst step at 75% | Port B load, TRAIN_A | Port B load, TRAIN_B | Verdict |
|---:|---:|---:|---:|---:|---|
| 8 | 94% | 56 ms | 30% | 25% | misses the deadline |
| 12 | 63% | 38 ms | 45% | 38% | fits with little margin; does not divide into 8 lanes |
| **16** | **47%** | **28 ms** | **60%** | **50–59%** | **17 ms margin; port has room for the records** |
| 24 | 31% | 19 ms | 90% | 75–89% | port nearly saturated; margin not needed |
| 32 | 23% | — | ≈ 120% | ≈ 100% | memory-bound: no faster than about 26 |

Port load = words moved (§3.3) ÷ cycles at 100% MAC utilization.

### 4.3 Width

All multipliers are **16 × 16 bit**. The MLP activations are 8-bit, but the GRU state c, every backward δ and the
gradient products δ·input are 16-bit. A mixed 16×8 / 16×16 array would need two kinds of units and is not worth it.
Products are accumulated in **40-bit** registers (format spec, §9).

### 4.4 Cost

One 16×16 multiplier with a 40-bit accumulator is roughly 3K gate equivalents, about 0.002 mm² in 40 nm; 16 of
them are about 0.03–0.04 mm². A 16×16 multiply-add fits in one 5 ns cycle in 40 nm. Multipliers are not the
cost driver: the on-core buffers (H4) and the memory port are.

### 4.5 Decision

**H1: 16 multipliers, each 16 × 16 bit with a 40-bit accumulator.** It is the smallest multiple of 8 that meets
the deadline with realistic efficiency, and it leaves about 40% of port B free for the activation and δ records.

---

## 5. H2: MAC engine (decided and implemented 2026-12-18)

### 5.1 Operand formats

All operands of the three modes are block floating point (§2): integer mantissas sharing one power-of-two
exponent per block. Weights: INT16, one exponent per 16×16 tile. Activations: 8-bit (MLP) or 16-bit (GRU state
c), one exponent per vector. δ: 16-bit, one exponent per vector. The action a is Q14 (a block with a fixed
exponent −14). 8-bit values are sign-extended, so every multiplier sees **signed 16 × 16**.

Inside a block the multipliers do pure integer math. Exponents only matter where products from different block
pairs meet in one accumulator:

| Mode | What meets in one accumulator | Shift |
|---|---|---|
| 1. W·x | the tiles along a row (exponent e_tile + e_x) | once per tile partial sum |
| 2. Wᵀ·δ | the tiles down a column | once per tile partial sum |
| 3. δ·inputᵀ | one product per record (exponent e_δ + e_in) | every product; all 16 products of a cycle share the amount |

### 5.2 Decisions

| # | Decision | Reason |
|---|---|---|
| H2.1 | **Exponent-agnostic engine.** It takes one right-shift amount per issue; the sequencer tracks every exponent. | The block exponents are in the record headers and tile tables the sequencer already reads; the engine stays a pure integer datapath. |
| H2.2 | **DOT mode = 8 lanes × 2 products**, used for both mode 1 and mode 2. | One weight pair per cycle (32 bits) is what port B supplies (H1); 8 lanes share it. |
| H2.3 | **Mode 2 reads the weight tile column-wise** (two rows of one column per cycle), so it is the same DOT operation as mode 1. | Each output then collects its 16 products in 8 consecutive cycles in one partial register per lane, exactly as in mode 1. Row-wise mode 2 would need 128 partial registers. The weight tile buffer (H4) must support reading a tile by columns. |
| H2.4 | **OUTER mode = 1 × 16.** a0 = one δ value, b = 16 inputs of one record (held for 16 cycles). | 16 different accumulators per cycle; operands for one record and tile (8 words) arrive in 16 cycles, half of port B. |
| H2.5 | **Exact partial sums** per tile row / column, then one round-half-up shift (DOT); per-product shift (OUTER). | Matches the rounding points of the spec (§9.2, §9.3). |
| H2.6 | **One accumulator bank of 16 × 16 × 40 bit**, saturating. *(Revised 2026-12-18: the first version had two banks so one could drain while the other accumulated; H3.1 runs everything in sequence, so the second bank was removed.)* | Modes 1/2 use 16 outputs × 8 lanes; mode 3 uses all 256 entries. |
| H2.7 | **Three-stage pipeline**, no stalls: multiply → combine and shift → accumulate. | One issue per cycle; latency 3 (ACC_LAT). |

### 5.3 Block diagram and mapping

![MAC engine block diagram](img/v3hw_mac_engine.svg)

![How the 16 multipliers are used in DOT and OUTER mode](img/v3hw_mac_mapping.svg)

Multiplier i (i = 0..15) always gets b[i]. Its other operand is a[i mod 2] in DOT mode and a0 in OUTER mode.

### 5.4 Ports

| Port | Width | Meaning |
|---|---:|---|
| `clk`, `rst_n` | 1, 1 | 200 MHz clock; asynchronous active-low reset (control registers only) |
| `in_valid` | 1 | issue this cycle |
| `outer` | 1 | 0 = DOT (modes 1, 2), 1 = OUTER (mode 3) |
| `last` | 1 | DOT: last issue of a tile row (mode 1) or tile column (mode 2): shift the partial and accumulate |
| `acc_sel` | 4 | accumulator row |
| `shift` | 6 | right shift before accumulation, round half up (≥ 62 acts as 62) |
| `lane_en` | 8 | DOT: lanes written on `last` (masks blind-span windows) |
| `a_in` | 32 | a0 = [15:0], a1 = [31:16] |
| `b_in` | 256 | b[j] = [16j+15 : 16j] |
| `init_valid`, `init_sel`, `init_data` | 1, 4, 640 | write one accumulator row (bias load or zero) |
| `clr_valid` | 1 | zero all 256 accumulators |
| `drain_valid`, `drain_sel` | 1, 4 | read one accumulator row |
| `out_valid`, `out_data` | 1, 640 | the drained row, one cycle after `drain_valid`; column j = [40j+39 : 40j] |

### 5.5 Timing rules for the sequencer

| Rule | Value |
|---|---|
| Issue rate | one per cycle, no stalls; idle cycles allowed anywhere |
| Accumulate latency | an issue in cycle t is visible to a drain issued in cycle t+3 or later |
| init / clr | write at the end of their own cycle; not while accumulates are in flight; never in the same cycle as each other |
| DOT partials | one open partial per lane; it is closed by `last` and is independent of `acc_sel` until then |
| Drain | one row per cycle, ACC_LAT cycles after the last accumulate it must see; H3.1 drains only when no accumulate is in flight |

### 5.6 Arithmetic

```
DOT    (per lane l, issue with a0, a1, b):   p_l = a0·b[2l] + a1·b[2l+1]
       partial_l += p_l;  on last:  acc[sel][l] = sat(acc + rsr(partial_l, shift)),  partial_l = 0
OUTER  (per column j):                       acc[sel][j] = sat(acc + rsr(a0·b[j], shift))
rsr(x, s) = x if s = 0, else (x + 2^(s−1)) >>> min(s, 62)          round half up
sat(x)    = clamp(x, −(2^39 − 1), 2^39 − 1)
```
Partials are 38 bits (16 products of at most 2^30 need 36).

### 5.7 Implementation (`rtl/v3/src/mac/wm3_mac.v`)

| Item | Value |
|---|---|
| Language | Verilog-2005, lint clean (Verilator `-Wall`) |
| Multipliers | 16 × signed 16×16 → 32 |
| Registers | stage 1: 16 × 32-bit products; stage 2: 8 × 38-bit partials, 16 × 38-bit addends; accumulator array 256 × 40 bit = 10.2 Kbit |
| Reset | control registers only; data registers and the accumulator array are written before use (`clr`) |

The accumulator array is the largest part of the engine (10.2 Kbit of flip-flops). If area is tight in H10, it
can become a register-file macro with one read-modify-write port per row plus the drain port.

### 5.8 Verification

`make -C rtl/v3 test` builds the testbench with Verilator and replays vectors from
`rtl/v3/scripts/gen_mac_vectors.py`, a cycle-accurate Python model of the engine. Every drained value is compared.

| Scenario | What it checks |
|---|---|
| A | mode 1: y = W x + b for a 16 × 48 block (3 tiles, a different shift each), 8 lanes, one lane masked; also checked against the matrix product written out directly |
| B | mode 2: d_in = Wᵀ d over 2 tiles, issued column-wise; also checked against the direct formula |
| C | mode 3: one ΔW tile over 40 records with random per-record shifts; also checked against the outer-product sum written out directly |
| D | mode 3 extremes (±32767, −32768), shifts 0 / 1 / 2 / 62 / 63, accumulators preloaded near the limit: 56 saturated values |
| E | 600 random cycles mixing DOT and OUTER, idle cycles, inits and drains at any time (also while accumulates are in flight) |

**Result (one-bank version): PASS, 179 drained rows, 2,864 values, 2,215 cycles.** Four deliberate RTL bugs each
make the test fail: rounding offset removed (1,990 wrong values), DOT operand select swapped (604), lane mask
ignored (356), positive saturation removed (40).

---

## 6. H3: dataflow and loop order (decided 2026-12-18)

H3 fixes, for every command, which loops are outer and inner, what the MAC engine does in each cycle, and what
stays on chip. The recurrence fixes the outermost loops (time steps in order, layers in the order of §4 of the
spec), so the real choices are inside a layer, between layers, and in TRAIN_B.

### 6.1 Three facts that shape the dataflow

**1. One shift per issue is enough for all 8 lanes.** In a matrix–vector product, lane l's input has its own
exponent e_x,l, but it is the same for every tile of the tensor. The shift that aligns a tile row's partial sum
is E_T − e_tile (tensor maximum minus tile exponent), the same for all lanes; e_x,l only labels lane l's result.
So the H2 engine (one `shift` per issue) works with per-lane exponents. The spec's rule "shifts over 30 give 0"
is done by the sequencer issuing shift = 62 instead.

**2. A layer's output can be rounded only when the whole vector is finished.** Activations have one exponent per
vector (per lane), set by the largest value. The accumulators therefore go to a 40-bit staging buffer as they
drain, and the next layer starts only after the last block is drained and rounding has begun. This costs a
bubble of about 50 cycles per layer (pipeline, last drain, first 16 rounded values) and sets the staging size
(the largest layer output, 384 × 8 lanes × 40 bit).

**3. Sums of terms from different tensors cannot share an accumulator.** c = s + W_u3 k2, δc = δs ⊙ z + W_hhᵀ δgh
and δs_t = δc + δq_s + W_d1ᵀ δh add terms whose exponents differ per lane (each δ vector has its own per-lane
exponent). The engine has one shift for all lanes, so each term is drained on its own and the vector unit adds
them with per-lane alignment. The spec says these sums are formed "exactly"; the hardware needs a bounded rule
(for example: align to the largest exponent in a 48-bit adder, round half up). This is a spec clarification
for H5 and the golden model.

### 6.2 The loops

![One matrix-vector layer: tile buffer, MAC engine, accumulator banks, vector unit](img/v3hw_layer_loop.svg)

**One layer (mode 1)**, for all lanes at once, one step after the other:
```
for R = row block (16 outputs):
    init the accumulator bank with the bias, aligned per lane (vector unit)
    for C = tile in the row block:          tile buffer: tile C+1 loads while tile C is used
        for r = 0..15:  for c = 0, 2, …, 14:  issue a = W[r][c], W[r][c+1];  b = x_l[c], x_l[c+1] for l = 0..7
                                              shift = E_T − e_tile; last at c = 14; acc_sel = r
    drain the 16 rows → staging, per-lane max          (the MAC engine waits ≈ 19 cycles)
round the whole vector per lane → next layer's input buffer and the record
```
Mode 2 is the same loop with output blocks along the columns and the tile read by columns (H2.3). Every tile is
issued in full (16 × 16; the padding is zero), so the sequencer needs no per-tensor shapes inside a tile.
Each weight tile is read from SRAM **once per time step** and used by all 8 lanes: 64 words in 128 cycles, half
of port B.

![Loop order per time step of TRAIN_A, and TRAIN_B](img/v3hw_step_order.svg)

### 6.3 Decisions

**Rule (user, 2026-12-18): minimize complexity.** Every choice below is the simplest option; speed-ups were
dropped unless the deadline needs them. The simplest set costs ≈ 2.4 ms more in the worst step than the
fastest set considered (24.9 vs 22.5 ms of 45 ms).

| # | Decision | Simpler than | Cost |
|---|---|---|---|
| H3.1 | **One thing at a time.** Load → issue → drain → vector unit, in sequence. The only overlap kept is the weight-tile prefetch (2-tile buffer); see §7.1 for the TRAIN_B record prefetch. Drain, rounding, AdamW and record writes do **not** overlap with MAC issue. | ping-pong banks with drain and AdamW running beside accumulation, record traffic in the free port slots (concurrent control flows) | ≈ 0.55M cycles (incl. 0.24M of TRAIN_A record reads and writes) |
| H3.2 | **No decoder reuse**: assimilate computes h and p again, as the spec is written. | keeping m, ô from step t−1 and a t = 0 special case | 0.14M cycles (TRAIN_A), 9% of INFER |
| H3.3 | **Backward exactly as the spec**: W_d1ᵀ δm and W_d1ᵀ δh separately (same for W_d2). | merging the δ terms first (changes rounding) | — (the merge would save ≈ 0.36M) |
| H3.4 | **INFER uses the TRAIN loop with lane 0 only** (other lanes masked). | a second tile-buffer read pattern | 0.45 ms instead of 0.23 ms |
| H3.5 | **Full 16 × 16 tiles always**, padding included. | per-tensor issue counts | ≈ 0.1M cycles |
| H3.6 | **Lanes aligned in time**: all 8 windows at the same t; blind windows masked with `lane_en` in assimilate. | per-window time offsets | ≈ 0.29M cycles of masked lanes (no simpler option exists) |
| H3.7 | **Loss inside the forward pass**: δô, δr̂ computed when ô, r̂ exist and written to SCR_DELTA. | a separate loss phase, which would need ô, r̂ stored | — (its random draws come before the backward pass; the golden model follows) |
| H3.8 | **Cross-tensor sums in the vector unit** (fact 3). | — (forced by per-lane exponents) | — |
| H3.9 | **TRAIN_B: one tile at a time.** Tensor → tile → gradient pair → record. Per record the sequencer reads the 2 header words, then δ[R] and input[C] (10 words for 16 issues, 63% of port B). After the records: drain twice (max, then round to INT16), then norm or AdamW. | an exponent prefetch buffer; overlapping drain and AdamW with the next tile | ≈ 0.27M cycles over 2 passes |
| H3.10 | **Bias gradients on the MAC engine**: OUTER with a0 = 1, b = δ[R], one issue per record. | a separate adder | ≈ 0.08M cycles per pass (port-bound: 5 words per record) |

**Consequence for H2 (done).** With nothing overlapping, the MAC engine's second accumulator bank was never
used, so it was removed (user decision, 2026-12-18): 10 Kbit of flip-flops and four bank ports fewer. The engine
was tested again (§5.8).

### 6.4 Cycle estimate

Counted issue by issue (full tiles), with a 19-cycle drain per row block, a 50-cycle bubble per layer, and the
record reads and writes (SCR_ACT, SCR_DELTA: ≈ 0.24M words in TRAIN_A) done between layers, not overlapped.
Vector-unit time between layers (gates, losses) is not included yet (H5); estimated at ≈ 1–2% more.

| Command | Cycles | Ideal (100%, 16 MACs) | Time at 200 MHz |
|---|---:|---:|---:|
| INFER | 0.10M | 0.012M | 0.51 ms |
| REFRESH | 0.35M | 0.34M | 1.8 ms |
| TRAIN_A | 4.53M | 3.86M | 22.7 ms |
| TRAIN_B (2 passes, with AdamW) | 4.34M | 3.87M | 21.7 ms |
| **Worst control step** (INFER + TRAIN_A + REFRESH) | **4.98M** | | **24.9 ms of 45 ms** |
| Other step (INFER + TRAIN_B + REFRESH) | 4.79M | | 24.0 ms |

What would still fit if needed later: dropping the tile prefetch would add ≈ 2M cycles (≈ 34 ms worst step), so
it is kept (with serial record traffic the worst step would reach ≈ 35 ms); the speed-ups dropped above are the reserve if H10 finds the time short.

### 6.5 What H3 hands to H4 (buffers, first sizes)

| Buffer | Size | Used by |
|---|---:|---|
| Tile buffer, 2 tiles, read by rows (mode 1) and by columns (mode 2) | 1 KB | all DOT layers |
| Layer input buffer, 160 values × 8 lanes × 16 bit | 2.5 KB | all DOT layers |
| 40-bit output staging, 384 × 8 lanes | 15 KB | all DOT layers (largest: W_ih, W_hh) |
| gi held while gh is computed, 384 × 8 × 16 bit | 6 KB | GRU forward |
| Lane state s, c and the backward carry δs, 128 × 8 × 16 bit each | 6 KB | TRAIN_A, REFRESH, INFER |
| **Total, first estimate** | **≈ 31 KB** | (the spec estimated 40–50 KB) |

The staging buffer is the largest item; H4 decides whether it is flip-flops or a register file, and whether
gi can share it.

---

## 7. H4: on-chip buffers (decided 2026-12-18)

H4 decides where every value lives between port B and the engines, how big each buffer is, how it is built
(flip-flops or SRAM macros) and how many ports it needs. Rule: minimize complexity (§6.3).

### 7.1 Correction to H3

The H3 estimate for TRAIN_B assumed that the next record's 10 words are read while the current record's 16
issues run. Strictly one-thing-at-a-time would be 26 cycles per record instead of 16:

| TRAIN_B record reads | TRAIN_B cycles | Its control step (with INFER, REFRESH) |
|---|---:|---:|
| overlapped with the issues (a 2-entry record buffer) | 4.34M | 24 ms |
| in sequence | 6.83M | 36 ms |

36 ms still fits in 45 ms, but leaves little for H10. The overlap is the same mechanism as the weight-tile
prefetch (fill one entry while the other is used), so it is proposed as H4.4.

The vector-unit time missing from H3 is now estimated: it processes one value per lane per cycle (§7.3), about
5,000 cycles per TRAIN_A time step, **≈ 0.12M cycles per TRAIN_A**. Worst step: **≈ 25.5 ms of 45 ms**.

### 7.2 What has to be stored

| Data | Lives | Access pattern |
|---|---|---|
| Weight tile (DOT layers) | from port B, used for 128 cycles | written 1 word (4 weights of a row) per cycle; read 2 weights per cycle, of a row (mode 1) or of a column (mode 2) |
| TRAIN_B record operands | δ[R] and input[C] of one record, used for 16 cycles | written 10 words; read 1 δ value + 16 inputs per cycle |
| Lane vectors (8 lanes): state s, c, layer inputs and outputs, gi, all δ, record operands for the gate math | across layers and time steps | MAC: 2 values of every lane per cycle (`b_in`); port B: 4 values of **one** lane per word (records are per lane); vector unit: elementwise |
| Layer output before rounding (40 bit) | until the whole vector is drained (fact 2, §6.1) | drain: 1 value per lane per cycle; vector unit reads it back |
| Block exponents | one per vector and lane, one per tile | read by the sequencer to form `shift` |

The two lane-vector users want different shapes: the MAC wants **all 8 lanes at once**, port B delivers **one
lane at a time**. A memory with **one bank per lane** serves both without write masks: the MAC reads all 8
banks at the same address; a record word goes to one bank.

### 7.3 Buffers

![Buffers: three small ones in the core, the lane memory outside it](img/v3hw_buffers.svg)

**In the core (decided):**

| Buffer | Organization | Size | Built as |
|---|---|---:|---|
| **Tile buffer** | 2 tiles × 16 × 16 × 16 bit; one fills from port B while the other is read | 8 Kbit | flip-flops |
| **Record buffer** (TRAIN_B) | 2 entries × (δ[R] + input[C], 32 values) + their exponents; one fills while the other is issued (H4.4) | 1 Kbit | flip-flops |
| **Exponent file** | one 16-bit exponent per vector slot and lane, ≈ 40 slots × 8 lanes | ≈ 5 Kbit | flip-flops |
| (MAC accumulator, H2) | 16 × 16 × 40 bit | 10 Kbit | flip-flops |

**Outside the core (user decision, 2026-12-18):** the vector memory and the staging buffer. Like the main SRAM,
they are memory macros that are not in the core's synthesis scope; the core reaches them through a memory port.
This keeps the core flip-flops and logic only, and takes the memory-compiler question (H4.3) out of the core.

They cannot share port B: the MAC alone reads 8 lanes × 2 values = 256 bits per cycle from the vector memory,
four times what port B carries, and port B is already 50–63% busy. They need their own port.

**Why single-port is enough.** Thanks to H3.1 the users never run at the same time:
- during MAC issue only the vector memory is read (one word per bank per cycle → `b_in`);
- during drain only staging is written (one value per bank per cycle);
- the vector unit reads one staging value per lane per cycle, and a vector word holds 4 values, so its
  vector-memory reads and writes need at most one more access per 2 values;
- record traffic moves one word per cycle between port B and one bank.

Every access uses **the same address in all 8 banks** (the MAC and the vector unit work on all lanes at once; a
record word is written to one bank with the others disabled), so one address bus serves all banks.

**Vector memory contents.** Each named vector (s, c, q, gi, δgi, …) has a fixed slot (address range) per
command, the same for all lanes; the slot map is part of the control tables (H9). 2,048 values per lane hold the
largest phase (GRU backward: δs, δgi, δgh and the loaded a_r, a_z, a_n, η, c, ≈ 1,550 values) with room for the
others. INFER uses bank 0 only. 8-bit values are kept sign-extended in 16 bits, as in the SRAM records.

### 7.4 Decisions

| # | Decision | Status |
|---|---|---|
| H4.1 | One shared vector memory, one bank per lane, fixed slots per command | **decided** |
| H4.2 | Record operands of the gate and mask math are loaded into the vector memory first (one operand source for the vector unit). Off-core, its size no longer costs core area. | **decided** (recommendation stands) |
| H4.3 | Vector memory and staging are **outside the core**, behind a memory port | **decided** (user) |
| H4.4 | TRAIN_B record reads overlap the issues (2-entry record buffer) | **decided** |
| H4.5 | The off-core interface: **(a) one lane memory, one port (port L)** | **decided** (user) |

**H4.5 options (decided: a):**

| | (a) **One lane memory, one port** | (b) Two memories, two ports |
|---|---|---|
| Memory | 8 banks × 1,024 × 64 bit = 64 KB; words 0–511 vector slots, 512–895 staging (one 40-bit value per 64-bit word) | vector memory 8 × 512 × 64 bit (32 KB) + staging 8 × 384 × 40 bit (15 KB) = 47 KB |
| Core port | port L: `l_en`, `l_we[7:0]`, `l_addr[9:0]`, `l_wdata[511:0]`, `l_rdata[511:0]`, fixed latency `L_LAT` | port V (same as port L, 9-bit address) + port S: `s_en`, `s_we[7:0]`, `s_addr[8:0]`, `s_wdata[319:0]`, `s_rdata[319:0]` |
| Core pins | ≈ 1,040 | ≈ 1,700 |
| Vector unit | staging and vector reads share the port: ≈ 1.5 cycles per value → +0.06M cycles per TRAIN_A | reads both in the same cycle |
| Worst step | ≈ 25.8 ms | ≈ 25.5 ms |
| Cost | 17 KB more SRAM (24 of 64 bits unused in staging words; also room if staging must grow to 48 bits, §7.5) | a second port, its address generator and its latency handling |

**Decision: (a).** One memory interface in the core instead of two, at 0.3 ms and 17 KB of off-core SRAM.

**Port L** (core side of the lane memory; added to the spec as §7.1b):

| Signal | Width | Dir (core) | Meaning |
|---|---:|---|---|
| `l_en` | 1 | out | access this cycle |
| `l_we` | 8 | out | write enable per bank (lane); 0 = read |
| `l_addr` | 10 | out | word address, the same for all 8 banks |
| `l_wdata` | 512 | out | bank j = [64j+63 : 64j] |
| `l_rdata` | 512 | in | read data, fixed latency `L_LAT` = 2 cycles (H8.2) |

Words 0–511 hold the vector slots (4 values of 16 bit per word); words 512–895 hold staging (one 40-bit
value per word, sign-extended to 64 bit); 896–1023 are free. Single-port: one read or one write per cycle,
never both. The host has no access; the contents are scratch and undefined between commands.

---

### 7.5 Open points handed on

- H5: the vector unit reads staging and the vector memory, one value per lane per cycle; the bounded rule for
  cross-tensor sums (§6.1 fact 3) sets the staging width when a sum is accumulated in place (40 bit may need to
  grow to 48).
- H8: address generation for the eight banks and port B (record addresses are per lane).
- H9: the slot map of the vector memory per command.
- H10: macro shapes, area and timing (SRAM read at 200 MHz).

---

## 8. H5: vector unit (decided 2026-12-18)

The old H5 ("vector, scalar and AdamW units") was three designs in one. It is split (user, 2026-12-18): H5 the
vector unit, H6 the scalar unit, H7 the AdamW unit, each decided on its own, one question at a time.

### 8.1 What the vector unit must do (fixed by the spec, no choice)

It runs between layers, on values in the lane memory, for all the work that is not a matrix product:

| Job | Example | Spec |
|---|---|---|
| Round a finished layer output from 40-bit staging to 8- or 16-bit block FP: find the per-lane maximum, then shift, round (nearest or stochastic), saturate | every Linear output, gi, gh, every δ | §9.1–9.3 |
| Add terms with different per-lane exponents (cross-tensor sums, H3.8) | c = s + Δ, e = õ − p, δc, δs | §9.2, §4.3 |
| Elementwise products | r ⊙ η, z ⊙ c, (1 − z) ⊙ n, δ ⊙ (1 − z) | §4.3 |
| σ / tanh (32-segment PWL) and their slopes; ReLU and its mask | GRU gates, MLP layers | §9 |
| Loss errors δô, δr̂ (scaled by K_OBS, K_REW) | TRAIN_A, inside the forward pass (H3.7) | §4.3.3 |

### 8.2 H5.1: how many values per cycle (decided: a)

| | (a) 8 lanes in parallel | (b) one lane at a time |
|---|---|---|
| Datapath | 8 identical copies, one per lane, one value each per cycle | 1 copy, a lane-select mux in front |
| Port L | one read returns one value from every lane: used fully | one read returns 8 lanes, 7 discarded |
| Control | all lanes in step, like the MAC engine (H3.6): no lane loop | an extra lane loop around every job |
| Time (TRAIN_A) | ≈ 0.12M cycles; worst step ≈ 25.8 ms | ≈ 0.96M cycles; worst step ≈ 30 ms |
| Area | 7 extra copies (each about one 16 × 16 multiplier, a 48-bit aligner and adder, the PWL lookup); rough guess ≈ a third of the MAC engine's logic, to be checked in H10 | smallest |

**Decision: (a), 8 lanes in parallel** (user, 2026-12-18). Both fit the 45 ms budget; (a) has the simpler
control (no lane loop, same lockstep as the MAC engine) and matches port L, which always delivers all 8 lanes.
Each lane's copy handles one value per cycle; all eight share one control flow and one lane-memory address.

### 8.3 H5.2: the rule for sums of differently scaled terms (decided: a)

The spec says several sums are formed "exactly" (§9.2, and the backward sums of §4.3.4):

| Sum | Terms |
|---|---|
| c = s + Δ | 16-bit s, 40-bit accumulator Δ |
| x' = (1 − z) n + z c | two exact 32-bit products |
| e = õ − p | 16-bit õ, 8-bit p |
| gate sums gi_r + gh_r, gi_z + gh_z, gi_n + r ⊙ η | 16-bit, 16-bit or a 32-bit product |
| δc = δs ⊙ z + W_hhᵀ δgh; δs_t = δc + δq_s + W_d1ᵀ δh; δs_{t+1} += W_d1ᵀ δm + W_r1ᵀ δj | 32-bit products and 40-bit accumulators |

Each term has its own exponent (per lane), so the terms must be lined up before adding. Truly exact needs a
width that grows with the exponent gap (unbounded), so the hardware needs a bounded rule, and the spec and the
golden model must state it. The shift is the same for every element of a lane's vector, so it is set once per
sum and lane.

| | (a) Line up on the coarser term | (b) Line up on the finer term, up to 8 extra bits |
|---|---|---|
| Rule | shift the term with the finer last bit right to the coarser one's grid, round half up (the MAC engine's rule), add, saturate at 40 bits | shift the coarser term left by up to 8 bits; if the gap is larger, shift the finer one right for the rest; add in 48 bits |
| Width | 40-bit adder; staging stays 40-bit | 48-bit adder; staging 48-bit (fits the 64-bit lane-memory words) |
| Error vs exact | at most ½ of the coarser term's last bit per add. This is below the final 16-bit rounding unless the terms cancel (sum much smaller than the coarser term) | same, but only when the gap exceeds 8 bits |
| Hardware | one right shifter (same function as the MAC's) | a left and a right shifter, wider adder and staging path |

The sums are done two terms at a time in the order the spec lists them, and the result is rounded once at the
end (as now).

**Decision: (a), line up on the coarser term, 40 bits** (user, 2026-12-18). It reuses the MAC engine's
shift-and-round, keeps 40 bits everywhere (staging stays 40-bit), and its error stays below the 16-bit output
rounding except when terms cancel. The rule is now in the spec (§9.1, "Sums of differently scaled terms"), and
every "formed exactly" in §9.2–9.3 points to it. It changes the numbers slightly from the float sums of the
experiments; the golden model uses the rule, so a short training run checks it later.

### 8.4 H5.3: how the vector unit finds a vector's maximum before rounding (decided: a)

Rounding a finished vector to 8 or 16 bits needs the largest magnitude of that vector in each lane first (the
shift is bitlen(max) − 15 or − 7). Only the bit length matters, so the "maximum" can be kept as the OR of all
magnitudes: bitlen(OR) = bitlen(max), no comparator needed.

| | (a) A separate pass | (b) Track it while the vector is written |
|---|---|---|
| How | read the finished vector from staging once to find the maximum, then read it again to round and write | each lane keeps an OR register that is updated on every write to staging; rounding then needs one pass |
| Extra rule for the sequencer | none: every rounding is "max pass, then round pass" | the register must be cleared before the **last** write pass of a vector; a sum like δc = δs ⊙ z + W_hhᵀ δgh writes staging twice and only the second write counts |
| Hardware | 8 OR registers used by the vector unit | the same 8 OR registers, also fed from the drain path |
| Time | ≈ 3,600 values per window-step read once more: ≈ 0.09M cycles per TRAIN_A (≈ 0.45 ms) | — |

**Decision: (a), a separate pass** (user, 2026-12-18). Every rounding is "max pass, then round pass", with one
OR register per lane. It costs ≈ 0.45 ms per TRAIN_A and needs no rule about which write is the last; TRAIN_B
finds its tile maximum the same way (drain twice, H3.9).

### 8.5 H5.4: random bits for stochastic rounding (decided: a)

Every δ vector is rounded stochastically (spec §9.3): each value needs its own random number (up to 24 bits are
used, from one 32-bit draw). The spec's generator is ARX32: 6 rounds, each a 16-bit add, two rotations and two
XORs (no multiplier). That is ≈ 1,600 δ values per window-step and lane, ≈ 39K per lane per TRAIN_A. The draw
order (which value gets which counter) is set by the golden model either way.

| | (a) 8 generators, one per lane | (b) one generator |
|---|---|---|
| How | each lane's copy has its own ARX32; every cycle all 8 lanes round one value each | one draw per cycle; stochastic rounding goes one lane per cycle (8 cycles per column), the other passes stay 8-wide |
| Hardware | 8 × 6 = 48 small 16-bit adders | 6 adders |
| Control | the same lockstep as every other vector job | a second, lane-serial mode only for stochastic rounding |
| Time per TRAIN_A | ≈ 0.04M cycles | ≈ 0.31M cycles (+1.4 ms) |

**Decision: (a), 8 generators, one per lane** (user, 2026-12-18). The vector unit keeps one mode (all lanes
in step, H5.1); the 8 generators cost 48 small 16-bit adders.

### 8.6 H5.5: the multiplier for elementwise products (decided: a)

Elementwise products are r ⊙ η, z ⊙ c, (1 − z) ⊙ n, the backward δn, δz, γ_n, γ_z, γ_r, δs ⊙ z, and the
σ / tanh interpolation (slope × offset inside a segment): roughly 2,000 products per window-step and lane,
≈ 50K per lane per TRAIN_A. Each is a 16 × 16-bit product. While the vector unit runs, the MAC engine is idle
(H3.1: one thing at a time).

| | (a) Own multiplier per lane | (b) Borrow the MAC engine's multipliers |
|---|---|---|
| How | each lane's copy has one 16 × 16 multiplier | the MAC engine gets a second output that skips the accumulators; the vector unit sends its operands through the MAC's input muxes |
| Hardware | 8 more multipliers (half as many as the MAC engine has) | none more; a bypass path and wider input muxes in the MAC engine |
| MAC engine | unchanged (tested, H2) | changed and tested again; its operand path now has two users |
| Time | ≈ 50K cycles per TRAIN_A | the same (16 multipliers give 2 per lane) |

**Decision: (a), one multiplier per lane** (user, 2026-12-18). The vector unit is self-contained and the tested
MAC engine stays as it is. Cost: 8 multipliers of 16 × 16 bit; if H10 finds the area tight, (b) is the fallback.

### 8.7 H5.6: how the vector unit's work is broken into passes (decided: a)

All vector-unit work is a list of passes over vectors in the lane memory. The question is how much one pass
does.

| | (a) Generic passes, one simple operation each | (b) Fused passes, one per job |
|---|---|---|
| A pass | reads up to two source vectors, applies **one** operation, writes one destination vector; the sequencer issues a list of passes per layer (H9) | each job (a GRU gate output, a loss error, a backward gate term) is one pass with its own datapath that reads 3–4 operands |
| Operations | MAX (OR of magnitudes), ROUND (8/16 bit, nearest or stochastic), ADD/SUB (sum rule, H5.2), MUL, PWL (σ or tanh and its slope; σ from the tanh table, spec §9), RELU and ReLU-mask, ONE-MINUS, TO-Q12, SCALE (by a register such as K_OBS) | about 10 different fused jobs |
| Example: x' = (1 − z) n + z c | 4 passes: ONE-MINUS z; MUL by n; MUL z by c; ADD | 1 pass |
| Hardware per lane | one multiplier, one aligner/adder, the PWL lookup, a small opcode mux | the same blocks plus per-job wiring and wider operand paths |
| Intermediate vectors | written to staging and read back | none |
| Time per TRAIN_A | ≈ 0.12M cycles (the estimate used so far) | roughly ⅔ of that, ≈ 0.08M (rough) |

**Decision: (a), generic passes** (user, 2026-12-18). About 10 small operations cover every job, the per-lane
datapath stays one simple pipeline, and a changed formula needs only a different pass list (H9), not new
hardware. Fused passes would have saved ≈ 0.2 ms per TRAIN_A.

### 8.8 H5.7: where the σ / tanh table lives (decided: a)

The spec fixes the function: tanh as 32 segments on [−4, 4], values in Q14, slope = segment slope (0 outside),
σ(y) = (1 + tanh(y/2))/2, so one tanh table serves both. That is 33 breakpoint values (plus 32 slopes, which
can be stored or computed as differences). Each of the 8 lane copies looks up one value per cycle (H5.1).

| | (a) Fixed in logic | (b) Writable by the host |
|---|---|---|
| How | the 33 values are constants in the RTL, taken from the golden model; each lane has its own copy | registers on the host bus, loaded after reset; read by all 8 lanes every cycle |
| Hardware | a small constant lookup per lane (synthesizes to gates, no storage) | ≈ 33 × 16-bit registers, an 8-read lookup, bus decode |
| Spec / host | no change | new registers in §8 and a load step in the host's start-up sequence |
| Flexibility | a different table needs a new chip | the curve can be tuned after tape-out |

**Decision: (a), fixed in logic** (user, 2026-12-18). The 33 values come from the golden model; no registers,
no start-up step.

### 8.9 H5 summary (decided 2026-12-18)

| # | Decision |
|---|---|
| H5.1 | 8 identical lane copies, one value per lane per cycle, all lanes in step, one lane-memory address |
| H5.2 | Sums of differently scaled terms line up on the coarser term (round half up), 40 bits; in the spec (§9.1) |
| H5.3 | The maximum before rounding is found by a separate read pass (OR register per lane) |
| H5.4 | 8 ARX32 generators, one per lane |
| H5.5 | One 16 × 16 multiplier per lane |
| H5.6 | Generic passes: one operation each (MAX, ROUND, ADD/SUB, MUL, PWL, RELU/mask, ONE-MINUS, TO-Q12, SCALE) |
| H5.7 | The tanh table (33 values, Q14) is constant logic in each lane |

Per lane: one multiplier, one 40-bit aligner and adder, the tanh lookup, a rounder, an ARX32 generator and an
OR register. Time: ≈ 0.12M cycles of passes plus ≈ 0.09M of max passes per TRAIN_A; the worst control step
becomes ≈ 26.3 ms of 45 ms.

### 8.10 Vector-unit RTL (`wm3_vec`, built 2026-12-19)

Two modules: `rtl/v3/src/vec/wm3_vlane.v` (one lane, 3 stages, G20) and `rtl/v3/src/vec/wm3_vec.v` (8 lanes
and the pass engine). The engine runs one pass, which is one VPASS entry of the step table (§14.30), from
`start` to `done`. The sequencer gives it the entry's fields plus the core registers and exponents it needs.

#### Block diagram

![Vector unit block diagram: pass engine, 8 lanes, lane memory](img/v3hw_vec_unit.svg)

| Part | What it does |
|---|---|
| Group address former | For the next 4 elements, works out which lane-memory words hold them. A vector-slot operand needs 1–2 words (4 values each); a staging operand needs one word per element. A vector-slot destination word is read first, because writing one value means rewriting the whole word. |
| Read queue | Up to 12 reads per group (a: 4, b: 4, old d: 2, old d2: 2), issued one per cycle on port L. Each read carries a tag, so its data (2 cycles later) lands in the right slot of the read buffer. |
| Read buffer | 2 sets × 12 × 512 bit (one word for all 8 lanes per slot): one set for the group computing, one for the next group's reads (G21 b). Operands are picked from it per element. The lane results are merged into the old d / d2 words here. |
| Lanes | 8 copies of `wm3_vlane`, all with the same operation and the same element index. Each gets its own lane's operand values. |
| Reductions | MAX (OR of magnitudes per lane), MAXU (unit-wide maximum and minimum exponent over the 8 lanes, TRAIN_B), CODE's first sweep (T_n). They work on the operands as they are fed, outside the lane pipeline. |
| Write queue | Up to 8 writes per group (d: 1–4 words, d2: 1–4 words), write enable = `lane_en` on every bank. |

#### Lane pipeline

![Vector-unit lane: 3 pipeline stages](img/v3hw_vec_lane.svg)

| Stage | Contents |
|---|---|
| 1: select, multiply | The operand select. One signed 18 × 18 multiplier: the 16 × 16 of H5.5, widened by 2 bits for the 17-bit PWL step t1 − t0 and the unsigned Q14 N16 table. The tanh table, the P8 / N16 / LG64 tables, the ARX32 draw, and ENC's leading-one position with its 6 fraction bits. |
| 2: line up, add | The sum rules (ADD / SUB on the coarser grid, H5.2; ADDF on the finer grid, capped, G11), rounding shifts (half up, or plus random bits for stochastic ROUND), the result exponent, and the simple operations. |
| 3: saturate | 40-bit saturation of sums; ROUND to ± (2^(bits−1) − 1); TO_Q12 to ± 16384; ENC's final (L + r5) >> 5. |

#### How each operation is implemented

**Common to all operations.** Per element, the pass engine hands each lane:
- a and b: a 16-bit vector-slot value or a 40-bit staging value, sign-extended;
- their exponents: from the exponent file, or from the value's own staging bits 40–55 when the exponent is per element.

The lane always runs all three stages. An operation that needs no work in a stage passes its value through
unchanged. Every operation also produces the result's exponent (`xd`), which the pass engine returns for the
exponent file. Notation: A, B are the integer values, ea, eb their exponents (the true value is A · 2^ea);
rsr(x, s) is a right shift by s with round half up.

The pass engine decides per operation what the lanes see:
- **What is read.** Which operands are read; MAX, MAXU, SQSUM and CODE's first sweep write nothing.
- **Constants.** All of these are fixed for the whole pass:
  - k, ke from the table entry, or reg_m, reg_e from an SF16 register;
  - T_u, T_n and the random-number counter;
  - E, ROUND's target exponent per lane, formed once at the start of the pass from the MAX registers.

**1. Finding the scale and rounding** (every layer output, every δ, AdamW results)

| Op | Used for | How | Exponent of d |
|---|---|---|---|
| MAX | first pass of every rounding: the largest magnitude per lane | No lane work. The pass engine ORs the magnitudes \|A\| of all elements into one 40-bit register per lane. At the end: top = ea + bit length of the OR, emin = ea. With `acc`, these are combined with the old values (max / min), for a vector stored in several pieces. | — (writes the MAX registers) |
| MAXU | TRAIN_B: the same for a unit whose values each have their own exponent | No lane work. The pass engine forms T = max(e + bit length \|A\|) over the nonzero values of all 8 lanes (the unit is spread over the lanes), and Em = min e. Both are written to every lane's registers. | — |
| SQSUM | TRAIN_B NormAcc: a unit's sum of squares for the gradient norm (H6.1, §9.8) | Stage 1: A × A on the multiplier. The pass engine's 8-input adder tree adds the 8 lanes' squares (enabled lanes) each cycle into a 48-bit sum, which goes to the scalar unit. Nothing is written. | — (2 · ea, to the scalar unit) |
| ROUND | the rounding itself, to 8 or 16 bits (`bits`) | Pass start: E = max(emin, top − (bits − 1)) per lane, so the largest value just fits. Stage 1: the ARX32 draw for this element (counter + 8 · element + lane). Stage 2: shift right by E − ea. *Nearest:* add half, shift. *Stochastic:* add the low E − ea random bits, shift (the remainder is kept with the right probability). If E < ea, shift left instead (rare: the value is coarser than the target). Stage 3: saturate to ± (2^(bits−1) − 1). | E |

**2. Sums** (the H5.2 and G11 rules)

| Op | Used for | How | Exponent of d |
|---|---|---|---|
| ADD, SUB | c = s + Δ, e = õ − p, gate sums, δ sums | Stage 2: e = max(ea, eb). The term on the finer grid is shifted right (round half up) onto the coarser grid, then the two are added (SUB negates B first). Stage 3: saturate to 40 bits. | max(ea, eb) |
| ADDF | AdamW: m and v updates, the weight update | Stage 2: the G11 rule. The sum goes on the finer grid, but no finer than the coarser term's exponent minus (39 − its width). Widths come from the entry (k for a, ke for b; `sto` means subtract). Each term is shifted left (exact) or right (round half up) onto that grid, then the two are added. Stage 3: saturate to 40 bits. | the chosen grid |

**3. Products** (one signed multiplier per lane, stage 1; every product exact)

| Op | Used for | How | Exponent of d |
|---|---|---|---|
| MUL | z ⊙ c, r ⊙ η, δ ⊙ slope, AdamW g² | Stage 1: A × B. Stage 2: pass. The product of two 16-bit values (32 bits) fits the 40-bit result, so no rounding. | ea + eb |
| MULK | multiply by a constant from the table, e.g. (1 − β1) = 6554 · 2⁻¹⁶ | Stage 1: A × k. | ea + ke |
| SCALE | multiply by a register: K_OBS, K_REW, the clip factor, ALPHA, LRWD | Stage 1: A × reg_m. | ea + reg_e |

The multiplier takes 18-bit operands. Products are only ever formed of values that fit (H5.5, H7.2); the table
generator and the golden model ensure that no 40-bit staging value reaches the multiplier.

**4. Activations and their derivatives**

| Op | Used for | How | Exponent of d |
|---|---|---|---|
| TO_Q12 | prepares a gate input for the σ / tanh table | Stage 2: put A on the 2⁻¹² grid. Shift left by ea + 12 (input clamped to ± 2²⁰ first) or right with round half up. Stage 3: clamp to ± 16384, i.e. ± 4.0, the table's range. | −12 |
| TANH | the GRU candidate n = tanh(a_n), and its slope (d2) | Stage 1: the input (on the 2⁻¹² grid, from TO_Q12) is shifted by +4.0, giving 0 … 32768. Its top 5 bits pick one of 32 segments, the low 10 bits are the position f inside it. Two table reads give the segment's end points t0, t1. The multiplier forms (t1 − t0) · f. Stage 2: tanh = t0 + rsr((t1 − t0) · f, 10). The slope d2 is (t1 − t0) · 4, or 0 outside ± 4. | d: −14; d2: −14 |
| SIGMOID | gates z and r, and their slopes | The same hardware: σ(x) = (tanh(x/2) + 1) / 2. Stage 1 halves the input (round half up) before the table. Stage 2 adds 1.0 (16384 on the 2⁻¹⁴ grid). The result, read on the 2⁻¹⁵ grid, is the halved value. The slope is the tanh slope read on the 2⁻¹⁶ grid (× ¼). | d: −15; d2: −16 |
| ONE_MINUS | 1 − z (z from SIGMOID, on 2⁻¹⁵) | Stage 2: 32768 − A. | −15 |
| RELU | MLP layers | Stage 2: A if A > 0, else 0. | ea |
| MASK | ReLU's derivative in the backward pass: pass δ only where the forward value was positive | Stage 2: A if B > 0, else 0. | ea |

**5. Moving, shifting and constants**

| Op | Used for | How | Exponent of d |
|---|---|---|---|
| COPY | move a vector to another slot | Stage 2: A. | ea |
| NEG | negate a vector, e.g. a slice of the accumulator for the output error δp, optionally padded with zeros | Writes k values: −A for the first `len`, 0 for the rest. | ea |
| RSR | a fixed right shift between AdamW products (H7.2, G12), so the next product fits the multiplier | Stage 2: rsr(A, k). The value keeps its meaning: the exponent grows by k. | ea + k |
| CONST | a constant, e.g. 1.0 for AdamW and the gate math | Stage 2: k, nothing read. | ke |

**6. AdamW's log8 format** (TRAIN_B; √v is stored as an 8-bit code in 1/8-octave steps, spec §9.3)

| Op | Used for | How | Exponent of d |
|---|---|---|---|
| DEC | code → √v, to form v for the update | Stage 1: Ls = T_u − A (T_u = the unit's code scale). The P8 table gives 2^((Ls mod 8)/8) in Q14. Stage 2: d = that table value, or 0 for the zero code 255. The whole octaves go into the exponent. | ⌊Ls / 8⌋ − 14 |
| ENC | √v → a log value, before coding | Stage 1: find the leading one of A (kb = its position) and the next 6 bits f. Stage 2: L = 256 · (ea + kb) + LG64[f]. LG64 is the table of 256 · log2(1 + f/64), so L is 256 · log2(value). Stage 3: d = (L + 5 random bits) >> 5, i.e. 8 · log2(value), rounded stochastically. d2 = 1 if A > 0, else 0 (zero has no log). | 0 (d is a plain number) |
| CODE | log value → 8-bit code relative to the unit's largest | Two sweeps over the unit. Sweep 1 (pass engine, no lane work): T_n = the largest log value among the nonzero ones. Sweep 2, stage 2: code = clamp(T_n − A, 0, 254), or 255 where the nonzero flag (B, from ENC's d2) is 0. | 0 |
| MULN16 | m / √v, done as m · 2^(−log) | Stage 1: Ls = T_n − B (B = the code). The N16 table gives 2^(−(Ls mod 16)/16) in Q14, and the multiplier forms A × that. Stage 2: rsr(product, 8). The whole multiples of 16 go into the exponent. | ea − 6 − ⌊Ls / 16⌋ |

The exact formulas are those of `neurons/hw/golden_v3.py`. `rtl/v3/scripts/vec_model.py` restates them in plain
integers, the way the RTL computes them, and both agree on all 1,225 test passes.

#### Ports

| Port | Width | Meaning |
|---|---:|---|
| `clk`, `rst_n` | 1, 1 | clock; asynchronous active-low reset (control only) |
| `start` | 1 | start a pass (while not `busy`); all pass inputs are latched in this cycle |
| `op`, `len` | 5, 9 | operation (`OP_*` in `wm3_step_defs.vh`); values per lane read (NEG writes k values, CONST one) |
| `a_addr`, `b_addr`, `d_addr`, `d2_addr` | 12 each | unified value address: < 2048 vector slot value, ≥ 2048 staging value (word 512 + (addr − 2048)) |
| `a_pe`, `b_pe`, `d_pe`, `d2_pe` | 1 each | the value's exponent is per element (exponent index 15), in staging bits 40–55 |
| `d2_v`, `bsc` | 1, 1 | the pass has d2; b is one value per lane used for every element |
| `bits`, `sto`, `acc` | 6, 1, 1 | ROUND width; stochastic; MAX accumulates into top / emin |
| `k`, `ke`, `reg_m`, `reg_e` | 16, 8, 16, 16 | constants from the table entry; SF16 register for SCALE |
| `lane_en` | 8 | lanes written |
| `tu`, `tn_in`, `ctr_in` | 16, 16, 32 | T_u, T_n (TRAIN_B), RNG_CTR |
| `top_in`, `emin_in` | 8 × 24 each | MAX registers per lane |
| `ea_in`, `eb_in` | 8 × 16 each | exponent-file values of a and b per lane |
| `busy`, `done` | 1, 1 | pass running; one-cycle pulse at the end, outputs valid |
| `top_out`, `emin_out`, `tn_out`, `ctr_out` | 8 × 24, 8 × 24, 16, 32 | updated registers (unchanged when the op does not touch them) |
| `ed_val`, `ed2_val` | 8 × 16 each | exponents of d and d2 per lane, for the exponent file |
| `l_en`, `l_we`, `l_addr`, `l_wdata` | 1, 8, 10, 512 | port L request; bank l = bits [64l+63 : 64l] |
| `l_rdata` | 512 | read data, 2 cycles after the request (L_LAT = 2) |

#### Timing

![Overlapped groups of the pass engine, steady state](img/v3hw_vec_timing.svg)

| Rule | Value |
|---|---|
| Group | compute 7 cycles (4 fed, 3 to drain); the next group starts right after if its data is in |
| Port L | one access per cycle: the last group's writes first, then the next group's reads (into the other read set) |
| Steady state | max(7, port accesses) cycles per 4 values: 1.75 per value when port L needs ≤ 7 accesses per group |
| First group | its reads, then 2 cycles of read latency, before the first compute |
| Pass overhead | 1 setup cycle + 1 finish cycle + the first group's reads; CODE runs the groups twice |
| Second destination | a pass with d2 (8 writes per group) finishes its writes before the next group computes |
| Shared word | a vector destination word shared by two groups (unaligned slot) is taken from the last group's merged copy |
| Port L owner | only the vector unit uses it while a pass runs (H3.1) |

**Measured (all 1,262 test passes): 2.3 cycles per value** on average (4.4 before the overlap). By operation:

| Op | Cycles per value (simple → overlapped) | Port L busy per value |
|---|---:|---:|
| MAX | 3.87 → 1.85 | 0.83 |
| ROUND | 4.39 → 2.25 | 1.34 |
| ADD / SUB | 5.39 / 4.70 → 3.22 / 2.63 | 2.37 / 1.51 |
| MUL / MULK / SCALE | 4.64 / 4.54 / 4.67 → 2.55 / 2.30 / 2.42 | 1.61 / 1.43 / 1.50 |
| SIGMOID / TANH | 3.95 / 3.95 → 2.09 / 2.09 | 0.93 / 0.93 |
| RELU / MASK / ONE_MINUS / TO_Q12 | 3.77 / 5.27 / 3.77 / 4.52 → 1.82 / 3.08 / 1.82 / 2.32 | 0.75 / 2.25 / 0.75 / 1.50 |
| ADDF / MULN16 / DEC / ENC / CODE / MAXU | 5.86 / 4.61 / 4.36 / 5.11 / 7.62 / 4.10 → 3.83 / 2.61 / 2.11 / 2.86 / 4.04 / 2.11 | 2.75 / 1.50 / 1.25 / 2.00 / 1.50 / 1.00 |

The floor is 1.75 cycles per value (7 per group); short passes pay the first group's reads and the setup. The
effect on the step time is in §14.38.

#### Implementation

| Item | Value |
|---|---|
| Language | Verilog-2005, lint clean (Verilator `-Wall`) |
| Per lane | 1 signed 18 × 18 multiplier; 64-bit internal adders and shifters (the 40-bit sums with headroom); tanh (33 × 16), P8 (8 × 16), N16 (16 × 16), LG64 (64 × 16) as constant logic; ARX32 (6 rounds, combinational); 3 pipeline registers |
| Pass engine | read buffer 2 × 12 × 512 bit and two staging result buffers 2 × 4 × 512 bit (≈ 16 Kbit of flip-flops; the second read set, 6 Kbit, is the cost of the overlap); 8 OR registers of 40 bits |
| Tables | `rtl/v3/src/vec/wm3_vec_tables.vh`, generated from the golden model's tables (`neurons/hw/v3_steps.py`) |

The internal widths (64-bit adders, 18-bit multiplier operands) are generous; trimming them to the real ranges
is an H10.3 area item. The read buffer is the largest part; it could become SRAM if area is tight.

#### Verification

`make -C rtl/v3 run_vec` (also part of `make test`) builds `tb/tb_vec.v` with Verilator and replays passes from
`rtl/v3/scripts/gen_vec_vectors.py`. That script runs the golden model's job lists (all 4 commands) on the
lane-memory model of `v3_steps.py` and records, for sampled passes, the lane-memory words before and after
and the register values.

| What | Count |
|---|---|
| Passes | 1,225 (INFER 63, REFRESH 102, TRAIN_A 610, TRAIN_B 450); every operation, every operand class |
| Checked after each pass | every destination word, all 8 lanes, 64 bits; no write outside them; d / d2 exponents (enabled lanes); top / emin; T_n; RNG_CTR |
| Result | all 1,225 bit-exact |

---

## 9. H6: scalar unit (decided 2026-12-18)

### 9.1 What the scalar unit must do (fixed by the spec, no choice)

| Job | When | Spec |
|---|---|---|
| Gradient norm ‖g‖²: the squares of every 16-bit unit gradient, summed per unit, then combined over all 802 units as v2 `_clip_factor` (aligned to the largest, minus 47 bits) | TRAIN_B norm pass | §9.3 |
| Clip factor c = min(1, CLIP / ‖g‖) in SF16: one integer square root and one division; also `GNORM` | once per TRAIN_B | §9.3, §8 |
| ~~Loss sums L_obs, L_rew to SF16 registers~~ (dropped by H6.4: the host computes them) | TRAIN_A | §4.3.3 |
| Gradient reference exponents E_g (maximum of e_δ + e_in per tensor) | TRAIN_A | §9.3 |
| New tensor exponents E_T | TRAIN_B | §9.3 |

### 9.2 H6.1: where the squares for ‖g‖² are formed (decided: a)

In the norm pass each finished gradient tile is rounded to INT16 (drain twice, H3.9) and then only its squares
are needed: 256 squares per unit, ≈ 180K per TRAIN_B. The rounding goes through the vector unit, 8 values per
cycle. All values of one unit share one exponent, so the per-unit sum is a plain integer sum (exact).

| | (a) In the vector unit, with an adder tree | (b) In the scalar unit, one per cycle |
|---|---|---|
| How | each lane's multiplier (H5.5) squares its value in the round pass; an 8-input adder tree adds the 8 squares and the unit's running sum | the scalar unit has its own multiplier and squares one value per cycle; the round pass slows to one value per cycle in the norm pass |
| Hardware | 7 adders of ≈ 40 bits (the first link across lanes) | one 16 × 16 multiplier and one adder |
| Control | the round pass is the same in both TRAIN_B passes | a second, slow mode of the round pass for the norm pass |
| Time per TRAIN_B | ≈ 23K cycles (32 per unit) | ≈ 0.21M cycles (+1 ms; TRAIN_B steps stay below the TRAIN_A worst step) |

**Decision: (a), vector unit plus an adder tree** (user, 2026-12-18). Each lane squares its value in the round
pass; an 8-input adder tree (7 adders) adds them into the unit's sum S_u (at most 256 × 2^30 < 2^38). One mode
for the round pass in both TRAIN_B passes.

### 9.3 H6.2: how the 802 unit sums are combined into ‖g‖² (decided: a)

Unit u gives S_u with exponent 2e_u. The spec (§9.3) combines them as v2 `_clip_factor`: first find
E_c = max over u of (2e_u + bitlen(S_u)) − 47, then shift every S_u to E_c (round half up) and add. So the
largest unit must be known before any can be added, but the units finish one at a time during the norm pass.

| | (a) Keep the 802 sums, combine at the end | (b) Running sum while the units finish |
|---|---|---|
| How | each S_u (38 bits) and its exponent go into one free lane-memory word (words 896–1023, 8 banks: room for 1,024); after the norm pass, one pass finds E_c, a second shifts and adds | one floating-point style register (≈ 48-bit mantissa and an exponent): line up on the coarser of the two and add, renormalizing when it grows |
| Matches the spec | exactly (v2 rule) | no: the spec changes; the difference is below 2^-19 of ‖g‖², far under the 16-bit rounding of c |
| Hardware | one ≈ 58-bit adder and shifter, bitlen logic | a ≈ 48-bit adder, shifter and a leading-one normalizer |
| Time per TRAIN_B | ≈ 1,600 cycles | none extra |

**Decision: (a), keep the sums and combine at the end** (user, 2026-12-18). Unit u's S_u and exponent go to
lane-memory word 896 + ⌊u/8⌋ of bank u mod 8. After the norm pass: a max pass for E_c, then a shift-and-add pass
into a ≈ 58-bit register (802 terms of ≤ 47 bits). Exactly the spec's v2 rule; ≈ 1,600 cycles per TRAIN_B.

### 9.4 H6.3: the square root and the division for the clip factor (decided: a)

Once per TRAIN_B, after ‖g‖² is known: ‖g‖ = isqrt(‖g‖² · 2^32) (radicand up to ≈ 90 bits, root ≈ 45 bits),
GNORM = ‖g‖ in SF16, and c = min(1, CLIP / ‖g‖) rounded half up to SF16 (spec §9.3, v2 `_clip_factor`).

| | (a) Bit-serial in the scalar unit | (b) The host computes c |
|---|---|---|
| How | a shift-and-subtract square root (one result bit per cycle, ≈ 45 cycles) and a shift-and-subtract division (≈ 17 cycles; one extra bit gives the exact round half up), sharing one ≈ 92-bit subtractor | TRAIN_B is split in two commands: the norm pass ends by reporting ‖g‖²; the host computes c and writes it; a second command runs the update pass |
| Hardware | one subtractor, two shift registers, a small counter | none on chip |
| Spec | unchanged | a fifth command, a new register for c, and a host step in the middle of every TRAIN_B |
| Time | ≈ 100 cycles per TRAIN_B | a host round trip per TRAIN_B |

**Decision: (a), bit-serial on chip** (user, 2026-12-18). One ≈ 92-bit subtractor shared by the square root
and the division; ≈ 100 cycles per TRAIN_B. Spec and command set unchanged.

### 9.5 H6.4: the loss values L_obs and L_rew (decided: b)

The spec has the chip report L_obs = (K_OBS/2) Σ w_t ‖ô − õ‖² and L_rew = (K_REW/2) Σ (r̂ − r)² in SF16
registers. Nothing on the chip uses them: they are for the host's monitoring only. On chip they need sums
across elements **inside** a lane (the H6.1 tree only adds across lanes, and the lanes' error vectors have
different exponents).

| | (a) On chip, exact | (b) The host computes them from δô, δr̂ |
|---|---|---|
| How | a new vector-unit operation (sum of squares into a per-lane register); 192 per-window-step sums per loss kept in lane memory and combined with the H6.2 logic; a bit-serial multiply by K/2 | TRAIN_A already writes δô = K_OBS·w_t·(ô − õ) and δr̂ = K_REW·(r̂ − r) to SCR_DELTA, which the host can read; the host forms L_obs = Σ ‖δô‖² / (2·K_OBS·w_t) and L_rew = Σ δr̂² / (2·K_REW) |
| Hardware | one more operation, a per-lane register, a short multiply sequence | none |
| Spec | unchanged | `LOSS_OBS` and `LOSS_REW` removed; the formula above added to the host's duties |
| Accuracy | exact | from the 16-bit stochastically rounded δ: relative error ≈ 10⁻⁴, enough for monitoring |
| Cost | ≈ 2K cycles per TRAIN_A | the host reads ≈ 1K words (5 per record) per TRAIN_A |

**Decision: (b), the host computes them** (user, 2026-12-18). The spec now drops `LOSS_OBS` and `LOSS_REW`
(addresses reserved), gives the host formula in §4.3.3 and lists it among the host's duties. The chip needs no
sum inside a lane.

### 9.6 H6.5: where the gradient reference exponents E_g come from (decided: a)

TRAIN_B shifts every ΔW contribution to its tensor's reference E_g = max over the window-steps of (e_δ + e_in)
(spec §9.3), so E_g must be known before the first tile of a tensor is accumulated. The spec has TRAIN_A find
it and write an 8-word table after the δ records. (E_T, the new largest unit exponent of each tensor, is simply
a running maximum while TRAIN_B writes the units: no choice there.)

| | (a) TRAIN_A tracks it (spec as is) | (b) TRAIN_B finds it in a first pass |
|---|---|---|
| How | 20 maximum registers (one per tensor); whenever TRAIN_A writes a δ record, it compares e_δ + e_in for each tensor that pair feeds; at the end it writes the table | TRAIN_B starts by reading every record header (≈ 1.2K words) and computes the same maxima |
| Hardware | 20 × 16-bit registers, one adder and comparator | the same registers |
| Control | no extra loop: the exponents are already in the exponent file when the record is written | an extra header-reading loop in TRAIN_B |
| Spec | unchanged | the E_g table is removed |
| Time | none | ≈ 1.2K cycles per TRAIN_B |

**Decision: (a), TRAIN_A tracks it** (user, 2026-12-18). 20 maximum registers, updated as each δ record is
written; the 8-word table is written at the end of TRAIN_A. Spec unchanged.

### 9.7 H6 summary (decided 2026-12-18)

| # | Decision |
|---|---|
| H6.1 | Squares for ‖g‖² in the vector unit's multipliers during the round pass; an 8-input adder tree forms each unit's sum |
| H6.2 | The 802 unit sums are kept in lane-memory words 896–1023 and combined after the norm pass, exactly as the spec (max pass, then shift-and-add, ≈ 58 bits) |
| H6.3 | ‖g‖ and c by a bit-serial square root and division sharing one ≈ 92-bit subtractor (≈ 100 cycles) |
| H6.4 | No loss registers: the host computes L_obs, L_rew from δô, δr̂ (spec changed) |
| H6.5 | E_g: 20 running maxima in TRAIN_A; E_T: a running maximum in TRAIN_B |

The scalar unit is small sequential logic: the adder tree, a ≈ 58-bit accumulator, the shared subtractor and
about 21 exponent registers. It adds ≈ 25K cycles per TRAIN_B.

### 9.8 Scalar-unit RTL (`wm3_scalar`, built 2026-12-19)

`rtl/v3/src/scalar/wm3_scalar.v`, plus one more vector-unit operation, SQSUM, for the squares (H6.1). The
scalar unit is small sequential logic. Like the vector unit, it runs one command at a time from `start` to
`done`.

#### Block diagram

![Scalar unit: unit sums, the clip factor, the E_g and E_T registers](img/v3hw_scalar_unit.svg)

| Part | What it does |
|---|---|
| SQSUM (in the vector unit) | NormAcc of the job list. The lanes square the unit's gradient values with their multipliers. An 8-input adder tree in the pass engine adds the 8 squares of each cycle to a 48-bit sum. The result S (< 2³⁹, exact) and its exponent 2e come out with `done`. |
| NPUT | Writes S and 2e to lane-memory word 896 + u/8, bank u mod 8 (H6.2), in 1 cycle. |
| CLIP, sweep 1 | Reads the stored sums, one word (8 units) per cycle, and finds E_c = max over nonzero S of (E + bitlen S) − 47. If every S is 0: GNORM = 0, c = 1. |
| CLIP, sweep 2 | Reads them again. Each S is lined up on E_c (left shift exact, right shift round half up) and added to a 64-bit total (802 terms of ≤ 47 bits). |
| Square root | E_c is made even (the total doubled). R = isqrt(tot · 2³²), restoring, one result bit per cycle: 48 cycles. GNORM = R · 2^(E_c/2 − 16) in SF16. |
| Division | Q = ⌊CLIP_M · 2⁶⁴ / R⌋, restoring, one quotient bit per cycle: 80 cycles. If CLIP ≥ ‖g‖ then c = 1, otherwise c = Q · 2^(CLIP_E − p − 64) in SF16. The remainder decides the rounding exactly. |
| E_g registers | 20, one per tensor (H6.5). EGMAX takes the maximum over the enabled lanes of e_δ + e_input (no input: e_δ). Cleared at the start of TRAIN_A; a tensor never updated reads as 0. |
| E_T registers | 20 (H6.5). ETMAX keeps the maximum of the new exponents of the units stored in TRAIN_B. |

SF16 (M, E) means M ≤ 32767 on the finest grid, rounded half up, the same as `golden_v3.frac16`. Both results
need only one shared rule: take the top 15 bits, step one more bit if the value would round above 32767, and
round half up.

#### Commands

| `cmd` | Name | Inputs | Cycles |
|---:|---|---|---:|
| 0 | CLR | — | 1 |
| 1 | EGMAX | `tensor`, `ea_in`, `eb_in`, `b_v`, `lane_en` | 1 |
| 2 | ETMAX | `tensor`, `e_in` | 1 |
| 3 | NPUT | `unit`, `s_in`, `e_in` | 1 |
| 4 | CLIP | `unit` = number of units, `clip_m`, `clip_e` | 342 for 802 units: 2 × 101 reads + 48 + 80 + a few |

#### Ports

| Port | Width | Meaning |
|---|---:|---|
| `clk`, `rst_n` | 1, 1 | clock; asynchronous active-low reset (control and register valid bits) |
| `start`, `cmd` | 1, 3 | start a command (when not `busy`) |
| `tensor` | 5 | tensor index, the order of `golden_v3.TENSORS` |
| `ea_in`, `eb_in`, `b_v`, `lane_en` | 8 × 16, 8 × 16, 1, 8 | EGMAX: exponent-file values of δ and of the input, input present, enabled lanes |
| `e_in` | 16 | ETMAX: the exponent; NPUT: the sum's exponent 2e |
| `unit`, `s_in` | 10, 40 | NPUT: unit index and sum; CLIP: number of units |
| `clip_m`, `clip_e` | 16, 16 | the CLIP register (SF16) |
| `busy`, `done` | 1, 1 | command running; one-cycle pulse at the end |
| `gnorm_m`, `gnorm_e`, `c_m`, `c_e` | 16 each | CLIP results: GNORM and register C |
| `rd_tensor`, `eg_rd`, `et_rd` | 5, 16, 16 | read port for the sequencer, which writes the E_g table (TRAIN_A) and the E_T table (TRAIN_B) to SRAM |
| `l_en`, `l_we`, `l_addr`, `l_wdata`, `l_rdata` | 1, 8, 10, 512, 512 | port L, shared with the vector unit (one user at a time, H3.1); read latency 2 |

#### Time per TRAIN_B

| Part | Cycles | H6 estimate |
|---|---:|---:|
| SQSUM (708 tile units × 32 values per lane, 94 bias units × 2; measured 3.4 cycles per value) | ≈ 78K | 23K (H6.1, done inside the round pass) |
| NPUT (802 × 1) | ≈ 0.8K | — |
| CLIP | 342 | ≈ 1,700 (H6.2 + H6.3) |
| **Total** | **≈ 79K (0.4 ms)** | ≈ 25K |

SQSUM is a pass of its own (the job list has NormAcc as a separate job) instead of riding on the round pass as
H6.1 assumed. That costs ≈ 55K more cycles per TRAIN_B, ≈ 2% of the vector unit's 2.84M. It is not in the
§14.33 count (that counted vector-unit passes only): the worst step becomes ≈ 7.88M cycles, 39.4 ms of 45 ms. CLIP is faster than estimated because sweep 2 adds 8 units per cycle.

#### Implementation

| Item | Value |
|---|---|
| Language | Verilog-2005, lint clean (Verilator `-Wall`) |
| Registers | 20 + 20 exponent registers (16 bit) with valid bits; 64-bit total; square root 3 × 96 bit; division 80-bit quotient, 80-bit shifted numerator, 49-bit remainder; ≈ 0.8 Kbit in all |
| Logic | one 96-bit subtractor for the square root and one 49-bit one for the division; sweep logic for 8 units per cycle (8 bit-length finders, 8 shifters, an 8-input adder); the SF16 normalizer (bit length of 80 bits, shifts) |

The sweep logic is the largest part, because it handles 8 units per cycle. A version doing one unit per cycle
would be about 8 times smaller and take ≈ 1.7K cycles more per TRAIN_B. That trade can be made in H10.3 if area
is tight. The square root and division could also share one subtractor (H6.3 assumed one); they are kept
separate here for simplicity, since together they are less than 150 bits of logic.

#### Verification

`make -C rtl/v3 run_scalar` (part of `make test`) replays a command stream from
`rtl/v3/scripts/gen_scalar_vectors.py` on a model lane memory with read latency 2:

| Source | What is checked |
|---|---|
| TRAIN_A (golden job list) | all 576 EGMAX updates with their real exponents and lane masks, then all 20 E_g values |
| TRAIN_B (golden job list) | the 802 real unit sums (NPUT) and the clip: GNORM and c bit-exact; all 802 ETMAX updates, then all 20 E_T values |
| 40 synthetic clip cases against `golden_v3.clip_from_sums` | 1 to 802 units, exponent spreads up to ± 200, zero sums, an all-zero gradient, CLIP = 0: c < 1 in 16 cases, c = 1 in 22 |

All 41 clips and 40 register checks are bit-exact. SQSUM is checked in `make run_vec`: 37 captured unit sums
(1,262 vector-unit passes in all, all bit-exact).

---

## 10. H7: AdamW unit (decided 2026-12-18)

### 10.1 What AdamW must do (fixed by the spec, no choice)

For each of ≈ 180K elements in the update pass, unit by unit (spec §4.3.6, §9.3):

| Step | Operation |
|---|---|
| g = c · ΔW | multiply, round to 16 bits (stochastic) |
| m ← β1 m + (1 − β1) g | two multiplies, a sum; round to INT8 with a new unit exponent (stochastic) |
| v ← β2 √v² + (1 − β2) g² | decode √v from its log8 code, square, two multiplies, a sum |
| √v → log8 code | a base-2 logarithm with 4 fraction bits (stochastic, 5 random bits) |
| W ← W − ALPHA · m · 2^(−log √v) − LRWD · W | two multiplies, a shift by each element's own code, a sum; round to INT16 with a new unit exponent (stochastic) |

Each unit's W, m and √v are read from SRAM and written back (≈ 256 port-B words per unit, ≈ 0.2M cycles per
TRAIN_B, the same for every option below). The new m and W need their unit maximum before rounding, so each
unit needs a max pass and a round pass, as in H5.3.

### 10.2 H7.1: which hardware runs AdamW (decided: a)

| | (a) The vector unit, as more passes | (b) A dedicated AdamW pipeline |
|---|---|---|
| How | the unit's 256 elements are spread over the 8 lanes (32 each); AdamW is a pass list like any other job (H5.6) | its own pipeline, one element per cycle, all steps in one go |
| New hardware | three more operations per lane: log8 decode (a 16-entry table of 2^(k/16)), log8 encode (leading-one detect plus a 16-entry compare), and a shift by a per-element amount (the existing aligner, amount taken from an operand) | ≈ 7 multipliers, adders, the log8 encode and decode, its own rounders and RNG |
| Time per TRAIN_B | ≈ 12 passes + 2 max passes × 32 cycles ≈ 450 cycles per unit ≈ 0.36M | 2 passes × 256 ≈ 512 cycles per unit ≈ 0.41M |
| Control | the same pass sequencer as the rest of the vector unit | a second datapath with its own control |

Under H3.1 (one thing at a time) neither overlaps with port-B traffic, so the dedicated pipeline is not faster.

**Decision: (a), the vector unit** (user, 2026-12-18). AdamW is a pass list; each lane gets three more
operations (log8 decode, log8 encode, per-element shift). ≈ 0.36M cycles per TRAIN_B.

### 10.3 H7.2: products wider than the lane multiplier (decided: a)

The lane multiplier is 16 × 16 and sums are 40 bits (H5.2, H5.5). The v2 AdamW (`_apply`, which the spec
follows) forms some products exactly that do not fit:

| Product (v2) | Width |
|---|---|
| g² · (1 − β2), with (1 − β2) = 16777 · 2⁻²⁴ | 30 × 15 bits → 45 bits |
| √v² · β2, with √v² from a table and β2 in Q24 | 16 × 24 bits |
| m · β1, β1 = 58982 · 2⁻¹⁶ | does not fit a signed 16-bit operand |
| m · (table value for 2^(−frac)) · ALPHA | three factors, 8 × 16 × 16 bits |

| | (a) Round between products, rewrite with small constants | (b) Wider lane datapath, v2 exact |
|---|---|---|
| How | every product is rounded to 16 bits (round half up) before it is multiplied again; β·x is formed as x − (1 − β)·x so every constant is a 16-bit mantissa ((1 − β1) = 6554 · 2⁻¹⁶, (1 − β2) = 16777 · 2⁻²⁴, the same values as now) | each lane gets a ≈ 32 × 24-bit multiplier and ≈ 56-bit sums, so v2's products are exact |
| Hardware | none more | 8 multipliers about 3 times larger, and wider adders and staging, used only by AdamW |
| Spec | §9.3 lists the intermediate rounding points; the golden model follows them | unchanged |
| Accuracy | each extra rounding is ≈ 2⁻¹⁶ relative, far below the rounding of m to INT8 (2⁻⁷) and of √v to log8 (2^(1/16) steps) | exact as v2 |
| Time | ≈ 4 more passes per unit, ≈ +0.1M cycles per TRAIN_B (0.5 ms) | none more |

**Decision: (a), round between products** (user, 2026-12-18). Written into the spec (§9.3, AdamW bullet):
β·x = x − (1 − β)·x; g² is shifted right by 15 and m·N16 by 8 (round half up, a fixed shift, so no max pass)
before the next multiply; the tables P8 = 2^(j/8) and N16 = 2^(−j/16) are stored in Q14 (v2 used Q15, whose
1.0 does not fit a signed 16-bit operand). With these, m needs no intermediate rounding at all (8 × 13 and
16 × 13-bit products are exact). Every AdamW product now fits the lane multiplier.

### 10.4 H7 summary (decided 2026-12-18)

| # | Decision |
|---|---|
| H7.1 | AdamW runs on the vector unit as a pass list; each lane gains log8 decode, log8 encode and a per-element shift |
| H7.2 | Every product fits 16 × 16: β·x = x − (1 − β)·x, two fixed-shift roundings (g², m·N16), tables in Q14; written into spec §9.3 |

No other choices remain: the log8 tables (P8, N16 and the encoder's table) are constant logic in each lane, like
the tanh table (H5.7); the random draws come from each lane's ARX32 (H5.4); each unit's new m, W and √v top T
use a max pass, then a round pass (H5.3). Time: ≈ 0.46M cycles per TRAIN_B for the AdamW passes, plus the W
and OPT traffic on port B (≈ 0.2M); H10 rechecks the TRAIN_B total.

---

## 11. H8: memory interface (decided 2026-12-18)

H8 decides how the core forms addresses and moves data on its two memory ports: port B (the shared SRAM, 64 bit,
one access per cycle, `MEM_LAT` = 2 after H8.2) and port L (the lane memory, 8 banks, one shared address, `L_LAT` = 2).
Which lane-memory slot holds which vector (the slot map) belongs to H9.

### 11.1 The access patterns (fixed by the spec and H3–H7, no choice)

| # | Pattern | Port | Shape |
|---|---|---|---|
| P1 | Weight tiles, row order (mode 1) | B | contiguous: 64 words per tile, tiles in a row block one after the other |
| P2 | Weight tiles, column order (mode 2, Wᵀ) | B | tile (i, j) at base + (i·n_cb + j)·64: three nested counters |
| P3 | Record fields per lane: SCR_ACT and SCR_DELTA writes, their reads in the backward pass, TRAIN_IN, REF_IN/REF_OUT | B | base + b·(lane stride) + t·(record size) + field offset + word |
| P4 | TRAIN_B record walk: per record 2 header words, then δ[R] (4 words) and input[C] (4 words) from two regions; assimilate records skipped when v_t = 0 | B | three interleaved streams, data-dependent skip |
| P5 | AdamW: W tile, m tile, √v tile and their exponent entries per unit, read then written back | B | contiguous pieces in 3 places |
| P6 | Lane-memory sweeps: a slot or the staging area, word by word, all banks at once; a record word to or from one bank | L | slot base + word counter |

Every word moved between the two ports is one port-B word ↔ one bank word (both 64 bit, same 4-value
packing), so the data path between them is a plain register; only the bank enable changes. **Exception found in
the RTL (§11.5): UNITIO.** A TRAIN_B unit's elements are spread over the lanes (element 8k + l in lane l), so a
W word (4 consecutive elements) belongs to 4 different lanes; UNITIO goes through a small fixed-wiring gather
buffer instead.

### 11.2 H8.1: how addresses are generated (decided: b)

| | (a) One generic loop generator per port, plus a TRAIN_B record walker | (b) Dedicated counters per pattern |
|---|---|---|
| How | a block with a base and 3 nested (count, stride) pairs, loaded per transfer from the command tables (H9), covers P1, P2, P3, P5 on port B; a second copy covers P6 on port L. P4 gets its own small walker (header, δ, input pointers and the v_t skip) | each pattern has its own counters inside the command FSMs: ≈ 5 address blocks on port B and 1–2 on port L |
| Hardware | 2 generic generators (each ≈ 3 counters and an adder tree of 4 terms) and the walker | ≈ 6–7 smaller blocks |
| Where the patterns live | as table entries, next to the pass lists of H5.6 | in RTL, one block per pattern |
| Verification | the generator is tested once; each pattern is a table entry checked against the golden model's addresses | each block tested on its own |

**Decision: (b), dedicated counters per pattern** (user, 2026-12-18; the report had recommended (a)). Each
pattern P1–P6 gets its own small address block in the RTL, next to the command logic that uses it: no address
tables, and each block is simple enough to read and test on its own. A new access pattern needs an RTL change.
Incremental pointers replace every multiplication (next lane = + lane stride, next step = + record size).

### 11.3 H8.2: memory read latency (decided: b, fixed at 2)

The spec lets the SRAM read latency `MEM_LAT` and the lane-memory latency `L_LAT` each be 1 or 2 cycles (an RTL
parameter), so the core works with or without registered memory outputs.

| | (a) Keep both as parameters (1 or 2) | (b) Fix both at 2 |
|---|---|---|
| Core | every read carries a tag down a delay line whose length is the parameter | the same delay line, fixed length |
| Verification | every test runs in up to 4 latency combinations | one combination |
| Timing at 200 MHz | with latency 1 the SRAM access, wiring and the core's first logic stage must fit one 5 ns cycle; the 2 MB SRAM is many macros plus a read mux | the memory output is registered: a full cycle for the core's logic |
| Speed | 1 cycle less at the start of each burst | ≈ 1 cycle more per burst or pass that waits on its first read: ≈ 15K cycles per TRAIN_A (record fields and vector-unit passes), ≈ 0.3% |
| Spec | unchanged | `MEM_LAT` = `L_LAT` = 2; the memories must have registered outputs (or a register in front of the core); `CFG_INFO[11:8]` reads 2 |

**Option (c), raised by the user: fix both at 1.** Standard compiler SRAM macros are synchronous with a 1-cycle
read: the address is clocked in, the data is valid before the next edge. Fixing 1 keeps one configuration (like
(b)) and costs no cycles (like (a)). It needs one rule in the core: **`mem_rdata` and `l_rdata` go straight into
flip-flops**, with no logic in front of them. Then the path is the same one (b) would have, only with the
register inside the core instead of at the memory:

| Path in one 5 ns cycle | Lane memory (8 banks of 8 KB) | SRAM (2 MB) |
|---|---|---|
| macro access | ≈ 1 ns | ≈ 1.5 ns per macro |
| select among macros + wiring to the core | short (one macro per bank) | the 2 MB is ≈ 32 macros: a 32-to-1 read mux and mm-scale wires, ≈ 1–2 ns |
| verdict | comfortable | probably fits; checked in H10 (if it does not, the SRAM side adds its own output register and the core must change to latency 2) |

Revised view: (c) is as simple as (b) and slightly faster. Its only risk is the SRAM read-mux path, which the
core does not control.

**Decision: (b), both fixed at 2** (user, 2026-12-18). Both memories have registered outputs; the 2 MB SRAM's
read mux gets its own cycle, so its timing does not depend on the core. One configuration to verify; cost
≈ 0.3% cycles (≈ 0.08 ms per TRAIN_A). The spec now gives `MEM_LAT` = `L_LAT` = 2 (§7.1, §7.1b) and
`CFG_INFO[11:8]` reads 2.

### 11.4 H8 summary (decided 2026-12-18)

| # | Decision |
|---|---|
| H8.1 | Dedicated address counters per access pattern (P1–P6), incremental pointers, no address tables |
| H8.2 | Read latency fixed at 2 on both ports (registered memory outputs) |

Fixed by earlier decisions, no further choice:
- **Port B scheduling.** H3.1 allows at most one port-B stream beside the MAC issue (the weight-tile prefetch,
  or the TRAIN_B record prefetch); all other traffic runs in its own phase. So port B never has two users in a
  cycle and needs no arbiter: each phase's counter block drives it alone.
- **Port B ↔ port L.** One SRAM word is one bank word (same packing); the path is a register and a bank enable.
  Except UNITIO, which uses a 512-bit gather buffer (§11.5).
- **Partial writes.** Single exponent-table entries (unit exponents, m exponents, √v tops, E_T) are written with
  `mem_be` (2 bytes); all other writes are full words.

### 11.5 Address-generator RTL (`src/agen`, built 2026-12-19)

![Address generators: one block per access pattern](img/v3hw_agen.svg)

Each access pattern of §11.1 is one small block (H8.1 b). A block is started by the sequencer with one job
(tensor, field, unit, slot, lane enables) and then gives **one access per cycle**: the port-B address, write
enable and byte enables, what the word is (data word, exponent entry, header), and where it goes in the lane
memory (word and bank). The consumer takes an access when it is ready (`adv`), so a block can be stalled at any
time. All pointers are running sums: no multiplier, except one small 5 × 9-bit product per field transfer
(record number × record size).

| Block | Pattern | Stream for one job |
|---|---|---|
| `wm3_ag_tile` | P1, P2: MATVEC weights | the tensor's E_T; mode 1: per row block the bias block (exponent entry + 4 words), then each tile of the row (exponent entry + 64 words, tiles one after the other); mode 2 (Wᵀ): column-block major, next tile = + n_cb · 64 words |
| `wm3_ag_field` | P3: LOAD / STORE of a record field | per lane (enabled lanes; or lane 0 only for INFER; or one block for the E_g table): record base = region base + lane · lane stride + record · record size; the exponent entry (if the field has one), then the words, each to lane-memory word slot + w of that lane's bank. The s8 field of record 24 (the window tail) sits at word 1 |
| `wm3_ag_grad` | P4: TRAIN_B record walk | the tensor's E_g; then per lane b, per step t: the TRAIN_IN header (only for tensors with an assimilate pair; its v_t bit comes back 2 cycles later and decides whether the assimilate pairs are taken); per gradient pair the δ field's exponent entry and its row block R (≤ 4 words), then for a weight tile the input's exponent entry and its column block C (≤ 4 words) |
| `wm3_ag_unit` | P5: UNITIO | W exponent entry, W words (64 or 4), m exponent entry, m words (32 or 2), √v code words (32 or 2), unit top entry; load or store |
| `wm3_ag_ucnt` | TRAIN_B unit counter | u = 0 … 801 → (tensor, R, C), counting C to n_cb, then R to n_rb, then the tensor |

P6 (lane-memory sweeps of the vector and scalar passes) needs no block here: `wm3_vec` and `wm3_scalar`
already make their own port-L addresses (§8.10, §9.8).

**Layout constants are generated.** `src/agen/wm3_layout.vh` is written by the vector generator from the golden
model's layout: the tensor shapes and offsets, one descriptor per (command, record field) (region, lane stride,
record stride, offset, word count, exponent entry, lane rule) and one per gradient pair (spec 7.2). These are
constant logic (a `case` on the field number), not a table in memory; a layout change regenerates the header.

**The UNITIO gather buffer (found while building P5).** TRAIN_B spreads a unit's 256 elements over the 8 lanes:
element 8k + l sits in lane l at position k (that is how the golden model and the vector unit see a unit). An
SRAM word holds 4 neighbouring W values, which therefore belong to 4 different lanes. So W words cannot go
word-for-word into one bank as §11.1 assumed. Fix, with no choice to make: a 512-bit buffer (one lane word
for each of the 8 banks) with fixed wiring. On a load, 8 W words fill it (word w goes to lanes 4·(w mod 2) …
+3 at position w / 2 mod 4), then it is written to all 8 banks at once; m and code words are 8 one-byte values,
one per lane, so 4 of them fill a lane word. A store runs the same wiring backwards. The address block gives
each word's lane-memory word and its position in the buffer. Cost: ≈ 0.5 Kbit of flip-flops and a few
multiplexers; time unchanged (the buffer is written once per 8 or 4 SRAM words).

**Timing (cycles with no stalls).**

| Block | Control cycles | Effect |
|---|---|---|
| tile | none: 64 words per tile back to back | port B at 100% |
| field | 1 per lane | ≈ 4.5% over the words moved |
| grad | per step: 1 (next step) + 1 per pair + 1 (end), and 1 + 2 for the header read where the tensor has an assimilate pair | a record takes 13 cycles (10 words), 16 when it is a tensor's only (assimilate) pair: within the 16 MAC cycles per record, so the 2-entry record buffer (H4.4) hides it. A skipped step (v_t = 0) still costs ≈ 6 cycles with no MAC work: at most ≈ 0.18M cycles per TRAIN_B (313 units × 96 skipped steps in the test window), ≤ 0.9 ms |
| unit | none | 131 cycles per tile unit |

**Verification.** `scripts/agen_model.py` is a Python model of each block's stream.
`scripts/gen_agen_vectors.py` first proves the model right against the golden model: every LOAD's words hold
exactly the values the golden job loads (1,247 field transfers of INFER, REFRESH, TRAIN_A); every STORE writes
exactly the bytes the golden job writes; every tile stream holds the tensor's tiles, exponents and bias (20
streams); every GRADUNIT walk holds the gradient pairs of `grad_pairs`, with the same v_t skips (all 802 units);
every UNITIO stream holds the unit's W, m and codes (all 802 units). It then writes 1,286 jobs and their
391,566 expected accesses. `tb/tb_agen.v` runs them on the RTL with the consumer taking 3 accesses in 4 (and
again with no stalls), answering header reads with latency 2, and compares every access: **all match**
(`make run_agen`). A deliberately broken v_t skip is caught. Lint is clean.

---

## 12. H9: control (decided 2026-12-18)

### 12.1 What the control must do (fixed by the spec and H3–H8, no choice)

| Job | Where it comes from |
|---|---|
| AXI4-Lite register block: `CMD`, `STATUS`, `ERR`, `IRQ_EN`, base addresses, scalars, `irq` | spec §8 |
| Start one of four commands (INFER, TRAIN_A, TRAIN_B, REFRESH), run it to completion, raise done | spec §6, D6, D14 |
| Walk each command's steps in order: time steps t (forward 0→23, backward 23→0), layers, row blocks, TRAIN_B tensors → tiles → records, AdamW per unit | H3 |
| For each step, start the right block: MAC issue (mode, tensor), drain, a vector-unit pass (operation, source and destination slots), a record transfer, a scalar-unit job | H2, H5–H8 |
| Skip assimilate work when v_t = 0 (per lane mask in TRAIN_A, record skip in TRAIN_B) | H3.6, H8 P4 |
| Keep the slot map (which lane-memory words hold which vector) and the exponent file | H4, spec §7.1b |
| Keep the random draws in the golden model's order | spec §9.4 |

Each command is a fixed sequence of a few hundred distinct steps (TRAIN_A's time-step body alone has ≈ 30
matrix products, ≈ 150 vector-unit passes and ≈ 40 record-field transfers), repeated by a few loops.

### 12.2 H9.1: how the command programs are written (decided: b)

Both options are fixed at design time (nothing the host can load), so the spec's "hard-wired control, no
microcode" holds either way.

| | (a) One hand-written FSM per command | (b) One step sequencer walking a constant step table |
|---|---|---|
| How | each step is an FSM state in RTL; loops are counters around groups of states | each step is one table entry {kind, tensor or operation, source and destination slots, flags}; one small sequencer reads entry n, starts the block it names (each block keeps its own dedicated address counters, H8.1), waits for done, goes to n + 1; loop entries jump back with a counter |
| Size | ≈ 400–600 states over 4 FSMs | one sequencer (≈ 10 states) + a table of ≈ 400–600 entries, synthesized as constant logic |
| Where the order is written | in the RTL, by hand | in one Python list from which a script writes both the table (Verilog) and the golden model's operation order |
| Golden-model match (rounding order, random-draw order, slot map) | checked by simulation only | the same list drives both, so the order matches by construction |
| A changed formula | edit FSM states | edit the list, regenerate |

**Decision: (b), a step sequencer and a constant step table** (user, 2026-12-18). One Python list per command
is the single source: a script writes the table (Verilog constants) and the golden model's operation order from
it. The spec's §10 now reads "one step sequencer walking a fixed step table (constant logic), no loadable
microcode".

### 12.3 H9.2: how much one table entry does (decided: a)

| | (a) Coarse: one entry = one whole job | (b) Fine: one entry = one tile or one row block |
|---|---|---|
| Example: a matrix–vector layer | one entry {MATVEC, tensor, mode, source slot}: the MAC-side block walks the row blocks and tiles, issues, drains and starts the max pass by itself (its address counters already know the tensor shapes, H8.1) | one entry per row block and per tile, with table loops around them |
| Table size | ≈ 400–600 entries (the estimate above) | several thousand entries, or deep loop nesting in the table |
| Sequencer loops | 2 levels: the time step t (TRAIN_A, REFRESH), and pass × unit in TRAIN_B (2 × 802) | 4–5 levels |
| Blocks | each block runs its own inner loops (it has the counters anyway) | blocks are simpler: one tile or one row block per start |
| Golden-model order | the list still names every job in order; the inner loop order is fixed in each block (and in the golden model) | every inner step visible in the list |

**Decision: (a), coarse entries** (user, 2026-12-18). One entry starts one whole job (a layer's product, a
vector-unit pass, a record transfer, a TRAIN_B tile walk, a scalar job); the block runs its own inner loops in
the fixed order of §6.2. The sequencer has two loop levels.

### 12.4 H9 summary (decided 2026-12-18)

| # | Decision |
|---|---|
| H9.1 | One step sequencer walking a constant step table per command, generated with the golden model's order from one Python list |
| H9.2 | Coarse entries: one entry = one whole job; the sequencer loops over t (TRAIN_A, REFRESH) and over pass × unit (TRAIN_B) |

Fixed by earlier decisions, no further choice:
- **Slot map.** The generating script assigns lane-memory slots offline, reusing a slot once its vector is no
  longer needed, and checks that every command fits in words 0–511 (H4 estimated the largest live set at
  ≈ 1,550 of 2,048 values per lane). No allocation logic on chip.
- **Lane masks.** Assimilate entries carry a flag; the sequencer then sets `lane_en` from the lanes' v_t
  (read with TRAIN_IN). INFER entries enable lane 0 only.
- **Random draws.** With 8 generators in step (H5.4), the k-th value of lane l in a pass uses draw
  `RNG_CTR` + 8k + l, and every lane draws even when masked, so the counter simply advances by 8 per value.
  Added to the spec (§9.4) as the definition the golden model follows.
- **Command start and errors** as the spec (§8): `CMD` while busy → `E_BUSY`; an unknown code → `E_OPC`.

### 12.5 Sequencer and register RTL (`wm3_seq`, `wm3_regs`, built 2026-12-19)

![Step sequencer and the AXI4-Lite registers](img/v3hw_seq.svg)

**`wm3_regs`: the AXI4-Lite registers of spec §8.** One transaction at a time; byte enables are honoured.
A `CMD` write with code 1–4 starts the command; while the core is busy it is ignored and sets `ERR = E_BUSY`;
any other code sets `ERR = E_OPC`. `STATUS` bit 1 (done) and `ERR` are cleared by writing 1s.
`irq = IRQ_EN[0] and STATUS.done`. `CYCLES` counts the cycles of the last command; `TRAIN_STEP` goes up by one
when a TRAIN_B ends. The core writes `GNORM` and `RNG_CTR` through small write ports.

**`wm3_seq`: the step sequencer (H9.1 b, H9.2 a).** It walks the step table from the command's first entry
to its END, one entry at a time:

| Entry | What the sequencer does | Cycles |
|---|---|---|
| LOOP | loads the counter (k iterations) and the loop variable: 0, or k − 1 for the backward pass | 2 |
| ENDLOOP | next iteration (jump back, variable ± 1) or fall through (variable back to 0) | 2 |
| a job | latches the job's lanes, pulses `job_start` with the entry and the loop variable, waits for `job_done` | 2 + the job |
| END | clears busy, pulses done (→ `STATUS.done`, `irq`) | 2 |

The table has no nested loops (TRAIN_A has two loops one after the other, TRAIN_B too), so one counter is enough.

It also keeps the state that all jobs share:

| State | Size | Rule |
|---|---|---|
| Flags v, first | 2 × 8 bit | Set from the header words a LOAD reads: INFER's header gives v (bit 0) and first (bit 1) for lane 0; a TRAIN_IN header gives v_t (bit 31) for its lane |
| Lane enables | 8 bit | Lanes on (INFER: lane 0; other commands: all 8), then the entry's condition: all, first, not first, or v |
| Exponent file | 15 entries × 8 lanes × 16 bit | One entry per slot exponent (the slot map of H9 gives each slot its entry; index 15 = per-element exponents in the staging words). The job's operands a, b, d, d2 read it, stable during the job; a job writes its result exponents back, only in its enabled lanes (masked lanes keep the old value, as the golden model's slots do) |
| MAX registers | 2 × 8 × 24 bit | `top` and `emin` of the vector unit, taken from it when a MAX pass ends |
| SF16 register mux | — | The scalar an entry names: K_OBS, K_REW, CLIP, ALPHA, LRWD, or the clip factor C from the scalar unit |

**Control time.** 2 cycles per job: ≈ 12K cycles per TRAIN_A (6,006 jobs) and ≈ 51K per TRAIN_B (24,061 jobs,
mostly the 2 × 802 unit loops). That moves the worst step from ≤ 40.3 to ≤ 40.6 ms of 45 ms.

**Verification.** `scripts/gen_seq_vectors.py` runs all four commands on the golden interpreter with the
lane-memory model of the step table (PhysMixin, which has exactly this exponent file) and records each job in
order: its table entry, loop variable, enabled lanes, the exponents it reads from each operand, the exponents it
writes, and the header words it loads. `tb/tb_seq.v` starts the commands through AXI4-Lite and plays the other
blocks from that record (with random extra delay before `job_done`). For all **30,400 jobs** of INFER, REFRESH,
TRAIN_A and TRAIN_B the entry, the loop variable, the lane enables and every exponent read match. It also checks
the ID and CFG_INFO values, register read-back with byte enables, E_BUSY during a command, E_OPC, STATUS done and
irq set and cleared, and TRAIN_STEP. Three deliberately broken versions (exponent writes not masked, the v
condition ignored, the backward loop counting up) each fail. Lint is clean.

**Integration.** The blocks that run the jobs around the sequencer are described in §12.6.

### 12.6 Core integration (`wm3_core`, built 2026-12-19)

![The core: registers, sequencer, job controllers, compute blocks and the two memory ports](img/v3hw_core.svg)

`rtl/v3/src/core/wm3_core.v` is the whole core between the AXI4-Lite port and the two memories (SRAM on port B,
lane memory on port L; both outside the core). Only one job runs at a time (H3.1), so each memory port is a
plain multiplexer that follows the block running the job. Four small job controllers connect the address
generators of §11.5 to the compute blocks:

| Controller | Jobs | What it does |
|---|---|---|
| `wm3_jx_fld` | LOAD, STORE, ZERO, STORE E_g; the E_T store at the end of TRAIN_B | Runs the field stream (`wm3_ag_field`) through a 2-stage access pipe. LOAD writes each value into its lane's word and takes the exponent from the field's entry, a fixed value or the value's own word (INFER o_hat, r_hat; TRAIN_A's activation r_hat); header words go to the sequencer's flags. STORE reads the lane word, then writes port B two cycles later, writing 0 past the field's real length. ZERO writes 0 and the "empty" exponent. The E_g and E_T tables come from the scalar unit, 4 per word. |
| `wm3_jx_mv` | MATVEC | The tile stream (`wm3_ag_tile`) fills a 2-tile weight buffer and the bias buffer. Per tile row: read the inputs (4 lane words), 8 DOT issues per row of the tile (128 per tile, or none when the whole tile row would shift out), wait 3 cycles, drain into the 40-bit staging words, write the result exponent x_e + E_T. |
| `wm3_jx_gu` | GRADUNIT | The record walk (`wm3_ag_grad`) fills a 2-entry record buffer (δ block, input block, their exponents; missing words stay 0). A weight record is 16 OUTER issues (δ_i × 16 inputs into row i), a bias record one issue (1 × 16 δ values into row 0, H3.10); records follow each other with no gap. W_a's input is re-rounded to 8 bit per record (G10). Then two drains: the magnitude OR (→ the rounding shift), then round to 16 bits and write the unit lane-interleaved (element 8k + l → lane l, position k), exponent E_g + s. |
| `wm3_jx_ui` | UNITIO load / store | The unit stream (`wm3_ag_unit`) through the 512-bit gather buffer: 8 W words or 4 m / code words make one lane word in all 8 banks. Load writes the three exponents (W → a, m → b, codes → d) and the unit top T for DEC; store writes the words and the entries from a and b and T_n from the vector unit. |

The other jobs need no controller of their own:

- VPASS starts the vector unit directly. When the pass ends, the core writes its result exponents (d, then d2)
  into the exponent file.
- NORMACC is a SQSUM pass on the vector unit, then NPUT on the scalar unit. Its length is the unit's
  (32 or 2 values per lane), like every `ulen` pass.
- EGMAX and CLIP start the scalar unit. CLIP returns the clip factor C, which goes to the sequencer's register
  mux, and GNORM, which goes to the registers.
- A UNITIO store ends with ETMAX on the stored W exponent.

The TRAIN_B unit loops count u = 0, 1, 2, …, so the unit counter `wm3_ag_ucnt` follows the loop variable and
gives the unit's tensor, R and C, with no unit table. TRAIN_B ends with the E_T table written to W; busy stays set
until that write is done.

**Verification: all four commands end to end.**
- `rtl/v3/scripts/gen_core_vectors.py` runs each command on the golden interpreter, using the lane-memory model
  of the step table (PhysMixin). It writes the SRAM image before and after, the register writes, and a checksum
  per job of the values that job writes in its enabled lanes.
- `tb/tb_core.v` loads the image, writes the registers over AXI4-Lite, and runs the command. The lane memory
  starts filled with stale values. It checks each job's checksum as the job ends, then compares the whole SRAM
  image.
- `make run_core` (part of `make test`):

| Command | Jobs | SRAM image | Cycles |
|---|---:|---|---:|
| INFER | 83 | matches | 125,288 |
| REFRESH | 250 | matches | 433,754 |
| TRAIN_A | 6,006 | matches | 6,321,009 |
| TRAIN_B | 24,061 | matches | 6,611,362 |

**Where the cycles go** (millions; the sequencer itself is 2 cycles per job):

| Command | MAC side | Vector unit | Fields / unit I/O | Scalar, norm | Control |
|---|---|---:|---:|---:|---:|
| TRAIN_A | MATVEC 5.20 (issue 4.77, inputs 0.22, drain 0.09, tile waits 0.06) | 0.86 | 0.25 | 0.001 | 0.006 |
| TRAIN_B | GRADUNIT 4.59 (issue 3.97, waiting for records 0.56) | 1.72 | 0.20 | 0.05 | 0.027 |

(Vector unit with overlapped groups, G21 b; before the overlap it was 1.65 and 2.96.) The MAC issue counts match
the H3 count. The extra over H10.1 is the vector unit (2.3 cycles per value against the ≈ 1–1.5 assumed) and the
records GRADUNIT waits for: bias records are port-bound (5 words for 1 issue), and each unit's walk starts cold.

---

## 13. H10: timing, cycle count and area check (cycles done; timing and area deferred)

H10 checks the whole design against the budget, in three parts, one at a time: cycles (H10.1), the 200 MHz
timing paths (H10.2) and area (H10.3).

### 13.1 H10.1: cycle count with everything decided in H4–H9

The H3 count (§6.4) plus every addition made since, in millions of cycles:

| Command | H3 count | Added since | Total | At 200 MHz |
|---|---:|---|---:|---:|
| INFER | 0.100 | vector unit, lane 0: 0.005 | 0.105 | 0.53 ms |
| REFRESH | 0.350 | vector unit and max passes, 4 forward steps: 0.015 | 0.365 | 1.8 ms |
| TRAIN_A | 4.53 | vector-unit passes 0.12 (H5); port L shared by staging and vectors 0.06 (H4.5); max passes 0.09 (H5.3); read latency 2: 0.015 (H8.2) | 4.82 | 24.1 ms |
| TRAIN_B | 4.34 | AdamW passes 0.46 (H7.1, H7.2); norm, combine, square root and division 0.025 (H6); read latency 2: 0.01 | 4.84 | 24.2 ms |
| **Step with TRAIN_A** (INFER + TRAIN_A + REFRESH) | | | **5.29** | **26.4 ms of 45 ms** |
| **Step with TRAIN_B** (INFER + TRAIN_B + REFRESH) | | | **5.31** | **26.5 ms of 45 ms** |

The two step types stay balanced. The margin is ≈ 18.5 ms (41%). The softest numbers are the vector-unit pass
counts (rough, ± 50% would move a step by ≈ ± 0.1M cycles) and AdamW (≈ ± 0.2M); H3's TRAIN_B figure may already
hold part of the AdamW time, in which case the total above counts it twice (conservative). Even with all
estimates 0.5M cycles high, a step stays under 29 ms.

**Clock needed.** 5.31M cycles in 45 ms need ≈ 118 MHz with no margin:

| Clock | Worst step | Margin |
|---|---:|---:|
| 200 MHz (spec) | 26.5 ms | 41% |
| 150 MHz | 35.4 ms | 21% |
| 125 MHz | 42.4 ms | 6% |

### 13.2 H10.1 question: the clock target (decided: a)

| | (a) Keep 200 MHz | (b) Lower the target to 150 MHz |
|---|---|---|
| Time margin | 41%: room for estimate errors and later changes | 21% |
| Timing (H10.2) | every path in 5 ns: the 16 × 16 multipliers, 40-bit adders and the 2 MB SRAM path must fit (latency 2 already eases the SRAM) | 6.7 ns: easier, fewer pipeline registers |
| Spec | unchanged | §1 and §10: 150 MHz |
| If a path fails later | fall back to 150 MHz then (the margin allows it) | no further fallback that keeps a margin |

**Decision: (a), keep 200 MHz** (user, 2026-12-18). The 41% margin covers the rough estimates; 150 MHz stays
the fallback if a path does not fit.

### 13.3 H10.2: timing paths at 200 MHz (estimate)

No synthesis tool or cell library is on this machine, so these are estimates from typical 40 nm figures at the
slow corner (flop clock-to-out plus setup ≈ 0.25 ns; 16 × 16 multiplier ≈ 1.8 ns; 40-bit fast adder ≈ 0.6 ns;
40-bit barrel shift ≈ 0.5 ns). The real check is a synthesis run with the ICLAB 40 nm library. Budget: 5 ns.

| Path (register to register) | Logic | Estimate | Verdict |
|---|---|---:|---|
| MAC stage 1: tile buffer read (column mux) → multiplier → `s1_prod` | 128:1 mux + 16 × 16 multiply | ≈ 2.8 ns | fits |
| MAC stage 2: `psum` + two products → round-half-up shift → `s2_add` | 3-input 38-bit add + add + 6-bit barrel shift | ≈ 2.3 ns | fits |
| MAC `psum` loop (accumulate over a tile row) | 3-input 38-bit add | ≈ 1.1 ns | fits |
| MAC stage 3: accumulator read (16:1) → saturating add → write | mux + 40-bit add + clamp | ≈ 1.5 ns | fits |
| Shift amount: exponent file → E_T − e_tile → clamp to 62 | read mux + 16-bit subtract | ≈ 1.2 ns | fits |
| ARX32, 6 rounds in one cycle | 6 × (16-bit add + XOR) | ≈ 2.7 ns | fits |
| Scalar unit: 92-bit subtract (square root, division) | one 92-bit adder | ≈ 1.1 ns | fits |
| Scalar unit: shift and add into the 58-bit ‖g‖² register | shift + 58-bit add | ≈ 1.4 ns | fits |
| Sequencer: step-table lookup (≈ 600 × 48-bit constants) | ≈ 10 mux levels | ≈ 0.8 ns | fits |
| Memory outputs (latency 2, H8.2) → core flip-flops | wire only | depends on layout | fits if the memories sit near the core |
| **Vector-unit lane, all in one cycle** | operand mux + multiply + align + add + round + saturate | ≈ 5.0 ns | **does not fit**: must be pipelined |

So the only path that needs a decision is the vector-unit lane, which has not been drawn yet.

### 13.4 H10.2 question: pipeline depth of the vector-unit lane (deferred)

| | (a) 3 stages | (b) 2 stages |
|---|---|---|
| Stages | ① operand mux, multiply (or table lookup) ② align (sum rule) and add ③ round, saturate, write | ① mux and multiply ② align, add, round, saturate |
| Longest stage | ≈ 2.3 ns | ≈ 3.5 ns (stage ②) |
| Timing margin at 5 ns | large | ≈ 30%, before wiring |
| Cost | one more pipeline register per lane (≈ 8 × 60 flip-flops); 2 more cycles of latency per pass ≈ 7K cycles per TRAIN_A (≈ 0.04 ms) | — |

**Deferred** (user, 2026-12-18: clock rate not a concern for now). Timing is left to synthesis: the
vector-unit lane's pipeline depth is chosen when its RTL is written and synthesized with the ICLAB library
(2 or 3 stages cost at most ≈ 0.04 ms per TRAIN_A either way). The 200 MHz target and the estimates above
stay as the working assumption.

### 13.5 H10.3: area (deferred)

Deferred (user, 2026-12-18) together with timing: without a synthesis tool and the ICLAB library an area figure
would only be a rough gate count. It is measured when the blocks are synthesized; the known large items are the
MAC engine (16 multipliers, 10 Kbit of accumulators) and the 8 vector-unit lanes (8 multipliers, aligners,
rounders, ARX32 generators).

### 13.6 H10 status

| Part | Result |
|---|---|
| H10.1 cycles | worst control step ≈ 5.31M cycles = 26.5 ms of 45 ms at 200 MHz (41% margin); the 200 MHz target is kept |
| H10.2 timing | estimate: every path fits except an unpipelined vector-unit lane; the depth is set at synthesis (deferred) |
| H10.3 area | deferred to synthesis |

---

## 14. Golden model `golden_v3` (started 2026-12-18)

The bit-exact Python reference of the four commands, working on a memory image in the spec's §7 layout (spec
§12 step 2). By H9.1 it is driven by the same per-command operation lists that generate the RTL step table.
Decided one question at a time, like H1–H10 (G1, G2, …).

### 14.1 G1: build on the v2 golden primitives, or a new self-contained module (decided: a)

The spec (§12) says "built from the v2 primitives in `neurons/hw/golden.py` / `golden_train.py`". Since then,
H5–H9 changed several rules, so only part of v2 still applies:

| v2 primitive | Still the v3 rule? |
|---|---|
| `rshift_round`, `srshift`, `saturate`, `requant` (block-FP rounding) | yes |
| `arx32` (generator) | yes; the v3 draw numbering (`RNG_CTR` + 8k + l, H9) is new |
| `align` / `add` (line up on the **finer** term, up to 30 bits) | **no**: v3 lines up on the coarser term, 40 bits (H5.2) |
| `tanh_q`, `sigmoid_q` (33-point Q14 table) | the table yes; the call sites change (v3 has no V head, other layer list) |
| `GoldenWM`, `GoldenTrainer` (layers, AdamW `_apply`, `_clip_factor`) | **no**: different network, per-unit exponents, AdamW rounding of H7.2, exact clip combine of H6.2 |

| | (a) New self-contained `golden_v3` | (b) Import the v2 primitives, override what changed |
|---|---|---|
| How | one new module; the ≈ 6 primitives that still hold are copied in (≈ 100 lines) and every v3 rule is written next to them | `golden_v3` imports from `golden.py` / `golden_train.py`; the changed rules are new functions beside the imported ones |
| Risk | none from v2 | a v3 path silently calls a v2 function with the old rule (`add`, `align`), or a later v2 edit changes v3 |
| Spec | §12 wording: "a new module; v2 rules copied where they still hold" | unchanged |
| Code | ≈ 100 lines duplicated | no duplication |

**Decision: (a), a new self-contained module** (user, 2026-12-18). `neurons/hw/golden_v3.py` imports nothing
from the v2 golden model; the primitives that still hold are copied in. Spec §12 updated.

### 14.2 G2: the number engine (decided: a)

The model must be exact on integers, and fast enough for spec §12 step 3: MR.Q with `golden_v3` as the chip,
≥ 300 episodes ≈ 37K updates (TRAIN_A + TRAIN_B), each ≈ 124M multiply-adds, plus INFER and REFRESH.

| | (a) torch, CPU or GPU | (b) numpy, CPU only |
|---|---|---|
| Exact integer products | int64 tensors; matrix products done in float64 on integer values per tile row (16 products of < 2³⁰ each: exact, far below 2⁵³), as v2 did | the same trick in numpy |
| Speed | runs on the RTX 3090 here; estimated ≈ 0.3–0.5 s per update, dominated by the many small per-step operations → ≈ 3–5 hours for the §12 step 3 run | CPU float64: ≈ 3–5 s per update → ≈ 2 days for the same run |
| Fits the MR.Q loop | the loop (`scripts/mrq_walker.py`) is already torch on the GPU | data moves between numpy and torch each step |
| Simplicity | one dependency already used everywhere in the repo | plainest code, slowest |

**Decision: (a), torch** (user, 2026-12-18). int64 tensors; matrix products in float64 on integer values, one
tile row at a time; the same code on CPU (RTL test vectors) and on the GPU (training check).

### 14.3 G3: how the operation lists are written (decided: a)

By H9.1 one list per command drives both the golden model and the RTL step table, whose entries are coarse jobs
(H9.2) inside at most two loop levels.

| | (a) Explicit lists | (b) Python functions, traced |
|---|---|---|
| How | each command is a Python list of job records, e.g. `MatVec("W_ih", mode=1, src="u", dst=STG)`, `VPass("ADD", "gi_r", "gh_r", "a_r")`, with explicit `Loop("t", 24, [...])` blocks; the golden model interprets the list, a script turns the same list into the Verilog table | each command is ordinary Python calling job functions; running it in a "trace" mode records the jobs, and a script folds the repeated time steps back into loops for the table |
| Table | the list **is** the table, entry for entry | the traced list is unrolled (24 × each step) and must be folded back into loops; folding must recognize identical bodies |
| Writing it | more verbose: vector names and slots spelled out in records | natural Python, easy to read |
| Risk | low: what you see is what the RTL runs | the fold can fail or differ from what the hardware loops do (for example the v_t-dependent skips) |

**Decision: (a), explicit lists** (user, 2026-12-18). Each command is a list of job records with explicit
`Loop` blocks; the golden model interprets it and a script writes the same list as the Verilog table.

### 14.4 Progress: number primitives (done)

`neurons/hw/golden_v3.py` section 1 holds the primitives that no open question touches: the round-half-up shift
(`rsr`), saturation, block-FP rounding (nearest and stochastic, spec §9.1), the sum rule (`sum2`, H5.2),
conversion to Q12, the tanh / σ tables (H5.7), ARX32 and the lane draw numbering (`RNG_CTR` + 8k + l).
`tests/test_golden_v3.py`: 7 tests against exact rational references, all passing (PWL error vs true tanh
0.006, the chord error of 0.25-wide segments).

### 14.5 G4: the ARX32 round keys (decided: a)

The spec says the 6 round keys are "derived from `RNG_KEY`" but never says how. v2 computed them offline with
a multiplying hash and kept them as fixed values.

| | (a) Fixed keys in the RTL; no `RNG_KEY` | (b) Keys derived on chip from `RNG_KEY` | (c) The host writes the keys |
|---|---|---|---|
| How | the 6 keys are constants (chosen once, written in the spec); the host seeds the generator through `RNG_CTR`, which it can already write | at command start a small key schedule (rotations and XORs of `RNG_KEY`) fills 6 key registers | `RNG_KEY` becomes 3 registers holding the 6 keys (96 bits); the host computes them |
| Hardware | none | ≈ 100 flip-flops and a short sequence at command start | 96 register bits |
| Spec | `RNG_KEY` removed (address reserved); §9.4 lists the 6 constants | §9.4 defines the schedule | §8 gets 2 more registers, §9.4 defines their use |
| What a seed changes | the starting counter: two seeds give the same sequence, shifted (harmless for stochastic rounding, which only needs uniform, independent-looking bits) | the whole sequence | the whole sequence |

**Decision: (a), fixed keys** (user, 2026-12-18). Keys 0x26C7, 0xF9E1, 0xC661, 0x4481, 0x770D, 0xAC4D
(lowbias32(0x57A30000 + i) & 0xFFFF), in the spec §9.4 and in `golden_v3.ARX_KEYS`; `RNG_KEY` is removed from
the register map (0x074 reserved); the host seeds through `RNG_CTR`.

### 14.6 Progress: model tensors and the W / OPT layout (done)

`golden_v3.py` section 2: the 20 tensors, their 802 units (708 tiles, 94 bias blocks), the word offsets of the
W and OPT regions, 16-bit and 8-bit word packing, and writing / reading W. Tests: unit count 802, OPT size
46,090 words (as the spec), a W round trip, and the position of one tile row. **Spec correction:** W is 45,894
words, not 45,889: draft 0.2 left out the 5 words of E_T (§7.2, §7.3 updated; the E_T table starts on a fresh
word).

### 14.7 G5: how a bias block enters the accumulator (decided: a)

The spec (§9.2) says the bias is "aligned in as v2 `linear`". With per-unit exponents that rule no longer fits
the hardware:

- The accumulators of an output vector sit on one grid, g = E_T + e_x (tensor maximum exponent plus the input's
  per-lane exponent): every tile-row partial is shifted to it (H3, fact 1).
- Each bias block (16 outputs) has its own unit exponent e_b.
- v2 used the grid max(g, e_b − 23): when a bias is much coarser than the products, the whole result moves to a
  coarser grid. Per block, that gives the row blocks of one vector **different** grids.

| | (a) Bias shifted onto the fixed grid g | (b) v2 rule, per row block |
|---|---|---|
| Rule | bias term = b · 2^(e_b − g): a left shift (exact) when e_b ≥ g, a round-half-up right shift when e_b < g; saturated at 40 bits | grid max(g, e_b − 23) for each row block; products and bias both shifted to it |
| One output vector | one grid, as H3 and H5 assume | up to one grid per 16 outputs; staging must keep an exponent per block, and the max pass and rounding must line the blocks up first |
| Hardware | the bias init (H3 layer loop) uses the vector unit's shifter in both directions | per-block exponents in staging, an extra alignment pass, a per-block MAC shift |
| When they differ | only if the left shift exceeds 23 bits, i.e. the input vector is ≈ 2⁻²³ times smaller than the bias scale; then (a) saturates the bias where (b) coarsens the grid | — |

**Recommendation: (a).** It keeps one grid per output vector, which the MAC engine (H2), staging (H4) and the
vector unit (H5) were all designed around; the case where it differs from v2 needs inputs about 8 million
times smaller than the biases.

**Decision: (a), the fixed grid** (user, 2026-12-18). Spec §9.2 now states the rule in place of "as v2
`linear`".

### 14.8 Progress: matrix–vector products (done)

`golden_v3.py` section 3: `matvec` for mode 1 (W x, with bias blocks loaded first by the G5 rule) and mode 2
(Wᵀ x), all 8 lanes at once, tile by tile in reduction order: each tile row's exact partial is shifted by
E_T − e_tile (round half up; above 30 it gives 0) and added with 40-bit saturation. Tests: equal to a
plain-integer reference that walks output by output (including a tile shifted out entirely and saturating
biases), and equal to the exact product when no shift applies. 13 tests pass.

### 14.9 G6: ReLU before or after rounding a layer output (decided: a)

A layer like h = ReLU(W_d1 x + b_d1) ends with a 40-bit accumulator vector that must become 8-bit block FP and
pass through ReLU. The spec says only "the output accumulator [is rounded] to 8 bits". The order changes the
bits: the block exponent comes from the largest magnitude, which in one order includes the negative values that
ReLU removes.

| | (a) Round, then ReLU | (b) ReLU, then round |
|---|---|---|
| Exponent from | the largest magnitude of all outputs, negatives included | the largest positive output only |
| Precision of the kept values | lower when a negative output is the largest (up to a few bits) | the finest the 8 bits allow |
| ReLU mask 𝟙[h > 0] for backward | from the rounded value (small positives that round to 0 count as 0) | the same |
| Hardware | the same passes (max, then round with the clamp at 0) | the same passes (the max pass skips negatives) |
| Validated | **yes**: the `--chip-q` runs (§11 of the spec) round every Linear output, then apply ReLU | not tested |

**Decision: (a), round, then ReLU** (user, 2026-12-18). Written into spec §9.2, with the mask taken from the
rounded value.

### 14.10 Progress: evolve and heads (done)

`golden_v3.py` section 4: `quantize_params` (host helper: float weights → per-unit exponents and INT16
mantissas), `linear8` (8-bit input, accumulate, round to 8 bits, then ReLU per G6), `evolve` (action rounded to
8 bits, u, gi and gh to 16 bits, gate sums to Q12, PWL σ and tanh, η, x' = (1 − z) n + z c by the sum rule,
rounded to 16 bits) and `heads` (s8, m, ô, j, r̂). Every intermediate value is returned for the records. Tests:
weight quantization error at most half a unit step; evolve and heads within 0.05 of a float64 reference run on
the same quantized weights and inputs. 15 tests pass.

### 14.11 G7: how q = [s, õ, e, 1] is rounded to 8 bits (decided: a)

The W_u1 input q joins four parts that each have their own exponent: s (16-bit state), õ (16-bit, exponent
e_õ from the host), e = õ − p, and the constant 1. Spec §9.2 says the parts are "formed by the sum rule and
rounded once, as one vector", which can be read two ways:

| | (a) One rounding from each part's own grid | (b) Line up first, then round |
|---|---|---|
| Rule | the 8-bit exponent comes from the largest magnitude over all parts; each part is rounded straight to it (its own shift, round to nearest) | the parts are first moved onto the coarsest part exponent (finer parts shifted right, round half up, as §9.1), then the joined vector is rounded to 8 bits |
| Roundings per value | one | two (a value can land one step off) |
| Hardware | the max pass over the four parts, then one ROUND pass per part with that part's shift | the same, plus an alignment pass |
| v2 | the same as v2 `concat` (it aligned exactly, then rounded once) | — |

**Decision: (a), one rounding** (user, 2026-12-18). Spec §9.2 gives the rule exactly: shared exponent
E = max(min_p e_p, max_p (e_p + bitlen(max|m_p|)) − 7), each part shifted by E − e_p and saturated.

### 14.12 Progress: assimilate (done)

`golden_v3.py` section 4: `round_parts` (the G7 rule) and `assimilate` (s8, h, p, e = õ − p by the sum rule,
q rounded once, k1, k2, Δ kept as the 40-bit accumulator, c = s + Δ by the sum rule, rounded to 16 bits).
Tests: `round_parts` on a hand-worked case and equal to `round_bfp` for one part; assimilate within 5% of a
float64 reference. The whole filter step now exists. 17 tests pass.

### 14.13 G8: the exponent of the zero state (decided: a)

INFER with `first`, every training window (s_0 = 0) and a REFRESH lane the host resets all start from the zero
state. Its mantissas are 0, but it still needs an exponent, and the spec gives none. That exponent matters:
c = s + Δ is formed by the sum rule, which lines up on the **coarser** exponent. If the zero state carried
exponent 0, Δ (typically on a grid near 2⁻²⁰) would be shifted onto 2⁰ and rounded away: c would be ≈ 0.

| | (a) Zero state = exponent −128 | (b) Sum rule skips an all-zero term |
|---|---|---|
| Rule | the zero state is written as mantissas 0, exponent −128 (the smallest 8-bit exponent); the chip uses it for `first` and s_0, the host for REF_X0 resets | in every sum, a term whose mantissas are all 0 in that lane takes no part in choosing the exponent |
| Effect | the other term's exponent always wins, so c = Δ exactly as in float | the same for the zero state, and also for zero vectors made during a run |
| Hardware | nothing new: it is a constant the control writes | a zero detect per lane on each sum's inputs, an extra pass or flag per term |
| Spec | one sentence (§4.2, §4.3.2, §7.3 REF_X0) | §9.1 sum rule changes |

Other zero vectors made during a run are harmless: rounding keeps the input's exponent, and a zero accumulator
sits on the fine grid of its products, so only the stated zero state needs the rule.

**Decision: (a), exponent −128** (user, 2026-12-18). Spec §4.2, §4.3.2, §4.4 and §7.3 say so;
`golden_v3.ZERO_EXP`.

### 14.14 Progress: INFER (done)

`golden_v3.py` section 5: `zero_state` (G8) and `infer`, which reads an INFER_IO record from the memory image,
runs evolve and heads (unless `first`), assimilate (if v), and writes c_t, ô and r̂ back in the §7.3 layout.
Tests: the command equals the composition of the step functions for all four flag combinations, heads are not
written when `first`, and from the zero state c equals Δ exactly. 19 tests pass. INFER is complete in the
golden model.

### 14.15 G9: rounding between the products of the GRU backward (decided: a)

The GRU backward (spec §4.3.4, step 2) multiplies several element-wise factors in a row:
γ_n = δs ⊙ (1−z) ⊙ tanh′, γ_z = δs ⊙ (c − n) ⊙ σ′_z, γ_r = γ_n ⊙ η ⊙ σ′_r, and γ_n ⊙ r. Each factor is
16 bits, but the vector unit has one 16 × 16 multiplier per lane (H5.5), so a product of three cannot be kept
exact. The spec rounds only the δ vectors it stores (δgi, δgh: 16 bits, stochastic) and says nothing about the
values in between (δn, δz, γ_n before ⊙ η, c − n).

| | (a) Round to 16 bits, nearest, between products | (b) The same, but stochastic | (c) Keep exact (wider multiply) |
|---|---|---|---|
| Rule | after each 16 × 16 product (and c − n), round the vector to 16-bit block FP, round half up; the stored δ vectors stay stochastic | every in-between rounding is stochastic too | products of three factors in 48 bits |
| Error added | ≈ 2⁻¹⁶ relative per rounding, no bias | the same size, unbiased, more random draws | none |
| Draws | unchanged (only the stored δ vectors) | ≈ 5 more vectors of draws per step, changes the draw numbering | unchanged |
| Hardware | the existing ROUND pass | the same plus draws | a 32 × 16 multiplier per lane or two passes per product |
| Precedent | H7.2 (AdamW rounds between products, nearest) | — | — |

**Decision: (a), 16-bit nearest** (user, 2026-12-18). Written into spec §9.3.

### 14.16 Progress: TRAIN_A and the weight gradients (done)

`golden_v3.py` sections 6–7:
- `train_forward`: the window unrolled for 8 windows, one per lane; every value the records need.
- `output_errors` and `backward_step`: spec §4.3.4 with the G7 and G9 rules, the draw counter `Rng` and
  stochastic rounding `sround`.
- `weight_grad`: E_g, the shifted 40-bit sums and the 16-bit unit gradients of any tensor.

Details the spec did not fix, chosen by the rules already decided and now written into spec §9.3: the order of
the products in the output errors, δs carried as a 40-bit sum and rounded once per step, δgi and δgh joined by
the G7 rule, the order of the 13 stochastic passes per step, and the order ΔW contributions are added.

Tests (21 pass):
- every δ equals the §4.3.4 formulas evaluated in float on the golden's own forward values, to 10⁻³;
- the total δs_{t+1} is within 25% of float64 autograd on the same weights (measured 4–15%: the 8-bit
  activations and their ReLU masks make the two forward passes differ, as in the validated software);
- the unit gradients of five tensors equal the float sum of the same products, to 10⁻³;
- the draw counter advances by 8 × 24 × 1,760 per TRAIN_A.

### 14.17 G10: the action input of the W_a gradient (decided: a)

The forward pass rounds the action a_t (Q14 in TRAIN_IN) to 8 bits before W_a, like every linear layer input
(§9.2). The spec's gradient table (§7.2) says the W_a gradient uses "a (TRAIN_IN)", the 16-bit Q14 value, which
is not the value the layer saw.

| | (a) Use the 8-bit a, rounded again in TRAIN_B | (b) Use the Q14 a from TRAIN_IN |
|---|---|---|
| Gradient | of the layer as it ran (as the validated software: autograd saw the rounded input) | of a slightly different input (≈ 0.4% per value) |
| Hardware | TRAIN_B rounds 6 values per record (one ROUND pass, deterministic, the same rule as forward) | nothing extra; the 16-bit values go to the MAC directly |
| Spec | §7.2 table: "a8 (TRAIN_IN a, rounded to 8 bits as in forward)" | unchanged |

**Decision: (a), the 8-bit a** (user, 2026-12-18). Spec §7.2 table updated; `golden_v3` already uses it.

### 14.18 G11: the sums inside AdamW lose small terms (decided: a)

Writing AdamW into the golden model shows a problem with the sum rule (H5.2, spec §9.1), which lines two terms
up on the **coarser** exponent and rounds the finer one half up before adding. AdamW's sums always add a small
term to a large one, and the result is then rounded stochastically, which only works if the small term is
still there:

- m ← m − (1−β1)·m + (1−β1)·g: m is INT8; (1−β1)·m ≈ 0.1·m is rounded to m's own grid first. Measured with
  the golden primitives: m = 100 with g = 0 stops at **4** after 40 steps (exact: 1.48). Momentum never decays
  below about 5.
- W ← W − ALPHA·m/√v − LRWD·W: an update smaller than half of W's last bit is rounded to 0 **before** the
  stochastic rounding. Measured: W = 20000 with an update of 0.05 of its last bit stays 20000, every time. Small
  learning steps are lost (v2 avoided this by lining up on the finer exponent, then rounding stochastically).
- v ← √v² − (1−β2)·√v² + (1−β2)·g'²: the same, with (1−β2) = 0.001.

The forward and backward sums are not affected: their terms are of similar size, and the result is rounded
to nearest anyway.

| | (a) AdamW sums line up on the finer exponent, capped | (b) Fine exponent with a top-bit guard (v2) | (c) Keep the sum rule |
|---|---|---|---|
| Rule | for the m, v and W sums only: e = max(min(e1, e2), max(e1, e2) − 23); the coarser term is shifted **left** (exact), the finer right only beyond 23 bits (round half up); 40-bit sum | e = max(min(e1, e2), top − 39), top = the larger term's top bit over the unit | unchanged |
| Small terms | kept down to 2⁻²³ of the coarser term's last bit, then stochastic rounding sees them | kept, as v2 | lost below half a last bit (momentum stuck, small updates dropped) |
| Hardware | an exponent compare and a clamp; the aligner already shifts both ways (G5) | also a max pass per sum to find top | none |
| Spec | §9.1 gets a second rule "for AdamW sums"; §9.3 points to it | the same, with the guard | — |

**Decision: (a), finer exponent, capped** (user, 2026-12-18). Written into spec §9.1 ("Sums inside AdamW")
in its general form: the cap is 39 minus the format width of the coarser term, which is 23 for a 16-bit term
(as above) and smaller for the wider products AdamW also adds (e.g. 10 for a 16 × 13-bit product), so no sum
can overflow 40 bits. The widths are fixed by the formula, so the hardware still needs only a compare and a
clamp.

### 14.19 Progress: TRAIN_B (written; one defect found)

`golden_v3.py` section 8: `sum_fine` (G11), `round_elem` (a unit with per-element exponents to one unit
exponent, G7 rule), `grad_norm_clip` (exact global norm as v2, clip factor c and GNORM), `adamw_unit` (H7.2
steps, four stochastic passes per unit: g, m, √v code, W) and `train_b` (all 802 units in W order, E_T
rewritten), with the AdamW state `Opt`. Tests: the AdamW sums keep the small terms; the norm equals the exact
norm to 10⁻⁹; one unit run for 60 steps tracks float AdamW (W movement within 10%); 24 tests pass.

A full TRAIN_A + TRAIN_B loop on random weights lowers the loss (1.71 → 0.76 in 5 updates), but the per-element
steps showed a defect, G12 below.

### 14.20 G12: g² underflows, and v = 0 with m ≠ 0 gives huge steps (decided: a)

H7.2 forms the second-moment term as g'² = g² right-shifted by 15 (a fixed shift, so g² fits a 16-bit operand),
then multiplies by (1 − β2). g is 16-bit with one exponent per unit, so every element with |g| < 2^7.5 ≈ 181
(below 0.6% of the unit's largest) gets g'² = 0. Its v stays 0 (code 255), but its m is not 0 (m rounds
stochastically from 0.1·g). The W step ALPHA · m / √v then divides by the smallest code value, 2⁻¹⁶ of the
unit's top. Measured in the first update of the loop above: **17% of the elements** of W_u3 had v = 0, and 4%
of all weights moved by more than 0.01 (the normal Adam step is ≈ 0.001), some by ≈ 1.

| | (a) Square after scaling: h = g·√(1−β2), v term = h² | (b) No AdamW step when v = 0 | (c) Shift g² by the unit's maximum |
|---|---|---|---|
| Rule | h = g · 2072 (√(1−β2) ≈ 2072 · 2⁻¹⁶) right-shifted by 12, round half up (16 bits); the v term is h · h, exact (28 bits) | keep g'² as now; an element with code 255 gets only weight decay | find the unit's largest |g| (a max pass) and shift g² by an amount set from it |
| Small g | h ≠ 0 for every g ≠ 0, so v ≠ 0 whenever m ≠ 0: no huge steps | elements with small g never move (17% above), unlike Adam | kept down to 2⁻¹⁶ of the unit's largest, then lost |
| Hardware | the same two 16 × 16 products as now, in another order; no max pass | one compare per element | a max pass per unit and a variable shift |
| Accuracy | (2072/65536)² = 0.0009996 for 1 − β2 = 0.001 (0.04% off) | — | as now |

**Decision: (a), square after scaling** (user, 2026-12-18). Spec §9.3 updated (this replaces the g'² rule of
H7.2); `golden_v3.SQ1B2`.

After the fix, the same first update: elements with v = 0 fell from 17% to 0.16% of W_u3 (exactly those with
g = 0), the mean step is 1.0 · lr as Adam's, and the gradient norm no longer jumps (0.27 → 0.08 instead of
0.27 → 100). New tests: v ≠ 0 for every g ≠ 0; one full update has mean step within 0.5–2 × lr and under 0.5%
of steps above 10 × lr. 26 tests pass.

What remains is a property of the validated formats, not a defect: m is INT8 per unit with stochastic
rounding, so an element whose true m is far below the unit's last bit sometimes gets m = ±1 bit, and with its
small √v that step is up to ≈ 40 × lr (0.27% of W_u3's elements above 10 × lr). It is unbiased, and v2 had the
same (with a coarser per-tensor m). The MR.Q run planned in spec §9.4 is the check that it does not matter.

### 14.21 G13: SF16 mantissas wider than the lane multiplier (decided: a)

The SF16 registers (ALPHA, LRWD, CLIP, K_OBS, K_REW; spec §8) have a 16-bit **unsigned** mantissa, up to
65535. ALPHA, LRWD, K_OBS and K_REW are multiplier operands, and the lane multiplier is signed 16 × 16 (H5.5),
whose largest positive operand is 32767. The clip factor c, made on chip, already stays ≤ 32767.

| | (a) SF16 mantissa M ≤ 32767 | (b) A 17 × 16 lane multiplier |
|---|---|---|
| Rule | bits [15:0] hold M with bit 15 = 0; the host normalizes to 15 bits (round half up); GNORM and c are written the same way | the multiplier takes an unsigned 16-bit operand (17 bits signed) |
| Precision | 15 bits (2⁻¹⁵ relative), far finer than anything they scale | 16 bits |
| Hardware | none | 8 slightly wider multipliers |
| Spec | §8 SF16 definition: "M ≤ 32767" | unchanged |

**Decision: (a), M ≤ 32767** (user, 2026-12-18). Spec §8 SF16 definition updated; `golden_v3.sf16` and
`frac16` both produce it.

### 14.22 Progress: REFRESH and the commands on a memory image (done)

`golden_v3.py` sections 9–10: `refresh` (REF_IN, REF_X0, REF_OUT), the OPT, TRAIN_IN, SCR_ACT and SCR_DELTA
layouts (write and read), and `train_a_cmd` / `train_b_cmd`, which run TRAIN_A and TRAIN_B on a memory image
(SCR_DELTA ends with the E_g table). With INFER (§14.14) all four commands now exist and work on memory images.
One layout detail was fixed in the spec (§7.3): like h, q, k1, k2 in SCR_ACT, the assimilate deltas δk2, δk1,
δp, δh are not written when v_t = 0. Tests: OPT and TRAIN_IN round trips; REFRESH equals the composition of
the step functions (with one lane reset to the zero state); the SCR records hold the values; TRAIN_B on the
image equals TRAIN_B on the tensors. 29 tests pass (≈ 10 s on the CPU).

Still to do in the golden model: TRAIN_B reading its records back from SCR_ACT / SCR_DELTA (it now takes them
from TRAIN_A in memory form, which hold the same values), the job lists (G3), and the GPU run.

### 14.23 G14: how the job lists (G3) are brought in (decided: a)

G3 decided that each command is an explicit list of job records (`MatVec`, `VPass`, `Loop`, …) that the golden
model interprets and a script turns into the RTL step table. The golden model as written is ordinary Python
functions (`assimilate`, `evolve`, `backward_step`, `adamw_unit`, …), now tested and correct.

| | (a) Keep the functions as the reference; add the lists and check them bit-exact | (b) Rewrite the golden model as the lists only |
|---|---|---|
| How | write the four job lists and a list interpreter built from the same primitives; a test runs every command both ways on random inputs and requires identical memory images and draw counters | replace the functions by the lists; the interpreter becomes the only golden model |
| Safety | two independent descriptions must agree bit for bit, so a slip in a list (wrong slot, wrong order of passes, a missed draw) is caught at once | a slip in a list changes the golden model itself; only the float comparisons (5–15% bounds) would notice |
| Code | ≈ 30% more (the functions stay) | less |
| RTL tests | use the list interpreter (it also gives per-job dumps) | the same |

**Recommendation: (a).** The functions are the easy-to-read form of the spec, and they are already tested
against float; checking the lists against them bit for bit is the strongest test the lists can get.

**Decision: (a), keep the functions and cross-check** (user, 2026-12-18). The functions stay the reference; the
job-list interpreter must match them bit for bit on every command.

### 14.24 Progress: job lists for INFER and REFRESH (done)

`neurons/hw/golden_v3_jobs.py`: the job records (`Load`, `Store`, `Zero`, `MatVec`, `VPass`, `Loop`; each with a
lane condition: v, first, not first), a model of the core that runs them (named lane-memory slots with one
exponent per slot and lane, the max register, lane enables), shared blocks for evolve, heads and assimilate
(in pass form: MAX, ROUND, RELU, ADD/SUB, MUL, ONE_MINUS, TO_Q12, SIGMOID/TANH, CONST; q's joined rounding is
4 MAX passes then 4 ROUND passes), and the lists `INFER` (83 jobs) and `REFRESH` (one 4-step loop).
`tests/test_golden_v3_jobs.py`: both lists give memory images identical to `golden_v3.infer` / `refresh`
(INFER for all four flag combinations, three weight sets; REFRESH with a reset lane). 31 tests pass.

### 14.25 G15: where the backward pass gets ô and r̂ (decided: a)

The output errors δô = K_OBS·w_t·(ô − õ) and δr̂ = K_REW·(r̂ − r) are formed at the start of each backward
step (the golden model draws their random bits there, in the order t = 23 … 0). But the SCR_ACT record (§7.3)
does not hold ô or r̂, only m and j, the head layers' hidden values. The backward pass has to get them somehow.

| | (a) Store ô, r̂ in SCR_ACT | (b) Recompute them in backward | (c) Form δô, δr̂ in the forward pass |
|---|---|---|---|
| How | the forward record gets 5 more words (ô: 4, r̂ with its exponents: 1); backward loads them | backward runs W_d2·m and W_r2·j again from the stored m, j (bit-identical) | the output errors are formed right after the heads, in forward, and written to SCR_DELTA early |
| Job list | 2 Store, 2 Load jobs | 2 MatVec jobs + 2 rounding pairs per step | moves 10 jobs; the backward step starts from SCR_DELTA |
| Cost | 960 SRAM words (SRAM use 96.6% → 97.0%) | ≈ 2K MACs per step (≈ 0.4M per TRAIN_A, < 0.2 ms) | none |
| Random draws | unchanged (golden model as written) | unchanged | δô, δr̂ draw in forward order: the golden model's draw order changes |

**Decision: (a), store them** (user, 2026-12-18). The SCR_ACT record grows from 411 to 416 words (ô and one
word {e_ô, r̂, e_r̂, 0} at its end); SCR_ACT is 80,136 words, the SRAM total 254,221 words (97.0%). Spec §7.2 and
§7.3 updated, `golden_v3.write_act` too.

### 14.26 Progress: all four job lists match the reference (done)

`golden_v3_jobs.py` now has the lists for all four commands, and each gives a memory image identical, bit for
bit, to the reference functions (with the same draw counter at the end):

| Command | Table entries | Test |
|---|---:|---|
| INFER | 83 | all four flag combinations, three weight sets |
| REFRESH | 64 (one 4-step loop) | 8 lanes, one reset to the zero state |
| TRAIN_A | 256 (forward loop over t, backward loop t = 23 … 0) | 8 windows with blind spans; SCR_ACT, SCR_DELTA and E_g |
| TRAIN_B | 31 (two loops over the 802 units) | two updates in a row (the second from nonzero m, v) |
| **total** | **434** | within the H9 estimate of 400–600 |

What the lists added to the model of the core: per-lane conditions (v, first), reverse loops, record loads and
stores through the record maps of §7.3, E_g tracking (H6.5), unit-wide maxima and per-element exponents for
AdamW (H7.1), the log8 decode and encode passes, and the scalar clip job. TRAIN_B now reads its records back from
SCR_ACT / SCR_DELTA (also in the reference), and a test fills the memory with stale values first to show the
unwritten (v_t = 0) fields are never used. One more layout detail went into spec §7.3: the header exponents of
vectors that are not written (v_t = 0) are not written either. 34 tests pass (≈ 20 s).

Still open in the golden model: the script that assigns lane-memory slots and writes the Verilog step table,
the GPU run, and the training check of §9.4.

### 14.27 G16: what to do next (decided: (a) training check first)

The golden model now defines every bit of the four commands. Since the formats were validated (spec §11), the
bit-level rules changed in several places: per-unit exponents, the sum rule (H5.2), rounding between products
(G9, H7.2), AdamW sums on the finer grid (G11) and the new second-moment term (G12).

| | (a) Training check first | (b) Table generator first | (c) Start the RTL |
|---|---|---|---|
| What | run the golden model as the world model in the MR.Q walker loop (on the GPU) and compare its learning curve with the validated `--chip-q` run | write the script that assigns lane-memory slots (checks every command fits in 512 words) and writes the Verilog step table from the lists | begin the RTL blocks (vector unit, MAC engine, sequencer) against the golden model |
| Finds | whether the changed rules still train (the one thing no unit test shows) | slot overflows, table format | — |
| Effort | moderate: hook `golden_v3` into the MR.Q loop; hours of GPU time | small | large |
| Risk if skipped | RTL built on rules that may not train | found later, when the RTL needs the table | — |

**Recommendation: (a).** Several rules changed after the validation, and a training failure found after the
RTL is written would cost the most.

### 14.28 Training check (spec §12 step 3): passed

`scripts/mrq_golden.py` runs `mrq_walker.py --enc chip` with the world model replaced by `golden_v3`, bit-exact:
INFER (evolve + assimilate) while acting, one TRAIN_A + TRAIN_B every 2 control steps on 8 windows of 24 steps
with a blind span, REFRESH of past episodes (k = 8, lanes = episodes). The host side (MR.Q critic, actor,
normalizer, replay) is unchanged. Host inputs are converted as the host driver would: observations to 16-bit
block FP per vector, actions and rewards to Q14, w_t = 1.0 / 2.5 in UQ4.4, K_OBS and K_REW as in §9.3, CLIP = 1,
ALPHA with Adam's bias correction per update, LRWD = 3e-8. One deviation from `run_chip`: the latents of the 20
random episodes after warm-up come from a REFRESH from x = 0 instead of a 16-step refilter (no chip command for that).

To make it affordable, `golden_v3.train_b_fast` does AdamW for all units of a tensor at once; a test shows it
gives identical weights, optimizer state and draw counter to `train_b` (35 tests). One update takes ≈ 0.6 s on
the CPU, so 300 episodes take several hours.

Run: `golden_ref8_s0`, seed 0, 300 episodes (log `outputs/mrq_walker/logs/golden_ref8_s0.log`). Compared with
`chip_ref8q_600_s0/s1` (eval 323 / 271 at ep 250; fp32 `chip_ref8_600_s0` 354).

**Result (300 episodes, 4.4 h).** Eval return (mean of 3 episodes):

| Episode | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---:|---:|---:|---:|---:|---:|
| **golden model, seed 0** | 194 | 272 | 342 | 348 | **406** | **424** |
| **golden model, seed 1** | 93 | 116 | 143 | 269 | **328** | **347** |
| `--chip-q`, seed 0 | 196 | 209 | 226 | 233 | 323 | 320 |
| `--chip-q`, seed 1 | 151 | 161 | 197 | 296 | 271 | 301 |
| fp32, seed 0 | 89 | 263 | 316 | 364 | 354 | 399 |
| fp32, seed 1 | 136 | 179 | 220 | 296 | 265 | 306 |

The bit-exact chip learns at least as well as the fake-quantized model and the fp32 model: it is the best of the
five runs from episode 150 on. World-model loss (ep 250–300) is 0.184, against 0.168 for `--chip-q` seed 0 and
0.167 for fp32 seed 0, about 10% higher, with no effect on the return. The gradient norm stays near 1 (the
clip), as in the float runs. One seed only; the seed spread in §11 is ≈ 100, so this shows the changed rules do
not break learning, not that they are better. Open issue O7 is closed.

**Seed 1 (added 2026-12-19, `golden_ref8_s1`, 3.9 h).** Slower start (93 / 116 / 143 at ep 50–150, below both
float runs of seed 1), then ahead from ep 250: 328 / 347 against 271 / 301 (`--chip-q`) and 265 / 306 (fp32).
So on both seeds the golden model ends at or above the float runs. One thing to watch: its world-model loss
(ep 250–300) is 0.216 against 0.130 for `--chip-q` seed 1 (seed 0: 0.184 against 0.168), and it drifts up
during the run (0.19 at ep 50 to 0.22 at ep 300) where the float runs drift down. The return is not hurt
within 300 episodes; whether the gap matters over longer runs is not known. A likely source is the coarser
gradient path of the chip (8-bit records, log8 √v); it is noted, not acted on.

### 14.29 G17: what to do next (decided: (a) table generator; seed 1 running meanwhile)

| | (a) Table generator | (b) Second seed first | (c) Start the RTL |
|---|---|---|---|
| What | script that assigns lane-memory slots (checks each command fits in 512 words per lane) and writes the Verilog step table from the four job lists | rerun the training check with seed 1 (≈ 4.5 h) | begin the RTL blocks against the golden model |
| Finds | slot overflows and table-format problems while the lists are still easy to change | whether seed 0 was lucky | — |
| Effort | small | none (machine time; can run in the background during (a)) | large |

**Recommendation: (a)**, with seed 1 running in the background meanwhile. The RTL sequencer needs the table,
and an overflow found now is a cheap change to the lists.

### 14.30 Progress: slot map and step table (done)

`neurons/hw/v3_steps.py` turns the four job lists into the step table. Steps:

1. **Trace** each command once on a representative image: which slots every job reads and writes, how many values.
2. **Lifetimes.** Each slot name is split into lifetimes. A full write starts a new one; a masked write (cond v,
   first, not_first) continues the old one only if a later read uses lanes that the mask did not rewrite. A value
   read at the top of a loop body before the body writes it is carried: it keeps one place for the whole loop.
3. **In place.** An elementwise pass may write its result at exactly the address of a source it reads for the
   last time (never shifted, so a pipelined lane cannot overwrite a value it has not read yet).
4. **Placement.** First fit in start order, vector values (16 bit, 4 per word) and staging values (40 bit, one per
   word) apart; per-lane exponents get exponent-file entries the same way. A slot may shrink when one lifetime
   ends inside it (ACCQ 160 → dsp 128).
5. **Table.** One 144-bit entry per job: kind, condition, operation, tensor, record field, flags, constant,
   length, loop jump, and four operands (lane-memory address + exponent-file index each).
   Written as `rtl/v3/src/ctrl/wm3_step_rom.v` (constant case table) and `wm3_step_defs.vh` (field positions,
   codes, command start addresses); Verilator `-Wall` lint clean.

| Command | Entries | Slots | Vector values (of 2,048) | Staging values (of 384; 512 after G18) | Exponent-file entries |
|---|---:|---:|---:|---:|---:|
| INFER | 84 | 42 | 1,176 | 384 | 7 |
| REFRESH | 67 | 33 | 1,304 | 384 | 7 |
| TRAIN_A | 261 | 120 | 2,000 | 384 | 13 |
| TRAIN_B | 36 | 18 | 128 | 64 | 5 |
| **table** | **448** | | | | |

(Entries include the loop and end entries.) The exponent file needs 13 entries × 8 lanes, not the ≈ 40 assumed in
H4 (≈ 1.7 Kbit instead of 5 Kbit).

**Two changes to the job lists to make TRAIN_A fit**, both pure reordering (no value or random draw changes;
the cross-check tests still pass):
- Record loads move to just before their first use, delta stores and E_g updates to just after their value is
  formed (`schedule()`). Before: all 21 loads at the top of the backward step and all 12 stores at its end; the
  vector memory needed 3,036 values.
- dc + ACCQ[0:128], the first half of the new δs, is formed right after δp instead of at the end of the step,
  so the 160-value ACCQ dies early. Staging went from 416 to 384.

**Per-element exponents.** The AdamW passes for v (log8 decode) carry one exponent per element. These values are
kept in staging, with the exponent in bits 40–55 of the same 64-bit word (the word has 24 spare bits); the
operand's exponent-file index is 15. Spec §7.1b updated.

**Check.** A model of the real lane memory (`PhysMixin`: 8 × 2,048 vector values, 8 × 384 staging values, the
exponent file, all filled with junk first) runs the four lists at the assigned addresses: every command gives a
memory image identical to the golden functions, with the same draw counter (two seeds each). Values must also fit
their class (16 bit in vector slots, 40 bit in staging) or the model stops. 45 tests pass.

### 14.31 G18: staging has no spare room (decided: (a) staging gets words 512–1023)

INFER, REFRESH and TRAIN_A all need exactly 384 staging values per lane, the whole staging region. Any future
change that keeps one more wide value alive would not fit. Lane-memory words 896–1023 (128 per lane) are unused.

| | (a) Staging gets words 512–1023 | (b) Keep 512–895 |
|---|---|---|
| Staging values per lane | 512 (128 spare) | 384 (0 spare) |
| Cost | none: the lane memory is already 1,024 words; one address bit more in the staging range | none |
| Risk | — | a later formula change may not fit, and the lists then need reordering by hand |

**Recommendation: (a).** The memory already exists; using it costs nothing and gives room for changes.

**Decision (user, 2026-12-19): (a).** Staging is words 512–1023, 512 values per lane: INFER, REFRESH and TRAIN_A
use 384 and have 128 to spare. Correction to the question above: words 896–1023 were not entirely unused. H6.2
keeps the 802 unit sums of squares there during TRAIN_B. That still works: TRAIN_B uses at most 64 staging
values (words 512–575), so the generator caps TRAIN_B's staging at 384 values and checks it. The assigned
addresses did not change (everything already fitted in 384); spec §7.1b updated.

### 14.32 G19, G20: RTL order and the vector-unit pipeline (decided)

**G19 (user, 2026-12-19): block by block**, each with its own testbench against the golden model, in this order:
vector unit; scalar unit; address generators (port B, port L); sequencer and AXI4-Lite registers; then whole
commands. (Not chosen: INFER end to end first; the vector unit first in full and alone.)

**G20 (user, 2026-12-19): the vector-unit lane has 3 stages** (H10.4, deferred until now): ① operand select and
multiply or table lookup, ② line up and add (sum rule), ③ round, saturate, write. Longest stage ≈ 2.3 ns of
5 ns; ≈ 60 more flip-flops per lane and ≈ 0.04 ms per TRAIN_A. (Not chosen: 2 stages, ≈ 3.5 ns.)

### 14.33 Progress: vector-unit RTL (done) and its cycle count

The block itself (diagrams, ports, operations, timing, verification) is described in §8.10.

`rtl/v3/src/vec/wm3_vlane.v` (one lane, 3 stages, G20) and `rtl/v3/src/vec/wm3_vec.v` (8 lanes and the pass
engine on port L). `make run_vec` runs 1,225 passes captured from the golden model (all 4 commands, every
operation; `rtl/v3/scripts/gen_vec_vectors.py`) on a model lane memory with read latency 2, and checks every
destination word, that nothing else is written, the exponents, the MAX registers, T_n and RNG_CTR.
**All 1,225 passes are bit-exact**; lint is clean. Two table flags were added to the step entry (now 146 bits):
`bsc` (b is one value per lane, used for every element) and `d2v` (the pass has a second destination).

**How a pass runs (the simple version).** 4 elements at a time, one group after another: read the words the
group needs, wait for the data (latency 2), push the 4 elements through the 3-stage lane (7 cycles), write. A
vector-slot destination word holds 4 values, so it is read, merged and written back.

**Measured: 4.4 cycles per value** (424,852 cycles for 96,544 values per lane). H10.1 assumed ≈ 1–1.5. Port L
itself is busy only 0.75–2.75 cycles per value (by operation); the rest is the groups not overlapping.

| Command | Vector unit, H10.1 assumed | Measured design | If groups overlapped (port L bound) |
|---|---:|---:|---:|
| INFER | 0.005M | 0.030M | 0.010M |
| REFRESH | 0.015M | 0.105M | 0.034M |
| TRAIN_A | ≈ 0.2M | 1.64M | 0.55M |
| TRAIN_B | 0.46M | 2.84M | 1.20M |

| Step (INFER + TRAIN + REFRESH) | H10.1 | Measured design | Overlapped |
|---|---:|---:|---:|
| with TRAIN_A | 5.29M, 26.4 ms | 6.83M, 34.2 ms (24% margin) | 5.65M, 28.3 ms (37%) |
| with TRAIN_B | 5.31M, 26.5 ms | 7.80M, 39.0 ms (13% margin) | 6.07M, 30.4 ms (33%) |

At 200 MHz the measured design still fits the 45 ms step, but the 150 MHz fallback (H10.2) no longer does
(7.80M cycles need ≥ 174 MHz). Overlapping the groups (read the next group while the current one computes and
writes) would bring it back; it changes only the inside of `wm3_vec.v`, not its ports.

### 14.34 G21: overlap the vector-unit groups? (decided: a)

| | (a) Keep the simple version now, overlap later only if needed | (b) Overlap the groups now |
|---|---|---|
| Vector-unit time | 4.4 cycles per value; worst step 39.0 ms at 200 MHz (13% margin) | ≈ 1.5 cycles per value; worst step 30.4 ms (33%) |
| 150 MHz fallback | lost (needs ≥ 174 MHz) | kept (worst step ≈ 40.5 ms) |
| Complexity | as built and tested | reads of group n+1 during compute of group n; a vector destination word shared by two groups needs forwarding; ≈ 1 more day |
| Later change | inside `wm3_vec.v` only, the ports and testbench stay | — |

**Recommendation: (a).** It is built and bit-exact, 200 MHz still fits, and the overlap can be added inside the
same block once the whole-chip count (integration) shows whether it is needed.

**Decision (user, 2026-12-19): (a), keep the simple version.** The worst step is 39.0 ms at 200 MHz (13% margin);
the 150 MHz fallback is no longer available unless the groups are overlapped. That is revisited once the whole
chip runs (integration), inside `wm3_vec.v` only.

**Revisited (user, 2026-12-19, after integration): (b), overlap the groups.** The whole chip measured 42.5 ms for
the TRAIN_B step (5.5% margin). The overlap is built (§8.10): the worst step is now 35.9 ms (20% margin), §14.38.

### 14.35 Progress: scalar-unit RTL (done)

Built and tested as described in §9.8: `wm3_scalar` (unit sums, clip factor, E_g / E_T registers) and the
vector unit's new SQSUM operation (opcode 24, `OP_SQSUM`). `make test` passes the MAC engine, the vector unit
(1,262 passes) and the scalar unit (6,732 commands); lint is clean; pytest 45 passed. Per TRAIN_B, the scalar
work costs ≈ 79K cycles (0.4 ms), which moves the worst step (with TRAIN_B) from 39.0 to ≈ 39.4 ms of 45 ms. Next block (G19): the address generators.

### 14.36 Progress: address-generator RTL (done)

Built and tested as described in §11.5: five blocks in `src/agen` (MATVEC tiles, record fields, the TRAIN_B
record walk, UNITIO, the unit counter) and a generated layout header. Every access of 1,286 jobs matches a
reference stream that is itself proven against the golden model's data. One correction to §11.1: UNITIO needs a
512-bit gather buffer, because a TRAIN_B unit's elements are spread over the lanes; it is fixed wiring, with no
choice to make and no time cost. The TRAIN_B walk keeps up with the MAC (≤ 16 cycles per record); steps skipped
by v_t = 0 still cost ≈ 6 cycles each, at most ≈ 0.18M cycles, so the worst step is ≤ 40.3 ms of 45 ms
(was ≈ 39.4). The exact TRAIN_B count comes at integration. `make test` passes all four blocks; lint is clean;
pytest 110 passed. Next block (G19): the step sequencer and the AXI4-Lite registers.

### 14.37 Progress: step sequencer and registers (done)

Built and tested as described in §12.5: `wm3_seq` (step table walk, one loop level, flags, lane enables,
exponent file, MAX registers, register mux) and `wm3_regs` (spec §8 over AXI4-Lite). All 30,400 jobs of the
four commands start in the golden order with the right loop variable, lanes and exponents. Control costs
2 cycles per job (≈ 51K cycles per TRAIN_B), so the worst step is ≤ 40.6 ms of 45 ms. `make test` passes all
five blocks; lint is clean; pytest 110 passed. Next (G19): integration, which adds the job controllers that
connect the address generators, the MAC engine and the buffers.

### 14.38 Progress: core integration (done) and the measured step time

Built and tested as described in §12.6. `wm3_core` now has the registers, the sequencer, four job controllers
(`wm3_jx_fld`, `wm3_jx_mv`, `wm3_jx_gu`, `wm3_jx_ui`), the MAC engine, the vector unit and the scalar unit.

**Result.** All four commands run end to end and leave the SRAM image exactly as the golden model does.
`make test` passes all nine benches (mac, vec, scalar, agen, seq, and core × 4 commands); lint is clean.

**Found while integrating:**
- TRAIN_A's activation r_hat keeps its exponent in field 2 of its own word. Its field descriptor now says so.
- The job checksums now count only the enabled lanes, as the golden model does (masked lanes keep stale values).
- A bias record is one OUTER issue (H3.10), not 16.
- The E_T table is written at the end of TRAIN_B, with busy held through it.
- The counter `wm3_ag_ucnt` now restarts whenever `start` is asserted.

**Measured step time** (200 MHz, 45 ms step; full cycle counts in §12.6):

| Step | H10.1 | Before integration (estimate) | Integrated, simple vector unit | Integrated, overlapped (G21 b) |
|---|---:|---:|---:|---:|
| INFER + TRAIN_A + REFRESH | 5.29M, 26.4 ms | ≈ 6.85M | 7.74M, 38.7 ms (14%) | **6.88M, 34.4 ms (24%)** |
| INFER + TRAIN_B + REFRESH | 5.31M, 26.5 ms | ≈ 7.85M, ≤ 40.6 ms | 8.50M, 42.5 ms (5.5%) | **7.17M, 35.9 ms (20%)** |

**Vector-unit overlap (G21 b, done).** With the TRAIN_B step at 5.5% margin, the user chose to overlap the
vector-unit groups (§14.34). Inside `wm3_vec.v` only:
- the next group's words are read into a second read set while the current group computes;
- a group's writes run beside the next group's compute, and port L serves writes before reads;
- a destination word shared by two groups is taken from the last group's merged copy.

Vector-unit time per value fell from 4.4 to 2.3 cycles: TRAIN_A 1.65M → 0.86M, TRAIN_B 2.96M → 1.72M. The
second read set costs 6 Kbit of flip-flops. All 1,262 vector-unit test passes and all four end-to-end commands
are still bit-exact. Three deliberately broken versions each fail:
- no shared-word copy (6 passes wrong);
- reads ahead of writes on port L (258 passes wrong);
- computing before the last read lands (118 passes wrong).

The 150 MHz fallback (H10.2) is still out of reach: 7.17M cycles need ≥ 160 MHz. The largest remaining items are
MATVEC issue (4.77M in TRAIN_A, fixed by the MAC count), GRADUNIT issue (3.97M), and the vector unit's 7-cycle
group floor.
