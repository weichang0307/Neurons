# WM-chip v2: hardware design specification

**A learning world-model accelerator macro, 65 nm, 200 MHz**

| | |
|---|---|
| Document | Hardware design specification, for the RTL / physical design team |
| Version | 1.0 (2026-12-12) |
| Status | Algorithm frozen; architecture and interface at draft level, ready for RTL |
| Bit-exact reference | `neurons/hw/golden.py`, `neurons/hw/golden_train.py` |
| Test vectors | `outputs/wm_chip_v2/vectors_arx_gb16/` |

---

## How to use this document

This document is self-contained: it tells the hardware team what to build, how it is expected to be built,
and how it will be checked. It consolidates the project's separate specs:

| Topic | Detailed source |
|---|---|
| Algorithm | [wm_chip_algorithm_v2.md](wm_chip_algorithm_v2.md) |
| Bit-exact arithmetic | [wm_chip_golden_v2.md](wm_chip_golden_v2.md) and the golden code |
| Architecture numbers | [wm_chip_arch_v2.md](wm_chip_arch_v2.md) |
| Interface | [wm_chip_io_v2.md](wm_chip_io_v2.md) |
| Training datapath background | [training_datapath_v2.md](training_datapath_v2.md) |
| Plain-language overview | [wm_chip_architecture_guide.md](wm_chip_architecture_guide.md) |

**Order of authority.** If two sources disagree: the golden model **code** wins over every document, then the
golden-model document, then this specification, then the others. Any disagreement found during design is a bug in
the documents: report it, don't resolve it silently.

**The golden rule of this project.** The RTL must reproduce the golden model **bit for bit**: every rounding,
alignment, table entry, accumulator width and random draw. The architecture is free to choose timing, parallelism,
memory layout and scheduling, but **never** to change a value the golden model computes.

**Conventions.**
- KB = 1024 bytes. MB = 1024 KB.
- "Lane" = one of the 8 batch lanes of the matrix engine (a trajectory, or a training window).
- BV(b) = block-floating-point vector with b-bit mantissas (§4.1).
- Q*n* = fixed point with *n* fractional bits (value × 2^n).
- ⚑ marks a decision the hardware team is expected to make or confirm.

---

## Contents

1. Scope and deliverables
2. System context and usage
3. The algorithm the chip runs
4. Numerics: the bit-exact rules
5. Top-level architecture
6. Block specifications
7. Memory subsystem
8. Commands: microcode programs and schedules
9. External interface
10. Performance budget
11. Physical design targets: area, timing, power, DFT
12. Verification plan and acceptance criteria
13. Suggested implementation plan
14. Open items, risks and decision log

Appendix A. Tensor table · Appendix B. Constants · Appendix C. Glossary

---

## 1. Scope and deliverables

### 1.1 What the chip does
The chip runs a learned **world model** for a robot controller and learns it on board:
1. **Filter (OBSERVE):** fold each sensor reading into a 128-number belief state x.
2. **Plan (PLAN):** choose each action by MPPI: sample candidate action sequences, imagine their outcomes with the
   world model, refine towards the best ones.
3. **Advance (COMMIT):** move x one step forward with the executed action.
4. **Learn (TRAIN):** between episodes, train the world model, reward head and value head with backpropagation
   through time and AdamW, entirely on chip, on experience the host sends back.
5. **Serve an external actor-critic (READ_LATENT, IMAGINE, ENCODE):** expose the latent and imagined rollouts so a
   host-side policy can use the model instead of (or as well as) the planner.

### 1.2 Deliverables
| Deliverable | Notes |
|---|---|
| Synthesizable RTL of the macro | single clock domain, AXI4-Lite slave |
| Microcode image | programs for all 13 commands, plus tables (§6.3, §8) |
| Testbench | replays the golden test vectors; bit-exact comparison |
| Hard macro (GDS, LEF, LIB, netlist) | 65 nm, through APR; SRAM macros from the foundry compiler |
| Integration notes | for the SoC team: clock, reset, interrupt, register map, boot sequence |

**Not in scope:** a test chip (none is planned), pads, PLL, the host software, the environment, the replay buffer.

### 1.3 Key figures
| Item | Value |
|---|---|
| Process / clock | 65 nm, 200 MHz single domain (clock supplied by the SoC) |
| Interface | AXI4-Lite slave (32-bit data, 12-bit address), 1 level interrupt |
| Compute | 128 INT16 MACs (16 × 8), 40-bit accumulators; 25.6 GMAC/s peak |
| On-chip SRAM | ≈1.40 MB |
| Model | flat GRU, latent 128, MLP width 128, 197K trained parameters + 17K target copy |
| Control rate | 20 Hz (50 ms per control step) |
| Area (estimate) | ≈13–14 mm² (≈12 mm² SRAM) |
| Power (estimate) | ≈0.1–0.15 W busy; ≈50–100 mW averaged over an episode |

---

## 2. System context and usage

![System context](img/system_context.svg)

### 2.1 Division of work
| Host (SoC CPU) | Chip (this macro) |
|---|---|
| Sensors and actuators, episode control | OBSERVE, PLAN, COMMIT |
| Float → integer conversion of all inputs | All arithmetic on integers |
| Replay buffer, window sampling, choice of blind-span start b0 | TRAIN on the batches the host sends |
| Observation normalizer μ, σ (computed once from 5 random seed episodes) | Latent normalizer for the value head (kept on chip) |
| Loads microcode, tables and initial weights at boot | Holds all weights and optimizer state |

### 2.2 Session flow
![Session flow](img/session_flow.svg)

```
boot:     LOAD 0x60 (microcode + tables) → INIT → LOAD weights (+ CONFIG)
seed:     5 random episodes driven by the host → LOAD 0x20 (observation normalizer)
episode:  250 × [ OBSERVE → PLAN → host applies action → COMMIT ]                (12.5 s at 20 Hz)
pause:    LOAD_BATCH(0); 125 × [ TRAIN(k) ‖ LOAD_BATCH(1−k) ]                      (≈1.8 s)
repeat episode + pause
```

The world model is **frozen while acting** and changes only in the pause. Planning and training never share the
datapath. (Interleaving training into the acting time is being evaluated in software; it would be a microcode
schedule change only, since one update fits in a control step's spare time.)

![Command sequence](img/cmd_sequence.svg)

---

## 3. The algorithm the chip runs

This section explains the computation so the hardware is understandable. The **exact** integer definitions are in
§4 and in the golden model.

### 3.1 Dimensions
| Symbol | Value | Meaning |
|---|---:|---|
| Dobs | 15 | observation dimensions (fixed in silicon as the maximum; fewer can be zero-padded) |
| A | 6 | action dimensions, each in [−1, 1] |
| d | 128 | latent state x |
| h | 128 | hidden width of every MLP and of the GRU input |
| γ | 0.99 | discount |
| r_max | per task (CONFIG) | maximum reward per control step; V is clamped to [0, r_max] |

### 3.2 World model
![World model, one step](img/world_model.svg)

**evolve(x, a)**, the prior step:
```
u  = ReLU(W_a a + b_a)                         # action scaling 1/0.6 folded into W_a by the host
gi = W_ih u + b_ih ;  gh = W_hh x + b_hh       # 384 = 3 × 128 each; gate order r, z, n
r  = σ(gi_r + gh_r) ;  z = σ(gi_z + gh_z)
n  = tanh(gi_n + r ⊙ gh_n)
x' = (1 − z) ⊙ n + z ⊙ x
```
**predict(x)** = dec1(ReLU(dec0(x))) → ô (15, normalized observation space).

**assimilate(x, o)** (sensor visible):
```
õ  = (o − μ_obs) · (1/σ_obs)
e  = õ − predict(x)
x' = x + upd2(ReLU(upd1(ReLU(upd0([x, õ, e, 1])))))      # 128 + 15 + 15 + 1 = 159 inputs
```
When the sensor is masked (training blind span, planning), assimilate is the identity.

**Heads:** reward(x) = rew1(ReLU(rew0(x))) (128→64→1). value(x) = v1(ReLU(v0(ẑ))) (128→128→1) with
ẑ = (x − μ_z)/σ_z, clamped to [0, r_max].

There is **no normalization layer** anywhere (the soft layer-norm loss was removed on 2026-12-10).

![World model unrolled](img/world_model_unrolled.svg)

### 3.3 Planner (MPPI)
| Parameter | Value |
|---|---|
| Horizon H | 8 |
| Iterations | 3 |
| Samples N | 64 (training episodes) or 128 (evaluation) |
| Elites E | min(64, max(2, N/4)) = 16 at N=64, 32 at N=128 |
| Temperature τ | 0.5 |
| std_init / std_min | 1.0 / 0.05 |

```
mean ← mean shifted one step (last step repeated);  std ← std_init
repeat 3 times:
    acts = clamp(mean + std·ε, −1, 1), ε ~ Irwin–Hall(4);   acts[sample 0] = clamp(mean)
    for each sample i (8 at a time, one per lane):
        x ← x_t ; R_i = Σ_h γ^h · reward(evolve^h(x, acts_i)) + γ^H/(1−γ) · value(x_H)
    top ← E largest R_i
    w   = softmax(τ · (R_top − max R_top) / std(R_top))
    mean = Σ w·acts_top ;  std = max(std_min, sqrt(Σ w·(acts_top − mean)²))
action = mean[0] (evaluation)   or   acts_top[k][0], k drawn with probability w (training)
```

### 3.4 Training (one TRAIN command = one update)
- **Batch:** 8 windows × 49 steps of (o, a, r), sent by the host. Windows run in the 8 lanes.
- **Blind span:** sensors hidden on steps [b0, b0+24), b0 ∈ 8..16 chosen by the host; loss weight 2.5 on the
  blind-span predictions.
- **World model + reward head:** forward over 48 steps from x = 0; losses = weighted MSE on predicted observations
  + MSE on rewards; gradients by backpropagation through all 48 steps; global-norm clip 1.0; AdamW (lr 3e-4,
  wd 1e-4).
- **V head (separate optimizer):** 216 pairs (t, t+5), t ∈ [16, 42], from the forward latents (no gradient into
  the world model); target = 5-step discounted reward + discounted V-target value; clip 10; AdamW without wd.
- **V target:** exponential moving average of the V head (τ = 328/2^16).
- **Latent normalizer:** batch statistics of the latents, copied on update 1, blended in every 20 updates.

---

## 4. Numerics: the bit-exact rules

All arithmetic is integer. This section restates the golden model's rules; the code is the reference.

### 4.1 Formats
| Name | Representation | Used for |
|---|---|---|
| BV(b) | b-bit signed mantissas, one power-of-two exponent per vector: value = m · 2^e | activations, GRU state, deltas, gradient rows |
| QTensor | INT16 mantissas, one exponent per tensor | weights, biases, V target, observation normalizer |
| Q14 | int, value · 2^14 | actions, plan mean, plan std |
| Q16 | int, value · 2^16 | rewards, returns, V in the planner and IMAGINE |
| Q12 | int, value · 2^12 | table inputs, softmax argument, latent normalizer registers |
| log8 | 8-bit code c with per-tensor top T: log2(s)·16 = T − c | AdamW √v |

| Quantity | Width |
|---|---|
| Weights, biases, V target | INT16, per-tensor exponent |
| GRU state, GRU layer inputs/outputs, gates | 16-bit BV |
| MLP layer inputs/outputs | 8-bit BV (may be stored at 16 bits; values must be identical) |
| Backward deltas, gradient buffer | 16-bit, stochastic rounding |
| AdamW m | INT8, per-tensor exponent, stochastic rounding |
| Accumulators | 40-bit signed |

### 4.2 Primitives
| Primitive | Definition |
|---|---|
| rshift_round(x, s) | (x + 2^(s−1)) >> s, arithmetic shift, round half up; s clamped to [0, 62] |
| shift(x, k) | x << k for k ≥ 0, else rshift_round(x, −k) |
| srshift(x, k) | stochastic: (x + r) >> k, r = 32 random bits aligned to the top of the k dropped bits (r = u32 >> (32−k) for k ≤ 32, u32 << (k−32) otherwise); k ≥ 62 gives 0. One u32 per element, row-major order |
| requant(m, e, b) | s = max(0, bitlen(max\|m\| over the vector) − (b−1)); m' = rshift_round(m, s) or srshift(m, s); saturate to ±(2^(b−1)−1); e' = e + s. **Never shifts left** |
| align(a, b) | e_r = max(min(e_a, e_b), max(e_a, e_b) − 30, top − 60), top = max over operands of (e + bitlen(max\|m\|)); both shifted to e_r with `shift` |
| add / sub | align, add exactly, optionally requant |
| mul | m_a·m_b, exponent e_a + e_b (exact) |
| concat | all parts aligned to e_r = max(min e, max e − 30, top − 60), then requant |
| to_fixed(v, F) | shift(m, e + F) |
| isqrt | floor(√v), exact |

**Hardware consequence:** block FP needs the maximum of a whole vector before any element can be rounded. Every
rounding point is therefore two-pass: produce exact values while tracking max |m|, then round (§6.6).

### 4.3 Linear layer
```
xq  = requant(x, in_bits)                       nearest
acc = Σ_k W.m[i,k] · xq.m[k]                    exact; e_acc = e_x + e_W
e_r = max(e_acc, e_b − 23)
m   = shift(acc, e_acc − e_r) + shift(b.m, e_b − e_r)        saturate to 40 bits
y   = requant(m, e_r, out_bits)                 nearest
```
in/out bits: 8/8 for every MLP layer; 16/16 for W_ih and W_hh. The act_proj input is the Q14 action rounded to
8 bits.

### 4.4 Tables
| Table | Entries | Contents |
|---|---:|---|
| TANH_T | 33 | round(tanh(−4 + 0.25k) · 2^14), k = 0..32 |
| E2_T | 65 | round(2^(j/64) · 2^15) |
| P8 | 8 | round(2^(j/8) · 2^15) |
| N16 | 16 | round(2^(−j/16) · 2^15) |
| LG64 | 64 | round(log2(1 + f/64) · 2^8) |

- **tanh(x · 2^p):** x_q = shift(m, e + 12 + p) (|m| pre-clamped to 2^20 when the shift is left); clamp to
  ±4·2^12; u = x_q + 4·2^12; i = min(u >> 10, 31); f = u − (i << 10);
  y = T[i] + rshift_round((T[i+1] − T[i])·f, 10) (Q14). Slope for backward = (T[i+1] − T[i]) · 4, 0 when
  |x_q| ≥ 4·2^12.
- **sigmoid(x)** = 2^14 + tanh(x/2), at exponent −15 (p = −1). Slope = tanh slope / 4.
- **exp(z), z ≤ 0 in Q12 → Q15:** y = rshift_round(z · round(log2 e · 2^14), 14); k = floor(y / 4096);
  f = y − 4096k; v = E2[f >> 6] + rshift_round((E2[(f>>6)+1] − E2[f>>6]) · (f & 63), 6); result = rshift_round(v, −k).

### 4.5 Random numbers
Every random number is a pure function of (stream, counter), so the hardware may generate draws in any order as
long as each element uses its own **row-major index** within the call.

```
hash32(x): x ^= x>>16; x *= 0x7feb352d; x ^= x>>15; x *= 0x846ca68b; x ^= x>>16       (mod 2^32)
base       = hash32((seed · 0x9E3779B1 + stream) mod 2^32)
draw i     = hash32(base + ctr + i);   ctr += numel after each call
```
Streams 3 and 4 use a multiply-free ARX generator instead (`CFG["arx_streams"] = (3, 4)`, the RTL target):
```
arx32(x): L = x >> 16, R = x & 0xFFFF;  6 rounds:  L = (rotr16(L,7) + R mod 2^16) ^ k_i;  R = rotl16(R,2) ^ L
          output (L << 16) | R          k_i = hash32(base + 1 + i) & 0xFFFF   (6 key registers per stream)
draw i     = arx32(ctr + i)
```
| Stream | Use | Generator | Rate needed |
|---:|---|---|---|
| 1 | planner noise ε | hash32 | ≈1 draw/cycle |
| 2 | training elite pick | hash32 | 1 per PLAN |
| 3 | backward deltas, gradient-buffer rounding | ARX | up to 16 draws/cycle |
| 4 | optimizer (clip rounding, m, log8 code, weights, V target) | ARX | 16 draws/cycle |

Draw order is the order of operations in the golden code, row-major within a call. Zero-padding elements (act.w,
upd0.w, gradient rows padded to 16) **do** take part in rounding and **do** consume draws.

### 4.6 Validation of the numerics
| Check (walker task, seed 0) | Result |
|---|---|
| End-to-end training with the integer formats (software) | evaluation 190 vs 183 for the float reference |
| Golden integer gradients vs float autograd | cosine 0.98–1.00, norms within 4% |
| Acting with the golden model | 192 ± 18 vs 193 ± 25 (float), 10 episodes |
| 40-bit accumulator saturation | never observed |
| ARX streams and 16-element gradient blocks | gradient cosines unchanged to 3–4 digits |

---

## 5. Top-level architecture

![Top-level block diagram](img/top_level.svg)

### 5.1 Blocks
| Block | Function | §  |
|---|---|---|
| AXI4-Lite slave | registers, CONFIG, 64-word input and output FIFOs | 6.1 |
| Command FSM | decode, payload receive, start program, result send, errors, interrupt | 6.2 |
| Microcode sequencer | runs the command programs; loops, calls, address generators | 6.3 |
| Matrix engine | 16 × 8 INT16 MAC array, modes F / B / G | 6.4 |
| Accumulator scratch + requant unit | exact results, vector max, rounding to 8/16 bits | 6.5–6.6 |
| Elementwise unit | aligned add/sub/mul, ReLU, GRU gating, tanh/sigmoid/exp tables | 6.7 |
| RNG | 4 streams: 2 hash32, 2 ARX (16 lanes) | 6.8 |
| Planner unit | noise generation, returns, top-E, refit, pick | 6.9 |
| Optimizer | gradient clip, AdamW, V-target EMA, 16 weights/cycle | 6.10 |
| Scalar SFU | isqrt, divide, normalizer statistics | 6.11 |
| SRAM subsystem | ≈1.40 MB in many 8–32 KB macros | 7 |

### 5.2 Clocks, reset, power
- **One clock domain:** `clk`, 200 MHz, from the SoC. The AXI4-Lite interface runs on the same clock. ⚑ If the SoC
  bus runs on another clock, the SoC side provides the clock-domain crossing.
- **Reset:** `rst_n`, asynchronous assert, synchronous deassert. After reset all SRAM contents are undefined; the
  host must load microcode before any compute command (§9.7).
- **Power:** single core supply. No power gating of the SRAM (it holds the learned weights). ⚑ Clock gating per
  block is expected (the chip is idle most of each control step; §11.3).

---

## 6. Block specifications

### 6.1 AXI4-Lite slave
- 32-bit data, 12-bit byte address, all registers word-aligned (map in §9.2).
- **FIFO_IN / FIFO_OUT:** 64 × 32-bit each, little-endian payload packing (low byte first).
- **Flow control through the bus handshake:** a write to a full FIFO_IN holds WREADY low; a read from an empty
  FIFO_OUT holds RVALID low. Nothing is dropped. FIFO_IN_LEVEL / FIFO_OUT_LEVEL let the host avoid stalls.
- ⚑ Bus stall time: a host that reads FIFO_OUT before data exists stalls the bus. If the SoC interconnect has a
  timeout, the integration notes must tell host software to poll the level registers.
- **CONFIG** (0x100–0x1FF) writes are ignored (and flagged ERR = BUSY) while BUSY.

### 6.2 Command FSM
![Command FSM](img/command_fsm.svg)

| State | Action |
|---|---|
| Idle | wait for a CMD write |
| Decode | check opcode, arguments, expected payload length, readiness (microcode loaded, slot full, …) |
| Receive | move payload words from FIFO_IN to their SRAM destination (skipped if no payload) |
| Execute | start the command's microcode program; wait for END |
| Send result | move result words to FIFO_OUT (skipped if none; may overlap Execute for streaming outputs) |
| Done | set DONE, raise `irq` if enabled, return to Idle |
| Error | set ERR code, raise `irq` if enabled, discard the command, return to Idle |

**Busy rule:** while BUSY, the only command accepted is `LOAD_BATCH` into a **free** stage slot. Its Receive runs
concurrently with the current Execute (a second, small receive engine owns the stage-slot write port). Any other
command sets ERR = BUSY and is ignored. STATUS.STAGE_FREE shows which slots are empty.

**ABORT** (CTRL bit 1) stops the running program at the next instruction boundary, flushes FIFOs, sets ERR =
ABORTED. Chip state after an abort is undefined except for the weights/optimizer state when the abort hits outside
the optimizer sweep. ⚑ The team may choose to make ABORT unavailable during TRAIN's optimizer phase.

### 6.3 Microcode sequencer
**Purpose.** All 13 commands are built from the same few datapath operations. Each command runs one stored
program; the host never issues individual instructions (user decision).

**Store:** 4K × 64-bit words in SRAM (32 KB), loaded by the host with `LOAD 0x60` after reset. Commands other than
LOAD/READ return NOT_READY until it is loaded.

**Instruction model.** Each instruction is a **macro-op** that can run for thousands of cycles: hardware address
generators walk a whole matrix or vector. The sequencer issues the next instruction when the unit it needs is free
(scoreboard per unit). Matrix ops and elementwise ops on independent data may overlap.

**Instruction classes** (the bit encoding is the RTL team's choice ⚑):
| Class | Instructions |
|---|---|
| Matrix | `MV` (mode F, y = W·x), `MVT` (mode B, δx = Wᵀ·δ), `OUTER` (mode G, into the gradient buffer) |
| Rounding | `RQ` (to 8 or 16 bits, nearest or stochastic, with stream select) |
| Elementwise | `ADD`, `SUB`, `MUL`, `RELU`, `RELU_B` (mask by saved pattern), `TANH`, `SIG`, `GRU_F`, `GRU_B`, `CAT`, `COPY` |
| Planner | `SAMPLE`, `RET`, `TOPK`, `REFIT`, `PICK` |
| Training | `LOSS`, `NORM2`, `OPT`, `EMA`, `ZSTAT` |
| Scalar | `ISQRT`, `DIV` |
| RNG | `RNG_SET` (stream select, counter save/restore) |
| Control | `LOOP`/`ENDLOOP`, `CALL`/`RET_SUB`, `IF`, `DMA_IN`/`DMA_OUT`, `END` |

**Recommended format** (guidance, not mandatory): 64-bit word = opcode (6) + unit flags + operand **descriptor
indices** rather than raw addresses. A descriptor table (in the microcode SRAM) holds per tensor/vector:
SRAM bank and base address, rows M, columns K (padded), bits, exponent location, lane count. Loop counters
(time step t, lane block, iteration, pass) are registers that descriptors may add with a stride, so one `MV` inside
a `LOOP` over t addresses the right checkpoint row. This keeps programs small (estimates below) and lets the
weight layout change without rewriting programs.

| Program | Estimated words |
|---|---:|
| OBSERVE | ~25 |
| COMMIT | ~15 |
| PLAN | ~80 |
| TRAIN (FWD + BWD + VTRAIN + CLIP + ADAMW + TAIL) | ~600–900 |
| IMAGINE / ENCODE | ~40 each |
| LOAD / READ, SNAPSHOT / RESTORE, INIT | ~35 together |
| **Total** | **≈1–1.5K of 4K** |

**Tables.** TANH_T, E2_T, P8, N16, LG64 (≈0.4 KB) are delivered in the same `LOAD 0x60` image and held in small
register files next to the units that use them. ⚑ A ROM is acceptable if the team prefers; the values are fixed
by the golden model.

### 6.4 Matrix engine
![Matrix engine](img/matrix_engine.svg)

**Array:** 128 MACs = 16 weight lanes (output rows, or columns in mode G) × 8 batch lanes. Each MAC multiplies an
INT16 weight (or delta) by a 16-bit activation (8-bit activations sign-extended) into a **40-bit** accumulator.
Accumulators saturate at ±(2^39 − 1) (never reached in golden runs; saturation must still be implemented as the
golden model specifies).

| Mode | Computes | Per cycle | Cycles for an M × K layer, 8 lanes |
|---|---|---|---|
| F | y_b = W·x_b | read a 16-row column slice W[i..i+15, k]; broadcast x_b[k] to lane b | ⌈M/16⌉ · K |
| B | δx_b = Wᵀ·δ_b | read a 16-column row slice W[i, k..k+15]; broadcast δ_b[i] | ⌈M/16⌉ · K (same) |
| G | ΔW += Σ_b δ'_b ⊗ x_b | MAC(i, j) accumulates over b = 0..7 in 8 cycles; tile = 8 rows × 16 columns | M · K / 16 |

**Mode G details.** The 16 weight lanes take 16 columns j (x_b[j]), the 8 batch lanes take 8 rows i (δ_b[i]).
Each finished tile is exactly 8 gradient-buffer blocks (one exponent per 16-element block), rounded as soon as it
completes. Before accumulation each lane's δ is pre-shifted by a barrel shifter to the common exponent
e_r = max_b(e_δ,b + e_x,b) − 4 (golden §8). The bias row uses Σ_b shift(δ_b, e_δ,b − (max e_δ − 4)).

**Weight layout without a transposed copy.** Weights are stored as 16 × 16 tiles spread over 16 SRAM banks with a
diagonal skew (element (r, c) of a tile in bank (r + c) mod 16). Both a tile row and a tile column are then one
conflict-free 16-word read, so modes F and B share one copy. A small 16 × 16 crossbar/rotator re-orders the words.

**Exactness.** Products and sums are exact; the bias is aligned and added in the requant path (§4.3).

**Utilization notes.** With one lane active (OBSERVE, COMMIT) the array runs at 1/8 utilization; this is accepted
(those commands take ≈35–50 µs). Layers with K < 16 (act_proj, K = 6 padded to 16) waste columns; accepted.

### 6.5 Accumulator scratch
Matrix outputs are written as 40-bit exact values to an accumulator scratch of 384 rows × 8 lanes × 40 bits
(15 KB), while one comparator per lane tracks max |m| of the vector being produced.

### 6.6 Requant unit
Second sweep over the scratch, 16 elements per cycle:
1. take the tracked vector max → leading-one detect → shift s (§4.2 requant);
2. add bias (aligned per §4.3) where applicable;
3. shift-round (nearest, or stochastic with a draw from the selected RNG stream);
4. saturate; write 8- or 16-bit mantissas and the new exponent.

Cost: ⌈M/16⌉ cycles per layer and lane-block, small next to the K cycles of the matrix op. The same unit serves
every rounding point on the chip (matrix outputs, elementwise results, deltas).

### 6.7 Elementwise unit
- **Width:** 32 elements/cycle (4 per lane).
- **Adders and aligners:** 64-bit (golden `align` allows tops up to 60 bits).
- **Operations:** aligned add/sub, exact multiply, ReLU and stored ReLU masks, GRU forward gating and its backward
  (golden §8 formulas), concat with re-alignment, copy.
- **tanh / sigmoid:** TANH_T piecewise-linear interpolation; outputs both value and slope (slope saved for backward).
- **exp:** E2_T interpolation (used by the planner's softmax; may be shared with the planner unit ⚑).
- Results that need block-FP rounding go through the requant unit (vector max first).

### 6.8 RNG
- **Streams 1–2:** one shared hash32 unit, 1 draw/cycle (two 32 × 32 multipliers, may be pipelined).
- **Streams 3–4:** 16 parallel ARX pipelines, 6 rounds each (6 stages), each round one 16-bit add, two rotates,
  two XORs: ≈96 16-bit adders total. 6 key registers per stream.
- **Per-stream registers:** base (32 bits), counter (32 bits), keys. Counter save/restore (`RNG_SET`) supports
  grouped backward passes (§7.3).
- **Indexing:** the draw for element (r, c) of a call is index base_index + r·cols + c, whatever order the hardware
  visits elements. The address generators supply the index.

### 6.9 Planner unit
| Function | Specification |
|---|---|
| Noise | ε (Q12) = rshift_round((Σ of 4 × (u32 & 4095) − 8190) · round(√3·2^14), 14); acts (Q14) = clamp(mean + rshift_round(std·ε, 12), ±2^14); sample 0 uses the mean. Candidate actions are **regenerated** from their RNG index when needed, never stored |
| Returns | one Q16 accumulator per lane; γ^h constants (Q16) in a 9-entry register table; horizon term rshift_round(clamp(V,0,r_max·2^16) · round(γ^H/(1−γ)·2^8), 8) |
| Top-E | stable descending insertion list, E ≤ 32, 48-bit entries (R, index); each return inserted as its lane finishes, hidden behind the next rollouts |
| Refit | golden §7: μ_R, var, isqrt (SFU); z = −((R_max − R)·2^11 + sd/2)/sd (one reciprocal per iteration, then multiplies), clamp ≥ −16·2^12; w = exp(z); S = Σw; one divide (2^40/S); weighted mean and std over E × 8 × 6 values; 48 isqrt per iteration |
| Pick | evaluation: mean[0]. Training: k = #{cumsum(w) ≤ (u32·S) >> 32} (stream 2), action = acts_top[k][0] |
| State | plan mean, std [8][6] Q14; returns; top-E list; ≈4 KB |

### 6.10 Optimizer
Streams through every tensor, 16 weights per cycle. Per weight: read g (gradient buffer), m, code, W; write m,
code, W.

**Per update, per optimizer group** (world model + reward head; V head):
1. **Clip factor (exact, SFU):** per block S = Σ m² at exponent 2e; ‖g‖ via isqrt; c = min(1, C/‖g‖), C = 1 (WM)
   or 10 (V), rounded to 16 bits. **c is applied to g before the moments** (g ← srnd(g·c), always, even when
   c = 1).
2. **α_t (exact, SFU):** β^t registers p ← rshift_round(p · round(β·2^32), 32), starting at 2^32;
   α = lr · isqrt((2^32 − p2) << 32)/2^32 / ((2^32 − p1)/2^32), rounded to 16 bits. No ε.
3. **m** = INT8 per tensor (stochastic) of β1·m + (1−β1)·g, β1 = round(0.9·2^16).
4. **√v (log8):** v = β2·v + (1−β2)·g², β2 = round(0.999·2^24); v decoded with P8; first update v = (1−β2)·g².
   Encode: k = bitlen − 1, f6 = 6 bits below the leading one, L_v = (e + k)·256 + LG64[f6];
   L_s = (L_v + (u32 >> 27)) >> 5; T = max L_s over nonzero entries; c = clamp(T − L_s, 0, 255) (255 where v = 0).
5. **Weights:** w ← w − α · m · 2^(−(L_s >> 4)) · N16[L_s & 15] (− lr·wd·w for the world model); exact aligned sums,
   then per-tensor INT16 (stochastic).
6. **V target:** θ_t ← θ_t + (θ − θ_t)·328·2^−16, exact aligned sum, per-tensor INT16 (stochastic).
7. **Latent normalizer** (SFU): μ, var over the 216 latents (Q12), σ = isqrt(var) + 4; copied on update 1, then every
   20th update μ_z += rshift_round((μ − μ_z)·3277, 16) (σ_z likewise, min 1).

**Four sweeps per tensor.** Per-tensor exponents (W, m) and the log8 top T depend on the tensor's new maximum, so
each tensor is swept 4 times: (1) exact m → max_m; (2) round m (stochastic) + v/L_s → T; (3) write code, exact W →
max_W; (4) round W (stochastic). Each sweep recomputes from stored operands with the **same RNG indices**, so the
result equals the golden model's single pass. Cost ≈ 4 × 197K / 16 ≈ 50K cycles ≈ 0.25 ms per update.

### 6.11 Scalar SFU
| Operation | Implementation | Users |
|---|---|---|
| isqrt | up to 96-bit operand, 1 result bit per cycle | planner (~50 per iteration), clip, α_t, latent normalizer (128 every 20 updates) |
| divide | restoring, ≈48 cycles | planner (2 per iteration), clip, α_t |

All scalars (clip factor, α_t) are computed on chip; no host round trip during TRAIN.

---

## 7. Memory subsystem

### 7.1 Bank budget
| Bank | Contents | Size |
|---|---|---:|
| W | 196,881 trained parameters, INT16, tiles padded to 16 + per-tensor exponents | 385 KB |
| V target | 16,641 × INT16 | 33 KB |
| m | INT8 per weight | 192 KB |
| code | log8 √v per weight | 192 KB |
| Gradient buffer | 16-bit per weight (rows padded to ×16) + 1 exponent per 16-element block | 387 KB |
| Checkpoints | x after assimilate, 8 windows × 48 steps × 128 × 16 bit (also the V-training latents) | 96 KB |
| Step cache | one step × 8 lanes of backward operands (layer inputs, masks, slopes, gates) | 32 KB |
| Deltas | δ vectors in flight, 8 lanes | 16 KB |
| Accumulator scratch | 384 × 8 × 40 bit | 15 KB |
| Stage | 2 × TRAIN batch (obs 8×49×15, act 8×49×6, rew 8×49) | 36 KB |
| Planner | returns, top-E, mean/std, 8 trajectory states | 4 KB |
| Microcode + tables + registers | | 34 KB |
| **Total** | | **≈1.40 MB** |

![SRAM budget](img/memory_bar.svg)

### 7.2 Banking and ports
| Bank group | Organization | Reason |
|---|---|---|
| W | 16 banks × 16-bit, diagonal skew | 16 weights/cycle in modes F and B, no transposed copy (§6.4) |
| m, code | 16 banks each | 16 weights/cycle in the optimizer |
| Gradient buffer | 16 banks, split into even/odd tile sets (ping-pong) | read-modify-write every cycle in mode G without dual-port cells |
| Activations, checkpoints, deltas, step cache | 8 lane-banks | one port per batch lane |
| Stage | 2 slots, separate macros | host writes one slot while TRAIN reads the other |

All macros 8–32 KB, single-port, from the 65 nm compiler. ⚑ Exact macro choice and aspect ratios after the SRAM
compiler data is available; the design needs ≥200 MHz access with margin for the read crossbar.

### 7.3 Gradient scheme (provisional: G = 1)
AdamW needs each weight's complete gradient before updating it, hence the gradient buffer.
| Scheme | Gradient buffer | Total SRAM | Training pause per episode |
|---|---:|---:|---:|
| **G = 1, full buffer (baseline)** | 387 KB | ≈1.40 MB | ≈1.8 s |
| G = 2, exact norm (4 backward passes) | 208 KB | ≈1.23 MB | ≈4.9 s |
| G = 4, exact norm (8 backward passes) | 130 KB | ≈1.15 MB | ≈8.4 s |

G is a **microcode parameter**: if floorplanning needs the area back, only the gradient-buffer instance shrinks;
no RTL change. With G > 1 the stream-3 RNG counter must be restored at the start of every pass (values then equal
the single-pass result).

### 7.4 Memory map
⚑ The internal address map is the RTL team's choice. Requirements: every LOAD/READ target (§9.6) must map to a
contiguous descriptor; tensor order and shapes follow Appendix A.

---

## 8. Commands: microcode programs and schedules

Each subsection lists the program's steps, the units involved, and the cycle budget. Diagrams use the same colors:
amber = host data, purple = compute, teal = chip state.

### 8.1 OBSERVE (op 0x02)
![OBSERVE](img/cmd_observe.svg)
1. Receive o (15 int16 + exponent) into the input buffer.
2. õ = requant((o − μ_obs)·(1/σ_obs), 16) (elementwise + requant).
3. p = predict(x): dec0 (128×128), ReLU, dec1 (15×128). (Computation is deterministic, so caching p from the
   previous step and recomputing it give identical values; the microcode may do either ⚑.)
4. e = requant(õ − p, 16); h = concat([x, õ, e, 1], 8).
5. upd0 (128×160 padded), ReLU, upd1, ReLU, upd2; x = requant(x + Δ, 16).

Lanes: 1. Cycles ≈10K (≈50 µs).

### 8.2 COMMIT (op 0x04)
![COMMIT](img/cmd_commit.svg)
1. Receive a (6 × Q14) → round to 8 bits.
2. act_proj (128×16 padded) + ReLU; gi = W_ih·u + b_ih (384×128); gh = W_hh·x + b_hh (384×128), 16-bit.
3. GRU_F: r, z (sigmoid of exact aligned sums), n = tanh(gi_n + r·gh_n); x = requant((2^15 − z)·n + z·x, 16).

Lanes: 1. Cycles ≈7K (≈35 µs).

### 8.3 PLAN (op 0x03)
![PLAN](img/cmd_plan.svg)
1. Shift plan mean one step; std = std_init.
2. For each of 3 iterations, for each batch of 8 samples:
   1. SAMPLE (stream 1) → 8 action sequences;
   2. 8 × evolve + reward, accumulating discounted returns (RET);
   3. V at the horizon; final return inserted into the top-E list (TOPK).
3. REFIT after each iteration.
4. PICK (stream 2 in training mode); send 6 × Q14.

Cycles per imagined step per 8 lanes: act 128 + W_ih 3,072 + W_hh 3,072 + rew0 512 + rew1 64 ≈ 6.85K MAC cycles,
×1.25 for elementwise work. V at the horizon: ≈1.15K. Total ≈1.6M cycles (**≈8 ms**) at N = 64, ≈3.3M (**≈17 ms**)
at N = 128.

### 8.4 TRAIN (op 0x06)
![TRAIN](img/cmd_train.svg)
1. **Forward** (FWD), t = 0..47, 8 lanes: assimilate (masked on the blind span) → store checkpoint x⁺_t (= z_t) →
   evolve → predict and reward heads; loss deltas δp_t, δr̂_t (stochastic, stream 3); accumulate the loss values
   for the result.
2. **Backward** (BWD), t = 47..0: recompute the step's forward from checkpoint x⁺_{t−1} into the step cache; backprop
   heads, GRU (GRU_B), assimilate path; `MVT` for δ inputs; `OUTER` for weight gradients into the gradient buffer
   (stream 3 rounding per block); carry δx to step t−1.
3. **V training** (VTRAIN): 216 pairs from the checkpoints; targets from the V target net; forward/backward of the
   V head; its own gradient buffer region.
4. **CLIP** per group, then **ADAMW** per tensor (4 sweeps), **EMA** of the V target, **ZSTAT** every 20 updates.
5. Send 3 × int32 Q16 losses (observation, reward, V).

Cycles per update (G = 1): forward 11.3K MAC cycles per step × 4 (forward, recompute, Wᵀδ, weight gradients)
× 1.3 (elementwise) × 48 steps ≈ 2.8M, + V training ≈0.12M, + optimizer ≈0.05M → **≈15 ms**.

### 8.5 IMAGINE (op 0x0C)
![IMAGINE](img/cmd_imagine.svg)
Rolls n ≤ 8 trajectories forward with host-given actions (no observations). Per step: evolve, then heads. Outputs
per step r̂ and V (Q16, V in per-step reward units, clamped to [0, r_max]) and optionally the latents. The live x
and plan are unchanged. No RNG. ≈8K cycles per step (≈40 µs).

### 8.6 ENCODE (op 0x0D)
![ENCODE](img/cmd_encode.svg)
Filters a loaded stage slot with every step visible: per step assimilate → output z_t → evolve (+ heads if
requested). Identical to TRAIN's forward with no blind span. No state change, no RNG. ≈15K cycles per step for 8
windows (≈3.7 ms for 49 steps).

### 8.7 Data-movement commands
| Command | Program |
|---|---|
| INIT (0x01) | zero x and plan mean, std = std_init, RNG bases from the seed, β^t = 2^32, update counter 0 |
| LOAD_BATCH (0x05) | FIFO_IN → stage slot (concurrent with a running command) |
| READ_LATENT (0x07) | x → FIFO_OUT |
| LOAD / READ (0x08 / 0x09) | DMA between FIFO and the target's descriptor |
| SNAPSHOT / RESTORE (0x0A / 0x0B) | copy x and plan state to/from one of 4 slots |

---

## 9. External interface

### 9.1 Ports
| Port | Width | Notes |
|---|---:|---|
| `clk` | 1 | 200 MHz |
| `rst_n` | 1 | asynchronous assert, synchronous deassert |
| AXI4-Lite slave | 32-bit data, 12-bit address | AW/W/B/AR/R channels |
| `irq` | 1 | level, active high; cleared by writing IRQ_STAT |
| `scan_en`, `scan_in[k]`, `scan_out[k]` | 1 + 2k | DFT |
| SRAM BIST / test mode | few | from the compiler's BIST wrapper |

### 9.2 Register map (byte offsets)
| Offset | Name | Access | Fields |
|---|---|---|---|
| 0x000 | ID | R | `0x574D0002` ("WM", version 2) |
| 0x004 | CFG_INFO | R | d = 128, Dobs = 15, A = 6, N_max = 128, G |
| 0x008 | CTRL | W | bit0 SOFT_RESET, bit1 ABORT |
| 0x00C | STATUS | R | bit0 BUSY, bit1 DONE, bits 4–7 ERR, bits 8–9 STAGE_FREE[1:0], bits 16–23 current opcode |
| 0x010 | CMD | W | opcode [7:0], arg0 [15:8], arg1 [31:16]; a write starts the command |
| 0x014 | IRQ_EN | RW | bit0 DONE, bit1 ERR, bit2 STAGE_FREE |
| 0x018 | IRQ_STAT | R/W1C | same bits |
| 0x01C | FIFO_IN_LEVEL | R | free words |
| 0x020 | FIFO_OUT_LEVEL | R | words waiting |
| 0x040 | FIFO_IN | W | payload words |
| 0x044 | FIFO_OUT | R | result words |
| 0x100–0x1FF | CONFIG | RW | algorithm constants (§9.7), writable only when idle |

### 9.3 Protocol
1. Host writes payload words to FIFO_IN (before or right after CMD).
2. Host writes CMD → BUSY = 1.
3. The program runs; results appear in FIFO_OUT.
4. DONE (and `irq`). Host reads results, clears IRQ_STAT.

**Error codes:** 0 OK, 1 BAD_OPCODE, 2 BAD_LENGTH, 3 BUSY, 4 BAD_TARGET, 5 NOT_READY, 6 ABORTED.

### 9.4 Commands
| Op | Name | arg0 / arg1 | Payload in | Result out |
|---:|---|---|---|---|
| 0x01 | INIT | – | – | – |
| 0x02 | OBSERVE | – | observation, 34 B | – |
| 0x03 | PLAN | mode (0 eval, 1 train) / N (64 or 128) | – | 6 × int16 Q14 (12 B) |
| 0x04 | COMMIT | – | 6 × int16 Q14 (12 B) | – |
| 0x05 | LOAD_BATCH | slot (0/1) | batch, 18,428 B | – |
| 0x06 | TRAIN | slot / b0 (8–16) | – | 3 × int32 Q16 losses (12 B) |
| 0x07 | READ_LATENT | – | – | 128 × int16 + int8 exponent + 3 pad (260 B) |
| 0x08 | LOAD | target id | target data | – |
| 0x09 | READ | target id | – | target data |
| 0x0A | SNAPSHOT | slot (0–3) | – | – |
| 0x0B | RESTORE | slot (0–3) | – | – |
| 0x0C | IMAGINE | n (1–8) + flags / H (1–64) | start latents + actions | per step r̂, V (+ latents) |
| 0x0D | ENCODE | slot + flags / T (1–49) | – (uses a loaded slot) | per window and step z_t (+ r̂, V) |

### 9.5 Payload layouts (little-endian)
- **Observation (34 B):** 15 × int16 mantissa, int8 exponent, 3 pad. Value = m·2^e (host: golden `from_float(o, 16)`).
- **Action (12 B):** 6 × int16 Q14, clamped to ±2^14.
- **Latent (260 B):** 128 × int16 mantissa, int8 exponent, 3 pad.
- **TRAIN batch (18,428 B):** obs mantissas int16 [8][49][15] (11,760 B), obs exponents int8 [8][49] (392 B),
  actions int16 Q14 [8][49][6] (4,704 B), rewards int32 Q16 [8][49] (1,568 B), 4 pad.
- **IMAGINE:** arg0[3:0] = n, bit 4 RET_LATENTS, bit 5 START_FROM_X; arg1 = H. Payload: n latents (omitted if
  START_FROM_X), then actions [n][H][6] Q14, written into stage slot 1 (≤ 8,224 B; not while a pending batch sits
  in slot 1). Output: [n][H] × (int32 r̂, int32 V) Q16, then [n][H] latents if RET_LATENTS.
- **ENCODE:** arg0 bit 0 slot, bit 1 RET_HEADS, bits 2–3 start (0: x = 0; 1: live x); arg1 = T. Output: [8][T]
  latents, then [8][T] × (int32 r̂, int32 V) if RET_HEADS. Hosts discard the first ~16 steps when starting from 0.

### 9.6 LOAD / READ targets
| Id | Target | Format |
|---:|---|---|
| 0x00–0x13 | world model + reward head tensors (20, Appendix A order) | int8 exponent + int16 mantissas, row-major |
| 0x14–0x17 | V head tensors (4) | same |
| 0x18–0x1B | V target tensors (4) | same |
| 0x20 | observation normalizer μ, 1/σ | two QTensors of 15 |
| 0x21 | latent normalizer μ_z, σ_z | 2 × 128 int32 Q12 |
| 0x22 | latent state x | latent layout |
| 0x23 | plan mean | [8][6] int16 Q14 |
| 0x30–0x4B | AdamW state per tensor | m (int8 + exponent), log8 codes + T |
| 0x50 | optimizer scalars | β1^t, β2^t (uint32), update counter |
| 0x51 | RNG state | 4 × (base, counter) uint32 + ARX keys |
| 0x60 | microcode image + tables | 64-bit words, low word first |
| 0x7F | full state (all of the above in id order, ≈1.2 MB) | checkpoint |

### 9.7 CONFIG and boot
**CONFIG registers** (reset values = the frozen spec; encodings = the golden model's constants, Appendix B):
γ powers (Q16), r_max (Q16), lr, wd, clip C (WM, V), β1, β2, τ_target, latent-normalizer blend, planner temperature,
std_init, std_min, H, iterations, E_train / E_eval.

**Boot:** after `rst_n` all SRAM is undefined.
1. `LOAD 0x60` (microcode + tables). Until then, everything except LOAD/READ returns NOT_READY.
2. `INIT`.
3. `LOAD` initial weights (generated by the host as the golden model does), CONFIG if not default.
4. After the seed episodes: `LOAD 0x20` (observation normalizer).

---

## 10. Performance budget

| Command | Cycles (200 MHz) | Time | Budget / requirement |
|---|---:|---:|---|
| OBSERVE | ≈10K | ≈50 µs | ⎫ |
| PLAN, N = 64 (training) | ≈1.6M | ≈8 ms | ⎬ ≤ 50 ms per control step (20 Hz), with the host's own time |
| PLAN, N = 128 (evaluation) | ≈3.3M | ≈17 ms | ⎪ |
| COMMIT | ≈7K | ≈35 µs | ⎭ |
| TRAIN (G = 1) | ≈3.0M | ≈15 ms | 125 per pause; target pause ≤ 2–3 s |
| IMAGINE, 8 lanes | ≈8K per step | ≈40 µs per step | |
| ENCODE, 8 × 49 | ≈0.74M | ≈3.7 ms | |
| LOAD_BATCH | link-bound | ≈0.1–0.5 ms | must finish within one TRAIN (≈15 ms) |

The estimates assume the matrix engine is the bottleneck and elementwise work adds 25–30%. They are to be
confirmed by the microcode schedule (cycle-accurate RTL simulation). Planning uses ≈16–34% of each control step.

---

## 11. Physical design targets: area, timing, power, DFT

### 11.1 Area
| Part | Estimate |
|---|---|
| SRAM ≈1.40 MB at ≈0.12 MB/mm² | ≈11.7 mm² |
| Logic: MAC array, requant, elementwise, RNG, optimizer, planner, SFU, control | ≈1–2 mm² |
| **Macro** | **≈13–14 mm²** |

⚑ Replace with compiler and synthesis numbers. If area must shrink, the first lever is G = 2 or 4 (§7.3,
−170 to −250 KB, no RTL change).

### 11.2 Timing (200 MHz, 65 nm)
Expected critical paths and suggested pipelining:
| Path | Suggestion |
|---|---|
| SRAM read → skew crossbar → MAC operand | register after the SRAM output and after the crossbar |
| 16 × 16 multiply + 40-bit accumulate | 1–2 stages |
| 64-bit aligner / barrel shifters (requant, elementwise, mode-G pre-shift) | 2 stages |
| Vector max → leading-one detect → shift | split across the two requant passes |
| ARX RNG | 1 round per stage (6 stages) |
| hash32 | 2 multiplier stages |
| Top-E insertion (32 entries) | parallel compare + shift, 1 insertion per cycle is far more than needed |
| SFU | serial, multi-cycle |

### 11.3 Power (estimate)
Based on published 45 nm energy figures scaled to 65 nm (≈1.5–2×), typical corner, 1.0–1.2 V:

| Per busy cycle | Energy |
|---|---|
| 128 MACs × ≈2 pJ | ≈250 pJ |
| Weight reads (16 × 16 bit) | ≈75 pJ |
| Activation, scratch, requant traffic | ≈50 pJ |
| Gradient-buffer read + write (training only) | ≈150 pJ |
| Clock tree, control, registers (+30–50%) | ≈120–250 pJ |
| **Total** | **≈500–750 pJ** → ≈100 mW planning, ≈150 mW training |

| Scenario | Power |
|---|---|
| Leakage (1.4 MB SRAM + logic, general-purpose 65 nm) | ≈20–60 mW, always |
| Acting (PLAN busy 16% of each step) | ≈20 mW dynamic + leakage |
| Training pause | ≈150 mW + leakage |
| **Episode average** | **≈50–100 mW (≈1 J per episode)** |
| Energy per PLAN (N = 64) / per TRAIN update | ≈1 mJ / ≈2–3 mJ |

Leakage is about half the total because the chip idles most of each control step and the SRAM cannot be powered
down. ⚑ A low-leakage 65 nm library / SRAM option is the most effective power lever; clock gating of idle units
is expected.

For comparison, a desktop GPU (RTX 3090 class, 100–350 W) running the same workload would likely be faster per
call (≈1–3 ms per PLAN, estimated) but use ≈100–1000× more energy per operation.

### 11.4 DFT
- Full scan on all logic (`scan_en`, k chains, ⚑ k chosen by the DFT flow).
- Memory BIST through the SRAM compiler's wrapper for every macro.
- Functional debug: every command's result is observable through FIFO_OUT, and the full chip state through
  `READ 0x7F`, so any internal state can be compared with the golden snapshots.

---

## 12. Verification plan and acceptance criteria

### 12.1 Reference material
| Item | Location |
|---|---|
| Golden model | `neurons/hw/golden.py` (formats, primitives, RNG, tables, world model, planner, IMAGINE/ENCODE), `neurons/hw/golden_train.py` (TRAIN) |
| Golden documentation | [wm_chip_golden_v2.md](wm_chip_golden_v2.md) |
| Test vectors (RTL target) | `outputs/wm_chip_v2/vectors_arx_gb16/` (≈315 MB) |
| Vector generator | `scripts/hw_golden_vectors.py --arx --gblock 16 --tag <t>` |

### 12.2 Test-vector contents
A real command sequence from a trained checkpoint:

| File prefix | Command |
|---|---|
| 00–08 | OBSERVE / PLAN (training) / COMMIT, three times |
| 09 | PLAN (evaluation) |
| 10 | TRAIN with fresh AdamW state |
| 11 | TRAIN in steady state |
| 12, 13 | OBSERVE, PLAN (evaluation) |
| 14 | IMAGINE (n = 8, H = 16, payload latents, RET_LATENTS) |
| 15 | ENCODE (8 × 49, x = 0, RET_HEADS) |

Per command:
- `NN_<cmd>.jsonl`: one record per rounding point, linear-layer accumulator, table lookup, isqrt and RNG call, with
  scope (inside TRAIN: phase and time step, e.g. `fwd[t=..]`, `bwd[t=..]`, `V`, `opt`, `vtarget`, `zstat`), bit
  width, stochastic flag, RNG stream/counter/count;
- `NN_<cmd>.npz`: the arrays (int64);
- `NN_<cmd>_state_pre.npz` / `_state_post.npz`: full chip state before and after (weights, AdamW state, gradient
  buffers, registers, β^t, RNG counters, planner state);
- `_io.npz` (IMAGINE, ENCODE): command inputs and outputs;
- `config.json`: formats, RNG bases and ARX keys, tables, command inputs.

### 12.3 Test levels
1. **Primitive unit tests** against the golden functions: requant (nearest, stochastic), align/add, concat,
   tanh/sigmoid with slope, exp, log8 encode/decode, hash32, ARX, Irwin–Hall, isqrt, divide.
2. **Block tests:** matrix engine modes F/B/G against golden layer calls (including padding and the skewed layout);
   requant unit; GRU forward/backward; optimizer 4-sweep pipeline against `_apply`; planner refit and pick; RNG
   indexing in tile order.
3. **Command tests:** load `state_pre`, run the command, compare every output and `state_post` bit for bit. Use the
   `.jsonl` records to locate the first mismatch.
4. **System tests:** a full episode (250 × OBSERVE/PLAN/COMMIT) plus a training pause, against the golden model.
   Then co-simulation (Verilator) with the RTL as the controller in the golden RL loop for a few episodes.
5. **Interface tests:** AXI4-Lite protocol compliance, FIFO back-pressure, busy rule, every error code, ABORT,
   LOAD_BATCH concurrent with TRAIN, boot sequence, READ 0x7F round trip.

### 12.4 Acceptance criteria
| # | Criterion |
|---|---|
| A1 | All 16 vector commands bit-exact: outputs and full post-state |
| A2 | 250-step episode + 125 TRAIN updates bit-exact against the golden model |
| A3 | Cycle counts within budget: PLAN N=128 ≤ 20 ms, PLAN N=64 ≤ 10 ms, TRAIN ≤ 20 ms, OBSERVE + COMMIT ≤ 0.2 ms ⚑ |
| A4 | No accumulator saturation flag in the vector runs |
| A5 | Timing closure at 200 MHz, worst-case corner ⚑ |
| A6 | Interface tests pass, including error and abort paths |
| A7 | Area and power reported against §11 |

---

## 13. Suggested implementation plan

| Phase | Content | Exit |
|---|---|---|
| 1 | Arithmetic primitives: requant, align/add, shifters, tables, RNG (hash32, ARX), isqrt/divide | unit tests vs golden |
| 2 | Matrix engine (F/B/G), skewed weight SRAM model, accumulator scratch, requant unit | layer tests vs golden |
| 3 | Elementwise unit, GRU forward/backward, descriptor-based address generators | evolve/assimilate tests |
| 4 | Microcode sequencer, ISA encoding, assembler (Python), OBSERVE/COMMIT programs | vectors 00, 02 |
| 5 | Planner unit + PLAN program | vectors 01, 09 |
| 6 | Optimizer, SFU, TRAIN program | vectors 10, 11 |
| 7 | IMAGINE, ENCODE, data commands; AXI slave and command FSM | vectors 14, 15; interface tests |
| 8 | System and co-simulation tests; performance tuning of the microcode schedule | A1–A4, A6 |
| 9 | Synthesis, SRAM integration, floorplan, APR, DFT | A5, A7 |

A Python **microcode assembler** with a cycle-approximate model is recommended early (phase 4): it lets programs be
written and checked against the golden model before the full RTL exists.

---

## 14. Open items, risks and decision log

### 14.1 Open items
| Item | Owner | Effect if it changes |
|---|---|---|
| From-scratch golden training with ARX + 16-element gradient blocks, no layer norm | software | could reopen flags (expected: no change) |
| Confirmation run without layer norm (`gap13_noln`) | software | the decision stands unless it fails |
| Interleaved learning during acting | software | microcode schedule only |
| Gradient scheme G (1 baseline; 2 or 4 to save area) | hardware ⚑ | gradient-buffer size only |
| SRAM compiler and standard-cell data | hardware | area, timing, power numbers |
| Microcode bit encoding, internal address map | hardware ⚑ | none outside the RTL |
| Generality: one task (walker), one seed so far | software | CONFIG values, not silicon |

### 14.2 Risks
| Risk | Mitigation |
|---|---|
| Bit-exactness errors in rounding/draw order | record-level vectors locate the first mismatch; primitive-first plan |
| SRAM timing at 200 MHz with the skew crossbar | pipeline after SRAM and crossbar; macros ≤32 KB |
| Microcode schedule slower than estimated | budgets have 2–3× margin within the 50 ms step; TRAIN only lengthens the pause |
| Area over budget | G = 2/4 without RTL change |
| Leakage-dominated power | low-leakage library, clock gating |

### 14.3 Decision log (user decisions)
| Date | Decision |
|---|---|
| 12-10 | Learning on chip; world model only in scope; flat GRU; ReLU; RL-ready (planner + V head) |
| 12-10 | 65 nm ASIC macro; no test chip; clock from the SoC |
| 12-10 | Replay buffer on the host; planner on chip; learning between episodes |
| 12-10 | AdamW kept (INT8 m, log8 √v, INT16 weights) |
| 12-10 | No soft layer norm |
| 12-10 | Host calls whole programs, not individual operations |
| 12-10 | AXI4-Lite interface; host loads microcode and initial weights; TRAIN returns 3 losses |
| 12-10 | IMAGINE and ENCODE for an external actor-critic; V returned in per-step reward units |
| 12-10 | ARX RNG for streams 3–4; one exponent per 16-element gradient block (golden-verified) |

---

## Appendix A. Tensor table

Order = LOAD/READ target order (0x00…). Shapes are [rows, columns] = [out, in]; padding to 16 columns applies in
SRAM only.

| Id | Tensor | Shape | Params | Padded columns | Notes |
|---:|---|---|---:|---:|---|
| 0x00 / 0x01 | act.w / act.b | 128 × 6 / 128 | 896 | 16 | action scaling folded in |
| 0x02 / 0x03 | gi.w / gi.b (W_ih, b_ih) | 384 × 128 / 384 | 49,536 | | gate order r, z, n; 16-bit in/out |
| 0x04 / 0x05 | gh.w / gh.b (W_hh, b_hh) | 384 × 128 / 384 | 49,536 | | 16-bit in/out |
| 0x06 / 0x07 | dec0.w / .b | 128 × 128 / 128 | 16,512 | | |
| 0x08 / 0x09 | dec1.w / .b | 15 × 128 / 15 | 1,935 | | rows padded to 16 |
| 0x0A / 0x0B | upd0.w / .b | 128 × 159 / 128 | 20,480 | 160 | input [x, õ, e, 1] |
| 0x0C / 0x0D | upd1.w / .b | 128 × 128 / 128 | 16,512 | | |
| 0x0E / 0x0F | upd2.w / .b | 128 × 128 / 128 | 16,512 | | |
| 0x10 / 0x11 | rew0.w / .b | 64 × 128 / 64 | 8,256 | | |
| 0x12 / 0x13 | rew1.w / .b | 1 × 64 / 1 | 65 | | |
| 0x14 / 0x15 | v0.w / .b | 128 × 128 / 128 | 16,512 | | |
| 0x16 / 0x17 | v1.w / .b | 1 × 128 / 1 | 129 | | zero-initialized |
| 0x18–0x1B | V target (copy of v0, v1) | as above | 16,641 | | |
| | **World model** | | **171,919** | | act, gi, gh, dec, upd |
| | **Reward head** | | **8,321** | | |
| | **V head** | | **16,641** | | |
| | **Trained total** | | **196,881** | | |

## Appendix B. Constants (golden encodings)

| Constant | Value |
|---|---|
| γ | 0.99; γ^h as round(γ^h·2^16); horizon factor round(γ^H/(1−γ)·2^8) |
| β1, β2 | round(0.9·2^16), round(0.999·2^24); β^t registers round(β·2^32) |
| lr | 3e-4 (16-bit constant) |
| wd | 1e-4, world model only (lr·wd as 16-bit) |
| Clip C | 1 (world model + reward head), 10 (V) |
| τ (V target) | 328 / 2^16 |
| Latent normalizer blend | 3277 / 2^16 every 20 updates; σ = isqrt(var) + 4 (Q12) |
| Planner | τ = 0.5 (shift 11 in z), std_init 2^14, std_min round(0.05·2^14), E = 16 / 32 |
| Loss weights | w_t = 2.5 on [b0−1, b0+23); c_t = 2w_t / (15·Σw·8); reward 2/(8·48); V 2/216 |
| Bias alignment | e_r = max(e_acc, e_b − 23) |

## Appendix C. Glossary

| Term | Meaning |
|---|---|
| Belief / latent x | the 128-number state the world model keeps about the robot |
| Assimilate | correct x using a sensor reading (OBSERVE) |
| Evolve | advance x one step using an action (COMMIT, planning) |
| MPPI | planning by sampling many action sequences, scoring them in imagination and averaging the best |
| Elites | the best-scoring candidates of an MPPI iteration |
| V head | network estimating long-term reward from x |
| BPTT | backpropagation through time over the 48 steps of a window |
| Blind span | 24 steps of a training window with sensors hidden |
| Block floating point | integers sharing one power-of-two exponent per vector or tensor |
| Stochastic rounding | rounding up or down at random in proportion to the remainder |
| Golden model | the bit-exact software reference |
| Microcode | the stored programs the sequencer runs, one per command |
| Descriptor | a table entry describing where a tensor/vector lives and its shape |
