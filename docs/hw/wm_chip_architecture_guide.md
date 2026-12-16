# WM-chip v2: hardware architecture guide

*A readable explanation of the chip's hardware, written before RTL (2026-12-10).*

This guide explains **what** each part of the chip does and **why** it is built that way. The precise definitions
live in the specs it links to: if this guide and a spec disagree, the spec wins, and the golden model code wins over
both.

| For | Read |
|---|---|
| the algorithm the chip runs | [wm_chip_algorithm_v2.md](wm_chip_algorithm_v2.md) |
| bit-exact arithmetic (the RTL reference) | [wm_chip_golden_v2.md](wm_chip_golden_v2.md), `neurons/hw/golden.py`, `golden_train.py` |
| block-level architecture numbers | [wm_chip_arch_v2.md](wm_chip_arch_v2.md) |
| registers, commands, byte layouts | [wm_chip_io_v2.md](wm_chip_io_v2.md) |
| index and decision log | [README.md](README.md) |

---

## 1. The chip in one page

The chip is the "brain" of a learning robot controller, built as an **ASIC macro** that a larger system-on-chip (SoC)
contains. It runs a learned **world model**: a small recurrent neural network that keeps a belief about the
robot's state, predicts what happens next, and imagines the outcome of possible actions.

It does three jobs:

1. **Filter.** Every control step (20 Hz), it takes the robot's sensor readings and corrects its belief.
2. **Plan.** It imagines many possible futures (MPPI) and picks the action that looks best.
3. **Learn.** Between episodes it trains itself on past experience, which the SoC sends back, so the model
   improves with use. All learning happens on chip: backpropagation, the optimizer, everything.

| Property | Value |
|---|---|
| Process / clock | 65 nm, 200 MHz (clock supplied by the SoC) |
| Interface | AXI4-Lite slave (32-bit) + 1 interrupt line |
| Compute | 128 INT16 multiply-accumulators (25.6 GMAC/s) plus vector and scalar units |
| On-chip memory | ≈1.4 MB SRAM |
| Model | flat GRU world model, 128-dim latent; 197K trained parameters |
| Planning time | ≈8 ms (64 samples) / ≈17 ms (128 samples) per control step |
| Learning time | ≈15 ms per update; 125 updates ≈1.8 s per episode |
| Power (rough estimate) | well under 1 W |

**What the chip is not:** it doesn't run the environment, store the replay buffer, or convert floating point.
Those stay on the SoC's CPU (the **host**), which keeps the chip small.

---

## 2. System context

![System context: host CPU and memory on the SoC, the WM macro, and the robot](img/system_context.svg)

**How the work is split between host and chip:**

| Host (SoC CPU) | Chip (WM macro) |
|---|---|
| reads sensors, drives actuators | turns sensor readings into a belief (OBSERVE) |
| converts floats to the chip's integer formats | plans actions (PLAN), advances the belief (COMMIT) |
| stores every transition (replay buffer) | trains on batches the host sends (TRAIN) |
| samples training windows, picks the blind-span start | holds all weights and optimizer state |
| computes the observation normalizer once | keeps its own latent normalizer up to date |
| loads microcode and initial weights at boot | serves the latent and imagined rollouts to an external actor-critic (READ_LATENT, IMAGINE, ENCODE) |

**Why the replay buffer lives on the host:** software tests showed that a 4K-transition buffer (the most that fit in
the SRAM budget) makes learning fail. Every passing run used an unlimited buffer. Host memory is effectively free,
and the traffic is small (≈18 KB per training update).

---

## 3. How a session runs

```
boot:     LOAD microcode → INIT → LOAD initial weights (+ config)
seed:     5 random episodes driven by the host → LOAD observation normalizer
episode:  250 × [ OBSERVE → PLAN → host drives motors → COMMIT ]          (12.5 s)
pause:    LOAD_BATCH(0); 125 × [ TRAIN(k) while LOAD_BATCH(1−k) ]          (≈1.8 s)
repeat episode + pause …
```

The world model is **frozen while acting** and changes only in the pause (user decision 12-10). Planning and
learning therefore never compete for the hardware. Interleaving learning into acting is being tested in software;
the hardware supports it with a microcode change only (§10).

### 3.1 The world model the chip runs

The model keeps one 128-number belief **x** about the robot. Each control step does two things to it:
1. **Assimilate:** the decoder predicts what the sensors should read from x. The update MLP turns the
   difference into a correction, which is added to x.
2. **Evolve:** the action goes through a small layer into a GRU, which predicts the belief one step ahead.

Two small heads read the belief: the **reward head** predicts this step's reward, and the **V head** estimates long-term
reward, which the planner uses beyond its 8-step horizon. All layers are plain matrix products with ReLU, plus the
GRU's sigmoid and tanh gates. There is no normalization layer.

![World model: assimilate, evolve and heads for one time step](img/world_model.svg)

The same two operations, chained differently, cover every use of the model. Acting alternates them. Training windows
hide the sensors for 24 steps (the blind span), so the model learns to predict without them. Planning runs evolve
only, on imagined actions, and adds V at the end.

![The world model unrolled for acting, training and planning](img/world_model_unrolled.svg)

---

## 4. Top-level block diagram

![Top-level block diagram: control, datapath units and SRAM banks](img/top_level.svg)

There are three layers: **control** (what to do next), **datapath** (the arithmetic) and **memory** (everything![Session flow: boot, seed episodes, then episodes alternating with training pauses](img/session_flow.svg)

The exact command sequence:

 the
model and its learning need). The following sections take them in turn.

---

## 5. Control

### 5.1 AXI4-Lite slave
The SoC sees a small register map (full map: IO spec §2):
- **CMD**: writing it starts a command (opcode plus two arguments);
- **STATUS**: busy, done, error code, which training-batch slots are free;
- **IRQ_EN / IRQ_STAT**: interrupt control;
- **FIFO_IN / FIFO_OUT**: 64-word queues that carry every payload in and every result out;
- **CONFIG**: the algorithm's constants (discount, learning rate, clip limits, planner settings), so another task
  needs no new silicon.

Flow control uses AXI's own handshake: writing to a full input FIFO simply waits, and so does reading an empty output
FIFO. Nothing is ever dropped.

### 5.2 Command FSM
Every command takes the same path:

![Command FSM](img/command_fsm.svg)

States are skipped when there's nothing to do: PLAN has no payload, and OBSERVE has no result. While a command runs,
the only command accepted is `LOAD_BATCH` into a free staging slot, so the next training batch can upload during the
current update.

### 5.3 Microcode sequencer
**Why microcode?** The chip runs a dozen different programs (filtering, planning, backprop through time, AdamW, …),
built from the same few hardware operations. Hard-wiring each one as its own state machine would be large and
inflexible. Instead, each host command starts a **stored program**.

- **Instructions** are 64-bit macro-ops. One instruction can be a whole matrix-vector product:
  hardware address generators walk the matrix, so a single instruction may run for thousands of cycles.
- **Instruction classes:** matrix (`MV`, `MVT`, `OUTER`), rounding (`RQ`), elementwise (`ADD`, `RELU`, `TANH`,
  `GRU_F`, …), planner (`SAMPLE`, `TOPK`, `REFIT`, …), training (`LOSS`, `NORM2`, `OPT`, …), scalar (`ISQRT`,
  `DIV`), RNG, and control (`LOOP`, `CALL`, `IF`, `DMA`, `END`).
- **Programs:** OBSERVE ≈25 words, COMMIT ≈15, PLAN ≈80, TRAIN ≈600–900, IMAGINE and ENCODE ≈40 each.
  The total is about 1–1.5K of the 4K-word store.
- **The store is SRAM,** and the host loads it after reset. Schedules (gradient grouping, interleaved learning)
  can change without new silicon.
- **The host only calls whole programs** (user decision); it never issues individual instructions.

---

## 6. Datapath

### 6.1 Matrix engine: the workhorse
Almost all the work is matrix × vector products with small matrices (128 × 128, 384 × 128, …). The engine is
**128 multiply-accumulators arranged 16 × 8:**

![Matrix engine: 16 weight lanes × 8 batch lanes of INT16 MACs](img/matrix_engine.svg)

- **Why 16 × 8:** each weight read from SRAM is used 8 times, once per lane, so 128 MACs need only 16 weights per
  cycle of SRAM bandwidth. The 8 lanes match the work: 8 planner trajectories at a time, or 8 training windows.
- **Three modes** on the same array:

| Mode | Computes | Used for | Cycles (M×K layer, 8 lanes) |
|---|---|---|---|
| F | y = W·x | forward pass, planning | ⌈M/16⌉ · K |
| B | δx = Wᵀ·δy | backpropagation | same |
| G | ΔW += Σ_lanes δ ⊗ x | weight gradients | M·K / 16 |

- **No transposed weight copy:** the weights sit in 16 SRAM banks with a diagonal skew, so a 16-element row
  slice and a 16-element column slice of any 16×16 tile can both be read in one cycle. Modes F and B share
  one copy.
- **Exactness:** 40-bit accumulators hold every sum exactly (no saturation was seen in any golden run).

### 6.2 Requant unit: block floating point
The chip has no floating-point hardware. It uses **block floating point**: a vector of integers that share one
power-of-two exponent (value = integer × 2^exponent). That is nearly as cheap as plain integers, with float-like range.

To round a result vector to 8 or 16 bits, the unit must know the vector's largest element, which fixes the shared
exponent. So it works in two sweeps:
1. matrix results land in an **accumulator scratch** (15 KB) while their running maximum is tracked;
2. a second sweep shifts, rounds (to nearest, or **stochastically**) and saturates every element.

Throughput is 16 elements per cycle. This one unit does all the rounding on the chip.

### 6.3 Elementwise unit
32 elements per cycle, for everything that isn't a matrix product:
- aligned add/subtract/multiply on block-FP vectors (64-bit internal adders);
- ReLU, and masking by the saved ReLU pattern in backprop;
- GRU gate combination, forward and backward;
- **tanh and sigmoid from a 32-segment piecewise-linear table:** one table, sigmoid derived from tanh.
  The table also outputs the segment's slope, which backprop needs;
- concatenation with re-alignment, and copies.

**Tables (ROM, ≈0.4 KB):** tanh (33 entries), 2^x for softmax (65), and three small AdamW tables (2^(j/8),
2^(−j/16), log₂). Thanks to them, **no element ever needs a real square root, divide, exp or log.**

### 6.4 Random number generator
Randomness is needed in two places:
- **Stochastic rounding** in backprop and the optimizer: about 16 random numbers per cycle. Rounding up or down at
  random, in proportion to the remainder, lets tiny weight updates survive on average instead of always rounding away.
- **Planning:** the noise on candidate actions, and the training-time elite pick. That is about 1 per cycle.

Every random number is a pure function of (stream, counter). The hardware can therefore generate them in any order
and still match the golden model exactly.

| Streams | Generator | Cost |
|---|---|---|
| 3 (backward), 4 (optimizer) | 6-round add-rotate-xor (Speck32-style) | 16 parallel pipelines ≈ 96 small 16-bit adders |
| 1 (planner noise), 2 (elite pick) | hash32 (2 multiplies) | one unit |

Using the multiply-based hash for the high-rate streams would have cost about 32 32-bit multipliers, roughly
the size of the MAC array itself. Switching to the add-rotate-xor generator was tested in software and found
equivalent.

### 6.5 Planner unit
This is the MPPI bookkeeping around the matrix engine's rollouts:
- **sample:** Gaussian-like noise from 4 summed uniforms (Irwin–Hall), giving candidate actions around the current plan.
  Candidates are **regenerated** from their RNG index when needed, never stored;
- **returns:** per-lane accumulation of discounted predicted rewards, plus V at the horizon;
- **top-E:** a sorted insertion list (≤32 entries) fed as each lane finishes. It hides behind the rollouts;
- **refit:** softmax weights over the elites (via the 2^x table), then the new mean and spread of the plan;
- **pick:** the refit mean (evaluation), or one elite drawn by weight (training: exploration).

### 6.6 Optimizer (AdamW)
This unit streams through every weight, 16 per cycle, applying AdamW:
- per weight it reads the gradient, the momentum m (INT8), the √v code (8-bit log) and the weight (INT16),
  and writes the new m, code and weight;
- dividing by √v becomes a **shift plus a 16-entry table lookup**, because √v is stored as a logarithm.
  That's why the 8-bit log format works and an 8-bit linear one fails (it rounds small values to zero, and then
  m/√v blows up);
- each tensor has one exponent that depends on its new largest element, so the unit makes **4 quick sweeps per tensor**
  (≈0.25 ms per update in total).

**Why AdamW and not plain SGD:** in software, SGD with momentum trailed AdamW by about 25%. AdamW's per-weight step
scaling matters for this model.

### 6.7 Scalar SFU
A small serial unit (one result bit per cycle) for the rare exact operations:
- the gradient-clip factor and AdamW's step size (once per update);
- a few square roots and divides per planner iteration;
- the latent-normalizer statistics, every 20 updates.

---

## 7. Memory

The chip is **memory-dominated:** about 12 mm² of SRAM against 1–2 mm² of logic (estimates until we have the 65 nm SRAM
compiler's data).

| Bank | Holds | Size | Why it's needed |
|---|---|---:|---|
| Weights | all 196,881 trained parameters, INT16 | 385 KB | the model itself |
| Momentum | AdamW m, INT8 per weight | 192 KB | AdamW |
| √v code | AdamW second moment, 8-bit log per weight | 192 KB | AdamW |
| Gradient buffer | 16-bit per weight, one exponent per 16 weights | 387 KB | AdamW needs each weight's *whole* gradient before updating |
| Checkpoints | the latent at every step of the 8 training windows | 96 KB | backprop recomputes each step from these instead of storing every activation |
| Activations | one step's backward operands, deltas, accumulator scratch | 63 KB | working space |
| Train stage | two training batches (one loads while the other trains) | 36 KB | host → chip data |
| Misc | V target copy (33 KB), microcode (32 KB), planner state, registers | 71 KB | |
| **Total** | | **≈1.4 MB** | |

![SRAM budget by bank](img/memory_bar.svg)

**Two design choices worth knowing:**
- **Checkpoint and recompute.** Storing every intermediate value of 8 windows × 48 steps would take about 1 MB.
  Instead the chip stores only the 128-number latent per step (96 KB) and recomputes the rest during backprop.
  The cost is about one extra forward pass; forward rounding is deterministic, so results are identical.
- **Full gradient buffer.** A full buffer (387 KB) lets backprop run in a single pass. Splitting the weights into
  2 or 4 groups would save 180–260 KB, but needs 2–4× the backprop passes (training pause 4.9–8.4 s instead of 1.8 s).
  This draft keeps the full buffer; the group count is a microcode parameter, so it can change without RTL changes.

**Banking:**
- The SRAM is built from many 8–32 KB macros, not one big array. That gives the parallel ports the datapath needs,
  and is easier to floorplan.
- Weight-side banks are 16 wide (16 weights per cycle); activation banks are 8 wide (one per lane).
- The gradient buffer is read and written every cycle during weight-gradient accumulation, so it alternates between
  two bank sets (ping-pong) instead of using dual-port cells.

---

## 8. Number formats

All arithmetic is integer. The formats were chosen and tested in software one by one, and the complete combination
passed end to end (eval 190 vs 183 for the float reference).

| Quantity | Format | Note |
|---|---|---|
| Weights, V target | INT16, one exponent per tensor | |
| AdamW m | INT8, one exponent per tensor | stochastic rounding |
| AdamW √v | 8-bit log₂ code, 16 octaves | division becomes a shift |
| GRU state, gates | 16-bit block FP | 8-bit state learned 25–30% slower |
| MLP activations | 8-bit block FP | |
| Backprop deltas | 16-bit block FP, stochastic | |
| Gradient buffer | 16-bit, one exponent per 16 elements | |
| Observations in | 16-bit + one exponent | host converts |
| Actions | Q14 (value × 2^14) | |
| Rewards, returns, V outputs | Q16 | |
| Accumulators | 40-bit | |

---

## 9. What happens inside each command

| Command | What the hardware does | Time |
|---|---|---:|
| `OBSERVE(o)` | normalize o → decoder predicts o → error → update MLP → belief x += correction (1 lane) | ≈50 µs |
| `PLAN(mode, N)` | 3 iterations × N candidates × 8 imagined steps (action layer + GRU + reward head, V at the end), 8 candidates at a time on the matrix engine; planner unit keeps elites and refits | ≈8 ms (N=64) / ≈17 ms (N=128) |
| `COMMIT(a)` | GRU advances x with the executed action | ≈35 µs |
| `LOAD_BATCH(slot)` | host writes 8 windows × 49 steps into a stage slot (allowed while busy) | link-bound |
| `TRAIN(slot, b0)` | forward 48 steps (checkpoint x each step) → backward 48 steps (recompute, Wᵀδ, weight gradients) → V head training → clip → AdamW → V target → normalizer | ≈15 ms |
| `IMAGINE(n, H)` | ≤8 rollouts with host-given actions; returns reward and V per step (+ latents) | ≈0.65 ms for 16 steps |
| `ENCODE(slot, T)` | filters a loaded batch with the current model; returns latents (+ reward, V) | ≈3.7 ms for 8 × 49 |
| `READ_LATENT` | returns x | tiny |
| `LOAD` / `READ` | weights, optimizer state, normalizers, config, microcode, full checkpoint | link-bound |
| `SNAPSHOT` / `RESTORE` | save or restore x and the plan in one of 4 slots | tiny |
| `INIT` | zero x and the plan, seed the RNG | tiny |

**Where the time goes in a TRAIN update** (≈2.8M cycles): forward pass, recompute, Wᵀδ and weight gradients each take
about a quarter of the matrix work. Elementwise work adds about 30%. V training and the optimizer are small (≈6%).

### 9.1 Command diagrams

How the host strings commands together:

![Command sequence: one control step, then the training pause](img/cmd_sequence.svg)

Inside each main command. Colors: amber is data to or from the host, purple is compute, teal is chip state.

![OBSERVE](img/cmd_observe.svg)

![COMMIT](img/cmd_commit.svg)

![PLAN](img/cmd_plan.svg)

![TRAIN](img/cmd_train.svg)

![IMAGINE](img/cmd_imagine.svg)

![ENCODE](img/cmd_encode.svg)

The remaining commands (LOAD_BATCH, READ_LATENT, LOAD / READ, SNAPSHOT / RESTORE, INIT) only move data or reset
state; the table above covers them.

---

## 10. Flexibility built in

| If we later want… | Change needed |
|---|---|
| less SRAM (2 or 4 gradient groups) | microcode + a smaller gradient-buffer instance |
| learning interleaved with acting | microcode schedule only (one update fits in a step's spare time) |
| a different task (other reward scale, ≤15 sensors, other discount) | CONFIG registers |
| an external actor-critic instead of the on-chip planner | already supported: READ_LATENT, IMAGINE, ENCODE |
| a microcode bug fix after tape-out | reload the program store |

What is fixed in silicon: the model dimensions (d = 128, h = 128), the number formats, and the matrix engine's shape.

---

## 11. Verification strategy

- **Golden model:** `neurons/hw/golden.py` and `golden_train.py` define every operation on integers. The RTL must match
  them **bit for bit**: same rounding, alignment, table contents, accumulator widths and random draw order.
- **Test vectors:** `outputs/wm_chip_v2/vectors_arx_gb16/` holds a real command sequence (OBSERVE, PLAN, COMMIT,
  TRAIN, IMAGINE, ENCODE) from a trained checkpoint. Every rounding point, accumulator value, table lookup and random
  draw is recorded, labelled by phase and time step, with the full chip state before and after each command.
- **Plan:** unit tests per primitive → block tests (matrix modes, optimizer, planner) → whole commands →
  co-simulation, with the RTL as the controller in the learning loop.

---

## 12. Status and open items

- Algorithm: **frozen** (12-10). Architecture and IO: **draft**, with all user decisions recorded.
- Pending software confirmations:
  - no layer norm (`gap13_noln`);
  - the golden from-scratch run with the cheap RNG and block exponents;
  - the interleaved-learning test.
- Pending design inputs: the 65 nm SRAM compiler and standard-cell data (area, timing, power are estimates).
- RTL: **not started.**

---

## Glossary

| Term | Meaning |
|---|---|
| Latent / belief x | the 128-number internal state the world model keeps about the robot |
| Assimilate / OBSERVE | correct x using a real sensor reading |
| Evolve / COMMIT | advance x one step using an action |
| MPPI | planning by sampling many action sequences, scoring them in imagination, and averaging the best |
| Elites | the best-scoring candidate plans in an MPPI iteration |
| V head | small network estimating long-term reward from x |
| BPTT | backpropagation through time: gradients flowing back through all 48 steps of a window |
| Blind span | 24 steps of each training window where observations are hidden, so the model learns to predict without sensors (as in planning) |
| Block floating point | integers sharing one power-of-two exponent per vector or tensor |
| Stochastic rounding | rounding up or down at random, in proportion to the remainder, so it is unbiased on average |
| Golden model | the bit-exact software reference the RTL is checked against |
| Microcode | the stored programs the sequencer runs; one per host command |
