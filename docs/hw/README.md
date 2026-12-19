# WM-chip v2: hardware overview

> **Superseded for new work (2026-12-17):** the v3 chip (world-model inference + training only, shared dual-port
> SRAM, no planner) is specified in [wm_chip_v3_spec.md](wm_chip_v3_spec.md). This page describes v2.

Start here. This page organizes the whole hardware design and points to the detailed documents.
State as of 2026-12-10: the algorithm is frozen, and the architecture and IO are drafted. RTL has not started.

## 1. What the chip is

An **ASIC macro** (65 nm, 200 MHz) that runs a learned world model for a reinforcement-learning agent and trains it
on chip. An SoC instantiates it and drives it over **AXI4-Lite**. There is no test chip.

At each 20 Hz control step it **observes** sensors, **plans** with MPPI over imagined futures, and returns an
**action**. Between episodes it **trains** on batches the host sends from the host-side replay buffer.

| Item | Value |
|---|---|
| Process / clock | 65 nm / 200 MHz, from the SoC |
| Interface | AXI4-Lite slave (32-bit), 1 interrupt |
| Compute | 128 INT16 MACs (25.6 GMAC/s) + vector and scalar units |
| On-chip SRAM | ≈1.4 MB (full gradient buffer) |
| Model | flat GRU, d=128; 197K trained params + 17K V target |
| Planning | ≈8 ms (64 samples) / ≈17 ms (128 samples) per step |
| Training | ≈15 ms per update; 125 updates ≈1.8 s per episode |

## 2. Layers of the design

```
  Host software (SoC CPU)        replay buffer, episode control, float↔integer conversion
        │  AXI4-Lite: registers + FIFOs, commands (§4)
  Control                        AXI slave → command FSM → microcode sequencer (programs)
        │  one microcode program per command
  Datapath                       matrix engine → requant → elementwise; RNG, planner, optimizer, SFU
        │
  Memory                         SRAM banks: weights, AdamW state, gradients, activations, staging
```

### 2.1 Host side (not on the chip)
- Keeps the **replay buffer** and samples the 8 × 49-step training windows. It also draws the blind-span start b0.
- Converts observations to the chip's integer formats. Computes the observation normalizer from the seed episodes.
- **Boot:** after reset it loads the microcode, runs INIT, then loads the initial weights and config.

### 2.2 Control
| Block | Role |
|---|---|
| AXI4-Lite slave | register map: ID, CTRL, STATUS, CMD, IRQ, CONFIG, plus 64-word input/output FIFOs (handshake stalls, no data loss) |
| Command FSM | Idle → Decode → Receive → Execute → Send result → Done (IRQ) → Idle; Error path; busy rule |
| Microcode sequencer | 4K × 64-bit program store (SRAM, loaded by the host). VLIW words with loop counters, calls and branches drive every unit. The host calls whole programs, never single ops. |

### 2.3 Datapath
| Block | What it does | Size / rate |
|---|---|---|
| **Matrix engine** | three modes: W·x (forward), Wᵀ·δ (backprop), Σ δ⊗x (weight gradients) | 16 weight × 8 batch lanes = 128 INT16 MACs, 40-bit accumulators |
| **Requant unit** | block floating point: finds each vector's max, then shifts and rounds (nearest or stochastic) to 8/16 bits | 16 elements/cycle, 15 KB accumulator scratch |
| **Elementwise unit** | add/sub/mul, ReLU, GRU gating, tanh/sigmoid by 32-segment table (with slope for backprop), concat | 32 elements/cycle, 64-bit aligners |
| **RNG** | stochastic-rounding noise (ARX, 16 draws/cycle) and planner noise (hash32) | 4 counter-based streams |
| **Planner unit** | Irwin–Hall noise → actions, return sums, top-E list, softmax weights, mean/std refit, elite pick | runs alongside the matrix engine |
| **Optimizer** | AdamW streaming: INT8 m, log8 √v, INT16 W; 4 sweeps per tensor | 16 weights/cycle |
| **Scalar SFU** | exact integer sqrt and divide (clip factor, α_t, planner, normalizer) | serial, ~40–100 cycles each |
| **Tables (ROM)** | tanh 33, exp 65, 2^(j/8) 8, 2^(−j/16) 16, log2 64 entries | ≈0.4 KB |

### 2.4 Memory (≈1.4 MB)
| Bank | Contents | Size |
|---|---|---:|
| Weights | 196,881 trained params, INT16 + exponent per tensor | 385 KB |
| Momentum | AdamW m, INT8 | 192 KB |
| √v code | AdamW second moment, log8 | 192 KB |
| Gradient buffer | 16-bit, one exponent per 16-element block (full buffer, G=1) | 387 KB |
| Checkpoints | latent x for 8 windows × 48 steps (BPTT recompute; also V's inputs) | 96 KB |
| Activations | one step's backward operands, deltas, accumulator scratch | 63 KB |
| Train stage | two training batches (one loading while the other trains) | 36 KB |
| Misc | V target 33 KB, microcode 32 KB, planner state, registers | 71 KB |

Built from many 8–32 KB macros, banked 16-wide for the weight-side units and 8-wide for the batch lanes.
At an assumed 0.12 MB/mm², that is ≈12 mm² of SRAM against ≈1–2 mm² of logic. Real figures need the PDK's SRAM compiler.

## 3. What happens inside each command

| Command | Datapath work | Time |
|---|---|---:|
| `OBSERVE(o)` | normalize → decoder → error → update MLP → x += Δ (1 lane) | ≈50 µs |
| `PLAN(mode, N)` | 3 iterations × N samples × 8 imagined steps (GRU + reward head, V at the end), 8 samples at a time; elite refit | ≈8 / 17 ms |
| `COMMIT(a)` | GRU evolve x with the executed action | ≈35 µs |
| `LOAD_BATCH(slot)` | host → stage buffer, allowed while TRAIN runs | link-bound |
| `TRAIN(slot, b0)` | forward 48 steps with checkpoints → backward 48 steps (recompute, Wᵀδ, weight gradients) → V training → clip → AdamW → V target → normalizer | ≈15 ms |
| `IMAGINE(n, H)` | roll ≤8 host-given action sequences from given latents; return reward, V (and latents) per step | ≈0.65 ms for 16 steps |
| `ENCODE(slot, T)` | filter a loaded batch with the current model; return its latents (and reward, V) | ≈3.7 ms for 8 × 49 |
| `READ_LATENT`, `LOAD`/`READ`, `SNAPSHOT`/`RESTORE`, `INIT` | data movement | small |

A control step is OBSERVE → PLAN → (host applies the action) → COMMIT, about 60 B over AXI.

## 4. Number formats (from the golden model)

| Quantity | Format |
|---|---|
| Weights, V target | INT16, one exponent per tensor |
| AdamW m / √v | INT8 / 8-bit log code |
| Gradients | 16-bit, one exponent per 16-element block |
| GRU state and gates, deltas | 16-bit block FP (one exponent per vector) |
| MLP activations | 8-bit block FP |
| Observations in | 16-bit + 1 exponent |
| Actions | Q14 |
| Rewards, returns | Q16 |
| Accumulators | 40-bit |

## 5. Verification

- The bit-exact golden model (`neurons/hw/golden.py`, `golden_train.py`) is the reference. RTL must match it bit for bit.
- Test vectors: `outputs/wm_chip_v2/vectors_arx_gb16/`, one sequence of OBSERVE/PLAN/COMMIT/TRAIN commands. Every rounding point, accumulator, table lookup and RNG call is recorded, plus the full state before and after each command.
- Plan: unit tests per primitive → block tests (matrix modes, optimizer, planner) → full-command tests → co-simulation in the RL loop.

## 6. Document map

| Document | Contents |
|---|---|
| [wm_chip_design_spec.md](wm_chip_design_spec.md) | **full hardware design specification for the RTL / physical design team** (also as .html / .pdf; rebuild with `build_spec.py`) |
| [wm_chip_architecture_guide.md](wm_chip_architecture_guide.md) | **readable guide to the whole hardware architecture (start here)** |
| [wm_chip_algorithm_v2.md](wm_chip_algorithm_v2.md) | the frozen algorithm (model, planner, training) |
| [wm_chip_golden_v2.md](wm_chip_golden_v2.md) | bit-exact arithmetic; the RTL reference |
| [wm_chip_arch_v2.md](wm_chip_arch_v2.md) | architecture: blocks, memory, microcode, cycle estimates |
| [wm_chip_io_v2.md](wm_chip_io_v2.md) | AXI4-Lite registers, commands, payload layouts, boot |
| [training_datapath_v2.md](training_datapath_v2.md) | gradient buffer, clipping, AdamW scalars, normalizers |
| [wm_chip_experiments_v2.md](wm_chip_experiments_v2.md) | the software experiments behind every decision |
| [storage_v2.md](storage_v2.md) | storage history and decisions; its budget tables are superseded by arch §9 |
| `*_v1.md`, `budget.py` | superseded (slot-model design) |

## 7. Decision log (user decisions)

| Date | Decision |
|---|---|
| 12-09 | on-chip learning; GRU; ReLU; world model only (no actor/critic); flat GRU; RL-ready outputs; 65 nm |
| 12-09 | replay buffer on the host |
| 12-09/10 | AdamW on chip (INT8 m, log8 √v, INT16 W) |
| 12-10 | MPPI planner on chip; learning between episodes |
| 12-10 | no layer norm of any kind |
| 12-10 | algorithm frozen (brief from the software session) |
| 12-10 | host calls whole programs, no fine-grained ops |
| 12-10 | IMAGINE and ENCODE commands for an external actor-critic |
| 12-10 | AXI4-Lite; no test chip; clock from the SoC; host loads microcode and initial weights; TRAIN returns 3 losses |

## 8. Still open

- **Gradient scheme:** full buffer (≈1.4 MB, 1.8 s pause) is the draft baseline. 2 or 4 groups (≈1.15–1.23 MB,
  4.9–8.4 s) needs only a microcode change.
- **Software confirmations pending:**
  - `gap13_noln` (no soft LN);
  - the golden from-scratch run with the ARX RNG and block exponents;
  - the interleaved-learning test.
- **PDK data:** SRAM compiler density and timing, standard-cell area and power. All area numbers are estimates until then.
- **RTL:** phases 1–8 done and verified bit-exact against the golden model: arithmetic primitives, matrix engine, elementwise unit and core, microcode sequencer, planner, optimizer, DMA, AXI4-Lite top level; every command from one microcode image, including AdamW state and full-state transfer. The whole golden sequence (00–15, both TRAINs) runs through the host interface with full post-states; acceptance A1, A3, A4, A6 pass, A2 (episode + 125 updates) runs as `make run_a2`. Phase 9 (synthesis, SRAM, APR) is next; see [rtl/](../../rtl/README.md).
