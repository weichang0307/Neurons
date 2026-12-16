# WM-chip v2: storage of the whole chip

The numbers come from [storage_budget.py](storage_budget.py); rerun it whenever a shape changes.
This covers every bit the chip must hold to **act** (filter plus MPPI with V), **learn**
(world model, reward/continue head and V head, from a replay buffer (held by the host since 2026-12-09, see §9)), and
**run itself** (microcode, LUTs, config).

## 1. What is being stored

The reference workload is the walker-stand RL loop from `scripts/wm_scratch_rl.py`, at
chip size:
- **World model:** a flat GRU with state `d`. The decoder maps `d → Hd → Dobs`. The updater takes
  `[x, o, e, vis]` and maps it through `→ Hu → Hu → d`.
- **Heads:** a reward/continue head (`d → 64 → 2`), a V head (`d → Hv → 1`) and an EMA target copy of V.
- **Padding:** observations are padded to `Dobs = 32` and actions to `A = 8`. Walker uses 24 and 6.
- **Training:** lanes of 8 windows at a time, window `L = 48`, with gradients accumulated into momentum across groups of lanes.
- **Planner:** MPPI/CEM with `N = 512`, `H = 8`, top-`E = 64` elites, using the same 8 lanes.

## 2. Budget (KB)

| Item | lean | baseline | generous |
|---|---:|---:|---:|
| *Configuration* | d=96, Hv=64, SGD-m, replay 4K | d=128, Hu=Hv=128, SGD-m, replay 8K | as baseline, **Adam**, replay 16K at 16-bit |
| Weights, WM + heads (INT16) | 199.8 | 328.7 | 328.7 |
| V target (EMA copy) | 12.3 | 32.5 | 32.5 |
| Optimizer state | 199.8 | 328.7 | 657.4 |
| **Replay buffer** | 168.0 | 336.0 | 1344.0 |
| BPTT state checkpoints (x per step, 8 lanes) | 73.5 | 98.0 | 98.0 |
| Recompute scratch, deltas, TD(λ) | 38.2 | 49.7 | 49.7 |
| Planner (lane states, mean/std, elites, accumulators) | 2.8 | 3.3 | 3.3 |
| Live state, snapshots, refilter history | 3.4 | 3.7 | 3.7 |
| Microcode, LUTs, config | 34.2 | 34.2 | 34.2 |
| **Total** | **732** | **1,215** | **2,552** |
| Parameters | 102K | 168K | 168K |

**Where the memory goes (baseline):**
- learned state (weights, optimizer, V target): 57%
- replay: 28%
- training working set: 12%
- everything needed to *act*, planner included: under 1%

**Planning is cheap in storage.** Elites are stored as (return, sample index) rather than as
action sequences. The noise comes from a counter-based RNG, so any sample's actions can be
regenerated from its index.

## 3. Area, as a rough guide only

| Node | lean | baseline | generous |
|---|---:|---:|---:|
| 28 nm (≈0.55 MB/mm²) | 1.3 mm² | 2.2 mm² | 4.5 mm² |
| 65 nm (≈0.12 MB/mm²) | 6 mm² | 10 mm² | 21 mm² |
| SKY130 OpenRAM (≈6 KB/mm²) | ~120 mm² | ~200 mm² | ~425 mm² |

The densities are **assumptions** and must be replaced with numbers from the actual SRAM
compiler. Even so, the conclusion is clear: **on-chip learning plus on-chip replay does not
fit an open PDK as one macro.** It is comfortable at 28 nm and feasible at 65 nm.
On SKY130, only an inference/planning-only subset (weights, about 200 KB) is
realistic, and even that is large.

## 4. Banks and ports

| Bank | Size (baseline) | Access pattern | Port |
|---|---:|---|---|
| Weights | 329 KB | streamed every MVM, read as W and as Wᵀ; written once per window | wide read (16 × 16 b = 256 b/cycle), narrow write |
| Momentum | 329 KB | read-modify-write once per weight per frame during backward | 1RW, pipelined RMW |
| Replay | 336 KB | append whole chunks; random reads of windows | 1RW, 64-bit |
| Activations / checkpoints / deltas | 150 KB | per-lane vectors, read and write every op | 2 ports (1R1W) |
| Microcode | 32 KB | sequential fetch | ROM-like 1R (loadable) |
| Small regs and LUTs | ~5 KB | random | flops/latches |

**Bandwidth is set by the weight bank.**
- Every forward MAC reads one weight, shared across the 8 lanes.
- During learning, each weight also costs a transposed read and a momentum RMW per frame.

Momentum gets its own bank so that it does not steal weight bandwidth.

## 5. Ways to cut storage, in order of cost

| Lever | Saves (baseline) | Risk |
|---|---:|---|
| INT8 momentum (stochastic rounding) | −164 KB | low–medium; test in software |
| Replay sized by experiment R1 (e.g. 4K instead of 8K) | −168 KB | decided by R1 |
| Replay at true walker width (32 B instead of 42 B per step) | −80 KB | none; padding is a choice |
| 4 training lanes instead of 8 | −60 KB | about 2× slower learning |
| Checkpoint x every 2 steps (more recompute) | −49 KB | about 1.25× learning compute |
| d=96, Hu=96, Hv=64 instead of 128 | about −310 KB (weights, momentum, V target, checkpoints) | model quality |
| Plain SGD (no momentum) | −329 KB | learning quality; probably too risky |

Applying the first three levers to the baseline (INT8 momentum, 4K replay at 32 B per step) brings it to **about 840 KB**.

## 6. Decision: 65 nm (2026-12-09)

Only the **node** is decided. The model and training recipe are **not frozen**: the software
session still has to test them (R1–R3 in [wm_chip_experiments_v2.md](wm_chip_experiments_v2.md)).
The provisional design point is **`65nm-target`** in `storage_budget.py`:
- the baseline model (d=128, 168K params)
- **INT8 momentum**
- **4K-transition replay at 32 B per step**

Totals: **≈843 KB of SRAM, ≈7 mm²** at the assumed 0.12 MB/mm².
The hard ceiling is **1 MB**, which leaves room if R1 needs 8K transitions (+128 KB).

| Bank | Design point |
|---|---:|
| Weights (INT16) | 329 KB |
| Momentum (INT8) | 164 KB |
| Replay (8-bit, 4K × 32 B) | 128 KB |
| Activations / checkpoints / deltas / V target | ≈180 KB |
| Microcode + LUTs + regs | ≈34 KB |

**Logic at 65 nm, rough figures.** A 16×16 MAC with a 40-bit accumulator is a few thousand gates,
so 128 MACs come to roughly 1 mm² and 200 MHz is comfortable. SRAM will dominate the macro.
Real numbers need the foundry's SRAM compiler and standard-cell library.
APR on a commercial 65 nm PDK normally means a commercial flow (Innovus or ICC2), not OpenLane.

## 7. Open decisions that move this budget
1. **Replay capacity, replacement and precision.** Experiment R1 in [wm_chip_experiments_v2.md](wm_chip_experiments_v2.md).
2. **Optimizer.** Adam doubles optimizer state, so SGD-m has to be shown to work first.
3. **V head width.** 64 vs 128, plus whether a twin ensemble is needed (the current software uses 2 × 512, which would be +1.3 MB).
4. **INT8 momentum.** The design point assumes it works; it must be tested in software (E4-style fake quantization).

## 8. Update after round-1 results (2026-12-09)

Round 1 (see [wm_chip_experiments_v2.md](wm_chip_experiments_v2.md#results-round-1-2026-12-09-walker-stand-seed-0-only-200-episodes))
**breaks the 843 KB design point**:
- **Replay.** 4K transitions fails. 16K would cost 512 KB and put the chip at **≈1.23 MB (≈10 mm²)**, over the 1 MB ceiling.
- **Optimizer.** Every passing run used AdamW. SGD-m has not been shown to work (combo_med failed, cause not isolated).
  Adam state (2 × FP16) would be +493 KB over INT8 momentum.

| Option | SRAM | Status |
|---|---:|---|
| SGD-m INT8, 4K replay (old design point) | 843 KB | replay fails |
| SGD-m INT8, 16K replay | 1227 KB | replay untested; SGD-m unproven |
| Adam, 4K replay | 1336 KB | replay fails |
| Adam, 16K replay | 1720 KB | nearest to what passed |
| SGD-m INT8, 32K replay | 1739 KB | |

Notes: the storage model counts 168K params; the measured chip agent is 197K (WM 172K + reward 8K + V 17K),
so weights are ≈394 KB, not 329 KB (+65 KB, +33 KB more for momentum). Activations shrink with R4b only if lanes drop below 8.

Ways back under budget, to decide once the next runs report:
1. Replay off-chip (host DRAM over the host interface; the chip keeps a small on-chip staging FIFO).
2. Accept a bigger die (≈1.25–1.75 MB SRAM, 10–15 mm² at 65 nm).
3. d=96 (−310 KB) to pay for 16K replay. Untested for quality.
4. Lower-precision replay (4-bit obs) — needs its own test.

**Compute after R4b.** Learning ≈2 GMAC/s. MPPI at N=512, H=8, 3 iters, 20 Hz is still 26.4 GMAC/s,
so the total ≈28.5 GMAC/s is ≈1.1× the 25.6 GMAC/s peak. N=256 is not cleared (confounded in combo_med).
Recommended: **16 trajectory lanes (256 MACs, 51 GMAC/s peak, ≈56% utilization)** rather than shrinking the planner.
Weight reads are shared across lanes, so this costs MAC area (~+1 mm²) but no extra weight bandwidth.

## 9. Decision: the host holds the replay buffer (2026-12-09)

User decision. The replay buffer moves off the chip into the host's memory. This replaces §6's
on-chip 4K replay and option 1 of §8.

- **Host side.** The host stores transitions, applies the replacement policy (reservoir/FIFO) and
  samples training windows. Its capacity is free to match what passes in software (unlimited
  replay in every passing run), so R1 no longer constrains the chip.
- **Chip side.** A staging area of 26 KB: two batches of training windows (2 × 8 lanes × 48 steps × 32 B),
  so one batch streams in while the other trains, plus one 64-step chunk (2 KB) of the current
  episode, sent to the host when full.
- **Link.** About 120 KB/s of window reads (R4b schedule: 8 windows × 48 steps × 32 B, 10 updates/s)
  plus about 640 B/s of new transitions. Any SPI-class host link covers this. Windows can be sent as
  INT16 instead of 8-bit at twice the bandwidth (still small), which removes the 8-bit-replay question.
- **Consequence.** The chip can no longer learn without a host. `TRAIN` becomes "train on the
  windows the host streams in"; the host also decides when to train (learning schedule still open).

New design point, `host-replay` in `storage_budget.py` (d=128, INT8 momentum):

| Bank | Size |
|---|---:|
| Weights (INT16) | 329 KB (≈394 KB with the measured 197K params) |
| Momentum (INT8) | 164 KB (≈197 KB measured) |
| Replay staging | 26 KB |
| Activations / checkpoints / deltas / V target | ≈182 KB |
| Microcode + LUTs + regs | ≈34 KB |
| **Total** | **≈740 KB (≈830 KB measured), ≈6–7 mm² at 65 nm** |

Still open: the optimizer. Adam instead of INT8 momentum adds ≈490 KB (≈1.3 MB total), so SGD-m
(or another single-state optimizer) still has to be shown to work.


## 10. Decision: AdamW on chip (2026-12-09)

User decision, after SGD-momentum trailed AdamW by about 25% at episode ~92 (lr 3e-2 and 1e-1;
1e-1 was also unstable). Lion was considered and not chosen.

Chip-format state, being tested as `--opt adamq` in `scripts/hw_chip_rl.py`:
- momentum m: INT8, per-tensor power-of-two scale, stochastic rounding;
- s = √v (per-weight gradient RMS): **log8**, a log2 code with 4 fractional bits covering 16 octaves
  below the tensor max. Dividing by s becomes a shift plus a 16-entry fractional multiply;
- weights INT16.

Design point `host-adam8` in `storage_budget.py`: optimizer state 329 KB (m 164 + s 164).
**Total ≈905 KB (≈1.03 MB with the measured 197K params), ≈7.4 mm² at 65 nm.**
That is at the 1 MB line. If it has to come down: factor s (Adafactor-style row/column, −160 KB,
needs a software test), or trim the 32 KB microcode store.

Optimizer datapath per weight per update: read w, m, s; compute m' (MAC), s' = √(β2·s² + (1−β2)·g²)
(decode log8, square, add, rsqrt unit, encode), step = lr·m̂ · 2^(−log s) (shift + small multiply);
write all three back. About 197K weights × 125 updates per episode ≈ 2M per second: negligible.

## 11. Correction: AdamW needs a gradient buffer (2026-12-10)

Missed in §10: AdamW needs each weight's whole gradient before updating it, both for √v and for global-norm
clipping. The plan is grouped BPTT passes with a 100 KB buffer plus 34 KB for V; see
[training_datapath_v2.md](training_datapath_v2.md). `host-adam8` is now ≈1.04 MB (≈1.16 MB at the measured
197K params), 4–16% over the 1 MB line. Levers: 8-bit checkpoints (−49 KB), more groups (−34 KB), factored √v (−160 KB).

## 12. Planner on chip, learning between episodes (user decisions 2026-12-10)

- **Planner size from software (gap 3, r4b checkpoint, 10 eval episodes):** every N×3 setting is within the gate
  (512×3 219, 256×3 280, 128×3 259, 64×3 203; the returns are bimodal, so the differences are noise).
  Iterations matter more than N (×2 settings: 177–205). **Design point: N=128, 3 iterations, H=8.**
- **Compute at 20 Hz:** 128×3 ≈6.6 GMAC/s (26% of the 25.6 GMAC/s peak); 64×3 ≈3.3 GMAC/s.
  **The 16 trajectory lanes are no longer needed: keep 16 weight × 8 trajectory lanes (128 MACs).**
- **Learning** is a pause between episodes (see training_datapath_v2.md §7), so it no longer competes with the planner.
- **Incremental filtering** (carry the filtered state forward instead of re-filtering 32 steps) is valid now that the
  world model is frozen during an episode. It removes the 2.5 KB re-filter history and ≈2% of planner compute. Adopt it.
- **New planner datapath items** (no storage impact beyond registers):
  - V and reward heads called inside the rollout (weights already on chip);
  - counter-based RNG with Gaussian samples (inverse-CDF LUT or CLT sum);
  - Gumbel noise −log(−log U) via the log LUT, used only for the training-time elite pick;
  - top-k insertion list (§ planner, 64 entries);
  - softmax over normalized returns via the exp LUT;
  - 32-bit discounted-return accumulators per lane.
  None of this has been simulated at chip precision; it goes into the bit-exact golden model.
