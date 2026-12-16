# WM-chip v2 (flat-GRU RL chip): experiments for the software session

This replaces the slot-based list in [wm_chip_experiments_v1.md](wm_chip_experiments_v1.md).
Hardware context: the storage budget in [storage_v2.md](storage_v2.md).

**Status:** the software design is **not decided**. These are hardware *constraints to test*,
not decisions. The software session keeps improving its main line (the current `wm_scratch_rl.py`
recipe). In parallel, it runs a chip-constrained copy of the same pipeline so that we learn
what each constraint costs. The process node is 65 nm. The SRAM ceiling is about 1 MB in total.

**Suggested order:** R2 (does a chip-sized agent learn at all?), then R1 (replay), then R3 (numerics).

General rules: ≥3 seeds, report mean ± std, keep code and results in the repo
(`outputs/wm_chip_v2/<exp>.json`), and record the args in every JSON.

## Results, round 1 (2026-12-09; walker stand, seed 0 only, 200 episodes)

"Eval" = final 5-episode eval; "train" = mean training return over episodes 150–199.
All runs except `combo_med` use AdamW (fp32); all except `r1_*` use the original unlimited replay.
JSONs: `outputs/wm_chip_v2/scratch_rl_walker_stand_<name>_seed0.json`.

| Run | Change | Eval | Train | Train by 50-ep block | Gate |
|---|---|---:|---:|---|---|
| r2_s0 | reference recipe (200K WM, 660K V) | 121 ± 32 | 151 | 98 / 129 / 140 / 151 | – |
| r2_s2 | + reward head + V 128 | 149 ± 50 | 167 | 114 / 128 / 165 / 167 | – |
| r2_s5 | all R2 chip changes (172K WM, 8K reward, 17K V) | 183 ± 16 | 169 | 108 / 145 / 157 / 169 | **R2 PASS** |
| r4b_bs8_vsh_u125 | s5 + WM batch 8 + V on WM latents + 125 upd/ep | 185 ± 19 | 195 | 124 / 163 / 176 / 195 | **R4b PASS** |
| r1_cap4k_res_q8 | s5 + 4K reservoir replay, 8-bit | 99 ± 32 | 93 | 91 / 87 / 94 / 93 | **R1 FAIL** (54% of s5) |
| combo_med | s5 + SGD-m lr 3e-2 + INT8 mom + INT16 w + N=256 | 141 ± 59 | 126 | 72 / 69 / 90 / 126 | **FAIL**, not isolated |

What this settles (one seed, so provisional):
- The chip-sized model and heads (d=128, V 128, reward head) cost nothing.
- R4b's cheap learning schedule works: learning compute drops from ~63 to ~2 GMAC/s.
- 4K transitions is too little replay. The agent is flat from the start and WM loss falls to 0.002
  (memorizing). Capacity is the likely cause, but 8-bit storage is confounded in this run.
- `combo_med` is slow early and still climbing at the end, which points at the untuned SGD learning rate,
  not at INT8/INT16 or N=256. None of the three is cleared yet.

**Update 2026-12-09:** the user moved the replay buffer to the host ([storage_v2.md §9](storage_v2.md)),
so R1 is dropped and the chip trains from unlimited replay, as the passing runs did.

Interim (stopped/partial at episode ~76, training mean over episodes 50–76; r2_s5 AdamW = 142, combo_med = 73):
- 16K replay fp32 119, 16K q8 118 (stopped when replay moved to the host). 8-bit storage costs nothing,
  so the host link can send 8-bit windows.
- SGD-m fp32 N=512: lr 1e-1 116, lr 3e-2 103 (still running). At the same lr 3e-2, combo_med is 30 lower,
  so INT8 momentum + INT16 weights + N=256 cost something; which of them is not yet split.

Next runs (not started), all on the r4b base: AdamW + INT8 momentum/INT16 weights alone; SGD-m alone
with an lr sweep; N=256 planner alone.

## Results, round 2: AdamW chip format (2026-12-10; seed 0, 200 episodes)

AdamW chosen by the user. `--opt adamq` = AdamW with INT8 momentum, √v in log8 (log2 code, 4 fractional
bits, 16 octaves), INT16 weights. Gate: within 10% of r2_s5's final eval (183).

| Run | Eval | Train ep 150–199 | Train by 50-ep block | Gate |
|---|---:|---:|---|---|
| adamq_fp32 (control, = torch AdamW) | 127 | 148 | 91 / 116 / 145 / 148 | (noise; ~15% gaps between single seeds are noise) |
| adamq_m8w16_log8 | 178 | 170 | 101 / 139 / 151 / 170 | **PASS** (98%) |
| adamq_m8w16_log8_r4b (likely chip config) | 175 | 221 | 125 / 158 / 185 / 221 | **PASS** (96%); best training return of any run |
| adamq_m8w16_lin8 | NaN | – | – | **FAIL**: √v rounds to 0, m/√v blows up |

Running (software session): activation/gradient block-FP quantization (a16g16, a8g16), 32-segment PWL
sigmoid/tanh in the GRU, the planner N×iters grid on the r4b checkpoint, and chip_r4b seeds 1–2.

## Results, round 3: numerics gaps (2026-12-10; r4b + adamq log8 base, seed 0)

| Run | Eval | Train ep 150–199 | Status |
|---|---:|---:|---|
| gap4_vtgt16 (V target INT16, stochastic rounding after each EMA step) | 191 | 178 (81% of base 220; above r2_s5 168) | **PASS** on eval |
| gap12_a8g16_lut (8-bit block-FP activations incl. GRU state, 16-bit grads, 32-segment PWL GRU) | 165 | 166 (blocks 109/131/158/166 vs base 129/158/184/220) | **PASS** narrowly (90% of r2_s5); learns ~25–30% slower |
| gap12_s16_full (as above, GRU state/gates 16-bit, MLP acts 8-bit, V target INT16) — **complete chip spec** | 190 | 194 (blocks 127/169/180/194, tracks the base) | **PASS** (104% of r2_s5); 16-bit state restores learning speed |

The complete spec is written up in [wm_chip_algorithm_v2.md](wm_chip_algorithm_v2.md).

Hardware note: the MAC array is INT16, so 8-bit activations only save activation SRAM. The checkpoints are
GRU state, so with 16-bit GRU state the saving is a few KB. The hardware prefers all-16-bit activations
(a16g16 + LUT GRU) over the mixed 8/16 fallback.
Since the chip computes in 16 bits anyway, a pass at 8 bits is a lower bound: the chip can store
all activations at 16 bits and expect to do at least as well (not guaranteed, but more precision rarely hurts).

## R1. Replay-buffer capacity (DROPPED 2026-12-09: replay moved to the host)

**Question:** can scratch model-based RL on walker-stand learn with a replay buffer small
enough for on-chip SRAM (4–8K transitions, 128–256 KB)?

**Where:** `scripts/wm_scratch_rl.py`. The `Replay` class currently keeps every episode.
Run it first with the current models, then again with the chip-sized variant once that
exists.

| Factor | Levels |
|---|---|
| Capacity (transitions) | 2K, 4K, 8K, 16K, unlimited (current) |
| Replacement | FIFO; **chunk-level reservoir** (see below) |
| Storage precision | fp32 (current); **8-bit** obs/act/reward with per-dimension scale |

The full grid is 5 × 2 × 2 = 20 cells × 3 seeds. To cut it down, first run capacity ×
replacement at fp32 (10 cells), then run 8-bit only at the two smallest capacities that pass.

**How the replay must work (to match the hardware):**
- Store **raw** normalized observations, actions and rewards, never latents.
- Store and replace in **chunks of 64 contiguous steps**. Training windows (L+1 = 49 steps)
  are sampled inside one chunk and never cross a chunk boundary.
- Reservoir: the n-th chunk ever produced is kept with probability `cap_chunks / n`. If kept,
  it overwrites a uniformly random slot. The first `cap_chunks` chunks are always kept.
- 8-bit: `q = clip(round(x_norm / s_d), −127, 127)` with a per-dimension `s_d`, chosen once
  from the seed episodes (for example `s_d = 4·sd_d / 127` on normalized data) and frozen.
  Decode as `x = q · s_d`. Rewards get their own scale.
- Everything else (updates per episode, batch, window, planner) stays at the current defaults.

**Metrics:**
- Evaluation return vs episodes (the curve, not only the final point).
- World-model loss on a fixed held-out set of early-episode windows, which measures forgetting.
- V loss.

**Gate:** the smallest capacity whose final eval return is within 10% of unlimited, with no
collapse late in training (eval return never drops more than 25% below its running best
after episode 60).

**Output:** the chosen capacity, replacement rule and precision. These set the replay SRAM
size in `storage_v2.md`.

## R2. Chip-sized agent (decides the model shapes)

**Question:** how much return does walker-stand scratch RL lose when every network is shrunk
to chip size? Apply one change at a time (ablation ladder), then all of them together:

| Step | Change from the current recipe | Size after |
|---|---|---|
| 0 | current recipe (reference) | ≈2.2M params |
| 1 | reward model `r(o,a,o')` (80K) → **reward/continue head on the prior latent** `d→64→2` | −74K |
| 2 | V: 2 × 512-wide LN+Mish heads → **one ReLU head `d→Hv→1`, Hv ∈ {64, 128}, plus EMA target** | −1.3M |
| 3 | drop the disagreement ensemble (or a shared-trunk version under 20K) | −527K |
| 4 | WM: **d=128, hidden 128, ReLU instead of SiLU, soft-LN penalty** on x | ≈150K WM |
| 5 | planner: N=512, H=8, **iters 3** (20 Hz budget on chip) | – |

Steps 1–5 together give a total of about 170K params.

**Metrics:** eval return vs episodes, final return, and wall-clock time.
**Gate:** all of steps 1–5 together reach ≥90% of step 0's final return. If they don't, the
ladder shows which step caused the loss. Report that, and the smallest size that passes
(for example Hv=128 or d=160).

## R3. Optimizer and numerics (decides optimizer SRAM and datapath width)

Run on the best R2 configuration.

| Factor | Levels |
|---|---|
| Optimizer | AdamW (current); **SGD-momentum** (β = 1−2⁻⁴, tuned lr); Lion |
| Clipping | global-norm (current); **elementwise** |
| Momentum storage | fp32; **INT8 with stochastic rounding** |
| Fake quantization | off; **INT16 weights/activations/grads with per-tensor power-of-two scales, PWL sigmoid/tanh** |

The full grid isn't needed. Start with optimizer × clipping at fp32, then add INT8 momentum
and fake quantization to the best one.
**Gate:** within 10% of the AdamW fp32 return. If only Adam passes, report it: it adds about 330 KB of SRAM.

## R4. Compute budget (decides MAC count and learning schedule)

Proposed by the software session, 2026-12-09, and checked by the hardware session.
The chip-sized model (d=h=Hu=128) costs ≈107K MAC per imagined step.

| Workload | Current recipe | GMAC/s at 20 Hz control |
|---|---|---:|
| MPPI, N=512, H=8, 3 iterations | 1.32 GMAC per control step | **26.4** |
| WM update, batch 64 × 48, fwd+bwd | 1.68 GMAC | |
| V update, separate re-encode of 256 × 37 steps | 1.46 GMAC | |
| Learning, 250 updates per 12.5 s episode, in real time | 786 GMAC per episode | **62.9** |
| **Total** | | **≈89, i.e. 3.5× the 25.6 GMAC/s peak** (128 MACs at 200 MHz) |

**R4a, planner compute.** Run on the best R2 config, keeping the full training loop, because the planner
also produces the training data:
(N, iters) ∈ {(512, 3) = R2 s5, (256, 3), (256, 2), (128, 2)}, which is 13.2, 8.8 and 4.4 GMAC/s at 20 Hz for the three new points.

**R4b, learning compute.** Run on the best R2 config:
- WM batch = **8 lanes** instead of 64
- V targets from the latents the WM pass **already computes**, with no separate re-encode
- updates per episode ∈ {50, 125, 250}

At batch 8, 125 updates per episode cost ≈26 GMAC per episode (≈2 GMAC/s in real time).

**R4c, low priority.** Within an episode the weights only change if learning runs at the same time
as acting. When learning happens between episodes, incremental filtering (one assimilate+evolve per
step) is exact and can replace the 32-step sliding re-filter. Check that V still works when
it reads latents from a long-running filter instead of 32-step windows.

**Gate:** within 10% of the R2 config's return at the same number of episodes. Report
**return vs GMAC per episode** and **return vs planner GMAC per step**, so the hardware session can
choose the MAC count and schedule from the curves.

## Known gaps (not covered by R1–R4)
- Activations are not fake-quantized in R3. INT16 activations with PWL sigmoid/tanh are still untested.
- Learning schedule (concurrent with acting vs. between episodes) is a **system decision** for the user.
- The RTL also needs these control features:
  - a running normalizer for the V input (an EMA every 20 updates)
  - training action selection: one elite sampled by weight via Gumbel-argmax
  - eval action selection: the weighted mean of the elites
  - fixed observation and action scales

## Notes
- R1 can start right away with the current models. Rerun it on the R2 configuration once that exists.
- Please report results back to the hardware session and give the JSON paths.
