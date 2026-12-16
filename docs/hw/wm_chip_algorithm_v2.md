# WM-chip v2: algorithm spec (frozen candidate, 2026-12-10)

This is the algorithm the chip implements. It is the configuration that passed end to end in software:
`gap12_s16_full` (walker stand, seed 0, 200 episodes; final eval 190, 104% of the r2_s5 reference).
The reference code is `scripts/hw_chip_rl.py` with the args stored in
`outputs/wm_chip_v2/scratch_rl_walker_stand_gap12_s16_full_seed0.json`.

**Change 2026-12-10 (user decision): no soft layer norm.** The aux loss 0.03·mean((x − sg(LN(x)))²) and its
gradient are removed from TRAIN. Inference was never affected. Confirming run: `gap13_noln` (the config below with
`--soft-ln 0`).

**Status: frozen candidate.** The evidence is one seed on one task. Two things can still change it:
- seeds 1–2 of the chip setup (`chip_r4b`), running in the software session;
- the planner's own arithmetic at chip precision, which hasn't been simulated (see §8).

Related documents:
- storage: [storage_v2.md](storage_v2.md)
- training datapath (gradient buffer, clipping, AdamW scalars): [training_datapath_v2.md](training_datapath_v2.md)
- experiment log: [wm_chip_experiments_v2.md](wm_chip_experiments_v2.md)

## 1. System split

| Host | Chip |
|---|---|
| Environment I/O, episode control | World model filtering (`OBSERVE`), planning (`PLAN`) → action |
| Replay buffer (all transitions), window sampling | Training between episodes (`TRAIN` on windows the host streams in) |
| Observation normalizer μ, σ (computed once from seed episodes, loaded with `LOAD`) | Latent normalizer for V (kept on chip) |
| Random seed episodes (5) | All weights and optimizer state |

Learning happens **between episodes** only. The world model is frozen while acting.

## 2. Dimensions (walker; other tasks change Dobs and A only)

| Symbol | Value | Meaning |
|---|---:|---|
| Dobs | 15 | observation dims (K=1 object × D=15) |
| A | 6 | action dims, in [−1, 1] |
| d | 128 | latent state x |
| h | 128 | hidden width of every MLP and the GRU input |
| γ | 0.99 | discount |
| r_max | action repeat | max reward per control step; V and its target are clamped to [0, r_max] |

Parameters (all INT16):

| Block | Layers | Params |
|---|---|---:|
| act_proj | Linear(6→128) + ReLU | 896 |
| GRU | W_ih 384×128, W_hh 384×128, b_ih, b_hh (gate order r, z, n) | 99,072 |
| dec | Linear(128→128) + ReLU, Linear(128→15) | 18,447 |
| upd | Linear(159→128) + ReLU, Linear(128→128) + ReLU, Linear(128→128) (last layer Xavier gain 0.15, bias 0) | 53,504 |
| **World model** | | **171,919** |
| reward head | Linear(128→64) + ReLU, Linear(64→1) | 8,321 |
| V head | Linear(128→128) + ReLU, Linear(128→1) (last layer zero init) | 16,641 |
| V target | copy of V head | 16,641 |
| **Total** | 197K trained + 17K target | **213,522** |

## 3. World model operations

State: x ∈ ℝ¹²⁸, initialized to 0 at the start of every window and every episode.

**evolve(x, a)** (prior step):
```
ã  = (a − 0) / 0.6                         # fixed action scaling (can be folded into act_proj)
u  = ReLU(W_a ã + b_a)
gi = W_ih u + b_ih ;  gh = W_hh x + b_hh    # each split into (r, z, n) thirds
r  = σ(gi_r + gh_r) ;  z = σ(gi_z + gh_z)
n  = tanh(gi_n + r ⊙ gh_n)
x⁻ = (1 − z) ⊙ n + z ⊙ x
```

**predict(x)** = dec(x) = W_d2 ReLU(W_d1 x + b_d1) + b_d2 → ô ∈ ℝ¹⁵ (normalized observation space)

**assimilate(x, o, v)** (v = 1 if the observation is visible, 0 if masked):
```
õ  = (o − μ_obs) / σ_obs                    # normalized by host-loaded registers
e  = v · (õ − predict(x))
x⁺ = x + v · upd([x, v·õ, e, v])            # 128 + 15 + 15 + 1 = 159 inputs
```
When v = 0, assimilate is the identity (x⁺ = x). The planner and the blind span skip it entirely.

**reward(x)** = W_r2 ReLU(W_r1 x + b_r1) + b_r2, applied to the prior state x⁻ after the action.

**value(x)** = clamp(V((x − μ_z) / σ_z), 0, r_max) / (1 − γ), in return units.

## 4. Acting (per control step, 20 Hz)

1. `OBSERVE o_t`: x ← assimilate(x, o_t, 1). Incremental filtering: x is carried forward, which is valid because
   the world model is frozen during the episode. (Software re-filters a 32-step window from scratch. That gives
   the same state up to the start-of-window transient. Untested, but low risk; see §8.)
2. `PLAN` → a_t (MPPI, §5).
3. Commit: x ← evolve(x, a_t).

## 5. Planner (MPPI / CEM), on chip

| Parameter | Value |
|---|---|
| Horizon H | 8 |
| Iterations | 3 |
| Samples N | 128 (design point; 64 during training, as in software) |
| Elites E | min(64, max(2, N/4)): 32 at N=128, 16 at N=64 |
| Temperature τ | 0.5 |
| std_init / std_min | 1.0 / 0.05 |

Per control step:
```
mean ← mean shifted one step (last step repeated);  std ← std_init
repeat 3 times:
    ε ~ N(0, 1)^(N×H×A)  (golden: Irwin–Hall(4) = (sum of four 12-bit uniforms − 2)·√3) ;  acts = clamp(mean + std·ε, −1, 1) ;  acts[0] = clamp(mean, −1, 1)
    for each sample i (8 in parallel, one per trajectory lane):
        x ← x_t ;  R_i = 0
        for h = 0..H−1:  x ← evolve(x, acts[i,h]) ;  R_i += γ^h · reward(x)
        R_i += γ^H · value(x)
    top ← indices of the E largest R_i
    w   = softmax(τ · (R_top − max R_top) / (std(R_top) + 1e-6))
    mean = Σ w·acts[top] ;  std = max(std_min, sqrt(Σ w·(acts[top] − mean)²))
action = mean[0]                                   (evaluation)
action = acts[k, 0], k drawn with probability w      (training: inverse-CDF on cumsum(w) in the golden model)
```
Cost per imagined step: act_proj 0.8K + GRU 98.3K + reward 8.3K ≈ 107K MAC. V at the horizon: 16.6K MAC.
128 × 8 × 3 rollouts at 20 Hz ≈ 6.6 GMAC/s.

## 6. Training (between episodes, 125 updates per episode)

The host streams in 8 windows per update, each L+1 = 49 steps of (o, a, r).

**World model + reward head** (one optimizer):
```
b0 ~ U{8..16};  v_t = 0 for t ∈ [b0, b0+24), else 1          # blind span of 24 steps
w_t = 2.5 for t ∈ [b0−1, b0+23), else 1                       # loss weight on blind-span predictions
x ← 0
for t = 0..47:
    x ← assimilate(x, o_t, v_t) ;  z_t ← x                    # z_t also feeds V training
    x ← evolve(x, a_t) ;  ô_{t+1} = predict(x) ;  r̂_t = reward(x)
L_wm = Σ_t w_t · mean((ô_{t+1} − õ_{t+1})²) / (Σ_t w_t · 8) + mean((r̂_t − r_t)²)
```
Gradient by BPTT through all 48 steps; global-norm clip 1.0; AdamW lr 3e-4, wd 1e-4.

**V head** (separate optimizer; latents z_t are stop-gradient):
```
pairs (t, t+5) for t ∈ [16, 42]  → 8 × 27 = 216 pairs per update
y = (1−γ) · Σ_{k<5} γ^k r_{t+k}  +  γ^5 · clamp(V_tgt(ẑ_{t+5}), 0, r_max)      ẑ = (z − μ_z)/σ_z
L_V = mean((V(ẑ_t) − y)²)
```
Global-norm clip 10; AdamW lr 3e-4, no weight decay.
V target: θ_tgt ← θ_tgt + 0.005 (θ − θ_tgt) after every update, stored INT16 with stochastic rounding.

**Latent normalizer (μ_z, σ_z):** per-update batch statistics over the 216 z_t (mean, std + 1e-3).
Copied on the first update ever, then blended in with weight 0.05 every 20 updates.

## 7. Numerics (all tested together in `gap12_s16_full`)

| Quantity | Format |
|---|---|
| Weights, V target | INT16, per-tensor power-of-two scale; updates rounded stochastically |
| AdamW m | INT8, per-tensor power-of-two scale, stochastic rounding |
| AdamW √v | log8: log₂ code, 4 fractional bits, 16 octaves below the tensor max, stochastic rounding; β 0.9/0.999 with bias correction |
| GRU state x, GRU inputs/outputs, gate pre-activations and gate values | 16-bit block FP (one power-of-two exponent per vector), round to nearest |
| MLP activations (inputs and outputs of every Linear) | 8-bit block FP, round to nearest |
| Backprop gradients (activation gradients) | 16-bit block FP, stochastic rounding |
| sigmoid / tanh | 32-segment piecewise-linear on [−4, 4], saturating; σ(x) = (1 + tanh(x/2))/2 |
| Accumulators | wide (fp32 in software; 40-bit in the MAC array) |

Hardware may store 8-bit activations at 16 bits. The MAC is 16-bit either way, and all-8-bit also passed,
so more precision is the safe direction.

## 8. Verification status

The bit-exact golden model, [wm_chip_golden_v2.md](wm_chip_golden_v2.md) (`neurons/hw/golden.py`, `golden_train.py`),
now defines every item below in integer arithmetic. It is the reference for RTL.
- **Verified:**
  - planner arithmetic and incremental filtering, by acting with the float-trained checkpoint
    (golden 192 ± 18 vs float 193 ± 25 at 128×3);
  - integer gradients vs float autograd (cosine 0.98–1.00, norms within 4%);
  - no 40-bit accumulator saturation.
- **Running:** from-scratch RL with the golden model doing both acting and training
  (`outputs/wm_chip_v2/golden_train_seed0.json`).
- **Still open:**
  - grouped BPTT pass scheduling: values are unaffected if the backward RNG counter is restored per pass, but it isn't run;
  - generality: one task (walker stand), one seed.

## 9. Open hardware decision

Gradient scheme for between-episode training:
- grouped passes with exact norm: ≈134 KB, ≈7–14 s pause;
- full gradient buffer: ≈428 KB, ≈1–2 s pause.

This sets the final SRAM size (≈1.04–1.16 MB vs ≈1.3–1.45 MB). See training_datapath_v2.md §7.
