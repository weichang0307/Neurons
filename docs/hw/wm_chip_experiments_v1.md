# WM-chip v1: experiments needed to freeze the spec

> **Superseded (2026-12-09):** see [wm_chip_experiments_v2.md](wm_chip_experiments_v2.md).

These experiments are owned by the **software session**. Each one validates part of
[wm_chip_spec_v1.md](wm_chip_spec_v1.md). The spec is frozen when every gate
passes. When a gate fails, the listed fallback is applied to the spec and the
experiment is rerun.

General rules:
- ≥3 seeds; report mean ± std.
- Test sets ≥200 episodes.
- Validation split ≠ test split.
- Write results to `outputs/wm_chip_v1/<exp>.json`.
- Keep code and results in the repo, not in `/tmp` or in the Antigravity scratch directory.
- The reference model must implement spec §3–§5 **exactly** (the order of operations, `dist²`, ReLU, soft LN, the frame-time convention). It later becomes the golden model for the RTL.

## E0. Fix the Tier 1 action leak (prerequisite)
At present, blind rollouts are driven by closed-loop actions that depend on the hidden true state (`datasets.py:129-131`, `run_tier1.py:161`).
- Blind evaluation must use actions that were recorded **before** the blind segment, or an open-loop action sequence.
- Gate: re-run the Tier 1 baselines and record their numbers.

## E1. Shrink + hardware-friendly operations (fp32, offline training)
Train the spec model with full BPTT, as the prototypes did, on Tier 1D, Tier 1 (with actions), and Tier 2 using slot features from the frozen Stage-1 encoder.

| Variant | Purpose |
|---|---|
| Prototype Slot-GRU (350K) | reference |
| Spec v1 (92K, ReLU, soft LN, dist², Kmax=4) | candidate |
| Spec v1 + SiLU / + sqrt / + hard LN | attributes any loss to its cause |

- Metrics: 1-step and blind-rollout position error, hidden-parameter probe R² (where available), and Tier 2 IoU.
- **Gate:** the candidate is within 10% of the prototype on blind-rollout error. Fallback: `H=128` or `ds=64`; report the change in parameters and MACs.

## E2. Reward and continue heads
Add rewards to the existing tasks:
- Tier 1 drone: reward = −distance to a target and −control effort; `done` on crash or leaving the bounds.
- Tier 1D balls: reward = +1 while ball 0 is inside a goal region.

Train with the spec losses (§4).
- Metrics: reward R² for 1-step prediction and for **open-loop imagination at H = 5, 15**, and continue AUC.
- **Gate:** reward R² ≥ 0.8 at H=1 and ≥ 0.5 at H=15 (provisional).

## E3. Online learning: batch 1, stream, TBPTT window T
One long stream per seed, no replay, using the spec optimizer: SGD-momentum folded into `m`, with elementwise clipping.
- Sweep `T ∈ {4, 8, 16, 32}` and `η`, with `β = 1 − 2^-4`.
- Two settings:
  - (a) from random init;
  - (b) from E1-pretrained weights, with the hidden parameters (wind, masses) **changed mid-stream**, to measure adaptation.
- Metrics: running prediction error vs frames, and blind-rollout error on held-out episodes at checkpoints.
- **Gate:** (a) reaches ≤1.5× E1 error within the stream budget; (b) recovers ≤1.2× pre-shift error. Report the smallest `T` that passes.
- Fallbacks: a small replay buffer that the host replays through `OBSERVE`; then Adam-lite (8-bit second moment). Report the memory cost of each.

## E4. Fixed-point
Run E3 with fake quantization matching spec §6:
- INT16 weights, activations, gradients and momentum, with per-tensor power-of-two scales
- 40-bit accumulator saturation
- stochastic rounding on updates
- PWL sigmoid and tanh
- LUT rsqrt

Choose the per-tensor scales with calibration and record them; they become `CONFIG` values.
- **Gate:** within 10% of fp32 E3, with no blind-rollout divergence over 500 steps.
- Fallback: more fractional bits for momentum. INT8 momentum is tested here as the SRAM-saving option.

## E5. Imagination usability (stretch, but it decides whether the model is "RL-ready")
Train a small Dreamer-style actor-critic **on the host**, in imagination only, from the latent `z` of the online-learning WM (E3/E4 setting) on Tier 1 drone reach.
- Compare against a model-free baseline using the same number of env frames.
- **Gate:** the actor-critic learns the task, with return clearly above random and comparable to the baseline. If it fails, check whether a stochastic latent (spec §9) is needed.

## Deliverables back to the hardware session
1. Results JSONs for E0–E5, plus a one-page summary of which gates passed.
2. The final values of every spec parameter (shapes, `T`, `η`, `β`, loss shifts, clip, per-tensor scales).
3. The reference model file plus a script that dumps **golden vectors**: per-frame inputs, all intermediate activations, the losses, and the weights after one window. These are used for RTL verification.
