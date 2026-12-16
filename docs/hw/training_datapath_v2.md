# WM-chip v2: on-chip training datapath (design note, 2026-12-10)

Bit-level arithmetic is defined by the golden model, [wm_chip_golden_v2.md](wm_chip_golden_v2.md) (`neurons/hw/golden*.py`).
Where this note and the golden model differ, the golden model wins.

Covers the items the software session left as hardware design work: BPTT activation storage,
global-norm clipping, AdamW scalars, and the normalizers. It also covers one item the storage budget
missed: **the gradient accumulator**.

Recipe being implemented (the passing chip config, `adamq_m8w16_log8_r4b`):
- batch of 8 windows × L=48 steps, one window per trajectory lane, 125 updates per episode;
- AdamW, β 0.9/0.999, wd 1e-4 on the world model, bias correction;
- state: INT8 m, log8 √v, INT16 weights;
- global-norm clipping: 1.0 on world model + reward head, 10 on V (separate optimizer);
- V trained on world-model window latents (pairs t, t+5), stop-gradient into the world model.

## 1. Gradient accumulator (new: missing from the storage budget)

AdamW needs the **whole** gradient g of a weight before it can update it:
- √v needs g² of the total over all 8 × 48 contributions, which isn't linear in the contributions;
- global-norm clipping needs ‖g‖ over all weights before any weight moves.

With SGD-m we folded each contribution straight into momentum, so no buffer was needed. With AdamW we can't.
A full buffer costs 197K × 2 B = **394 KB** at 16 bits (788 KB at 32 bits). That would take the chip from
≈1.03 MB to ≈1.42 MB.

**Option A: full 16-bit gradient buffer.** One BPTT pass. +394 KB SRAM (≈+3.3 mm²).

**Option B (recommended): grouped BPTT passes.** Split the weights into G groups. Each training step runs the
backward pass G times; pass k computes outer products only for group k, then updates group k.
The buffer only has to hold the largest group.
- Groups of ≤50K weights (G=4 at d=128), for example:
  {GRU hidden matrix 49.5K}, {GRU input matrix 25K + update-MLP layer 1 24.8K},
  {update-MLP layers 2–3 33K + decoder 10K + action proj 0.6K}, {reward head 8K} (V has its own optimizer, 17K).
- Buffer: 50K × 2 B = **100 KB** (16-bit block FP, one exponent per row, accumulation in the 40-bit MAC
  accumulators across lanes before each write-back). Saves ≈294 KB against option A.
- Compute: each extra pass repeats the forward recompute and the δ backward but only one group's
  weight-gradient MACs, about 2/3 of a full pass. G=4 → ≈3× learning compute: ≈2 → ≈6 GMAC/s.
  With 16 lanes (51 GMAC/s peak) and planning at 26 GMAC/s, that still fits (≈63% utilization).
- **Clipping catch:** a true global norm needs every group's gradient before any group updates.
  Choices: (i) 2G passes: G passes compute and discard to get ‖g‖, then G passes update
  (≈2× again, ≈11 GMAC/s, still fits); (ii) use the previous update's ‖g‖ (one step stale);
  (iii) clip per group. (ii) and (iii) change the algorithm and **need a software test**.

Recommendation: option B with (ii) stale-norm clipping, if software shows it costs nothing. Fall back to (i)
(costs compute, not memory), and only to option A if the compute doesn't fit.

## 2. BPTT activation storage (8 lanes × 48 steps)

- **Checkpoints.** Store x⁺_t (posterior latent) for every step and lane: 8 × 49 × 128 × 2 B = **98 KB**.
  x⁻_t, ô_t, the GRU gates and every layer input are recomputed from x⁺_{t−1}, the action and the
  observation (the observation comes from the replay staging buffer, already on chip).
- **Recompute scratch.** One step × 8 lanes of layer inputs, GRU gates and LN stats: ≈28 KB.
- **Backward deltas.** δx⁺, δx⁻ and one hidden layer per lane: ≈20 KB.
- Backward runs in reverse time. Each step: recompute forward from the checkpoint, then backprop with the
  incoming δx⁺_t, emit δx⁺_{t−1}, and accumulate the current group's weight gradients.
- **V latents.** V trains on window latents at pairs (t, t+5). They are read directly from the checkpoints
  (stop-gradient), so V training needs no extra storage beyond its own 17K-weight buffer.
- **Levers if needed.**
  - Checkpoint every 2 steps: 49 KB, +1 forward per step pair.
  - 8-bit checkpoints, if the `a8g16` run passes: 49 KB.

## 3. Global-norm clipping

- The optimizer unit keeps two 48-bit sum-of-squares accumulators (world model, V). Each g is squared
  and added as it is written to the gradient buffer (block FP: square the mantissa, shift by 2 × exponent).
- Clip factor c = min(1, C/‖g‖), one exact square root per update, rounded to 16 bits.
  **Corrected 2026-12-10:** c is applied to g *before* the AdamW moments (g ← srnd(g·c), always, even when c = 1),
  as software does. Folding c into α (the earlier text) changes what m and √v see, which is a different, untested
  algorithm. Cost: one 16-bit multiply per gradient element as it is read from the gradient buffer.
- Grouped passes: the backward RNG stream (stream 3 in the golden model) must be reset to the same counter at the
  start of every pass. Otherwise the stochastic rounding differs between passes and the results aren't identical.

## 4. AdamW scalars

Kept in the config/scalar register file, one set per optimizer (world model, V):
- β1^t and β2^t as 32-bit fixed-point registers, each multiplied by β once per update.
- Once per update, the SFU computes α_t = lr · √(1−β2^t) / (1−β1^t) (no c, see §3). After about 7K updates,
  1−β2^t ≈ 1, so the register can saturate.
- Per weight: w ← w − lr·wd·w − α_t · m · 2^(−log√v). The log8 code gives the divide as a shift by its
  integer part plus a 16-entry table for its 4 fractional bits.
- ε is dropped. log8 clamps √v at (tensor max) / 2^16, so it is never 0. This is why lin8 failed and log8 doesn't.
- Per tensor (≈30 tensors): power-of-two exponents for w, m and the √v top code. That's a few hundred bytes.

## 5. Normalizers

- **Observation normalizer.** Software computes per-dim μ, σ once from the random seed episodes, then freezes them.
  On chip: 2 × Dobs INT16 registers (offset, 1/σ), written by the host with `LOAD`, applied in the
  input stage. The host holds the replay, so it computes the statistics too. Actions use fixed
  scaling (μ=0, σ=0.6), so the scaling can be folded into the action-projection weights.
- **Latent normalizer for V (zstat).** Per-dim μ, σ over latents, EMA-blended 0.05 per episode.
  On chip: per-dim Σz and Σz² accumulators (128 × 2 × 32 bit) fed while V-training reads the checkpoints.
  At episode end: μ, σ via SFU rsqrt, then lerp into 128 × 2 INT16 registers (offset, 1/σ). ≈1.5 KB total.
  The first episode copies instead of lerping, as in software.

## 6. Storage impact

| Item | Before | After |
|---|---:|---:|
| Gradient buffer (option B, G=4, 16-bit) | 0 (missing) | +100 KB |
| V gradient buffer (17K × 2 B) | 0 (missing) | +34 KB |
| Normalizer and scalar registers | ≈1 KB | ≈2.5 KB |
| **Total (host-adam8)** | ≈905 KB (≈1.03 MB measured) | **≈1.04 MB (≈1.16 MB measured)** |

The chip goes over the 1 MB line by 4–16%. To bring it back:
- 8-bit checkpoints (−49 KB, if `a8g16` passes);
- G=6 groups (buffer ≈66 KB, −34 KB, more compute);
- factored √v (−160 KB, needs a software test).

## Tests needed in software

1. Stale-norm clipping (previous update's ‖g‖) vs true global norm, on the r4b + adamq log8 setup.
2. 16-bit block-FP gradient accumulation (per-row exponent) vs fp32.
3. Optional: per-group clipping.

## 7. Update: learning between episodes, planner on chip (user decisions 2026-12-10)

Training no longer runs alongside the planner, so its cost becomes a **pause between episodes**,
not a share of the real-time budget. That changes the clipping choice in §1:
- **Exact global norm (2G passes) is now the default.** It needs no algorithm change; it only makes the pause longer.
  The stale-norm and per-group clipping tests are no longer needed.
- The 16-bit block-FP gradient accumulation goes into the bit-exact golden model instead of another software run.

Pause per episode (125 updates, batch 8 × 48 steps, ≈0.21 GMAC per single-pass update, V training ≈+10%;
128 MACs at 25.6 GMAC/s peak, BPTT utilization assumed 50–100%):

| Gradient scheme | SRAM for gradients | GMAC per episode | Pause |
|---|---:|---:|---:|
| A: full 16-bit buffer, 1 pass | ≈428 KB | ≈29 | ≈1–2 s |
| B, G=4, stale norm (G passes) | ≈134 KB | ≈87 | ≈3.5–7 s |
| **B, G=4, exact norm (2G passes)** | ≈134 KB | ≈174 | **≈7–14 s** |

These are estimates. Real BPTT utilization comes from the golden model / microcode schedule.
If the pause is too long: 32 weight lanes × 8 (256 MACs) halves it for ≈+1 mm² of logic plus wider weight-SRAM ports.
