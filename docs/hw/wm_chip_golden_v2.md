# WM-chip v2: bit-exact golden model (2026-12-10)

The golden model defines the chip's arithmetic on integers. RTL is verified against it bit for bit. Where this
document and the code disagree, the code is the reference:

| File | Contents |
|---|---|
| `neurons/hw/golden.py` | number formats, primitives, RNG, LUTs, world model (inference), MPPI planner |
| `neurons/hw/golden_train.py` | TRAIN step: BPTT, gradient buffers, clipping, AdamW, V head, V target, latent normalizer |
| `scripts/hw_golden_eval.py` | golden model as the controller (OBSERVE / PLAN / commit) on a trained checkpoint |
| `scripts/hw_golden_gradcheck.py` | golden integer gradients vs float autograd, same weights and batch |
| `scripts/hw_golden_train.py` | from-scratch RL with the golden model (acting + between-episode training) |

Algorithm: [wm_chip_algorithm_v2.md](wm_chip_algorithm_v2.md). Training datapath: [training_datapath_v2.md](training_datapath_v2.md).

The code runs on torch int64 tensors. Matrix products are evaluated in float64 on integer operands, which is exact
because every sum stays below 2^53; the chip's 40-bit accumulator bound is checked (no saturation seen in any run).
CUDA-graph replay is used for speed and gives bit-identical results to eager execution (tested).

## 1. Number formats

| Name | Representation | Used for |
|---|---|---|
| BV(b) | b-bit signed mantissas, one power-of-two exponent per vector: value = m · 2^e | activations, GRU state, deltas, gradients rows |
| QTensor | INT16 mantissas, one exponent per tensor | weights, biases, V target, observation normalizer |
| Q14 | int, value · 2^14 | actions, plan mean, plan std |
| Q16 | int, value · 2^16 | rewards, returns, V in the planner |
| Q12 | int, value · 2^12 | LUT inputs, softmax argument, latent normalizer registers (μ_z, σ_z) |
| log8 | 8-bit code c, per-tensor top T: log2(s)·16 = T − c | AdamW √v |

Widths: weights 16, GRU state/gates 16 (`S_BITS`), MLP activations 8 (`A_BITS`), deltas and gradient buffers 16
(`G_BITS`), AdamW m 8, accumulator 40.

## 2. Primitives

- **rshift_round(x, s)** = (x + 2^(s−1)) >> s (arithmetic shift, round half up); s clamped to [0, 62].
- **shift(x, k)** = x << k for k ≥ 0, rshift_round(x, −k) otherwise.
- **srshift(x, k)** (stochastic) = (x + r) >> k, with r = 32 random bits aligned to the top of the k dropped bits
  (r = u32 >> (32−k) for k ≤ 32, u32 << (k−32) otherwise); k ≥ 62 gives 0. One u32 per element, row-major.
- **requant(m, e, b, rng?)**: s = max(0, bitlen(max|m| over the vector) − (b−1)); m' = rshift_round(m, s) or
  srshift(m, s); saturate to ±(2^(b−1)−1); e' = e + s. Values are never shifted left.
- **align(a, b)**: e_r = max(min(e_a, e_b), max(e_a, e_b) − 30, top − 60), top = max over operands of
  (e + bitlen(max|m|)); both operands shifted to e_r with `shift`.
- **add / sub**: align, then add exactly; optionally requant. **mul**: m_a·m_b, e_a + e_b (exact).
- **concat**: all parts aligned to e_r = max(min e, max e − 30, top − 60), then requant.
- **to_fixed(v, F)** = shift(m, e + F).
- **isqrt** = floor(√v), exact.

## 3. Random numbers

Counter-based hash, one generator per stream:
```
hash32(x): x ^= x>>16; x *= 0x7feb352d; x ^= x>>15; x *= 0x846ca68b; x ^= x>>16     (all mod 2^32)
base    = hash32((seed · 0x9E3779B1 + stream) mod 2^32)
draw i of a call = hash32(base + ctr + i);  ctr += numel after each call (mod 2^32)
```
**Multiply-free option for streams 3–4** (`CFG["arx_streams"] = (3, 4)`, under test 2026-12-10, proposed by the
hardware session: hash32 needs 2 32×32 multiplies per draw and mode G needs 16 draws per cycle):
```
arx32(x): L = x >> 16, R = x & 0xFFFF;  6 rounds:  L = (rotr16(L,7) + R mod 2^16) ^ k_i;  R = rotl16(R,2) ^ L
          output (L << 16) | R          k_i = hash32(base + 1 + i) & 0xFFFF  (6 fixed 16-bit key registers per stream)
draw i of a call = arx32(ctr + i)
```
6 rounds is the minimum that matches hash32 on 4M consecutive draws (top-8-bit χ², neighbour-pair χ², lag
correlations ≤ 0.001); 4 rounds leaves a 0.09 lag-1 correlation, 5 rounds a non-uniform neighbour pair distribution.
Streams 1–2 keep hash32.

Streams: 1 = planner noise ε, 2 = elite pick, 3 = backward deltas and gradient-buffer rounding, 4 = optimizer
(gradient clip rounding, m, log8 code, weights, V target). Draw order is the order of operations in the code,
row-major within a call. **Grouped backward passes** (training_datapath_v2 §1 option B) must restore the stream-3
counter at the start of every pass; the weight values are then identical to a single pass with a full buffer.

## 4. Linear layer

```
xq  = requant(x, in_bits)                     (nearest)
acc = Σ W.m · xq.m                            exact,  e_acc = e_x + e_W
e_r = max(e_acc, e_b − 23)
m   = shift(acc, e_acc − e_r) + shift(b.m, e_b − e_r),  saturated to 40 bits
y   = requant(m, e_r, out_bits)               (nearest)
```
in/out bits: 8 for every MLP Linear; 16/16 for the GRU's W_ih and W_hh. act_proj input = the Q14 action
rounded to 8 bits; the fixed action scaling (1/0.6) is folded into act_proj's weights at load time.

## 5. Tables

| Table | Entries | Contents |
|---|---|---|
| TANH_T | 33 | round(tanh(−4 + 0.25k) · 2^14), k = 0..32 |
| E2_T | 65 | round(2^(j/64) · 2^15) |
| P8 | 8 | round(2^(j/8) · 2^15) |
| N16 | 16 | round(2^(−j/16) · 2^15) |
| LG64 | 64 | round(log2(1 + f/64) · 2^8) |

**tanh(x · 2^p)**: x_q = shift(m, e + 12 + p) (|m| pre-clamped to 2^20 when the shift is left); clamp to ±4·2^12;
u = x_q + 4·2^12; i = min(u >> 10, 31); f = u − (i << 10); y = T[i] + rshift_round((T[i+1] − T[i])·f, 10) (Q14).
Slope for backward = (T[i+1] − T[i]) · 4 (Q14 per unit input), 0 if |x_q| ≥ 4·2^12.
**sigmoid(x)** = (2^14 + tanh(x/2)) at e = −15 (p = −1). Its slope = tanh slope / 4.

**exp(z), z ≤ 0 in Q12** → Q15: y = rshift_round(z · round(log2 e · 2^14), 14); k = floor(y / 4096); f = y − 4096k;
v = E2[f >> 6] + rshift_round((E2[(f>>6)+1] − E2[f>>6]) · (f & 63), 6); result = rshift_round(v, −k).

## 6. World model (inference)

- **norm_obs(o)**: host sends o as BV16 (per-vector exponent, round half up). õ = requant((o − μ) · (1/σ), 16);
  μ and 1/σ are QTensor registers loaded by the host.
- **evolve(x, a)**: u = ReLU(act(a)); gi = W_ih u + b_ih, gh = W_hh x + b_hh (16-bit);
  r = σ(gi_r + gh_r), z = σ(gi_z + gh_z) (exact aligned sums into the LUT), n = tanh(gi_n + r·gh_n);
  x' = requant((2^15 − z)·n + z·x, 16).
- **predict(x)** = dec1(ReLU(dec0(x))). **reward(x)** = rew1(ReLU(rew0(x))).
- **assimilate(x, õ)** (visible): e = requant(õ − p, 16) with p = predict(x); h = concat([x, õ, e, 1], 8);
  x' = requant(x + upd2(ReLU(upd1(ReLU(upd0(h))))), 16). Masked steps are the identity.
- **value(x)**: z_n = (to_fixed(x, 12) − μ_z) · round(2^32 / σ_z) at e = −32 (μ_z, σ_z: Q12 registers);
  V = v1(ReLU(v0(z_n))).

## 6b. External actor-critic commands (io spec §5.5–5.6)

- **heads(x)**: r̂ = to_fixed(reward(x), 16); V = clamp(to_fixed(value(x), 16), 0, r_max·2^16). V is in per-step
  reward units, as the V head is trained (target (1−γ)·Σγ^k r + γ^n V_tgt); the planner's horizon term multiplies
  it by round(γ^H/(1−γ)·2^8) >> 8. Return units = V · 1/(1−γ) = V · 100 exactly at γ = 0.99, left to the host.
- **IMAGINE**(x0 [n] BV16, a [n][H][A] Q14): per step x = evolve(x, a_h); out r̂_h, V_h (and x if RET_LATENTS).
  Lanes are independent (per-lane exponents). Reproduces the planner's per-sample returns exactly (tested).
- **ENCODE**(windows, T, x0 = 0 or live x): per step x = assimilate(x, õ_t); z_t = x; x = evolve(x, a_t); heads
  of the post-evolve state if RET_HEADS. Equals the planner's carried state for the same inputs (tested) and
  TRAIN's forward pass with every step visible. No RNG, no state change (state snapshots identical).

## 7. Planner (MPPI, H = 8, 3 iterations)

```
mean ← mean shifted one step (last repeated);  std ← 2^14
per iteration:
  ε (Q12)     = rshift_round((Σ_{4} (u32 & 4095) − 8190) · round(√3·2^14), 14)          (Irwin–Hall(4), N×H×A×4 draws)
  acts (Q14)  = clamp(mean + rshift_round(std · ε, 12), ±2^14);  acts[0] = clamp(mean)
  R (Q16)     = Σ_h rshift_round(round(γ^h·2^16) · to_fixed(reward(x_h), 16), 16)
                + rshift_round(clamp(to_fixed(value(x_H), 16), 0, r_max·2^16) · round(γ^H/(1−γ)·2^8), 8)
  top E       = first E of a stable descending sort of R (E = min(64, max(2, N/4)), a power of two)
  μ_R = rshift_round(Σ R_top, log2 E);  var = (Σ (R_top − μ_R)² + (E−1)//2) // (E−1);  sd = max(isqrt(var), 1)
  z (Q12)     = −floor(((R_max − R_i) << 11 + sd//2) / sd)          (τ = 0.5), clamped ≥ −16·2^12
  w (Q15)     = exp(z);  S = Σ w;  w_n (Q16) = rshift_round(w · ((2^40 + S//2) // S), 24)
  mean        = rshift_round(Σ w_n · acts_top, 16)
  std         = max(isqrt(rshift_round(Σ w_n · (acts_top − mean)², 16)), round(0.05·2^14))
action: evaluation mean[0];  training: k = #{cumsum(w) ≤ (u32 · S) >> 32}, action = acts_top[k, 0]
```
Filtering is incremental: OBSERVE assimilates into the carried state; commit evolves it with the executed action.

## 8. TRAIN step (8 windows × 49 steps, blind span [b0, b0+24))

**Forward** as in §6 over t = 0..47, keeping every rounded layer input (the backward operands), ReLU outputs, LUT
slopes and gate values. z_t = state after assimilate. predict(x⁻_t) is computed once and used both for the loss
against õ_{t+1} and for e_{t+1}; predict(0) feeds e_0.

**Loss gradients** (constants are 16-bit config values, round half up):
- prediction: δp_t = srnd((p_t − õ_{t+1}) · c_t), c_t = 2w_t / (15 · Σw · 8), w_t = 2.5 on [b0−1, b0+23);
- reward: δr̂_t = srnd((r̂_t − r_t) · 2/(8·48));
- soft LN — **removed from the design (2026-12-10, user decision; confirming run gap13_noln)**. Default
  `soft_ln=0` skips it entirely (no LN, no random draws). Kept in the code for reference only:
  δx⁺_t += srnd((x⁺_t − LN(x⁺_t)) · 0.03·2/(48·8·128)), with LN in Q12:
  μ = rshift_round(Σm, 7), var = rshift_round(Σ(m−μ)², 7), σ' = isqrt((var + round(1e-5·2^(−2e))) << 16),
  LN = rshift_round((m − μ) · ((2^40 + σ'/2) // σ'), 20).

srnd = requant to 16 bits, stochastic (stream 3). Every delta below is rounded the same way after each operation.

**Backward** (reverse time): ReLU masks from the forward outputs; Linear: δx = srnd(W^T δy) with e = e_δ + e_W;
GRU: δn = δh'(1−z), δz = δh'(h − n), δh = δh'·z + W_hh^T δgh, δa_n = δn·tanh', δgh_n = δa_n·r, δr = δa_n·gh_n,
δa_z = δz·σ', δa_r = δr·σ', δgi = [δa_r, δa_z, δa_n], δgh = [δa_r, δa_z, δgh_n] (concat, stochastic);
assimilate: δx_in = δx⁺ + δh0[x part], δp_{t−1} gets −δh0[e part].

**Weight gradients**: per step and layer, lanes aligned to e_r = max_b(e_δ,b + e_x,b) − 4 by pre-shifting each lane's
δ (shift by e_δ,b + e_x,b − e_r), then Σ_b δ'_b ⊗ x_b exactly; the bias uses Σ_b shift(δ_b, e_δ,b − (max e_δ − 4)).
The step contribution is added to the gradient buffer row by row (align + add + srnd). Buffers start at m = 0,
e = −2^20. One exponent per row (a bias is one row).
**Block option** (`CFG["gbuf_block"] = 16`, under test 2026-12-10): one exponent per 16-element block of a row
(aligned to the 16-weight tiles), each block rounded on its own. Rows are zero-padded to a multiple of 16; padding
lanes take part in rounding and consume random draws. The clip norm sums per block (exponent 2e_block); the
optimizer re-rounds g·c per block.

**V head**: pairs t ∈ [16, 42]: y = rshift_round(rs · round((1−γ)·2^16), 16) + rshift_round(clamp(V_tgt(z_{t+5}), 0,
r_max) · round(γ^5·2^16), 16), rs = Σ_k rshift_round(round(γ^k·2^16) · r_{t+k}, 16); δv = srnd((v − y) · 2/216).

## 9. Optimizer (once per TRAIN step, per group: world model + reward head; V)

1. **Clip factor** (host/SFU, exact): per row S = Σ m² at exponent 2e; E_c = max(2e + bitlen(S)) − 47;
   tot = Σ shift(S, 2e − E_c) (made even-exponent); ‖g‖ = isqrt(tot << 32) · 2^(E_c/2 − 16);
   c = min(1, C/‖g‖) (C = 1 world model, 10 V), rounded to 16 bits. **Applied to g before the moments**
   (g ← srnd(g · c), always, even when c = 1), as in software. This differs from training_datapath_v2 §4, which
   folds c into α: folding changes what m and v see and is a different algorithm.
2. **α_t** (exact, rounded to 16 bits): β^t registers p ← rshift_round(p · round(β·2^32), 32) from 2^32;
   α = lr · isqrt((2^32 − p2) << 32)/2^32 / ((2^32 − p1)/2^32). No ε (log8 never encodes 0).
3. **m** = per-tensor INT8 (stochastic) of β1·m + (1−β1)·g, β1 = round(0.9·2^16).
4. **√v**: v = β2·v + (1−β2)·g², β2 = round(0.999·2^24); v decoded from log8 with P8 (2^(L/8), L = 2(T−c));
   first update uses v = (1−β2)·g². Encode: k = bitlen − 1, f6 = the 6 bits below the leading one,
   L_v = (e + k)·256 + LG64[f6]; L_s = (L_v + (u32 >> 27)) >> 5 (stochastic); T = max L_s over nonzero entries;
   c = clamp(T − L_s, 0, 255) (255 where v = 0).
5. **Weights**: w ← w − α · m · 2^(−(L_s >> 4)) · N16[L_s & 15] (− lr·wd·w for the world model, lr·wd as a
   16-bit constant); exact aligned sums, then per-tensor INT16 (stochastic): E = max(e + bitlen) − 15.
6. **V target**: θ_t ← θ_t + (θ − θ_t)·328 · 2^−16 (τ ≈ 0.005), the sum formed exactly with aligned exponents,
   then per-tensor INT16 (stochastic).
7. **Latent normalizer** (Q12, z clamped to ±2^19): μ = (Σz + N/2) // N, var = (Σ(z−μ)² + (N−1)/2) // (N−1),
   σ = isqrt(var) + 4; copied on update 1, then on every 20th update μ_z += rshift_round((μ − μ_z) · 3277, 16)
   (σ_z the same, min 1).

## 10. Validation (walker stand, seed 0)

| Check | Result |
|---|---|
| Gradients vs float autograd (same weights and batch), all 20 WM tensors | cosine 0.980–1.000, norm ratio 0.96–1.01 |
| Losses vs float | obs 0.3548 vs 0.3541, reward 0.01213 vs 0.01212, aux equal |
| Latent state vs float model over a 250-step episode | 2–5% relative error; reward and value correlation 0.999 |
| Acting with the float-trained checkpoint, 10 episodes, 128×3 | golden 192 ± 18 vs float simulation 193 ± 25 |
| 64×3 evaluation / training-mode elite pick | 185 ± 14 / 209 ± 14 (float 182 ± 22) |
| CUDA-graph vs eager | bit-identical weights, AdamW state, registers and actions over 45 updates |
| Accumulator saturation | none |
| Gradients with ARX streams 3–4 and/or 16-element gradient blocks | cosines unchanged to 3–4 digits (all 20 tensors) |
| From-scratch RL with the golden model (with soft LN, started before it was dropped) | see `outputs/wm_chip_v2/golden_train_seed0.json` |

## 11. Choices made for the golden model (not in the float simulation)

- Gaussian planner noise is Irwin–Hall(4) (bounded at ±2√3); the elite pick uses an inverse-CDF on the weights
  instead of Gumbel-argmax (same distribution).
- Incremental filtering (carried state) instead of re-filtering a 32-step window.
- τ (V target) is 328/2^16; β1, β2, γ powers and other constants are rounded as listed.
- Gradient clipping is applied to g (as in software), not folded into α.
- Observations arrive from the host as 16-bit block FP; rewards as Q16; actions as Q14.

Not modeled: timing, SRAM layout and banking, grouped-pass scheduling (values unaffected given §3), host interface.

## 12. Test vectors

`scripts/hw_golden_vectors.py [--arx] [--gblock 16] --tag <t>` writes `outputs/wm_chip_v2/vectors<t>/`: a fixed
sequence OBSERVE / PLAN (training mode) / COMMIT ×3, PLAN (eval), TRAIN (fresh AdamW), TRAIN (steady), OBSERVE,
PLAN (eval), from the gap12_s16_full checkpoint. Per command: `NN_<cmd>.jsonl` (one record per rounding point,
Linear accumulator, LUT call, isqrt, RNG call; with scope path — inside TRAIN the second element is the phase and
time step: in, fwd[t=..], bwd[t=..], V, opt, vtarget, zstat (the clip factor and α_t are exact scalar
computations with no records; their 16-bit results appear as constants in the opt requant inputs), bits, stochastic flag, RNG stream/counter/count),
`NN_<cmd>.npz` (the arrays, int64), and full state snapshots before/after (`_state_pre/_post.npz`: weights, AdamW,
gradient buffers, registers, β^t, RNG counters, planner state). `config.json`: formats, RNG bases and ARX keys,
tables, command inputs. Recording does not change results (checked against an unhooked run). Current sets:
`vectors_base` (hash32, row exponents) and `vectors_arx_gb16` (both proposals; the RTL target; also has
14_IMAGINE and 15_ENCODE with `_io.npz` holding inputs and outputs).
