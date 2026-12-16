# WM-chip algorithm spec v1 (draft)

> **Superseded (2026-12-09):** the world model is now a flat GRU for an RL chip; see [storage_v2.md](storage_v2.md) and [wm_chip_experiments_v2.md](wm_chip_experiments_v2.md). This slot-based spec is kept for reference.

Status: **draft, not frozen.** Freeze after the experiments in
[wm_chip_experiments_v1.md](wm_chip_experiments_v1.md) pass. Once frozen, this
document is the contract between the software reference model and the RTL.

## 0. Scope

A slot-structured, action-conditioned world model that **learns online on the chip**
and is **ready for RL** (Dreamer-style imagination). The policy and critic are **not**
on this chip. They run on the host and read the latent from the chip.

| In scope | Out of scope (v1) |
|---|---|
| Slot-GRU dynamics + edge net + global slot | Pixel encoder (off-chip: host supplies per-slot features) |
| Observation, reward, continue prediction | Actor / critic |
| Online learning (truncated BPTT, SGD-momentum) | Replay buffer (host-side if needed) |
| Imagination rollouts, state snapshot/restore | Stochastic/categorical latents (hook only, §9) |

Fixed decisions so far: on-chip learning, GRU cell, soft layer norm (loss only), ReLU.

## 1. Shapes (all multiples of 8)

| Symbol | Value | Meaning |
|---|---:|---|
| `Kmax` | 4 | max slots; `slot_valid[K]` register masks unused slots |
| `E` | 12 | directed edges `i≠j` among 4 slots |
| `ds` | 48 | slot state width |
| `dg` | 32 | global slot width |
| `da` | 8 | action width (zero-padded) |
| `do` | 16 | per-slot observation width; `o[0:2]` is **position** by convention |
| `dr` | 8 | edge relative features: `dp(2), dist²(1)`, zero pad (5) |
| `dm` | 32 | edge message width |
| `H` | 96 | slot MLP hidden |
| `He, Hg, Hr` | 64 | edge / global-encoder / reward hidden |
| `Hd` | 32 | decoder hidden |

## 2. State

```
x[k]  ∈ R^ds   k=0..Kmax-1   per-slot state
g     ∈ R^dg                 global slot (hidden context, e.g. wind / masses)
```
Latent exposed to the host is `z = [x[0..Kmax-1], g]` (224 words).

## 3. Per-frame computation

Frame-time convention: at frame `t`, the host gives `a_{t-1}` (the action just taken)
and the result of that action, `o_t, vis_t, r_t, c_t` (`c = 1 − done`).

```
# 1. EVOLVE (prior), using a_{t-1}
p[k]     = D(x[k])[0:2]                                  # decoded position
for edge (i<-j):  dp = p[j]-p[i];  d2 = dp·dp
    m_ij = Edge([x[i], x[j], dp, d2, 0…])               # 104 -> 64 -> 64 -> 32
msg[i]   = Σ_j valid[j] · m_ij
u[k]     = In([g, msg[k], a_{t-1}])                      # 72 -> 96 -> 96
x⁻[k]    = GRU(u[k], x[k])                               # standard GRUCell, in 96, hidden 48
g⁻       = g                                             # global slot is constant in evolve

# 2. PREDICT from the prior
ô[k]     = D(x⁻[k])                                      # 48 -> 32 -> 16
(r̂, ĉ_logit) = R([g⁻, mean_k valid·x⁻[k]])             # 80 -> 64 -> 2

# 3. ASSIMILATE (posterior), only where vis[k]=1
e[k]     = vis[k] · (o[k] − ô[k])
h[k]     = Gobs([x⁻[k], g⁻, o[k], e[k]])                 # 112 -> 64
g⁺       = g⁻ + any_vis · Gout( Σ_k vis[k]·h[k] / n_vis )   # 64 -> 32; 1/n_vis from 4-entry LUT
x⁺[k]    = x⁻[k] + vis[k] · Sobs([x⁻[k], g⁺, o[k], e[k]])   # 112 -> 96 -> 96 -> 48

# 4. OUTPUT latent z_t = [x⁺, g⁺]; host computes a_t
```

- All MLP hidden activations are **ReLU**. Output layers are linear.
- The last layer of `Sobs` and of `Gout` is initialised small (gain ≈ 0.15), as in the prototype.
- **Edge distance uses `dist²`, not `sqrt`.** Validated in E1.
- `valid[k]` masks edges and pooling for absent slots.
- When the host asserts `done_t`, the state resets: `x, g ← 0`.

Weight sharing: `D, Edge, In, GRU, Gobs, Sobs` are shared across slots and edges. `Gout, R` run once per frame.

## 4. Losses (only used when learning is enabled)

```
L_t = w_o · Σ_k vis[k]·valid[k] · ||ô[k] − o[k]||² / do        # observation (prior)
    + w_r · (r̂ − r_t)²                                          # host sends symlog(r) already
    + w_c · BCE(σ(ĉ_logit), c_t)
    + λ_ln · [ Σ_k ||x⁺[k] − sg(LN(x⁺[k]))||² / ds + ||g⁺ − sg(LN(g⁺))||² / dg ]   # soft LN
```
- `sg` means stop-gradient. The soft-LN gradient is `2λ/d·(x − LN(x))`. LayerNorm is computed forward only (mean, var, rsqrt) and is never backpropagated through.
- The host applies symlog to the reward, so the chip needs no `log`.
- The BCE gradient is `σ(logit) − c`.
- The loss weights `w_*` and `λ_ln` are powers of two (shifts). Default: `w_o=1, w_r=1, w_c=1/2, λ_ln=1/32`.

## 5. Learning rule: online truncated BPTT, window T

- Frames are grouped into **non-overlapping windows of T frames**. Default `T=16`.
- At each window boundary the gradient is truncated, and the state flows forward unchanged.
- Within a window, the backward pass runs `t = T…1`.
- **Checkpointing:** only the per-frame *inputs* are stored: `x⁺_{t-1}, g⁺_{t-1}, o_t, vis_t, a_{t-1}, r_t, c_t`. That is about 300 words per frame, 9.4 KB at T=16. Each frame's activations are recomputed during its backward step, so the cost is 4× forward per learned frame (forward, recompute, input grad, weight grad).
- **Optimizer:** SGD-momentum, with the gradient accumulated directly into the momentum buffer, so there is no separate gradient buffer:
  ```
  window start:   m ← β·m
  each frame:     m += (1−β)·∂L_t/∂W          (accumulated across slots/edges in registers, one RMW per weight per frame)
  window end:     W ← W − η·m
  ```
  Defaults: `β = 1 − 2^-4`, `η = mantissa·2^-shift` (register).
- **Gradient clipping:** elementwise, clipping `|∂L/∂W|` at a register value. No norm, so no sqrt or division.
- `learn_enable = 0` gives pure inference. Learning can be turned off per module (for example, freeze `D` and train only the heads) using a per-layer mask register.

## 6. Numerics (default, validated in E4)

| Quantity | Format |
|---|---|
| Weights, momentum | INT16, per-tensor power-of-two scale |
| Activations, states, errors, gradients | INT16, per-tensor power-of-two scale (register) |
| Accumulators | 40-bit, saturate on writeback |
| Weight/momentum update | stochastic rounding (LFSR) |
| sigmoid, tanh | piecewise-linear LUT, 16–32 segments |
| rsqrt (LN) | LUT + 1 Newton step |
| 1/n_vis | 4-entry LUT |

## 7. Host interface (commands)

| Command | Effect |
|---|---|
| `LOAD_W / READ_W` | load or read weights and momentum (initial weights, pretrained init, checkpoints) |
| `CONFIG` | `slot_valid`, `T`, `η`, `β`, loss shifts, clip, scales, `learn_enable`, layer mask |
| `RESET` | `x, g ← 0` |
| `OBSERVE(a_{t-1}, o_t, vis_t, r_t, c_t)` | frame steps 1–4; on window end, backward + update if learning is enabled |
| `READ_LATENT` | returns `z_t` (224 words) and `(r̂, ĉ)` |
| `SNAPSHOT(n) / RESTORE(n)` | save or load `(x, g)` to bank `n`, with 4 banks |
| `IMAGINE(a)` | evolve + predict only (no assimilation, no learning), using a host-supplied action; returns `z⁻, ô, r̂, ĉ` |

A Dreamer-style imagination rollout is `SNAPSHOT → IMAGINE × H → RESTORE`.
Imagination never changes the learning window or the momentum.

## 8. Workload budget (computed by `budget.py`, model as specified above)

| Item | Value |
|---|---:|
| Parameters | 91,842 |
| Forward MACs per frame (Kmax=4) | 443,520 (edge net is 35%) |
| Learned-frame MACs (≈4× forward) | ≈1.77 M |
| Weight SRAM (INT16) | 179 KB |
| Momentum SRAM (INT16) | 179 KB |
| BPTT checkpoint (T=16) + one-frame recompute scratch | ≈9 KB + ≈15 KB |
| Snapshot banks | ≈2 KB |
| **Total on-chip memory** | **≈385 KB** |

Throughput at 200 MHz with 32 MACs at 70% utilisation: about 2,500 learned frames/s, about 10,000 imagined frames/s.

Storing the full activations instead of checkpointing would take 232 KB at T=16. Checkpointing is therefore mandatory.

**Main hardware risk: SRAM area.** It is dominated by weights plus momentum.
Fallbacks, in order: INT8 momentum, then momentum-free SGD, then narrower `H`.

## 9. Hooks reserved for v2 (not implemented in v1)

- Stochastic categorical latent per slot: a softmax plus RNG sampling in the special-function unit, plus a KL loss.
- An evolving global slot (GRU on `g`).
- On-chip actor/critic: the same engine running another microcode program.
- An external memory port for an on-chip replay buffer.
