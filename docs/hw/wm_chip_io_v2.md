# WM-chip v2: IO specification (draft 1, 2026-12-10)

How the outside world talks to the chip. Data formats follow the golden model (`neurons/hw/golden.py`) exactly.
The host performs every float → integer conversion before sending.
Architecture context: [wm_chip_arch_v2.md](wm_chip_arch_v2.md) §11 (command FSM, programs).

**Status: draft 2. The user's decisions are in §9.**

## 1. Boundary

The final target is an **ASIC macro** that a larger SoC instantiates, so the native interface is an on-chip bus,
not pins. 

```
           ┌──────────────────────────── SoC ──────────────────────────┐
 host ◄──► │  bus master ◄──► [ AXI4-Lite slave ] WM macro            │
           │                  irq ◄──────────────────────               │
           └───────────────────────────────────────────────────────────┘
```

**Macro ports** (bus = AXI4-Lite, user decision 2026-12-10):

| Port | Width | Notes |
|---|---:|---|
| `clk` | 1 | 200 MHz core clock, supplied by the SoC |
| `rst_n` | 1 | asynchronous assert, synchronous deassert |
| AXI4-Lite slave | 32-bit data, 12-bit address | register-mapped (§2); FIFO_IN stalls via WREADY when full, FIFO_OUT via RVALID when empty |
| `irq` | 1 | level, active high; cleared by writing IRQ_STAT |
| `scan_en`, `scan_in[k]`, `scan_out[k]` | 1 + 2k | DFT scan chains |
| SRAM BIST / test mode | few | from the SRAM compiler's BIST wrapper |

No test chip is planned (§9). The deliverable is the macro.

## 2. Register map (32-bit, word-addressed, offsets in bytes)

| Offset | Name | Access | Fields |
|---|---|---|---|
| 0x000 | ID | R | `0x574D0002` ("WM", version 2) |
| 0x004 | CFG_INFO | R | d=128, Dobs=15, A=6, N_max=128, G (gradient groups) |
| 0x008 | CTRL | W | bit0 SOFT_RESET, bit1 ABORT |
| 0x00C | STATUS | R | bit0 BUSY, bit1 DONE, bits 4–7 ERR code, bits 8–9 STAGE_FREE[1:0], bits 16–23 current opcode |
| 0x010 | CMD | W | opcode [7:0], arg0 [15:8], arg1 [31:16]; a write starts the command (FSM Decode) |
| 0x014 | IRQ_EN | RW | bit0 DONE, bit1 ERR, bit2 STAGE_FREE |
| 0x018 | IRQ_STAT | R/W1C | same bits |
| 0x01C | FIFO_IN_LEVEL | R | free words in the input FIFO |
| 0x020 | FIFO_OUT_LEVEL | R | words waiting in the output FIFO |
| 0x040 | FIFO_IN | W | payload words, host → chip |
| 0x044 | FIFO_OUT | R | result words, chip → host |
| 0x100–0x1FF | CONFIG | RW | algorithm constants (§6), writable only when idle |

FIFOs are 64 × 32-bit, little-endian; payloads are packed into 32-bit words, low byte first.
Flow control: AXI4-Lite handshakes. A write to a full FIFO_IN waits on WREADY, and a read from an empty FIFO_OUT
waits on RVALID. FIFO_IN_LEVEL and FIFO_OUT_LEVEL let the host avoid stalls by polling. Bulk transfers (TRAIN batches, weights) go through the same FIFO; there is no separate bulk port.

## 3. Command protocol

1. Host writes any payload words to FIFO_IN (or streams them right after the command).
2. Host writes CMD. STATUS.BUSY = 1.
3. The chip runs the command's program. Result words appear in FIFO_OUT.
4. DONE (and `irq` if enabled). Host reads the results and clears IRQ_STAT.

**Busy rule:** while BUSY, the only command accepted is `LOAD_BATCH` into a free stage slot. Anything else sets
ERR = BUSY and is ignored.

**Error codes:** 0 OK, 1 BAD_OPCODE, 2 BAD_LENGTH, 3 BUSY, 4 BAD_TARGET (LOAD/READ id), 5 NOT_READY
(e.g. TRAIN with an empty slot), 6 ABORTED.

## 4. Commands

| Op | Name | arg0 / arg1 | Payload in | Result out |
|---:|---|---|---|---|
| 0x01 | `INIT` | – | – | – |
| 0x02 | `OBSERVE` | – | obs vector (§5.1): 34 B | – |
| 0x03 | `PLAN` | mode (0 eval, 1 train) / N (64 or 128) | – | 6 × int16 action, Q14 (12 B) |
| 0x04 | `COMMIT` | – | 6 × int16 action, Q14 (12 B) | – |
| 0x05 | `LOAD_BATCH` | slot (0/1) | TRAIN batch (§5.3): 18,428 B | – |
| 0x06 | `TRAIN` | slot (0/1) / b0 | – | 3 × int32 losses (obs, reward, V), Q16 (12 B) |
| 0x07 | `READ_LATENT` | – | – | 128 × int16 + int8 exponent (260 B with padding) |
| 0x08 | `LOAD` | target id (§5.4) | target data | – |
| 0x09 | `READ` | target id | – | target data |
| 0x0A | `SNAPSHOT` | slot (0–3) | – | – |
| 0x0B | `RESTORE` | slot (0–3) | – | – |
| 0x0C | `IMAGINE` | n (1–8) + flags / H_i (1–64) | start latents + action sequences (§5.5) | per step: r̂, V (+ latents if flagged) |
| 0x0D | `ENCODE` | slot (0/1) + flags / T (1–49) | – (reads the batch already in a stage slot) | per window and step: latent z_t (+ r̂, V if flagged) |

**External actor-critic** (added 2026-12-10, user decision): acting = `OBSERVE` → `READ_LATENT` → host actor → `COMMIT`.
Training the actor/critic: `IMAGINE` for imagined rollouts from host-chosen latents and actions, and `ENCODE`
to re-encode stored replay windows with the current world model, so stored latents never go stale.

**Typical control step:** `OBSERVE` → `PLAN` → (host applies the action) → `COMMIT`, about 60 B over the bus.
**Between episodes:** `LOAD_BATCH(0)`, then repeat {`TRAIN(k)`, `LOAD_BATCH(1−k)` while it runs} 125 times.
**Session start:** `INIT`, then `LOAD` the observation normalizer (from seed episodes), then optionally weights and state.

## 5. Payload layouts (little-endian)

**5.1 Observation (OBSERVE, 34 B):** 15 × int16 mantissa, then int8 exponent e, then 3 pad bytes.
Value = m · 2^e. Host conversion = golden `from_float(o, 16)`: one exponent for the vector,
mantissas round half up, |m| ≤ 2^15 − 1. The chip normalizes on board with the loaded μ, 1/σ.

**5.2 Action (PLAN out, COMMIT in, 12 B):** 6 × int16, Q14 (value · 2^14), clamped to ±2^14.

**5.3 TRAIN batch (LOAD_BATCH, 18,428 B):** 8 windows × 49 steps.

| Field | Type | Count | Bytes |
|---|---|---|---:|
| obs mantissas | int16 | [8][49][15] | 11,760 |
| obs exponents | int8 | [8][49] (one per window step) | 392 |
| actions | int16 Q14 | [8][49][6] | 4,704 |
| rewards | int32 Q16 | [8][49] | 1,568 |
| pad | | | 4 |

b0 (start of the blind span, 8–16) travels in TRAIN's arg1, so the host draws it.
Window selection and replay sampling are entirely on the host.

**5.5 IMAGINE (op 0x0C).** Rolls n ≤ 8 trajectories forward with **host-chosen actions**, one per batch lane.
- arg0 [3:0] = n; arg0 bit 4 = RET_LATENTS; arg0 bit 5 = START_FROM_X (use the live latent x for every
  lane instead of payload latents); arg1 = H_i (1–64).
- Payload in:
  - n start latents, 128 × int16 + int8 exponent + 3 pad (260 B each), omitted if START_FROM_X;
  - actions [n][H_i][6] int16 Q14.
  - The payload is written into stage slot 1 (max 8 × 260 + 8 × 64 × 12 = 8,224 B), so it must not be sent
    while a pending training batch sits in slot 1.
- Per step h = 1..H_i, for each lane: x ← evolve(x, a_h) (no observation, so assimilate is the identity, as in PLAN);
  r̂_h = to_fixed(reward(x), 16); V_h = the raw V head output, to_fixed(value(x), 16), clamped to [0, r_max·2^16]
  (Q16, **per-step reward units**, the units V is trained in). For return units the host multiplies by 1/(1−γ) (= 100 at γ = 0.99);
  the chip doesn't, which avoids an extra constant and rounding. Summing r̂_h and V with the planner's discounts reproduces
  PLAN's returns bit for bit (golden check).
- Result out:
  - [n][H_i] × (int32 r̂, int32 V), Q16;
  - then, if RET_LATENTS, [n][H_i] latents of 260 B each.
  - Max 4 KB, or 133 KB with latents.
- The live latent x and the plan are **not** changed. Time ≈ 8K cycles per step for all 8 lanes:
  ≈40 µs per step, ≈0.65 ms for H_i = 16.

**5.6 ENCODE (op 0x0D).** Filters stored windows with the current world model and returns their latents.
- Input: the batch already loaded with `LOAD_BATCH(slot)` (§5.3 layout; rewards ignored). arg0 bit 0 = slot;
  bit 1 = RET_HEADS; bits 2–3 = start (0: x = 0, as TRAIN does; 1: x = the live latent for every window);
  arg1 = T (1–49).
- All steps are visible (no blind span). Per step t = 0..T−1: x ← assimilate(x, o_t); z_t = x; x ← evolve(x, a_t).
  These are exactly TRAIN's forward-pass latents with every step visible.
- Result out:
  - [8][T] latents z_t, 260 B each (≈100 KB for T = 49);
  - if RET_HEADS, also [8][T] × (int32 r̂, int32 V) of the state after evolve (Q16; V in per-step units as in §5.5).
- No weights or live state change. Time ≈ forward pass only: ≈15K cycles per step for 8 windows, ≈3.7 ms for T = 49.
- Note: windows that start from x = 0 have poor latents for the first few steps (no history). Use T up to 49 and
  discard an early burn-in, as V training does (t ≥ 16).

**5.4 LOAD/READ targets:**

| Id | Target | Format |
|---:|---|---|
| 0x00–0x13 | world model + reward head tensors (20) | int8 exponent + int16 mantissas, row-major |
| 0x14–0x17 | V head tensors (4) | same |
| 0x18–0x1B | V target tensors (4) | same |
| 0x20 | observation normalizer μ, 1/σ | two QTensors of 15 |
| 0x21 | latent normalizer μ_z, σ_z | 2 × 128 int32, Q12 |
| 0x22 | latent state x | as READ_LATENT |
| 0x23 | plan mean | [8][6] int16 Q14 |
| 0x30–0x4B | AdamW state per tensor | m (int8 + exponent), log8 codes + T |
| 0x50 | optimizer scalars | β1^t, β2^t (uint32), update counter |
| 0x51 | RNG state | 4 × (base, counter) uint32 + ARX keys |
| 0x60 | microcode image + tables | 64-bit words, low word first; loaded once after reset |
| 0x7F | full state | all of the above in id order (≈1.2 MB): a checkpoint |

Tensor order and shapes follow `golden.py`: act, gru_ih, gru_hh (+ biases), dec0, dec1, upd0, upd1, upd2,
rew0, rew1, v0, v1. The fixed action scaling (1/0.6) is folded into act.w by the host before LOAD.

## 6. CONFIG registers (writable only when idle)

γ powers (Q16), r_max (Q16), lr, wd (16-bit), clip C for the world model and V, β1, β2, τ_target, the
latent-normalizer blend, planner temperature, std_init, std_min, horizon H, iterations, E_train/E_eval.
Reset values = the frozen spec. They exist so a different task (another r_max or Dobs ≤ 15 with zero padding)
needs no new silicon. Their exact fixed-point encodings are the golden model's constants.

## 7. Timing (200 MHz, estimates from the architecture spec)

| Command | Chip time | Bus bytes |
|---|---:|---:|
| OBSERVE | ≈50 µs | 34 |
| PLAN (train, N=64 / eval, N=128) | ≈8 / 17 ms | 12 |
| COMMIT | ≈35 µs | 12 |
| LOAD_BATCH | link-bound (AXI4-Lite, about 0.1–0.5 ms depending on the SoC bus clock) | 18,428 |
| TRAIN | ≈15 ms | 0–12 |
| READ full state | link-bound | ≈1.2 MB |
| IMAGINE (8 lanes, 16 steps) | ≈0.65 ms | ≈8 KB in, 1–33 KB out |
| ENCODE (8 × 49) | ≈3.7 ms | ≈100 KB out |

## 8. Reset and boot

After `rst_n`, all SRAM is undefined.
1. `LOAD` 0x60: microcode image and tables.
2. `INIT`.
3. `LOAD` the initial weights (from the host, as generated by the golden model), the CONFIG registers if they aren't the
   defaults, and later the observation normalizer once the seed episodes are done.
4. Start episodes.

## 9. Decisions (user, 2026-12-10)

1. **Bus:** AXI4-Lite, no separate bulk port. Bulk traffic (≈18 KB per 15 ms) goes through the FIFO.
2. **No test chip is planned.** The deliverable is the macro only; the SoC provides the AXI4-Lite master.
   The quad-SPI bridge and the test-chip pads in §1 are dropped.
3. **Clock:** the macro takes its 200 MHz clock from the SoC. If a test chip is ever built, use a direct
   200 MHz clock pad, not a PLL.
4. **Microcode at boot:** the host loads it. The store is SRAM, and the image (≈32 KB) is uploaded after reset with
   `LOAD` target 0x60 (microcode + tables). No boot ROM. Commands other than LOAD/READ return NOT_READY until
   the image is loaded.
5. **Initial weights:** the host generates them, as the golden model does, and loads them with `LOAD`. There's no
   on-chip init program.
6. **TRAIN result:** 3 × int32 Q16 losses (observation, reward, V), 12 B.
7. **External actor-critic support:** `IMAGINE` and `ENCODE` added (user decision 2026-12-10). Both are microcode
   programs on the existing datapath. Golden definitions: `GoldenWM.imagine` / `encode` / `heads` (wm_chip_golden_v2.md §6b);
   vectors 14_IMAGINE and 15_ENCODE in `vectors_arx_gb16`.
