// WM-chip v2: shared parameters, constant tables and pure functions.
// Numerics follow neurons/hw/golden.py bit for bit (spec: docs/hw/wm_chip_design_spec.md section 4).
`ifdef WM_IN_MODULE

  localparam integer EW        = 24;   // signed exponent width (E_ZERO = -2^20 must fit)
  localparam integer ACC_W     = 40;   // MAC accumulator
  localparam integer MAX_ALIGN = 30;   // align(): max exponent gap before the smaller operand is right-shifted
  localparam integer TOP_GUARD = 60;   // align(): aligned mantissas stay below 2^60
  localparam integer BLW       = 7;    // width of a bit-length value (0..64)

  `include "wm_tables.v"

  // lowbias32 counter hash (streams 1-2, key derivation)
  function automatic [31:0] hash32(input [31:0] x_in);
    reg [31:0] x;
    begin
      x = x_in;
      x = x ^ (x >> 16);
      x = x * 32'h7FEB352D;
      x = x ^ (x >> 15);
      x = x * 32'h846CA68B;
      hash32 = x ^ (x >> 16);
    end
  endfunction

  // one Speck32-style ARX round on (L, R)
  function automatic [31:0] arx_round(input [31:0] lr, input [15:0] k);
    reg [15:0] l, r;
    begin
      l = lr[31:16];
      r = lr[15:0];
      l = ({l[6:0], l[15:7]} + r) ^ k;          // rotr16(L, 7) + R, then xor key
      r = {r[13:0], r[15:14]} ^ l;              // rotl16(R, 2) xor L
      arx_round = {l, r};
    end
  endfunction

  // full ARX hash with 6 round keys (streams 3-4): draw i = arx32(ctr + i)
  function automatic [31:0] arx32(input [31:0] x, input [95:0] k);
    reg [31:0] v;
    integer r;
    begin
      v = x;
      for (r = 0; r < 6; r = r + 1) v = arx_round(v, k[16*r +: 16]);
      arx32 = v;
    end
  endfunction

  // stream base register: hash32(seed * 0x9E3779B1 + stream)
  function automatic [31:0] rng_base(input [31:0] seed, input [31:0] stream);
    begin
      rng_base = hash32(seed * 32'h9E3779B1 + stream);
    end
  endfunction

  // ---------------------------------------------------------------------------------------------
  // matrix engine (phase 2)
  // ---------------------------------------------------------------------------------------------
  localparam integer MX_DW   = 10;   // matrix dimension width (M, K <= 1023)
  localparam integer MX_WAW  = 14;   // weight-bank address width (16K words per bank in the full chip)
  localparam integer MX_LAW  = 10;   // lane-memory word address width (16 elements per word)
  // Every vector's exponent (one per lane) is stored at the vector's start address in the exponent memory, so
  // moving a vector's address (loop patches) moves its exponent too.
  localparam integer MX_GAW  = 15;   // gradient-buffer block address width

  localparam [1:0] MX_F = 2'd0, MX_B = 2'd1, MX_G = 2'd2;

  // One layer operation. F: y = W x + b -> out (nearest). B: dx = W^T d -> out (stochastic, stream 3).
  // G: gradient buffer = buffer + sum_b d_b (x) x_b and bias buffer = buffer + sum_b d_b (stochastic, stream 3).
  // mx_desc_t [254:0]
  `define WM_MX_DESC_MODE 254:253
  `define WM_MX_DESC_M 252:243  // rows of W (outputs in F, delta length in B/G)
  `define WM_MX_DESC_K 242:233  // columns of W (inputs in F, outputs in B, x length in G)
  `define WM_MX_DESC_NL 232:229  // batch lanes used, 1..8
  `define WM_MX_DESC_W_BASE 228:215  // weight tensor base (column-tile-major, skewed)
  `define WM_MX_DESC_W_E 214:191  // weight exponent
  `define WM_MX_DESC_BIAS_EN 190  // F: add bias
  `define WM_MX_DESC_B_BASE 189:176  // bias stored as a [ceil(M/16), 16] matrix
  `define WM_MX_DESC_B_E 175:152
  `define WM_MX_DESC_IN_ADDR 151:142  // F: x, B: delta, G: x
  `define WM_MX_DESC_D_ADDR 141:132  // G: delta
  `define WM_MX_DESC_OUT_ADDR 131:122  // F/B result
  `define WM_MX_DESC_OUT_B16 121  // result width 16 (else 8)
  `define WM_MX_DESC_STOCH 120  // stochastic rounding of the result (B)
  `define WM_MX_DESC_RNG_IDX0 119:88  // F/B: first draw of the result; G: first draw of the weight blocks
  `define WM_MX_DESC_RNG_IDX1 87:56  // G: first draw of the bias blocks
  `define WM_MX_DESC_G_BASE 55:41  // G: weight gradient blocks, block (r, t) at g_base + r*ceil(K/16) + t
  `define WM_MX_DESC_GB_BASE 40:26  // G: bias gradient blocks
  `define WM_MX_DESC_RELU 25  // F: clamp the rounded result at 0
  `define WM_MX_DESC_NBAT 24:20  // G: batches of nl lanes summed before the buffer add, minus 1 (V head:
  //    216 rows = 27 batches; one exponent and one rounding per block)
  `define WM_MX_DESC_XS 19:10
  `define WM_MX_DESC_DS 9:0  // G: word stride from one batch's x / delta vector to the next

  // ---------------------------------------------------------------------------------------------
  // elementwise unit (phase 3)
  // ---------------------------------------------------------------------------------------------
  localparam [3:0] EW_COPY    = 4'd0,   // v = +-a                                  (requant of a vector, negate, copy)
    EW_ADD     = 4'd1,   // v = align(a +- b)
    EW_MUL     = 4'd2,   // v = a * b, e = ea + eb + eoff            (gmul; slope products with eoff -14 / -16)
    EW_MULOMZ  = 4'd3,   // v = a * (2^15 - b), e = ea + eb          (dn = dxn * (1 - z))
    EW_MULDIFF = 4'd4,   // v = a * align(b - c), e = ea + e_bc      (dz = dxn * (x - n))
    EW_MASK    = 4'd5,   // v = b > 0 ? a : 0                        (ReLU backward)
    EW_CONCAT  = 4'd6,   // parts at dest offsets, common exponent max(min e, max e - 30)
    EW_GATES   = 4'd7,   // GRU gates: r, z, n and slopes sr, sz, sn (6 outputs, fixed exponents)
    EW_GRUOUT  = 4'd8,   // v = align((2^15 - z) n + z x)
    EW_NORM    = 4'd9,   // v = align(o - mu) * isd
    EW_BCAST   = 4'd10,  // v = a of lane 0 (rollout start state to all lanes)
    EW_ZNORM   = 4'd11,  // v = (to_fixed(x, 12) - mu) * isd, mu = {s1, s2} Q12, isd = {s3, s4} Q20 (lane 0), e = -32
    EW_MULDQ   = 4'd12,  // v = a * align(b - q * 2^-16), q = {c[0], c[1]} 32-bit Q16 (reward loss delta)
    EW_RSUM    = 4'd13,  // q = sum_j rshift_round(r_j * g_k[j], 16), r_j = {s_j[0], s_j[1]}, j < 5 -> {hi, lo}
    EW_VTD     = 4'd14,  // v = a * align(b - y * 2^-16), y = rr(rs * c1g, 16) + rr(clamp(to_fixed(vt, 16)) * gn, 16),
                         //   vt = src 2, rs = {s3[0], s3[1]} (V-head loss delta)
    EW_HEADS   = 4'd15   // r = to_fixed(a, 16), v = clamp(to_fixed(b, 16), 0, r_max): word {r >> 16, r & 0xFFFF,
                         //   v >> 16, v & 0xFFFF} (IMAGINE / ENCODE head outputs, Q16)
                  ;

  // ew_src_t [30:0]
  `define WM_EW_SRC_ADDR 30:21  // word address of element 0 of the stored vector
  `define WM_EW_SRC_OFF 20:10  // source index = dest index + off (slice start, or -dest offset of a part)
  `define WM_EW_SRC_N 9:0  // valid source elements [0, n)

  // ew_dst_t [9:0]
  `define WM_EW_DST_ADDR 9:0

  // ew_desc_t [310:0]
  `define WM_EW_DESC_OP 310:307
  `define WM_EW_DESC_N 306:297  // result length
  `define WM_EW_DESC_NL 296:293  // lanes
  `define WM_EW_DESC_RND 292:291  // 0 exact (result must fit 16 bits), 1 nearest, 2 stochastic (stream 3)
  `define WM_EW_DESC_B16 290  // result bits 16 (else 8)
  `define WM_EW_DESC_NEG 289  // COPY: negate; ADD: subtract
  `define WM_EW_DESC_EOFF 288:281  // MUL: exponent offset
  `define WM_EW_DESC_NSRC 280:278  // sources used (src[0..nsrc-1])
  `define WM_EW_DESC_SRC_ADDR(i) 113 + 31*(i) +: 10
  `define WM_EW_DESC_SRC_OFF(i) 102 + 31*(i) +: 11
  `define WM_EW_DESC_SRC_N(i) 92 + 31*(i) +: 10
  `define WM_EW_DESC_DST_ADDR(i) 32 + 10*(i) +: 10  // dst[0] (GATES: r, z, n, sr, sz, sn)
  `define WM_EW_DESC_RNG_IDX 31:0

  // ---------------------------------------------------------------------------------------------
  // microcode sequencer (phase 4)
  // ---------------------------------------------------------------------------------------------
  // Instruction word (64 bits): [63:58] opcode, operands by class:
  //   MX / EW   [57:46] descriptor word address; three address patches [45:31] [30:16] [15:1],
  //             each {reg[1:0], field[3:0], stride signed[8:0]}: field = field + idx[reg] * stride (field 0 = none)
  //   LOOP      [57:42] count, [41:40] index register (set to 0; ENDLOOP increments and jumps back);
  //             [39] count = command arg1 / 8 (PLAN: batches of 8 samples); [38] count = count + arg1;
  //             [37] count -= arg1 (TRAIN: spans that depend on the blind-span start b0);
  //             [36] count = bit [34:32] of command arg0, inverted if [35] (flags: the body runs once or not at all);
  //             [11:0] address of the matching ENDLOOP: a zero count skips the body
  //   PL        [57:54] planner operation, [53:44] lane-memory address, [43:34] second address (wm_plan)
  //   RNGADV    [57] stream (0: 3, 1: 4), [31:0] draws to add to the stream counter
  //   SETIDX    [57:56] register, [15:0] value; [55] value * command arg0 (snapshot slot)
  //   IDXADD    [57:56] register, [15:0] signed value added (time-step register of TRAIN)
  //   OPT       [57:46] descriptor word address (opt_desc_t, 2 words)
  //   SETEXP    [57:50] lane mask, [49:40] vector address, [23:0] exponent
  //   SETM      [57:50] lane mask, [49:40] word address, [36:32] elements, [15:0] mantissa: word = n x m, rest 0
  //   DMA       [57:46] descriptor word address (dma_desc_t, 2 words): FIFO / stage slot <-> memories
  //   SYS       [57:54] 0 RNGINIT (stream bases and ARX keys from the CONFIG seed, counters 0),
  //                     1 OPTINIT (beta powers 2^32, update counter 0)
  // Descriptors: mx_desc_t in 4 words, ew_desc_t in 6 words, word i = bits [64i+63 : 64i] of the packed struct.
  // Draw indices in descriptors are relative to the stream-3 counter, which the sequencer adds at issue.
  // Words 0..15 of the store: entry address of each command opcode.
  localparam [5:0] UOP_NOP = 6'd0, UOP_END = 6'd1, UOP_MX = 6'd2, UOP_EW = 6'd3, UOP_LOOP = 6'd4, UOP_ENDLOOP = 6'd5,
    UOP_RNGADV = 6'd6, UOP_SETIDX = 6'd7, UOP_SETEXP = 6'd8, UOP_PL = 6'd9, UOP_OPT = 6'd10, UOP_IDXADD = 6'd11,
    UOP_DMA = 6'd12, UOP_SETM = 6'd13, UOP_SYS = 6'd14;
  // entry table: words 0..15 = command opcode; LOAD (0x08) / READ (0x09) target id t: word 16 + 2 t (+ 1 for READ).
  // An entry of 0 = not supported (BAD_OPCODE / BAD_TARGET).
  localparam integer ENTRY_WORDS = 16 + 2 * 128;

  // ---------------------------------------------------------------------------------------------
  // DMA (phase 7): byte stream between FIFO_IN / FIFO_OUT / a stage slot and the chip memories
  // ---------------------------------------------------------------------------------------------
  // The stream is little-endian bytes. Every DMA instruction starts at a 32-bit word boundary and drops (in) or
  // zero-pads (out) the rest of its last word. Walk order: lane, vector, element (host layout [lane][vec][el]).
  localparam [2:0] DK_VEC = 3'd0,      // int16 mantissas -> lane memory (+ optional int8 exponent before / after each vector)
    DK_EXP = 3'd1,      // one int8 exponent per vector -> exponent memory
    DK_Q32 = 3'd2,      // int32 values -> {hi, lo} 16-bit halves: interleaved (hoff = 0) or hi / lo words hoff apart
    DK_TEN = 3'd3,      // tensor: int8 exponent (-> tensor exponent table) + row-major int16 -> skewed weight memory
    DK_REG = 3'd4,      // 32-bit system registers (RNG state, optimizer scalars)
    DK_AHD = 3'd5,      // AdamW header of tensor ti: int16 m exponent, uint8 fresh, pad, int32 T (8 bytes)
    DK_ADM = 3'd6       // AdamW bytes of a rows x cols tensor, row-major: expm[0] = 0 m (int8), 1 log8 codes (uint8);
                        // w_base = first gradient block (16 weights per block, rows x ceil(cols / 16) blocks)
                  ;
  // dma_desc_t [109:0]
  `define WM_DMA_DESC_DIR 109  // 0: in (FIFO_IN or stage -> chip), 1: out (chip -> FIFO_OUT)
  `define WM_DMA_DESC_STAGE 108  // in: read stage slot (command arg0 bit 0) instead of FIFO_IN
  `define WM_DMA_DESC_SOFF 107:95  // stage: first 32-bit word in the slot
  `define WM_DMA_DESC_KIND 94:92
  `define WM_DMA_DESC_NL 91:88  // lanes 1..8
  `define WM_DMA_DESC_NL_ARG 87  // lanes = command arg0[3:0] (IMAGINE n)
  `define WM_DMA_DESC_NV 86:80  // vectors per lane
  `define WM_DMA_DESC_NV_ARG 79  // vectors = command arg1 (IMAGINE H, ENCODE T)
  `define WM_DMA_DESC_N 78:69  // elements per vector (TEN: bias length, REG: register count)
  `define WM_DMA_DESC_ADDR 68:59  // lane memory word address (REG: first register)
  `define WM_DMA_DESC_VS 58:49  // word stride between vectors
  `define WM_DMA_DESC_EXPM 48:47  // VEC: 0 no exponent, 1 exponent byte before, 2 after the mantissas,
  //      3 in: exponent = signed ti (no byte; Q14 actions: -14), out: none
  `define WM_DMA_DESC_PAD 46:45  // VEC: pad bytes after each vector
  `define WM_DMA_DESC_HOFF 44:41  // Q32: 0 interleaved, else lo word = hi word + hoff
  `define WM_DMA_DESC_BIAS 40  // TEN: bias vector (ceil(n / 16) x 16 tile rows), else rows x cols
  `define WM_DMA_DESC_TI 39:34  // TEN: tensor table index
  `define WM_DMA_DESC_W_BASE 33:20  // TEN
  `define WM_DMA_DESC_ROWS 19:10
  `define WM_DMA_DESC_COLS 9:0  // TEN
  localparam integer DMA_DWORDS = 2;
  // system registers (DK_REG, 32 bits): RNG state (LOAD/READ 0x51) and optimizer scalars (0x50)
  localparam integer SR_BASE1 = 0, SR_CTR1 = 1, SR_BASE2 = 2, SR_CTR2 = 3, SR_BASE3 = 4, SR_CTR3 = 5, SR_BASE4 = 6,
                 SR_CTR4 = 7, SR_K3 = 8, SR_K4 = 11,       // ARX keys: 3 words per stream, {k[2i+1], k[2i]}
                 SR_P = 16,                                 // beta powers {lo, hi}: b1 wm, b2 wm, b1 v, b2 v
                 SR_NUPD = 24, SR_N = 25;
  // planner configuration registers (CONFIG)
  // plan_cfg_t [283:0]
  `define WM_PLAN_CFG_BASE1 283:252
  `define WM_PLAN_CFG_BASE2 251:220  // stream bases
  `define WM_PLAN_CFG_G_H(i) 84 + 17*(i) +: 17  // gamma^h Q16 (index h)
  `define WM_PLAN_CFG_C_V 83:68  // gamma^H / (1 - gamma) Q8
  `define WM_PLAN_CFG_R_MAX 67:36  // Q16
  `define WM_PLAN_CFG_STD_INIT 35:20
  `define WM_PLAN_CFG_STD_MIN 19:4  // Q14
  `define WM_PLAN_CFG_TAU_SHIFT 3:0
  // optimizer (phase 6)
  // OPT_CLR (INIT): gradient blocks [g_base, g_base + g_cnt) emptied, their AdamW state zeroed, every tensor's
  // m exponent / T 0 and fresh
  localparam [2:0] OPT_CLIP = 3'd0, OPT_ALPHA = 3'd1, OPT_ADAM = 3'd2, OPT_VTGT = 3'd3, OPT_CLR = 3'd4;
  // opt_desc_t [94:0]
  `define WM_OPT_DESC_OP 94:92
  `define WM_OPT_DESC_GRP 91  // 0: world model + reward head (weight decay), 1: V head
  `define WM_OPT_DESC_BIAS 90  // tensor is a bias vector (blocks along one row)
  `define WM_OPT_DESC_TI 89:84
  `define WM_OPT_DESC_TI2 83:78  // tensor table index (VTGT: ti = target, ti2 = source)
  `define WM_OPT_DESC_ROWS 77:68
  `define WM_OPT_DESC_COLS 67:58
  `define WM_OPT_DESC_W_BASE 57:44
  `define WM_OPT_DESC_W2_BASE 43:30  // weight memory (VTGT: w_base = target, w2_base = source)
  `define WM_OPT_DESC_G_BASE 29:15
  `define WM_OPT_DESC_G_CNT 14:0  // gradient blocks (CLIP: range of the group)
  // opt_cfg_t [120:0]
  `define WM_OPT_CFG_LR_M 120:68  // lr = lr_m * 2^lr_e exactly (the golden float64)
  `define WM_OPT_CFG_LR_E 67:56
  `define WM_OPT_CFG_LW_M 55:40  // lr * wd as a 16-bit block-FP constant
  `define WM_OPT_CFG_LW_E 39:16
  `define WM_OPT_CFG_CLIP_WM 15:8
  `define WM_OPT_CFG_CLIP_V 7:0  // global-norm clip C per group
  localparam integer OPT_DWORDS = 2;
  // TRAIN constants (CONFIG): discounting of the V-head targets
  // train_cfg_t [150:0]
  `define WM_TRAIN_CFG_G_K(i) 66 + 17*(i) +: 17  // gamma^k Q16, k < 5
  `define WM_TRAIN_CFG_C1G 65:49  // 1 - gamma, Q16
  `define WM_TRAIN_CFG_GN 48:32  // gamma^5, Q16
  `define WM_TRAIN_CFG_R_MAX 31:0  // V target clamp, Q16
  localparam integer MX_DWORDS = 4;
  localparam integer EW_DWORDS = 6;
  // patch fields. MX: 1 in_addr, 2 d_addr, 3 out_addr, 4 w_base, 5 g_base, 6 gb_base.
  //               EW: 1-6 src[0..5].addr, 7-12 dst[0..5].addr, 13 every src addr (RSUM: 5 time-indexed sources).

  // shift(x, k) on 64-bit values (golden `shift`): left for k >= 0, round-half-up right for k < 0
  function automatic signed [63:0] shift64(input signed [63:0] x, input signed [EW-1:0] k);
    reg [6:0] s;
    reg signed [64:0] t;
    begin
      if (k >= 0) shift64 = x <<< ((k > 62) ? 7'd62 : k[6:0]);
      else begin
        s = (k <= -24'sd62) ? 7'd62 : -k;
        t = {x[63], x} + (65'sd1 <<< (s - 7'd1));
        shift64 = t >>> s;
      end
    end
  endfunction

  function automatic [6:0] bitlen64(input signed [63:0] x);
    reg [63:0] a;
    reg [6:0] bl;
    integer i;
    begin
      a = x[63] ? -x : x;
      bl = 0;
      for (i = 0; i < 64; i = i + 1) if (a[i]) bl = i + 1;
      bitlen64 = bl;
    end
  endfunction

  // exponent-only alignment: valid when both mantissas have at most 30 bits (then top - 60 never wins)
  function automatic signed [EW-1:0] align_er(input signed [EW-1:0] ea, input signed [EW-1:0] eb);
    reg signed [EW-1:0] lo, hi;
    begin
      lo = (ea < eb) ? ea : eb;
      hi = (ea < eb) ? eb : ea;
      align_er = (hi - $signed(MAX_ALIGN[EW-1:0]) > lo) ? hi - $signed(MAX_ALIGN[EW-1:0]) : lo;
    end
  endfunction

`endif
