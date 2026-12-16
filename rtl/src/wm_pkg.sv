// WM-chip v2: shared parameters, constant tables and pure functions.
// Numerics follow neurons/hw/golden.py bit for bit (spec: docs/hw/wm_chip_design_spec.md section 4).
package wm_pkg;

  localparam int EW        = 24;   // signed exponent width (E_ZERO = -2^20 must fit)
  localparam int ACC_W     = 40;   // MAC accumulator
  localparam int MAX_ALIGN = 30;   // align(): max exponent gap before the smaller operand is right-shifted
  localparam int TOP_GUARD = 60;   // align(): aligned mantissas stay below 2^60
  localparam int BLW       = 7;    // width of a bit-length value (0..64)

  `include "wm_tables.svh"

  // lowbias32 counter hash (streams 1-2, key derivation)
  function automatic logic [31:0] hash32(input logic [31:0] x_in);
    logic [31:0] x;
    x = x_in;
    x = x ^ (x >> 16);
    x = x * 32'h7FEB352D;
    x = x ^ (x >> 15);
    x = x * 32'h846CA68B;
    return x ^ (x >> 16);
  endfunction

  // one Speck32-style ARX round on (L, R)
  function automatic logic [31:0] arx_round(input logic [31:0] lr, input logic [15:0] k);
    logic [15:0] l, r;
    l = lr[31:16];
    r = lr[15:0];
    l = ({l[6:0], l[15:7]} + r) ^ k;          // rotr16(L, 7) + R, then xor key
    r = {r[13:0], r[15:14]} ^ l;              // rotl16(R, 2) xor L
    return {l, r};
  endfunction

  // full ARX hash with 6 round keys (streams 3-4): draw i = arx32(ctr + i)
  function automatic logic [31:0] arx32(input logic [31:0] x, input logic [15:0] k [6]);
    logic [31:0] v;
    v = x;
    for (int r = 0; r < 6; r++) v = arx_round(v, k[r]);
    return v;
  endfunction

  // stream base register: hash32(seed * 0x9E3779B1 + stream)
  function automatic logic [31:0] rng_base(input logic [31:0] seed, input logic [31:0] stream);
    return hash32(seed * 32'h9E3779B1 + stream);
  endfunction

  // ---------------------------------------------------------------------------------------------
  // matrix engine (phase 2)
  // ---------------------------------------------------------------------------------------------
  localparam int MX_DW   = 10;   // matrix dimension width (M, K <= 1023)
  localparam int MX_WAW  = 14;   // weight-bank address width (16K words per bank in the full chip)
  localparam int MX_LAW  = 10;   // lane-memory word address width (16 elements per word)
  // Every vector's exponent (one per lane) is stored at the vector's start address in the exponent memory, so
  // moving a vector's address (loop patches) moves its exponent too.
  localparam int MX_GAW  = 15;   // gradient-buffer block address width

  typedef enum logic [1:0] {MX_F = 2'd0, MX_B = 2'd1, MX_G = 2'd2} mx_mode_e;

  // One layer operation. F: y = W x + b -> out (nearest). B: dx = W^T d -> out (stochastic, stream 3).
  // G: gradient buffer += sum_b d_b (x) x_b and bias buffer += sum_b d_b (stochastic, stream 3).
  typedef struct packed {
    mx_mode_e              mode;
    logic [MX_DW-1:0]      m;          // rows of W (outputs in F, delta length in B/G)
    logic [MX_DW-1:0]      k;          // columns of W (inputs in F, outputs in B, x length in G)
    logic [3:0]            nl;         // batch lanes used, 1..8
    logic [MX_WAW-1:0]     w_base;     // weight tensor base (column-tile-major, skewed)
    logic signed [EW-1:0]  w_e;        // weight exponent
    logic                  bias_en;    // F: add bias
    logic [MX_WAW-1:0]     b_base;     // bias stored as a [ceil(M/16), 16] matrix
    logic signed [EW-1:0]  b_e;
    logic [MX_LAW-1:0]     in_addr;    // F: x, B: delta, G: x
    logic [MX_LAW-1:0]     d_addr;     // G: delta
    logic [MX_LAW-1:0]     out_addr;   // F/B result
    logic                  out_b16;    // result width 16 (else 8)
    logic                  stoch;      // stochastic rounding of the result (B)
    logic [31:0]           rng_idx0;   // F/B: first draw of the result; G: first draw of the weight blocks
    logic [31:0]           rng_idx1;   // G: first draw of the bias blocks
    logic [MX_GAW-1:0]     g_base;     // G: weight gradient blocks, block (r, t) at g_base + r*ceil(K/16) + t
    logic [MX_GAW-1:0]     gb_base;    // G: bias gradient blocks
    logic                  relu;       // F: clamp the rounded result at 0
    logic [4:0]            nbat;       // G: batches of nl lanes summed before the buffer add, minus 1 (V head:
                                       //    216 rows = 27 batches; one exponent and one rounding per block)
    logic [MX_LAW-1:0]     xs, ds;     // G: word stride from one batch's x / delta vector to the next
  } mx_desc_t;

  // ---------------------------------------------------------------------------------------------
  // elementwise unit (phase 3)
  // ---------------------------------------------------------------------------------------------
  typedef enum logic [3:0] {
    EW_COPY    = 4'd0,   // v = +-a                                  (requant of a vector, negate, copy)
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
  } ew_op_e;

  typedef struct packed {
    logic [MX_LAW-1:0]       addr;   // word address of element 0 of the stored vector
    logic signed [MX_DW:0]   off;    // source index = dest index + off (slice start, or -dest offset of a part)
    logic [MX_DW-1:0]        n;      // valid source elements [0, n)
  } ew_src_t;

  typedef struct packed {
    logic [MX_LAW-1:0]       addr;
  } ew_dst_t;

  typedef struct packed {
    ew_op_e                  op;
    logic [MX_DW-1:0]        n;      // result length
    logic [3:0]              nl;     // lanes
    logic [1:0]              rnd;    // 0 exact (result must fit 16 bits), 1 nearest, 2 stochastic (stream 3)
    logic                    b16;    // result bits 16 (else 8)
    logic                    neg;    // COPY: negate; ADD: subtract
    logic signed [7:0]       eoff;   // MUL: exponent offset
    logic [2:0]              nsrc;   // sources used (src[0..nsrc-1])
    ew_src_t [5:0]           src;
    ew_dst_t [5:0]           dst;    // dst[0] (GATES: r, z, n, sr, sz, sn)
    logic [31:0]             rng_idx;
  } ew_desc_t;

  // ---------------------------------------------------------------------------------------------
  // microcode sequencer (phase 4)
  // ---------------------------------------------------------------------------------------------
  // Instruction word (64 bits): [63:58] opcode, operands by class:
  //   MX / EW   [57:46] descriptor word address; three address patches [45:31] [30:16] [15:1],
  //             each {reg[1:0], field[3:0], stride signed[8:0]}: field += idx[reg] * stride (field 0 = none)
  //   LOOP      [57:42] count, [41:40] index register (set to 0; ENDLOOP increments and jumps back);
  //             [39] count = command arg1 / 8 (PLAN: batches of 8 samples); [38] count += arg1;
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
  typedef enum logic [5:0] {
    UOP_NOP = 6'd0, UOP_END = 6'd1, UOP_MX = 6'd2, UOP_EW = 6'd3, UOP_LOOP = 6'd4, UOP_ENDLOOP = 6'd5,
    UOP_RNGADV = 6'd6, UOP_SETIDX = 6'd7, UOP_SETEXP = 6'd8, UOP_PL = 6'd9, UOP_OPT = 6'd10, UOP_IDXADD = 6'd11,
    UOP_DMA = 6'd12, UOP_SETM = 6'd13, UOP_SYS = 6'd14
  } uop_e;
  // entry table: words 0..15 = command opcode; LOAD (0x08) / READ (0x09) target id t: word 16 + 2 t (+ 1 for READ).
  // An entry of 0 = not supported (BAD_OPCODE / BAD_TARGET).
  localparam int ENTRY_WORDS = 16 + 2 * 128;

  // ---------------------------------------------------------------------------------------------
  // DMA (phase 7): byte stream between FIFO_IN / FIFO_OUT / a stage slot and the chip memories
  // ---------------------------------------------------------------------------------------------
  // The stream is little-endian bytes. Every DMA instruction starts at a 32-bit word boundary and drops (in) or
  // zero-pads (out) the rest of its last word. Walk order: lane, vector, element (host layout [lane][vec][el]).
  typedef enum logic [2:0] {
    DK_VEC = 3'd0,      // int16 mantissas -> lane memory (+ optional int8 exponent before / after each vector)
    DK_EXP = 3'd1,      // one int8 exponent per vector -> exponent memory
    DK_Q32 = 3'd2,      // int32 values -> {hi, lo} 16-bit halves: interleaved (hoff = 0) or hi / lo words hoff apart
    DK_TEN = 3'd3,      // tensor: int8 exponent (-> tensor exponent table) + row-major int16 -> skewed weight memory
    DK_REG = 3'd4,      // 32-bit system registers (RNG state, optimizer scalars)
    DK_AHD = 3'd5,      // AdamW header of tensor ti: int16 m exponent, uint8 fresh, pad, int32 T (8 bytes)
    DK_ADM = 3'd6       // AdamW bytes of a rows x cols tensor, row-major: expm[0] = 0 m (int8), 1 log8 codes (uint8);
                        // w_base = first gradient block (16 weights per block, rows x ceil(cols / 16) blocks)
  } dma_kind_e;
  typedef struct packed {
    logic                dir;          // 0: in (FIFO_IN or stage -> chip), 1: out (chip -> FIFO_OUT)
    logic                stage;        // in: read stage slot (command arg0 bit 0) instead of FIFO_IN
    logic [12:0]         soff;         // stage: first 32-bit word in the slot
    dma_kind_e           kind;
    logic [3:0]          nl;           // lanes 1..8
    logic                nl_arg;       // lanes = command arg0[3:0] (IMAGINE n)
    logic [6:0]          nv;           // vectors per lane
    logic                nv_arg;       // vectors = command arg1 (IMAGINE H, ENCODE T)
    logic [MX_DW-1:0]    n;            // elements per vector (TEN: bias length, REG: register count)
    logic [MX_LAW-1:0]   addr;         // lane memory word address (REG: first register)
    logic [MX_LAW-1:0]   vs;           // word stride between vectors
    logic [1:0]          expm;         // VEC: 0 no exponent, 1 exponent byte before, 2 after the mantissas,
                                       //      3 in: exponent = signed ti (no byte; Q14 actions: -14), out: none
    logic [1:0]          pad;          // VEC: pad bytes after each vector
    logic [3:0]          hoff;         // Q32: 0 interleaved, else lo word = hi word + hoff
    logic                bias;         // TEN: bias vector (ceil(n / 16) x 16 tile rows), else rows x cols
    logic [5:0]          ti;           // TEN: tensor table index
    logic [MX_WAW-1:0]   w_base;       // TEN
    logic [MX_DW-1:0]    rows, cols;   // TEN
  } dma_desc_t;
  localparam int DMA_DWORDS = 2;
  // system registers (DK_REG, 32 bits): RNG state (LOAD/READ 0x51) and optimizer scalars (0x50)
  localparam int SR_BASE1 = 0, SR_CTR1 = 1, SR_BASE2 = 2, SR_CTR2 = 3, SR_BASE3 = 4, SR_CTR3 = 5, SR_BASE4 = 6,
                 SR_CTR4 = 7, SR_K3 = 8, SR_K4 = 11,       // ARX keys: 3 words per stream, {k[2i+1], k[2i]}
                 SR_P = 16,                                 // beta powers {lo, hi}: b1 wm, b2 wm, b1 v, b2 v
                 SR_NUPD = 24, SR_N = 25;
  // planner configuration registers (CONFIG)
  typedef struct packed {
    logic [31:0] base1, base2;          // stream bases
    logic [7:0][16:0] g_h;              // gamma^h Q16 (index h)
    logic [15:0] c_v;                   // gamma^H / (1 - gamma) Q8
    logic [31:0] r_max;                 // Q16
    logic [15:0] std_init, std_min;     // Q14
    logic [3:0]  tau_shift;
  } plan_cfg_t;
  // optimizer (phase 6)
  // OPT_CLR (INIT): gradient blocks [g_base, g_base + g_cnt) emptied, their AdamW state zeroed, every tensor's
  // m exponent / T 0 and fresh
  typedef enum logic [2:0] {OPT_CLIP = 3'd0, OPT_ALPHA = 3'd1, OPT_ADAM = 3'd2, OPT_VTGT = 3'd3, OPT_CLR = 3'd4} opt_op_e;
  typedef struct packed {
    opt_op_e     op;
    logic        grp;                   // 0: world model + reward head (weight decay), 1: V head
    logic        bias;                  // tensor is a bias vector (blocks along one row)
    logic [5:0]  ti, ti2;               // tensor table index (VTGT: ti = target, ti2 = source)
    logic [9:0]  rows, cols;
    logic [13:0] w_base, w2_base;       // weight memory (VTGT: w_base = target, w2_base = source)
    logic [14:0] g_base, g_cnt;         // gradient blocks (CLIP: range of the group)
  } opt_desc_t;
  typedef struct packed {
    logic [52:0] lr_m;                  // lr = lr_m * 2^lr_e exactly (the golden float64)
    logic signed [11:0] lr_e;
    logic signed [15:0] lw_m;           // lr * wd as a 16-bit block-FP constant
    logic signed [EW-1:0] lw_e;
    logic [7:0]  clip_wm, clip_v;       // global-norm clip C per group
  } opt_cfg_t;
  localparam int OPT_DWORDS = 2;
  // TRAIN constants (CONFIG): discounting of the V-head targets
  typedef struct packed {
    logic [4:0][16:0] g_k;              // gamma^k Q16, k < 5
    logic [16:0] c1g;                   // 1 - gamma, Q16
    logic [16:0] gn;                    // gamma^5, Q16
    logic [31:0] r_max;                 // V target clamp, Q16
  } train_cfg_t;
  localparam int MX_DWORDS = 4;
  localparam int EW_DWORDS = 6;
  // patch fields. MX: 1 in_addr, 2 d_addr, 3 out_addr, 4 w_base, 5 g_base, 6 gb_base.
  //               EW: 1-6 src[0..5].addr, 7-12 dst[0..5].addr, 13 every src addr (RSUM: 5 time-indexed sources).

  // shift(x, k) on 64-bit values (golden `shift`): left for k >= 0, round-half-up right for k < 0
  function automatic logic signed [63:0] shift64(input logic signed [63:0] x, input logic signed [EW-1:0] k);
    logic [6:0] s;
    logic signed [64:0] t;
    if (k >= 0) return x <<< ((k > 62) ? 7'd62 : 7'(k));
    s = (k <= -EW'(62)) ? 7'd62 : 7'(-k);
    t = {x[63], x} + (65'sd1 <<< (s - 7'd1));
    return 64'(t >>> s);
  endfunction

  function automatic logic [6:0] bitlen64(input logic signed [63:0] x);
    logic [63:0] a;
    logic [6:0] bl;
    a = x[63] ? 64'(-x) : 64'(x);
    bl = '0;
    for (int i = 0; i < 64; i++) if (a[i]) bl = 7'(i + 1);
    return bl;
  endfunction

  // exponent-only alignment: valid when both mantissas have at most 30 bits (then top - 60 never wins)
  function automatic logic signed [EW-1:0] align_er(input logic signed [EW-1:0] ea, input logic signed [EW-1:0] eb);
    logic signed [EW-1:0] lo, hi;
    lo = (ea < eb) ? ea : eb;
    hi = (ea < eb) ? eb : ea;
    return (hi - EW'(MAX_ALIGN) > lo) ? hi - EW'(MAX_ALIGN) : lo;
  endfunction

endpackage
