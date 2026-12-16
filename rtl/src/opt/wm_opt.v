// Optimizer unit (spec 6.10-6.11, golden GoldenTrainer._prep/_apply/_vtarget). Operations (opt_desc_t.op):
//   CLIP   per group: exact global gradient norm over the group's gradient blocks, c = min(1, C/||g||) -> 16 bits
//   ALPHA  per group: beta^t registers, alpha_t = lr * sqrt(1 - b2^t) / (1 - b1^t) -> 16 bits
//   ADAM   one tensor, four sweeps over its 16-weight blocks (row-major, 2 cycles per block):
//            1 exact m -> per-tensor exponent;  2 m rounded (written), sqrt(v) log8 -> top T;
//            3 code c (written), exact W -> exponent;  4 W rounded (written), gradient block cleared
//          every sweep recomputes from stored operands with the same stream-4 draw indices
//   VTGT   V target EMA of one tensor: two sweeps (exact -> exponent; rounded, written)
// Scalars that the golden model computes with exact rationals (clip factor, alpha) use frac16: the smallest
// exponent e with x / 2^e <= 32767, m = floor(x / 2^e + 1/2), from one wide divide per candidate exponent.
module wm_opt
#(
  parameter integer WDEPTH = 16384,
  parameter integer GDEPTH = 16384
) (
  input wire clk,
  input wire rst_n,
  input wire start,
  input wire [94:0] desc,
  output wire busy,
  output reg done,
  input wire [95:0] keys,          // stream-4 round keys
  input wire [120:0] cfg,
  // weight memory (row access) and gradient buffer, through the matrix engine while it is idle
  output reg w_re,
  output reg [$clog2(WDEPTH)-1:0] w_raddr,
  output reg [3:0] w_rot,
  input wire [255:0] w_rdata,
  output reg w_we,
  output reg [$clog2(WDEPTH)-1:0] w_waddr,
  output reg [3:0] w_wrot,
  output reg [255:0] w_wdata,
  output reg g_re,
  output reg [$clog2(GDEPTH)-1:0] g_raddr,
  input wire [255:0] g_rm,
  input wire signed [24-1:0] g_re_,
  output reg g_we,
  output reg [$clog2(GDEPTH)-1:0] g_waddr,
  output reg [255:0] g_wm,
  output reg signed [24-1:0] g_we_,
  // per-tensor weight exponents (the matrix engine reads them through the descriptor tensor index)
  output reg [1535:0] texp,
  // host access while idle: tensor exponents (LOAD / READ of a tensor), system registers (stream-4 counter,
  // beta powers)
  input wire tx_we,
  input wire [5:0] tx_idx,
  input wire signed [24-1:0] tx_data,
  input wire rw_we,
  input wire [5:0] rw_idx,
  input wire [31:0] rw_data,
  output wire [31:0] ctr4_o,
  output wire [131:0] pw_o,          // b1 wm, b2 wm, b1 v, b2 v
  // host access to the AdamW state while idle (DMA kinds AHD / ADM): per-tensor header and block bytes
  input wire ah_we,
  input wire ah_sel,              // 0: {fresh, m exponent[15:0]}, 1: T
  input wire [5:0] ah_ti,
  input wire [31:0] ah_wdata,
  output wire [63:0] ah_rdata,        // header of tensor ah_ti: {.., fresh, m exponent}, T
  input wire am_we,
  input wire am_half,             // 0: m bytes, 1: codes
  input wire [$clog2(GDEPTH)-1:0] am_addr,
  input wire [127:0] am_wdata,
  input wire am_re,               // one cycle read latency
  output reg [255:0] am_rq
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  localparam integer WA = $clog2(WDEPTH);
  localparam integer GA = $clog2(GDEPTH);

  // Explicit width and signedness of intermediate results.
  function automatic signed [23:0] to_s24(input signed [23:0] value);
    to_s24 = value;
  endfunction
  function automatic [5:0] to_u6(input [5:0] value);
    to_u6 = value;
  endfunction
  function automatic [63:0] to_u64(input [63:0] value);
    to_u64 = value;
  endfunction
  function automatic signed [31:0] to_s32(input signed [31:0] value);
    to_s32 = value;
  endfunction
  function automatic [9:0] to_u10(input [9:0] value);
    to_u10 = value;
  endfunction
  function automatic signed [9:0] to_s10(input signed [9:0] value);
    to_s10 = value;
  endfunction
  function automatic signed [63:0] to_s64(input signed [63:0] value);
    to_s64 = value;
  endfunction
  function automatic signed [5:0] to_s6(input signed [5:0] value);
    to_s6 = value;
  endfunction
  function automatic signed [7:0] to_s8(input signed [7:0] value);
    to_s8 = value;
  endfunction
  function automatic [71:0] to_u72(input [71:0] value);
    to_u72 = value;
  endfunction
  function automatic [32:0] to_u33(input [32:0] value);
    to_u33 = value;
  endfunction
  function automatic [WA-1:0] to_uWA(input [WA-1:0] value);
    to_uWA = value;
  endfunction
  function automatic [GA-1:0] to_uGA(input [GA-1:0] value);
    to_uGA = value;
  endfunction
  function automatic [31:0] to_u32(input [31:0] value);
    to_u32 = value;
  endfunction
  function automatic signed [15:0] to_s16(input signed [15:0] value);
    to_s16 = value;
  endfunction
  function automatic [15:0] to_u16(input [15:0] value);
    to_u16 = value;
  endfunction
  function automatic [127:0] to_u128(input [127:0] value);
    to_u128 = value;
  endfunction
  function automatic [95:0] to_u96(input [95:0] value);
    to_u96 = value;
  endfunction

  localparam integer B1_16 = 58982, B2_24 = 16760439;   // golden GoldenTrainer.B1_16, B2_24 (asserted by the generator)
  localparam [31:0] B1_32 = 32'd3865470566, B2_32 = 32'd4290672329;
  // tracker values including the last block (combinational look-ahead)
  reg signed [31:0] mtop_n, mxer_n, Tmax_n, wtop_n, wxer_n;
  reg anym_n, anyv_n, anyw_n;
  localparam integer TAU = 328;
  localparam signed [EW-1:0] E_ZERO = -to_s24(1 << 20);

  localparam [4:0] S_IDLE = 5'd0, S_C_RD = 5'd1, S_C_EX = 5'd2, S_C_FIN = 5'd3, S_C_SQ = 5'd4,
                     S_A_P = 5'd5, S_A_SQ = 5'd6, S_F_INIT = 5'd7, S_F_DIV = 5'd8, S_F_WAIT = 5'd9,
                     S_W_RD = 5'd10, S_W_RD2 = 5'd11, S_W_EX = 5'd12, S_FIN = 5'd13, S_CLR = 5'd14;

  // ---------------------------------------------------------------- state
  reg signed [EW-1:0] mexp[0:63];        // adam m exponent
  reg signed [31:0] tT[0:63];                  // log8 top T
  reg fresh[0:63];               // no v yet (first update)
`ifndef WM_SRAM_MACRO
  reg [255:0] amem[0:(GDEPTH)-1];            // per block: m bytes [127:0], codes [255:128]
`endif
  reg [31:0] ctr4;
  reg [32:0] p1[0:1], p2[0:1];           // beta^t, Q32
  reg signed [15:0] cm[0:1], am_[0:1];
  reg signed [EW-1:0] ce[0:1], ae[0:1];

  reg [4:0] st;
  reg [94:0] d;
  reg [1:0] pass;                      // sweep 0..3 (ADAM), 0..1 (VTGT)
  reg [15:0] ck;                        // CLR block counter
  reg [9:0] r;
  reg [5:0] j;
  wire [5:0] nb;
  reg [31:0] base;
  reg [GA-1:0] ga;
  assign busy = (st != S_IDLE);
  assign nb   = to_u6((d[`WM_OPT_DESC_COLS] + 10'd15) >> 4);

  // ---------------------------------------------------------------- arithmetic helpers (golden semantics)
  function automatic [6:0] bl(input signed [63:0] x);
    begin
      bl = bitlen64(x);
    end
  endfunction
  function automatic signed [63:0] sh(input signed [63:0] x, input signed [31:0] k);   // golden shift
    begin
      sh = shift64(x, (k > 63) ? 24'sd63 : ((k < -63) ? -24'sd63 : to_s24(k)));
    end
  endfunction
  // golden srshift: floor((x + r) / 2^k), r = u32 top-aligned to the k dropped bits; k >= 62 -> 0
  function automatic signed [63:0] srsh(input signed [63:0] x, input signed [31:0] k, input [31:0] u);
    reg signed [63:0] rr;
    begin
      if (k <= 0) srsh = x;
      else if (k >= 62) srsh = 0;
      else begin
        rr = (k <= 32) ? to_u64(u >> (32 - k)) : (to_u64(u) << (k - 32));
        srsh = (x + rr) >>> k;
      end
    end
  endfunction
  // _align_el: e_r = max(min(ea, eb), top - 60)
  task automatic align(input signed [63:0] a, input signed [31:0] ea, input signed [63:0] b, input signed [31:0] eb,
                                output signed [63:0] A, output signed [63:0] B, output signed [31:0] er);
    reg signed [31:0] top, ta, tb;
    begin
      ta = ea + to_s32(bl(a)); tb = eb + to_s32(bl(b));
      top = (ta > tb) ? ta : tb;
      er = (ea < eb) ? ea : eb;
      if (top - 60 > er) er = top - 60;
      A = sh(a, ea - er); B = sh(b, eb - er);
    end
  endtask
  function automatic signed [63:0] clampv(input signed [63:0] x, input integer bits);
    reg signed [63:0] lim;
    begin
      lim = (64'sd1 <<< (bits - 1)) - 1;
      clampv = (x > lim) ? lim : ((x < -lim) ? -lim : x);
    end
  endfunction

  // ---------------------------------------------------------------- RNG (stream 4): g, m/W, v draw indices
  reg rng_en;
  reg [31:0] ix_g, ix_m, ix_v;
  wire [511:0] ug, um, uv;
  wm_rng16 u_rg (.clk(clk), .en(rng_en), .keys(keys), .idx(ix_g), .u(ug));
  wm_rng16 u_rm (.clk(clk), .en(rng_en), .keys(keys), .idx(ix_m), .u(um));
  wm_rng16 u_rv (.clk(clk), .en(rng_en), .keys(keys), .idx(ix_v), .u(uv));

  // ---------------------------------------------------------------- operands of the current block
  reg [255:0] Wq, Sq;   // W (or V-target dst) and V-target src
  reg [255:0] aq;
  reg [255:0] gq_m;
  reg signed [EW-1:0] gq_e;
  reg vld[0:15];
  always @* begin : loop_l_1 integer l; for (l = 0; l < 16; l = l + 1) vld[l] = (to_u10(j) * 10'd16 + to_s10(l)) < d[`WM_OPT_DESC_COLS]; end

  // per-tensor scalars
  reg signed [31:0] Em, Tn, Ew_, mtop, mxer, Tmax, wtop, wxer;
  reg anym, anyv, anyw;
  wire  grp = d[`WM_OPT_DESC_GRP];

  // ---------------------------------------------------------------- ADAM block datapath
  reg signed [63:0] gc[0:15];            // clipped gradient (16 bits)
  reg signed [31:0] eg;
  reg signed [63:0] msum[0:15], mnew[0:15], vm[0:15], wacc[0:15], wnew[0:15];
  reg signed [31:0] erm[0:15], erw[0:15], ve[0:15], lsn[0:15];
  reg [7:0] cnew[0:15];
  reg nzv[0:15];
  always @* begin : loop_l_2
    integer l;
    reg signed [63:0] p[0:15];
    reg [6:0] mb;
    integer s;
    // g = requant(g * c, 16, stochastic) per block (all 16 lanes take part)
    mb = 0;
    for (l = 0; l < 16; l = l + 1) begin
      p[l] = to_s64($signed(gq_m[16*l +: 16])) * to_s64(cm[grp]);
      if (bl(p[l]) > mb) mb = bl(p[l]);
    end
    s = (to_s32(mb) > 15) ? to_s32(mb) - 15 : 0;
    for (l = 0; l < 16; l = l + 1) gc[l] = clampv(srsh(p[l], s, ug[32*l +: 32]), 16);
    eg = to_s32(gq_e) + to_s32(ce[grp]) + s;
    for (l = 0; l < 16; l = l + 1) begin : calc_3
      reg signed [63:0] A, B, t2, mo, Ws, d1;  // A/B: aligned operands
      reg signed [7:0] mold, mn8;
      reg [7:0] cold;
      reg signed [31:0] e2, lso, er1, e1, k;
      reg [6:0] kk;
      reg [5:0] f6;
      reg signed [31:0] lv;
      reg [7:0] cu;
      reg signed [31:0] ls;
      reg signed [63:0] v1;
      A = 0; B = 0; t2 = 0; mo = 0; Ws = 0; d1 = 0; e2 = 0; lso = 0; er1 = 0; e1 = 0; k = 0;
      kk = 0; f6 = 0; lv = 0; cu = 0; ls = 0; v1 = 0;
      msum[l] = 0; mnew[l] = 0; vm[l] = 0; wacc[l] = 0; wnew[l] = 0; erm[l] = 0; erw[l] = 0; ve[l] = 0;
      lsn[l] = 0; cnew[l] = 0; nzv[l] = 1'b0;
      mold = $signed(aq[8*l +: 8]);
      cold = aq[128 + 8*l +: 8];
      // m = b1 m + (1 - b1) g, exact
      align(to_s64(mold) * B1_16, to_s32(mexp[d[`WM_OPT_DESC_TI]]) - 16, gc[l] * (65536 - B1_16), eg - 16, A, B, erm[l]);
      msum[l] = A + B;
      k = Em - erm[l];
      mnew[l] = clampv((k >= 0) ? srsh(msum[l], k, um[32*l +: 32]) : (msum[l] <<< ((-k > 62) ? 62 : -k)), 8);
      // v = b2 v + (1 - b2) g^2; sqrt(v) as log8
      t2 = gc[l] * gc[l] * (64'sd16777216 - B2_24);
      e2 = 2 * eg - 24;
      if (fresh[d[`WM_OPT_DESC_TI]]) begin vm[l] = t2; ve[l] = e2; end
      else begin
        lso = tT[d[`WM_OPT_DESC_TI]] - to_s32(cold);
        align(to_s64(p8_t(lso[2:0])) * B2_24, (lso >>> 3) - 15 - 24, t2, e2, A, B, ve[l]);
        vm[l] = A + B;
      end
      nzv[l] = vld[l] && (vm[l] > 0);
      begin
        v1 = (vm[l] > 0) ? vm[l] : 64'sd1;
        kk = bl(v1) - 7'd1;
        f6 = (kk >= 7'd6) ? to_s6(v1 >>> (kk - 7'd6)) : to_s6(v1 <<< (7'd6 - kk));
        lv = (ve[l] + to_s32(kk)) * 256 + to_s32(lg64_t(f6));
        lsn[l] = (lv + to_s32(uv[32*l +: 32] >> 27)) >>> 5;
      end
      cnew[l] = !nzv[l] ? 8'd255 : ((Tn - lsn[l] < 0) ? 8'd0 : ((Tn - lsn[l] > 255) ? 8'd255 : to_s8(Tn - lsn[l])));
      // w = w - alpha * m / s (- lr wd w), exact; uses the new m (memory) and code (pass 3: cnew, pass 4: memory)
      mn8 = $signed(aq[8*l +: 8]);
      begin
        cu = (pass == 2'd2) ? cnew[l] : cold;
        ls = Tn - to_s32(cu);
        d1 = to_s64(mn8) * to_s64(n16_t(ls[3:0])) * to_s64(am_[grp]);
        e1 = to_s32(mexp[d[`WM_OPT_DESC_TI]]) - (ls >>> 4) - 15 + to_s32(ae[grp]);
      end
      Ws = to_s64($signed(Wq[16*l +: 16]));
      align(Ws, to_s32($signed(texp[24*(d[`WM_OPT_DESC_TI]) +: 24])), d1, e1, A, B, er1);
      wacc[l] = A - B;
      erw[l] = er1;
      if (!grp) begin
        align(wacc[l], er1, Ws * to_s64($signed(cfg[`WM_OPT_CFG_LW_M])), to_s32($signed(texp[24*(d[`WM_OPT_DESC_TI]) +: 24])) + to_s32($signed(cfg[`WM_OPT_CFG_LW_E])), A, B, erw[l]);
        wacc[l] = A - B;
      end
      k = Ew_ - erw[l];
      wnew[l] = clampv((k >= 0) ? srsh(wacc[l], k, um[32*l +: 32]) : (wacc[l] <<< ((-k > 62) ? 62 : -k)), 16);
    end
  end

  // ---------------------------------------------------------------- V target datapath
  reg signed [63:0] vsum[0:15], vnew[0:15];
  reg signed [31:0] er2[0:15];
  always @* begin : loop_l_4
    integer l;
    for (l = 0; l < 16; l = l + 1) begin : calc_5
      reg signed [63:0] A, B, df;
      reg signed [31:0] er, k;
      align(to_s64($signed(Sq[16*l +: 16])), to_s32($signed(texp[24*(d[`WM_OPT_DESC_TI2]) +: 24])), to_s64($signed(Wq[16*l +: 16])), to_s32($signed(texp[24*(d[`WM_OPT_DESC_TI]) +: 24])), A, B, er);
      df = (A - B) * TAU;
      align(to_s64($signed(Wq[16*l +: 16])), to_s32($signed(texp[24*(d[`WM_OPT_DESC_TI]) +: 24])), df, er - 16, A, B, er2[l]);
      vsum[l] = A + B;
      k = Ew_ - er2[l];
      vnew[l] = clampv((k >= 0) ? srsh(vsum[l], k, um[32*l +: 32]) : (vsum[l] <<< ((-k > 62) ? 62 : -k)), 16);
    end
  end

  // ---------------------------------------------------------------- scalar unit: wide divider, isqrt
  reg dv_start;
  wire dv_done, dv_busy;
  reg [95:0] dv_n;
  wire [95:0] dv_q;
  reg [63:0] dv_d;
  wire [63:0] dv_r;
  wm_div #(.WN(96), .WD(64)) u_div (.clk(clk), .rst_n(rst_n), .start(dv_start), .n(dv_n), .d(dv_d), .busy(dv_busy),
                                    .done(dv_done), .q(dv_q), .r(dv_r));
  reg sq_start;
  wire sq_done, sq_busy;
  reg [95:0] sq_v;
  wire [47:0] sq_root;
  wm_isqrt #(.W(96)) u_sq (.clk(clk), .rst_n(rst_n), .start(sq_start), .v(sq_v), .busy(sq_busy), .done(sq_done),
                           .root(sq_root));
  // frac16 job: x = fN / fD * 2^fsh
  reg [95:0] fN, fdrop;
  reg [63:0] fD;
  reg signed [31:0] fsh, fe;
  reg signed [15:0] fm;
  function automatic integer bl96(input [95:0] x);
    integer b;
    integer i;
    begin
      b = 0;
      for (i = 0; i < 96; i = i + 1) if (x[i]) b = i + 1;
      bl96 = b;
    end
  endfunction
  // clip accumulators
  reg signed [31:0] cmx;
  reg cany;
  reg [63:0] tot;
  reg [32:0] np1, np2;
  always @* begin
    np1 = to_u33((to_u72(p1[grp]) * to_u72(B1_32) + (72'd1 << 31)) >> 32);
    np2 = to_u33((to_u72(p2[grp]) * to_u72(B2_32) + (72'd1 << 31)) >> 32);
  end

  // ---------------------------------------------------------------- memory ports
  reg [WA-1:0] wadr, sadr;
  reg [3:0] wrot_;
  always @* begin : loop_l_6
    integer l;
    wadr  = d[`WM_OPT_DESC_BIAS] ? to_uWA(d[`WM_OPT_DESC_W_BASE]) + to_uWA(j) : to_uWA(d[`WM_OPT_DESC_W_BASE]) + to_uWA(to_u10(j) * d[`WM_OPT_DESC_ROWS]) + to_uWA(r);
    sadr  = d[`WM_OPT_DESC_BIAS] ? to_uWA(d[`WM_OPT_DESC_W2_BASE]) + to_uWA(j) : to_uWA(d[`WM_OPT_DESC_W2_BASE]) + to_uWA(to_u10(j) * d[`WM_OPT_DESC_ROWS]) + to_uWA(r);
    wrot_ = d[`WM_OPT_DESC_BIAS] ? j[3:0] : r[3:0];
    ga    = (d[`WM_OPT_DESC_OP] == OPT_CLIP) ? to_uGA(d[`WM_OPT_DESC_G_BASE]) + to_uGA(to_u32(r) * 64 + to_u32(j))     // CLIP: linear block index (r:j)
                                : to_uGA(d[`WM_OPT_DESC_G_BASE]) + to_uGA(to_u32(r) * to_u32(nb) + to_u32(j));
    w_re = 1'b0; w_raddr = wadr; w_rot = wrot_;
    if (st == S_W_RD) begin
      w_re = (d[`WM_OPT_DESC_OP] == OPT_ADAM) || (d[`WM_OPT_DESC_OP] == OPT_VTGT);
      w_raddr = (d[`WM_OPT_DESC_OP] == OPT_VTGT) ? sadr : wadr;
    end
    if (st == S_W_RD2) w_re = 1'b1;
    g_re = (st == S_W_RD && d[`WM_OPT_DESC_OP] == OPT_ADAM) || (st == S_C_RD);
    g_raddr = ga;
    rng_en = (st == S_W_RD);
    ix_g = base + to_u32(r) * to_u32(nb) * 16 + to_u32(j) * 16;
    ix_m = base + ((d[`WM_OPT_DESC_OP] == OPT_ADAM) ? to_u32(d[`WM_OPT_DESC_ROWS]) * to_u32(nb) * 16 : 32'd0) + to_u32(r) * to_u32(d[`WM_OPT_DESC_COLS]) + to_u32(j) * 16
           + ((d[`WM_OPT_DESC_OP] == OPT_ADAM && pass == 2'd3) ? 32'sd2 * to_u32(d[`WM_OPT_DESC_ROWS]) * to_u32(d[`WM_OPT_DESC_COLS]) : 32'd0);
    ix_v = base + to_u32(d[`WM_OPT_DESC_ROWS]) * to_u32(nb) * 16 + to_u32(d[`WM_OPT_DESC_ROWS]) * to_u32(d[`WM_OPT_DESC_COLS]) + to_u32(r) * to_u32(d[`WM_OPT_DESC_COLS]) + to_u32(j) * 16;
    w_we = 1'b0; w_waddr = wadr; w_wrot = wrot_;
    g_we = 1'b0; g_waddr = ga;
    g_we_ = E_ZERO;
    for (l = 0; l < 16; l = l + 1) begin
      g_wm[16*l +: 16] = 0;
      w_wdata[16*l +: 16] = !vld[l] ? 16'sd0 : ((d[`WM_OPT_DESC_OP] == OPT_VTGT) ? to_s16(vnew[l]) : to_s16(wnew[l]));
    end
    if (st == S_W_EX) begin
      w_we = (d[`WM_OPT_DESC_OP] == OPT_ADAM && pass == 2'd3) || (d[`WM_OPT_DESC_OP] == OPT_VTGT && pass == 2'd1);
      g_we = (d[`WM_OPT_DESC_OP] == OPT_ADAM && pass == 2'd3);
    end
    if (st == S_CLR) begin g_we = 1'b1; g_waddr = to_uGA(d[`WM_OPT_DESC_G_BASE]) + to_uGA(ck); end
  end

  // ---------------------------------------------------------------- control
  wire last_blk;
  assign last_blk = (j == nb - 1) && (r == d[`WM_OPT_DESC_ROWS] - 1);
  reg [1:0] fret;                        // frac16 caller: 0 clip, 1 alpha

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0; dv_start <= 1'b0; sq_start <= 1'b0;
    end else begin
      done <= 1'b0; dv_start <= 1'b0; sq_start <= 1'b0;
      case (st)
        S_IDLE: if (start) begin
          d <= desc; r <= 0; j <= 0; pass <= 0; base <= ctr4;
          cmx <= -to_s32(1 << 30); cany <= 1'b0; tot <= 0;
          mtop <= -to_s32(1 << 30); mxer <= -to_s32(1 << 30); anym <= 1'b0;
          Tmax <= -to_s32(1 << 30); anyv <= 1'b0; wtop <= -to_s32(1 << 30); wxer <= -to_s32(1 << 30); anyw <= 1'b0;
          case (desc[`WM_OPT_DESC_OP])
            OPT_CLIP:  st <= S_C_RD;
            OPT_ALPHA: st <= S_A_P;
            OPT_CLR:   begin st <= S_CLR; ck <= 0; end
            default:   st <= S_W_RD;
          endcase
        end

        // ---- CLIP: pass 0 max(2e + bitlen S), pass 1 sum of S at E_c = max - 47
        S_C_RD: st <= S_C_EX;
        S_C_EX: begin : loop_l_7
          integer l;
          reg [63:0] S;
          reg signed [31:0] ex;
          S = 0;
          for (l = 0; l < 16; l = l + 1) S = S + to_s64(to_s32($signed(g_rm[16*l +: 16])) * to_s32($signed(g_rm[16*l +: 16])));
          ex = 2 * to_s32(g_re_);
          if (pass == 2'd0) begin
            if (S != 0) begin
              cany <= 1'b1;
              if (ex + to_s32(bl(to_u64(S))) > cmx) cmx <= ex + to_s32(bl(to_u64(S)));
            end
          end else tot <= tot + to_s64(sh(to_u64(S), ex - (cmx - 47)));
          if ({r, j} == to_u16(d[`WM_OPT_DESC_G_CNT] - 1)) begin
            r <= 0; j <= 0;
            if (pass == 2'd0 && cany | (S != 0)) begin pass <= 2'd1; st <= S_C_RD; end
            else st <= S_C_FIN;
          end else begin
            {r, j} <= {r, j} + 1'b1;
            st <= S_C_RD;
          end
        end
        S_C_FIN: begin
          if (pass == 2'd0) begin                                         // all zero: c = 1
            fN <= 96'd1; fD <= 64'd1; fsh <= 0; fret <= 2'd0; st <= S_F_INIT;
          end else begin : calc_8
            reg signed [31:0] ec;
            reg [63:0] t;
            ec = cmx - 47; t = tot;
            if (ec[0]) begin t = t << 1; ec = ec - 1; end
            cmx <= ec;                                                    // even E_c
            sq_v <= {t, 32'd0}; sq_start <= 1'b1; st <= S_C_SQ;
          end
        end
        S_C_SQ: if (sq_done) begin : calc_9
          reg signed [31:0] s16;
          reg [127:0] lhs, rhs;
          s16 = 16 - (cmx >>> 1);
          // c = min(1, C / (root 2^(E_c/2 - 16))) = min(1, C 2^s16 / root)
          lhs = (s16 >= 0) ? ((s16 > 100) ? {128{1'b1}} : to_u128(grp ? cfg[`WM_OPT_CFG_CLIP_V] : cfg[`WM_OPT_CFG_CLIP_WM]) << s16)
                           : to_u128(grp ? cfg[`WM_OPT_CFG_CLIP_V] : cfg[`WM_OPT_CFG_CLIP_WM]);
          rhs = (s16 >= 0) ? to_u128(sq_root) : ((-s16 > 70) ? {128{1'b1}} : to_u128(sq_root) << (-s16));
          if (lhs >= rhs) begin fN <= 96'd1; fD <= 64'd1; fsh <= 0; end
          else begin fN <= to_u96(grp ? cfg[`WM_OPT_CFG_CLIP_V] : cfg[`WM_OPT_CFG_CLIP_WM]); fD <= to_u64(sq_root); fsh <= s16; end
          fret <= 2'd0; st <= S_F_INIT;
        end

        // ---- ALPHA
        S_A_P: begin
          p1[grp] <= np1; p2[grp] <= np2;
          sq_v <= to_u96((64'h1_0000_0000 - to_u64(np2)) << 32); sq_start <= 1'b1;
          st <= S_A_SQ;
        end
        S_A_SQ: if (sq_done) begin
          fN <= to_u96(cfg[`WM_OPT_CFG_LR_M]) * to_u96(sq_root); fD <= 64'h1_0000_0000 - to_u64(p1[grp]); fsh <= to_s32($signed(cfg[`WM_OPT_CFG_LR_E]));
          fret <= 2'd1; st <= S_F_INIT;
        end

        // ---- frac16: e from bit lengths (x / 2^e >= 2^16), then e = e + 1 until x / 2^e <= 32767
        S_F_INIT: begin fe <= to_s32(bl96(fN)) - to_s32(bl96(to_u96(fD))) + fsh - 17; st <= S_F_DIV; end
        S_F_DIV: begin : calc_10
          reg signed [31:0] k;
          k = fsh - fe + 1;
          if (k >= 0) begin dv_n <= fN << k; fdrop <= 0; end
          else begin dv_n <= fN >> (-k); fdrop <= fN & ((96'd1 << (-k)) - 1); end
          dv_d <= fD; dv_start <= 1'b1; st <= S_F_WAIT;
        end
        S_F_WAIT: if (dv_done) begin
          if (dv_q < 96'd65534 || (dv_q == 96'd65534 && dv_r == 0 && fdrop == 0)) begin
            fm <= to_u16((dv_q + 1) >> 1);
            if (fret == 2'd0) begin cm[grp] <= to_u16((dv_q + 1) >> 1); ce[grp] <= to_s24(fe); end
            else              begin am_[grp] <= to_u16((dv_q + 1) >> 1); ae[grp] <= to_s24(fe); end
            st <= S_FIN;
          end else begin fe <= fe + 1; st <= S_F_DIV; end
        end

        // ---- ADAM / VTGT sweeps
        S_W_RD: st <= (d[`WM_OPT_DESC_OP] == OPT_VTGT) ? S_W_RD2 : S_W_EX;
        S_W_RD2: begin Sq <= w_rdata; st <= S_W_EX; end
        S_W_EX: begin
          if (d[`WM_OPT_DESC_OP] == OPT_ADAM) begin
            case (pass)
              2'd0: begin mtop <= mtop_n; mxer <= mxer_n; anym <= anym_n; end
              2'd1: begin Tmax <= Tmax_n; anyv <= anyv_n; end
              2'd2: begin wtop <= wtop_n; wxer <= wxer_n; anyw <= anyw_n; end
              default: ;
            endcase
            if (pass == 2'd1) begin : loop_l_11
              integer l;
              reg [127:0] mw;
              for (l = 0; l < 16; l = l + 1) mw[8*l +: 8] = to_s8(mnew[l]);
`ifndef WM_SRAM_MACRO
              amem[ga][127:0] <= mw;
`endif
            end
            if (pass == 2'd2) begin : loop_l_12
              integer l;
              reg [127:0] cw;
              for (l = 0; l < 16; l = l + 1) cw[8*l +: 8] = cnew[l];
`ifndef WM_SRAM_MACRO
              amem[ga][255:128] <= cw;
`endif
            end
          end else if (pass == 2'd0) begin
            wtop <= wtop_n; wxer <= wxer_n; anyw <= anyw_n;
          end
          // next block / sweep
          if (last_blk) begin
            r <= 0; j <= 0;
            st <= S_W_RD;
            if (d[`WM_OPT_DESC_OP] == OPT_ADAM) begin
              case (pass)
                2'd0: ;
                2'd1: mexp[d[`WM_OPT_DESC_TI]] <= to_s24(Em);
                2'd2: begin tT[d[`WM_OPT_DESC_TI]] <= Tn; fresh[d[`WM_OPT_DESC_TI]] <= 1'b0; end
                default: begin
                  texp[24*(d[`WM_OPT_DESC_TI]) +: 24] <= to_s24(Ew_);
                  ctr4 <= base + to_u32(d[`WM_OPT_DESC_ROWS]) * to_u32(nb) * 16 + 32'd3 * to_u32(d[`WM_OPT_DESC_ROWS]) * to_u32(d[`WM_OPT_DESC_COLS]);
                  st <= S_FIN;
                end
              endcase
              pass <= pass + 1'b1;
            end else begin
              if (pass == 2'd1) begin
                texp[24*(d[`WM_OPT_DESC_TI]) +: 24] <= to_s24(Ew_);
                ctr4 <= base + to_u32(d[`WM_OPT_DESC_ROWS]) * to_u32(d[`WM_OPT_DESC_COLS]);
                st <= S_FIN;
              end
              pass <= pass + 1'b1;
            end
          end else begin
            if (j == nb - 1) begin j <= 0; r <= r + 1'b1; end
            else j <= j + 1'b1;
            st <= S_W_RD;
          end
        end
        // ---- CLR: one gradient block per cycle (buffer emptied by g_we, AdamW bytes zeroed)
        S_CLR: begin
`ifndef WM_SRAM_MACRO
          amem[to_uGA(d[`WM_OPT_DESC_G_BASE]) + to_uGA(ck)] <= 0;
`endif
          ck <= ck + 1'b1;
          if (ck == to_u16(d[`WM_OPT_DESC_G_CNT]) - 1'b1 || d[`WM_OPT_DESC_G_CNT] == 0) begin : loop_t_13
            integer t;
            for (t = 0; t < 64; t = t + 1) begin mexp[t] <= 0; tT[t] <= 0; fresh[t] <= 1'b1; end
            st <= S_FIN;
          end
        end
        S_FIN: begin done <= 1'b1; st <= S_IDLE; end
        default: st <= S_IDLE;
      endcase
      if (ah_we) begin
        if (ah_sel) tT[ah_ti] <= to_s32(ah_wdata);
        else begin mexp[ah_ti] <= to_s24($signed(ah_wdata[15:0])); fresh[ah_ti] <= ah_wdata[16]; end
      end
`ifndef WM_SRAM_MACRO
      if (am_we) begin
        if (am_half) amem[am_addr][255:128] <= am_wdata;
        else         amem[am_addr][127:0]   <= am_wdata;
      end
`endif
      if (tx_we) texp[24*tx_idx +: 24] <= tx_data;
      if (rw_we) begin : loop_q_14
        integer q;
        if (rw_idx == to_s6(SR_CTR4)) ctr4 <= rw_data;
        for (q = 0; q < 4; q = q + 1) begin : calc_15
          reg [32:0] cur;
          cur = (q[0] == 0) ? p1[q >> 1] : p2[q >> 1];
          if (rw_idx == to_s6(SR_P + 2 * q))     cur[31:0] = rw_data;
          if (rw_idx == to_s6(SR_P + 2 * q + 1)) cur[32]   = rw_data[0];
          if (rw_idx == to_s6(SR_P + 2 * q) || rw_idx == to_s6(SR_P + 2 * q + 1)) begin
            if (q[0] == 0) p1[q >> 1] <= cur; else p2[q >> 1] <= cur;
          end
        end
      end
    end
  end
  assign ctr4_o = ctr4;
  assign ah_rdata[32*0 +: 32] = {15'd0, fresh[ah_ti], to_s16(mexp[ah_ti])};
  assign ah_rdata[32*1 +: 32] = to_s32(tT[ah_ti]);
`ifdef WM_SRAM_MACRO
  // AdamW block memory as two 128-bit SRAMs (m bytes, codes). Writers (ADAM sweep pass 1 / 2, CLR, host DMA) and
  // readers (S_W_RD, host DMA) never overlap in time: one read port whose held output serves both am_rq and aq.
  reg            a_lo_we, a_hi_we, a_re;
  reg  [GA-1:0]  a_wa, a_ra;
  reg  [127:0]   a_lo_wd, a_hi_wd;
  wire [255:0]   a_q;
  always @* begin : am_port
    integer l;
    a_lo_we = 1'b0; a_hi_we = 1'b0; a_wa = am_addr; a_lo_wd = am_wdata; a_hi_wd = am_wdata;
    if (st == S_W_EX && d[`WM_OPT_DESC_OP] == OPT_ADAM && pass == 2'd1) begin
      a_lo_we = 1'b1; a_wa = ga;
      for (l = 0; l < 16; l = l + 1) a_lo_wd[8*l +: 8] = to_s8(mnew[l]);
    end
    if (st == S_W_EX && d[`WM_OPT_DESC_OP] == OPT_ADAM && pass == 2'd2) begin
      a_hi_we = 1'b1; a_wa = ga;
      for (l = 0; l < 16; l = l + 1) a_hi_wd[8*l +: 8] = cnew[l];
    end
    if (st == S_CLR) begin
      a_lo_we = 1'b1; a_hi_we = 1'b1; a_wa = to_uGA(d[`WM_OPT_DESC_G_BASE]) + to_uGA(ck); a_lo_wd = 0; a_hi_wd = 0;
    end
    if (am_we) begin
      a_wa = am_addr;
      if (am_half) begin a_hi_we = 1'b1; a_hi_wd = am_wdata; end
      else         begin a_lo_we = 1'b1; a_lo_wd = am_wdata; end
    end
    a_re = am_re || st == S_W_RD;
    a_ra = am_re ? am_addr : ga;
  end
  wm_sram #(.DEPTH(GDEPTH), .W(128)) u_am_lo (
    .clk(clk), .re(a_re), .raddr(a_ra), .rdata(a_q[127:0]), .we(a_lo_we), .waddr(a_wa), .wdata(a_lo_wd));
  wm_sram #(.DEPTH(GDEPTH), .W(128)) u_am_hi (
    .clk(clk), .re(a_re), .raddr(a_ra), .rdata(a_q[255:128]), .we(a_hi_we), .waddr(a_wa), .wdata(a_hi_wd));
  always @* am_rq = a_q;
`ifndef SYNTHESIS
  always @(posedge clk) if (am_re && st == S_W_RD) $display("ERROR: AdamW memory: two reads in one cycle");
`endif
`else
  always @(posedge clk) if (am_re) am_rq <= amem[am_addr];
`endif
  assign pw_o[33*0 +: 33] = p1[0];
  assign pw_o[33*1 +: 33] = p2[0];
  assign pw_o[33*2 +: 33] = p1[1];
  assign pw_o[33*3 +: 33] = p2[1];

  // pass-dependent tensor scalars
  always @(posedge clk) begin
    if (st == S_IDLE && start) begin Em <= 0; Tn <= 0; Ew_ <= 0; end
    if (st == S_W_EX && last_blk) begin
      if (d[`WM_OPT_DESC_OP] == OPT_ADAM && pass == 2'd0)
        Em <= anym_n ? mtop_n - 7 : mxer_n;
      if (d[`WM_OPT_DESC_OP] == OPT_ADAM && pass == 2'd1) Tn <= anyv_n ? Tmax_n : 0;
      if ((d[`WM_OPT_DESC_OP] == OPT_ADAM && pass == 2'd2) || (d[`WM_OPT_DESC_OP] == OPT_VTGT && pass == 2'd0))
        Ew_ <= anyw_n ? wtop_n - 15 : wxer_n;
    end
  end
  always @* begin : loop_l_16
    integer l;
    anym_n = anym;
    mtop_n = mtop; mxer_n = mxer; Tmax_n = Tmax; wtop_n = wtop; wxer_n = wxer; anyv_n = anyv; anyw_n = anyw;
    for (l = 0; l < 16; l = l + 1) if (vld[l]) begin
      if (d[`WM_OPT_DESC_OP] == OPT_ADAM) begin
        if (erm[l] > mxer_n) mxer_n = erm[l];
        if (msum[l] != 0) begin anym_n = 1'b1; if (erm[l] + to_s32(bl(msum[l])) > mtop_n) mtop_n = erm[l] + to_s32(bl(msum[l])); end
        if (nzv[l]) begin anyv_n = 1'b1; if (lsn[l] > Tmax_n) Tmax_n = lsn[l]; end
        if (erw[l] > wxer_n) wxer_n = erw[l];
        if (wacc[l] != 0) begin anyw_n = 1'b1; if (erw[l] + to_s32(bl(wacc[l])) > wtop_n) wtop_n = erw[l] + to_s32(bl(wacc[l])); end
      end else begin
        if (er2[l] > wxer_n) wxer_n = er2[l];
        if (vsum[l] != 0) begin anyw_n = 1'b1; if (er2[l] + to_s32(bl(vsum[l])) > wtop_n) wtop_n = er2[l] + to_s32(bl(vsum[l])); end
      end
    end
  end

  // operand landing (one cycle after the reads)
`ifdef WM_SRAM_MACRO
  always @* aq = a_q;
`else
  always @(posedge clk) if (st == S_W_RD) aq <= amem[ga];
`endif
  always @* begin
    Wq = w_rdata;
    gq_m = g_rm;
    gq_e = g_re_;
  end
endmodule
