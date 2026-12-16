// Matrix engine (spec 6.4-6.6): 16 x 8 MAC array, skewed weight memory, lane memory, accumulator scratch,
// requant pass and gradient-buffer accumulation. Executes one layer operation (mx_desc_t) per start pulse.
//
//   F  y_b = W x_b + b      tiles of 16 output rows; K cycles per tile (+1 bias fetch); drain adds the aligned bias,
//                           saturates to 40 bits and tracks the per-lane max bit length; requant pass (nearest).
//   B  dx_b = W^T d_b       tiles of 16 output columns; M cycles per tile; requant pass (stochastic, stream 3).
//   G  gbuf = gbuf + sum_b d'_b (x) x_b   groups of 8 rows x 16 columns; nl cycles per tile; each finished row of a tile
//                           is one 16-element gradient block (wm_gbuf_add). Then the bias pass: per 16-element block
//                           sum_b shift(d_b, e_d,b - erb) -> wm_gbuf_add.
//                           With nbat > 0 the sums run over nbat + 1 batches of nl lanes (x and delta of batch k at
//                           in_addr + k xs, d_addr + k ds): one exponent pre-pass over all batches gives er and erb,
//                           each tile reloads the deltas per batch, and each block is rounded into the buffer once.
//
// Pipeline: issue (memory reads) -> M stage (operands, MAC) -> d_go (copy accumulators to the shadow) -> drain.
// A tile's last operation is issued no sooner than n_drain cycles after the previous one (lgap), so the shadow
// register is overwritten only after the previous drain has read its last lane.
// Memories are behavioral arrays (tb loads/checks them hierarchically); they map to SRAM macros later.
module wm_matrix_engine
#(
  parameter integer WDEPTH = 4096,
  parameter integer LDEPTH = 256,
  parameter integer GDEPTH = 4096,
  parameter integer SCR_T  = 32          // 16-row tiles per lane in the scratch (512 rows)
) (
  input wire clk,
  input wire rst_n,
  input wire start,
  input wire [254:0] desc,
  input wire [95:0] keys,      // stream-3 round keys
  output wire busy,
  output reg done,
  output wire sat,           // pulse: an F/B accumulator (+ bias) was clamped to 40 bits (golden saturate)
  // shared lane memory (wm_lmem in the core) and exponent memory (indexed by vector address)
  output wire lm_re,
  output wire [$clog2(LDEPTH)-1:0] lm_raddr,
  input wire [2047:0] lm_rdata,
  output wire lm_we,
  output wire [2:0] lm_wlane,
  output wire [$clog2(LDEPTH)-1:0] lm_waddr,
  output wire [255:0] lm_wdata,
  input wire [((8 * LDEPTH) * 24) - 1:0] expf,
  output reg ex_we,
  output reg [2:0] ex_lane,
  output reg [$clog2(LDEPTH)-1:0] ex_addr,
  output reg signed [24-1:0] ex_wdata,
  // optimizer access while the engine is idle: weight rows and gradient blocks
  input wire x_wre,
  input wire [$clog2(WDEPTH)-1:0] x_wraddr,
  input wire [3:0] x_wrot,
  output wire [255:0] x_wrdata,
  input wire x_wwe,
  input wire [$clog2(WDEPTH)-1:0] x_wwaddr,
  input wire [3:0] x_wwrot,
  input wire [255:0] x_wwdata,
  input wire x_gre,
  input wire [$clog2(GDEPTH)-1:0] x_graddr,
  output reg [255:0] x_grm,
  output reg signed [24-1:0] x_gre_,
  input wire x_gwe,
  input wire [$clog2(GDEPTH)-1:0] x_gwaddr,
  input wire [255:0] x_gwm,
  input wire signed [24-1:0] x_gwe_
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  genvar b, r, l;

  localparam integer WA = $clog2(WDEPTH);
  localparam integer LA = $clog2(LDEPTH);
  localparam integer GA = $clog2(GDEPTH);
  // Explicit width and signedness of intermediate results.
  function automatic [LA-1:0] to_uLA(input [LA-1:0] value);
    to_uLA = value;
  endfunction
  function automatic [WA-1:0] to_uWA(input [WA-1:0] value);
    to_uWA = value;
  endfunction
  function automatic [9:0] to_u10(input [9:0] value);
    to_u10 = value;
  endfunction
  function automatic signed [9:0] to_s10(input signed [9:0] value);
    to_s10 = value;
  endfunction
  function automatic signed [31:0] to_s32(input signed [31:0] value);
    to_s32 = value;
  endfunction
  function automatic signed [19:0] to_s20(input signed [19:0] value);
    to_s20 = value;
  endfunction
  function automatic signed [2:0] to_s3(input signed [2:0] value);
    to_s3 = value;
  endfunction
  function automatic signed [47:0] to_s48(input signed [47:0] value);
    to_s48 = value;
  endfunction
  function automatic signed [39:0] to_s40(input signed [39:0] value);
    to_s40 = value;
  endfunction
  function automatic [6:0] to_u7(input [6:0] value);
    to_u7 = value;
  endfunction
  function automatic [GA-1:0] to_uGA(input [GA-1:0] value);
    to_uGA = value;
  endfunction
  function automatic [31:0] to_u32(input [31:0] value);
    to_u32 = value;
  endfunction
  function automatic [($clog2(LDEPTH))-1:0] to_uclog2_LDEPTH(input [($clog2(LDEPTH))-1:0] value);
    to_uclog2_LDEPTH = value;
  endfunction
  function automatic [23:0] to_u24(input [23:0] value);
    to_u24 = value;
  endfunction
  function automatic [3:0] to_u4(input [3:0] value);
    to_u4 = value;
  endfunction
  function automatic [2:0] to_u3(input [2:0] value);
    to_u3 = value;
  endfunction

  localparam signed [47:0] LIM40 = 48'sd549755813887;   // 2^39 - 1

  localparam [2:0] S_IDLE = 3'd0, S_SETUP = 3'd1, S_GEX = 3'd2, S_RUN = 3'd3, S_FLUSH = 3'd4,
                     S_RQ = 3'd5, S_BIAS = 3'd6, S_FIN = 3'd7;
  localparam [1:0] K_MAC = 2'd0, K_BIASF = 2'd1, K_DLOAD = 2'd2;

  reg [2:0] st;
  reg [254:0] d;

  reg [2:0] b1_b;
  // ---------------------------------------------------------------- memories
  reg w_re, w_col;
  reg [WA-1:0] w_addr;
  reg [3:0] w_rot;
  wire [255:0] wr;
  wire signed [15:0] w_wdata[0:15];
  generate
    for (l = 0; l < 16; l = l + 1) begin : unused_write_data
      assign w_wdata[l] = 16'sd0;
    end
  endgenerate
  // write port: unused by the matrix engine (host LOAD and the optimizer drive it in later phases)
  wire idle;
  assign idle = (st == S_IDLE);
  wm_wmem #(.DEPTH(WDEPTH)) u_wmem (.clk(clk), .re(idle ? x_wre : w_re), .col(idle ? 1'b0 : w_col),
                                    .raddr(idle ? x_wraddr : w_addr), .rot(idle ? x_wrot : w_rot), .rdata(wr),
                                    .we(x_wwe), .waddr(x_wwaddr), .wrot(x_wwrot), .wdata(x_wwdata));
  assign x_wrdata = wr;

  reg l_re, l_we;
  reg [LA-1:0] l_raddr, l_waddr;
  reg [2:0] l_wlane;
  reg signed [15:0] lr[0:7][0:15];
  reg [255:0] l_wdata;
  assign lm_re = l_re; assign lm_raddr = l_raddr; assign lm_we = l_we; assign lm_wlane = l_wlane;
  assign lm_waddr = l_waddr; assign lm_wdata = l_wdata;
  always @* begin : loop_b_l_2 integer b, l; for (b = 0; b < 8; b = b + 1) for (l = 0; l < 16; l = l + 1) lr[b][l] = $signed(lm_rdata[16*((b)*16 + (l)) +: 16]); end
  reg [639:0] scr[0:7][0:(SCR_T)-1];          // accumulator scratch
`ifndef WM_SRAM_MACRO
  reg [255:0] gm_m[0:(GDEPTH)-1];            // gradient buffer: 16-element blocks
  reg signed [EW-1:0] gm_e[0:(GDEPTH)-1];                //   and one exponent per block
`endif

  // ---------------------------------------------------------------- dimensions and exponent setup
  wire [MX_DW-1:0] mt, kt, mg, nout;                 // ceil(M/16), ceil(K/16), ceil(M/8), result length
  assign mt   = (d[`WM_MX_DESC_M] + 10'sd15) >> 4;
  assign kt   = (d[`WM_MX_DESC_K] + 10'sd15) >> 4;
  assign mg   = (d[`WM_MX_DESC_M] + 10'sd7) >> 3;
  assign nout = (d[`WM_MX_DESC_MODE] == MX_F) ? d[`WM_MX_DESC_M] : d[`WM_MX_DESC_K];

  reg signed [EW-1:0] ex[0:7];                       // lane exponents of the input vector (F/B)
  reg signed [EW-1:0] er[0:7], ka[0:7], kb[0:7], sh[0:7], shb;
  wire signed [EW-1:0] er_g, erb;
  reg signed [EW-1:0] gx_eb, gx_ed;                 // G pre-pass: running max of e_d + e_x and of e_d
  reg [4:0] gk;                               // G pre-pass batch
  reg [4:0] m_k, b1_k;                        // batch of the M-stage delta load / of the bias-pass read
  assign er_g = gx_eb - 24'sd4;
  assign erb  = gx_ed - 24'sd4;
  always @* begin : loop_b_3
    integer b;
    for (b = 0; b < 8; b = b + 1) begin : calc_4
      reg signed [EW-1:0] ea;
      ea     = ex[b] + $signed(d[`WM_MX_DESC_W_E]);
      er[b]  = (d[`WM_MX_DESC_MODE] == MX_F && d[`WM_MX_DESC_BIAS_EN] && ($signed(d[`WM_MX_DESC_B_E]) - 24'sd23 > ea)) ? $signed(d[`WM_MX_DESC_B_E]) - 24'sd23 : ea;
      ka[b]  = ea - er[b];
      kb[b]  = $signed(d[`WM_MX_DESC_B_E]) - er[b];
      sh[b]  = $signed(expf[24*((b)*LDEPTH + (to_uLA(d[`WM_MX_DESC_D_ADDR]) + to_uLA(m_k * d[`WM_MX_DESC_DS]))) +: 24]) + $signed(expf[24*((b)*LDEPTH + (to_uLA(d[`WM_MX_DESC_IN_ADDR]) + to_uLA(m_k * d[`WM_MX_DESC_XS]))) +: 24]) - er_g;
    end
    shb = $signed(expf[24*((b1_b)*LDEPTH + (to_uLA(d[`WM_MX_DESC_D_ADDR]) + to_uLA(b1_k * d[`WM_MX_DESC_DS]))) +: 24]) - erb;
  end

  // ---------------------------------------------------------------- issue stage
  reg [MX_DW-1:0] it, in_, ig, ib;                  // tile, inner index, row group, lane
  reg [4:0] ik, bk;                           // G: batch (issue, bias pass)
  reg [MX_DW-1:0] bt, bb;                           // bias pass: block, lane
  reg bf, dl;                           // bias fetch / delta load pending
  reg iss_v, iss_last, iss_first, stall, iss_end;
  reg [1:0] iss_kind;
  reg [3:0] iss_sel;
  wire drain_busy;
  reg [3:0] lgap;                             // cycles until another tile may finish (shadow reuse)

  always @* begin
    w_re = 1'b0; w_col = 1'b0; w_addr = 0; w_rot = 0;
    iss_v = 1'b0; iss_kind = K_MAC; iss_first = 1'b0; iss_last = 1'b0; iss_sel = 0; iss_end = 1'b0;
    l_re = 1'b0; l_raddr = 0;
    if (st == S_RUN) begin
      case (d[`WM_MX_DESC_MODE])
        MX_F: if (bf) begin
                iss_v = 1'b1; iss_kind = K_BIASF;
                w_re = 1'b1; w_addr = to_uWA(d[`WM_MX_DESC_B_BASE]) + to_uWA(it); w_rot = it[3:0];
              end else begin
                iss_v = 1'b1; iss_first = (in_ == 0); iss_last = (in_ == d[`WM_MX_DESC_K] - 1); iss_sel = in_[3:0];
                w_re = 1'b1; w_col = 1'b1; w_rot = in_[3:0];
                w_addr = to_uWA(d[`WM_MX_DESC_W_BASE]) + to_uWA((in_ >> 4) * d[`WM_MX_DESC_M]) + to_uWA(it << 4);
                l_re = 1'b1; l_raddr = to_uLA(d[`WM_MX_DESC_IN_ADDR]) + to_uLA(in_ >> 4);
                iss_end = iss_last && (it == mt - 1);
              end
        MX_B: begin
                iss_v = 1'b1; iss_first = (in_ == 0); iss_last = (in_ == d[`WM_MX_DESC_M] - 1); iss_sel = in_[3:0];
                w_re = 1'b1; w_rot = in_[3:0];
                w_addr = to_uWA(d[`WM_MX_DESC_W_BASE]) + to_uWA(it * d[`WM_MX_DESC_M]) + to_uWA(in_);
                l_re = 1'b1; l_raddr = to_uLA(d[`WM_MX_DESC_IN_ADDR]) + to_uLA(in_ >> 4);
                iss_end = iss_last && (it == kt - 1);
              end
        default: if (dl) begin                       // MX_G
                iss_v = 1'b1; iss_kind = K_DLOAD;
                l_re = 1'b1; l_raddr = to_uLA(d[`WM_MX_DESC_D_ADDR]) + to_uLA(ik * d[`WM_MX_DESC_DS]) + to_uLA(ig >> 1);
              end else begin
                iss_v = 1'b1; iss_first = (ib == 0) && (ik == 0);
                iss_last = (ib == to_u10(d[`WM_MX_DESC_NL]) - 1) && (ik == d[`WM_MX_DESC_NBAT]);
                l_re = 1'b1; l_raddr = to_uLA(d[`WM_MX_DESC_IN_ADDR]) + to_uLA(ik * d[`WM_MX_DESC_XS]) + to_uLA(it);
                iss_end = iss_last && (it == kt - 1) && (ig == mg - 1);
              end
      endcase
    end
    if (st == S_BIAS && bt < mt) begin l_re = 1'b1; l_raddr = to_uLA(d[`WM_MX_DESC_D_ADDR]) + to_uLA(bk * d[`WM_MX_DESC_DS]) + to_uLA(bt); end
    stall = iss_v && iss_kind == K_MAC && iss_last && (lgap != 0);
    if (stall) begin iss_v = 1'b0; w_re = 1'b0; l_re = 1'b0; iss_end = 1'b0; end
  end

  // ---------------------------------------------------------------- M stage
  reg m_v, m_first, m_last;
  reg [1:0] m_kind;
  reg [3:0] m_sel;
  reg [MX_DW-1:0] m_tile, m_grp, m_b;
  reg [255:0] p;
  reg [159:0] q;
  wire [5119:0] acc;
  reg [255:0] bias_hold;
  reg signed [19:0] dreg[0:7][0:7];                    // G: shifted deltas, [lane][row in group]
  wire signed [19:0] dsh[0:7][0:7];

  always @* begin : loop_l_b_5
    integer l, b;
    for (l = 0; l < 16; l = l + 1) begin
      if (d[`WM_MX_DESC_MODE] == MX_G) p[16*l +: 16] = ((m_tile << 4) + to_s10(l) < d[`WM_MX_DESC_K]) ? lr[m_b[2:0]][l] : 16'sd0;
      else if (d[`WM_MX_DESC_MODE] == MX_F) p[16*l +: 16] = ((m_tile << 4) + to_s10(l) < d[`WM_MX_DESC_M]) ? $signed(wr[16*l +: 16]) : 16'sd0;
      else p[16*l +: 16] = $signed(wr[16*l +: 16]);
    end
    for (b = 0; b < 8; b = b + 1) begin
      if (d[`WM_MX_DESC_MODE] == MX_G) q[20*b +: 20] = dreg[m_b[2:0]][b];
      else q[20*b +: 20] = (b < to_s32(d[`WM_MX_DESC_NL])) ? to_s20(lr[b][m_sel]) : 20'sd0;
    end
  end
  wm_mac_array u_mac (.clk(clk), .en(m_v && m_kind == K_MAC), .first(m_first), .p(p), .q(q), .acc(acc));

  generate
  for (b = 0; b < 8; b = b + 1) begin : g_dsh
    for (r = 0; r < 8; r = r + 1) begin : g_r
      wm_shift #(.W(16), .WO(20), .KW(EW)) u_s (.x(lr[b][{m_grp[0], to_s3(r)}]), .k(sh[b]), .y(dsh[b][r]));
    end
  end
  endgenerate

  always @(posedge clk) begin : loop_b_r_6
    integer b, r;
    if (m_v && m_kind == K_BIASF) bias_hold <= wr;
    if (m_v && m_kind == K_DLOAD)
      for (b = 0; b < 8; b = b + 1)
        for (r = 0; r < 8; r = r + 1)
          dreg[b][r] <= (b < to_s32(d[`WM_MX_DESC_NL]) && (m_grp << 3) + to_s10(r) < d[`WM_MX_DESC_M]) ? dsh[b][r] : 20'sd0;
  end

  // ---------------------------------------------------------------- drain
  reg d_go, dr_act;
  reg [MX_DW-1:0] d_tile, d_grp, dr_tile, dr_grp;
  reg [2:0] dq;
  reg [5119:0] shadow;
  reg [255:0] dr_bias;
  reg [6:0] maxbl[0:7];
  assign drain_busy = (m_v && m_kind == K_MAC && m_last) || d_go || dr_act;

  // F/B drain lane: align bias, saturate, bit length
  wire signed [47:0] da[0:15], db[0:15];
  reg [639:0] dsat;
  wire [5:0] dbl[0:15];
  reg [6:0] dmax;
  generate
  for (l = 0; l < 16; l = l + 1) begin : g_dr
    wm_shift #(.W(40), .WO(48), .KW(EW)) u_a (.x($signed(shadow[40*((l)*8 + (dq)) +: 40])), .k(ka[dq]), .y(da[l]));
    wm_shift #(.W(16), .WO(48), .KW(EW)) u_b (.x($signed(dr_bias[16*l +: 16])), .k(kb[dq]), .y(db[l]));
    wm_bitlen #(.W(40)) u_bl (.x($signed(dsat[40*l +: 40])), .bl(dbl[l]));
  end
  endgenerate
  reg dclip;
  always @* begin : loop_l_7
    integer l;
    dmax = 0; dclip = 1'b0;
    for (l = 0; l < 16; l = l + 1) begin : calc_8
      reg signed [47:0] s;
      s = (d[`WM_MX_DESC_MODE] == MX_F && d[`WM_MX_DESC_BIAS_EN]) ? da[l] + db[l] : to_s48($signed(shadow[40*((l)*8 + (dq)) +: 40]));
      dsat[40*l +: 40] = (s > LIM40) ? to_s40(LIM40) : ((s < -LIM40) ? to_s40(-LIM40) : to_s40(s));
      if (s > LIM40 || s < -LIM40) dclip = 1'b1;
      if (to_u7(dbl[l]) > dmax) dmax = to_u7(dbl[l]);
    end
  end

  // ---------------------------------------------------------------- gradient buffer path (G drain and bias pass)
  reg g0_v;                           // issue: buffer read this cycle
  reg [GA-1:0] g0_a;
  reg [639:0] g0_g;
  reg signed [EW-1:0] g0_e;
  reg [31:0] g0_idx;
  reg g1_v;
  reg [GA-1:0] g1_a;
  reg [639:0] g1_g;
  reg signed [EW-1:0] g1_e;
  reg [31:0] g1_idx;
  reg [255:0] g1_bm;
  reg signed [EW-1:0] g1_be;
  wire gw_v;
  wire [GA-1:0] gw_a;
  wire [255:0] gw_m;
  wire signed [EW-1:0] gw_e;
  wire [511:0] u;
  reg rng_en;
  reg [31:0] rng_idx;

  always @(posedge clk or negedge rst_n)
    if (!rst_n) g1_v <= 1'b0; else g1_v <= g0_v;
  always @(posedge clk) begin
    g1_a <= g0_a; g1_g <= g0_g; g1_e <= g0_e; g1_idx <= g0_idx;
`ifndef WM_SRAM_MACRO
    if (g0_v) begin g1_bm <= gm_m[g0_a]; g1_be <= gm_e[g0_a]; end
    if (gw_v) begin gm_m[gw_a] <= gw_m; gm_e[gw_a] <= gw_e; end
    if (x_gre) begin x_grm <= gm_m[x_graddr]; x_gre_ <= gm_e[x_graddr]; end
    if (x_gwe) begin gm_m[x_gwaddr] <= x_gwm; gm_e[x_gwaddr] <= x_gwe_; end
`endif
  end
`ifdef WM_SRAM_MACRO
  // gradient buffer as two SRAMs (256-bit mantissa blocks, 24-bit exponents). The engine's read-modify-write
  // (g0 read, gw write) and the external port (optimizer / DMA, x_g*) are never active in the same cycle: one read
  // port whose held output serves both g1_b* and x_gr*, one write port.
  wire          gb_re = g0_v || x_gre;
  wire [GA-1:0] gb_ra = g0_v ? g0_a : x_graddr;
  wire          gb_we = gw_v || x_gwe;
  wire [GA-1:0] gb_wa = gw_v ? gw_a : x_gwaddr;
  wire [255:0]  gb_wm = gw_v ? gw_m : x_gwm;
  wire [EW-1:0] gb_we_ = gw_v ? gw_e : x_gwe_;
  wire [255:0]  gb_qm;
  wire [EW-1:0] gb_qe;
  wm_sram #(.DEPTH(GDEPTH), .W(256)) u_gb_m (
    .clk(clk), .re(gb_re), .raddr(gb_ra), .rdata(gb_qm), .we(gb_we), .waddr(gb_wa), .wdata(gb_wm));
  wm_sram #(.DEPTH(GDEPTH), .W(EW)) u_gb_e (
    .clk(clk), .re(gb_re), .raddr(gb_ra), .rdata(gb_qe), .we(gb_we), .waddr(gb_wa), .wdata(gb_we_));
  always @* begin
    g1_bm = gb_qm; x_grm = gb_qm;
    g1_be = gb_qe; x_gre_ = gb_qe;
  end
`ifndef SYNTHESIS
  always @(posedge clk) begin
    if (g0_v && x_gre) $display("ERROR: gradient buffer: two reads in one cycle");
    if (gw_v && x_gwe) $display("ERROR: gradient buffer: two writes in one cycle");
  end
`endif
`endif
  wm_gbuf_add #(.AW(GA)) u_gadd (.clk(clk), .rst_n(rst_n), .v1(g1_v), .a1(g1_a), .bm(g1_bm), .be(g1_be),
                                 .g(g1_g), .ge(g1_e), .u(u), .wv(gw_v), .wa(gw_a), .wm(gw_m), .we_(gw_e));
  wm_rng16 u_rng (.clk(clk), .en(rng_en), .keys(keys), .idx(rng_idx), .u(u));

  // ---------------------------------------------------------------- requant pass (F/B) and bias pass (G)
  reg [MX_DW-1:0] rq_q, rq_t;
  reg r1_v;
  reg [2:0] r1_q;
  reg [MX_DW-1:0] r1_t;
  reg [639:0] r1_d;
  wire [6:0] r1_s;
  wire signed [15:0] r1_y[0:15];
  generate
  for (l = 0; l < 16; l = l + 1) begin : g_rq
    wm_requant_lane #(.W(40)) u_q (.m($signed(r1_d[40*l +: 40])), .s(r1_s), .stoch(d[`WM_MX_DESC_STOCH]), .u(u[32*l +: 32]), .b16(d[`WM_MX_DESC_OUT_B16]), .q(r1_y[l]));
  end
  endgenerate
  wm_requant_shift u_rqs (.bl_max(maxbl[r1_q]), .b16(d[`WM_MX_DESC_OUT_B16]), .s(r1_s));

  reg b1_v, b1_first, b1_last, bpush;
  reg [MX_DW-1:0] b1_t, bp_t;
  wire signed [23:0] bsh[0:15];
  reg signed [39:0] bacc[0:15];
  generate
  for (l = 0; l < 16; l = l + 1) begin : g_bs
    wm_shift #(.W(16), .WO(24), .KW(EW)) u_s (.x(lr[b1_b][l]), .k(shb), .y(bsh[l]));
  end
  endgenerate

  always @* begin : loop_l_9
    integer l;
    // gradient buffer issue: G drain rows, or a finished bias block
    g0_v = 1'b0; g0_a = 0; g0_e = er_g; g0_idx = 0;
    for (l = 0; l < 16; l = l + 1) g0_g[40*l +: 40] = $signed(shadow[40*((l)*8 + (dq)) +: 40]);
    if (dr_act && d[`WM_MX_DESC_MODE] == MX_G && (dr_grp << 3) + to_u10(dq) < d[`WM_MX_DESC_M]) begin
      g0_v   = 1'b1;
      g0_a   = to_uGA(d[`WM_MX_DESC_G_BASE]) + to_uGA(((dr_grp << 3) + to_u10(dq)) * kt) + to_uGA(dr_tile);
      g0_idx = d[`WM_MX_DESC_RNG_IDX0] + ((to_u32((dr_grp << 3) + to_u10(dq)) * to_u32(kt) + to_u32(dr_tile)) << 4);
    end else if (bpush) begin : loop_l_10
      integer l;
      g0_v   = 1'b1;
      g0_a   = to_uGA(d[`WM_MX_DESC_GB_BASE]) + to_uGA(bp_t);
      g0_e   = erb;
      g0_idx = d[`WM_MX_DESC_RNG_IDX1] + (to_u32(bp_t) << 4);
      for (l = 0; l < 16; l = l + 1) g0_g[40*l +: 40] = bacc[l];
    end
    // draws: gradient path (stage 1 -> u in stage 2) or requant pass (issue -> u with the scratch data)
    if (d[`WM_MX_DESC_MODE] == MX_G) begin rng_en = g1_v; rng_idx = g1_idx; end
    else begin
      rng_en  = (st == S_RQ);
      rng_idx = d[`WM_MX_DESC_RNG_IDX0] + to_u32(rq_q) * to_u32(nout) + (to_u32(rq_t) << 4);
    end
    // lane memory: requant writes
    l_we = r1_v; l_wlane = r1_q; l_waddr = to_uLA(d[`WM_MX_DESC_OUT_ADDR]) + to_uLA(r1_t);
    for (l = 0; l < 16; l = l + 1)
      l_wdata[16*l +: 16] = ((r1_t << 4) + to_s10(l) < nout && !(d[`WM_MX_DESC_RELU] && r1_y[l] < 0)) ? r1_y[l] : 16'sd0;
    ex_we = r1_v && r1_t == 0; ex_lane = r1_q; ex_addr = to_uclog2_LDEPTH(d[`WM_MX_DESC_OUT_ADDR]); ex_wdata = er[r1_q] + to_u24(r1_s);
  end

  // ---------------------------------------------------------------- control
  wire flush_idle;
  assign flush_idle = !m_v && !d_go && !dr_act;
  assign busy = (st != S_IDLE);
  assign sat  = dr_act && d[`WM_MX_DESC_MODE] != MX_G && dclip;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0; m_v <= 1'b0; d_go <= 1'b0; dr_act <= 1'b0; r1_v <= 1'b0; b1_v <= 1'b0;
      bpush <= 1'b0; lgap <= 0;
    end else begin
      done  <= 1'b0;
      if (iss_v && iss_kind == K_MAC && iss_last) lgap <= (d[`WM_MX_DESC_MODE] == MX_G) ? 4'd7 : to_u4(d[`WM_MX_DESC_NL] - 1);
      else if (lgap != 0) lgap <= lgap - 1'b1;
      // pipeline valid bits
      m_v   <= iss_v;
      d_go  <= m_v && m_kind == K_MAC && m_last;
      r1_v  <= (st == S_RQ);
      b1_v  <= (st == S_BIAS && bt < mt);
      bpush <= b1_v && b1_last;
      if (d_go) begin dr_act <= 1'b1; dq <= 0; end
      else if (dr_act) begin
        dq <= dq + 1'b1;
        if ((d[`WM_MX_DESC_MODE] == MX_G && dq == 3'd7) || (d[`WM_MX_DESC_MODE] != MX_G && dq == to_u3(d[`WM_MX_DESC_NL] - 1))) dr_act <= 1'b0;
      end
      case (st)
        S_IDLE: if (start) begin d <= desc; st <= S_SETUP; end
        S_SETUP: begin : loop_b_11
          integer b;
          for (b = 0; b < 8; b = b + 1) begin
            ex[b] <= $signed(expf[24*((b)*LDEPTH + (to_uclog2_LDEPTH(d[`WM_MX_DESC_IN_ADDR]))) +: 24]);
          end
          it <= 0; in_ <= 0; ig <= 0; ib <= 0; ik <= 0; gk <= 0;
          bf <= (d[`WM_MX_DESC_MODE] == MX_F) && d[`WM_MX_DESC_BIAS_EN];
          dl <= (d[`WM_MX_DESC_MODE] == MX_G);
          st <= (d[`WM_MX_DESC_MODE] == MX_G) ? S_GEX : S_RUN;
        end
        S_GEX: begin : loop_b_12 integer b;                                   // G: max exponents over all batches and lanes
          reg signed [EW-1:0] me, md;
          me = gx_eb; md = gx_ed;
          for (b = 0; b < 8; b = b + 1) begin : calc_13
            reg signed [EW-1:0] eb, edk;
            edk = $signed(expf[24*((b)*LDEPTH + (to_uLA(d[`WM_MX_DESC_D_ADDR]) + to_uLA(gk * d[`WM_MX_DESC_DS]))) +: 24]);
            eb  = edk + $signed(expf[24*((b)*LDEPTH + (to_uLA(d[`WM_MX_DESC_IN_ADDR]) + to_uLA(gk * d[`WM_MX_DESC_XS]))) +: 24]);
            if (b < to_s32(d[`WM_MX_DESC_NL]) && ((gk == 0 && b == 0) || eb  > me)) me = eb;
            if (b < to_s32(d[`WM_MX_DESC_NL]) && ((gk == 0 && b == 0) || edk > md)) md = edk;
          end
          gx_eb <= me; gx_ed <= md;
          if (gk == d[`WM_MX_DESC_NBAT]) st <= S_RUN;
          else gk <= gk + 1'b1;
        end
        S_RUN: if (iss_v) begin
          case (d[`WM_MX_DESC_MODE])
            MX_F: if (bf) bf <= 1'b0;
                  else if (iss_last) begin in_ <= 0; it <= it + 1'b1; bf <= d[`WM_MX_DESC_BIAS_EN]; end
                  else in_ <= in_ + 1'b1;
            MX_B: if (iss_last) begin in_ <= 0; it <= it + 1'b1; end
                  else in_ <= in_ + 1'b1;
            default: if (dl) dl <= 1'b0;
                  else if (ib == to_u10(d[`WM_MX_DESC_NL]) - 1) begin
                    ib <= 0;
                    if (ik != d[`WM_MX_DESC_NBAT]) begin ik <= ik + 1'b1; dl <= 1'b1; end
                    else begin
                      ik <= 0;
                      if (it == kt - 1) begin it <= 0; ig <= ig + 1'b1; dl <= 1'b1; end
                      else begin it <= it + 1'b1; dl <= (d[`WM_MX_DESC_NBAT] != 0); end
                    end
                  end else ib <= ib + 1'b1;
          endcase
          if (iss_end) st <= S_FLUSH;
        end
        S_FLUSH: if (flush_idle) begin
          rq_q <= 0; rq_t <= 0; bt <= 0; bb <= 0; bk <= 0;
          st <= (d[`WM_MX_DESC_MODE] == MX_G) ? S_BIAS : S_RQ;
        end
        S_RQ: begin
          if (rq_t == ((nout + 10'sd15) >> 4) - 1) begin
            rq_t <= 0;
            rq_q <= rq_q + 1'b1;
            if (rq_q == to_u10(d[`WM_MX_DESC_NL]) - 1) st <= S_FIN;
          end else rq_t <= rq_t + 1'b1;
        end
        S_BIAS: if (bt < mt) begin
          if (bb == to_u10(d[`WM_MX_DESC_NL]) - 1) begin
            bb <= 0;
            if (bk == d[`WM_MX_DESC_NBAT]) begin bk <= 0; bt <= bt + 1'b1; end
            else bk <= bk + 1'b1;
          end else bb <= bb + 1'b1;
        end else if (!b1_v && !bpush) st <= S_FIN;
        S_FIN: if (!r1_v && !g0_v && !g1_v && !gw_v) begin st <= S_IDLE; done <= 1'b1; end
        default: st <= S_IDLE;
      endcase
    end
  end

  // data registers (no reset)
  always @(posedge clk) begin : loop_b_l_14
    integer b, l;
    m_kind <= iss_kind; m_first <= iss_first; m_last <= iss_last; m_sel <= iss_sel;
    m_tile <= it;
    m_grp  <= ig;
    m_b    <= ib;
    m_k    <= ik;
    d_tile <= m_tile; d_grp <= m_grp;
    if (d_go) begin
      shadow <= acc; dr_tile <= d_tile; dr_grp <= d_grp; dr_bias <= bias_hold;
    end
    if (st == S_SETUP) for (b = 0; b < 8; b = b + 1) maxbl[b] <= 0;
    if (dr_act && d[`WM_MX_DESC_MODE] != MX_G) begin
      scr[dq][dr_tile[$clog2(SCR_T)-1:0]] <= dsat;
      if (dmax > maxbl[dq]) maxbl[dq] <= dmax;
    end
    // requant pass: scratch read (draws arrive in the same cycle as the data)
    r1_q <= rq_q[2:0]; r1_t <= rq_t;
    r1_d <= scr[rq_q[2:0]][rq_t[$clog2(SCR_T)-1:0]];
    // bias pass
    b1_b <= bb[2:0]; b1_t <= bt; b1_k <= bk; b1_first <= (bb == 0) && (bk == 0);
    b1_last <= (bb == to_u10(d[`WM_MX_DESC_NL]) - 1) && (bk == d[`WM_MX_DESC_NBAT]);
    if (b1_v)
      for (l = 0; l < 16; l = l + 1)
        bacc[l] <= (b1_first ? 40'sd0 : bacc[l]) + (((b1_t << 4) + to_s10(l) < d[`WM_MX_DESC_M]) ? to_s40(bsh[l]) : 40'sd0);
    if (b1_v && b1_last) bp_t <= b1_t;
  end
endmodule
