// Matrix engine (spec 6.4-6.6): 16 x 8 MAC array, skewed weight memory, lane memory, accumulator scratch,
// requant pass and gradient-buffer accumulation. Executes one layer operation (mx_desc_t) per start pulse.
//
//   F  y_b = W x_b + b      tiles of 16 output rows; K cycles per tile (+1 bias fetch); drain adds the aligned bias,
//                           saturates to 40 bits and tracks the per-lane max bit length; requant pass (nearest).
//   B  dx_b = W^T d_b       tiles of 16 output columns; M cycles per tile; requant pass (stochastic, stream 3).
//   G  gbuf += sum_b d'_b (x) x_b   groups of 8 rows x 16 columns; nl cycles per tile; each finished row of a tile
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
  import wm_pkg::*;
#(
  parameter int WDEPTH = 4096,
  parameter int LDEPTH = 256,
  parameter int GDEPTH = 4096,
  parameter int SCR_T  = 32          // 16-row tiles per lane in the scratch (512 rows)
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  input  mx_desc_t    desc,
  input  logic [15:0] keys [6],      // stream-3 round keys
  output logic        busy,
  output logic        done,
  output logic        sat,           // pulse: an F/B accumulator (+ bias) was clamped to 40 bits (golden saturate)
  // shared lane memory (wm_lmem in the core) and exponent memory (indexed by vector address)
  output logic        lm_re,
  output logic [$clog2(LDEPTH)-1:0] lm_raddr,
  input  logic signed [15:0] lm_rdata [8][16],
  output logic        lm_we,
  output logic [2:0]  lm_wlane,
  output logic [$clog2(LDEPTH)-1:0] lm_waddr,
  output logic signed [15:0] lm_wdata [16],
  input  logic signed [EW-1:0] expf [8][LDEPTH],
  output logic        ex_we,
  output logic [2:0]  ex_lane,
  output logic [$clog2(LDEPTH)-1:0] ex_addr,
  output logic signed [EW-1:0] ex_wdata,
  // optimizer access while the engine is idle: weight rows and gradient blocks
  input  logic        x_wre,
  input  logic [$clog2(WDEPTH)-1:0] x_wraddr,
  input  logic [3:0]  x_wrot,
  output logic signed [15:0] x_wrdata [16],
  input  logic        x_wwe,
  input  logic [$clog2(WDEPTH)-1:0] x_wwaddr,
  input  logic [3:0]  x_wwrot,
  input  logic signed [15:0] x_wwdata [16],
  input  logic        x_gre,
  input  logic [$clog2(GDEPTH)-1:0] x_graddr,
  output logic signed [15:0] x_grm [16],
  output logic signed [EW-1:0] x_gre_,
  input  logic        x_gwe,
  input  logic [$clog2(GDEPTH)-1:0] x_gwaddr,
  input  logic signed [15:0] x_gwm [16],
  input  logic signed [EW-1:0] x_gwe_
);
  localparam int WA = $clog2(WDEPTH);
  localparam int LA = $clog2(LDEPTH);
  localparam int GA = $clog2(GDEPTH);
  localparam logic signed [47:0] LIM40 = 48'sd549755813887;   // 2^39 - 1

  typedef enum logic [2:0] {S_IDLE, S_SETUP, S_GEX, S_RUN, S_FLUSH, S_RQ, S_BIAS, S_FIN} st_e;
  typedef enum logic [1:0] {K_MAC, K_BIASF, K_DLOAD} kind_e;

  st_e      st;
  mx_desc_t d;

  // ---------------------------------------------------------------- memories
  logic               w_re, w_col;
  logic [WA-1:0]      w_addr;
  logic [3:0]         w_rot;
  logic signed [15:0] wr [16];
  logic signed [15:0] w_wdata [16];
  always_comb for (int l = 0; l < 16; l++) w_wdata[l] = '0;
  // write port: unused by the matrix engine (host LOAD and the optimizer drive it in later phases)
  logic idle;
  assign idle = (st == S_IDLE);
  wm_wmem #(.DEPTH(WDEPTH)) u_wmem (.clk(clk), .re(idle ? x_wre : w_re), .col(idle ? 1'b0 : w_col),
                                    .raddr(idle ? x_wraddr : w_addr), .rot(idle ? x_wrot : w_rot), .rdata(wr),
                                    .we(x_wwe), .waddr(x_wwaddr), .wrot(x_wwrot), .wdata(x_wwdata));
  assign x_wrdata = wr;

  logic               l_re, l_we;
  logic [LA-1:0]      l_raddr, l_waddr;
  logic [2:0]         l_wlane;
  logic signed [15:0] lr [8][16];
  logic signed [15:0] l_wdata [16];
  assign lm_re = l_re; assign lm_raddr = l_raddr; assign lm_we = l_we; assign lm_wlane = l_wlane;
  assign lm_waddr = l_waddr; assign lm_wdata = l_wdata;
  always_comb for (int b = 0; b < 8; b++) for (int l = 0; l < 16; l++) lr[b][l] = lm_rdata[b][l];
  logic signed [39:0]   scr  [8][SCR_T][16];          // accumulator scratch
  logic signed [15:0]   gm_m [GDEPTH][16];            // gradient buffer: 16-element blocks
  logic signed [EW-1:0] gm_e [GDEPTH];                //   and one exponent per block

  // ---------------------------------------------------------------- dimensions and exponent setup
  logic [MX_DW-1:0] mt, kt, mg, nout;                 // ceil(M/16), ceil(K/16), ceil(M/8), result length
  assign mt   = (d.m + MX_DW'(15)) >> 4;
  assign kt   = (d.k + MX_DW'(15)) >> 4;
  assign mg   = (d.m + MX_DW'(7)) >> 3;
  assign nout = (d.mode == MX_F) ? d.m : d.k;

  logic signed [EW-1:0] ex [8];                       // lane exponents of the input vector (F/B)
  logic signed [EW-1:0] er [8], ka [8], kb [8], sh [8], shb, er_g, erb;
  logic signed [EW-1:0] gx_eb, gx_ed;                 // G pre-pass: running max of e_d + e_x and of e_d
  logic [4:0]       gk;                               // G pre-pass batch
  logic [4:0]       m_k, b1_k;                        // batch of the M-stage delta load / of the bias-pass read
  assign er_g = gx_eb - EW'(4);
  assign erb  = gx_ed - EW'(4);
  always_comb begin
    for (int b = 0; b < 8; b++) begin
      logic signed [EW-1:0] ea;
      ea     = ex[b] + d.w_e;
      er[b]  = (d.mode == MX_F && d.bias_en && (d.b_e - EW'(23) > ea)) ? d.b_e - EW'(23) : ea;
      ka[b]  = ea - er[b];
      kb[b]  = d.b_e - er[b];
      sh[b]  = expf[b][LA'(d.d_addr) + LA'(m_k * d.ds)] + expf[b][LA'(d.in_addr) + LA'(m_k * d.xs)] - er_g;
    end
    shb = expf[b1_b][LA'(d.d_addr) + LA'(b1_k * d.ds)] - erb;
  end

  // ---------------------------------------------------------------- issue stage
  logic [MX_DW-1:0] it, in_, ig, ib;                  // tile, inner index, row group, lane
  logic [4:0]       ik, bk;                           // G: batch (issue, bias pass)
  logic [MX_DW-1:0] bt, bb;                           // bias pass: block, lane
  logic             bf, dl;                           // bias fetch / delta load pending
  logic             iss_v, iss_last, iss_first, stall, iss_end;
  kind_e            iss_kind;
  logic [3:0]       iss_sel;
  logic             drain_busy;
  logic [3:0]       lgap;                             // cycles until another tile may finish (shadow reuse)

  always_comb begin
    w_re = 1'b0; w_col = 1'b0; w_addr = '0; w_rot = '0;
    iss_v = 1'b0; iss_kind = K_MAC; iss_first = 1'b0; iss_last = 1'b0; iss_sel = '0; iss_end = 1'b0;
    l_re = 1'b0; l_raddr = '0;
    if (st == S_RUN) begin
      unique case (d.mode)
        MX_F: if (bf) begin
                iss_v = 1'b1; iss_kind = K_BIASF;
                w_re = 1'b1; w_addr = WA'(d.b_base) + WA'(it); w_rot = it[3:0];
              end else begin
                iss_v = 1'b1; iss_first = (in_ == 0); iss_last = (in_ == d.k - 1); iss_sel = in_[3:0];
                w_re = 1'b1; w_col = 1'b1; w_rot = in_[3:0];
                w_addr = WA'(d.w_base) + WA'((in_ >> 4) * d.m) + WA'(it << 4);
                l_re = 1'b1; l_raddr = LA'(d.in_addr) + LA'(in_ >> 4);
                iss_end = iss_last && (it == mt - 1);
              end
        MX_B: begin
                iss_v = 1'b1; iss_first = (in_ == 0); iss_last = (in_ == d.m - 1); iss_sel = in_[3:0];
                w_re = 1'b1; w_rot = in_[3:0];
                w_addr = WA'(d.w_base) + WA'(it * d.m) + WA'(in_);
                l_re = 1'b1; l_raddr = LA'(d.in_addr) + LA'(in_ >> 4);
                iss_end = iss_last && (it == kt - 1);
              end
        default: if (dl) begin                       // MX_G
                iss_v = 1'b1; iss_kind = K_DLOAD;
                l_re = 1'b1; l_raddr = LA'(d.d_addr) + LA'(ik * d.ds) + LA'(ig >> 1);
              end else begin
                iss_v = 1'b1; iss_first = (ib == 0) && (ik == 0);
                iss_last = (ib == MX_DW'(d.nl) - 1) && (ik == d.nbat);
                l_re = 1'b1; l_raddr = LA'(d.in_addr) + LA'(ik * d.xs) + LA'(it);
                iss_end = iss_last && (it == kt - 1) && (ig == mg - 1);
              end
      endcase
    end
    if (st == S_BIAS && bt < mt) begin l_re = 1'b1; l_raddr = LA'(d.d_addr) + LA'(bk * d.ds) + LA'(bt); end
    stall = iss_v && iss_kind == K_MAC && iss_last && (lgap != 0);
    if (stall) begin iss_v = 1'b0; w_re = 1'b0; l_re = 1'b0; iss_end = 1'b0; end
  end

  // ---------------------------------------------------------------- M stage
  logic             m_v, m_first, m_last;
  kind_e            m_kind;
  logic [3:0]       m_sel;
  logic [MX_DW-1:0] m_tile, m_grp, m_b;
  logic signed [15:0] p  [16];
  logic signed [19:0] q  [8];
  logic signed [39:0] acc [16][8];
  logic signed [15:0] bias_hold [16];
  logic signed [19:0] dreg [8][8];                    // G: shifted deltas, [lane][row in group]
  logic signed [19:0] dsh  [8][8];

  always_comb begin
    for (int l = 0; l < 16; l++) begin
      if (d.mode == MX_G) p[l] = ((m_tile << 4) + MX_DW'(l) < d.k) ? lr[m_b[2:0]][l] : 16'sd0;
      else if (d.mode == MX_F) p[l] = ((m_tile << 4) + MX_DW'(l) < d.m) ? wr[l] : 16'sd0;
      else p[l] = wr[l];
    end
    for (int b = 0; b < 8; b++) begin
      if (d.mode == MX_G) q[b] = dreg[m_b[2:0]][b];
      else q[b] = (b < int'(d.nl)) ? 20'(lr[b][m_sel]) : 20'sd0;
    end
  end
  wm_mac_array u_mac (.clk(clk), .en(m_v && m_kind == K_MAC), .first(m_first), .p(p), .q(q), .acc(acc));

  for (genvar b = 0; b < 8; b++) begin : g_dsh
    for (genvar r = 0; r < 8; r++) begin : g_r
      wm_shift #(.W(16), .WO(20), .KW(EW)) u_s (.x(lr[b][{m_grp[0], 3'(r)}]), .k(sh[b]), .y(dsh[b][r]));
    end
  end

  always_ff @(posedge clk) begin
    if (m_v && m_kind == K_BIASF) bias_hold <= wr;
    if (m_v && m_kind == K_DLOAD)
      for (int b = 0; b < 8; b++)
        for (int r = 0; r < 8; r++)
          dreg[b][r] <= (b < int'(d.nl) && (m_grp << 3) + MX_DW'(r) < d.m) ? dsh[b][r] : 20'sd0;
  end

  // ---------------------------------------------------------------- drain
  logic               d_go, dr_act;
  logic [MX_DW-1:0]   d_tile, d_grp, dr_tile, dr_grp;
  logic [2:0]         dq;
  logic signed [39:0] shadow [16][8];
  logic signed [15:0] dr_bias [16];
  logic [6:0]         maxbl [8];
  assign drain_busy = (m_v && m_kind == K_MAC && m_last) || d_go || dr_act;

  // F/B drain lane: align bias, saturate, bit length
  logic signed [47:0] da [16], db [16];
  logic signed [39:0] dsat [16];
  logic [5:0]         dbl [16];
  logic [6:0]         dmax;
  for (genvar l = 0; l < 16; l++) begin : g_dr
    wm_shift #(.W(40), .WO(48), .KW(EW)) u_a (.x(shadow[l][dq]), .k(ka[dq]), .y(da[l]));
    wm_shift #(.W(16), .WO(48), .KW(EW)) u_b (.x(dr_bias[l]), .k(kb[dq]), .y(db[l]));
    wm_bitlen #(.W(40)) u_bl (.x(dsat[l]), .bl(dbl[l]));
  end
  logic dclip;
  always_comb begin
    dmax = '0; dclip = 1'b0;
    for (int l = 0; l < 16; l++) begin
      logic signed [47:0] s;
      s = (d.mode == MX_F && d.bias_en) ? da[l] + db[l] : 48'(shadow[l][dq]);
      dsat[l] = (s > LIM40) ? 40'(LIM40) : ((s < -LIM40) ? 40'(-LIM40) : 40'(s));
      if (s > LIM40 || s < -LIM40) dclip = 1'b1;
      if (7'(dbl[l]) > dmax) dmax = 7'(dbl[l]);
    end
  end

  // ---------------------------------------------------------------- gradient buffer path (G drain and bias pass)
  logic               g0_v;                           // issue: buffer read this cycle
  logic [GA-1:0]      g0_a;
  logic signed [39:0] g0_g [16];
  logic signed [EW-1:0] g0_e;
  logic [31:0]        g0_idx;
  logic               g1_v;
  logic [GA-1:0]      g1_a;
  logic signed [39:0] g1_g [16];
  logic signed [EW-1:0] g1_e;
  logic [31:0]        g1_idx;
  logic signed [15:0] g1_bm [16];
  logic signed [EW-1:0] g1_be;
  logic               gw_v;
  logic [GA-1:0]      gw_a;
  logic signed [15:0] gw_m [16];
  logic signed [EW-1:0] gw_e;
  logic [31:0]        u [16];
  logic               rng_en;
  logic [31:0]        rng_idx;

  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) g1_v <= 1'b0; else g1_v <= g0_v;
  always_ff @(posedge clk) begin
    g1_a <= g0_a; g1_g <= g0_g; g1_e <= g0_e; g1_idx <= g0_idx;
    if (g0_v) begin g1_bm <= gm_m[g0_a]; g1_be <= gm_e[g0_a]; end
    if (gw_v) begin gm_m[gw_a] <= gw_m; gm_e[gw_a] <= gw_e; end
    if (x_gre) begin x_grm <= gm_m[x_graddr]; x_gre_ <= gm_e[x_graddr]; end
    if (x_gwe) begin gm_m[x_gwaddr] <= x_gwm; gm_e[x_gwaddr] <= x_gwe_; end
  end
  wm_gbuf_add #(.AW(GA)) u_gadd (.clk(clk), .rst_n(rst_n), .v1(g1_v), .a1(g1_a), .bm(g1_bm), .be(g1_be),
                                 .g(g1_g), .ge(g1_e), .u(u), .wv(gw_v), .wa(gw_a), .wm(gw_m), .we_(gw_e));
  wm_rng16 u_rng (.clk(clk), .en(rng_en), .keys(keys), .idx(rng_idx), .u(u));

  // ---------------------------------------------------------------- requant pass (F/B) and bias pass (G)
  logic [MX_DW-1:0]   rq_q, rq_t;
  logic               r1_v;
  logic [2:0]         r1_q;
  logic [MX_DW-1:0]   r1_t;
  logic signed [39:0] r1_d [16];
  logic [6:0]         r1_s;
  logic signed [15:0] r1_y [16];
  for (genvar l = 0; l < 16; l++) begin : g_rq
    wm_requant_lane #(.W(40)) u_q (.m(r1_d[l]), .s(r1_s), .stoch(d.stoch), .u(u[l]), .b16(d.out_b16), .q(r1_y[l]));
  end
  wm_requant_shift u_rqs (.bl_max(maxbl[r1_q]), .b16(d.out_b16), .s(r1_s));

  logic               b1_v, b1_first, b1_last, bpush;
  logic [2:0]         b1_b;
  logic [MX_DW-1:0]   b1_t, bp_t;
  logic signed [23:0] bsh [16];
  logic signed [39:0] bacc [16];
  for (genvar l = 0; l < 16; l++) begin : g_bs
    wm_shift #(.W(16), .WO(24), .KW(EW)) u_s (.x(lr[b1_b][l]), .k(shb), .y(bsh[l]));
  end

  always_comb begin
    // gradient buffer issue: G drain rows, or a finished bias block
    g0_v = 1'b0; g0_a = '0; g0_e = er_g; g0_idx = '0;
    for (int l = 0; l < 16; l++) g0_g[l] = shadow[l][dq];
    if (dr_act && d.mode == MX_G && (dr_grp << 3) + MX_DW'(dq) < d.m) begin
      g0_v   = 1'b1;
      g0_a   = GA'(d.g_base) + GA'(((dr_grp << 3) + MX_DW'(dq)) * kt) + GA'(dr_tile);
      g0_idx = d.rng_idx0 + ((32'((dr_grp << 3) + MX_DW'(dq)) * 32'(kt) + 32'(dr_tile)) << 4);
    end else if (bpush) begin
      g0_v   = 1'b1;
      g0_a   = GA'(d.gb_base) + GA'(bp_t);
      g0_e   = erb;
      g0_idx = d.rng_idx1 + (32'(bp_t) << 4);
      for (int l = 0; l < 16; l++) g0_g[l] = bacc[l];
    end
    // draws: gradient path (stage 1 -> u in stage 2) or requant pass (issue -> u with the scratch data)
    if (d.mode == MX_G) begin rng_en = g1_v; rng_idx = g1_idx; end
    else begin
      rng_en  = (st == S_RQ);
      rng_idx = d.rng_idx0 + 32'(rq_q) * 32'(nout) + (32'(rq_t) << 4);
    end
    // lane memory: requant writes
    l_we = r1_v; l_wlane = r1_q; l_waddr = LA'(d.out_addr) + LA'(r1_t);
    for (int l = 0; l < 16; l++)
      l_wdata[l] = ((r1_t << 4) + MX_DW'(l) < nout && !(d.relu && r1_y[l] < 0)) ? r1_y[l] : 16'sd0;
    ex_we = r1_v && r1_t == 0; ex_lane = r1_q; ex_addr = $clog2(LDEPTH)'(d.out_addr); ex_wdata = er[r1_q] + EW'(r1_s);
  end

  // ---------------------------------------------------------------- control
  logic flush_idle;
  assign flush_idle = !m_v && !d_go && !dr_act;
  assign busy = (st != S_IDLE);
  assign sat  = dr_act && d.mode != MX_G && dclip;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0; m_v <= 1'b0; d_go <= 1'b0; dr_act <= 1'b0; r1_v <= 1'b0; b1_v <= 1'b0;
      bpush <= 1'b0; lgap <= '0;
    end else begin
      done  <= 1'b0;
      if (iss_v && iss_kind == K_MAC && iss_last) lgap <= (d.mode == MX_G) ? 4'd7 : 4'(d.nl - 1);
      else if (lgap != 0) lgap <= lgap - 1'b1;
      // pipeline valid bits
      m_v   <= iss_v;
      d_go  <= m_v && m_kind == K_MAC && m_last;
      r1_v  <= (st == S_RQ);
      b1_v  <= (st == S_BIAS && bt < mt);
      bpush <= b1_v && b1_last;
      if (d_go) begin dr_act <= 1'b1; dq <= '0; end
      else if (dr_act) begin
        dq <= dq + 1'b1;
        if ((d.mode == MX_G && dq == 3'd7) || (d.mode != MX_G && dq == 3'(d.nl - 1))) dr_act <= 1'b0;
      end
      unique case (st)
        S_IDLE: if (start) begin d <= desc; st <= S_SETUP; end
        S_SETUP: begin
          for (int b = 0; b < 8; b++) begin
            ex[b] <= expf[b][$clog2(LDEPTH)'(d.in_addr)];
          end
          it <= '0; in_ <= '0; ig <= '0; ib <= '0; ik <= '0; gk <= '0;
          bf <= (d.mode == MX_F) && d.bias_en;
          dl <= (d.mode == MX_G);
          st <= (d.mode == MX_G) ? S_GEX : S_RUN;
        end
        S_GEX: begin                                   // G: max exponents over all batches and lanes
          logic signed [EW-1:0] me, md;
          me = gx_eb; md = gx_ed;
          for (int b = 0; b < 8; b++) begin
            logic signed [EW-1:0] eb, edk;
            edk = expf[b][LA'(d.d_addr) + LA'(gk * d.ds)];
            eb  = edk + expf[b][LA'(d.in_addr) + LA'(gk * d.xs)];
            if (b < int'(d.nl) && ((gk == 0 && b == 0) || eb  > me)) me = eb;
            if (b < int'(d.nl) && ((gk == 0 && b == 0) || edk > md)) md = edk;
          end
          gx_eb <= me; gx_ed <= md;
          if (gk == d.nbat) st <= S_RUN;
          else gk <= gk + 1'b1;
        end
        S_RUN: if (iss_v) begin
          unique case (d.mode)
            MX_F: if (bf) bf <= 1'b0;
                  else if (iss_last) begin in_ <= '0; it <= it + 1'b1; bf <= d.bias_en; end
                  else in_ <= in_ + 1'b1;
            MX_B: if (iss_last) begin in_ <= '0; it <= it + 1'b1; end
                  else in_ <= in_ + 1'b1;
            default: if (dl) dl <= 1'b0;
                  else if (ib == MX_DW'(d.nl) - 1) begin
                    ib <= '0;
                    if (ik != d.nbat) begin ik <= ik + 1'b1; dl <= 1'b1; end
                    else begin
                      ik <= '0;
                      if (it == kt - 1) begin it <= '0; ig <= ig + 1'b1; dl <= 1'b1; end
                      else begin it <= it + 1'b1; dl <= (d.nbat != 0); end
                    end
                  end else ib <= ib + 1'b1;
          endcase
          if (iss_end) st <= S_FLUSH;
        end
        S_FLUSH: if (flush_idle) begin
          rq_q <= '0; rq_t <= '0; bt <= '0; bb <= '0; bk <= '0;
          st <= (d.mode == MX_G) ? S_BIAS : S_RQ;
        end
        S_RQ: begin
          if (rq_t == ((nout + MX_DW'(15)) >> 4) - 1) begin
            rq_t <= '0;
            rq_q <= rq_q + 1'b1;
            if (rq_q == MX_DW'(d.nl) - 1) st <= S_FIN;
          end else rq_t <= rq_t + 1'b1;
        end
        S_BIAS: if (bt < mt) begin
          if (bb == MX_DW'(d.nl) - 1) begin
            bb <= '0;
            if (bk == d.nbat) begin bk <= '0; bt <= bt + 1'b1; end
            else bk <= bk + 1'b1;
          end else bb <= bb + 1'b1;
        end else if (!b1_v && !bpush) st <= S_FIN;
        S_FIN: if (!r1_v && !g0_v && !g1_v && !gw_v) begin st <= S_IDLE; done <= 1'b1; end
        default: st <= S_IDLE;
      endcase
    end
  end

  // data registers (no reset)
  always_ff @(posedge clk) begin
    m_kind <= iss_kind; m_first <= iss_first; m_last <= iss_last; m_sel <= iss_sel;
    m_tile <= it;
    m_grp  <= ig;
    m_b    <= ib;
    m_k    <= ik;
    d_tile <= m_tile; d_grp <= m_grp;
    if (d_go) begin
      shadow <= acc; dr_tile <= d_tile; dr_grp <= d_grp; dr_bias <= bias_hold;
    end
    if (st == S_SETUP) for (int b = 0; b < 8; b++) maxbl[b] <= '0;
    if (dr_act && d.mode != MX_G) begin
      scr[dq][dr_tile[$clog2(SCR_T)-1:0]] <= dsat;
      if (dmax > maxbl[dq]) maxbl[dq] <= dmax;
    end
    // requant pass: scratch read (draws arrive in the same cycle as the data)
    r1_q <= rq_q[2:0]; r1_t <= rq_t;
    r1_d <= scr[rq_q[2:0]][rq_t[$clog2(SCR_T)-1:0]];
    // bias pass
    b1_b <= bb[2:0]; b1_t <= bt; b1_k <= bk; b1_first <= (bb == 0) && (bk == 0);
    b1_last <= (bb == MX_DW'(d.nl) - 1) && (bk == d.nbat);
    if (b1_v)
      for (int l = 0; l < 16; l++)
        bacc[l] <= (b1_first ? 40'sd0 : bacc[l]) + (((b1_t << 4) + MX_DW'(l) < d.m) ? 40'(bsh[l]) : 40'sd0);
    if (b1_v && b1_last) bp_t <= b1_t;
  end
endmodule
