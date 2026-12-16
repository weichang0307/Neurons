// Elementwise unit (spec 6.7): one 16-element word of one lane per step, all arithmetic exact up to 64 bits.
// Each operation (ew_desc_t) runs lane by lane. Results that need block-FP rounding use two passes over the
// vector: pass 0 recomputes every word and tracks the max bit length, pass 1 recomputes, rounds (nearest or
// stochastic, stream 3, draw = rng_idx + lane*n + element) and writes. Exact ops (rnd = 0) run one pass.
//
// Operand access: source s supplies element (dest index + off) of the vector at src[s].addr, valid for indices
// in [0, n_s), else 0. The unit reads the two words that cover the 16-element window (any alignment), so slices
// and concat parts at any element offset need no data movement.
//
// Exponent alignment uses exponents only: every operand here has at most 30 mantissa bits (16-bit vectors or
// products of two), so the golden align term top - 60 can never be the maximum.
//
// BCAST reads its source in lane 0 for every lane; ZNORM reads its register sources (1-4) in lane 0.
// MULDQ, RSUM and VTD (TRAIN loss deltas) read 32-bit Q16 operands as {element 0, element 1} of a source word.
// HEADS writes the Q16 head outputs of IMAGINE / ENCODE as {r hi, r lo, v hi, v lo} (n = 4, exact).
module wm_ew_unit
  import wm_pkg::*;
#(
  parameter int LDEPTH = 1024
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  input  ew_desc_t    desc,
  input  logic [15:0] keys [6],
  input  train_cfg_t  tcfg,
  output logic        busy,
  output logic        done,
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
  output logic signed [EW-1:0] ex_wdata
);
  localparam int LA = $clog2(LDEPTH);
  localparam logic signed [MX_DW+1:0] WONE = 1;
  typedef enum logic [2:0] {S_IDLE, S_LANE, S_RD, S_LAND, S_EX, S_EXP} st_e;

  st_e       st;
  ew_desc_t  d;
  logic [2:0] b;                        // lane
  logic [MX_DW-1:0] k;                  // word
  logic       pass;                     // 0: max pass, 1: final
  logic [3:0] rd;                       // read step: source rd>>1, word half rd&1
  logic       ld_v;                     // landing of the previous read
  logic [3:0] ld_rd;
  logic [2:0] wo;                       // output index (writes, exponent writes)
  logic signed [EW-1:0] e [6];          // lane exponents of the sources
  logic signed [15:0] buf_ [6][2][16];  // two words per source
  logic [6:0] maxbl;
  logic [MX_DW-1:0] nw;
  logic [2:0] nout;
  assign nw   = (d.n + MX_DW'(15)) >> 4;
  assign nout = (d.op == EW_GATES) ? 3'd6 : 3'd1;
  assign busy = (st != S_IDLE);
  // source lane: lane 0 for broadcast operands
  function automatic logic [2:0] slane(input int s);
    return (d.op == EW_BCAST || (d.op == EW_ZNORM && s >= 1)) ? 3'd0 : b;
  endfunction

  // ---------------------------------------------------------------- source windows
  logic signed [MX_DW+1:0] wst [6];     // window start index (signed)
  logic signed [15:0] P [6][16];
  logic         pv [6][16];
  always_comb begin
    for (int s = 0; s < 6; s++) begin
      logic [3:0] sh;
      wst[s] = (MX_DW+2)'(signed'({1'b0, k}) <<< 4) + (MX_DW+2)'(d.src[s].off);
      sh = wst[s][3:0];
      for (int l = 0; l < 16; l++) begin
        logic signed [MX_DW+1:0] i;
        logic [4:0] pos;
        i = wst[s] + (MX_DW+2)'(l);
        pos = 5'(sh) + 5'(l);
        pv[s][l] = (i >= 0) && (i < (MX_DW+2)'(signed'({1'b0, d.src[s].n})));
        P[s][l]  = pv[s][l] ? (pos[4] ? buf_[s][1][pos[3:0]] : buf_[s][0][pos[3:0]]) : 16'sd0;
      end
    end
  end

  // ---------------------------------------------------------------- lane scalars
  logic signed [EW-1:0] er01, er12, erc, ergo, egr, egz, egn, ev, erq;
  always_comb begin
    logic signed [EW-1:0] mn, mx;
    er01 = align_er(e[0], e[1]);
    er12 = align_er(e[1], e[2]);
    erq  = align_er(e[1], -EW'(16));
    ergo = align_er(e[0] + e[1], e[0] + e[2]);
    egr  = align_er(e[0], e[3]);
    egz  = align_er(e[1], e[4]);
    egn  = align_er(e[2], e[5] - EW'(15));
    mn = e[0]; mx = e[0];
    for (int s = 1; s < 6; s++)
      if (s < int'(d.nsrc)) begin
        if (e[s] < mn) mn = e[s];
        if (e[s] > mx) mx = e[s];
      end
    erc = (mx - EW'(MAX_ALIGN) > mn) ? mx - EW'(MAX_ALIGN) : mn;
    unique case (d.op)
      EW_ADD:     ev = er01;
      EW_MUL:     ev = e[0] + e[1] + EW'(d.eoff);
      EW_MULOMZ:  ev = e[0] + e[1];
      EW_MULDIFF: ev = e[0] + er12;
      EW_CONCAT:  ev = erc;
      EW_GRUOUT:  ev = ergo;
      EW_NORM:    ev = er01 + e[2];
      EW_ZNORM:   ev = -EW'(32);
      EW_MULDQ, EW_VTD: ev = e[0] + erq;
      default:    ev = e[0];                       // COPY, MASK
    endcase
  end

  // ---------------------------------------------------------------- TRAIN loss scalars (element 0 of the lane)
  logic signed [63:0] q16 [6];                     // {element 0, element 1} of each source as a 32-bit value
  logic signed [63:0] rsum, ytgt, hr, hv;
  always_comb begin
    logic signed [63:0] vt;
    hr = shift64(64'(P[0][0]), e[0] + EW'(16));                     // HEADS: r = to_fixed(r_hat, 16)
    hv = shift64(64'(P[1][0]), e[1] + EW'(16));                     //        v = clamp(to_fixed(V, 16), 0, r_max)
    if (hv < 0) hv = '0;
    if (hv > 64'(signed'({1'b0, tcfg.r_max}))) hv = 64'(signed'({1'b0, tcfg.r_max}));
    for (int s = 0; s < 6; s++) q16[s] = 64'(signed'({P[s][0], P[s][1]}));
    rsum = '0;
    for (int j = 0; j < 5; j++) rsum = rsum + ((q16[j] * 64'(signed'({1'b0, tcfg.g_k[j]})) + 64'sd32768) >>> 16);
    vt = shift64(64'(P[2][0]), e[2] + EW'(16));
    if (vt < 0) vt = '0;
    if (vt > 64'(signed'({1'b0, tcfg.r_max}))) vt = 64'(signed'({1'b0, tcfg.r_max}));
    ytgt = ((q16[3] * 64'(signed'({1'b0, tcfg.c1g})) + 64'sd32768) >>> 16) +
           ((vt * 64'(signed'({1'b0, tcfg.gn})) + 64'sd32768) >>> 16);
  end

  // ---------------------------------------------------------------- element datapath
  logic signed [63:0] V [16];
  logic         vv [16];                           // dest element valid (j < n)
  // GATES
  logic signed [63:0] sr_in [16], sz_in [16], sn_in [16];
  logic signed [15:0] gr [16], gz [16], gn [16];
  logic signed [17:0] slr [16], slz [16], sln [16];
  for (genvar l = 0; l < 16; l++) begin : g_gate
    wm_tanh_pwl #(.W(64)) u_r (.m(sr_in[l]), .e(egr), .sig(1'b1), .y(gr[l]), .slope(slr[l]));
    wm_tanh_pwl #(.W(64)) u_z (.m(sz_in[l]), .e(egz), .sig(1'b1), .y(gz[l]), .slope(slz[l]));
    wm_tanh_pwl #(.W(64)) u_n (.m(sn_in[l]), .e(egn), .sig(1'b0), .y(gn[l]), .slope(sln[l]));
  end
  always_comb begin
    for (int l = 0; l < 16; l++) begin
      sr_in[l] = shift64(64'(P[0][l]), e[0] - egr) + shift64(64'(P[3][l]), e[3] - egr);
      sz_in[l] = shift64(64'(P[1][l]), e[1] - egz) + shift64(64'(P[4][l]), e[4] - egz);
      sn_in[l] = shift64(64'(P[2][l]), e[2] - egn) + shift64(64'(gr[l]) * 64'(P[5][l]), e[5] - EW'(15) - egn);
    end
  end
  always_comb begin
    for (int l = 0; l < 16; l++) begin
      logic signed [63:0] a, c, dd;
      a = '0; c = '0; dd = '0;
      vv[l] = ((k << 4) + MX_DW'(l)) < d.n;
      unique case (d.op)
        EW_COPY, EW_BCAST: V[l] = d.neg ? -64'(P[0][l]) : 64'(P[0][l]);
        EW_ADD: begin
          a = shift64(64'(P[0][l]), e[0] - er01);
          c = shift64(64'(P[1][l]), e[1] - er01);
          V[l] = d.neg ? a - c : a + c;
        end
        EW_MUL:     V[l] = 64'(P[0][l]) * 64'(P[1][l]);
        EW_MULOMZ:  V[l] = 64'(P[0][l]) * (64'sd32768 - 64'(P[1][l]));
        EW_MULDIFF: begin
          dd = shift64(64'(P[1][l]), e[1] - er12) - shift64(64'(P[2][l]), e[2] - er12);
          V[l] = 64'(P[0][l]) * dd;
        end
        EW_MASK:    V[l] = (P[1][l] > 0) ? 64'(P[0][l]) : 64'sd0;
        EW_CONCAT: begin
          V[l] = '0;
          for (int s = 0; s < 6; s++)
            if (s < int'(d.nsrc) && pv[s][l]) V[l] = shift64(64'(P[s][l]), e[s] - erc);
        end
        EW_GRUOUT: begin
          a = (64'sd32768 - 64'(P[0][l])) * 64'(P[1][l]);
          c = 64'(P[0][l]) * 64'(P[2][l]);
          V[l] = shift64(a, e[0] + e[1] - ergo) + shift64(c, e[0] + e[2] - ergo);
        end
        EW_NORM: begin
          dd = shift64(64'(P[0][l]), e[0] - er01) - shift64(64'(P[1][l]), e[1] - er01);
          V[l] = dd * 64'(P[2][l]);
        end
        EW_ZNORM: begin
          dd = shift64(64'(P[0][l]), e[0] + EW'(12)) - 64'(signed'({P[1][l], P[2][l]}));
          V[l] = dd * 64'({P[3][l], P[4][l]});
        end
        EW_MULDQ: begin
          dd = shift64(64'(P[1][l]), e[1] - erq) - shift64(q16[2], -EW'(16) - erq);
          V[l] = 64'(P[0][l]) * dd;
        end
        EW_RSUM:    V[l] = (l == 0) ? (rsum >>> 16) : 64'(rsum[15:0]);
        EW_HEADS:   V[l] = (l == 0) ? (hr >>> 16) : ((l == 1) ? 64'(hr[15:0]) : ((l == 2) ? (hv >>> 16) : 64'(hv[15:0])));
        EW_VTD: begin
          dd = shift64(64'(P[1][l]), e[1] - erq) - shift64(ytgt, -EW'(16) - erq);
          V[l] = 64'(P[0][l]) * dd;
        end
        default:    V[l] = '0;
      endcase
      if (!vv[l]) V[l] = '0;
    end
  end

  // ---------------------------------------------------------------- rounding
  logic [6:0]  wmax, s_rq;
  logic [31:0] u [16];
  logic        rng_en;
  logic signed [15:0] q [16];
  wm_rng16 u_rng (.clk(clk), .en(rng_en), .keys(keys), .idx(d.rng_idx + 32'(b) * 32'(d.n) + (32'(k) << 4)), .u(u));
  wm_requant_shift u_rs (.bl_max(maxbl), .b16(d.b16), .s(s_rq));
  for (genvar l = 0; l < 16; l++) begin : g_rq
    wm_requant_lane #(.W(64)) u_q (.m(V[l]), .s(s_rq), .stoch(d.rnd == 2'd2), .u(u[l]), .b16(d.b16), .q(q[l]));
  end
  always_comb begin
    wmax = '0;
    for (int l = 0; l < 16; l++) if (bitlen64(V[l]) > wmax) wmax = bitlen64(V[l]);
  end

  // ---------------------------------------------------------------- read schedule: only the words a window needs
  logic [11:0] need;
  logic [3:0]  rd_next;
  logic        rd_last;
  always_comb begin
    for (int r = 0; r < 12; r++) begin
      logic signed [MX_DW+1:0] w0, nwd;
      w0  = wst[r >> 1] >>> 4;
      nwd = (MX_DW+2)'(signed'({1'b0, (d.src[r >> 1].n + MX_DW'(15)) >> 4}));
      if (r >= 2 * int'(d.nsrc)) need[r] = 1'b0;
      else if (r[0] == 1'b0)     need[r] = (w0 >= 0) && (w0 < nwd);
      else                       need[r] = (wst[r >> 1][3:0] != 0) && (w0 + WONE >= 0) && (w0 + WONE < nwd);
    end
    rd_next = 4'd15;
    for (int r = 11; r >= 0; r--) if (r > int'(rd) && need[r]) rd_next = 4'(r);
    rd_last = (rd_next == 4'd15);
  end

  // ---------------------------------------------------------------- memory ports
  always_comb begin
    logic [2:0] s;
    logic signed [MX_DW+1:0] w;
    s = 3'(rd >> 1);
    w = wst[s] >>> 4;                                  // signed: windows may start before element 0
    if (rd[0]) w = w + WONE;
    lm_re    = (st == S_RD) && need[rd];
    lm_raddr = LA'(d.src[s].addr) + LA'(w);
    rng_en   = (st == S_RD) && (rd == 0);
    lm_we    = (st == S_EX) && pass;
    lm_wlane = b;
    lm_waddr = LA'(d.dst[wo].addr) + LA'(k);
    for (int l = 0; l < 16; l++) begin
      if (!vv[l])                 lm_wdata[l] = '0;
      else if (d.op == EW_GATES)
        unique case (wo)
          3'd0: lm_wdata[l] = gr[l];
          3'd1: lm_wdata[l] = gz[l];
          3'd2: lm_wdata[l] = gn[l];
          3'd3: lm_wdata[l] = 16'(slr[l]);
          3'd4: lm_wdata[l] = 16'(slz[l]);
          default: lm_wdata[l] = 16'(sln[l]);
        endcase
      else if (d.rnd == 2'd0)     lm_wdata[l] = 16'(V[l]);
      else                        lm_wdata[l] = q[l];
    end
    ex_we    = (st == S_EXP);
    ex_lane  = b;
    ex_addr  = LA'(d.dst[wo].addr);
    if (d.op == EW_GATES)
      ex_wdata = (wo <= 3'd1) ? -EW'(15) : ((wo == 3'd2) ? -EW'(14) : EW'(0));
    else
      ex_wdata = ev + ((d.rnd == 2'd0) ? EW'(0) : EW'(s_rq));
  end

  // ---------------------------------------------------------------- control
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0; ld_v <= 1'b0;
    end else begin
      done <= 1'b0;
      ld_v <= lm_re;
      ld_rd <= rd;
      unique case (st)
        S_IDLE: if (start) begin d <= desc; b <= '0; st <= S_LANE; end
        S_LANE: begin
          for (int s = 0; s < 6; s++) e[s] <= expf[slane(s)][LA'(d.src[s].addr)];
          maxbl <= '0;
          pass  <= (d.rnd == 2'd0 || d.op == EW_GATES);
          k <= '0; rd <= '0;
          st <= S_RD;
        end
        S_RD: begin
          if (rd_last) begin rd <= '0; st <= S_LAND; end
          else rd <= rd_next;
        end
        S_LAND: begin wo <= '0; st <= S_EX; end
        S_EX: begin
          if (!pass) begin
            if (wmax > maxbl) maxbl <= wmax;
            if (k == nw - 1) begin k <= '0; pass <= 1'b1; end
            else k <= k + 1'b1;
            st <= S_RD;
          end else if (wo == nout - 1) begin
            wo <= '0;
            if (k == nw - 1) st <= S_EXP;
            else begin k <= k + 1'b1; st <= S_RD; end
          end else wo <= wo + 1'b1;
        end
        S_EXP: begin
          if (wo == nout - 1) begin
            wo <= '0;
            if (b == 3'(d.nl - 1)) begin st <= S_IDLE; done <= 1'b1; end
            else begin b <= b + 1'b1; st <= S_LANE; end
          end else wo <= wo + 1'b1;
        end
        default: st <= S_IDLE;
      endcase
    end
  end
  // read landing
  always_ff @(posedge clk)
    if (ld_v) for (int l = 0; l < 16; l++) buf_[3'(ld_rd >> 1)][ld_rd[0]][l] <= lm_rdata[slane(int'(ld_rd >> 1))][l];
endmodule
