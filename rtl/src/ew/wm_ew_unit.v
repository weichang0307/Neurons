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
#(
  parameter integer LDEPTH = 1024
) (
  input wire clk,
  input wire rst_n,
  input wire start,
  input wire [310:0] desc,
  input wire [95:0] keys,
  input wire [150:0] tcfg,
  output wire busy,
  output reg done,
  output reg lm_re,
  output reg [$clog2(LDEPTH)-1:0] lm_raddr,
  input wire [2047:0] lm_rdata,
  output reg lm_we,
  output reg [2:0] lm_wlane,
  output reg [$clog2(LDEPTH)-1:0] lm_waddr,
  output reg [255:0] lm_wdata,
  input wire [((8 * LDEPTH) * 24) - 1:0] expf,
  output reg ex_we,
  output reg [2:0] ex_lane,
  output reg [$clog2(LDEPTH)-1:0] ex_addr,
  output reg signed [24-1:0] ex_wdata
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  genvar l;

  localparam integer LA = $clog2(LDEPTH);
  // Explicit width and signedness of intermediate results.
  function automatic signed [(MX_DW+2)-1:0] to_sMX_DW_2(input signed [(MX_DW+2)-1:0] value);
    to_sMX_DW_2 = value;
  endfunction
  function automatic [4:0] to_u5(input [4:0] value);
    to_u5 = value;
  endfunction
  function automatic signed [4:0] to_s5(input signed [4:0] value);
    to_s5 = value;
  endfunction
  function automatic signed [31:0] to_s32(input signed [31:0] value);
    to_s32 = value;
  endfunction
  function automatic signed [23:0] to_s24(input signed [23:0] value);
    to_s24 = value;
  endfunction
  function automatic signed [63:0] to_s64(input signed [63:0] value);
    to_s64 = value;
  endfunction
  function automatic signed [9:0] to_s10(input signed [9:0] value);
    to_s10 = value;
  endfunction
  function automatic [63:0] to_u64(input [63:0] value);
    to_u64 = value;
  endfunction
  function automatic [31:0] to_u32(input [31:0] value);
    to_u32 = value;
  endfunction
  function automatic signed [3:0] to_s4(input signed [3:0] value);
    to_s4 = value;
  endfunction
  function automatic [2:0] to_u3(input [2:0] value);
    to_u3 = value;
  endfunction
  function automatic [LA-1:0] to_uLA(input [LA-1:0] value);
    to_uLA = value;
  endfunction
  function automatic signed [LA-1:0] to_sLA(input signed [LA-1:0] value);
    to_sLA = value;
  endfunction
  function automatic signed [15:0] to_s16(input signed [15:0] value);
    to_s16 = value;
  endfunction
  function automatic [23:0] to_u24(input [23:0] value);
    to_u24 = value;
  endfunction

  localparam signed [MX_DW+1:0] WONE = 1;
  localparam [2:0] S_IDLE = 3'd0, S_LANE = 3'd1, S_RD = 3'd2, S_LAND = 3'd3, S_EX = 3'd4,
                     S_EXP = 3'd5;

  reg [2:0] st;
  reg [310:0] d;
  reg [2:0] b;                        // lane
  reg [MX_DW-1:0] k;                  // word
  reg pass;                     // 0: max pass, 1: final
  reg [3:0] rd;                       // read step: source rd>>1, word half rd&1
  reg ld_v;                     // landing of the previous read
  reg [3:0] ld_rd;
  reg [2:0] wo;                       // output index (writes, exponent writes)
  reg signed [EW-1:0] e[0:5];          // lane exponents of the sources
  reg signed [15:0] buf_[0:5][0:1][0:15];  // two words per source
  reg [6:0] maxbl;
  wire [MX_DW-1:0] nw;
  wire [2:0] nout;
  assign nw   = (d[`WM_EW_DESC_N] + 10'sd15) >> 4;
  assign nout = (d[`WM_EW_DESC_OP] == EW_GATES) ? 3'd6 : 3'd1;
  assign busy = (st != S_IDLE);
  // source lane: lane 0 for broadcast operands
  function automatic [2:0] slane(input integer s);
    begin
      slane = (d[`WM_EW_DESC_OP] == EW_BCAST || (d[`WM_EW_DESC_OP] == EW_ZNORM && s >= 1)) ? 3'd0 : b;
    end
  endfunction

  // ---------------------------------------------------------------- source windows
  reg signed [MX_DW+1:0] wst[0:5];     // window start index (signed)
  reg signed [15:0] P[0:5][0:15];
  reg pv[0:5][0:15];
  always @* begin : loop_s_1
    integer s;
    for (s = 0; s < 6; s = s + 1) begin : loop_l_2
      integer l;
      reg [3:0] sh;
      wst[s] = to_sMX_DW_2($signed({1'b0, k}) <<< 4) + to_sMX_DW_2($signed(d[`WM_EW_DESC_SRC_OFF(s)]));
      sh = wst[s][3:0];
      for (l = 0; l < 16; l = l + 1) begin : calc_3
        reg signed [MX_DW+1:0] i;
        reg [4:0] pos;
        i = wst[s] + to_sMX_DW_2(l);
        pos = to_u5(sh) + to_s5(l);
        pv[s][l] = (i >= 0) && (i < to_sMX_DW_2($signed({1'b0, d[`WM_EW_DESC_SRC_N(s)]})));
        P[s][l]  = pv[s][l] ? (pos[4] ? buf_[s][1][pos[3:0]] : buf_[s][0][pos[3:0]]) : 16'sd0;
      end
    end
  end

  // ---------------------------------------------------------------- lane scalars
  reg signed [EW-1:0] er01, er12, erc, ergo, egr, egz, egn, ev, erq;
  always @* begin : loop_s_4
    integer s;
    reg signed [EW-1:0] mn, mx;
    er01 = align_er(e[0], e[1]);
    er12 = align_er(e[1], e[2]);
    erq  = align_er(e[1], -24'sd16);
    ergo = align_er(e[0] + e[1], e[0] + e[2]);
    egr  = align_er(e[0], e[3]);
    egz  = align_er(e[1], e[4]);
    egn  = align_er(e[2], e[5] - 24'sd15);
    mn = e[0]; mx = e[0];
    for (s = 1; s < 6; s = s + 1)
      if (s < to_s32(d[`WM_EW_DESC_NSRC])) begin
        if (e[s] < mn) mn = e[s];
        if (e[s] > mx) mx = e[s];
      end
    erc = (mx - to_s24(MAX_ALIGN) > mn) ? mx - to_s24(MAX_ALIGN) : mn;
    case (d[`WM_EW_DESC_OP])
      EW_ADD:     ev = er01;
      EW_MUL:     ev = e[0] + e[1] + to_s24($signed(d[`WM_EW_DESC_EOFF]));
      EW_MULOMZ:  ev = e[0] + e[1];
      EW_MULDIFF: ev = e[0] + er12;
      EW_CONCAT:  ev = erc;
      EW_GRUOUT:  ev = ergo;
      EW_NORM:    ev = er01 + e[2];
      EW_ZNORM:   ev = -24'sd32;
      EW_MULDQ, EW_VTD: ev = e[0] + erq;
      default:    ev = e[0];                       // COPY, MASK
    endcase
  end

  // ---------------------------------------------------------------- TRAIN loss scalars (element 0 of the lane)
  reg signed [63:0] q16[0:5];                     // {element 0, element 1} of each source as a 32-bit value
  reg signed [63:0] rsum, ytgt, hr, hv;
  always @* begin : loop_s_j_5
    integer s, j;
    reg signed [63:0] vt;
    hr = shift64(to_s64(P[0][0]), e[0] + 24'sd16);                     // HEADS: r = to_fixed(r_hat, 16)
    hv = shift64(to_s64(P[1][0]), e[1] + 24'sd16);                     //        v = clamp(to_fixed(V, 16), 0, r_max)
    if (hv < 0) hv = 0;
    if (hv > to_s64($signed({1'b0, tcfg[`WM_TRAIN_CFG_R_MAX]}))) hv = to_s64($signed({1'b0, tcfg[`WM_TRAIN_CFG_R_MAX]}));
    for (s = 0; s < 6; s = s + 1) q16[s] = to_s64($signed({P[s][0], P[s][1]}));
    rsum = 0;
    for (j = 0; j < 5; j = j + 1) rsum = rsum + ((q16[j] * to_s64($signed({1'b0, tcfg[`WM_TRAIN_CFG_G_K(j)]})) + 64'sd32768) >>> 16);
    vt = shift64(to_s64(P[2][0]), e[2] + 24'sd16);
    if (vt < 0) vt = 0;
    if (vt > to_s64($signed({1'b0, tcfg[`WM_TRAIN_CFG_R_MAX]}))) vt = to_s64($signed({1'b0, tcfg[`WM_TRAIN_CFG_R_MAX]}));
    ytgt = ((q16[3] * to_s64($signed({1'b0, tcfg[`WM_TRAIN_CFG_C1G]})) + 64'sd32768) >>> 16) +
           ((vt * to_s64($signed({1'b0, tcfg[`WM_TRAIN_CFG_GN]})) + 64'sd32768) >>> 16);
  end

  // ---------------------------------------------------------------- element datapath
  reg signed [63:0] V[0:15];
  reg vv[0:15];                           // dest element valid (j < n)
  // GATES
  reg signed [63:0] sr_in[0:15], sz_in[0:15], sn_in[0:15];
  wire signed [15:0] gr[0:15], gz[0:15], gn[0:15];
  wire signed [17:0] slr[0:15], slz[0:15], sln[0:15];
  generate
  for (l = 0; l < 16; l = l + 1) begin : g_gate
    wm_tanh_pwl #(.W(64)) u_r (.m(sr_in[l]), .e(egr), .sig(1'b1), .y(gr[l]), .slope(slr[l]));
    wm_tanh_pwl #(.W(64)) u_z (.m(sz_in[l]), .e(egz), .sig(1'b1), .y(gz[l]), .slope(slz[l]));
    wm_tanh_pwl #(.W(64)) u_n (.m(sn_in[l]), .e(egn), .sig(1'b0), .y(gn[l]), .slope(sln[l]));
  end
  endgenerate
  always @* begin : loop_l_6
    integer l;
    for (l = 0; l < 16; l = l + 1) begin
      sr_in[l] = shift64(to_s64(P[0][l]), e[0] - egr) + shift64(to_s64(P[3][l]), e[3] - egr);
      sz_in[l] = shift64(to_s64(P[1][l]), e[1] - egz) + shift64(to_s64(P[4][l]), e[4] - egz);
      sn_in[l] = shift64(to_s64(P[2][l]), e[2] - egn) + shift64(to_s64(gr[l]) * to_s64(P[5][l]), e[5] - 24'sd15 - egn);
    end
  end
  always @* begin : loop_l_7
    integer l;
    for (l = 0; l < 16; l = l + 1) begin : calc_8
      reg signed [63:0] a, c, dd;
      a = 0; c = 0; dd = 0;
      vv[l] = ((k << 4) + to_s10(l)) < d[`WM_EW_DESC_N];
      case (d[`WM_EW_DESC_OP])
        EW_COPY, EW_BCAST: V[l] = d[`WM_EW_DESC_NEG] ? -to_s64(P[0][l]) : to_s64(P[0][l]);
        EW_ADD: begin
          a = shift64(to_s64(P[0][l]), e[0] - er01);
          c = shift64(to_s64(P[1][l]), e[1] - er01);
          V[l] = d[`WM_EW_DESC_NEG] ? a - c : a + c;
        end
        EW_MUL:     V[l] = to_s64(P[0][l]) * to_s64(P[1][l]);
        EW_MULOMZ:  V[l] = to_s64(P[0][l]) * (64'sd32768 - to_s64(P[1][l]));
        EW_MULDIFF: begin
          dd = shift64(to_s64(P[1][l]), e[1] - er12) - shift64(to_s64(P[2][l]), e[2] - er12);
          V[l] = to_s64(P[0][l]) * dd;
        end
        EW_MASK:    V[l] = (P[1][l] > 0) ? to_s64(P[0][l]) : 64'sd0;
        EW_CONCAT: begin : loop_s_9
          integer s;
          V[l] = 0;
          for (s = 0; s < 6; s = s + 1)
            if (s < to_s32(d[`WM_EW_DESC_NSRC]) && pv[s][l]) V[l] = shift64(to_s64(P[s][l]), e[s] - erc);
        end
        EW_GRUOUT: begin
          a = (64'sd32768 - to_s64(P[0][l])) * to_s64(P[1][l]);
          c = to_s64(P[0][l]) * to_s64(P[2][l]);
          V[l] = shift64(a, e[0] + e[1] - ergo) + shift64(c, e[0] + e[2] - ergo);
        end
        EW_NORM: begin
          dd = shift64(to_s64(P[0][l]), e[0] - er01) - shift64(to_s64(P[1][l]), e[1] - er01);
          V[l] = dd * to_s64(P[2][l]);
        end
        EW_ZNORM: begin
          dd = shift64(to_s64(P[0][l]), e[0] + 24'sd12) - to_s64($signed({P[1][l], P[2][l]}));
          V[l] = dd * to_u64({P[3][l], P[4][l]});
        end
        EW_MULDQ: begin
          dd = shift64(to_s64(P[1][l]), e[1] - erq) - shift64(q16[2], -24'sd16 - erq);
          V[l] = to_s64(P[0][l]) * dd;
        end
        EW_RSUM:    V[l] = (l == 0) ? (rsum >>> 16) : to_u64(rsum[15:0]);
        EW_HEADS:   V[l] = (l == 0) ? (hr >>> 16) : ((l == 1) ? to_u64(hr[15:0]) : ((l == 2) ? (hv >>> 16) : to_u64(hv[15:0])));
        EW_VTD: begin
          dd = shift64(to_s64(P[1][l]), e[1] - erq) - shift64(ytgt, -24'sd16 - erq);
          V[l] = to_s64(P[0][l]) * dd;
        end
        default:    V[l] = 0;
      endcase
      if (!vv[l]) V[l] = 0;
    end
  end

  // ---------------------------------------------------------------- rounding
  reg [6:0] wmax;
  wire [6:0] s_rq;
  wire [511:0] u;
  reg rng_en;
  wire signed [15:0] q[0:15];
  wm_rng16 u_rng (.clk(clk), .en(rng_en), .keys(keys), .idx(d[`WM_EW_DESC_RNG_IDX] + to_u32(b) * to_u32(d[`WM_EW_DESC_N]) + (to_u32(k) << 4)), .u(u));
  wm_requant_shift u_rs (.bl_max(maxbl), .b16(d[`WM_EW_DESC_B16]), .s(s_rq));
  generate
  for (l = 0; l < 16; l = l + 1) begin : g_rq
    wm_requant_lane #(.W(64)) u_q (.m(V[l]), .s(s_rq), .stoch(d[`WM_EW_DESC_RND] == 2'd2), .u(u[32*l +: 32]), .b16(d[`WM_EW_DESC_B16]), .q(q[l]));
  end
  endgenerate
  always @* begin : loop_l_10
    integer l;
    wmax = 0;
    for (l = 0; l < 16; l = l + 1) if (bitlen64(V[l]) > wmax) wmax = bitlen64(V[l]);
  end

  // ---------------------------------------------------------------- read schedule: only the words a window needs
  reg [11:0] need;
  reg [3:0] rd_next;
  reg rd_last;
  always @* begin : loop_r_11
    integer r;
    for (r = 0; r < 12; r = r + 1) begin : calc_12
      reg signed [MX_DW+1:0] w0, nwd;
      w0  = wst[r >> 1] >>> 4;
      nwd = to_sMX_DW_2($signed({1'b0, (d[`WM_EW_DESC_SRC_N(r >> 1)] + 10'sd15) >> 4}));
      if (r >= 2 * to_s32(d[`WM_EW_DESC_NSRC])) need[r] = 1'b0;
      else if (r[0] == 1'b0)     need[r] = (w0 >= 0) && (w0 < nwd);
      else                       need[r] = (wst[r >> 1][3:0] != 0) && (w0 + WONE >= 0) && (w0 + WONE < nwd);
    end
    rd_next = 4'd15;
    for (r = 11; r >= 0; r = r - 1) if (r > to_s32(rd) && need[r]) rd_next = to_s4(r);
    rd_last = (rd_next == 4'd15);
  end

  // ---------------------------------------------------------------- memory ports
  always @* begin : loop_l_13
    integer l;
    reg [2:0] s;
    reg signed [MX_DW+1:0] w;
    s = to_u3(rd >> 1);
    w = wst[s] >>> 4;                                  // signed: windows may start before element 0
    if (rd[0]) w = w + WONE;
    lm_re    = (st == S_RD) && need[rd];
    lm_raddr = to_uLA(d[`WM_EW_DESC_SRC_ADDR(s)]) + to_sLA(w);
    rng_en   = (st == S_RD) && (rd == 0);
    lm_we    = (st == S_EX) && pass;
    lm_wlane = b;
    lm_waddr = to_uLA(d[`WM_EW_DESC_DST_ADDR(wo)]) + to_uLA(k);
    for (l = 0; l < 16; l = l + 1) begin
      if (!vv[l])                 lm_wdata[16*l +: 16] = 0;
      else if (d[`WM_EW_DESC_OP] == EW_GATES)
        case (wo)
          3'd0: lm_wdata[16*l +: 16] = gr[l];
          3'd1: lm_wdata[16*l +: 16] = gz[l];
          3'd2: lm_wdata[16*l +: 16] = gn[l];
          3'd3: lm_wdata[16*l +: 16] = to_s16(slr[l]);
          3'd4: lm_wdata[16*l +: 16] = to_s16(slz[l]);
          default: lm_wdata[16*l +: 16] = to_s16(sln[l]);
        endcase
      else if (d[`WM_EW_DESC_RND] == 2'd0)     lm_wdata[16*l +: 16] = to_s16(V[l]);
      else                        lm_wdata[16*l +: 16] = q[l];
    end
    ex_we    = (st == S_EXP);
    ex_lane  = b;
    ex_addr  = to_uLA(d[`WM_EW_DESC_DST_ADDR(wo)]);
    if (d[`WM_EW_DESC_OP] == EW_GATES)
      ex_wdata = (wo <= 3'd1) ? -24'sd15 : ((wo == 3'd2) ? -24'sd14 : 24'sd0);
    else
      ex_wdata = ev + ((d[`WM_EW_DESC_RND] == 2'd0) ? 24'sd0 : to_u24(s_rq));
  end

  // ---------------------------------------------------------------- control
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0; ld_v <= 1'b0;
    end else begin
      done <= 1'b0;
      ld_v <= lm_re;
      ld_rd <= rd;
      case (st)
        S_IDLE: if (start) begin d <= desc; b <= 0; st <= S_LANE; end
        S_LANE: begin : loop_s_14
          integer s;
          for (s = 0; s < 6; s = s + 1) e[s] <= $signed(expf[24*((slane(s))*LDEPTH + (to_uLA(d[`WM_EW_DESC_SRC_ADDR(s)]))) +: 24]);
          maxbl <= 0;
          pass  <= (d[`WM_EW_DESC_RND] == 2'd0 || d[`WM_EW_DESC_OP] == EW_GATES);
          k <= 0; rd <= 0;
          st <= S_RD;
        end
        S_RD: begin
          if (rd_last) begin rd <= 0; st <= S_LAND; end
          else rd <= rd_next;
        end
        S_LAND: begin wo <= 0; st <= S_EX; end
        S_EX: begin
          if (!pass) begin
            if (wmax > maxbl) maxbl <= wmax;
            if (k == nw - 1) begin k <= 0; pass <= 1'b1; end
            else k <= k + 1'b1;
            st <= S_RD;
          end else if (wo == nout - 1) begin
            wo <= 0;
            if (k == nw - 1) st <= S_EXP;
            else begin k <= k + 1'b1; st <= S_RD; end
          end else wo <= wo + 1'b1;
        end
        S_EXP: begin
          if (wo == nout - 1) begin
            wo <= 0;
            if (b == to_u3(d[`WM_EW_DESC_NL] - 1)) begin st <= S_IDLE; done <= 1'b1; end
            else begin b <= b + 1'b1; st <= S_LANE; end
          end else wo <= wo + 1'b1;
        end
        default: st <= S_IDLE;
      endcase
    end
  end
  // read landing
  always @(posedge clk)
    begin : loop_l_15 integer l; if (ld_v) for (l = 0; l < 16; l = l + 1) buf_[to_u3(ld_rd >> 1)][ld_rd[0]][l] <= $signed(lm_rdata[16*((slane(to_s32(ld_rd >> 1)))*16 + (l)) +: 16]); end
endmodule
