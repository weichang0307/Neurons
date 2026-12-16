// Planner unit (spec 6.9, golden GoldenPlanner._act). Operations issued by the sequencer (UOP_PL):
//   INIT    mean_s = plan mean shifted one step (last step repeated), std_s = std_init
//   ITER    start an iteration: from the second on, mean_s/std_s = refit result and the stream-1 base advances
//   SAMPLE  candidate actions of the next 8 samples (one per lane) -> lane memory: step h at addr + h, 6 x Q14,
//           exponent -14; clears the lane returns
//   RET     R[lane] += rshift_round(g_h * to_fixed(r, 16), 16), r = element 0 of the vector at addr
//   VAL     R[lane] += rshift_round(clamp(to_fixed(v, 16), 0, r_max) * c_v, 8); insert (R, sample) into top-E
//   REFIT   softmax weights over the elites, new mean and std
//   PICK    action -> lane 0 of the vector at addr (eval: mean[0]; train: elite k drawn from stream 2);
//           plan mean = refit mean, stream counters advance
//   ZSTAT   latent normalizer (golden GoldenTrainer._zstat): batch mean and unbiased std (isqrt, + 4) of the
//           27 x 8 latents at addr + 8 i (Q12), registers copied on update 1 and blended (0.05) every 20th;
//           then ZISD. Register block at addr2: + 0 mu hi, + 8 mu lo, + 16 isd hi, + 24 isd lo, + 32 sd hi,
//           + 40 sd lo (32-bit values as 16-bit halves in lane 0; the ZNORM elementwise op reads mu and isd)
//   ZISD    isd = (2^32 + sd/2) / sd per dimension (after the registers are loaded or updated)
//   MSAVE   plan mean -> lane 0 of the 3 words at addr (element 6 h + a)   (READ 0x23, SNAPSHOT)
//   MLOAD   lane 0 of the 3 words at addr -> plan mean                     (LOAD 0x23, RESTORE, INIT)
// System registers (DMA / SYS): stream-1/2 counters, update counter.
// Candidate actions are never stored: REFIT and PICK regenerate them from their draw indices
// (sample i, step h, action a, uniform j: ctr + 192 i + 24 h + 4 a + j).
module wm_plan
#(
  parameter integer LDEPTH = 1024
) (
  input wire clk,
  input wire rst_n,
  input wire start,
  input wire [3:0] op,
  input wire [$clog2(LDEPTH)-1:0] addr,
  input wire [$clog2(LDEPTH)-1:0] addr2,
  input wire train,           // PLAN arg0: 1 = training (pick an elite)
  input wire [7:0] nsamp,           // PLAN arg1: N (64 or 128)
  output wire busy,
  output reg done,
  // configuration
  input wire [31:0] base1,           // stream bases (hash32 of seed and stream)
  input wire [31:0] base2,
  input wire [135:0] g_h,       // gamma^h, Q16
  input wire [15:0] c_v,             // gamma^H / (1 - gamma), Q8
  input wire [31:0] r_max,           // Q16
  input wire [15:0] std_init,        // Q14
  input wire [15:0] std_min,
  input wire [3:0] tau_shift,       // temperature 2^-tau_shift
  input wire rw_we,
  input wire [5:0] rw_idx,
  input wire [31:0] rw_data,
  output wire [31:0] ctr1_o, ctr2_o, nupd_o,
  // lane memory and exponents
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
  localparam integer LA = $clog2(LDEPTH);

  // Explicit width and signedness of intermediate results.
  function automatic [5:0] to_u6(input [5:0] value);
    to_u6 = value;
  endfunction
  function automatic [31:0] to_u32(input [31:0] value);
    to_u32 = value;
  endfunction
  function automatic [13:0] to_u14(input [13:0] value);
    to_u14 = value;
  endfunction
  function automatic signed [63:0] to_s64(input signed [63:0] value);
    to_s64 = value;
  endfunction
  function automatic signed [15:0] to_s16(input signed [15:0] value);
    to_s16 = value;
  endfunction
  function automatic [63:0] to_u64(input [63:0] value);
    to_u64 = value;
  endfunction
  function automatic signed [47:0] to_s48(input signed [47:0] value);
    to_s48 = value;
  endfunction
  function automatic signed [5:0] to_s6(input signed [5:0] value);
    to_s6 = value;
  endfunction
  function automatic signed [31:0] to_s32(input signed [31:0] value);
    to_s32 = value;
  endfunction
  function automatic signed [LA-1:0] to_sLA(input signed [LA-1:0] value);
    to_sLA = value;
  endfunction
  function automatic [LA-1:0] to_uLA(input [LA-1:0] value);
    to_uLA = value;
  endfunction
  function automatic [6:0] to_u7(input [6:0] value);
    to_u7 = value;
  endfunction
  function automatic signed [39:0] to_s40(input signed [39:0] value);
    to_s40 = value;
  endfunction
  function automatic signed [4:0] to_s5(input signed [4:0] value);
    to_s5 = value;
  endfunction
  function automatic [95:0] to_u96(input [95:0] value);
    to_u96 = value;
  endfunction
  function automatic [3:0] to_u4(input [3:0] value);
    to_u4 = value;
  endfunction
  function automatic [4:0] to_u5(input [4:0] value);
    to_u5 = value;
  endfunction
  function automatic [47:0] to_u48(input [47:0] value);
    to_u48 = value;
  endfunction
  function automatic [23:0] to_u24(input [23:0] value);
    to_u24 = value;
  endfunction
  function automatic signed [19:0] to_s20(input signed [19:0] value);
    to_s20 = value;
  endfunction
  function automatic [55:0] to_u56(input [55:0] value);
    to_u56 = value;
  endfunction
  function automatic signed [95:0] to_s96(input signed [95:0] value);
    to_s96 = value;
  endfunction
  function automatic [15:0] to_u16(input [15:0] value);
    to_u16 = value;
  endfunction

  localparam integer H = 8, A = 6, NA = H * A;
  localparam signed [63:0] LIM = 64'sd16384;
  localparam [5:0] S_IDLE = 6'd0, S_SAMPW = 6'd1, S_RRD = 6'd2, S_RLAND = 6'd3, S_RACC = 6'd4,
                     S_VINS = 6'd5, S_F_SUM = 6'd6, S_F_SS = 6'd7, S_F_VAR = 6'd8, S_F_VARW = 6'd9,
                     S_F_SDW = 6'd10, S_F_Z = 6'd11, S_F_ZW = 6'd12, S_F_RC = 6'd13, S_F_RCW = 6'd14,
                     S_F_WN = 6'd15, S_F_GEN = 6'd16, S_F_GENW = 6'd17, S_F_MEAN = 6'd18, S_F_SQ = 6'd19,
                     S_F_SQW = 6'd20, S_P_DRAWW = 6'd21, S_P_K = 6'd22, S_P_GEN = 6'd23, S_P_GENW = 6'd24,
                     S_P_WR = 6'd25, S_Z_RD = 6'd26, S_Z_ACC = 6'd27, S_Z_SQ = 6'd28, S_Z_SQW = 6'd29,
                     S_Z_RRD = 6'd30, S_Z_RLD = 6'd31, S_Z_UPD = 6'd32, S_Z_DIV = 6'd33, S_Z_DIVW = 6'd34,
                     S_Z_WR = 6'd35, S_M_WR = 6'd36, S_M_RD = 6'd37, S_M_LD = 6'd38, S_FIN = 6'd39;

  // persistent state (plan.main.mean, rng counters of streams 1 and 2)
  reg [((H * A) * 16) - 1:0] mean_p;
  reg [31:0] ctr1, ctr2;

  reg [5:0] st;
  reg [3:0] opr;
  reg [LA-1:0] ad;
  reg [((H * A) * 16) - 1:0] mean_s, std_s;      // sampling parameters of the current iteration
  reg [((H * A) * 16) - 1:0] mean_n, std_n;      // refit result
  reg signed [47:0] R[0:7];
  reg [2:0] hc;                                        // RET step
  reg [3:0] batch;
  reg first;
  // top-E list (descending, stable)
  reg signed [47:0] tr[0:31];
  reg [6:0] ti[0:31];
  reg [5:0] tcnt;
  wire [5:0] E;
  wire [2:0] lgE;
  assign E   = to_u6(nsamp >> 2);
  assign lgE = (nsamp == 8'd128) ? 3'd5 : 3'd4;
  assign busy = (st != S_IDLE);

  // ---------------------------------------------------------------- action generator
  // gen_start: sample gen_si, first gen_na actions (row-major h, a). Emits gen_v/gen_j/gen_act.
  reg gen_start, gen_busy, gen_v;
  reg [6:0] gen_si;
  reg [5:0] gen_na, gen_j;
  reg signed [15:0] gen_act;
  reg [7:0] g_dc;                                      // draws issued
  reg [7:0] g_oc;                                      // draws received
  wire g_iss;
  wire h_in_v, h_out_v;
  wire [31:0] h_x, h_q;
  reg [13:0] g_us;
  reg pick_draw;                                // stream-2 draw instead of the generator
  wm_hash32 u_hash (.clk(clk), .rst_n(rst_n), .in_valid(h_in_v), .x(h_x), .out_valid(h_out_v), .h(h_q));
  assign g_iss  = gen_busy && (g_dc < {gen_na, 2'b00});
  assign h_in_v = g_iss || pick_draw;
  assign h_x    = pick_draw ? base2 + ctr2 : base1 + ctr1 + to_u32(gen_si) * 32'd192 + to_u32(g_dc);
  always @* begin : calc_1
    reg signed [63:0] eps, ac, m, s;
    reg [5:0] j;
    reg [13:0] us;
    j  = to_u6(g_oc >> 2);
    us = g_us + to_u14(h_q[11:0]);
    m  = to_s64($signed(mean_s[16*((j / 6)*A + (j % 6)) +: 16]));
    s  = to_s64($signed(std_s[16*((j / 6)*A + (j % 6)) +: 16]));
    eps = ((to_s64($signed({1'b0, us})) - 64'sd8190) * to_s64($signed({1'b0, SQRT3_Q14})) + 64'sd8192) >>> 14;
    ac  = (gen_si == 0) ? m : m + ((s * eps + 64'sd2048) >>> 12);
    if (ac > LIM) ac = LIM;
    if (ac < -LIM) ac = -LIM;
    gen_act = to_s16(ac);
    gen_j   = j;
    gen_v   = gen_busy && h_out_v && (g_oc[1:0] == 2'd3);
  end
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      gen_busy <= 1'b0;
    end else if (gen_start) begin
      gen_busy <= 1'b1; g_dc <= 0; g_oc <= 0; g_us <= 0;
    end else if (gen_busy) begin
      if (g_iss) g_dc <= g_dc + 1'b1;
      if (h_out_v) begin
        g_oc <= g_oc + 1'b1;
        g_us <= (g_oc[1:0] == 2'd3) ? 0 : g_us + to_u14(h_q[11:0]);
        if (g_oc == {gen_na, 2'b00} - 1'b1) gen_busy <= 1'b0;
      end
    end
  end

  // ---------------------------------------------------------------- divider, isqrt, exp
  reg dv_start;
  wire dv_done, dv_busy;
  reg [63:0] dv_n;
  wire [63:0] dv_q;
  reg [47:0] dv_d;
  wire [47:0] dv_r;
  wm_div #(.WN(64), .WD(48)) u_div (.clk(clk), .rst_n(rst_n), .start(dv_start), .n(dv_n), .d(dv_d), .busy(dv_busy),
                                    .done(dv_done), .q(dv_q), .r(dv_r));
  reg sq_start;
  wire sq_done, sq_busy;
  reg [95:0] sq_v;
  wire [47:0] sq_root;
  wm_isqrt #(.W(96)) u_sq (.clk(clk), .rst_n(rst_n), .start(sq_start), .v(sq_v), .busy(sq_busy), .done(sq_done),
                           .root(sq_root));
  reg signed [31:0] ez;
  wire [16:0] ew_;
  wm_exp_q #(.ZW(32)) u_exp (.z(ez), .w(ew_));

  // ---------------------------------------------------------------- refit registers
  reg [5:0] j;                                        // elite / lane / action counter
  reg signed [63:0] acc;
  reg signed [47:0] mu;
  reg [63:0] ss;
  reg [47:0] sd;
  reg [16:0] w[0:31];
  reg [19:0] wn[0:31];
  reg [23:0] S;
  reg [47:0] recip;
  reg signed [55:0] am[0:(NA)-1];
  reg [55:0] av[0:(NA)-1];
  reg passb;
  reg [5:0] k;
  reg [31:0] tpick;
  reg [255:0] wb;

  function automatic signed [63:0] rsr(input signed [63:0] x, input integer s);
    begin
      rsr = (s == 0) ? x : (x + (64'sd1 <<< (s - 1))) >>> s;
    end
  endfunction

  // returns: scalars of the lane being processed
  reg signed [15:0] rv[0:7];
  reg signed [EW-1:0] re_[0:7];
  reg signed [63:0] fx, inc;
  reg signed [47:0] rnew;
  reg signed [63:0] vcl;
  always @* begin
    fx  = shift64(to_s64(rv[j[2:0]]), re_[j[2:0]] + 24'sd16);
    vcl = (fx < 0) ? 64'sd0 : ((fx > to_u64(r_max)) ? to_u64(r_max) : fx);
    inc = (opr == 4'd3) ? rsr(to_u64(g_h[17*hc +: 17]) * fx, 16) : rsr(vcl * to_u64(c_v), 8);
    rnew = R[j[2:0]] + to_s48(inc);
  end

  // top-E insertion position for rnew (after all entries >= rnew: stable)
  reg [5:0] ipos;
  always @* begin : loop_p_2
    integer p;
    ipos = tcnt;
    for (p = 31; p >= 0; p = p - 1) if (to_s6(p) < tcnt && tr[p] < rnew) ipos = to_s6(p);
  end

  // ---------------------------------------------------------------- latent normalizer registers
  localparam integer ZNV = 27;                              // latent vectors t = 16 .. 42 (golden v_tmin, L - 1 - nstep)
  localparam integer K_MU = 3277;                           // round(0.05 * 2^16)
  reg [LA-1:0] ad2;
  reg [31:0] n_upd;                                   // TRAIN updates so far
  reg zisd_only, zpb;
  reg [2:0] zw, zk;
  reg [4:0] zi;
  reg [3:0] zd;
  reg signed [39:0] zsum[0:15];
  reg [63:0] zss[0:15];
  reg signed [31:0] zmb[0:15], zsb[0:15], zmr[0:15], zsr[0:15];
  reg [31:0] zir[0:15];
  reg signed [31:0] zf[0:7][0:15];
  always @*
    begin : loop_l_e_3 integer l, e; for (l = 0; l < 8; l = l + 1)
      for (e = 0; e < 16; e = e + 1) begin : calc_4
        reg signed [63:0] v;
        v = shift64(to_s64($signed(lm_rdata[16*((l)*16 + (e)) +: 16])), $signed(expf[24*((l)*LDEPTH + (ad + to_sLA(8 * to_s32(zi)))) +: 24]) + 24'sd12);
        zf[l][e] = (v > 64'sd524288) ? 32'sd524288 : ((v < -64'sd524288) ? -32'sd524288 : to_s32(v));
      end end

  // ---------------------------------------------------------------- memory ports
  always @* begin
    lm_re = (st == S_RRD); lm_raddr = ad;
    if (st == S_Z_RD)  begin lm_re = 1'b1; lm_raddr = ad + to_sLA(8 * to_s32(zi)) + to_uLA(zw); end
    if (st == S_Z_RRD) begin lm_re = 1'b1; lm_raddr = ad2 + to_sLA(8 * to_s32((zk >= 3'd2) ? zk + 3'd2 : zk)) + to_uLA(zw); end
    lm_we = 1'b0; lm_wlane = j[2:0]; lm_waddr = ad; lm_wdata = wb;
    ex_we = 1'b0; ex_lane = j[2:0]; ex_addr = ad; ex_wdata = -24'sd14;
    if (st == S_SAMPW && gen_v && (gen_j % 6) == 5) begin : loop_l_5
      integer l;
      lm_we = 1'b1; lm_waddr = ad + to_uLA(gen_j / 6); ex_we = 1'b1; ex_addr = ad + to_uLA(gen_j / 6);
      for (l = 0; l < 16; l = l + 1) lm_wdata[16*l +: 16] = (l < A) ? ((l == A - 1) ? gen_act : $signed(wb[16*l +: 16])) : 16'sd0;
    end
    if (st == S_P_WR) begin
      lm_we = 1'b1; lm_wlane = 3'd0; ex_we = 1'b1; ex_lane = 3'd0;
    end
    if (st == S_M_RD) begin lm_re = 1'b1; lm_raddr = ad + to_uLA(j); end
    if (st == S_M_WR) begin : loop_l_6
      integer l;
      lm_we = 1'b1; lm_wlane = 3'd0; lm_waddr = ad + to_uLA(j); ex_we = 1'b1; ex_lane = 3'd0; ex_addr = ad;
      for (l = 0; l < 16; l = l + 1) lm_wdata[16*l +: 16] = (16 * to_s32(j) + l < NA) ? $signed(mean_p[16*(((16 * to_s32(j) + l) / A)*A + ((16 * to_s32(j) + l) % A)) +: 16]) : 16'sd0;
    end
    if (st == S_Z_WR) begin : loop_e_7 integer e;                             // zk: mu hi, mu lo, isd hi, isd lo, sd hi, sd lo
      lm_we = 1'b1; lm_wlane = 3'd0; lm_waddr = ad2 + to_sLA(8 * to_s32(zk)) + to_uLA(zw);
      for (e = 0; e < 16; e = e + 1)
        case (zk)
          3'd0: lm_wdata[16*e +: 16] = zmr[e][31:16];
          3'd1: lm_wdata[16*e +: 16] = zmr[e][15:0];
          3'd2: lm_wdata[16*e +: 16] = zir[e][31:16];
          3'd3: lm_wdata[16*e +: 16] = zir[e][15:0];
          3'd4: lm_wdata[16*e +: 16] = zsr[e][31:16];
          default: lm_wdata[16*e +: 16] = zsr[e][15:0];
        endcase
    end
  end

  // ---------------------------------------------------------------- control
  always @* ez = (dv_q > 64'd65536) ? -32'sd65536 : -to_u32(dv_q);      // z = -q, clamped at -16 (Q12)

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0; gen_start <= 1'b0; dv_start <= 1'b0; sq_start <= 1'b0; pick_draw <= 1'b0;
    end else begin
      done <= 1'b0; gen_start <= 1'b0; dv_start <= 1'b0; sq_start <= 1'b0; pick_draw <= 1'b0;
      case (st)
        S_IDLE: if (start) begin
          opr <= op; ad <= addr; j <= 0;
          case (op)
            4'd0: begin : loop_h_a_8 integer h, a;                                                       // INIT
              for (h = 0; h < H; h = h + 1) for (a = 0; a < A; a = a + 1) begin
                mean_s[16*((h)*A + (a)) +: 16] <= $signed(mean_p[16*(((h == H - 1) ? h : h + 1)*A + (a)) +: 16]);
                std_s[16*((h)*A + (a)) +: 16]  <= $signed(std_init);
              end
              first <= 1'b1;
              st <= S_FIN;
            end
            4'd1: begin                                                       // ITER
              if (!first) begin
                mean_s <= mean_n; std_s <= std_n;
                ctr1 <= ctr1 + to_u32(nsamp) * 32'd192;
              end
              first <= 1'b0; batch <= 0; tcnt <= 0;
              st <= S_FIN;
            end
            4'd2: begin : loop_l_9 integer l;                                                       // SAMPLE
              hc <= 0;
              for (l = 0; l < 8; l = l + 1) R[l] <= 0;
              gen_si <= to_u7({batch, 3'd0}); gen_na <= to_s6(NA); gen_start <= 1'b1;
              st <= S_SAMPW;
            end
            4'd3, 4'd4: st <= S_RRD;                                          // RET, VAL
            4'd5: begin acc <= 0; st <= S_F_SUM; end                         // REFIT
            4'd6: begin                                                       // PICK
              if (train) begin pick_draw <= 1'b1; st <= S_P_DRAWW; end
              else begin : loop_a_l_10
                integer a, l;
                for (a = 0; a < A; a = a + 1) begin : calc_11
                  reg signed [15:0] v;
                  v = $signed(mean_n[16*((0)*A + (a)) +: 16]);
                  wb[16*a +: 16] <= (v > 16'sd16384) ? 16'sd16384 : ((v < -16'sd16384) ? -16'sd16384 : v);
                end
                for (l = A; l < 16; l = l + 1) wb[16*l +: 16] <= 0;
                st <= S_P_WR;
              end
            end
            4'd7, 4'd8: begin : loop_e_12 integer e;                                                 // ZSTAT, ZISD
              ad2 <= addr2; zisd_only <= (op == 4'd8); zw <= 0; zi <= 0; zpb <= 1'b0; zk <= 0;
              for (e = 0; e < 16; e = e + 1) begin zsum[e] <= 0; zss[e] <= 0; end
              st <= (op == 4'd8) ? S_Z_RRD : S_Z_RD;
            end
            4'd9:  st <= S_M_WR;                                              // MSAVE
            4'd10: st <= S_M_RD;                                              // MLOAD
            default: st <= S_FIN;
          endcase
        end
        S_M_WR: if (j == 3'd2) st <= S_FIN; else j <= j + 1'b1;
        S_M_RD: st <= S_M_LD;
        S_M_LD: begin : loop_l_13
          integer l;
          for (l = 0; l < 16; l = l + 1) if (16 * to_s32(j) + l < NA)
            mean_p[16*(((16 * to_s32(j) + l) / A)*A + ((16 * to_s32(j) + l) % A)) +: 16] <= $signed(lm_rdata[16*((0)*16 + (l)) +: 16]);
          if (j == 3'd2) st <= S_FIN; else begin j <= j + 1'b1; st <= S_M_RD; end
        end

        // ---- ZSTAT / ZISD, one 16-dimension word at a time
        S_Z_RD: st <= S_Z_ACC;
        S_Z_ACC: begin : loop_e_14
          integer e;
          for (e = 0; e < 16; e = e + 1) begin : loop_l_15
            integer l;
            reg signed [39:0] sacc;
            reg [63:0] qacc;
            sacc = zsum[e]; qacc = zss[e];
            for (l = 0; l < 8; l = l + 1) begin : calc_16
              reg signed [39:0] dz;
              sacc = sacc + to_s40(zf[l][e]);
              dz = to_s40(zf[l][e]) - to_s40(zmb[e]);
              qacc = qacc + to_s64(dz * dz);
            end
            if (!zpb) zsum[e] <= sacc; else zss[e] <= qacc;
          end
          if (zi == to_s5(ZNV - 1)) begin
            zi <= 0;
            if (!zpb) begin : loop_e_17
              integer e;
              for (e = 0; e < 16; e = e + 1) begin : loop_l_18 integer l;                   // mu = floor((sum + 108) / 216)
                reg signed [39:0] x, q;
                x = zsum[e];
                for (l = 0; l < 8; l = l + 1) x = x + to_s40(zf[l][e]);
                x = x + 40'sd108;
                q = x / 40'sd216;
                if (x < 0 && q * 40'sd216 != x) q = q - 1;
                zmb[e] <= to_s32(q);
              end
              zpb <= 1'b1; st <= S_Z_RD;
            end else begin zd <= 0; st <= S_Z_SQ; end
          end else begin zi <= zi + 1'b1; st <= S_Z_RD; end
        end
        S_Z_SQ: begin sq_v <= to_u96((zss[zd] + 64'd107) / 64'd215); sq_start <= 1'b1; st <= S_Z_SQW; end
        S_Z_SQW: if (sq_done) begin
          zsb[zd] <= to_u32(sq_root) + 32'sd4;
          if (zd == 4'd15) begin zk <= 0; st <= S_Z_RRD; end
          else begin zd <= zd + 1'b1; st <= S_Z_SQ; end
        end
        S_Z_RRD: st <= S_Z_RLD;
        S_Z_RLD: begin : loop_e_19 integer e;                                            // zk: mu hi, mu lo, sd hi, sd lo
          for (e = 0; e < 16; e = e + 1)
            case (zk)
              3'd0: zmr[e][31:16] <= $signed(lm_rdata[16*((0)*16 + (e)) +: 16]);
              3'd1: zmr[e][15:0]  <= $signed(lm_rdata[16*((0)*16 + (e)) +: 16]);
              3'd2: zsr[e][31:16] <= $signed(lm_rdata[16*((0)*16 + (e)) +: 16]);
              default: zsr[e][15:0] <= $signed(lm_rdata[16*((0)*16 + (e)) +: 16]);
            endcase
          if (zk == 3'd3) st <= S_Z_UPD;
          else begin zk <= zk + 1'b1; st <= S_Z_RRD; end
        end
        S_Z_UPD: begin : loop_e_20
          integer e;
          if (!zisd_only)
            for (e = 0; e < 16; e = e + 1)
              if (n_upd == 0) begin zmr[e] <= zmb[e]; zsr[e] <= zsb[e]; end
              else if ((n_upd + 1) % 20 == 0) begin : calc_21
                reg signed [63:0] dm, ds;
                dm = ((to_s64(zmb[e]) - to_s64(zmr[e])) * K_MU + 64'sd32768) >>> 16;
                ds = to_s64(zsr[e]) + (((to_s64(zsb[e]) - to_s64(zsr[e])) * K_MU + 64'sd32768) >>> 16);
                zmr[e] <= zmr[e] + to_s32(dm);
                zsr[e] <= (ds < 1) ? 32'sd1 : to_s32(ds);
              end
          zd <= 0; st <= S_Z_DIV;
        end
        S_Z_DIV: begin
          dv_n <= (64'd1 << 32) + to_s64(zsr[zd] >>> 1); dv_d <= to_s48(zsr[zd]); dv_start <= 1'b1; st <= S_Z_DIVW;
        end
        S_Z_DIVW: if (dv_done) begin
          zir[zd] <= to_u32(dv_q);
          if (zd == 4'd15) begin zk <= 0; st <= S_Z_WR; end
          else begin zd <= zd + 1'b1; st <= S_Z_DIV; end
        end
        S_Z_WR: begin
          if (zk == 3'd5) begin : loop_e_22
            integer e;
            zk <= 0; zpb <= 1'b0; zi <= 0;
            for (e = 0; e < 16; e = e + 1) begin zsum[e] <= 0; zss[e] <= 0; end
            if (zw == 3'd7) begin
              if (!zisd_only) n_upd <= n_upd + 1'b1;
              st <= S_FIN;
            end else begin zw <= zw + 1'b1; st <= zisd_only ? S_Z_RRD : S_Z_RD; end
          end else zk <= zk + 1'b1;
        end

        // ---- SAMPLE: lane j = sample batch*8 + j
        S_SAMPW: begin
          if (gen_v) begin
            wb[16*(to_u4(gen_j % 6)) +: 16] <= gen_act;
            if (gen_j == to_s6(NA - 1)) begin
              if (j == 6'd7) st <= S_FIN;
              else begin
                j <= j + 1'b1;
                gen_si <= to_u7({batch, 3'd0}) + to_u7(j) + 1'b1; gen_start <= 1'b1;
              end
            end
          end
        end

        // ---- RET / VAL
        S_RRD:   st <= S_RLAND;
        S_RLAND: begin : loop_l_23
          integer l;
          for (l = 0; l < 8; l = l + 1) begin rv[l] <= $signed(lm_rdata[16*((l)*16 + (0)) +: 16]); re_[l] <= $signed(expf[24*((l)*LDEPTH + (ad)) +: 24]); end
          j <= 0;
          st <= (opr == 4'd3) ? S_RACC : S_VINS;
        end
        S_RACC: begin
          R[j[2:0]] <= rnew;
          if (j == 6'd7) begin hc <= hc + 1'b1; st <= S_FIN; end
          else j <= j + 1'b1;
        end
        S_VINS: begin
          R[j[2:0]] <= rnew;
          if (ipos < E) begin : loop_p_24
            integer p;
            for (p = 31; p > 0; p = p - 1)
              if (to_s6(p) > ipos) begin tr[p] <= tr[p - 1]; ti[p] <= ti[p - 1]; end
            tr[to_u5(ipos)] <= rnew; ti[to_u5(ipos)] <= to_u7({batch, j[2:0]});
            if (tcnt < E) tcnt <= tcnt + 1'b1;
          end
          if (j == 6'd7) begin batch <= batch + 1'b1; st <= S_FIN; end
          else j <= j + 1'b1;
        end

        // ---- REFIT
        S_F_SUM: begin                                                        // mu = rshift_round(sum, lgE)
          acc <= acc + to_s64(tr[to_u5(j)]);
          if (j == E - 1) begin j <= 0; st <= S_F_SS; ss <= 0; end
          else j <= j + 1'b1;
          if (j == E - 1) mu <= to_s48(rsr(acc + to_s64(tr[to_u5(j)]), to_s32(lgE)));
        end
        S_F_SS: begin : calc_25
          reg signed [63:0] dd;
          dd = to_s64(tr[to_u5(j)]) - to_s64(mu);
          ss <= ss + to_s64(dd * dd);
          if (j == E - 1) st <= S_F_VAR;
          else j <= j + 1'b1;
        end
        S_F_VAR: begin
          dv_n <= ss + to_u64((E - 1) >> 1); dv_d <= to_u48(E - 1); dv_start <= 1'b1; st <= S_F_VARW;
        end
        S_F_VARW: if (dv_done) begin sq_v <= to_u96(dv_q); sq_start <= 1'b1; st <= S_F_SDW; end
        S_F_SDW: if (sq_done) begin
          sd <= (sq_root == 0) ? 48'd1 : sq_root;
          j <= 0; S <= 0;
          st <= S_F_Z;
        end
        S_F_Z: begin                                                          // z_j = -floor(((-d) << (12-tau) + sd/2) / sd)
          dv_n <= to_s64((to_s64(tr[0]) - to_s64(tr[to_u5(j)])) <<< (12 - to_s32(tau_shift))) + to_u64(sd >> 1);
          dv_d <= sd; dv_start <= 1'b1; st <= S_F_ZW;
        end
        S_F_ZW: if (dv_done) begin
          w[to_u5(j)] <= ew_; S <= S + to_u24(ew_);
          if (j == E - 1) st <= S_F_RC;
          else begin j <= j + 1'b1; st <= S_F_Z; end
        end
        S_F_RC: begin
          dv_n <= (64'd1 << 40) + to_u64(S >> 1); dv_d <= to_u48(S); dv_start <= 1'b1; st <= S_F_RCW;
        end
        S_F_RCW: if (dv_done) begin recip <= dv_q[47:0]; j <= 0; st <= S_F_WN; end
        S_F_WN: begin
          wn[to_u5(j)] <= to_s20(rsr(to_u64(w[to_u5(j)]) * to_u64(recip), 24));
          if (j == E - 1) begin : loop_i_26
            integer i;
            j <= 0; passb <= 1'b0;
            for (i = 0; i < NA; i = i + 1) begin am[i] <= 0; av[i] <= 0; end
            st <= S_F_GEN;
          end else j <= j + 1'b1;
        end
        S_F_GEN: begin gen_si <= ti[to_u5(j)]; gen_na <= to_s6(NA); gen_start <= 1'b1; st <= S_F_GENW; end
        S_F_GENW: begin
          if (gen_v) begin
            if (!passb) am[gen_j] <= am[gen_j] + to_u56(to_u64(wn[to_u5(j)]) * to_s64(gen_act));
            else begin : calc_27
              reg signed [63:0] dd;
              dd = to_s64(gen_act) - to_s64($signed(mean_n[16*((gen_j / 6)*A + (gen_j % 6)) +: 16]));
              av[gen_j] <= av[gen_j] + to_u56(to_u64(wn[to_u5(j)]) * dd * dd);
            end
            if (gen_j == to_s6(NA - 1)) begin
              if (j == E - 1) begin
                j <= 0;
                st <= passb ? S_F_SQ : S_F_MEAN;
              end else begin j <= j + 1'b1; st <= S_F_GEN; end
            end
          end
        end
        S_F_MEAN: begin : loop_i_28
          integer i;
          for (i = 0; i < NA; i = i + 1) mean_n[16*((i / 6)*A + (i % 6)) +: 16] <= to_s16(rsr(to_s64(am[i]), 16));
          passb <= 1'b1;
          st <= S_F_GEN;
        end
        S_F_SQ: begin sq_v <= to_s96(rsr(to_u64(av[j]), 16)); sq_start <= 1'b1; st <= S_F_SQW; end
        S_F_SQW: if (sq_done) begin
          std_n[16*((j / 6)*A + (j % 6)) +: 16] <= (sq_root < to_u48(std_min)) ? $signed(std_min) : to_u16(sq_root);
          if (j == to_s6(NA - 1)) st <= S_FIN;
          else begin j <= j + 1'b1; st <= S_F_SQ; end
        end

        // ---- PICK (training): t = (u * S) >> 32, k = #{cumsum(w) <= t}, action = elite k at step 0
        S_P_DRAWW: if (h_out_v) begin
          tpick <= to_u32((to_u64(h_q) * to_u64(S)) >> 32);
          acc <= 0; k <= 0; j <= 0;
          st <= S_P_K;
        end
        S_P_K: begin : calc_29
          reg [63:0] c;
          c = to_s64(acc) + to_u64(w[to_u5(j)]);
          acc <= c;
          if (c <= to_u64(tpick)) k <= k + 1'b1;
          if (j == E - 1) st <= S_P_GEN;
          else j <= j + 1'b1;
        end
        S_P_GEN: begin gen_si <= ti[to_u5(k)]; gen_na <= to_s6(A); gen_start <= 1'b1; st <= S_P_GENW; end
        S_P_GENW: if (gen_v) begin
          wb[16*(to_u4(gen_j)) +: 16] <= gen_act;
          if (gen_j == to_s6(A - 1)) begin : loop_l_30
            integer l;
            for (l = A; l < 16; l = l + 1) wb[16*l +: 16] <= 0;
            st <= S_P_WR;
          end
        end
        S_P_WR: begin
          mean_p <= mean_n;
          ctr1 <= ctr1 + to_u32(nsamp) * 32'd192;
          if (train) ctr2 <= ctr2 + 1'b1;
          st <= S_FIN;
        end
        S_FIN: begin done <= 1'b1; st <= S_IDLE; end
        default: st <= S_IDLE;
      endcase
      if (rw_we) begin
        if (rw_idx == to_s6(SR_CTR1)) ctr1 <= rw_data;
        if (rw_idx == to_s6(SR_CTR2)) ctr2 <= rw_data;
        if (rw_idx == to_s6(SR_NUPD)) n_upd <= rw_data;
      end
    end
  end
  assign ctr1_o = ctr1;
  assign ctr2_o = ctr2;
  assign nupd_o = n_upd;
endmodule
