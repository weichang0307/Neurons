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
  import wm_pkg::*;
#(
  parameter int LDEPTH = 1024,
  localparam int LA = $clog2(LDEPTH)
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  input  logic [3:0]  op,
  input  logic [LA-1:0] addr,
  input  logic [LA-1:0] addr2,
  input  logic        train,           // PLAN arg0: 1 = training (pick an elite)
  input  logic [7:0]  nsamp,           // PLAN arg1: N (64 or 128)
  output logic        busy,
  output logic        done,
  // configuration
  input  logic [31:0] base1,           // stream bases (hash32 of seed and stream)
  input  logic [31:0] base2,
  input  logic [7:0][16:0] g_h,       // gamma^h, Q16
  input  logic [15:0] c_v,             // gamma^H / (1 - gamma), Q8
  input  logic [31:0] r_max,           // Q16
  input  logic [15:0] std_init,        // Q14
  input  logic [15:0] std_min,
  input  logic [3:0]  tau_shift,       // temperature 2^-tau_shift
  input  logic        rw_we,
  input  logic [5:0]  rw_idx,
  input  logic [31:0] rw_data,
  output logic [31:0] ctr1_o, ctr2_o, nupd_o,
  // lane memory and exponents
  output logic        lm_re,
  output logic [LA-1:0] lm_raddr,
  input  logic signed [15:0] lm_rdata [8][16],
  output logic        lm_we,
  output logic [2:0]  lm_wlane,
  output logic [LA-1:0] lm_waddr,
  output logic signed [15:0] lm_wdata [16],
  input  logic signed [EW-1:0] expf [8][LDEPTH],
  output logic        ex_we,
  output logic [2:0]  ex_lane,
  output logic [LA-1:0] ex_addr,
  output logic signed [EW-1:0] ex_wdata
);
  localparam int H = 8, A = 6, NA = H * A;
  localparam logic signed [63:0] LIM = 64'sd16384;
  typedef enum logic [5:0] {
    S_IDLE, S_SAMPW, S_RRD, S_RLAND, S_RACC, S_VINS,
    S_F_SUM, S_F_SS, S_F_VAR, S_F_VARW, S_F_SDW, S_F_Z, S_F_ZW, S_F_RC, S_F_RCW, S_F_WN,
    S_F_GEN, S_F_GENW, S_F_MEAN, S_F_SQ, S_F_SQW,
    S_P_DRAWW, S_P_K, S_P_GEN, S_P_GENW, S_P_WR,
    S_Z_RD, S_Z_ACC, S_Z_SQ, S_Z_SQW, S_Z_RRD, S_Z_RLD, S_Z_UPD, S_Z_DIV, S_Z_DIVW, S_Z_WR,
    S_M_WR, S_M_RD, S_M_LD, S_FIN
  } st_e;

  // persistent state (plan.main.mean, rng counters of streams 1 and 2)
  logic signed [15:0] mean_p [H][A];
  logic [31:0] ctr1, ctr2;

  st_e st;
  logic [3:0] opr;
  logic [LA-1:0] ad;
  logic signed [15:0] mean_s [H][A], std_s [H][A];      // sampling parameters of the current iteration
  logic signed [15:0] mean_n [H][A], std_n [H][A];      // refit result
  logic signed [47:0] R [8];
  logic [2:0] hc;                                        // RET step
  logic [3:0] batch;
  logic       first;
  // top-E list (descending, stable)
  logic signed [47:0] tr [32];
  logic [6:0]  ti [32];
  logic [5:0]  tcnt;
  logic [5:0]  E;
  logic [2:0]  lgE;
  assign E   = 6'(nsamp >> 2);
  assign lgE = (nsamp == 8'd128) ? 3'd5 : 3'd4;
  assign busy = (st != S_IDLE);

  // ---------------------------------------------------------------- action generator
  // gen_start: sample gen_si, first gen_na actions (row-major h, a). Emits gen_v/gen_j/gen_act.
  logic       gen_start, gen_busy, gen_v;
  logic [6:0] gen_si;
  logic [5:0] gen_na, gen_j;
  logic signed [15:0] gen_act;
  logic [7:0] g_dc;                                      // draws issued
  logic [7:0] g_oc;                                      // draws received
  logic       g_iss;
  logic       h_in_v, h_out_v;
  logic [31:0] h_x, h_q;
  logic [13:0] g_us;
  logic        pick_draw;                                // stream-2 draw instead of the generator
  wm_hash32 u_hash (.clk(clk), .rst_n(rst_n), .in_valid(h_in_v), .x(h_x), .out_valid(h_out_v), .h(h_q));
  assign g_iss  = gen_busy && (g_dc < {gen_na, 2'b00});
  assign h_in_v = g_iss || pick_draw;
  assign h_x    = pick_draw ? base2 + ctr2 : base1 + ctr1 + 32'(gen_si) * 32'd192 + 32'(g_dc);
  always_comb begin
    logic signed [63:0] eps, ac, m, s;
    logic [5:0] j;
    logic [13:0] us;
    j  = 6'(g_oc >> 2);
    us = g_us + 14'(h_q[11:0]);
    m  = 64'(mean_s[j / 6][j % 6]);
    s  = 64'(std_s[j / 6][j % 6]);
    eps = ((64'(signed'({1'b0, us})) - 64'sd8190) * 64'(signed'({1'b0, SQRT3_Q14})) + 64'sd8192) >>> 14;
    ac  = (gen_si == 0) ? m : m + ((s * eps + 64'sd2048) >>> 12);
    if (ac > LIM) ac = LIM;
    if (ac < -LIM) ac = -LIM;
    gen_act = 16'(ac);
    gen_j   = j;
    gen_v   = gen_busy && h_out_v && (g_oc[1:0] == 2'd3);
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      gen_busy <= 1'b0;
    end else if (gen_start) begin
      gen_busy <= 1'b1; g_dc <= '0; g_oc <= '0; g_us <= '0;
    end else if (gen_busy) begin
      if (g_iss) g_dc <= g_dc + 1'b1;
      if (h_out_v) begin
        g_oc <= g_oc + 1'b1;
        g_us <= (g_oc[1:0] == 2'd3) ? '0 : g_us + 14'(h_q[11:0]);
        if (g_oc == {gen_na, 2'b00} - 1'b1) gen_busy <= 1'b0;
      end
    end
  end

  // ---------------------------------------------------------------- divider, isqrt, exp
  logic        dv_start, dv_done, dv_busy;
  logic [63:0] dv_n, dv_q;
  logic [47:0] dv_d, dv_r;
  wm_div #(.WN(64), .WD(48)) u_div (.clk(clk), .rst_n(rst_n), .start(dv_start), .n(dv_n), .d(dv_d), .busy(dv_busy),
                                    .done(dv_done), .q(dv_q), .r(dv_r));
  logic        sq_start, sq_done, sq_busy;
  logic [95:0] sq_v;
  logic [47:0] sq_root;
  wm_isqrt #(.W(96)) u_sq (.clk(clk), .rst_n(rst_n), .start(sq_start), .v(sq_v), .busy(sq_busy), .done(sq_done),
                           .root(sq_root));
  logic signed [31:0] ez;
  logic [16:0] ew_;
  wm_exp_q #(.ZW(32)) u_exp (.z(ez), .w(ew_));

  // ---------------------------------------------------------------- refit registers
  logic [5:0]  j;                                        // elite / lane / action counter
  logic signed [63:0] acc;
  logic signed [47:0] mu;
  logic [63:0] ss;
  logic [47:0] sd;
  logic [16:0] w [32];
  logic [19:0] wn [32];
  logic [23:0] S;
  logic [47:0] recip;
  logic signed [55:0] am [NA];
  logic [55:0] av [NA];
  logic        passb;
  logic [5:0]  k;
  logic [31:0] tpick;
  logic signed [15:0] wb [16];

  function automatic logic signed [63:0] rsr(input logic signed [63:0] x, input int s);
    return (s == 0) ? x : (x + (64'sd1 <<< (s - 1))) >>> s;
  endfunction

  // returns: scalars of the lane being processed
  logic signed [15:0] rv [8];
  logic signed [EW-1:0] re_ [8];
  logic signed [63:0] fx, inc;
  logic signed [47:0] rnew;
  logic signed [63:0] vcl;
  always_comb begin
    fx  = shift64(64'(rv[j[2:0]]), re_[j[2:0]] + EW'(16));
    vcl = (fx < 0) ? 64'sd0 : ((fx > 64'(r_max)) ? 64'(r_max) : fx);
    inc = (opr == 4'd3) ? rsr(64'(g_h[hc]) * fx, 16) : rsr(vcl * 64'(c_v), 8);
    rnew = R[j[2:0]] + 48'(inc);
  end

  // top-E insertion position for rnew (after all entries >= rnew: stable)
  logic [5:0] ipos;
  always_comb begin
    ipos = tcnt;
    for (int p = 31; p >= 0; p--) if (6'(p) < tcnt && tr[p] < rnew) ipos = 6'(p);
  end

  // ---------------------------------------------------------------- latent normalizer registers
  localparam int ZNV = 27;                              // latent vectors t = 16 .. 42 (golden v_tmin, L - 1 - nstep)
  localparam int K_MU = 3277;                           // round(0.05 * 2^16)
  logic [LA-1:0] ad2;
  logic [31:0] n_upd;                                   // TRAIN updates so far
  logic        zisd_only, zpb;
  logic [2:0]  zw, zk;
  logic [4:0]  zi;
  logic [3:0]  zd;
  logic signed [39:0] zsum [16];
  logic [63:0] zss [16];
  logic signed [31:0] zmb [16], zsb [16], zmr [16], zsr [16];
  logic [31:0] zir [16];
  logic signed [31:0] zf [8][16];
  always_comb
    for (int l = 0; l < 8; l++)
      for (int e = 0; e < 16; e++) begin
        logic signed [63:0] v;
        v = shift64(64'(lm_rdata[l][e]), expf[l][ad + LA'(8 * int'(zi))] + EW'(12));
        zf[l][e] = (v > 64'sd524288) ? 32'sd524288 : ((v < -64'sd524288) ? -32'sd524288 : 32'(v));
      end

  // ---------------------------------------------------------------- memory ports
  always_comb begin
    lm_re = (st == S_RRD); lm_raddr = ad;
    if (st == S_Z_RD)  begin lm_re = 1'b1; lm_raddr = ad + LA'(8 * int'(zi)) + LA'(zw); end
    if (st == S_Z_RRD) begin lm_re = 1'b1; lm_raddr = ad2 + LA'(8 * int'((zk >= 3'd2) ? zk + 3'd2 : zk)) + LA'(zw); end
    lm_we = 1'b0; lm_wlane = j[2:0]; lm_waddr = ad; lm_wdata = wb;
    ex_we = 1'b0; ex_lane = j[2:0]; ex_addr = ad; ex_wdata = -EW'(14);
    if (st == S_SAMPW && gen_v && (gen_j % 6) == 5) begin
      lm_we = 1'b1; lm_waddr = ad + LA'(gen_j / 6); ex_we = 1'b1; ex_addr = ad + LA'(gen_j / 6);
      for (int l = 0; l < 16; l++) lm_wdata[l] = (l < A) ? ((l == A - 1) ? gen_act : wb[l]) : 16'sd0;
    end
    if (st == S_P_WR) begin
      lm_we = 1'b1; lm_wlane = 3'd0; ex_we = 1'b1; ex_lane = 3'd0;
    end
    if (st == S_M_RD) begin lm_re = 1'b1; lm_raddr = ad + LA'(j); end
    if (st == S_M_WR) begin
      lm_we = 1'b1; lm_wlane = 3'd0; lm_waddr = ad + LA'(j); ex_we = 1'b1; ex_lane = 3'd0; ex_addr = ad;
      for (int l = 0; l < 16; l++) lm_wdata[l] = (16 * int'(j) + l < NA) ? mean_p[(16 * int'(j) + l) / A][(16 * int'(j) + l) % A] : 16'sd0;
    end
    if (st == S_Z_WR) begin                             // zk: mu hi, mu lo, isd hi, isd lo, sd hi, sd lo
      lm_we = 1'b1; lm_wlane = 3'd0; lm_waddr = ad2 + LA'(8 * int'(zk)) + LA'(zw);
      for (int e = 0; e < 16; e++)
        unique case (zk)
          3'd0: lm_wdata[e] = zmr[e][31:16];
          3'd1: lm_wdata[e] = zmr[e][15:0];
          3'd2: lm_wdata[e] = zir[e][31:16];
          3'd3: lm_wdata[e] = zir[e][15:0];
          3'd4: lm_wdata[e] = zsr[e][31:16];
          default: lm_wdata[e] = zsr[e][15:0];
        endcase
    end
  end

  // ---------------------------------------------------------------- control
  always_comb ez = (dv_q > 64'd65536) ? -32'sd65536 : -32'(dv_q);      // z = -q, clamped at -16 (Q12)

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0; gen_start <= 1'b0; dv_start <= 1'b0; sq_start <= 1'b0; pick_draw <= 1'b0;
    end else begin
      done <= 1'b0; gen_start <= 1'b0; dv_start <= 1'b0; sq_start <= 1'b0; pick_draw <= 1'b0;
      unique case (st)
        S_IDLE: if (start) begin
          opr <= op; ad <= addr; j <= '0;
          unique case (op)
            4'd0: begin                                                       // INIT
              for (int h = 0; h < H; h++) for (int a = 0; a < A; a++) begin
                mean_s[h][a] <= mean_p[(h == H - 1) ? h : h + 1][a];
                std_s[h][a]  <= signed'(std_init);
              end
              first <= 1'b1;
              st <= S_FIN;
            end
            4'd1: begin                                                       // ITER
              if (!first) begin
                mean_s <= mean_n; std_s <= std_n;
                ctr1 <= ctr1 + 32'(nsamp) * 32'd192;
              end
              first <= 1'b0; batch <= '0; tcnt <= '0;
              st <= S_FIN;
            end
            4'd2: begin                                                       // SAMPLE
              hc <= '0;
              for (int l = 0; l < 8; l++) R[l] <= '0;
              gen_si <= 7'({batch, 3'd0}); gen_na <= 6'(NA); gen_start <= 1'b1;
              st <= S_SAMPW;
            end
            4'd3, 4'd4: st <= S_RRD;                                          // RET, VAL
            4'd5: begin acc <= '0; st <= S_F_SUM; end                         // REFIT
            4'd6: begin                                                       // PICK
              if (train) begin pick_draw <= 1'b1; st <= S_P_DRAWW; end
              else begin
                for (int a = 0; a < A; a++) begin
                  logic signed [15:0] v;
                  v = mean_n[0][a];
                  wb[a] <= (v > 16'sd16384) ? 16'sd16384 : ((v < -16'sd16384) ? -16'sd16384 : v);
                end
                for (int l = A; l < 16; l++) wb[l] <= '0;
                st <= S_P_WR;
              end
            end
            4'd7, 4'd8: begin                                                 // ZSTAT, ZISD
              ad2 <= addr2; zisd_only <= (op == 4'd8); zw <= '0; zi <= '0; zpb <= 1'b0; zk <= '0;
              for (int e = 0; e < 16; e++) begin zsum[e] <= '0; zss[e] <= '0; end
              st <= (op == 4'd8) ? S_Z_RRD : S_Z_RD;
            end
            4'd9:  st <= S_M_WR;                                              // MSAVE
            4'd10: st <= S_M_RD;                                              // MLOAD
            default: st <= S_FIN;
          endcase
        end
        S_M_WR: if (j == 3'd2) st <= S_FIN; else j <= j + 1'b1;
        S_M_RD: st <= S_M_LD;
        S_M_LD: begin
          for (int l = 0; l < 16; l++) if (16 * int'(j) + l < NA)
            mean_p[(16 * int'(j) + l) / A][(16 * int'(j) + l) % A] <= lm_rdata[0][l];
          if (j == 3'd2) st <= S_FIN; else begin j <= j + 1'b1; st <= S_M_RD; end
        end

        // ---- ZSTAT / ZISD, one 16-dimension word at a time
        S_Z_RD: st <= S_Z_ACC;
        S_Z_ACC: begin
          for (int e = 0; e < 16; e++) begin
            logic signed [39:0] sacc;
            logic [63:0] qacc;
            sacc = zsum[e]; qacc = zss[e];
            for (int l = 0; l < 8; l++) begin
              logic signed [39:0] dz;
              sacc = sacc + 40'(zf[l][e]);
              dz = 40'(zf[l][e]) - 40'(zmb[e]);
              qacc = qacc + 64'(dz * dz);
            end
            if (!zpb) zsum[e] <= sacc; else zss[e] <= qacc;
          end
          if (zi == 5'(ZNV - 1)) begin
            zi <= '0;
            if (!zpb) begin
              for (int e = 0; e < 16; e++) begin                   // mu = floor((sum + 108) / 216)
                logic signed [39:0] x, q;
                x = zsum[e];
                for (int l = 0; l < 8; l++) x = x + 40'(zf[l][e]);
                x = x + 40'sd108;
                q = x / 40'sd216;
                if (x < 0 && q * 40'sd216 != x) q = q - 1;
                zmb[e] <= 32'(q);
              end
              zpb <= 1'b1; st <= S_Z_RD;
            end else begin zd <= '0; st <= S_Z_SQ; end
          end else begin zi <= zi + 1'b1; st <= S_Z_RD; end
        end
        S_Z_SQ: begin sq_v <= 96'((zss[zd] + 64'd107) / 64'd215); sq_start <= 1'b1; st <= S_Z_SQW; end
        S_Z_SQW: if (sq_done) begin
          zsb[zd] <= 32'(sq_root) + 32'sd4;
          if (zd == 4'd15) begin zk <= '0; st <= S_Z_RRD; end
          else begin zd <= zd + 1'b1; st <= S_Z_SQ; end
        end
        S_Z_RRD: st <= S_Z_RLD;
        S_Z_RLD: begin                                            // zk: mu hi, mu lo, sd hi, sd lo
          for (int e = 0; e < 16; e++)
            unique case (zk)
              3'd0: zmr[e][31:16] <= lm_rdata[0][e];
              3'd1: zmr[e][15:0]  <= lm_rdata[0][e];
              3'd2: zsr[e][31:16] <= lm_rdata[0][e];
              default: zsr[e][15:0] <= lm_rdata[0][e];
            endcase
          if (zk == 3'd3) st <= S_Z_UPD;
          else begin zk <= zk + 1'b1; st <= S_Z_RRD; end
        end
        S_Z_UPD: begin
          if (!zisd_only)
            for (int e = 0; e < 16; e++)
              if (n_upd == 0) begin zmr[e] <= zmb[e]; zsr[e] <= zsb[e]; end
              else if ((n_upd + 1) % 20 == 0) begin
                logic signed [63:0] dm, ds;
                dm = ((64'(zmb[e]) - 64'(zmr[e])) * K_MU + 64'sd32768) >>> 16;
                ds = 64'(zsr[e]) + (((64'(zsb[e]) - 64'(zsr[e])) * K_MU + 64'sd32768) >>> 16);
                zmr[e] <= zmr[e] + 32'(dm);
                zsr[e] <= (ds < 1) ? 32'sd1 : 32'(ds);
              end
          zd <= '0; st <= S_Z_DIV;
        end
        S_Z_DIV: begin
          dv_n <= (64'd1 << 32) + 64'(zsr[zd] >>> 1); dv_d <= 48'(zsr[zd]); dv_start <= 1'b1; st <= S_Z_DIVW;
        end
        S_Z_DIVW: if (dv_done) begin
          zir[zd] <= 32'(dv_q);
          if (zd == 4'd15) begin zk <= '0; st <= S_Z_WR; end
          else begin zd <= zd + 1'b1; st <= S_Z_DIV; end
        end
        S_Z_WR: begin
          if (zk == 3'd5) begin
            zk <= '0; zpb <= 1'b0; zi <= '0;
            for (int e = 0; e < 16; e++) begin zsum[e] <= '0; zss[e] <= '0; end
            if (zw == 3'd7) begin
              if (!zisd_only) n_upd <= n_upd + 1'b1;
              st <= S_FIN;
            end else begin zw <= zw + 1'b1; st <= zisd_only ? S_Z_RRD : S_Z_RD; end
          end else zk <= zk + 1'b1;
        end

        // ---- SAMPLE: lane j = sample batch*8 + j
        S_SAMPW: begin
          if (gen_v) begin
            wb[4'(gen_j % 6)] <= gen_act;
            if (gen_j == 6'(NA - 1)) begin
              if (j == 6'd7) st <= S_FIN;
              else begin
                j <= j + 1'b1;
                gen_si <= 7'({batch, 3'd0}) + 7'(j) + 1'b1; gen_start <= 1'b1;
              end
            end
          end
        end

        // ---- RET / VAL
        S_RRD:   st <= S_RLAND;
        S_RLAND: begin
          for (int l = 0; l < 8; l++) begin rv[l] <= lm_rdata[l][0]; re_[l] <= expf[l][ad]; end
          j <= '0;
          st <= (opr == 4'd3) ? S_RACC : S_VINS;
        end
        S_RACC: begin
          R[j[2:0]] <= rnew;
          if (j == 6'd7) begin hc <= hc + 1'b1; st <= S_FIN; end
          else j <= j + 1'b1;
        end
        S_VINS: begin
          R[j[2:0]] <= rnew;
          if (ipos < E) begin
            for (int p = 31; p > 0; p--)
              if (6'(p) > ipos) begin tr[p] <= tr[p - 1]; ti[p] <= ti[p - 1]; end
            tr[5'(ipos)] <= rnew; ti[5'(ipos)] <= 7'({batch, j[2:0]});
            if (tcnt < E) tcnt <= tcnt + 1'b1;
          end
          if (j == 6'd7) begin batch <= batch + 1'b1; st <= S_FIN; end
          else j <= j + 1'b1;
        end

        // ---- REFIT
        S_F_SUM: begin                                                        // mu = rshift_round(sum, lgE)
          acc <= acc + 64'(tr[5'(j)]);
          if (j == E - 1) begin j <= '0; st <= S_F_SS; ss <= '0; end
          else j <= j + 1'b1;
          if (j == E - 1) mu <= 48'(rsr(acc + 64'(tr[5'(j)]), int'(lgE)));
        end
        S_F_SS: begin
          logic signed [63:0] dd;
          dd = 64'(tr[5'(j)]) - 64'(mu);
          ss <= ss + 64'(dd * dd);
          if (j == E - 1) st <= S_F_VAR;
          else j <= j + 1'b1;
        end
        S_F_VAR: begin
          dv_n <= ss + 64'((E - 1) >> 1); dv_d <= 48'(E - 1); dv_start <= 1'b1; st <= S_F_VARW;
        end
        S_F_VARW: if (dv_done) begin sq_v <= 96'(dv_q); sq_start <= 1'b1; st <= S_F_SDW; end
        S_F_SDW: if (sq_done) begin
          sd <= (sq_root == 0) ? 48'd1 : sq_root;
          j <= '0; S <= '0;
          st <= S_F_Z;
        end
        S_F_Z: begin                                                          // z_j = -floor(((-d) << (12-tau) + sd/2) / sd)
          dv_n <= 64'((64'(tr[0]) - 64'(tr[5'(j)])) <<< (12 - int'(tau_shift))) + 64'(sd >> 1);
          dv_d <= sd; dv_start <= 1'b1; st <= S_F_ZW;
        end
        S_F_ZW: if (dv_done) begin
          w[5'(j)] <= ew_; S <= S + 24'(ew_);
          if (j == E - 1) st <= S_F_RC;
          else begin j <= j + 1'b1; st <= S_F_Z; end
        end
        S_F_RC: begin
          dv_n <= (64'd1 << 40) + 64'(S >> 1); dv_d <= 48'(S); dv_start <= 1'b1; st <= S_F_RCW;
        end
        S_F_RCW: if (dv_done) begin recip <= dv_q[47:0]; j <= '0; st <= S_F_WN; end
        S_F_WN: begin
          wn[5'(j)] <= 20'(rsr(64'(w[5'(j)]) * 64'(recip), 24));
          if (j == E - 1) begin
            j <= '0; passb <= 1'b0;
            for (int i = 0; i < NA; i++) begin am[i] <= '0; av[i] <= '0; end
            st <= S_F_GEN;
          end else j <= j + 1'b1;
        end
        S_F_GEN: begin gen_si <= ti[5'(j)]; gen_na <= 6'(NA); gen_start <= 1'b1; st <= S_F_GENW; end
        S_F_GENW: begin
          if (gen_v) begin
            if (!passb) am[gen_j] <= am[gen_j] + 56'(64'(wn[5'(j)]) * 64'(gen_act));
            else begin
              logic signed [63:0] dd;
              dd = 64'(gen_act) - 64'(mean_n[gen_j / 6][gen_j % 6]);
              av[gen_j] <= av[gen_j] + 56'(64'(wn[5'(j)]) * dd * dd);
            end
            if (gen_j == 6'(NA - 1)) begin
              if (j == E - 1) begin
                j <= '0;
                st <= passb ? S_F_SQ : S_F_MEAN;
              end else begin j <= j + 1'b1; st <= S_F_GEN; end
            end
          end
        end
        S_F_MEAN: begin
          for (int i = 0; i < NA; i++) mean_n[i / 6][i % 6] <= 16'(rsr(64'(am[i]), 16));
          passb <= 1'b1;
          st <= S_F_GEN;
        end
        S_F_SQ: begin sq_v <= 96'(rsr(64'(av[j]), 16)); sq_start <= 1'b1; st <= S_F_SQW; end
        S_F_SQW: if (sq_done) begin
          std_n[j / 6][j % 6] <= (sq_root < 48'(std_min)) ? signed'(std_min) : 16'(sq_root);
          if (j == 6'(NA - 1)) st <= S_FIN;
          else begin j <= j + 1'b1; st <= S_F_SQ; end
        end

        // ---- PICK (training): t = (u * S) >> 32, k = #{cumsum(w) <= t}, action = elite k at step 0
        S_P_DRAWW: if (h_out_v) begin
          tpick <= 32'((64'(h_q) * 64'(S)) >> 32);
          acc <= '0; k <= '0; j <= '0;
          st <= S_P_K;
        end
        S_P_K: begin
          logic [63:0] c;
          c = 64'(acc) + 64'(w[5'(j)]);
          acc <= c;
          if (c <= 64'(tpick)) k <= k + 1'b1;
          if (j == E - 1) st <= S_P_GEN;
          else j <= j + 1'b1;
        end
        S_P_GEN: begin gen_si <= ti[5'(k)]; gen_na <= 6'(A); gen_start <= 1'b1; st <= S_P_GENW; end
        S_P_GENW: if (gen_v) begin
          wb[4'(gen_j)] <= gen_act;
          if (gen_j == 6'(A - 1)) begin
            for (int l = A; l < 16; l++) wb[l] <= '0;
            st <= S_P_WR;
          end
        end
        S_P_WR: begin
          mean_p <= mean_n;
          ctr1 <= ctr1 + 32'(nsamp) * 32'd192;
          if (train) ctr2 <= ctr2 + 1'b1;
          st <= S_FIN;
        end
        S_FIN: begin done <= 1'b1; st <= S_IDLE; end
        default: st <= S_IDLE;
      endcase
      if (rw_we) begin
        if (rw_idx == 6'(SR_CTR1)) ctr1 <= rw_data;
        if (rw_idx == 6'(SR_CTR2)) ctr2 <= rw_data;
        if (rw_idx == 6'(SR_NUPD)) n_upd <= rw_data;
      end
    end
  end
  assign ctr1_o = ctr1;
  assign ctr2_o = ctr2;
  assign nupd_o = n_upd;
endmodule
