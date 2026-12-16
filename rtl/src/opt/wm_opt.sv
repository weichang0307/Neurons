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
  import wm_pkg::*;
#(
  parameter int WDEPTH = 16384,
  parameter int GDEPTH = 16384,
  localparam int WA = $clog2(WDEPTH),
  localparam int GA = $clog2(GDEPTH)
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  input  opt_desc_t   desc,
  output logic        busy,
  output logic        done,
  input  logic [15:0] keys [6],          // stream-4 round keys
  input  opt_cfg_t    cfg,
  // weight memory (row access) and gradient buffer, through the matrix engine while it is idle
  output logic        w_re,
  output logic [WA-1:0] w_raddr,
  output logic [3:0]  w_rot,
  input  logic signed [15:0] w_rdata [16],
  output logic        w_we,
  output logic [WA-1:0] w_waddr,
  output logic [3:0]  w_wrot,
  output logic signed [15:0] w_wdata [16],
  output logic        g_re,
  output logic [GA-1:0] g_raddr,
  input  logic signed [15:0] g_rm [16],
  input  logic signed [EW-1:0] g_re_,
  output logic        g_we,
  output logic [GA-1:0] g_waddr,
  output logic signed [15:0] g_wm [16],
  output logic signed [EW-1:0] g_we_,
  // per-tensor weight exponents (the matrix engine reads them through the descriptor tensor index)
  output logic signed [EW-1:0] texp [64],
  // host access while idle: tensor exponents (LOAD / READ of a tensor), system registers (stream-4 counter,
  // beta powers)
  input  logic        tx_we,
  input  logic [5:0]  tx_idx,
  input  logic signed [EW-1:0] tx_data,
  input  logic        rw_we,
  input  logic [5:0]  rw_idx,
  input  logic [31:0] rw_data,
  output logic [31:0] ctr4_o,
  output logic [32:0] pw_o [4],          // b1 wm, b2 wm, b1 v, b2 v
  // host access to the AdamW state while idle (DMA kinds AHD / ADM): per-tensor header and block bytes
  input  logic        ah_we,
  input  logic        ah_sel,              // 0: {fresh, m exponent[15:0]}, 1: T
  input  logic [5:0]  ah_ti,
  input  logic [31:0] ah_wdata,
  output logic [31:0] ah_rdata [2],        // header of tensor ah_ti: {.., fresh, m exponent}, T
  input  logic        am_we,
  input  logic        am_half,             // 0: m bytes, 1: codes
  input  logic [GA-1:0] am_addr,
  input  logic [127:0] am_wdata,
  input  logic        am_re,               // one cycle read latency
  output logic [255:0] am_rq
);
  localparam int B1_16 = 58982, B2_24 = 16760439;   // golden GoldenTrainer.B1_16, B2_24 (asserted by the generator)
  localparam logic [31:0] B1_32 = 32'd3865470566, B2_32 = 32'd4290672329;
  localparam int TAU = 328;
  localparam logic signed [EW-1:0] E_ZERO = -EW'(1 << 20);
  typedef logic signed [31:0] e32;

  typedef enum logic [4:0] {
    S_IDLE, S_C_RD, S_C_EX, S_C_FIN, S_C_SQ, S_A_P, S_A_SQ, S_F_INIT, S_F_DIV, S_F_WAIT,
    S_W_RD, S_W_RD2, S_W_EX, S_FIN, S_CLR
  } st_e;

  // ---------------------------------------------------------------- state
  logic signed [EW-1:0] mexp [64];        // adam m exponent
  e32           tT [64];                  // log8 top T
  logic         fresh [64];               // no v yet (first update)
  logic [255:0] amem [GDEPTH];            // per block: m bytes [127:0], codes [255:128]
  logic [31:0]  ctr4;
  logic [32:0]  p1 [2], p2 [2];           // beta^t, Q32
  logic signed [15:0] cm [2], am_ [2];
  logic signed [EW-1:0] ce [2], ae [2];

  st_e st;
  opt_desc_t d;
  logic [1:0]  pass;                      // sweep 0..3 (ADAM), 0..1 (VTGT)
  logic [15:0] ck;                        // CLR block counter
  logic [9:0]  r;
  logic [5:0]  j;
  logic [5:0]  nb;
  logic [31:0] base;
  logic [GA-1:0] ga;
  assign busy = (st != S_IDLE);
  assign nb   = 6'((d.cols + 10'd15) >> 4);

  // ---------------------------------------------------------------- arithmetic helpers (golden semantics)
  function automatic logic [6:0] bl(input logic signed [63:0] x);
    return bitlen64(x);
  endfunction
  function automatic logic signed [63:0] sh(input logic signed [63:0] x, input e32 k);   // golden shift
    return shift64(x, (k > 63) ? EW'(63) : ((k < -63) ? -EW'(63) : EW'(k)));
  endfunction
  // golden srshift: floor((x + r) / 2^k), r = u32 top-aligned to the k dropped bits; k >= 62 -> 0
  function automatic logic signed [63:0] srsh(input logic signed [63:0] x, input e32 k, input logic [31:0] u);
    logic signed [63:0] rr;
    if (k <= 0) return x;
    if (k >= 62) return '0;
    rr = (k <= 32) ? 64'(u >> (32 - k)) : (64'(u) << (k - 32));
    return (x + rr) >>> k;
  endfunction
  // _align_el: e_r = max(min(ea, eb), top - 60)
  function automatic void align(input logic signed [63:0] a, input e32 ea, input logic signed [63:0] b, input e32 eb,
                                output logic signed [63:0] A, output logic signed [63:0] B, output e32 er);
    e32 top, ta, tb;
    ta = ea + e32'(bl(a)); tb = eb + e32'(bl(b));
    top = (ta > tb) ? ta : tb;
    er = (ea < eb) ? ea : eb;
    if (top - 60 > er) er = top - 60;
    A = sh(a, ea - er); B = sh(b, eb - er);
  endfunction
  function automatic logic signed [63:0] clampv(input logic signed [63:0] x, input int bits);
    logic signed [63:0] lim;
    lim = (64'sd1 <<< (bits - 1)) - 1;
    return (x > lim) ? lim : ((x < -lim) ? -lim : x);
  endfunction

  // ---------------------------------------------------------------- RNG (stream 4): g, m/W, v draw indices
  logic        rng_en;
  logic [31:0] ix_g, ix_m, ix_v;
  logic [31:0] ug [16], um [16], uv [16];
  wm_rng16 u_rg (.clk(clk), .en(rng_en), .keys(keys), .idx(ix_g), .u(ug));
  wm_rng16 u_rm (.clk(clk), .en(rng_en), .keys(keys), .idx(ix_m), .u(um));
  wm_rng16 u_rv (.clk(clk), .en(rng_en), .keys(keys), .idx(ix_v), .u(uv));

  // ---------------------------------------------------------------- operands of the current block
  logic signed [15:0] Wq [16], Sq [16];   // W (or V-target dst) and V-target src
  logic [255:0] aq;
  logic signed [15:0] gq_m [16];
  logic signed [EW-1:0] gq_e;
  logic         vld [16];
  always_comb for (int l = 0; l < 16; l++) vld[l] = (10'(j) * 10'd16 + 10'(l)) < d.cols;

  // per-tensor scalars
  e32 Em, Tn, Ew_, mtop, mxer, Tmax, wtop, wxer;
  logic anym, anyv, anyw;
  wire  grp = d.grp;

  // ---------------------------------------------------------------- ADAM block datapath
  logic signed [63:0] gc [16];            // clipped gradient (16 bits)
  e32   eg;
  logic signed [63:0] msum [16], mnew [16], vm [16], wacc [16], wnew [16];
  e32   erm [16], erw [16], ve [16], lsn [16];
  logic [7:0] cnew [16];
  logic nzv [16];
  always_comb begin
    logic signed [63:0] p [16];
    logic [6:0] mb;
    int s;
    // g = requant(g * c, 16, stochastic) per block (all 16 lanes take part)
    mb = '0;
    for (int l = 0; l < 16; l++) begin
      p[l] = 64'(gq_m[l]) * 64'(cm[grp]);
      if (bl(p[l]) > mb) mb = bl(p[l]);
    end
    s = (int'(mb) > 15) ? int'(mb) - 15 : 0;
    for (int l = 0; l < 16; l++) gc[l] = clampv(srsh(p[l], s, ug[l]), 16);
    eg = e32'(gq_e) + e32'(ce[grp]) + s;
    for (int l = 0; l < 16; l++) begin
      logic signed [63:0] A, B, t2, mo, Ws, d1;  // A/B: aligned operands
      logic signed [7:0]  mold, mn8;
      logic [7:0]  cold;
      e32 e2, lso, er1, e1, k;
      logic [6:0] kk;
      logic [5:0] f6;
      e32 lv;
      logic [7:0] cu;
      e32 ls;
      logic signed [63:0] v1;
      A = '0; B = '0; t2 = '0; mo = '0; Ws = '0; d1 = '0; e2 = '0; lso = '0; er1 = '0; e1 = '0; k = '0;
      kk = '0; f6 = '0; lv = '0; cu = '0; ls = '0; v1 = '0;
      msum[l] = '0; mnew[l] = '0; vm[l] = '0; wacc[l] = '0; wnew[l] = '0; erm[l] = '0; erw[l] = '0; ve[l] = '0;
      lsn[l] = '0; cnew[l] = '0; nzv[l] = 1'b0;
      mold = $signed(aq[8*l +: 8]);
      cold = aq[128 + 8*l +: 8];
      // m = b1 m + (1 - b1) g, exact
      align(64'(mold) * B1_16, e32'(mexp[d.ti]) - 16, gc[l] * (65536 - B1_16), eg - 16, A, B, erm[l]);
      msum[l] = A + B;
      k = Em - erm[l];
      mnew[l] = clampv((k >= 0) ? srsh(msum[l], k, um[l]) : (msum[l] <<< ((-k > 62) ? 62 : -k)), 8);
      // v = b2 v + (1 - b2) g^2; sqrt(v) as log8
      t2 = gc[l] * gc[l] * (64'sd16777216 - B2_24);
      e2 = 2 * eg - 24;
      if (fresh[d.ti]) begin vm[l] = t2; ve[l] = e2; end
      else begin
        lso = tT[d.ti] - e32'(cold);
        align(64'(p8_t(lso[2:0])) * B2_24, (lso >>> 3) - 15 - 24, t2, e2, A, B, ve[l]);
        vm[l] = A + B;
      end
      nzv[l] = vld[l] && (vm[l] > 0);
      begin
        v1 = (vm[l] > 0) ? vm[l] : 64'sd1;
        kk = bl(v1) - 7'd1;
        f6 = (kk >= 7'd6) ? 6'(v1 >>> (kk - 7'd6)) : 6'(v1 <<< (7'd6 - kk));
        lv = (ve[l] + e32'(kk)) * 256 + e32'(lg64_t(f6));
        lsn[l] = (lv + e32'(uv[l] >> 27)) >>> 5;
      end
      cnew[l] = !nzv[l] ? 8'd255 : ((Tn - lsn[l] < 0) ? 8'd0 : ((Tn - lsn[l] > 255) ? 8'd255 : 8'(Tn - lsn[l])));
      // w = w - alpha * m / s (- lr wd w), exact; uses the new m (memory) and code (pass 3: cnew, pass 4: memory)
      mn8 = $signed(aq[8*l +: 8]);
      begin
        cu = (pass == 2'd2) ? cnew[l] : cold;
        ls = Tn - e32'(cu);
        d1 = 64'(mn8) * 64'(n16_t(ls[3:0])) * 64'(am_[grp]);
        e1 = e32'(mexp[d.ti]) - (ls >>> 4) - 15 + e32'(ae[grp]);
      end
      Ws = 64'(Wq[l]);
      align(Ws, e32'(texp[d.ti]), d1, e1, A, B, er1);
      wacc[l] = A - B;
      erw[l] = er1;
      if (!grp) begin
        align(wacc[l], er1, Ws * 64'(cfg.lw_m), e32'(texp[d.ti]) + e32'(cfg.lw_e), A, B, erw[l]);
        wacc[l] = A - B;
      end
      k = Ew_ - erw[l];
      wnew[l] = clampv((k >= 0) ? srsh(wacc[l], k, um[l]) : (wacc[l] <<< ((-k > 62) ? 62 : -k)), 16);
    end
  end

  // ---------------------------------------------------------------- V target datapath
  logic signed [63:0] vsum [16], vnew [16];
  e32 er2 [16];
  always_comb begin
    for (int l = 0; l < 16; l++) begin
      logic signed [63:0] A, B, df;
      e32 er, k;
      align(64'(Sq[l]), e32'(texp[d.ti2]), 64'(Wq[l]), e32'(texp[d.ti]), A, B, er);
      df = (A - B) * TAU;
      align(64'(Wq[l]), e32'(texp[d.ti]), df, er - 16, A, B, er2[l]);
      vsum[l] = A + B;
      k = Ew_ - er2[l];
      vnew[l] = clampv((k >= 0) ? srsh(vsum[l], k, um[l]) : (vsum[l] <<< ((-k > 62) ? 62 : -k)), 16);
    end
  end

  // ---------------------------------------------------------------- scalar unit: wide divider, isqrt
  logic         dv_start, dv_done, dv_busy;
  logic [95:0]  dv_n, dv_q;
  logic [63:0]  dv_d, dv_r;
  wm_div #(.WN(96), .WD(64)) u_div (.clk(clk), .rst_n(rst_n), .start(dv_start), .n(dv_n), .d(dv_d), .busy(dv_busy),
                                    .done(dv_done), .q(dv_q), .r(dv_r));
  logic         sq_start, sq_done, sq_busy;
  logic [95:0]  sq_v;
  logic [47:0]  sq_root;
  wm_isqrt #(.W(96)) u_sq (.clk(clk), .rst_n(rst_n), .start(sq_start), .v(sq_v), .busy(sq_busy), .done(sq_done),
                           .root(sq_root));
  // frac16 job: x = fN / fD * 2^fsh
  logic [95:0]  fN, fdrop;
  logic [63:0]  fD;
  e32           fsh, fe;
  logic signed [15:0] fm;
  function automatic int bl96(input logic [95:0] x);
    int b;
    b = 0;
    for (int i = 0; i < 96; i++) if (x[i]) b = i + 1;
    return b;
  endfunction
  // clip accumulators
  e32          cmx;
  logic        cany;
  logic [63:0] tot;
  logic [32:0] np1, np2;
  always_comb begin
    np1 = 33'((72'(p1[grp]) * 72'(B1_32) + (72'd1 << 31)) >> 32);
    np2 = 33'((72'(p2[grp]) * 72'(B2_32) + (72'd1 << 31)) >> 32);
  end

  // ---------------------------------------------------------------- memory ports
  logic [WA-1:0] wadr, sadr;
  logic [3:0]    wrot_;
  always_comb begin
    wadr  = d.bias ? WA'(d.w_base) + WA'(j) : WA'(d.w_base) + WA'(10'(j) * d.rows) + WA'(r);
    sadr  = d.bias ? WA'(d.w2_base) + WA'(j) : WA'(d.w2_base) + WA'(10'(j) * d.rows) + WA'(r);
    wrot_ = d.bias ? j[3:0] : r[3:0];
    ga    = (d.op == OPT_CLIP) ? GA'(d.g_base) + GA'(32'(r) * 64 + 32'(j))     // CLIP: linear block index (r:j)
                                : GA'(d.g_base) + GA'(32'(r) * 32'(nb) + 32'(j));
    w_re = 1'b0; w_raddr = wadr; w_rot = wrot_;
    if (st == S_W_RD) begin
      w_re = (d.op == OPT_ADAM) || (d.op == OPT_VTGT);
      w_raddr = (d.op == OPT_VTGT) ? sadr : wadr;
    end
    if (st == S_W_RD2) w_re = 1'b1;
    g_re = (st == S_W_RD && d.op == OPT_ADAM) || (st == S_C_RD);
    g_raddr = ga;
    rng_en = (st == S_W_RD);
    ix_g = base + 32'(r) * 32'(nb) * 16 + 32'(j) * 16;
    ix_m = base + ((d.op == OPT_ADAM) ? 32'(d.rows) * 32'(nb) * 16 : 32'd0) + 32'(r) * 32'(d.cols) + 32'(j) * 16
           + ((d.op == OPT_ADAM && pass == 2'd3) ? 32'(2) * 32'(d.rows) * 32'(d.cols) : 32'd0);
    ix_v = base + 32'(d.rows) * 32'(nb) * 16 + 32'(d.rows) * 32'(d.cols) + 32'(r) * 32'(d.cols) + 32'(j) * 16;
    w_we = 1'b0; w_waddr = wadr; w_wrot = wrot_;
    g_we = 1'b0; g_waddr = ga;
    g_we_ = E_ZERO;
    for (int l = 0; l < 16; l++) begin
      g_wm[l] = '0;
      w_wdata[l] = !vld[l] ? 16'sd0 : ((d.op == OPT_VTGT) ? 16'(vnew[l]) : 16'(wnew[l]));
    end
    if (st == S_W_EX) begin
      w_we = (d.op == OPT_ADAM && pass == 2'd3) || (d.op == OPT_VTGT && pass == 2'd1);
      g_we = (d.op == OPT_ADAM && pass == 2'd3);
    end
    if (st == S_CLR) begin g_we = 1'b1; g_waddr = GA'(d.g_base) + GA'(ck); end
  end

  // ---------------------------------------------------------------- control
  logic last_blk;
  assign last_blk = (j == nb - 1) && (r == d.rows - 1);
  logic [1:0] fret;                        // frac16 caller: 0 clip, 1 alpha

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0; dv_start <= 1'b0; sq_start <= 1'b0;
    end else begin
      done <= 1'b0; dv_start <= 1'b0; sq_start <= 1'b0;
      unique case (st)
        S_IDLE: if (start) begin
          d <= desc; r <= '0; j <= '0; pass <= '0; base <= ctr4;
          cmx <= -e32'(1 << 30); cany <= 1'b0; tot <= '0;
          mtop <= -e32'(1 << 30); mxer <= -e32'(1 << 30); anym <= 1'b0;
          Tmax <= -e32'(1 << 30); anyv <= 1'b0; wtop <= -e32'(1 << 30); wxer <= -e32'(1 << 30); anyw <= 1'b0;
          unique case (desc.op)
            OPT_CLIP:  st <= S_C_RD;
            OPT_ALPHA: st <= S_A_P;
            OPT_CLR:   begin st <= S_CLR; ck <= '0; end
            default:   st <= S_W_RD;
          endcase
        end

        // ---- CLIP: pass 0 max(2e + bitlen S), pass 1 sum of S at E_c = max - 47
        S_C_RD: st <= S_C_EX;
        S_C_EX: begin
          logic [63:0] S;
          e32 ex;
          S = '0;
          for (int l = 0; l < 16; l++) S = S + 64'(32'(g_rm[l]) * 32'(g_rm[l]));
          ex = 2 * e32'(g_re_);
          if (pass == 2'd0) begin
            if (S != 0) begin
              cany <= 1'b1;
              if (ex + e32'(bl(64'(S))) > cmx) cmx <= ex + e32'(bl(64'(S)));
            end
          end else tot <= tot + 64'(sh(64'(S), ex - (cmx - 47)));
          if ({r, j} == 16'(d.g_cnt - 1)) begin
            r <= '0; j <= '0;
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
          end else begin
            e32 ec;
            logic [63:0] t;
            ec = cmx - 47; t = tot;
            if (ec[0]) begin t = t << 1; ec = ec - 1; end
            cmx <= ec;                                                    // even E_c
            sq_v <= {t, 32'd0}; sq_start <= 1'b1; st <= S_C_SQ;
          end
        end
        S_C_SQ: if (sq_done) begin
          e32 s16;
          logic [127:0] lhs, rhs;
          s16 = 16 - (cmx >>> 1);
          // c = min(1, C / (root 2^(E_c/2 - 16))) = min(1, C 2^s16 / root)
          lhs = (s16 >= 0) ? ((s16 > 100) ? {128{1'b1}} : 128'(grp ? cfg.clip_v : cfg.clip_wm) << s16)
                           : 128'(grp ? cfg.clip_v : cfg.clip_wm);
          rhs = (s16 >= 0) ? 128'(sq_root) : ((-s16 > 70) ? {128{1'b1}} : 128'(sq_root) << (-s16));
          if (lhs >= rhs) begin fN <= 96'd1; fD <= 64'd1; fsh <= 0; end
          else begin fN <= 96'(grp ? cfg.clip_v : cfg.clip_wm); fD <= 64'(sq_root); fsh <= s16; end
          fret <= 2'd0; st <= S_F_INIT;
        end

        // ---- ALPHA
        S_A_P: begin
          p1[grp] <= np1; p2[grp] <= np2;
          sq_v <= 96'((64'h1_0000_0000 - 64'(np2)) << 32); sq_start <= 1'b1;
          st <= S_A_SQ;
        end
        S_A_SQ: if (sq_done) begin
          fN <= 96'(cfg.lr_m) * 96'(sq_root); fD <= 64'h1_0000_0000 - 64'(p1[grp]); fsh <= e32'(cfg.lr_e);
          fret <= 2'd1; st <= S_F_INIT;
        end

        // ---- frac16: e from bit lengths (x / 2^e >= 2^16), then e += 1 until x / 2^e <= 32767
        S_F_INIT: begin fe <= e32'(bl96(fN)) - e32'(bl96(96'(fD))) + fsh - 17; st <= S_F_DIV; end
        S_F_DIV: begin
          e32 k;
          k = fsh - fe + 1;
          if (k >= 0) begin dv_n <= fN << k; fdrop <= '0; end
          else begin dv_n <= fN >> (-k); fdrop <= fN & ((96'd1 << (-k)) - 1); end
          dv_d <= fD; dv_start <= 1'b1; st <= S_F_WAIT;
        end
        S_F_WAIT: if (dv_done) begin
          if (dv_q < 96'd65534 || (dv_q == 96'd65534 && dv_r == 0 && fdrop == 0)) begin
            fm <= 16'((dv_q + 1) >> 1);
            if (fret == 2'd0) begin cm[grp] <= 16'((dv_q + 1) >> 1); ce[grp] <= EW'(fe); end
            else              begin am_[grp] <= 16'((dv_q + 1) >> 1); ae[grp] <= EW'(fe); end
            st <= S_FIN;
          end else begin fe <= fe + 1; st <= S_F_DIV; end
        end

        // ---- ADAM / VTGT sweeps
        S_W_RD: st <= (d.op == OPT_VTGT) ? S_W_RD2 : S_W_EX;
        S_W_RD2: begin Sq <= w_rdata; st <= S_W_EX; end
        S_W_EX: begin
          if (d.op == OPT_ADAM) begin
            unique case (pass)
              2'd0: begin mtop <= mtop_n; mxer <= mxer_n; anym <= anym_n; end
              2'd1: begin Tmax <= Tmax_n; anyv <= anyv_n; end
              2'd2: begin wtop <= wtop_n; wxer <= wxer_n; anyw <= anyw_n; end
              default: ;
            endcase
            if (pass == 2'd1) begin
              logic [127:0] mw;
              for (int l = 0; l < 16; l++) mw[8*l +: 8] = 8'(mnew[l]);
              amem[ga][127:0] <= mw;
            end
            if (pass == 2'd2) begin
              logic [127:0] cw;
              for (int l = 0; l < 16; l++) cw[8*l +: 8] = cnew[l];
              amem[ga][255:128] <= cw;
            end
          end else if (pass == 2'd0) begin
            wtop <= wtop_n; wxer <= wxer_n; anyw <= anyw_n;
          end
          // next block / sweep
          if (last_blk) begin
            r <= '0; j <= '0;
            st <= S_W_RD;
            if (d.op == OPT_ADAM) begin
              unique case (pass)
                2'd0: ;
                2'd1: mexp[d.ti] <= EW'(Em);
                2'd2: begin tT[d.ti] <= Tn; fresh[d.ti] <= 1'b0; end
                default: begin
                  texp[d.ti] <= EW'(Ew_);
                  ctr4 <= base + 32'(d.rows) * 32'(nb) * 16 + 32'd3 * 32'(d.rows) * 32'(d.cols);
                  st <= S_FIN;
                end
              endcase
              pass <= pass + 1'b1;
            end else begin
              if (pass == 2'd1) begin
                texp[d.ti] <= EW'(Ew_);
                ctr4 <= base + 32'(d.rows) * 32'(d.cols);
                st <= S_FIN;
              end
              pass <= pass + 1'b1;
            end
          end else begin
            if (j == nb - 1) begin j <= '0; r <= r + 1'b1; end
            else j <= j + 1'b1;
            st <= S_W_RD;
          end
        end
        // ---- CLR: one gradient block per cycle (buffer emptied by g_we, AdamW bytes zeroed)
        S_CLR: begin
          amem[GA'(d.g_base) + GA'(ck)] <= '0;
          ck <= ck + 1'b1;
          if (ck == 16'(d.g_cnt) - 1'b1 || d.g_cnt == 0) begin
            for (int t = 0; t < 64; t++) begin mexp[t] <= '0; tT[t] <= '0; fresh[t] <= 1'b1; end
            st <= S_FIN;
          end
        end
        S_FIN: begin done <= 1'b1; st <= S_IDLE; end
        default: st <= S_IDLE;
      endcase
      if (ah_we) begin
        if (ah_sel) tT[ah_ti] <= e32'(ah_wdata);
        else begin mexp[ah_ti] <= EW'(signed'(ah_wdata[15:0])); fresh[ah_ti] <= ah_wdata[16]; end
      end
      if (am_we) begin
        if (am_half) amem[am_addr][255:128] <= am_wdata;
        else         amem[am_addr][127:0]   <= am_wdata;
      end
      if (tx_we) texp[tx_idx] <= tx_data;
      if (rw_we) begin
        if (rw_idx == 6'(SR_CTR4)) ctr4 <= rw_data;
        for (int q = 0; q < 4; q++) begin
          logic [32:0] cur;
          cur = (q[0] == 0) ? p1[q >> 1] : p2[q >> 1];
          if (rw_idx == 6'(SR_P + 2 * q))     cur[31:0] = rw_data;
          if (rw_idx == 6'(SR_P + 2 * q + 1)) cur[32]   = rw_data[0];
          if (rw_idx == 6'(SR_P + 2 * q) || rw_idx == 6'(SR_P + 2 * q + 1)) begin
            if (q[0] == 0) p1[q >> 1] <= cur; else p2[q >> 1] <= cur;
          end
        end
      end
    end
  end
  assign ctr4_o = ctr4;
  assign ah_rdata[0] = {15'd0, fresh[ah_ti], 16'(mexp[ah_ti])};
  assign ah_rdata[1] = 32'(tT[ah_ti]);
  always_ff @(posedge clk) if (am_re) am_rq <= amem[am_addr];
  assign pw_o[0] = p1[0];
  assign pw_o[1] = p2[0];
  assign pw_o[2] = p1[1];
  assign pw_o[3] = p2[1];

  // pass-dependent tensor scalars
  always_ff @(posedge clk) begin
    if (st == S_IDLE && start) begin Em <= '0; Tn <= '0; Ew_ <= '0; end
    if (st == S_W_EX && last_blk) begin
      if (d.op == OPT_ADAM && pass == 2'd0)
        Em <= anym_n ? mtop_n - 7 : mxer_n;
      if (d.op == OPT_ADAM && pass == 2'd1) Tn <= anyv_n ? Tmax_n : 0;
      if ((d.op == OPT_ADAM && pass == 2'd2) || (d.op == OPT_VTGT && pass == 2'd0))
        Ew_ <= anyw_n ? wtop_n - 15 : wxer_n;
    end
  end
  // tracker values including the last block (combinational look-ahead)
  e32 mtop_n, mxer_n, Tmax_n, wtop_n, wxer_n;
  logic anym_n, anyv_n, anyw_n;
  always_comb begin
    anym_n = anym;
    mtop_n = mtop; mxer_n = mxer; Tmax_n = Tmax; wtop_n = wtop; wxer_n = wxer; anyv_n = anyv; anyw_n = anyw;
    for (int l = 0; l < 16; l++) if (vld[l]) begin
      if (d.op == OPT_ADAM) begin
        if (erm[l] > mxer_n) mxer_n = erm[l];
        if (msum[l] != 0) begin anym_n = 1'b1; if (erm[l] + e32'(bl(msum[l])) > mtop_n) mtop_n = erm[l] + e32'(bl(msum[l])); end
        if (nzv[l]) begin anyv_n = 1'b1; if (lsn[l] > Tmax_n) Tmax_n = lsn[l]; end
        if (erw[l] > wxer_n) wxer_n = erw[l];
        if (wacc[l] != 0) begin anyw_n = 1'b1; if (erw[l] + e32'(bl(wacc[l])) > wtop_n) wtop_n = erw[l] + e32'(bl(wacc[l])); end
      end else begin
        if (er2[l] > wxer_n) wxer_n = er2[l];
        if (vsum[l] != 0) begin anyw_n = 1'b1; if (er2[l] + e32'(bl(vsum[l])) > wtop_n) wtop_n = er2[l] + e32'(bl(vsum[l])); end
      end
    end
  end

  // operand landing (one cycle after the reads)
  always_ff @(posedge clk) if (st == S_W_RD) aq <= amem[ga];
  always_comb begin
    Wq = w_rdata;
    gq_m = g_rm;
    gq_e = g_re_;
  end
endmodule
