// Compute core: shared lane memory and exponent memory, matrix engine, elementwise unit, planner unit,
// optimizer unit, DMA unit. With use_texp, matrix descriptors name tensors (w_e, b_e = tensor table index) and the engine
// gets the current exponents from the optimizer's table.
// One unit runs at a time (the sequencer issues an operation and waits for done); the busy unit owns the
// lane-memory and exponent ports.
module wm_core
  import wm_pkg::*;
#(
  parameter int WDEPTH = 16384,
  parameter int LDEPTH = 1024,
  parameter int GDEPTH = 16384,
  parameter int SCR_T  = 32,
  parameter int SDEPTH = 4608,
  localparam int LA = $clog2(LDEPTH),
  localparam int SA = $clog2(SDEPTH)
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        mx_start,
  input  mx_desc_t    mx_desc,
  input  logic        ew_start,
  input  ew_desc_t    ew_desc,
  input  logic [15:0] keys [6],      // stream-3 round keys
  input  logic        pl_start,
  input  logic [3:0]  pl_op,
  input  logic [LA-1:0] pl_addr,
  input  logic [LA-1:0] pl_addr2,
  input  logic        pl_train,
  input  logic [7:0]  pl_nsamp,
  input  wm_pkg::plan_cfg_t pl_cfg,
  input  logic        use_texp,
  input  logic        op_start,
  input  wm_pkg::opt_desc_t op_desc,
  input  logic [15:0] keys4 [6],     // stream-4 round keys
  input  wm_pkg::opt_cfg_t op_cfg,
  input  wm_pkg::train_cfg_t tr_cfg,
  // DMA (phase 7): FIFOs, stage slots, command arguments
  input  logic        dma_start,
  input  dma_desc_t   dma_desc,
  input  logic [7:0]  arg0,
  input  logic [15:0] arg1,
  input  logic        abort,
  input  logic        fi_valid,
  input  logic [31:0] fi_data,
  output logic        fi_pop,
  input  logic        fo_ready,
  output logic        fo_push,
  output logic [31:0] fo_data,
  output logic        st_re,
  output logic        st_slot,
  output logic [SA-1:0] st_raddr,
  input  logic [31:0] st_rdata,
  // system register bus: writes (from the DMA or the SYS engine, merged outside), DMA reads
  output logic        drw_we,
  output logic [5:0]  drw_idx,
  output logic [31:0] drw_data,
  output logic [5:0]  rr_idx,
  input  logic [31:0] rr_data,
  input  logic        rw_we,
  input  logic [5:0]  rw_idx,
  input  logic [31:0] rw_data,
  output logic [31:0] ctr1_o, ctr2_o, nupd_o, ctr4_o,
  output logic [32:0] pw_o [4],
  output logic        busy,
  output logic        done,
  // lane-memory writes from the sequencer (SETM), only while every unit is idle
  input  logic        sm_we,
  input  logic [2:0]  sm_lane,
  input  logic [LA-1:0] sm_addr,
  input  logic signed [15:0] sm_wdata [16],
  // exponent writes from the sequencer (SETEXP), only while both units are idle
  input  logic        sx_we,
  input  logic [2:0]  sx_lane,
  input  logic [$clog2(LDEPTH)-1:0] sx_addr,
  input  logic signed [EW-1:0] sx_wdata,
  output logic        mx_sat             // matrix engine accumulator saturation (pulse)
);

  // shared lane memory; exponent memory: one exponent per lane at every vector start address
  logic               l_re, l_we;
  logic [LA-1:0]      l_raddr, l_waddr;
  logic [2:0]         l_wlane;
  logic signed [15:0] l_rdata [8][16];
  logic signed [15:0] l_wdata [16];
  wm_lmem #(.DEPTH(LDEPTH)) u_lmem (.clk(clk), .re(l_re), .raddr(l_raddr), .rdata(l_rdata), .we(l_we),
                                    .wlane(l_wlane), .waddr(l_waddr), .wdata(l_wdata));
  logic signed [EW-1:0] expf [8][LDEPTH];

  // matrix engine
  logic mx_busy, mx_done, mx_re, mx_we, mx_xwe;
  logic [LA-1:0] mx_raddr, mx_waddr;
  logic [2:0] mx_wlane, mx_xlane;
  logic signed [15:0] mx_wdata [16];
  logic [LA-1:0] mx_xaddr;
  logic signed [EW-1:0] mx_xdata;
  // optimizer and the tensor exponent table
  localparam int WA = $clog2(WDEPTH), GA = $clog2(GDEPTH);
  logic op_busy, op_done, xw_re, xw_we, xg_re, xg_we;
  logic [WA-1:0] xw_raddr, xw_waddr;
  logic [3:0] xw_rot, xw_wrot;
  logic signed [15:0] xw_rdata [16], xw_wdata [16], xg_rm [16], xg_wm [16];
  logic [GA-1:0] xg_raddr, xg_waddr;
  logic signed [EW-1:0] xg_re_, xg_we_;
  logic signed [EW-1:0] texp [64];
  // DMA
  logic dm_busy, dm_done, dm_re, dm_we, dm_xwe, dm_wre, dm_wwe, dm_txwe;
  logic [LA-1:0] dm_raddr, dm_waddr, dm_xaddr;
  logic [2:0] dm_wlane, dm_xlane;
  logic signed [15:0] dm_wdata [16], dm_wwdata [16];
  logic signed [EW-1:0] dm_xdata, dm_txdata;
  logic [WA-1:0] dm_wraddr, dm_wwaddr;
  logic [3:0] dm_wrot, dm_wwrot;
  logic [5:0] dm_txidx;
  // weight row port of the engine: optimizer, or the DMA (both only while the engine is idle)
  logic o_wre, o_wwe;
  logic [WA-1:0] o_wraddr, o_wwaddr;
  logic [3:0] o_wrot, o_wwrot;
  logic signed [15:0] o_wwdata [16];
  always_comb begin
    if (dm_busy) begin
      xw_re = dm_wre; xw_raddr = dm_wraddr; xw_rot = dm_wrot;
      xw_we = dm_wwe; xw_waddr = dm_wwaddr; xw_wrot = dm_wwrot; xw_wdata = dm_wwdata;
    end else begin
      xw_re = o_wre; xw_raddr = o_wraddr; xw_rot = o_wrot;
      xw_we = o_wwe; xw_waddr = o_wwaddr; xw_wrot = o_wwrot; xw_wdata = o_wwdata;
    end
  end
  wm_dma #(.LDEPTH(LDEPTH), .WDEPTH(WDEPTH), .SDEPTH(SDEPTH)) u_dma (
    .clk(clk), .rst_n(rst_n), .start(dma_start), .desc(dma_desc), .arg0(arg0), .arg1(arg1), .abort(abort),
    .busy(dm_busy), .done(dm_done), .fi_valid(fi_valid), .fi_data(fi_data), .fi_pop(fi_pop), .fo_ready(fo_ready),
    .fo_push(fo_push), .fo_data(fo_data), .st_re(st_re), .st_slot(st_slot), .st_raddr(st_raddr), .st_rdata(st_rdata),
    .lm_re(dm_re), .lm_raddr(dm_raddr), .lm_rdata(l_rdata), .lm_we(dm_we), .lm_wlane(dm_wlane), .lm_waddr(dm_waddr),
    .lm_wdata(dm_wdata), .expf(expf), .ex_we(dm_xwe), .ex_lane(dm_xlane), .ex_addr(dm_xaddr), .ex_wdata(dm_xdata),
    .w_re(dm_wre), .w_raddr(dm_wraddr), .w_rot(dm_wrot), .w_rdata(xw_rdata), .w_we(dm_wwe), .w_waddr(dm_wwaddr),
    .w_wrot(dm_wwrot), .w_wdata(dm_wwdata), .texp(texp), .tx_we(dm_txwe), .tx_idx(dm_txidx), .tx_data(dm_txdata),
    .rw_we(drw_we), .rw_idx(drw_idx), .rw_data(drw_data), .rr_idx(rr_idx), .rr_data(rr_data),
    .ah_we(ah_we), .ah_sel(ah_sel), .ah_ti(ah_ti), .ah_wdata(ah_wdata), .ah_rdata(ah_rdata), .am_we(am_we),
    .am_half(am_half), .am_addr(am_addr), .am_wdata(am_wdata), .am_re(am_re), .am_rq(am_rq));
  // AdamW state transfer (DMA kinds AHD / ADM) into the optimizer unit
  logic ah_we, ah_sel, am_we, am_half, am_re;
  logic [5:0] ah_ti;
  logic [31:0] ah_wdata, ah_rdata [2];
  logic [$clog2(WDEPTH)-1:0] am_addr;
  logic [127:0] am_wdata;
  logic [255:0] am_rq;
  wm_opt #(.WDEPTH(WDEPTH), .GDEPTH(GDEPTH)) u_opt (
    .clk(clk), .rst_n(rst_n), .start(op_start), .desc(op_desc), .busy(op_busy), .done(op_done), .keys(keys4),
    .cfg(op_cfg), .w_re(o_wre), .w_raddr(o_wraddr), .w_rot(o_wrot), .w_rdata(xw_rdata), .w_we(o_wwe),
    .w_waddr(o_wwaddr), .w_wrot(o_wwrot), .w_wdata(o_wwdata), .g_re(xg_re), .g_raddr(xg_raddr), .g_rm(xg_rm),
    .g_re_(xg_re_), .g_we(xg_we), .g_waddr(xg_waddr), .g_wm(xg_wm), .g_we_(xg_we_), .texp(texp),
    .tx_we(dm_txwe), .tx_idx(dm_txidx), .tx_data(dm_txdata), .rw_we(rw_we), .rw_idx(rw_idx), .rw_data(rw_data),
    .ctr4_o(ctr4_o), .pw_o(pw_o), .ah_we(ah_we), .ah_sel(ah_sel), .ah_ti(ah_ti), .ah_wdata(ah_wdata),
    .ah_rdata(ah_rdata), .am_we(am_we), .am_half(am_half), .am_addr($clog2(GDEPTH)'(am_addr)), .am_wdata(am_wdata),
    .am_re(am_re), .am_rq(am_rq));
  mx_desc_t mxd;
  always_comb begin
    mxd = mx_desc;
    if (use_texp) begin mxd.w_e = texp[mx_desc.w_e[5:0]]; mxd.b_e = texp[mx_desc.b_e[5:0]]; end
  end

  wm_matrix_engine #(.WDEPTH(WDEPTH), .LDEPTH(LDEPTH), .GDEPTH(GDEPTH), .SCR_T(SCR_T)) u_mx (
    .clk(clk), .rst_n(rst_n), .start(mx_start), .desc(mxd), .keys(keys), .busy(mx_busy), .done(mx_done),
    .sat(mx_sat), .lm_re(mx_re), .lm_raddr(mx_raddr), .lm_rdata(l_rdata), .lm_we(mx_we), .lm_wlane(mx_wlane),
    .lm_waddr(mx_waddr), .lm_wdata(mx_wdata), .expf(expf), .ex_we(mx_xwe), .ex_lane(mx_xlane), .ex_addr(mx_xaddr),
    .ex_wdata(mx_xdata), .x_wre(xw_re), .x_wraddr(xw_raddr), .x_wrot(xw_rot), .x_wrdata(xw_rdata), .x_wwe(xw_we),
    .x_wwaddr(xw_waddr), .x_wwrot(xw_wrot), .x_wwdata(xw_wdata), .x_gre(xg_re), .x_graddr(xg_raddr), .x_grm(xg_rm),
    .x_gre_(xg_re_), .x_gwe(xg_we), .x_gwaddr(xg_waddr), .x_gwm(xg_wm), .x_gwe_(xg_we_));

  // elementwise unit
  logic ew_busy, ew_done, ew_re, ew_we, ew_xwe;
  logic [LA-1:0] ew_raddr, ew_waddr;
  logic [2:0] ew_wlane, ew_xlane;
  logic signed [15:0] ew_wdata [16];
  logic [LA-1:0] ew_xaddr;
  logic signed [EW-1:0] ew_xdata;
  wm_ew_unit #(.LDEPTH(LDEPTH)) u_ew (
    .clk(clk), .rst_n(rst_n), .start(ew_start), .desc(ew_desc), .keys(keys), .tcfg(tr_cfg), .busy(ew_busy), .done(ew_done),
    .lm_re(ew_re), .lm_raddr(ew_raddr), .lm_rdata(l_rdata), .lm_we(ew_we), .lm_wlane(ew_wlane),
    .lm_waddr(ew_waddr), .lm_wdata(ew_wdata), .expf(expf), .ex_we(ew_xwe), .ex_lane(ew_xlane), .ex_addr(ew_xaddr),
    .ex_wdata(ew_xdata));

  // planner unit
  logic pl_busy, pl_done, pl_re, pl_we, pl_xwe;
  logic [LA-1:0] pl_raddr, pl_waddr, pl_xaddr;
  logic [2:0] pl_wlane, pl_xlane;
  logic signed [15:0] pl_wdata [16];
  logic signed [EW-1:0] pl_xdata;
  wm_plan #(.LDEPTH(LDEPTH)) u_pl (
    .clk(clk), .rst_n(rst_n), .start(pl_start), .op(pl_op), .addr(pl_addr), .addr2(pl_addr2), .train(pl_train), .nsamp(pl_nsamp),
    .busy(pl_busy), .done(pl_done), .base1(pl_cfg.base1), .base2(pl_cfg.base2), .g_h(pl_cfg.g_h), .c_v(pl_cfg.c_v),
    .r_max(pl_cfg.r_max), .std_init(pl_cfg.std_init), .std_min(pl_cfg.std_min), .tau_shift(pl_cfg.tau_shift),
    .rw_we(rw_we), .rw_idx(rw_idx), .rw_data(rw_data), .ctr1_o(ctr1_o), .ctr2_o(ctr2_o), .nupd_o(nupd_o),
    .lm_re(pl_re), .lm_raddr(pl_raddr), .lm_rdata(l_rdata), .lm_we(pl_we), .lm_wlane(pl_wlane), .lm_waddr(pl_waddr),
    .lm_wdata(pl_wdata), .expf(expf), .ex_we(pl_xwe), .ex_lane(pl_xlane), .ex_addr(pl_xaddr), .ex_wdata(pl_xdata));

  always_comb begin
    if (mx_busy) begin
      l_re = mx_re; l_raddr = mx_raddr; l_we = mx_we; l_wlane = mx_wlane; l_waddr = mx_waddr; l_wdata = mx_wdata;
    end else if (pl_busy) begin
      l_re = pl_re; l_raddr = pl_raddr; l_we = pl_we; l_wlane = pl_wlane; l_waddr = pl_waddr; l_wdata = pl_wdata;
    end else if (dm_busy) begin
      l_re = dm_re; l_raddr = dm_raddr; l_we = dm_we; l_wlane = dm_wlane; l_waddr = dm_waddr; l_wdata = dm_wdata;
    end else if (sm_we) begin
      l_re = 1'b0; l_raddr = sm_addr; l_we = 1'b1; l_wlane = sm_lane; l_waddr = sm_addr; l_wdata = sm_wdata;
    end else begin
      l_re = ew_re; l_raddr = ew_raddr; l_we = ew_we; l_wlane = ew_wlane; l_waddr = ew_waddr; l_wdata = ew_wdata;
    end
  end
  always_ff @(posedge clk) begin
    if (mx_busy && mx_xwe)      expf[mx_xlane][mx_xaddr] <= mx_xdata;
    else if (pl_busy && pl_xwe)  expf[pl_xlane][pl_xaddr] <= pl_xdata;
    else if (dm_busy && dm_xwe)  expf[dm_xlane][dm_xaddr] <= dm_xdata;
    else if (!mx_busy && ew_xwe) expf[ew_xlane][ew_xaddr] <= ew_xdata;
    else if (sx_we)              expf[sx_lane][sx_addr] <= sx_wdata;
  end
  assign busy = mx_busy || ew_busy || pl_busy || op_busy || dm_busy;
  assign done = mx_done || ew_done || pl_done || op_done || dm_done;
endmodule
