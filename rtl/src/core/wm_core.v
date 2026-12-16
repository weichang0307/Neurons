// Compute core: shared lane memory and exponent memory, matrix engine, elementwise unit, planner unit,
// optimizer unit, DMA unit. With use_texp, matrix descriptors name tensors (w_e, b_e = tensor table index) and the engine
// gets the current exponents from the optimizer's table.
// One unit runs at a time (the sequencer issues an operation and waits for done); the busy unit owns the
// lane-memory and exponent ports.
module wm_core
#(
  parameter integer WDEPTH = 16384,
  parameter integer LDEPTH = 1024,
  parameter integer GDEPTH = 16384,
  parameter integer SCR_T  = 32,
  parameter integer SDEPTH = 4608
) (
  input wire clk,
  input wire rst_n,
  input wire mx_start,
  input wire [254:0] mx_desc,
  input wire ew_start,
  input wire [310:0] ew_desc,
  input wire [95:0] keys,      // stream-3 round keys
  input wire pl_start,
  input wire [3:0] pl_op,
  input wire [$clog2(LDEPTH)-1:0] pl_addr,
  input wire [$clog2(LDEPTH)-1:0] pl_addr2,
  input wire pl_train,
  input wire [7:0] pl_nsamp,
  input wire [283:0] pl_cfg,
  input wire use_texp,
  input wire op_start,
  input wire [94:0] op_desc,
  input wire [95:0] keys4,     // stream-4 round keys
  input wire [120:0] op_cfg,
  input wire [150:0] tr_cfg,
  // DMA (phase 7): FIFOs, stage slots, command arguments
  input wire dma_start,
  input wire [109:0] dma_desc,
  input wire [7:0] arg0,
  input wire [15:0] arg1,
  input wire abort,
  input wire fi_valid,
  input wire [31:0] fi_data,
  output wire fi_pop,
  input wire fo_ready,
  output wire fo_push,
  output wire [31:0] fo_data,
  output wire st_re,
  output wire st_slot,
  output wire [$clog2(SDEPTH)-1:0] st_raddr,
  input wire [31:0] st_rdata,
  // system register bus: writes (from the DMA or the SYS engine, merged outside), DMA reads
  output wire drw_we,
  output wire [5:0] drw_idx,
  output wire [31:0] drw_data,
  output wire [5:0] rr_idx,
  input wire [31:0] rr_data,
  input wire rw_we,
  input wire [5:0] rw_idx,
  input wire [31:0] rw_data,
  output wire [31:0] ctr1_o, ctr2_o, nupd_o, ctr4_o,
  output wire [131:0] pw_o,
  output wire busy,
  output wire done,
  // lane-memory writes from the sequencer (SETM), only while every unit is idle
  input wire sm_we,
  input wire [2:0] sm_lane,
  input wire [$clog2(LDEPTH)-1:0] sm_addr,
  input wire [255:0] sm_wdata,
  // exponent writes from the sequencer (SETEXP), only while both units are idle
  input wire sx_we,
  input wire [2:0] sx_lane,
  input wire [$clog2(LDEPTH)-1:0] sx_addr,
  input wire signed [24-1:0] sx_wdata,
  output wire mx_sat             // matrix engine accumulator saturation (pulse)
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  localparam integer LA = $clog2(LDEPTH);
  localparam integer SA = $clog2(SDEPTH);

  // Explicit width and signedness of intermediate results.
  function automatic [($clog2(GDEPTH))-1:0] to_uclog2_GDEPTH(input [($clog2(GDEPTH))-1:0] value);
    to_uclog2_GDEPTH = value;
  endfunction

  // shared lane memory; exponent memory: one exponent per lane at every vector start address
  reg l_re, l_we;
  reg [LA-1:0] l_raddr, l_waddr;
  reg [2:0] l_wlane;
  wire [2047:0] l_rdata;
  reg [255:0] l_wdata;
  wm_lmem #(.DEPTH(LDEPTH)) u_lmem (.clk(clk), .re(l_re), .raddr(l_raddr), .rdata(l_rdata), .we(l_we),
                                    .wlane(l_wlane), .waddr(l_waddr), .wdata(l_wdata));
  reg [((8 * LDEPTH) * 24) - 1:0] expf;

  // matrix engine
  wire mx_busy, mx_done, mx_re, mx_we, mx_xwe;
  wire [LA-1:0] mx_raddr, mx_waddr;
  wire [2:0] mx_wlane, mx_xlane;
  wire [255:0] mx_wdata;
  wire [LA-1:0] mx_xaddr;
  wire signed [EW-1:0] mx_xdata;
  // optimizer and the tensor exponent table
  localparam integer WA = $clog2(WDEPTH), GA = $clog2(GDEPTH);
  wire op_busy, op_done;
  reg xw_re, xw_we;
  wire xg_re, xg_we;
  reg [WA-1:0] xw_raddr, xw_waddr;
  reg [3:0] xw_rot, xw_wrot;
  wire [255:0] xw_rdata;
  reg [255:0] xw_wdata;
  wire [255:0] xg_rm, xg_wm;
  wire [GA-1:0] xg_raddr, xg_waddr;
  wire signed [EW-1:0] xg_re_, xg_we_;
  wire [1535:0] texp;
  // DMA
  wire dm_busy, dm_done, dm_re, dm_we, dm_xwe, dm_wre, dm_wwe, dm_txwe;
  wire [LA-1:0] dm_raddr, dm_waddr, dm_xaddr;
  wire [2:0] dm_wlane, dm_xlane;
  wire [255:0] dm_wdata, dm_wwdata;
  wire signed [EW-1:0] dm_xdata, dm_txdata;
  wire [WA-1:0] dm_wraddr, dm_wwaddr;
  wire [3:0] dm_wrot, dm_wwrot;
  wire [5:0] dm_txidx;
  // weight row port of the engine: optimizer, or the DMA (both only while the engine is idle)
  wire o_wre, o_wwe;
  wire [WA-1:0] o_wraddr, o_wwaddr;
  wire [3:0] o_wrot, o_wwrot;
  wire [255:0] o_wwdata;
  always @* begin
    if (dm_busy) begin
      xw_re = dm_wre; xw_raddr = dm_wraddr; xw_rot = dm_wrot;
      xw_we = dm_wwe; xw_waddr = dm_wwaddr; xw_wrot = dm_wwrot; xw_wdata = dm_wwdata;
    end else begin
      xw_re = o_wre; xw_raddr = o_wraddr; xw_rot = o_wrot;
      xw_we = o_wwe; xw_waddr = o_wwaddr; xw_wrot = o_wwrot; xw_wdata = o_wwdata;
    end
  end
  // AdamW state transfer (DMA kinds AHD / ADM) into the optimizer unit
  wire ah_we, ah_sel, am_we, am_half, am_re;
  wire [5:0] ah_ti;
  wire [31:0] ah_wdata;
  wire [63:0] ah_rdata;
  wire [$clog2(WDEPTH)-1:0] am_addr;
  wire [127:0] am_wdata;
  wire [255:0] am_rq;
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
  wm_opt #(.WDEPTH(WDEPTH), .GDEPTH(GDEPTH)) u_opt (
    .clk(clk), .rst_n(rst_n), .start(op_start), .desc(op_desc), .busy(op_busy), .done(op_done), .keys(keys4),
    .cfg(op_cfg), .w_re(o_wre), .w_raddr(o_wraddr), .w_rot(o_wrot), .w_rdata(xw_rdata), .w_we(o_wwe),
    .w_waddr(o_wwaddr), .w_wrot(o_wwrot), .w_wdata(o_wwdata), .g_re(xg_re), .g_raddr(xg_raddr), .g_rm(xg_rm),
    .g_re_(xg_re_), .g_we(xg_we), .g_waddr(xg_waddr), .g_wm(xg_wm), .g_we_(xg_we_), .texp(texp),
    .tx_we(dm_txwe), .tx_idx(dm_txidx), .tx_data(dm_txdata), .rw_we(rw_we), .rw_idx(rw_idx), .rw_data(rw_data),
    .ctr4_o(ctr4_o), .pw_o(pw_o), .ah_we(ah_we), .ah_sel(ah_sel), .ah_ti(ah_ti), .ah_wdata(ah_wdata),
    .ah_rdata(ah_rdata), .am_we(am_we), .am_half(am_half), .am_addr(to_uclog2_GDEPTH(am_addr)), .am_wdata(am_wdata),
    .am_re(am_re), .am_rq(am_rq));
  reg [254:0] mxd;
  always @* begin
    mxd = mx_desc;
    if (use_texp) begin mxd[`WM_MX_DESC_W_E] = $signed(texp[24*(mx_desc[196:191]) +: 24]); mxd[`WM_MX_DESC_B_E] = $signed(texp[24*(mx_desc[157:152]) +: 24]); end
  end

  wm_matrix_engine #(.WDEPTH(WDEPTH), .LDEPTH(LDEPTH), .GDEPTH(GDEPTH), .SCR_T(SCR_T)) u_mx (
    .clk(clk), .rst_n(rst_n), .start(mx_start), .desc(mxd), .keys(keys), .busy(mx_busy), .done(mx_done),
    .sat(mx_sat), .lm_re(mx_re), .lm_raddr(mx_raddr), .lm_rdata(l_rdata), .lm_we(mx_we), .lm_wlane(mx_wlane),
    .lm_waddr(mx_waddr), .lm_wdata(mx_wdata), .expf(expf), .ex_we(mx_xwe), .ex_lane(mx_xlane), .ex_addr(mx_xaddr),
    .ex_wdata(mx_xdata), .x_wre(xw_re), .x_wraddr(xw_raddr), .x_wrot(xw_rot), .x_wrdata(xw_rdata), .x_wwe(xw_we),
    .x_wwaddr(xw_waddr), .x_wwrot(xw_wrot), .x_wwdata(xw_wdata), .x_gre(xg_re), .x_graddr(xg_raddr), .x_grm(xg_rm),
    .x_gre_(xg_re_), .x_gwe(xg_we), .x_gwaddr(xg_waddr), .x_gwm(xg_wm), .x_gwe_(xg_we_));

  // elementwise unit
  wire ew_busy, ew_done, ew_re, ew_we, ew_xwe;
  wire [LA-1:0] ew_raddr, ew_waddr;
  wire [2:0] ew_wlane, ew_xlane;
  wire [255:0] ew_wdata;
  wire [LA-1:0] ew_xaddr;
  wire signed [EW-1:0] ew_xdata;
  wm_ew_unit #(.LDEPTH(LDEPTH)) u_ew (
    .clk(clk), .rst_n(rst_n), .start(ew_start), .desc(ew_desc), .keys(keys), .tcfg(tr_cfg), .busy(ew_busy), .done(ew_done),
    .lm_re(ew_re), .lm_raddr(ew_raddr), .lm_rdata(l_rdata), .lm_we(ew_we), .lm_wlane(ew_wlane),
    .lm_waddr(ew_waddr), .lm_wdata(ew_wdata), .expf(expf), .ex_we(ew_xwe), .ex_lane(ew_xlane), .ex_addr(ew_xaddr),
    .ex_wdata(ew_xdata));

  // planner unit
  wire pl_busy, pl_done, pl_re, pl_we, pl_xwe;
  wire [LA-1:0] pl_raddr, pl_waddr, pl_xaddr;
  wire [2:0] pl_wlane, pl_xlane;
  wire [255:0] pl_wdata;
  wire signed [EW-1:0] pl_xdata;
  wm_plan #(.LDEPTH(LDEPTH)) u_pl (
    .clk(clk), .rst_n(rst_n), .start(pl_start), .op(pl_op), .addr(pl_addr), .addr2(pl_addr2), .train(pl_train), .nsamp(pl_nsamp),
    .busy(pl_busy), .done(pl_done), .base1(pl_cfg[`WM_PLAN_CFG_BASE1]), .base2(pl_cfg[`WM_PLAN_CFG_BASE2]), .g_h(pl_cfg[219:84]), .c_v(pl_cfg[`WM_PLAN_CFG_C_V]),
    .r_max(pl_cfg[`WM_PLAN_CFG_R_MAX]), .std_init(pl_cfg[`WM_PLAN_CFG_STD_INIT]), .std_min(pl_cfg[`WM_PLAN_CFG_STD_MIN]), .tau_shift(pl_cfg[`WM_PLAN_CFG_TAU_SHIFT]),
    .rw_we(rw_we), .rw_idx(rw_idx), .rw_data(rw_data), .ctr1_o(ctr1_o), .ctr2_o(ctr2_o), .nupd_o(nupd_o),
    .lm_re(pl_re), .lm_raddr(pl_raddr), .lm_rdata(l_rdata), .lm_we(pl_we), .lm_wlane(pl_wlane), .lm_waddr(pl_waddr),
    .lm_wdata(pl_wdata), .expf(expf), .ex_we(pl_xwe), .ex_lane(pl_xlane), .ex_addr(pl_xaddr), .ex_wdata(pl_xdata));

  always @* begin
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
  always @(posedge clk) begin
    if (mx_busy && mx_xwe)      expf[24*((mx_xlane)*LDEPTH + (mx_xaddr)) +: 24] <= mx_xdata;
    else if (pl_busy && pl_xwe)  expf[24*((pl_xlane)*LDEPTH + (pl_xaddr)) +: 24] <= pl_xdata;
    else if (dm_busy && dm_xwe)  expf[24*((dm_xlane)*LDEPTH + (dm_xaddr)) +: 24] <= dm_xdata;
    else if (!mx_busy && ew_xwe) expf[24*((ew_xlane)*LDEPTH + (ew_xaddr)) +: 24] <= ew_xdata;
    else if (sx_we)              expf[24*((sx_lane)*LDEPTH + (sx_addr)) +: 24] <= sx_wdata;
  end
  assign busy = mx_busy || ew_busy || pl_busy || op_busy || dm_busy;
  assign done = mx_done || ew_done || pl_done || op_done || dm_done;
endmodule
