// Microcoded core: sequencer + compute core + stage memory + system registers. A command (opcode, arg0, arg1)
// runs its stored program; LOAD / READ dispatch on the target id (arg0) through the entry table.
//
// System registers (wm_pkg SR_*): stream bases and ARX keys live here; the stream counters live in the units
// that advance them (planner: 1, 2; sequencer: 3; optimizer: 4), with the beta powers and the update counter.
// Writers: the DMA (LOAD 0x50 / 0x51) and the SYS engine (INIT). Reader: the DMA (READ).
// SYS RNGINIT: base_s = hash32(seed * 0x9E3779B1 + s), ARX keys k_i = hash32(base + 1 + i) & 0xFFFF (streams 3, 4),
//              all counters 0 (golden RNG.__init__).
// SYS OPTINIT: beta powers 2^32, update counter 0.
module wm_mcore
#(
  parameter integer UDEPTH = 4096,
  parameter integer WDEPTH = 16384,
  parameter integer LDEPTH = 1024,
  parameter integer GDEPTH = 16384,
  parameter integer SCR_T  = 32,
  parameter integer SDEPTH = 4608
) (
  input wire clk,
  input wire rst_n,
  input wire cmd_start,
  input wire [3:0] cmd_op,
  input wire [7:0] cmd_arg0,
  input wire [15:0] cmd_arg1,
  input wire abort,
  input wire [31:0] seed,           // CONFIG
  input wire [283:0] pl_cfg,         // planner constants (CONFIG; base1 / base2 unused: system registers)
  input wire [120:0] op_cfg,         // optimizer constants (CONFIG)
  input wire [150:0] tr_cfg,         // TRAIN constants (CONFIG)
  output wire busy,
  output wire done,
  output wire err,
  output wire sat,               // accumulator saturation (pulse)
  input wire uw_we,          // microcode load
  input wire [$clog2(UDEPTH)-1:0] uw_addr,
  input wire [63:0] uw_data,
  // FIFOs (head of FIFO_IN, space in FIFO_OUT)
  input wire fi_valid,
  input wire [31:0] fi_data,
  output wire fi_pop,
  input wire fo_ready,
  output wire fo_push,
  output wire [31:0] fo_data,
  // stage memory write port (LOAD_BATCH receive engine)
  input wire sg_we,
  input wire sg_slot,
  input wire [$clog2(SDEPTH)-1:0] sg_addr,
  input wire [31:0] sg_data
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  localparam integer SA = $clog2(SDEPTH);

  // Explicit width and signedness of intermediate results.
  function automatic signed [5:0] to_s6(input signed [5:0] value);
    to_s6 = value;
  endfunction
  function automatic [31:0] to_u32(input [31:0] value);
    to_u32 = value;
  endfunction
  function automatic signed [31:0] to_s32(input signed [31:0] value);
    to_s32 = value;
  endfunction
  function automatic [2:0] to_u3(input [2:0] value);
    to_u3 = value;
  endfunction
  function automatic [15:0] to_u16(input [15:0] value);
    to_u16 = value;
  endfunction
  function automatic [($clog2(LDEPTH))-1:0] to_uclog2_LDEPTH(input [($clog2(LDEPTH))-1:0] value);
    to_uclog2_LDEPTH = value;
  endfunction

  wire mxs, ews, cdone, cbusy, sx_we, pls, ops, dms, sys_s;
  reg sbusy, sdone;
  wire [94:0] opd;
  wire [109:0] dmd;
  wire [3:0] plo, syo;
  wire [MX_LAW-1:0] pla, pla2;
  reg [7:0] a0;
  reg [15:0] a1;
  always @(posedge clk) if (cmd_start && !busy) begin a0 <= cmd_arg0; a1 <= cmd_arg1; end
  wire [254:0] mxd;
  wire [310:0] ewd;
  wire [2:0] sx_lane, sm_lane;
  wire [$clog2(LDEPTH)-1:0] sx_addr, sm_addr;
  wire signed [EW-1:0] sx_wdata;
  wire sm_we;
  wire [255:0] sm_wdata;

  // ---------------------------------------------------------------- system registers
  reg [31:0] rbase[0:3];
  reg [95:0] k3, k4;
  wire rw_we, drw_we;
  reg srw_we;
  wire [5:0] rw_idx, drw_idx;
  reg [5:0] srw_idx;
  wire [5:0] rr_idx;
  wire [31:0] rw_data, drw_data;
  reg [31:0] srw_data, rr_data;
  wire [31:0] ctr1, ctr2, ctr3, ctr4, nupd;
  wire [131:0] pw;
  assign rw_we   = srw_we | drw_we;
  assign rw_idx  = srw_we ? srw_idx : drw_idx;
  assign rw_data = srw_we ? srw_data : drw_data;
  always @* begin
    rr_data = 0;
    case (rr_idx)
      to_s6(SR_BASE1): rr_data = rbase[0];
      to_s6(SR_CTR1):  rr_data = ctr1;
      to_s6(SR_BASE2): rr_data = rbase[1];
      to_s6(SR_CTR2):  rr_data = ctr2;
      to_s6(SR_BASE3): rr_data = rbase[2];
      to_s6(SR_CTR3):  rr_data = ctr3;
      to_s6(SR_BASE4): rr_data = rbase[3];
      to_s6(SR_CTR4):  rr_data = ctr4;
      to_s6(SR_NUPD):  rr_data = nupd;
      default: begin : loop_i_q_1
        integer i, q;
        for (i = 0; i < 3; i = i + 1) begin
          if (rr_idx == to_s6(SR_K3 + i)) rr_data = {k3[16*(2 * i + 1) +: 16], k3[16*(2 * i) +: 16]};
          if (rr_idx == to_s6(SR_K4 + i)) rr_data = {k4[16*(2 * i + 1) +: 16], k4[16*(2 * i) +: 16]};
        end
        for (q = 0; q < 4; q = q + 1) begin
          if (rr_idx == to_s6(SR_P + 2 * q))     rr_data = pw[33*q +: 32];
          if (rr_idx == to_s6(SR_P + 2 * q + 1)) rr_data = to_u32(pw[33*q + 32]);
        end
      end
    endcase
  end

  // SYS engine: step counter over the register writes of INIT
  reg [4:0] sc;
  reg [3:0] sop;
  always @* begin
    srw_we = 1'b0; srw_idx = 0; srw_data = 0;
    if (sbusy) begin
      if (sop == 4'd0 && sc >= 5'd16) begin                 // RNGINIT: counters 0
        srw_we = 1'b1; srw_idx = to_s6(SR_CTR1 + 2 * to_s32(sc - 5'd16)); srw_data = 0;
      end
      if (sop == 4'd1) begin                                // OPTINIT
        srw_we = 1'b1;
        if (sc < 5'd8) begin srw_idx = to_s6(SR_P + to_s32(sc)); srw_data = sc[0] ? 32'd1 : 32'd0; end
        else begin srw_idx = to_s6(SR_NUPD); srw_data = 0; end
      end
    end
  end
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      sbusy <= 1'b0; sdone <= 1'b0;
    end else begin
      sdone <= 1'b0;
      if (sys_s) begin sbusy <= 1'b1; sop <= syo; sc <= 0; end
      else if (sbusy) begin
        if (sop == 4'd0) begin
          if (sc < 5'd4) rbase[sc[1:0]] <= rng_base(seed, to_u32(sc) + 1);
          else if (sc < 5'd10) k3[16*(to_u3(sc - 5'd4)) +: 16] <= to_u16(hash32(rbase[2] + to_u32(sc - 5'd4) + 1));
          else if (sc < 5'd16) k4[16*(to_u3(sc - 5'd10)) +: 16] <= to_u16(hash32(rbase[3] + to_u32(sc - 5'd10) + 1));
        end
        if ((sop == 4'd0 && sc == 5'd19) || (sop == 4'd1 && sc == 5'd8) || sop > 4'd1) begin
          sbusy <= 1'b0; sdone <= 1'b1;
        end
        sc <= sc + 1'b1;
      end
      if (drw_we) begin : loop_s_i_2
        integer s, i;
        for (s = 0; s < 4; s = s + 1) if (drw_idx == to_s6(SR_BASE1 + 2 * s)) rbase[s] <= drw_data;
        for (i = 0; i < 3; i = i + 1) begin
          if (drw_idx == to_s6(SR_K3 + i)) begin k3[16*(2 * i) +: 16] <= drw_data[15:0]; k3[16*(2 * i + 1) +: 16] <= drw_data[31:16]; end
          if (drw_idx == to_s6(SR_K4 + i)) begin k4[16*(2 * i) +: 16] <= drw_data[15:0]; k4[16*(2 * i + 1) +: 16] <= drw_data[31:16]; end
        end
      end
    end
  end

  // ---------------------------------------------------------------- stage memory (2 slots, LOAD_BATCH)
`ifdef WM_SRAM_MACRO
  wire st_re, st_slot;
  wire [SA-1:0] st_raddr;
  wire [31:0] st_q, stq0, stq1;
  reg st_qs;
  wm_sram #(.DEPTH(SDEPTH), .W(32)) u_stg0 (
    .clk(clk), .re(st_re && !st_slot), .raddr(st_raddr), .rdata(stq0),
    .we(sg_we && !sg_slot), .waddr(sg_addr), .wdata(sg_data));
  wm_sram #(.DEPTH(SDEPTH), .W(32)) u_stg1 (
    .clk(clk), .re(st_re && st_slot), .raddr(st_raddr), .rdata(stq1),
    .we(sg_we && sg_slot), .waddr(sg_addr), .wdata(sg_data));
  always @(posedge clk) if (st_re) st_qs <= st_slot;
  assign st_q = st_qs ? stq1 : stq0;
`else
  reg [31:0] stg[0:1][0:(SDEPTH)-1];
  wire st_re, st_slot;
  wire [SA-1:0] st_raddr;
  reg [31:0] st_q;
  always @(posedge clk) begin
    if (sg_we) stg[sg_slot][sg_addr] <= sg_data;
    if (st_re) st_q <= stg[st_slot][st_raddr];
  end
`endif

  // ---------------------------------------------------------------- sequencer and core
  reg [283:0] pcfg;
  always @* begin
    pcfg = pl_cfg;
    pcfg[`WM_PLAN_CFG_BASE1] = rbase[0];
    pcfg[`WM_PLAN_CFG_BASE2] = rbase[1];
  end
  wire seq_busy;
  wm_seq #(.UDEPTH(UDEPTH)) u_seq (
    .clk(clk), .rst_n(rst_n), .cmd_start(cmd_start), .cmd_op(cmd_op), .cmd_arg0(cmd_arg0), .cmd_arg1(cmd_arg1),
    .abort(abort), .busy(seq_busy), .done(done), .err(err), .uw_we(uw_we), .uw_addr(uw_addr), .uw_data(uw_data),
    .mx_start(mxs), .mx_desc(mxd), .ew_start(ews), .ew_desc(ewd), .unit_done(cdone || sdone), .pl_start(pls),
    .pl_op(plo), .pl_addr(pla), .pl_addr2(pla2), .op_start(ops), .op_desc(opd), .dma_start(dms), .dma_desc(dmd),
    .sys_start(sys_s), .sys_op(syo), .sm_we(sm_we), .sm_lane(sm_lane), .sm_addr(sm_addr), .sm_wdata(sm_wdata),
    .rw_we(rw_we), .rw_idx(rw_idx), .rw_data(rw_data), .ctr3(ctr3),
    .ex_we(sx_we), .ex_lane(sx_lane), .ex_addr(sx_addr), .ex_wdata(sx_wdata));
  wm_core #(.WDEPTH(WDEPTH), .LDEPTH(LDEPTH), .GDEPTH(GDEPTH), .SCR_T(SCR_T), .SDEPTH(SDEPTH)) u_core (
    .mx_sat(sat), .clk(clk), .rst_n(rst_n), .mx_start(mxs), .mx_desc(mxd), .ew_start(ews), .ew_desc(ewd), .keys(k3),
    .pl_start(pls), .pl_op(plo), .pl_addr(to_uclog2_LDEPTH(pla)), .pl_addr2(to_uclog2_LDEPTH(pla2)), .pl_train(a0[0]),
    .pl_nsamp(a1[7:0]), .pl_cfg(pcfg), .use_texp(1'b1), .op_start(ops), .op_desc(opd), .keys4(k4), .op_cfg(op_cfg),
    .tr_cfg(tr_cfg), .dma_start(dms), .dma_desc(dmd), .arg0(a0), .arg1(a1), .abort(abort), .fi_valid(fi_valid),
    .fi_data(fi_data), .fi_pop(fi_pop), .fo_ready(fo_ready), .fo_push(fo_push), .fo_data(fo_data), .st_re(st_re),
    .st_slot(st_slot), .st_raddr(st_raddr), .st_rdata(st_q), .drw_we(drw_we), .drw_idx(drw_idx),
    .drw_data(drw_data), .rr_idx(rr_idx), .rr_data(rr_data), .rw_we(rw_we), .rw_idx(rw_idx), .rw_data(rw_data),
    .ctr1_o(ctr1), .ctr2_o(ctr2), .nupd_o(nupd), .ctr4_o(ctr4), .pw_o(pw),
    .busy(cbusy), .done(cdone), .sm_we(sm_we), .sm_lane(sm_lane), .sm_addr(sm_addr), .sm_wdata(sm_wdata),
    .sx_we(sx_we), .sx_lane(sx_lane), .sx_addr(sx_addr), .sx_wdata(sx_wdata));
  // after an abort the running unit finishes its operation: the core stays busy until then
  assign busy = seq_busy || cbusy || sbusy;
endmodule
