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
  import wm_pkg::*;
#(
  parameter int UDEPTH = 4096,
  parameter int WDEPTH = 16384,
  parameter int LDEPTH = 1024,
  parameter int GDEPTH = 16384,
  parameter int SCR_T  = 32,
  parameter int SDEPTH = 4608,
  localparam int SA = $clog2(SDEPTH)
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        cmd_start,
  input  logic [3:0]  cmd_op,
  input  logic [7:0]  cmd_arg0,
  input  logic [15:0] cmd_arg1,
  input  logic        abort,
  input  logic [31:0] seed,           // CONFIG
  input  plan_cfg_t   pl_cfg,         // planner constants (CONFIG; base1 / base2 unused: system registers)
  input  opt_cfg_t    op_cfg,         // optimizer constants (CONFIG)
  input  train_cfg_t  tr_cfg,         // TRAIN constants (CONFIG)
  output logic        busy,
  output logic        done,
  output logic        err,
  output logic        sat,               // accumulator saturation (pulse)
  input  logic        uw_we,          // microcode load
  input  logic [$clog2(UDEPTH)-1:0] uw_addr,
  input  logic [63:0] uw_data,
  // FIFOs (head of FIFO_IN, space in FIFO_OUT)
  input  logic        fi_valid,
  input  logic [31:0] fi_data,
  output logic        fi_pop,
  input  logic        fo_ready,
  output logic        fo_push,
  output logic [31:0] fo_data,
  // stage memory write port (LOAD_BATCH receive engine)
  input  logic        sg_we,
  input  logic        sg_slot,
  input  logic [SA-1:0] sg_addr,
  input  logic [31:0] sg_data
);
  logic mxs, ews, cdone, cbusy, sx_we, pls, ops, dms, sys_s, sbusy, sdone;
  opt_desc_t opd;
  dma_desc_t dmd;
  logic [3:0] plo, syo;
  logic [MX_LAW-1:0] pla, pla2;
  logic [7:0] a0;
  logic [15:0] a1;
  always_ff @(posedge clk) if (cmd_start && !busy) begin a0 <= cmd_arg0; a1 <= cmd_arg1; end
  mx_desc_t mxd;
  ew_desc_t ewd;
  logic [2:0] sx_lane, sm_lane;
  logic [$clog2(LDEPTH)-1:0] sx_addr, sm_addr;
  logic signed [EW-1:0] sx_wdata;
  logic sm_we;
  logic signed [15:0] sm_wdata [16];

  // ---------------------------------------------------------------- system registers
  logic [31:0] rbase [4];
  logic [15:0] k3 [6], k4 [6];
  logic        rw_we, drw_we, srw_we;
  logic [5:0]  rw_idx, drw_idx, srw_idx, rr_idx;
  logic [31:0] rw_data, drw_data, srw_data, rr_data;
  logic [31:0] ctr1, ctr2, ctr3, ctr4, nupd;
  logic [32:0] pw [4];
  assign rw_we   = srw_we | drw_we;
  assign rw_idx  = srw_we ? srw_idx : drw_idx;
  assign rw_data = srw_we ? srw_data : drw_data;
  always_comb begin
    rr_data = '0;
    unique case (rr_idx)
      6'(SR_BASE1): rr_data = rbase[0];
      6'(SR_CTR1):  rr_data = ctr1;
      6'(SR_BASE2): rr_data = rbase[1];
      6'(SR_CTR2):  rr_data = ctr2;
      6'(SR_BASE3): rr_data = rbase[2];
      6'(SR_CTR3):  rr_data = ctr3;
      6'(SR_BASE4): rr_data = rbase[3];
      6'(SR_CTR4):  rr_data = ctr4;
      6'(SR_NUPD):  rr_data = nupd;
      default: begin
        for (int i = 0; i < 3; i++) begin
          if (rr_idx == 6'(SR_K3 + i)) rr_data = {k3[2 * i + 1], k3[2 * i]};
          if (rr_idx == 6'(SR_K4 + i)) rr_data = {k4[2 * i + 1], k4[2 * i]};
        end
        for (int q = 0; q < 4; q++) begin
          if (rr_idx == 6'(SR_P + 2 * q))     rr_data = pw[q][31:0];
          if (rr_idx == 6'(SR_P + 2 * q + 1)) rr_data = 32'(pw[q][32]);
        end
      end
    endcase
  end

  // SYS engine: step counter over the register writes of INIT
  logic [4:0] sc;
  logic [3:0] sop;
  always_comb begin
    srw_we = 1'b0; srw_idx = '0; srw_data = '0;
    if (sbusy) begin
      if (sop == 4'd0 && sc >= 5'd16) begin                 // RNGINIT: counters 0
        srw_we = 1'b1; srw_idx = 6'(SR_CTR1 + 2 * int'(sc - 5'd16)); srw_data = '0;
      end
      if (sop == 4'd1) begin                                // OPTINIT
        srw_we = 1'b1;
        if (sc < 5'd8) begin srw_idx = 6'(SR_P + int'(sc)); srw_data = sc[0] ? 32'd1 : 32'd0; end
        else begin srw_idx = 6'(SR_NUPD); srw_data = '0; end
      end
    end
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      sbusy <= 1'b0; sdone <= 1'b0;
    end else begin
      sdone <= 1'b0;
      if (sys_s) begin sbusy <= 1'b1; sop <= syo; sc <= '0; end
      else if (sbusy) begin
        if (sop == 4'd0) begin
          if (sc < 5'd4) rbase[sc[1:0]] <= rng_base(seed, 32'(sc) + 1);
          else if (sc < 5'd10) k3[3'(sc - 5'd4)] <= 16'(hash32(rbase[2] + 32'(sc - 5'd4) + 1));
          else if (sc < 5'd16) k4[3'(sc - 5'd10)] <= 16'(hash32(rbase[3] + 32'(sc - 5'd10) + 1));
        end
        if ((sop == 4'd0 && sc == 5'd19) || (sop == 4'd1 && sc == 5'd8) || sop > 4'd1) begin
          sbusy <= 1'b0; sdone <= 1'b1;
        end
        sc <= sc + 1'b1;
      end
      if (drw_we) begin
        for (int s = 0; s < 4; s++) if (drw_idx == 6'(SR_BASE1 + 2 * s)) rbase[s] <= drw_data;
        for (int i = 0; i < 3; i++) begin
          if (drw_idx == 6'(SR_K3 + i)) begin k3[2 * i] <= drw_data[15:0]; k3[2 * i + 1] <= drw_data[31:16]; end
          if (drw_idx == 6'(SR_K4 + i)) begin k4[2 * i] <= drw_data[15:0]; k4[2 * i + 1] <= drw_data[31:16]; end
        end
      end
    end
  end

  // ---------------------------------------------------------------- stage memory (2 slots, LOAD_BATCH)
  logic [31:0] stg [2][SDEPTH];
  logic        st_re, st_slot;
  logic [SA-1:0] st_raddr;
  logic [31:0] st_q;
  always_ff @(posedge clk) begin
    if (sg_we) stg[sg_slot][sg_addr] <= sg_data;
    if (st_re) st_q <= stg[st_slot][st_raddr];
  end

  // ---------------------------------------------------------------- sequencer and core
  plan_cfg_t pcfg;
  always_comb begin
    pcfg = pl_cfg;
    pcfg.base1 = rbase[0];
    pcfg.base2 = rbase[1];
  end
  logic seq_busy;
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
    .pl_start(pls), .pl_op(plo), .pl_addr($clog2(LDEPTH)'(pla)), .pl_addr2($clog2(LDEPTH)'(pla2)), .pl_train(a0[0]),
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
