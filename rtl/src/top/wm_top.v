// WM-chip top level (spec 5, 6.1, 6.2, 9): AXI4-Lite slave, FIFO_IN / FIFO_OUT, CONFIG registers, command FSM,
// microcode loader (LOAD 0x60), LOAD_BATCH receive engine, and the microcoded core.
//
// Register map (byte offsets, spec 9.2):
//   0x000 ID          R    0x574D0002
//   0x004 CFG_INFO    R    [7:0] d = 128, [15:8] Dobs = 15, [19:16] A = 6, [27:20] N_max = 128, [31:28] G = 1
//   0x008 CTRL        W    bit 0 SOFT_RESET (abort + clear status, stage slots empty), bit 1 ABORT
//   0x00C STATUS      R    bit 0 BUSY, bit 1 DONE, [7:4] ERR, [9:8] STAGE_FREE, bit 10 RX_BUSY (LOAD_BATCH
//                          receive running), bit 11 UCODE_OK, bit 12 ACC_SAT (an accumulator saturated since
//                          reset / SOFT_RESET; spec A4), [23:16] current / last opcode
//   0x010 CMD         W    [7:0] opcode, [15:8] arg0, [31:16] arg1
//   0x014 IRQ_EN      RW   bit 0 DONE, bit 1 ERR, bit 2 STAGE_FREE
//   0x018 IRQ_STAT    R/W1C
//   0x01C FIFO_IN_LEVEL   R  free words
//   0x020 FIFO_OUT_LEVEL  R  words waiting
//   0x040 FIFO_IN     W    (a write to a full FIFO holds WREADY low)
//   0x044 FIFO_OUT    R    (a read of an empty FIFO holds ARREADY low until a word arrives)
//   0x100.. CONFIG    RW   wm_cfg.v (writable only when idle; else ERR = BUSY)
// Errors: 1 BAD_OPCODE, 2 BAD_LENGTH (argument out of range), 3 BUSY, 4 BAD_TARGET, 5 NOT_READY, 6 ABORTED.
// Busy rule: while a command runs, only LOAD_BATCH into a free slot that the command does not use is accepted,
// and only if the command takes no FIFO_IN payload; its receive runs concurrently (STATUS.RX_BUSY).
// A command that needs FIFO_IN, or the stage slot being received, is refused (BUSY) while RX_BUSY.
module wm_top
#(
  parameter integer UDEPTH = 4096,
  parameter integer WDEPTH = 16384,
  parameter integer LDEPTH = 1024,
  parameter integer GDEPTH = 16384,
  parameter integer SCR_T  = 32,
  parameter integer SDEPTH = 4608,
  parameter integer FDEPTH = 64
) (
  input wire clk,
  input wire rst_n,
  input wire [11:0] s_awaddr,
  input wire s_awvalid,
  output wire s_awready,
  input wire [31:0] s_wdata,
  input wire [3:0] s_wstrb,
  input wire s_wvalid,
  output wire s_wready,
  output wire [1:0] s_bresp,
  output reg s_bvalid,
  input wire s_bready,
  input wire [11:0] s_araddr,
  input wire s_arvalid,
  output wire s_arready,
  output reg [31:0] s_rdata,
  output wire [1:0] s_rresp,
  output reg s_rvalid,
  input wire s_rready,
  output wire irq
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE

  `define WM_CFG_LOCAL
  `include "wm_cfg.v"
  `undef WM_CFG_LOCAL
  localparam integer SA = $clog2(SDEPTH), UA = $clog2(UDEPTH), FA = $clog2(FDEPTH);
  // Explicit width and signedness of intermediate results.
  function automatic [(FA+1)-1:0] to_uFA_1(input [(FA+1)-1:0] value);
    to_uFA_1 = value;
  endfunction
  function automatic signed [(FA+1)-1:0] to_sFA_1(input signed [(FA+1)-1:0] value);
    to_sFA_1 = value;
  endfunction
  function automatic [SA-1:0] to_uSA(input [SA-1:0] value);
    to_uSA = value;
  endfunction
  function automatic [31:0] to_u32(input [31:0] value);
    to_u32 = value;
  endfunction
  function automatic signed [31:0] to_s32(input signed [31:0] value);
    to_s32 = value;
  endfunction
  function automatic [11:0] to_u12(input [11:0] value);
    to_u12 = value;
  endfunction
  function automatic signed [12:0] to_s13(input signed [12:0] value);
    to_s13 = value;
  endfunction
  function automatic [(UA+1)-1:0] to_uUA_1(input [(UA+1)-1:0] value);
    to_uUA_1 = value;
  endfunction

  localparam integer BATCH_WORDS = 4607;                 // 18,428 bytes
  localparam [3:0] E_OK = 4'd0, E_OPC = 4'd1, E_LEN = 4'd2, E_BUSY = 4'd3, E_TGT = 4'd4, E_NRDY = 4'd5,
                         E_ABRT = 4'd6;
  localparam [11:0] A_ID = 12'h000, A_INFO = 12'h004, A_CTRL = 12'h008, A_STAT = 12'h00C, A_CMD = 12'h010,
                          A_IEN = 12'h014, A_IST = 12'h018, A_FIL = 12'h01C, A_FOL = 12'h020, A_FI = 12'h040,
                          A_FO = 12'h044;

  // ---------------------------------------------------------------- FIFOs
  reg [31:0] fin[0:(FDEPTH)-1], fout[0:(FDEPTH)-1];
  reg [FA-1:0] fin_rp, fin_wp, fout_rp, fout_wp;
  reg [FA:0] fin_n, fout_n;
  wire fin_push, fin_pop, fout_push, fout_pop, flush;
  wire [31:0] fin_wd, fout_wd;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      fin_rp <= 0; fin_wp <= 0; fin_n <= 0; fout_rp <= 0; fout_wp <= 0; fout_n <= 0;
    end else if (flush) begin
      fin_rp <= 0; fin_wp <= 0; fin_n <= 0; fout_rp <= 0; fout_wp <= 0; fout_n <= 0;
    end else begin
      if (fin_push) begin fin[fin_wp] <= fin_wd; fin_wp <= fin_wp + 1'b1; end
      if (fin_pop) fin_rp <= fin_rp + 1'b1;
      fin_n <= fin_n + to_uFA_1(fin_push) - to_uFA_1(fin_pop);
      if (fout_push) begin fout[fout_wp] <= fout_wd; fout_wp <= fout_wp + 1'b1; end
      if (fout_pop) fout_rp <= fout_rp + 1'b1;
      fout_n <= fout_n + to_uFA_1(fout_push) - to_uFA_1(fout_pop);
    end
  end

  // ---------------------------------------------------------------- CONFIG
  reg [31:0] cfg[0:(CFG_N)-1];
  reg [283:0] pcfg;
  reg [120:0] ocfg;
  reg [150:0] tcfg;
  always @* begin : loop_h_j_1
    integer h, j;
    pcfg[`WM_PLAN_CFG_BASE1] = 0; pcfg[`WM_PLAN_CFG_BASE2] = 0;
    for (h = 0; h < 8; h = h + 1) pcfg[`WM_PLAN_CFG_G_H(h)] = cfg[CFG_G_H + h][16:0];
    pcfg[`WM_PLAN_CFG_C_V] = cfg[CFG_C_V][15:0];
    pcfg[`WM_PLAN_CFG_R_MAX] = cfg[CFG_R_MAX];
    pcfg[`WM_PLAN_CFG_STD_INIT] = cfg[CFG_STD_INIT][15:0];
    pcfg[`WM_PLAN_CFG_STD_MIN] = cfg[CFG_STD_MIN][15:0];
    pcfg[`WM_PLAN_CFG_TAU_SHIFT] = cfg[CFG_TAU_SHIFT][3:0];
    for (j = 0; j < 5; j = j + 1) tcfg[`WM_TRAIN_CFG_G_K(j)] = cfg[CFG_G_K + j][16:0];
    tcfg[`WM_TRAIN_CFG_C1G] = cfg[CFG_C1G][16:0];
    tcfg[`WM_TRAIN_CFG_GN] = cfg[CFG_GN][16:0];
    tcfg[`WM_TRAIN_CFG_R_MAX] = cfg[CFG_R_MAX];
    ocfg[`WM_OPT_CFG_LR_M] = {cfg[CFG_LR_M + 1][20:0], cfg[CFG_LR_M]};
    ocfg[`WM_OPT_CFG_LR_E] = cfg[CFG_LR_E][11:0];
    ocfg[`WM_OPT_CFG_LW_M] = cfg[CFG_LW_M][15:0];
    ocfg[`WM_OPT_CFG_LW_E] = cfg[CFG_LW_E][EW-1:0];
    ocfg[`WM_OPT_CFG_CLIP_WM] = cfg[CFG_CLIP_WM][7:0];
    ocfg[`WM_OPT_CFG_CLIP_V] = cfg[CFG_CLIP_V][7:0];
  end

  // ---------------------------------------------------------------- microcoded core
  wire mc_sat;
  reg acc_sat;
  reg mc_start;
  wire mc_busy, mc_done, mc_err;
  reg mc_abort;
  wire mc_fi_pop, mc_fo_push, sg_we;
  reg [3:0] mc_op;
  reg [7:0] mc_a0;
  reg [15:0] mc_a1;
  wire [31:0] mc_fo_data;
  wire uw_we;
  reg [UA-1:0] uw_addr;
  wire [63:0] uw_data;
  wire [SA-1:0] sg_addr;
  wire sg_slot;
  // FSM state
  localparam [1:0] K_CORE = 2'd0, K_UCODE = 2'd1, K_BATCH = 2'd2;
  reg busy, done_f, ucode_ok, aborting;
  reg [1:0] kind;
  reg [7:0] cur_op, cur_a0;
  reg [3:0] err;
  reg [2:0] ist, ien;
  reg [1:0] full;                                  // stage slot holds a batch
  reg rx, rx_slot;                           // LOAD_BATCH receive engine
  reg [12:0] rx_cnt;
  reg [UA:0] ul_cnt;                                // microcode words left
  reg ul_half;
  reg [31:0] ul_lo;
  wm_mcore #(.UDEPTH(UDEPTH), .WDEPTH(WDEPTH), .LDEPTH(LDEPTH), .GDEPTH(GDEPTH), .SCR_T(SCR_T), .SDEPTH(SDEPTH)) u_mc (
    .clk(clk), .rst_n(rst_n), .cmd_start(mc_start), .cmd_op(mc_op), .cmd_arg0(mc_a0), .cmd_arg1(mc_a1),
    .abort(mc_abort), .seed(cfg[CFG_SEED]), .pl_cfg(pcfg), .op_cfg(ocfg), .tr_cfg(tcfg), .busy(mc_busy),
    .done(mc_done), .err(mc_err), .sat(mc_sat), .uw_we(uw_we), .uw_addr(uw_addr), .uw_data(uw_data),
    .fi_valid(fin_n != 0 && !rx && busy && kind == K_CORE), .fi_data(fin[fin_rp]), .fi_pop(mc_fi_pop),
    .fo_ready(fout_n < to_sFA_1(FDEPTH)), .fo_push(mc_fo_push), .fo_data(mc_fo_data),
    .sg_we(sg_we), .sg_slot(sg_slot), .sg_addr(sg_addr), .sg_data(fin[fin_rp]));

  // FIFO_IN consumers: receive engine, microcode loader, core DMA
  wire rx_pop, ul_pop;
  assign rx_pop  = rx && fin_n != 0;
  assign ul_pop  = busy && kind == K_UCODE && fin_n != 0 && !aborting;
  assign sg_we   = rx_pop;
  assign sg_slot = rx_slot;
  assign sg_addr = to_uSA(rx_cnt);
  assign uw_we   = ul_pop && ul_half;
  assign uw_data = {fin[fin_rp], ul_lo};
  assign fout_push = mc_fo_push;
  assign fout_wd   = mc_fo_data;

  // ---------------------------------------------------------------- AXI4-Lite
  wire wr_go, rd_go;
  reg [31:0] rd_val;
  assign wr_go = s_awvalid && s_wvalid && !s_bvalid && (s_awaddr != A_FI || fin_n < to_sFA_1(FDEPTH));
  assign rd_go = s_arvalid && !s_rvalid && (s_araddr != A_FO || fout_n != 0);
  assign s_awready = wr_go;
  assign s_arready = rd_go;
  assign s_wready  = wr_go;
  assign s_bresp   = 2'b00;
  assign s_rresp   = 2'b00;
  assign fin_push  = wr_go && s_awaddr == A_FI;
  assign fin_wd    = s_wdata;
  assign fin_pop   = rx_pop || ul_pop || mc_fi_pop;
  assign fout_pop  = rd_go && s_araddr == A_FO;
  assign irq       = |(ist & ien);
  always @* begin
    rd_val = 0;
    case (s_araddr)
      A_ID:   rd_val = 32'h574D_0002;
      A_INFO: rd_val = {4'd1, 8'd128, 4'd6, 8'd15, 8'd128};
      A_STAT: rd_val = {8'h00, cur_op, 3'h0, acc_sat, ucode_ok, rx, ~full, err, 2'b00, done_f, busy};
      A_IEN:  rd_val = to_u32(ien);
      A_IST:  rd_val = to_u32(ist);
      A_FIL:  rd_val = to_s32(FDEPTH) - to_u32(fin_n);
      A_FOL:  rd_val = to_u32(fout_n);
      A_FO:   rd_val = fout[fout_rp];
      default:
        if (s_araddr >= 12'h100 && s_araddr < to_u12(12'h100 + 4 * CFG_N)) rd_val = cfg[(to_s32(s_araddr) - 'h100) >> 2];
    endcase
  end
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin s_bvalid <= 1'b0; s_rvalid <= 1'b0; s_rdata <= 0; end
    else begin
      if (wr_go) s_bvalid <= 1'b1; else if (s_bready) s_bvalid <= 1'b0;
      if (rd_go) begin s_rvalid <= 1'b1; s_rdata <= rd_val; end else if (s_rready) s_rvalid <= 1'b0;
    end
  end

  // ---------------------------------------------------------------- command FSM
  wire cmd_wr, ctrl_wr;
  wire [7:0] c_op, c_a0;
  wire [15:0] c_a1;
  assign cmd_wr  = wr_go && s_awaddr == A_CMD;
  assign ctrl_wr = wr_go && s_awaddr == A_CTRL && s_wdata[1:0] != 0;
  assign c_op = s_wdata[7:0];
  assign c_a0 = s_wdata[15:8];
  assign c_a1 = s_wdata[31:16];
  function automatic uses_fifo(input [7:0] op);
    begin
      uses_fifo = op == 8'h02 || op == 8'h04 || op == 8'h0C || op == 8'h08;
    end
  endfunction
  // checks of a new command (other than LOAD_BATCH), in order of precedence
  reg [3:0] chk;
  always @* begin
    chk = E_OK;
    if (busy) chk = E_BUSY;
    else if (c_op == 8'h00 || c_op > 8'h0D) chk = E_OPC;
    else if (c_op == 8'h08 && c_a0 == 8'h60) chk = rx ? E_BUSY : ((c_a1 == 0 || to_u32(c_a1) > UDEPTH) ? E_LEN : E_OK);
    else if (!ucode_ok) chk = E_NRDY;
    else if (rx && uses_fifo(c_op)) chk = E_BUSY;
    else
      case (c_op)
        8'h03: chk = (c_a0 > 1) ? E_TGT : ((c_a1 != 64 && c_a1 != 128) ? E_LEN : E_OK);
        8'h06: chk = (c_a0 > 1) ? E_TGT : ((c_a1 < 8 || c_a1 > 16) ? E_LEN :
                     ((rx && rx_slot == c_a0[0]) ? E_BUSY : (!full[c_a0[0]] ? E_NRDY : E_OK)));
        8'h0A, 8'h0B: chk = (c_a0 > 3) ? E_TGT : E_OK;
        8'h0C: chk = (c_a0[3:0] == 0 || c_a0[3:0] > 8 || c_a1 == 0 || c_a1 > 64) ? E_LEN : E_OK;
        8'h0D: chk = (c_a1 == 0 || c_a1 > 49) ? E_LEN :
                     ((rx && rx_slot == c_a0[0]) ? E_BUSY : (!full[c_a0[0]] ? E_NRDY : E_OK));
        default: ;
      endcase
  end
  // LOAD_BATCH acceptance
  reg [3:0] chk_b;
  always @* begin
    chk_b = E_OK;
    if (c_a0 > 1) chk_b = E_TGT;
    else if (rx) chk_b = E_BUSY;
    else if (busy && (kind != K_CORE || uses_fifo(cur_op) || full[c_a0[0]] ||
                      ((cur_op == 8'h06 || cur_op == 8'h0D) && cur_a0[0] == c_a0[0]))) chk_b = E_BUSY;
  end

  assign flush = ctrl_wr;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin : loop_i_2
      integer i;
      busy <= 1'b0; done_f <= 1'b0; ucode_ok <= 1'b0; aborting <= 1'b0; err <= E_OK; ist <= 0; ien <= 0;
      full <= 0; rx <= 1'b0; mc_start <= 1'b0; acc_sat <= 1'b0; mc_abort <= 1'b0; cur_op <= 0; cur_a0 <= 0; kind <= K_CORE;
      for (i = 0; i < CFG_N; i = i + 1) cfg[i] <= CFG_RESET(i);
    end else begin
      mc_start <= 1'b0; mc_abort <= 1'b0;
      if (mc_sat) acc_sat <= 1'b1;
      // register writes
      if (wr_go && s_awaddr == A_IEN) ien <= s_wdata[2:0];
      if (wr_go && s_awaddr == A_IST) ist <= ist & ~s_wdata[2:0];
      if (wr_go && s_awaddr >= 12'h100 && s_awaddr < to_u12(12'h100 + 4 * CFG_N)) begin
        if (busy) begin err <= E_BUSY; ist[1] <= 1'b1; end
        else cfg[({20'b0, s_awaddr} - 'h100) >> 2] <= s_wdata;
      end
      // receive engine
      if (rx_pop) begin
        rx_cnt <= rx_cnt + 1'b1;
        if (rx_cnt == to_s13(BATCH_WORDS - 1)) begin
          rx <= 1'b0; full[rx_slot] <= 1'b1;
          if (busy && kind == K_BATCH) begin busy <= 1'b0; done_f <= 1'b1; ist[0] <= 1'b1; end
        end
      end
      // microcode loader
      if (ul_pop) begin
        ul_half <= !ul_half;
        if (!ul_half) ul_lo <= fin[fin_rp];
        else begin
          uw_addr <= uw_addr + 1'b1;
          ul_cnt <= ul_cnt - 1'b1;
          if (ul_cnt == 1) begin busy <= 1'b0; done_f <= 1'b1; ucode_ok <= 1'b1; ist[0] <= 1'b1; end
        end
      end
      // core command completion
      if (busy && kind == K_CORE && !aborting && mc_done) begin
        busy <= 1'b0;
        if (mc_err) begin err <= (cur_op == 8'h08 || cur_op == 8'h09) ? E_TGT : E_OPC; ist[1] <= 1'b1; end
        else begin
          done_f <= 1'b1; ist[0] <= 1'b1;
          if (cur_op == 8'h06) begin full[cur_a0[0]] <= 1'b0; ist[2] <= 1'b1; end
        end
      end
      if (aborting && !mc_busy) begin aborting <= 1'b0; busy <= 1'b0; end
      // new command
      if (cmd_wr) begin
        done_f <= 1'b0; err <= E_OK;
        if (c_op == 8'h05) begin
          if (chk_b != E_OK) begin err <= chk_b; ist[1] <= 1'b1; end
          else begin
            rx <= 1'b1; rx_slot <= c_a0[0]; rx_cnt <= 0; full[c_a0[0]] <= 1'b0;
            if (!busy) begin busy <= 1'b1; kind <= K_BATCH; cur_op <= c_op; cur_a0 <= c_a0; end
          end
        end else if (chk != E_OK) begin err <= chk; ist[1] <= 1'b1; end
        else begin
          busy <= 1'b1; cur_op <= c_op; cur_a0 <= c_a0;
          if (c_op == 8'h08 && c_a0 == 8'h60) begin
            kind <= K_UCODE; ucode_ok <= 1'b0; ul_cnt <= to_uUA_1(c_a1); ul_half <= 1'b0; uw_addr <= 0;
          end else begin
            kind <= K_CORE; mc_start <= 1'b1; mc_op <= c_op[3:0]; mc_a0 <= c_a0; mc_a1 <= c_a1;
          end
        end
      end
      // ABORT / SOFT_RESET: stop the command and the receive engine, flush both FIFOs
      if (ctrl_wr) begin
        rx <= 1'b0;
        if (busy) begin
          err <= E_ABRT; ist[1] <= 1'b1; done_f <= 1'b0;
          if (kind == K_CORE) begin mc_abort <= 1'b1; aborting <= 1'b1; end
          else busy <= 1'b0;
          if (kind == K_UCODE) ucode_ok <= 1'b0;
        end else if (rx) begin err <= E_ABRT; ist[1] <= 1'b1; end
        if (s_wdata[0]) begin
          full <= 0; ist <= 0; err <= E_OK; done_f <= 1'b0; acc_sat <= 1'b0;
        end
      end
    end
  end
endmodule
