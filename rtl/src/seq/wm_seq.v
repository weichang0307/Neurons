// Microcode sequencer (spec 6.3). A command starts the program whose entry address is in store word cmd_op.
// Macro-ops run one at a time: MX and 24 load their descriptor (4 or 6 words) from the store, apply the
// loop-index address patches and the stream-3 draw counter, start the unit and wait for its done.
module wm_seq
#(
  parameter integer UDEPTH = 4096
) (
  input wire clk,
  input wire rst_n,
  input wire cmd_start,
  input wire [3:0] cmd_op,
  input wire [7:0] cmd_arg0,
  input wire [15:0] cmd_arg1,
  input wire abort,         // stop at once (the running unit finishes its operation)
  output wire busy,
  output reg done,
  output reg err,           // entry 0 (unsupported opcode / target) or unknown instruction; sticky
  // microcode store write port (LOAD 0x60)
  input wire uw_we,
  input wire [$clog2(UDEPTH)-1:0] uw_addr,
  input wire [63:0] uw_data,
  // core
  output reg mx_start,
  output reg [254:0] mx_desc,
  output reg ew_start,
  output reg [310:0] ew_desc,
  input wire unit_done,
  output reg pl_start,
  output reg op_start,
  output reg [94:0] op_desc,
  output reg dma_start,
  output reg [109:0] dma_desc,
  output reg sys_start,
  output reg [3:0] sys_op,
  // SETM lane-memory writes (only while every unit is idle)
  output reg sm_we,
  output reg [2:0] sm_lane,
  output reg [10-1:0] sm_addr,
  output reg [255:0] sm_wdata,
  // stream-3 counter as a system register
  input wire rw_we,
  input wire [5:0] rw_idx,
  input wire [31:0] rw_data,
  output wire [31:0] ctr3,
  output reg [3:0] pl_op,
  output reg [10-1:0] pl_addr,
  output reg [10-1:0] pl_addr2,
  output reg ex_we,
  output reg [2:0] ex_lane,
  output reg [10-1:0] ex_addr,
  output reg signed [24-1:0] ex_wdata
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE

  localparam integer UA = $clog2(UDEPTH);
  // Explicit width and signedness of intermediate results.
  function automatic signed [31:0] to_s32(input signed [31:0] value);
    to_s32 = value;
  endfunction
  function automatic signed [9:0] to_s10(input signed [9:0] value);
    to_s10 = value;
  endfunction
  function automatic signed [13:0] to_s14(input signed [13:0] value);
    to_s14 = value;
  endfunction
  function automatic signed [14:0] to_s15(input signed [14:0] value);
    to_s15 = value;
  endfunction
  function automatic signed [3:0] to_s4(input signed [3:0] value);
    to_s4 = value;
  endfunction
  function automatic signed [UA-1:0] to_sUA(input signed [UA-1:0] value);
    to_sUA = value;
  endfunction
  function automatic [UA-1:0] to_uUA(input [UA-1:0] value);
    to_uUA = value;
  endfunction
  function automatic signed [4:0] to_s5(input signed [4:0] value);
    to_s5 = value;
  endfunction
  function automatic [15:0] to_u16(input [15:0] value);
    to_u16 = value;
  endfunction
  function automatic [1:0] to_u2(input [1:0] value);
    to_u2 = value;
  endfunction
  function automatic [31:0] to_u32(input [31:0] value);
    to_u32 = value;
  endfunction
  function automatic signed [2:0] to_s3(input signed [2:0] value);
    to_s3 = value;
  endfunction
  function automatic signed [5:0] to_s6(input signed [5:0] value);
    to_s6 = value;
  endfunction

  localparam [3:0] S_IDLE = 4'd0, S_ENT = 4'd1, S_ENT2 = 4'd2, S_FETCH = 4'd3, S_LATCH = 4'd4,
                     S_DEC = 4'd5, S_DLD = 4'd6, S_ISSUE = 4'd7, S_WAIT = 4'd8, S_SETEXP = 4'd9;

`ifdef WM_SRAM_MACRO
  reg [UA-1:0] ra;
  wire [63:0] uq;
  wm_sram #(.DEPTH(UDEPTH), .W(64)) u_um (
    .clk(clk), .re(1'b1), .raddr(ra), .rdata(uq), .we(uw_we), .waddr(uw_addr), .wdata(uw_data));
`else
  reg [63:0] um[0:(UDEPTH)-1];           // microcode store (SRAM; loaded by LOAD 0x60, here by the testbench)
  reg [UA-1:0] ra;
  reg [63:0] uq;
  always @(posedge clk) begin
    uq <= um[ra];
    if (uw_we) um[uw_addr] <= uw_data;
  end
`endif

  reg [3:0] st;
  reg [UA-1:0] pc;
  reg [63:0] ir;
  reg [63:0] dbuf[0:5];
  reg [2:0] dcnt;
  reg [15:0] idx[0:3];
  reg [UA-1:0] ls_pc[0:3];
  reg [15:0] ls_cnt[0:3];
  reg [1:0] ls_reg[0:3];
  reg [2:0] lsp;
  reg [31:0] ctr[0:1];
  reg [2:0] xl;
  reg [7:0] arg0;
  reg [15:0] arg1;
  assign ctr3 = ctr[0];

  wire [5:0] op;
  wire [UA-1:0] daddr;
  assign op    = ir[63:58];
  assign daddr = ir[57:46];
  assign busy  = (st != S_IDLE);

  // descriptor decode with patches
  reg [383:0] dflat;
  reg [254:0] mxp;
  reg [310:0] ewp;
  always @* begin : loop_i_pi_1
    integer i, pi;
    for (i = 0; i < 6; i = i + 1) dflat[64*i +: 64] = dbuf[i];
    mxp = dflat[255-1:0];
    ewp = dflat[311-1:0];
    mxp[`WM_MX_DESC_RNG_IDX0] = mxp[`WM_MX_DESC_RNG_IDX0] + ctr[0];
    mxp[`WM_MX_DESC_RNG_IDX1] = mxp[`WM_MX_DESC_RNG_IDX1] + ctr[0];
    ewp[`WM_EW_DESC_RNG_IDX]  = ewp[`WM_EW_DESC_RNG_IDX] + ctr[0];
    for (pi = 0; pi < 3; pi = pi + 1) begin : loop_s_2
      integer s;
      reg [14:0] pf;
      reg [3:0] fid;
      reg signed [31:0] delta;
      pf    = ir[45 - 15*pi -: 15];
      fid   = pf[12:9];
      delta = to_s32($signed({1'b0, idx[pf[14:13]]})) * to_s32($signed(pf[8:0]));
      if (op == UOP_MX)
        case (fid)
          4'd1: mxp[`WM_MX_DESC_IN_ADDR]  = mxp[`WM_MX_DESC_IN_ADDR]  + to_s10(delta);
          4'd2: mxp[`WM_MX_DESC_D_ADDR]   = mxp[`WM_MX_DESC_D_ADDR]   + to_s10(delta);
          4'd3: mxp[`WM_MX_DESC_OUT_ADDR] = mxp[`WM_MX_DESC_OUT_ADDR] + to_s10(delta);
          4'd4: mxp[`WM_MX_DESC_W_BASE]   = mxp[`WM_MX_DESC_W_BASE]   + to_s14(delta);
          4'd5: mxp[`WM_MX_DESC_G_BASE]   = mxp[`WM_MX_DESC_G_BASE]   + to_s15(delta);
          4'd6: mxp[`WM_MX_DESC_GB_BASE]  = mxp[`WM_MX_DESC_GB_BASE]  + to_s15(delta);
          default: ;
        endcase
      else
        for (s = 0; s < 6; s = s + 1) begin
          if (fid == to_s4(1 + s) || fid == 4'd13) ewp[`WM_EW_DESC_SRC_ADDR(s)] = ewp[`WM_EW_DESC_SRC_ADDR(s)] + to_s10(delta);
          if (fid == to_s4(7 + s)) ewp[`WM_EW_DESC_DST_ADDR(s)] = ewp[`WM_EW_DESC_DST_ADDR(s)] + to_s10(delta);
        end
    end
  end

  always @* begin : loop_l_3
    integer l;
    case (st)
      S_ENT:   ra = (cmd_op == 4'h8 || cmd_op == 4'h9) ? to_sUA(16 + 2 * to_s32(cmd_arg0) + to_s32(cmd_op == 4'h9)) : to_uUA(cmd_op);
      S_FETCH: ra = pc;
      S_DEC:   ra = daddr;
      S_DLD:   ra = daddr + to_uUA(dcnt) + 1'b1;
      default: ra = pc;
    endcase
    ex_we    = (st == S_SETEXP) && ir[50 + xl] && op == UOP_SETEXP;
    sm_we    = (st == S_SETEXP) && ir[50 + xl] && op == UOP_SETM;
    sm_lane  = xl;
    sm_addr  = ir[49:40];
    for (l = 0; l < 16; l = l + 1) sm_wdata[16*l +: 16] = (to_s5(l) < ir[36:32]) ? $signed(ir[15:0]) : 16'sd0;
    sys_op   = ir[57:54];
    pl_op    = ir[57:54];
    pl_addr  = ir[53:44];
    pl_addr2 = ir[43:34];
    ex_lane  = xl;
    ex_addr  = ir[49:40];
    ex_wdata = ir[23:0];
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0; err <= 1'b0; mx_start <= 1'b0; ew_start <= 1'b0; pl_start <= 1'b0; op_start <= 1'b0; lsp <= 0;
      dma_start <= 1'b0; sys_start <= 1'b0;
      ctr[0] <= 0; ctr[1] <= 0;
    end else begin
      done <= 1'b0; mx_start <= 1'b0; ew_start <= 1'b0; pl_start <= 1'b0; op_start <= 1'b0;
      dma_start <= 1'b0; sys_start <= 1'b0;
      case (st)
        S_IDLE:  if (cmd_start) begin arg0 <= cmd_arg0; arg1 <= cmd_arg1; err <= 1'b0; lsp <= 0; st <= S_ENT; end
        S_ENT:   st <= S_ENT2;                                      // entry word read in flight
        S_ENT2:  if (uq[UA-1:0] == 0) begin err <= 1'b1; done <= 1'b1; st <= S_IDLE; end
                 else begin pc <= uq[UA-1:0]; st <= S_FETCH; end
        S_FETCH: st <= S_LATCH;                                     // instruction read in flight
        S_LATCH: begin ir <= uq; st <= S_DEC; end
        S_DEC:
          case (op)
            UOP_END:     begin st <= S_IDLE; done <= 1'b1; end
            UOP_NOP:     begin pc <= pc + 1'b1; st <= S_FETCH; end
            UOP_MX, UOP_EW, UOP_OPT, UOP_DMA: begin dcnt <= 0; st <= S_DLD; end      // descriptor word 0 read issued
            UOP_LOOP: begin : calc_4
              reg [15:0] cnt;
              cnt = ir[39] ? to_u16(arg1 >> 3) : (ir[38] ? ir[57:42] + arg1 : (ir[37] ? ir[57:42] - arg1 :
                    (ir[36] ? to_u16(arg0[ir[34:32]] ^ ir[35]) : ir[57:42])));
              if (cnt == 0) pc <= ir[UA-1:0] + 1'b1;                // skip the body
              else begin
                ls_pc[to_u2(lsp)] <= pc + 1'b1; ls_reg[to_u2(lsp)] <= ir[41:40]; ls_cnt[to_u2(lsp)] <= cnt;
                idx[ir[41:40]] <= 0; lsp <= lsp + 1'b1;
                pc <= pc + 1'b1;
              end
              st <= S_FETCH;
            end
            UOP_ENDLOOP: begin
              if (idx[ls_reg[to_u2(lsp - 1'b1)]] + 1'b1 < ls_cnt[to_u2(lsp - 1'b1)]) begin
                idx[ls_reg[to_u2(lsp - 1'b1)]] <= idx[ls_reg[to_u2(lsp - 1'b1)]] + 1'b1; pc <= ls_pc[to_u2(lsp - 1'b1)];
              end else begin
                lsp <= lsp - 1'b1; pc <= pc + 1'b1;
              end
              st <= S_FETCH;
            end
            UOP_RNGADV:  begin ctr[ir[57]] <= ctr[ir[57]] + ir[31:0]; pc <= pc + 1'b1; st <= S_FETCH; end
            UOP_SETIDX:  begin idx[ir[57:56]] <= ir[55] ? to_u16(to_u32(arg0) * to_u32(ir[15:0])) : ir[15:0];
                               pc <= pc + 1'b1; st <= S_FETCH; end
            UOP_IDXADD:  begin idx[ir[57:56]] <= idx[ir[57:56]] + ir[15:0]; pc <= pc + 1'b1; st <= S_FETCH; end
            UOP_SETEXP, UOP_SETM: begin xl <= 0; st <= S_SETEXP; end
            UOP_PL:      begin pl_start <= 1'b1; st <= S_WAIT; end
            UOP_SYS:     begin sys_start <= 1'b1; st <= S_WAIT; end
            default:     begin err <= 1'b1; done <= 1'b1; st <= S_IDLE; end
          endcase
        default: ;
      endcase
      if (st == S_DLD) begin
        dbuf[dcnt] <= uq;
        if (dcnt == to_s3((op == UOP_MX ? MX_DWORDS : (op == UOP_OPT || op == UOP_DMA ? DMA_DWORDS : EW_DWORDS)) - 1))
          st <= S_ISSUE;
        else dcnt <= dcnt + 1'b1;
      end
      if (st == S_ISSUE) begin
        if (op == UOP_MX) begin mx_desc <= mxp; mx_start <= 1'b1; end
        else if (op == UOP_OPT) begin op_desc <= dflat[95-1:0]; op_start <= 1'b1; end
        else if (op == UOP_DMA) begin dma_desc <= dflat[110-1:0]; dma_start <= 1'b1; end
        else              begin ew_desc <= ewp; ew_start <= 1'b1; end
        st <= S_WAIT;
      end
      if (st == S_WAIT && unit_done) begin pc <= pc + 1'b1; st <= S_FETCH; end
      if (st == S_SETEXP) begin
        xl <= xl + 1'b1;
        if (xl == 3'd7) begin pc <= pc + 1'b1; st <= S_FETCH; end
      end
      if (rw_we && rw_idx == to_s6(SR_CTR3)) ctr[0] <= rw_data;
      if (abort) begin st <= S_IDLE; lsp <= 0; end
    end
  end
endmodule
