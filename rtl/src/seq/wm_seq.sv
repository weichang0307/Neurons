// Microcode sequencer (spec 6.3). A command starts the program whose entry address is in store word cmd_op.
// Macro-ops run one at a time: MX and EW load their descriptor (4 or 6 words) from the store, apply the
// loop-index address patches and the stream-3 draw counter, start the unit and wait for its done.
module wm_seq
  import wm_pkg::*;
#(
  parameter int UDEPTH = 4096
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        cmd_start,
  input  logic [3:0]  cmd_op,
  input  logic [7:0]  cmd_arg0,
  input  logic [15:0] cmd_arg1,
  input  logic        abort,         // stop at once (the running unit finishes its operation)
  output logic        busy,
  output logic        done,
  output logic        err,           // entry 0 (unsupported opcode / target) or unknown instruction; sticky
  // microcode store write port (LOAD 0x60)
  input  logic        uw_we,
  input  logic [$clog2(UDEPTH)-1:0] uw_addr,
  input  logic [63:0] uw_data,
  // core
  output logic        mx_start,
  output mx_desc_t    mx_desc,
  output logic        ew_start,
  output ew_desc_t    ew_desc,
  input  logic        unit_done,
  output logic        pl_start,
  output logic        op_start,
  output opt_desc_t   op_desc,
  output logic        dma_start,
  output dma_desc_t   dma_desc,
  output logic        sys_start,
  output logic [3:0]  sys_op,
  // SETM lane-memory writes (only while every unit is idle)
  output logic        sm_we,
  output logic [2:0]  sm_lane,
  output logic [MX_LAW-1:0] sm_addr,
  output logic signed [15:0] sm_wdata [16],
  // stream-3 counter as a system register
  input  logic        rw_we,
  input  logic [5:0]  rw_idx,
  input  logic [31:0] rw_data,
  output logic [31:0] ctr3,
  output logic [3:0]  pl_op,
  output logic [MX_LAW-1:0] pl_addr,
  output logic [MX_LAW-1:0] pl_addr2,
  output logic        ex_we,
  output logic [2:0]  ex_lane,
  output logic [MX_LAW-1:0] ex_addr,
  output logic signed [EW-1:0] ex_wdata
);
  localparam int UA = $clog2(UDEPTH);
  typedef enum logic [3:0] {S_IDLE, S_ENT, S_ENT2, S_FETCH, S_LATCH, S_DEC, S_DLD, S_ISSUE, S_WAIT, S_SETEXP} st_e;

  logic [63:0]   um [UDEPTH];           // microcode store (SRAM; loaded by LOAD 0x60, here by the testbench)
  logic [UA-1:0] ra;
  logic [63:0]   uq;
  always_ff @(posedge clk) begin
    uq <= um[ra];
    if (uw_we) um[uw_addr] <= uw_data;
  end

  st_e           st;
  logic [UA-1:0] pc;
  logic [63:0]   ir;
  logic [63:0]   dbuf [6];
  logic [2:0]    dcnt;
  logic [15:0]   idx [4];
  logic [UA-1:0] ls_pc  [4];
  logic [15:0]   ls_cnt [4];
  logic [1:0]    ls_reg [4];
  logic [2:0]    lsp;
  logic [31:0]   ctr [2];
  logic [2:0]    xl;
  logic [7:0]    arg0;
  logic [15:0]   arg1;
  assign ctr3 = ctr[0];

  uop_e          op;
  logic [UA-1:0] daddr;
  assign op    = uop_e'(ir[63:58]);
  assign daddr = ir[57:46];
  assign busy  = (st != S_IDLE);

  // descriptor decode with patches
  logic [383:0] dflat;
  mx_desc_t     mxp;
  ew_desc_t     ewp;
  always_comb begin
    for (int i = 0; i < 6; i++) dflat[64*i +: 64] = dbuf[i];
    mxp = mx_desc_t'(dflat[$bits(mx_desc_t)-1:0]);
    ewp = ew_desc_t'(dflat[$bits(ew_desc_t)-1:0]);
    mxp.rng_idx0 = mxp.rng_idx0 + ctr[0];
    mxp.rng_idx1 = mxp.rng_idx1 + ctr[0];
    ewp.rng_idx  = ewp.rng_idx + ctr[0];
    for (int pi = 0; pi < 3; pi++) begin
      logic [14:0] pf;
      logic [3:0]  fid;
      logic signed [31:0] delta;
      pf    = ir[45 - 15*pi -: 15];
      fid   = pf[12:9];
      delta = 32'(signed'({1'b0, idx[pf[14:13]]})) * 32'(signed'(pf[8:0]));
      if (op == UOP_MX)
        unique case (fid)
          4'd1: mxp.in_addr  = mxp.in_addr  + MX_LAW'(delta);
          4'd2: mxp.d_addr   = mxp.d_addr   + MX_LAW'(delta);
          4'd3: mxp.out_addr = mxp.out_addr + MX_LAW'(delta);
          4'd4: mxp.w_base   = mxp.w_base   + MX_WAW'(delta);
          4'd5: mxp.g_base   = mxp.g_base   + MX_GAW'(delta);
          4'd6: mxp.gb_base  = mxp.gb_base  + MX_GAW'(delta);
          default: ;
        endcase
      else
        for (int s = 0; s < 6; s++) begin
          if (fid == 4'(1 + s) || fid == 4'd13) ewp.src[s].addr = ewp.src[s].addr + MX_LAW'(delta);
          if (fid == 4'(7 + s)) ewp.dst[s].addr = ewp.dst[s].addr + MX_LAW'(delta);
        end
    end
  end

  always_comb begin
    unique case (st)
      S_ENT:   ra = (cmd_op == 4'h8 || cmd_op == 4'h9) ? UA'(16 + 2 * int'(cmd_arg0) + int'(cmd_op == 4'h9)) : UA'(cmd_op);
      S_FETCH: ra = pc;
      S_DEC:   ra = daddr;
      S_DLD:   ra = daddr + UA'(dcnt) + 1'b1;
      default: ra = pc;
    endcase
    ex_we    = (st == S_SETEXP) && ir[50 + xl] && op == UOP_SETEXP;
    sm_we    = (st == S_SETEXP) && ir[50 + xl] && op == UOP_SETM;
    sm_lane  = xl;
    sm_addr  = ir[49:40];
    for (int l = 0; l < 16; l++) sm_wdata[l] = (5'(l) < ir[36:32]) ? signed'(ir[15:0]) : 16'sd0;
    sys_op   = ir[57:54];
    pl_op    = ir[57:54];
    pl_addr  = ir[53:44];
    pl_addr2 = ir[43:34];
    ex_lane  = xl;
    ex_addr  = ir[49:40];
    ex_wdata = ir[23:0];
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0; err <= 1'b0; mx_start <= 1'b0; ew_start <= 1'b0; pl_start <= 1'b0; op_start <= 1'b0; lsp <= '0;
      dma_start <= 1'b0; sys_start <= 1'b0;
      ctr[0] <= '0; ctr[1] <= '0;
    end else begin
      done <= 1'b0; mx_start <= 1'b0; ew_start <= 1'b0; pl_start <= 1'b0; op_start <= 1'b0;
      dma_start <= 1'b0; sys_start <= 1'b0;
      unique case (st)
        S_IDLE:  if (cmd_start) begin arg0 <= cmd_arg0; arg1 <= cmd_arg1; err <= 1'b0; lsp <= '0; st <= S_ENT; end
        S_ENT:   st <= S_ENT2;                                      // entry word read in flight
        S_ENT2:  if (uq[UA-1:0] == '0) begin err <= 1'b1; done <= 1'b1; st <= S_IDLE; end
                 else begin pc <= uq[UA-1:0]; st <= S_FETCH; end
        S_FETCH: st <= S_LATCH;                                     // instruction read in flight
        S_LATCH: begin ir <= uq; st <= S_DEC; end
        S_DEC:
          unique case (op)
            UOP_END:     begin st <= S_IDLE; done <= 1'b1; end
            UOP_NOP:     begin pc <= pc + 1'b1; st <= S_FETCH; end
            UOP_MX, UOP_EW, UOP_OPT, UOP_DMA: begin dcnt <= '0; st <= S_DLD; end      // descriptor word 0 read issued
            UOP_LOOP: begin
              logic [15:0] cnt;
              cnt = ir[39] ? 16'(arg1 >> 3) : (ir[38] ? ir[57:42] + arg1 : (ir[37] ? ir[57:42] - arg1 :
                    (ir[36] ? 16'(arg0[ir[34:32]] ^ ir[35]) : ir[57:42])));
              if (cnt == 0) pc <= ir[UA-1:0] + 1'b1;                // skip the body
              else begin
                ls_pc[2'(lsp)] <= pc + 1'b1; ls_reg[2'(lsp)] <= ir[41:40]; ls_cnt[2'(lsp)] <= cnt;
                idx[ir[41:40]] <= '0; lsp <= lsp + 1'b1;
                pc <= pc + 1'b1;
              end
              st <= S_FETCH;
            end
            UOP_ENDLOOP: begin
              if (idx[ls_reg[2'(lsp - 1'b1)]] + 1'b1 < ls_cnt[2'(lsp - 1'b1)]) begin
                idx[ls_reg[2'(lsp - 1'b1)]] <= idx[ls_reg[2'(lsp - 1'b1)]] + 1'b1; pc <= ls_pc[2'(lsp - 1'b1)];
              end else begin
                lsp <= lsp - 1'b1; pc <= pc + 1'b1;
              end
              st <= S_FETCH;
            end
            UOP_RNGADV:  begin ctr[ir[57]] <= ctr[ir[57]] + ir[31:0]; pc <= pc + 1'b1; st <= S_FETCH; end
            UOP_SETIDX:  begin idx[ir[57:56]] <= ir[55] ? 16'(32'(arg0) * 32'(ir[15:0])) : ir[15:0];
                               pc <= pc + 1'b1; st <= S_FETCH; end
            UOP_IDXADD:  begin idx[ir[57:56]] <= idx[ir[57:56]] + ir[15:0]; pc <= pc + 1'b1; st <= S_FETCH; end
            UOP_SETEXP, UOP_SETM: begin xl <= '0; st <= S_SETEXP; end
            UOP_PL:      begin pl_start <= 1'b1; st <= S_WAIT; end
            UOP_SYS:     begin sys_start <= 1'b1; st <= S_WAIT; end
            default:     begin err <= 1'b1; done <= 1'b1; st <= S_IDLE; end
          endcase
        default: ;
      endcase
      if (st == S_DLD) begin
        dbuf[dcnt] <= uq;
        if (dcnt == 3'((op == UOP_MX ? MX_DWORDS : (op == UOP_OPT || op == UOP_DMA ? DMA_DWORDS : EW_DWORDS)) - 1))
          st <= S_ISSUE;
        else dcnt <= dcnt + 1'b1;
      end
      if (st == S_ISSUE) begin
        if (op == UOP_MX) begin mx_desc <= mxp; mx_start <= 1'b1; end
        else if (op == UOP_OPT) begin op_desc <= opt_desc_t'(dflat[$bits(opt_desc_t)-1:0]); op_start <= 1'b1; end
        else if (op == UOP_DMA) begin dma_desc <= dma_desc_t'(dflat[$bits(dma_desc_t)-1:0]); dma_start <= 1'b1; end
        else              begin ew_desc <= ewp; ew_start <= 1'b1; end
        st <= S_WAIT;
      end
      if (st == S_WAIT && unit_done) begin pc <= pc + 1'b1; st <= S_FETCH; end
      if (st == S_SETEXP) begin
        xl <= xl + 1'b1;
        if (xl == 3'd7) begin pc <= pc + 1'b1; st <= S_FETCH; end
      end
      if (rw_we && rw_idx == 6'(SR_CTR3)) ctr[0] <= rw_data;
      if (abort) begin st <= S_IDLE; lsp <= '0; end
    end
  end
endmodule
