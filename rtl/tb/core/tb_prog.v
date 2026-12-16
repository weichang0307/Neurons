`timescale 1ns/1ps
`include "tb_util.v"
// Runs a core program script (vectors/good/<prog>.hex or vectors/bad/<prog>.hex, +prog=<name>): loads memories, executes matrix (op 1) and
// elementwise (op 11) operations, checks lane-memory words, exponents and gradient blocks against the golden
// model. Script format: rtl/scripts/wmasm.py.
module tb_prog;
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  reg clk = 0, rst_n = 0, mxs = 0, ews = 0;
  wire busy, done;
  reg [95:0] keys;
  reg [254:0] mxd;
  reg [310:0] ewd;
  integer fd, ntest = 0, nerr = 0, op, cid = 0, cyc = 0, nop = 0, cyc_mx = 0, cyc_ew = 0;
  reg [8*128-1:0] prog;
  reg [8*1024-1:0] vec_path;
  always #5 clk = ~clk;
  integer nsat = 0;
  wire mx_sat;
  always @(posedge clk) if (mx_sat) nsat <= nsat + 1;

  wire [255:0] zw16 = 256'd0;
  wm_core #(.WDEPTH(16384), .LDEPTH(1024), .GDEPTH(16384), .SCR_T(32)) dut (
    .clk(clk), .rst_n(rst_n), .mx_start(mxs), .mx_desc(mxd), .ew_start(ews), .ew_desc(ewd), .keys(keys),
    .pl_start(1'b0), .pl_op(4'd0), .pl_addr(10'd0), .pl_addr2(10'd0), .pl_train(1'b0), .pl_nsamp(8'd0), .pl_cfg(284'd0), .use_texp(1'b0), .op_start(1'b0), .op_desc(95'd0), .keys4(keys), .op_cfg(121'd0), .tr_cfg(151'd0),
    .dma_start(1'b0), .dma_desc(110'd0), .arg0(8'd0), .arg1(16'd0), .abort(1'b0), .fi_valid(1'b0), .fi_data(32'd0),
    .fi_pop(), .fo_ready(1'b0), .fo_push(), .fo_data(), .st_re(), .st_slot(), .st_raddr(), .st_rdata(32'd0),
    .drw_we(), .drw_idx(), .drw_data(), .rr_idx(), .rr_data(32'd0), .rw_we(1'b0), .rw_idx(6'd0), .rw_data(32'd0),
    .ctr1_o(), .ctr2_o(), .nupd_o(), .ctr4_o(), .pw_o(),
    .busy(busy), .done(done), .sm_we(1'b0), .sm_lane(3'd0), .sm_addr(10'd0), .sm_wdata(zw16),
    .sx_we(1'b0), .sx_lane(3'd0), .sx_addr(10'd0), .sx_wdata(24'd0), .mx_sat(mx_sat));

  reg [31:0] f[0:63];
  reg signed [15:0] w16[0:15];
  reg signed [15:0] got_lane;
  reg [7:0] mname[0:2];
  initial begin mname[0] = "F"; mname[1] = "B"; mname[2] = "G"; end
  function automatic [8*16-1:0] ew_name(input [3:0] op_code);
    begin
      case (op_code)
        EW_COPY: ew_name = "EW_COPY";
        EW_ADD: ew_name = "EW_ADD";
        EW_MUL: ew_name = "EW_MUL";
        EW_MULOMZ: ew_name = "EW_MULOMZ";
        EW_MULDIFF: ew_name = "EW_MULDIFF";
        EW_MASK: ew_name = "EW_MASK";
        EW_CONCAT: ew_name = "EW_CONCAT";
        EW_GATES: ew_name = "EW_GATES";
        EW_GRUOUT: ew_name = "EW_GRUOUT";
        EW_NORM: ew_name = "EW_NORM";
        EW_BCAST: ew_name = "EW_BCAST";
        EW_ZNORM: ew_name = "EW_ZNORM";
        EW_MULDQ: ew_name = "EW_MULDQ";
        EW_RSUM: ew_name = "EW_RSUM";
        EW_VTD: ew_name = "EW_VTD";
        EW_HEADS: ew_name = "EW_HEADS";
        default: ew_name = "";
      endcase
    end
  endfunction

  task automatic read_n(input integer n);
    integer i;
    begin
      for (i = 0; i < n; i = i + 1) if ($fscanf(fd, "%h", f[i]) != 1) begin
        $display("FATAL: incomplete vector in %0s", prog);
        $finish;
      end
    end
  endtask
  task automatic read_w16;
    integer i;
    reg [15:0] t;
    begin
      for (i = 0; i < 16; i = i + 1) begin
        if ($fscanf(fd, "%h", t) != 1) begin $display("FATAL: incomplete word"); $finish; end
        w16[i] = t;
      end
    end
  endtask
  task automatic run(input is_mx);
    begin
      @(negedge clk);
      if (is_mx) mxs = 1; else ews = 1;
      @(negedge clk) begin mxs = 0; ews = 0; end
      cyc = 1;
      while (!done) begin @(negedge clk); cyc = cyc + 1; if (cyc > 500000) begin $display("FATAL: ", "timeout"); $finish; end end
      nop = nop + 1;
      if (is_mx) cyc_mx = cyc_mx + cyc; else cyc_ew = cyc_ew + cyc;
    end
  endtask

  initial begin : stimulus
    integer i, l, j, s;
    if (!$value$plusargs("prog=%s", prog)) prog = "mx_layers";
    if ($test$plusargs("bad")) $sformat(vec_path, "%0s/%0s.hex", `BAD_VEC, prog);
    else $sformat(vec_path, "%0s/%0s.hex", `VEC, prog);
    fd = $fopen(vec_path, "r");
    if (fd == 0) begin $display("FATAL: ", "cannot open %s", prog); $finish; end
    repeat (3) @(posedge clk);
    #1 rst_n = 1;  // drive after the reset edge, before the first falling edge
    while ($fscanf(fd, "%d", op) == 1) begin
      case (op)
        12: begin read_n(1); `CHECK("acc_sat", (nsat != 0) == f[0][0], ("case %0d: %0d saturating drains, exp %0d", cid, nsat, f[0][0])); nsat = 0; end
        10: begin read_n(4); cid = f[0]; $display("case %0d: %0d %0d %0d", f[0], f[1], f[2], f[3]); end
        6:  begin read_n(6); for (i = 0; i < 6; i = i + 1) keys[16*i +: 16] = f[i][15:0]; end
        2:  begin read_n(1); read_w16; for (j = 0; j < 16; j = j + 1) dut.u_mx.u_wmem.mem[j][f[0]] = w16[j]; end
        3:  begin read_n(2); read_w16;
                  for (l = 0; l < 16; l = l + 1) dut.u_lmem.mem[f[0]][f[1]][16*l +: 16] = w16[l]; end
        4:  begin read_n(3); dut.expf[24*(1024*f[0]+f[1]) +: 24] = f[2][EW-1:0]; end
        5:  begin read_n(2); read_w16; dut.u_mx.gm_e[f[0]] = f[1][EW-1:0];
                  for (l = 0; l < 16; l = l + 1) dut.u_mx.gm_m[f[0]][16*l +: 16] = w16[l]; end
        1:  begin
              read_n(22);
              mxd[`WM_MX_DESC_MODE] = f[0][1:0]; mxd[`WM_MX_DESC_M] = f[1]; mxd[`WM_MX_DESC_K] = f[2]; mxd[`WM_MX_DESC_NL] = f[3];
              mxd[`WM_MX_DESC_W_BASE] = f[4]; mxd[`WM_MX_DESC_W_E] = f[5]; mxd[`WM_MX_DESC_BIAS_EN] = f[6]; mxd[`WM_MX_DESC_B_BASE] = f[7]; mxd[`WM_MX_DESC_B_E] = f[8];
              mxd[`WM_MX_DESC_IN_ADDR] = f[9]; mxd[`WM_MX_DESC_D_ADDR] = f[10]; mxd[`WM_MX_DESC_OUT_ADDR] = f[11]; mxd[`WM_MX_DESC_OUT_B16] = f[12]; mxd[`WM_MX_DESC_STOCH] = f[13];
              mxd[`WM_MX_DESC_RNG_IDX0] = f[14]; mxd[`WM_MX_DESC_RNG_IDX1] = f[15]; mxd[`WM_MX_DESC_G_BASE] = f[16]; mxd[`WM_MX_DESC_GB_BASE] = f[17];
              mxd[`WM_MX_DESC_RELU] = f[18]; mxd[`WM_MX_DESC_NBAT] = f[19][4:0]; mxd[`WM_MX_DESC_XS] = f[20]; mxd[`WM_MX_DESC_DS] = f[21];
              run(1);
              $display("  %s %0dx%0d: %0d cycles", mname[f[0]], f[1], f[2], cyc);
            end
        11: begin
              read_n(33);
              ewd[`WM_EW_DESC_OP] = f[0][3:0]; ewd[`WM_EW_DESC_N] = f[1]; ewd[`WM_EW_DESC_NL] = f[2]; ewd[`WM_EW_DESC_RND] = f[3]; ewd[`WM_EW_DESC_B16] = f[4];
              ewd[`WM_EW_DESC_NEG] = f[5]; ewd[`WM_EW_DESC_EOFF] = f[6][7:0]; ewd[`WM_EW_DESC_NSRC] = f[7];
              for (s = 0; s < 6; s = s + 1) begin
                ewd[`WM_EW_DESC_SRC_ADDR(s)] = f[8 + 3*s]; ewd[`WM_EW_DESC_SRC_OFF(s)] = f[9 + 3*s][MX_DW:0]; ewd[`WM_EW_DESC_SRC_N(s)] = f[10 + 3*s];
              end
              for (s = 0; s < 6; s = s + 1) ewd[`WM_EW_DESC_DST_ADDR(s)] = f[26 + s];
              ewd[`WM_EW_DESC_RNG_IDX] = f[32];
              run(0);
              $display("  EW %0s n=%0d: %0d cycles", ew_name(ewd[`WM_EW_DESC_OP]), f[1], cyc);
            end
        7:  begin read_n(2); read_w16;
              for (l = 0; l < 16; l = l + 1) begin
                got_lane = $signed(dut.u_lmem.mem[f[0]][f[1]][16*l +: 16]);
                `CHECK("lmem", got_lane == w16[l],
                       ("case %0d lane %0d addr %0d el %0d: got %0d exp %0d", cid, f[0], f[1], l,
                                 got_lane, w16[l]))
              end
            end
        8:  begin read_n(3);
              `CHECK("exp", dut.expf[24*(1024*f[0]+f[1]) +: 24] == f[2][EW-1:0],
                     ("case %0d lane %0d slot %0d: got %0d exp %0d", cid, f[0], f[1], $signed(dut.expf[24*(1024*f[0]+f[1]) +: 24]),
                               $signed(f[2][EW-1:0])))
            end
        9:  begin read_n(2); read_w16;
              `CHECK("gexp", dut.u_mx.gm_e[f[0]] == f[1][EW-1:0],
                     ("case %0d block %0d: exp got %0d exp %0d", cid, f[0], dut.u_mx.gm_e[f[0]],
                               $signed(f[1][EW-1:0])))
              for (l = 0; l < 16; l = l + 1)
                `CHECK("gbuf", dut.u_mx.gm_m[f[0]][16*l +: 16] == w16[l],
                       ("case %0d block %0d el %0d: got %0d exp %0d", cid, f[0], l, $signed(dut.u_mx.gm_m[f[0]][16*l +: 16]),
                                 w16[l]))
            end
        default: begin $display("FATAL: ", "bad op %0d", op); $finish; end
      endcase
    end
    $display("%0d operations: matrix %0d cycles, elementwise %0d cycles", nop, cyc_mx, cyc_ew);
    `REPORT(prog)
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("tb_prog.vcd");
    $dumpvars(1, tb_prog);
  end
`endif
endmodule
