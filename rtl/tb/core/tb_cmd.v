`timescale 1ns/1ps
`include "tb_util.v"
// Command-level test of the microcoded core (wm_mcore): loads the microcode image (op 12) and memories, issues
// commands (op 13) that run stored programs, checks results against the golden model (+prog=<name>).
module tb_cmd;
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  reg clk = 0, rst_n = 0, cs = 0;
  wire busy, done, err;
  reg [3:0] cop;
  reg [7:0] ca0 = 0;
  reg [15:0] ca1 = 0;
  // FIFO models: FIFO_IN fed by the script (op 34), FIFO_OUT compared with the script (op 35)
  reg [31:0] fq_mem[0:65535];
  // Verilog FIFO for the command testbench. Keep the same push/pop order.
  reg [31:0] fq_out[0:1048575];
  integer out_rd = 0, out_wr = 0;
  reg [31:0] w;
  integer fq_rd = 0, fq_wr = 0;
  wire fi_pop, fo_push;
  reg sg_we = 0, sg_slot = 0;
  wire [31:0] fo_data;
  reg [31:0] sg_data;
  reg [12:0] sg_addr;
  reg [283:0] pcfg;
  reg [120:0] ocfg;
  reg [150:0] tcfg;
  reg [15:0] keys4[0:5];
  reg [255:0] aw;
  reg uw_we = 0;
  reg [11:0] uw_addr;
  reg [63:0] uw_data;
  reg [95:0] keys;
  integer fd, ntest = 0, nerr = 0, op, cid = 0, cyc = 0, nop = 0, cyc_mx = 0, cyc_ew = 0, nw;
  reg [8*128-1:0] prog;
  reg [8*1024-1:0] vec_path;
  always #5 clk = ~clk;

  wm_mcore #(.UDEPTH(4096), .WDEPTH(16384), .LDEPTH(1024), .GDEPTH(16384), .SCR_T(32)) dut (
    .clk(clk), .rst_n(rst_n), .cmd_start(cs), .cmd_op(cop), .cmd_arg0(ca0), .cmd_arg1(ca1), .abort(1'b0),
    .seed(32'd0), .pl_cfg(pcfg), .op_cfg(ocfg), .tr_cfg(tcfg), .busy(busy), .done(done), .err(err), .sat(),
    .uw_we(uw_we), .uw_addr(uw_addr), .uw_data(uw_data),
    .fi_valid(fq_rd != fq_wr), .fi_data(fq_mem[fq_rd[15:0]]), .fi_pop(fi_pop),
    .fo_ready(1'b1), .fo_push(fo_push), .fo_data(fo_data),
    .sg_we(sg_we), .sg_slot(sg_slot), .sg_addr(sg_addr), .sg_data(sg_data));
  always @(posedge clk) begin
    if (fi_pop) fq_rd <= fq_rd + 1;
    if (fo_push) begin
      if (out_wr - out_rd >= 1048576) begin $display("FATAL: FIFO_OUT overflow"); $finish; end
      fq_out[out_wr[19:0]] = fo_data;
      out_wr = out_wr + 1;
    end
  end

  reg [31:0] f[0:63];
  reg signed [15:0] w16[0:15];
  reg signed [15:0] got_lane;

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
  task automatic command(input [3:0] op_, input [7:0] a0, input [15:0] a1);
    begin
      @(negedge clk) begin cs = 1; cop = op_; ca0 = a0; ca1 = a1; end
      @(negedge clk) cs = 0;
      cyc = 1;
      while (!done) begin @(negedge clk); cyc = cyc + 1; if (cyc > 50000000) begin $display("FATAL: ", "timeout"); $finish; end end
      if (err) $display("  command %0h: microcode error", op_);
      nop = nop + 1;
      cyc_mx = cyc_mx + cyc;
    end
  endtask

  initial begin : stimulus
    integer i, l, j, p, h;
    if (!$value$plusargs("prog=%s", prog)) prog = "seq_loop";
    if ($test$plusargs("bad")) $sformat(vec_path, "%0s/%0s.hex", `BAD_VEC, prog);
    else $sformat(vec_path, "%0s/%0s.hex", `VEC, prog);
    fd = $fopen(vec_path, "r");
    if (fd == 0) begin $display("FATAL: ", "cannot open %s", prog); $finish; end
    repeat (3) @(posedge clk);
    #1 rst_n = 1;  // drive after the reset edge, before the first falling edge
    while ($fscanf(fd, "%d", op) == 1) begin
      case (op)
        10: begin read_n(4); cid = f[0]; $display("case %0d: %0d %0d %0d", f[0], f[1], f[2], f[3]); end
        6:  begin read_n(6); for (i = 0; i < 6; i = i + 1) dut.k3[16*i +: 16] = f[i][15:0]; end
        2:  begin read_n(1); read_w16; for (j = 0; j < 16; j = j + 1) dut.u_core.u_mx.u_wmem.mem[j][f[0]] = w16[j]; end
        3:  begin read_n(2); read_w16;
                  for (l = 0; l < 16; l = l + 1) dut.u_core.u_lmem.mem[f[0]][f[1]][16*l +: 16] = w16[l]; end
        4:  begin read_n(3); dut.u_core.expf[24*(1024*f[0]+f[1]) +: 24] = f[2][EW-1:0]; end
        5:  begin read_n(2); read_w16; dut.u_core.u_mx.gm_e[f[0]] = f[1][EW-1:0];
                  for (l = 0; l < 16; l = l + 1) dut.u_core.u_mx.gm_m[f[0]][16*l +: 16] = w16[l]; end
        12: begin read_n(3); @(negedge clk) begin uw_we = 1; uw_addr = f[0][11:0]; uw_data = {f[1], f[2]}; end
                  @(negedge clk) uw_we = 0; end
        14: begin read_n(15); dut.rbase[0] = f[0]; dut.rbase[1] = f[1];
                  for (h = 0; h < 8; h = h + 1) pcfg[`WM_PLAN_CFG_G_H(h)] = f[2 + h][16:0];
                  pcfg[`WM_PLAN_CFG_C_V] = f[10][15:0]; pcfg[`WM_PLAN_CFG_R_MAX] = f[11]; pcfg[`WM_PLAN_CFG_STD_INIT] = f[12][15:0]; pcfg[`WM_PLAN_CFG_STD_MIN] = f[13][15:0];
                  pcfg[`WM_PLAN_CFG_TAU_SHIFT] = f[14][3:0]; end
        15: begin read_n(50); dut.u_core.u_pl.ctr1 = f[0]; dut.u_core.u_pl.ctr2 = f[1];
                  for (i = 0; i < 48; i = i + 1) dut.u_core.u_pl.mean_p[16*i +: 16] = f[2 + i][15:0]; end
        16: begin read_n(50);
              `CHECK("ctr1", dut.u_core.u_pl.ctr1 == f[0], ("case %0d: got %0d exp %0d", cid, dut.u_core.u_pl.ctr1, f[0]))
              `CHECK("ctr2", dut.u_core.u_pl.ctr2 == f[1], ("case %0d: got %0d exp %0d", cid, dut.u_core.u_pl.ctr2, f[1]))
              for (i = 0; i < 48; i = i + 1)
                `CHECK("mean", dut.u_core.u_pl.mean_p[16*i +: 16] == f[2 + i][15:0],
                       ("case %0d mean[%0d][%0d]: got %0d exp %0d", cid, i / 6, i % 6,
                                 $signed(dut.u_core.u_pl.mean_p[16*i +: 16]), $signed(f[2 + i][15:0])))
            end
        17: begin
              for (l = 0; l < 8; l = l + 1) $display("  R[%0d] = %0d", l, dut.u_core.u_pl.R[l]);
              $display("  tcnt %0d mu %0d sd %0d S %0d recip %0d", dut.u_core.u_pl.tcnt, dut.u_core.u_pl.mu,
                       dut.u_core.u_pl.sd, dut.u_core.u_pl.S, dut.u_core.u_pl.recip);
              for (p = 0; p < 32; p = p + 1) if (p < dut.u_core.u_pl.tcnt)
                $display("  top %0d: R %0d i %0d w %0d wn %0d", p, dut.u_core.u_pl.tr[p], dut.u_core.u_pl.ti[p],
                         dut.u_core.u_pl.w[p], dut.u_core.u_pl.wn[p]);
              for (h = 0; h < 8; h = h + 1) $display("  mean_n[%0d] %0d %0d %0d %0d %0d %0d  std_n %0d %0d %0d %0d %0d %0d", h,
                $signed(dut.u_core.u_pl.mean_n[16*(h*6+0) +: 16]), $signed(dut.u_core.u_pl.mean_n[16*(h*6+1) +: 16]), $signed(dut.u_core.u_pl.mean_n[16*(h*6+2) +: 16]),
                $signed(dut.u_core.u_pl.mean_n[16*(h*6+3) +: 16]), $signed(dut.u_core.u_pl.mean_n[16*(h*6+4) +: 16]), $signed(dut.u_core.u_pl.mean_n[16*(h*6+5) +: 16]),
                $signed(dut.u_core.u_pl.std_n[16*(h*6+0) +: 16]), $signed(dut.u_core.u_pl.std_n[16*(h*6+1) +: 16]), $signed(dut.u_core.u_pl.std_n[16*(h*6+2) +: 16]),
                $signed(dut.u_core.u_pl.std_n[16*(h*6+3) +: 16]), $signed(dut.u_core.u_pl.std_n[16*(h*6+4) +: 16]), $signed(dut.u_core.u_pl.std_n[16*(h*6+5) +: 16]));
              for (h = 0; h < 8; h = h + 1) $display("  mean_s[%0d] %0d %0d %0d  std_s %0d %0d %0d", h, $signed(dut.u_core.u_pl.mean_s[16*(h*6+0) +: 16]), $signed(dut.u_core.u_pl.mean_s[16*(h*6+1) +: 16]), $signed(dut.u_core.u_pl.mean_s[16*(h*6+2) +: 16]), $signed(dut.u_core.u_pl.std_s[16*(h*6+0) +: 16]), $signed(dut.u_core.u_pl.std_s[16*(h*6+1) +: 16]), $signed(dut.u_core.u_pl.std_s[16*(h*6+2) +: 16]));
            end
        18: begin read_n(2); dut.u_core.u_opt.texp[24*f[0] +: 24] = f[1][EW-1:0]; end
        19: begin read_n(13); ocfg[`WM_OPT_CFG_LR_M] = {f[0][20:0], f[1]}; ocfg[`WM_OPT_CFG_LR_E] = f[2][11:0]; ocfg[`WM_OPT_CFG_LW_M] = f[3][15:0];
                  ocfg[`WM_OPT_CFG_LW_E] = f[4][EW-1:0]; ocfg[`WM_OPT_CFG_CLIP_WM] = f[5][7:0]; ocfg[`WM_OPT_CFG_CLIP_V] = f[6][7:0];
                  for (i = 0; i < 6; i = i + 1) dut.k4[16*i +: 16] = f[7 + i][15:0]; end
        20: begin read_n(4); dut.u_core.u_opt.mexp[f[0]] = f[1][EW-1:0]; dut.u_core.u_opt.tT[f[0]] = f[2];
                  dut.u_core.u_opt.fresh[f[0]] = f[3][0]; end
        21: begin read_n(9); for (i = 0; i < 8; i = i + 1) aw[32*i +: 32] = f[1 + i]; dut.u_core.u_opt.amem[f[0]] = aw; end
        22: begin read_n(9); dut.u_core.u_opt.p1[0] = {f[0][0], f[1]}; dut.u_core.u_opt.p2[0] = {f[2][0], f[3]};
                  dut.u_core.u_opt.p1[1] = {f[4][0], f[5]}; dut.u_core.u_opt.p2[1] = {f[6][0], f[7]};
                  dut.u_core.u_opt.ctr4 = f[8]; end
        23: begin read_n(10);                                       // amem check: addr, valid mask, 8 words
              for (i = 0; i < 8; i = i + 1) aw[32*i +: 32] = f[2 + i];
              for (l = 0; l < 16; l = l + 1) if (f[1][l]) begin
                `CHECK("adam_m", dut.u_core.u_opt.amem[f[0]][8*l +: 8] == aw[8*l +: 8],
                       ("case %0d block %0d el %0d: m got %0d exp %0d", cid, f[0], l,
                                 $signed(dut.u_core.u_opt.amem[f[0]][8*l +: 8]), $signed(aw[8*l +: 8])))
                `CHECK("adam_c", dut.u_core.u_opt.amem[f[0]][128 + 8*l +: 8] == aw[128 + 8*l +: 8],
                       ("case %0d block %0d el %0d: c got %0d exp %0d", cid, f[0], l,
                                 dut.u_core.u_opt.amem[f[0]][128 + 8*l +: 8], aw[128 + 8*l +: 8]))
              end
            end
        24: begin read_n(4);                                        // tensor state check: ti, W.e, m.e, T
              `CHECK("texp", dut.u_core.u_opt.texp[24*f[0] +: 24] == f[1][EW-1:0], ("case %0d tensor %0d: W.e got %0d exp %0d",
                     cid, f[0], $signed(dut.u_core.u_opt.texp[24*f[0] +: 24]), $signed(f[1][EW-1:0])))
              `CHECK("mexp", dut.u_core.u_opt.mexp[f[0]] == f[2][EW-1:0], ("case %0d tensor %0d: m.e got %0d exp %0d",
                     cid, f[0], dut.u_core.u_opt.mexp[f[0]], $signed(f[2][EW-1:0])))
              `CHECK("T", dut.u_core.u_opt.tT[f[0]] == f[3], ("case %0d tensor %0d: T got %0d exp %0d",
                     cid, f[0], dut.u_core.u_opt.tT[f[0]], $signed(f[3])))
            end
        25: begin read_n(9);
              `CHECK("p", dut.u_core.u_opt.p1[0] == {f[0][0], f[1]} && dut.u_core.u_opt.p2[0] == {f[2][0], f[3]} &&
                     dut.u_core.u_opt.p1[1] == {f[4][0], f[5]} && dut.u_core.u_opt.p2[1] == {f[6][0], f[7]},
                     ("case %0d: beta powers %0d %0d %0d %0d", cid, dut.u_core.u_opt.p1[0], dut.u_core.u_opt.p2[0],
                               dut.u_core.u_opt.p1[1], dut.u_core.u_opt.p2[1]))
              `CHECK("ctr4", dut.u_core.u_opt.ctr4 == f[8], ("case %0d: ctr4 got %0d exp %0d", cid,
                     dut.u_core.u_opt.ctr4, f[8]))
            end
        26: begin read_n(2); read_w16;                            // weight word check: addr, valid mask
              for (j = 0; j < 16; j = j + 1) if (f[1][j])
                `CHECK("wmem", $signed(dut.u_core.u_mx.u_wmem.mem[j][f[0]]) == w16[j],
                       ("case %0d waddr %0d bank %0d: got %0d exp %0d", cid, f[0], j,
                                 $signed(dut.u_core.u_mx.u_wmem.mem[j][f[0]]), w16[j]))
            end
        27: begin read_n(8);
              `CHECK("scal", dut.u_core.u_opt.cm[0] == f[0][15:0] && dut.u_core.u_opt.ce[0] == f[1][EW-1:0] &&
                     dut.u_core.u_opt.cm[1] == f[2][15:0] && dut.u_core.u_opt.ce[1] == f[3][EW-1:0] &&
                     dut.u_core.u_opt.am_[0] == f[4][15:0] && dut.u_core.u_opt.ae[0] == f[5][EW-1:0] &&
                     dut.u_core.u_opt.am_[1] == f[6][15:0] && dut.u_core.u_opt.ae[1] == f[7][EW-1:0],
                     ("case %0d: c %0d*2^%0d, %0d*2^%0d  alpha %0d*2^%0d, %0d*2^%0d", cid,
                               dut.u_core.u_opt.cm[0], dut.u_core.u_opt.ce[0], dut.u_core.u_opt.cm[1], dut.u_core.u_opt.ce[1],
                               dut.u_core.u_opt.am_[0], dut.u_core.u_opt.ae[0], dut.u_core.u_opt.am_[1], dut.u_core.u_opt.ae[1]))
            end
        28: begin read_n(1); dut.u_core.u_pl.n_upd = f[0]; end
        29: begin read_n(1); `CHECK("n_upd", dut.u_core.u_pl.n_upd == f[0], ("case %0d: n_upd got %0d exp %0d",
                  cid, dut.u_core.u_pl.n_upd, f[0])) end
        30: begin read_n(8); for (j = 0; j < 5; j = j + 1) tcfg[`WM_TRAIN_CFG_G_K(j)] = f[j][16:0];
                  tcfg[`WM_TRAIN_CFG_C1G] = f[5][16:0]; tcfg[`WM_TRAIN_CFG_GN] = f[6][16:0]; tcfg[`WM_TRAIN_CFG_R_MAX] = f[7]; end
        31: begin read_n(1); dut.u_seq.ctr[0] = f[0]; end
        32: begin read_n(1); `CHECK("ctr3", dut.u_seq.ctr[0] == f[0], ("case %0d: stream-3 counter got %0d exp %0d",
                  cid, dut.u_seq.ctr[0], f[0])) end
        33: begin read_n(3); @(negedge clk) begin sg_we = 1; sg_slot = f[0][0]; sg_addr = f[1][12:0]; sg_data = f[2]; end
                  @(negedge clk) sg_we = 0; end
        34: begin read_n(1); nw = f[0]; read_n(nw); for (i = 0; i < nw; i = i + 1) begin fq_mem[fq_wr[15:0]] = f[i]; fq_wr = fq_wr + 1; end end
        35: begin read_n(1); nw = f[0]; read_n(nw);
              for (i = 0; i < nw; i = i + 1) begin
                if ((out_wr - out_rd) == 0) begin `CHECK("fifo_out", 0, ("case %0d: FIFO_OUT empty, exp %08h", cid, f[i])) end
                else begin
                  w = fq_out[out_rd[19:0]]; out_rd = out_rd + 1;
                  `CHECK("fifo_out", w == f[i], ("case %0d word %0d: got %08h exp %08h", cid, i, w, f[i]))
                end
              end
            end
        36: begin
              `CHECK("fifo_drain", (out_wr - out_rd) == 0 && fq_rd == fq_wr,
                     ("case %0d: FIFO_OUT holds %0d words, FIFO_IN %0d unread", cid, (out_wr - out_rd), fq_wr - fq_rd))
            end
        13: begin read_n(3); command(f[0][3:0], f[1][7:0], f[2][15:0]);
                  $display("  command %02h: %0d cycles (%0.1f us at 200 MHz)", f[0], cyc, cyc / 200.0); end
        7:  begin read_n(2); read_w16;
              for (l = 0; l < 16; l = l + 1) begin
                got_lane = $signed(dut.u_core.u_lmem.mem[f[0]][f[1]][16*l +: 16]);
                `CHECK("lmem", got_lane == w16[l],
                       ("case %0d lane %0d addr %0d el %0d: got %0d exp %0d", cid, f[0], f[1], l,
                                 got_lane, w16[l]))
              end
            end
        8:  begin read_n(3);
              `CHECK("exp", dut.u_core.expf[24*(1024*f[0]+f[1]) +: 24] == f[2][EW-1:0],
                     ("case %0d lane %0d slot %0d: got %0d exp %0d", cid, f[0], f[1], $signed(dut.u_core.expf[24*(1024*f[0]+f[1]) +: 24]),
                               $signed(f[2][EW-1:0])))
            end
        9:  begin read_n(2); read_w16;
              `CHECK("gexp", dut.u_core.u_mx.gm_e[f[0]] == f[1][EW-1:0],
                     ("case %0d block %0d: exp got %0d exp %0d", cid, f[0], dut.u_core.u_mx.gm_e[f[0]],
                               $signed(f[1][EW-1:0])))
              for (l = 0; l < 16; l = l + 1)
                `CHECK("gbuf", dut.u_core.u_mx.gm_m[f[0]][16*l +: 16] == w16[l],
                       ("case %0d block %0d el %0d: got %0d exp %0d", cid, f[0], l, $signed(dut.u_core.u_mx.gm_m[f[0]][16*l +: 16]),
                                 w16[l]))
            end
        default: begin $display("FATAL: ", "bad op %0d", op); $finish; end
      endcase
    end
    $display("%0d commands, %0d cycles", nop, cyc_mx);
    `REPORT(prog)
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("tb_cmd.vcd");
    $dumpvars(1, tb_cmd);
  end
`endif
endmodule
