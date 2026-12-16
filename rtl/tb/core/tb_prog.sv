`include "tb_util.svh"
// Runs a core program script (build/vec/<prog>.hex, +prog=<name>): loads memories, executes matrix (op 1) and
// elementwise (op 11) operations, checks lane-memory words, exponents and gradient blocks against the golden
// model. Script format: rtl/scripts/wmasm.py.
module tb_prog;
  import wm_pkg::*;
  logic clk = 0, rst_n = 0, mxs = 0, ews = 0, busy, done;
  logic [15:0] keys [6];
  mx_desc_t mxd;
  ew_desc_t ewd;
  int fd, ntest, nerr, op, cid, cyc, nop, cyc_mx, cyc_ew;
  string prog;
  always #5 clk = ~clk;
  int nsat = 0;
  logic mx_sat;
  always @(posedge clk) if (mx_sat) nsat <= nsat + 1;

  wm_core #(.WDEPTH(16384), .LDEPTH(1024), .GDEPTH(16384), .SCR_T(32)) dut (
    .clk(clk), .rst_n(rst_n), .mx_start(mxs), .mx_desc(mxd), .ew_start(ews), .ew_desc(ewd), .keys(keys),
    .pl_start(1'b0), .pl_op(4'd0), .pl_addr('0), .pl_addr2('0), .pl_train(1'b0), .pl_nsamp(8'd0), .pl_cfg('0), .use_texp(1'b0), .op_start(1'b0), .op_desc('0), .keys4(keys), .op_cfg('0), .tr_cfg('0),
    .dma_start(1'b0), .dma_desc('0), .arg0(8'd0), .arg1(16'd0), .abort(1'b0), .fi_valid(1'b0), .fi_data('0),
    .fi_pop(), .fo_ready(1'b0), .fo_push(), .fo_data(), .st_re(), .st_slot(), .st_raddr(), .st_rdata('0),
    .drw_we(), .drw_idx(), .drw_data(), .rr_idx(), .rr_data('0), .rw_we(1'b0), .rw_idx('0), .rw_data('0),
    .ctr1_o(), .ctr2_o(), .nupd_o(), .ctr4_o(), .pw_o(),
    .busy(busy), .done(done), .sm_we(1'b0), .sm_lane(3'd0), .sm_addr('0), .sm_wdata(zw16),
    .sx_we(1'b0), .sx_lane(3'd0), .sx_addr('0), .sx_wdata('0), .mx_sat(mx_sat));
  logic signed [15:0] zw16 [16] = '{default: 16'sd0};

  logic [31:0] f [64];
  logic signed [15:0] w16 [16];
  string mname [3] = '{"F", "B", "G"};

  task automatic read_n(int n);
    for (int i = 0; i < n; i++) void'($fscanf(fd, "%h", f[i]));
  endtask
  task automatic read_w16();
    for (int i = 0; i < 16; i++) begin logic [15:0] t; void'($fscanf(fd, "%h", t)); w16[i] = t; end
  endtask
  task automatic run(input bit is_mx);
    @(negedge clk);
    if (is_mx) mxs = 1; else ews = 1;
    @(negedge clk) begin mxs = 0; ews = 0; end
    cyc = 1;
    while (!done) begin @(negedge clk); cyc++; if (cyc > 500000) $fatal(1, "timeout"); end
    nop++;
    if (is_mx) cyc_mx += cyc; else cyc_ew += cyc;
  endtask

  initial begin
    if (!$value$plusargs("prog=%s", prog)) prog = "mx_layers";
    `VEC_OPEN(fd, prog)
    repeat (3) @(posedge clk);
    rst_n = 1;
    while ($fscanf(fd, "%d", op) == 1) begin
      case (op)
        12: begin read_n(1); `CHECK("acc_sat", (nsat != 0) == f[0][0], $sformatf("case %0d: %0d saturating drains, exp %0d", cid, nsat, f[0][0])); nsat = 0; end
        10: begin read_n(4); cid = f[0]; $display("case %0d: %0d %0d %0d", f[0], f[1], f[2], f[3]); end
        6:  begin read_n(6); for (int i = 0; i < 6; i++) keys[i] = f[i][15:0]; end
        2:  begin read_n(1); read_w16(); for (int j = 0; j < 16; j++) dut.u_mx.u_wmem.mem[j][f[0]] = w16[j]; end
        3:  begin read_n(2); read_w16();
                  for (int l = 0; l < 16; l++) dut.u_lmem.mem[f[0]][f[1]][16*l +: 16] = w16[l]; end
        4:  begin read_n(3); dut.expf[f[0]][f[1]] = f[2][EW-1:0]; end
        5:  begin read_n(2); read_w16(); dut.u_mx.gm_e[f[0]] = f[1][EW-1:0];
                  for (int l = 0; l < 16; l++) dut.u_mx.gm_m[f[0]][l] = w16[l]; end
        1:  begin
              read_n(22);
              mxd.mode = mx_mode_e'(f[0][1:0]); mxd.m = f[1]; mxd.k = f[2]; mxd.nl = f[3];
              mxd.w_base = f[4]; mxd.w_e = f[5]; mxd.bias_en = f[6]; mxd.b_base = f[7]; mxd.b_e = f[8];
              mxd.in_addr = f[9]; mxd.d_addr = f[10]; mxd.out_addr = f[11]; mxd.out_b16 = f[12]; mxd.stoch = f[13];
              mxd.rng_idx0 = f[14]; mxd.rng_idx1 = f[15]; mxd.g_base = f[16]; mxd.gb_base = f[17];
              mxd.relu = f[18]; mxd.nbat = f[19][4:0]; mxd.xs = f[20]; mxd.ds = f[21];
              run(1);
              $display("  %s %0dx%0d: %0d cycles", mname[f[0]], f[1], f[2], cyc);
            end
        11: begin
              read_n(33);
              ewd.op = ew_op_e'(f[0][3:0]); ewd.n = f[1]; ewd.nl = f[2]; ewd.rnd = f[3]; ewd.b16 = f[4];
              ewd.neg = f[5]; ewd.eoff = f[6][7:0]; ewd.nsrc = f[7];
              for (int s = 0; s < 6; s++) begin
                ewd.src[s].addr = f[8 + 3*s]; ewd.src[s].off = f[9 + 3*s][MX_DW:0]; ewd.src[s].n = f[10 + 3*s];
              end
              for (int s = 0; s < 6; s++) ewd.dst[s].addr = f[26 + s];
              ewd.rng_idx = f[32];
              run(0);
              $display("  EW %s n=%0d: %0d cycles", ewd.op.name(), f[1], cyc);
            end
        7:  begin read_n(2); read_w16();
              for (int l = 0; l < 16; l++)
                `CHECK("lmem", $signed(dut.u_lmem.mem[f[0]][f[1]][16*l +: 16]) == w16[l],
                       $sformatf("case %0d lane %0d addr %0d el %0d: got %0d exp %0d", cid, f[0], f[1], l,
                                 $signed(dut.u_lmem.mem[f[0]][f[1]][16*l +: 16]), w16[l]))
            end
        8:  begin read_n(3);
              `CHECK("exp", dut.expf[f[0]][f[1]] == f[2][EW-1:0],
                     $sformatf("case %0d lane %0d slot %0d: got %0d exp %0d", cid, f[0], f[1], dut.expf[f[0]][f[1]],
                               $signed(f[2][EW-1:0])))
            end
        9:  begin read_n(2); read_w16();
              `CHECK("gexp", dut.u_mx.gm_e[f[0]] == f[1][EW-1:0],
                     $sformatf("case %0d block %0d: exp got %0d exp %0d", cid, f[0], dut.u_mx.gm_e[f[0]],
                               $signed(f[1][EW-1:0])))
              for (int l = 0; l < 16; l++)
                `CHECK("gbuf", dut.u_mx.gm_m[f[0]][l] == w16[l],
                       $sformatf("case %0d block %0d el %0d: got %0d exp %0d", cid, f[0], l, dut.u_mx.gm_m[f[0]][l],
                                 w16[l]))
            end
        default: $fatal(1, "bad op %0d", op);
      endcase
    end
    $display("%0d operations: matrix %0d cycles, elementwise %0d cycles", nop, cyc_mx, cyc_ew);
    `REPORT(prog)
  end
endmodule
