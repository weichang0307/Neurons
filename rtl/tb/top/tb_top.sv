`include "tb_util.svh"
// System test of wm_top through its AXI4-Lite port only (build/vec/<prog>.hex, +prog=<name>).
// Script (rtl/scripts/gen_sys_vectors.py), one operation per line, hex fields:
//   1 addr data            AXI write
//   2 addr mask exp        AXI read, check (rdata & mask) == exp
//   3 n                    wait until STATUS.BUSY = 0 (poll), print cycles
//   4 n w0 .. w(n-1)       write n words to FIFO_IN
//   5 n w0 .. w(n-1)       read n words from FIFO_OUT, check
//   6 n                    idle n cycles
//   7 exp                  check the irq pin
//   8 cid op a0 a1         comment (case id, command)
//   9 n                    check: the last waited-for command took <= n cycles from its CMD write (spec A3)
//   0                      end
module tb_top;
  logic clk = 0, rst_n = 0;
  always #5 clk = ~clk;
  logic [11:0] awaddr = 0, araddr = 0;
  logic awvalid = 0, wvalid = 0, bready = 0, arvalid = 0, rready = 0;
  logic [31:0] wdata = 0;
  logic awready, wready, bvalid, arready, rvalid, irq;
  logic [1:0] bresp, rresp;
  logic [31:0] rdata;
  int fd, ntest, nerr, op, cid, nw, cop;
  longint cyc, t0, cyc_cmd, t_cmd, last_cyc;
  string prog;
  logic [31:0] f [64];

  wm_top dut (
    .clk(clk), .rst_n(rst_n), .s_awaddr(awaddr), .s_awvalid(awvalid), .s_awready(awready), .s_wdata(wdata),
    .s_wstrb(4'hF), .s_wvalid(wvalid), .s_wready(wready), .s_bresp(bresp), .s_bvalid(bvalid), .s_bready(bready),
    .s_araddr(araddr), .s_arvalid(arvalid), .s_arready(arready), .s_rdata(rdata), .s_rresp(rresp),
    .s_rvalid(rvalid), .s_rready(rready), .irq(irq));

  always @(posedge clk) cyc <= cyc + 1;
  always @(posedge clk) if ($test$plusargs("trace") && cyc < 20) begin $display("cyc %0d rst %0d arv %0d arr %0d rv %0d busy %0d", cyc, rst_n, arvalid, arready, rvalid, dut.busy); $fflush; end

  task automatic read_n(int n);
    for (int i = 0; i < n; i++) void'($fscanf(fd, "%h", f[i]));
  endtask
  task automatic axi_wr(input logic [11:0] a, input logic [31:0] d);
    longint ts;
    @(negedge clk) begin awaddr = a; wdata = d; awvalid = 1; wvalid = 1; end
    if (a == 12'h010) t_cmd = cyc;
    ts = cyc;
    #1;                                     // ready is combinational: sample after it settles
    while (!(awready && wready)) begin @(negedge clk); #1; if (cyc - ts > 64'd50000000) $fatal(1, "write %03h stuck", a); end
    @(negedge clk) begin awvalid = 0; wvalid = 0; bready = 1; end
    while (!bvalid) @(negedge clk);
    @(negedge clk) bready = 0;
  endtask
  task automatic axi_rd(input logic [11:0] a, output logic [31:0] d);
    longint ts;
    @(negedge clk) begin araddr = a; arvalid = 1; end
    ts = cyc;
    #1;
    while (!arready) begin @(negedge clk); #1; if (cyc - ts > 64'd50000000) $fatal(1, "read %03h stuck", a); end
    @(negedge clk) begin arvalid = 0; rready = 1; end
    while (!rvalid) @(negedge clk);
    d = rdata;
    @(negedge clk) rready = 0;
  endtask

  initial begin
    logic [31:0] d;
    cyc = 0; ntest = 0; nerr = 0; cid = 0; cop = 0;
    if (!$value$plusargs("prog=%s", prog)) prog = "sys_seq";
    fd = $fopen({`VEC, "/", prog, ".hex"}, "r");
    if (fd == 0) $fatal(1, "cannot open %s", prog);
    repeat (4) @(negedge clk);
    rst_n = 1;
    forever begin
      if ($fscanf(fd, "%h", op) != 1) break;
      if (op == 0) break;
      unique case (op)
        1: begin read_n(2); axi_wr(f[0][11:0], f[1]); end
        2: begin read_n(3); axi_rd(f[0][11:0], d);
             `CHECK("reg", (d & f[1]) == f[2], $sformatf("case %0d @%03h: got %08h exp %08h (mask %08h)", cid, f[0], d & f[1], f[2], f[1]))
           end
        3: begin
             t0 = cyc;
             do begin
               axi_rd(12'h00C, d);
               if (cyc - t0 > 64'd100000000) $fatal(1, "case %0d: command timeout", cid);
             end while (d[0]);
             last_cyc = cyc - t_cmd;
             $display("  case %0d command %02h: %0d cycles (%0d from CMD)", cid, cop, cyc - t0, last_cyc);
             cyc_cmd += cyc - t0;
           end
        4: begin read_n(1); nw = f[0]; read_n(nw); for (int i = 0; i < nw; i++) axi_wr(12'h040, f[i]); end
        5: begin read_n(1); nw = f[0]; read_n(nw);
             for (int i = 0; i < nw; i++) begin
               axi_rd(12'h044, d);
               `CHECK("fifo_out", d == f[i], $sformatf("case %0d word %0d: got %08h exp %08h", cid, i, d, f[i]))
             end
           end
        6: begin read_n(1); repeat (f[0]) @(negedge clk); end
        7: begin read_n(1); `CHECK("irq", irq == f[0][0], $sformatf("case %0d: irq %0d exp %0d", cid, irq, f[0][0])) end
        8: begin read_n(4); cid = f[0]; cop = f[1]; end
        9: begin read_n(1); `CHECK("budget", last_cyc <= longint'(f[0]), $sformatf("case %0d command %02h: %0d cycles > budget %0d", cid, cop, last_cyc, f[0])) end
        default: $fatal(1, "bad op %0d", op);
      endcase
    end
    $display("%0d cycles (%0d in commands)", cyc, cyc_cmd);
    if (nerr == 0) $display("PASS %-14s %0d checks", prog, ntest);
    else $display("FAIL %-14s %0d of %0d checks failed", prog, nerr, ntest);
    $finish;
  end
  initial cyc_cmd = 0;
  longint maxcyc;
  initial if ($value$plusargs("maxcyc=%d", maxcyc)) begin
    wait (cyc == maxcyc);
    $display("maxcyc: arv %0d arr %0d rv %0d araddr %03h fout_n %0d rx %0d busy %0d", arvalid, arready, rvalid, araddr,
             dut.fout_n, dut.rx, dut.busy);
    $finish;
  end
endmodule
