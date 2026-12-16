`timescale 1ns/1ps
`include "tb_util.v"
// System test of wm_top through its AXI4-Lite port only (vectors/good/<prog>.hex or vectors/bad/<prog>.hex, +prog=<name>).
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
  reg clk = 0, rst_n = 0;
  always #5 clk = ~clk;
  reg [11:0] awaddr = 0, araddr = 0;
  reg awvalid = 0, wvalid = 0, bready = 0, arvalid = 0, rready = 0;
  reg [31:0] wdata = 0;
  wire awready, wready, bvalid, arready, rvalid, irq;
  wire [1:0] bresp, rresp;
  wire [31:0] rdata;
  integer fd, ntest = 0, nerr = 0, op, cid, nw, cop;
  reg signed [63:0] cyc, t0, cyc_cmd, t_cmd, last_cyc;
  reg [8*128-1:0] prog;
  reg [8*1024-1:0] vec_path;
  reg [31:0] f[0:63];

  wm_top dut (
    .clk(clk), .rst_n(rst_n), .s_awaddr(awaddr), .s_awvalid(awvalid), .s_awready(awready), .s_wdata(wdata),
    .s_wstrb(4'hF), .s_wvalid(wvalid), .s_wready(wready), .s_bresp(bresp), .s_bvalid(bvalid), .s_bready(bready),
    .s_araddr(araddr), .s_arvalid(arvalid), .s_arready(arready), .s_rdata(rdata), .s_rresp(rresp),
    .s_rvalid(rvalid), .s_rready(rready), .irq(irq));

  always @(posedge clk) cyc <= cyc + 1;
  always @(posedge clk) if ($test$plusargs("trace") && cyc < 20) begin $display("cyc %0d rst %0d arv %0d arr %0d rv %0d busy %0d", cyc, rst_n, arvalid, arready, rvalid, dut.busy); $fflush; end

  task automatic read_n(input integer n);
    integer i;
    begin
      for (i = 0; i < n; i = i + 1) if ($fscanf(fd, "%h", f[i]) != 1) begin
        $display("FATAL: incomplete vector in %0s", prog);
        $finish;
      end
    end
  endtask
  task automatic axi_wr(input [11:0] a, input [31:0] d);
    reg signed [63:0] ts;
    begin
      @(negedge clk) begin awaddr = a; wdata = d; awvalid = 1; wvalid = 1; end
      if (a == 12'h010) t_cmd = cyc;
      ts = cyc;
      #1;                                     // ready is combinational: sample after it settles
      while (!(awready && wready)) begin @(negedge clk); #1; if (cyc - ts > 64'd50000000) begin $display("FATAL: ", "write %03h stuck", a); $finish; end end
      @(negedge clk) begin awvalid = 0; wvalid = 0; bready = 1; end
      while (!bvalid) @(negedge clk);
      @(negedge clk) bready = 0;
    end
  endtask
  task automatic axi_rd(input [11:0] a, output [31:0] d);
    reg signed [63:0] ts;
    begin
      @(negedge clk) begin araddr = a; arvalid = 1; end
      ts = cyc;
      #1;
      while (!arready) begin @(negedge clk); #1; if (cyc - ts > 64'd50000000) begin $display("FATAL: ", "read %03h stuck", a); $finish; end end
      @(negedge clk) begin arvalid = 0; rready = 1; end
      while (!rvalid) @(negedge clk);
      d = rdata;
      @(negedge clk) rready = 0;
    end
  endtask

  initial begin : stimulus
    integer i;
    reg [31:0] d;
    cyc = 0; ntest = 0; nerr = 0; cid = 0; cop = 0;
    if (!$value$plusargs("prog=%s", prog)) prog = "boot";
    if ($test$plusargs("bad")) $sformat(vec_path, "%0s/%0s.hex", `BAD_VEC, prog);
    else $sformat(vec_path, "%0s/%0s.hex", `VEC, prog);
    fd = $fopen(vec_path, "r");
    if (fd == 0) begin $display("FATAL: ", "cannot open %s", prog); $finish; end
    repeat (4) @(negedge clk);
    rst_n = 1;
    begin : read_program
    forever begin
      if ($fscanf(fd, "%h", op) != 1) disable read_program;
      if (op == 0) disable read_program;
      case (op)
        1: begin read_n(2); axi_wr(f[0][11:0], f[1]); end
        2: begin read_n(3); axi_rd(f[0][11:0], d);
             `CHECK("reg", (d & f[1]) == f[2], ("case %0d @%03h: got %08h exp %08h (mask %08h)", cid, f[0], d & f[1], f[2], f[1]))
           end
        3: begin
             t0 = cyc;
             d = 1;
             while (d[0]) begin
               axi_rd(12'h00C, d);
               if (cyc - t0 > 64'd100000000) begin $display("FATAL: ", "case %0d: command timeout", cid); $finish; end
             end
             last_cyc = cyc - t_cmd;
             $display("  case %0d command %02h: %0d cycles (%0d from CMD)", cid, cop, cyc - t0, last_cyc);
             cyc_cmd = cyc_cmd + cyc - t0;
           end
        4: begin read_n(1); nw = f[0]; read_n(nw); for (i = 0; i < nw; i = i + 1) axi_wr(12'h040, f[i]); end
        5: begin read_n(1); nw = f[0]; read_n(nw);
             for (i = 0; i < nw; i = i + 1) begin
               axi_rd(12'h044, d);
               `CHECK("fifo_out", d == f[i], ("case %0d word %0d: got %08h exp %08h", cid, i, d, f[i]))
             end
           end
        6: begin read_n(1); repeat (f[0]) @(negedge clk); end
        7: begin read_n(1); `CHECK("irq", irq == f[0][0], ("case %0d: irq %0d exp %0d", cid, irq, f[0][0])) end
        8: begin read_n(4); cid = f[0]; cop = f[1]; end
        9: begin read_n(1); `CHECK("budget", last_cyc <= $signed({32'd0, f[0]}), ("case %0d command %02h: %0d cycles > budget %0d", cid, cop, last_cyc, f[0])) end
        default: begin $display("FATAL: ", "bad op %0d", op); $finish; end
      endcase
    end
    end
    $display("%0d cycles (%0d in commands)", cyc, cyc_cmd);
    if (nerr == 0 && ntest > 0) $display("PASS %0s %0d checks", prog, ntest);
    else $display("FAIL %0s %0d of %0d checks failed", prog, nerr, ntest);
    $finish;
  end
  initial cyc_cmd = 0;
  reg signed [63:0] maxcyc;
  initial if ($value$plusargs("maxcyc=%d", maxcyc)) begin
    wait (cyc == maxcyc);
    $display("maxcyc: arv %0d arr %0d rv %0d araddr %03h fout_n %0d rx %0d busy %0d", arvalid, arready, rvalid, araddr,
             dut.fout_n, dut.rx, dut.busy);
    $finish;
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("tb_top.vcd");
    $dumpvars(1, tb_top);
  end
`endif
endmodule
