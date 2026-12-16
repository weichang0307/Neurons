`timescale 1ns/1ps
`include "tb_util.v"
// Pipelined hash32: one input per cycle, results checked in order; also checks the package function.
module tb_hash32;
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  reg clk = 0, rst_n = 0, iv = 0;
  wire ov;
  reg [31:0] x, ex;
  wire [31:0] h;
  // Expected outputs in arrival order. At most one outstanding word per pipe stage.
  reg [31:0] q[0:15];
  integer rd = 0, wr = 0;
  integer fd, ntest = 0, nerr = 0, done_in;
  always #5 clk = ~clk;
  wm_hash32 dut (.clk(clk), .rst_n(rst_n), .in_valid(iv), .x(x), .out_valid(ov), .h(h));
  always @(posedge clk) if (ov) begin
    if (rd == wr) begin $display("FATAL: unexpected pipeline output"); $finish; end
    ex = q[rd[3:0]];
    rd = rd + 1;
    `CHECK("hash32", h == ex, ("got %h exp %h", h, ex))
  end
  initial begin : stimulus
    reg [31:0] xi, hi;
    `VEC_OPEN(fd, "hash32")
    repeat (2) @(posedge clk);
    #1 rst_n = 1;  // release after the active clock edge
    while ($fscanf(fd, "%h %h\n", xi, hi) == 2) begin
      `CHECK("hash32_fn", hash32(xi) == hi, ("fn x=%h got %h exp %h", xi, hash32(xi), hi))
      @(negedge clk);
      iv = 1; x = xi;
      if (wr - rd >= 16) begin $display("FATAL: expected-output queue full"); $finish; end
      q[wr[3:0]] = hi;
      wr = wr + 1;
    end
    @(negedge clk) iv = 0;
    repeat (6) @(posedge clk);
    `CHECK("hash32", rd == wr, ("outputs missing"))
    `REPORT("hash32")
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("hash32.vcd");
    $dumpvars(0, tb_hash32);
  end
`endif
  initial begin
    #5000000;
    $display("FATAL: testbench watchdog expired");
    $finish;
  end
endmodule
