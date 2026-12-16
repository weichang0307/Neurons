`timescale 1ns/1ps
`include "tb_util.v"
module tb_div;
  reg clk = 0, rst_n = 0, start = 0;
  wire busy, done;
  reg [63:0] n, eq;
  wire [63:0] q;
  reg [47:0] d, erm;
  wire [47:0] r;
  integer fd, ntest = 0, nerr = 0;
  always #5 clk = ~clk;
  wm_div #(.WN(64), .WD(48)) dut (.clk(clk), .rst_n(rst_n), .start(start), .n(n), .d(d), .busy(busy), .done(done),
                                  .q(q), .r(r));
  initial begin
    `VEC_OPEN(fd, "div")
    repeat (2) @(posedge clk);
    #1 rst_n = 1;  // release after the active clock edge
    while ($fscanf(fd, "%h %h %h %h\n", n, d, eq, erm) == 4) begin
      @(negedge clk) start = 1;
      @(negedge clk) start = 0;
      while (!done) @(negedge clk);
      `CHECK("div", q == eq && r == erm, ("n=%0d d=%0d got %0d r %0d exp %0d r %0d", n, d, q, r, eq, erm))
    end
    `REPORT("div")
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("div.vcd");
    $dumpvars(0, tb_div);
  end
`endif
  initial begin
    #5000000;
    $display("FATAL: testbench watchdog expired");
    $finish;
  end
endmodule
