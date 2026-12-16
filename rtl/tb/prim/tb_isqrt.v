`timescale 1ns/1ps
`include "tb_util.v"
module tb_isqrt;
  reg clk = 0, rst_n = 0, start = 0;
  wire busy, done;
  reg [95:0] v;
  wire [47:0] root;
  reg [47:0] er;
  integer fd, ntest = 0, nerr = 0, cyc;
  always #5 clk = ~clk;
  wm_isqrt #(.W(96)) dut (.clk(clk), .rst_n(rst_n), .start(start), .v(v), .busy(busy), .done(done), .root(root));
  initial begin
    `VEC_OPEN(fd, "isqrt")
    repeat (2) @(posedge clk);
    #1 rst_n = 1;  // release after the active clock edge
    while ($fscanf(fd, "%h %h\n", v, er) == 2) begin
      @(negedge clk) start = 1;
      @(negedge clk) start = 0;
      cyc = 1;
      while (!done) begin @(negedge clk); cyc = cyc + 1; end
      `CHECK("isqrt", root == er && cyc == 49, ("v=%0d got %0d exp %0d (%0d cycles)", v, root, er, cyc))
    end
    `REPORT("isqrt")
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("isqrt.vcd");
    $dumpvars(0, tb_isqrt);
  end
`endif
  initial begin
    #5000000;
    $display("FATAL: testbench watchdog expired");
    $finish;
  end
endmodule
