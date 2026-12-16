`timescale 1ns/1ps
`include "tb_util.v"
module tb_srshift;
  reg signed [63:0] x, ey;
  wire signed [63:0] y;
  reg [6:0] k;
  reg [31:0] u;
  integer fd, ntest = 0, nerr = 0;
  wm_srshift #(.W(64), .WO(64)) dut (.x(x), .k(k), .u(u), .y(y));
  initial begin
    `VEC_OPEN(fd, "srshift")
    while ($fscanf(fd, "%h %h %h %h\n", x, k, u, ey) == 4) begin
      #1;
      `CHECK("srshift", y == ey, ("x=%0d k=%0d u=%h got %0d exp %0d", x, k, u, y, ey))
    end
    `REPORT("srshift")
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("srshift.vcd");
    $dumpvars(0, tb_srshift);
  end
`endif
  initial begin
    #5000000;
    $display("FATAL: testbench watchdog expired");
    $finish;
  end
endmodule
