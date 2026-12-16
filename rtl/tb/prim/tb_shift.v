`timescale 1ns/1ps
`include "tb_util.v"
module tb_shift;
  reg signed [63:0] x, ey;
  wire signed [63:0] y;
  reg signed [23:0] k;
  integer fd, ntest = 0, nerr = 0;
  wm_shift #(.W(64), .WO(64), .KW(24)) dut (.x(x), .k(k), .y(y));
  initial begin
    `VEC_OPEN(fd, "shift")
    while ($fscanf(fd, "%h %h %h\n", x, k, ey) == 3) begin
      #1;
      `CHECK("shift", y == ey, ("x=%0d k=%0d got %0d exp %0d", x, k, y, ey))
    end
    `REPORT("shift")
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("shift.vcd");
    $dumpvars(0, tb_shift);
  end
`endif
  initial begin
    #5000000;
    $display("FATAL: testbench watchdog expired");
    $finish;
  end
endmodule
