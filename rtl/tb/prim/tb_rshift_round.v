`timescale 1ns/1ps
`include "tb_util.v"
module tb_rshift_round;
  reg signed [63:0] x, ey;
  wire signed [63:0] y;
  reg [6:0] s;
  integer fd, ntest = 0, nerr = 0;
  wm_rshift_round #(.W(64), .WO(64)) dut (.x(x), .s(s), .y(y));
  initial begin
    `VEC_OPEN(fd, "rshift_round")
    while ($fscanf(fd, "%h %h %h\n", x, s, ey) == 3) begin
      #1;
      `CHECK("rshift_round", y == ey, ("x=%0d s=%0d got %0d exp %0d", x, s, y, ey))
    end
    `REPORT("rshift_round")
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("rshift_round.vcd");
    $dumpvars(0, tb_rshift_round);
  end
`endif
  initial begin
    #5000000;
    $display("FATAL: testbench watchdog expired");
    $finish;
  end
endmodule
