`timescale 1ns/1ps
`include "tb_util.v"
module tb_tanh;
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  reg signed [39:0] m;
  reg signed [EW-1:0] e;
  reg sig;
  wire signed [15:0] y;
  reg signed [15:0] ey;
  wire signed [17:0] sl;
  reg signed [17:0] esl;
  integer fd, ntest = 0, nerr = 0;
  wm_tanh_pwl #(.W(40)) dut (.m(m), .e(e), .sig(sig), .y(y), .slope(sl));
  initial begin
    `VEC_OPEN(fd, "tanh")
    while ($fscanf(fd, "%h %h %h %h %h\n", m, e, sig, ey, esl) == 5) begin
      #1;
      `CHECK("tanh", y == ey && sl == esl,
             ("m=%0d e=%0d sig=%0d got %0d/%0d exp %0d/%0d", m, e, sig, y, sl, ey, esl))
    end
    `REPORT("tanh")
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("tanh.vcd");
    $dumpvars(0, tb_tanh);
  end
`endif
  initial begin
    #5000000;
    $display("FATAL: testbench watchdog expired");
    $finish;
  end
endmodule
