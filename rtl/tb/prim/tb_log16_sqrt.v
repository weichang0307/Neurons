`timescale 1ns/1ps
`include "tb_util.v"
module tb_log16_sqrt;
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  reg [63:0] vm;
  reg signed [EW-1:0] ve;
  reg [31:0] u;
  wire signed [EW+4:0] ls;
  reg signed [EW+4:0] els;
  integer fd, ntest = 0, nerr = 0;
  wm_log16_sqrt #(.VW(64)) dut (.vm(vm), .ve(ve), .u(u), .ls(ls));
  initial begin
    `VEC_OPEN(fd, "log16_sqrt")
    while ($fscanf(fd, "%h %h %h %h\n", vm, ve, u, els) == 4) begin
      #1;
      `CHECK("log16_sqrt", ls == els, ("vm=%0d ve=%0d u=%h got %0d exp %0d", vm, ve, u, ls, els))
    end
    `REPORT("log16_sqrt")
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("log16_sqrt.vcd");
    $dumpvars(0, tb_log16_sqrt);
  end
`endif
  initial begin
    #5000000;
    $display("FATAL: testbench watchdog expired");
    $finish;
  end
endmodule
