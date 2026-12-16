`timescale 1ns/1ps
`include "tb_util.v"
module tb_bitlen;
  reg signed [63:0] x;
  wire [6:0] bl;
  reg [6:0] exp_bl;
  integer fd, ntest = 0, nerr = 0;
  wm_bitlen #(.W(64)) dut (.x(x), .bl(bl));
  initial begin
    `VEC_OPEN(fd, "bitlen")
    while ($fscanf(fd, "%h %h\n", x, exp_bl) == 2) begin
      #1;
      `CHECK("bitlen", bl == exp_bl, ("x=%0d got %0d exp %0d", x, bl, exp_bl))
    end
    `REPORT("bitlen")
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("bitlen.vcd");
    $dumpvars(0, tb_bitlen);
  end
`endif
  initial begin
    #5000000;
    $display("FATAL: testbench watchdog expired");
    $finish;
  end
endmodule
