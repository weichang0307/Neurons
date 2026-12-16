`timescale 1ns/1ps
`include "tb_util.v"
module tb_exp_q;
  reg signed [31:0] z;
  wire [16:0] w;
  reg [16:0] ew;
  integer fd, ntest = 0, nerr = 0;
  wm_exp_q #(.ZW(32)) dut (.z(z), .w(w));
  initial begin
    `VEC_OPEN(fd, "exp_q")
    while ($fscanf(fd, "%h %h\n", z, ew) == 2) begin
      #1;
      `CHECK("exp_q", w == ew, ("z=%0d got %0d exp %0d", z, w, ew))
    end
    `REPORT("exp_q")
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("exp_q.vcd");
    $dumpvars(0, tb_exp_q);
  end
`endif
  initial begin
    #5000000;
    $display("FATAL: testbench watchdog expired");
    $finish;
  end
endmodule
