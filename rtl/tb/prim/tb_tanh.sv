`include "tb_util.svh"
module tb_tanh;
  import wm_pkg::*;
  logic signed [39:0]   m;
  logic signed [EW-1:0] e;
  logic                 sig;
  logic signed [15:0]   y, ey;
  logic signed [17:0]   sl, esl;
  int fd, ntest, nerr;
  wm_tanh_pwl #(.W(40)) dut (.m(m), .e(e), .sig(sig), .y(y), .slope(sl));
  initial begin
    `VEC_OPEN(fd, "tanh")
    while ($fscanf(fd, "%h %h %h %h %h\n", m, e, sig, ey, esl) == 5) begin
      #1;
      `CHECK("tanh", y == ey && sl == esl,
             $sformatf("m=%0d e=%0d sig=%0d got %0d/%0d exp %0d/%0d", m, e, sig, y, sl, ey, esl))
    end
    `REPORT("tanh")
  end
endmodule
