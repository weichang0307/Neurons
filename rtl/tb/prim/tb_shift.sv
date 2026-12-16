`include "tb_util.svh"
module tb_shift;
  logic signed [63:0] x, y, ey;
  logic signed [23:0] k;
  int fd, ntest, nerr;
  wm_shift #(.W(64), .WO(64), .KW(24)) dut (.x(x), .k(k), .y(y));
  initial begin
    `VEC_OPEN(fd, "shift")
    while ($fscanf(fd, "%h %h %h\n", x, k, ey) == 3) begin
      #1;
      `CHECK("shift", y == ey, $sformatf("x=%0d k=%0d got %0d exp %0d", x, k, y, ey))
    end
    `REPORT("shift")
  end
endmodule
