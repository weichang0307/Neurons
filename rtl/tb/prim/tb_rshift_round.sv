`include "tb_util.svh"
module tb_rshift_round;
  logic signed [63:0] x, y, ey;
  logic [6:0] s;
  int fd, ntest, nerr;
  wm_rshift_round #(.W(64), .WO(64)) dut (.x(x), .s(s), .y(y));
  initial begin
    `VEC_OPEN(fd, "rshift_round")
    while ($fscanf(fd, "%h %h %h\n", x, s, ey) == 3) begin
      #1;
      `CHECK("rshift_round", y == ey, $sformatf("x=%0d s=%0d got %0d exp %0d", x, s, y, ey))
    end
    `REPORT("rshift_round")
  end
endmodule
