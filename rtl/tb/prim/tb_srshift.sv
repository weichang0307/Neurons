`include "tb_util.svh"
module tb_srshift;
  logic signed [63:0] x, y, ey;
  logic [6:0] k;
  logic [31:0] u;
  int fd, ntest, nerr;
  wm_srshift #(.W(64), .WO(64)) dut (.x(x), .k(k), .u(u), .y(y));
  initial begin
    `VEC_OPEN(fd, "srshift")
    while ($fscanf(fd, "%h %h %h %h\n", x, k, u, ey) == 4) begin
      #1;
      `CHECK("srshift", y == ey, $sformatf("x=%0d k=%0d u=%h got %0d exp %0d", x, k, u, y, ey))
    end
    `REPORT("srshift")
  end
endmodule
