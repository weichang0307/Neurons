`include "tb_util.svh"
module tb_bitlen;
  logic signed [63:0] x;
  logic [6:0] bl, exp_bl;
  int fd, ntest, nerr;
  wm_bitlen #(.W(64)) dut (.x(x), .bl(bl));
  initial begin
    `VEC_OPEN(fd, "bitlen")
    while ($fscanf(fd, "%h %h\n", x, exp_bl) == 2) begin
      #1;
      `CHECK("bitlen", bl == exp_bl, $sformatf("x=%0d got %0d exp %0d", x, bl, exp_bl))
    end
    `REPORT("bitlen")
  end
endmodule
