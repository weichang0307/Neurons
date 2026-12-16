`include "tb_util.svh"
module tb_exp_q;
  logic signed [31:0] z;
  logic [16:0] w, ew;
  int fd, ntest, nerr;
  wm_exp_q #(.ZW(32)) dut (.z(z), .w(w));
  initial begin
    `VEC_OPEN(fd, "exp_q")
    while ($fscanf(fd, "%h %h\n", z, ew) == 2) begin
      #1;
      `CHECK("exp_q", w == ew, $sformatf("z=%0d got %0d exp %0d", z, w, ew))
    end
    `REPORT("exp_q")
  end
endmodule
