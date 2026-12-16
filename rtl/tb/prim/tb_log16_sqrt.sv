`include "tb_util.svh"
module tb_log16_sqrt;
  import wm_pkg::*;
  logic [63:0] vm;
  logic signed [EW-1:0] ve;
  logic [31:0] u;
  logic signed [EW+4:0] ls, els;
  int fd, ntest, nerr;
  wm_log16_sqrt #(.VW(64)) dut (.vm(vm), .ve(ve), .u(u), .ls(ls));
  initial begin
    `VEC_OPEN(fd, "log16_sqrt")
    while ($fscanf(fd, "%h %h %h %h\n", vm, ve, u, els) == 4) begin
      #1;
      `CHECK("log16_sqrt", ls == els, $sformatf("vm=%0d ve=%0d u=%h got %0d exp %0d", vm, ve, u, ls, els))
    end
    `REPORT("log16_sqrt")
  end
endmodule
