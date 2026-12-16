`include "tb_util.svh"
module tb_isqrt;
  logic clk = 0, rst_n = 0, start = 0, busy, done;
  logic [95:0] v;
  logic [47:0] root, er;
  int fd, ntest, nerr, cyc;
  always #5 clk = ~clk;
  wm_isqrt #(.W(96)) dut (.clk(clk), .rst_n(rst_n), .start(start), .v(v), .busy(busy), .done(done), .root(root));
  initial begin
    `VEC_OPEN(fd, "isqrt")
    repeat (2) @(posedge clk);
    rst_n = 1;
    while ($fscanf(fd, "%h %h\n", v, er) == 2) begin
      @(negedge clk) start = 1;
      @(negedge clk) start = 0;
      cyc = 1;
      while (!done) begin @(negedge clk); cyc++; end
      `CHECK("isqrt", root == er && cyc == 49, $sformatf("v=%0d got %0d exp %0d (%0d cycles)", v, root, er, cyc))
    end
    `REPORT("isqrt")
  end
endmodule
