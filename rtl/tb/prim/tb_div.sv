`include "tb_util.svh"
module tb_div;
  logic clk = 0, rst_n = 0, start = 0, busy, done;
  logic [63:0] n, q, eq;
  logic [47:0] d, r, erm;
  int fd, ntest, nerr;
  always #5 clk = ~clk;
  wm_div #(.WN(64), .WD(48)) dut (.clk(clk), .rst_n(rst_n), .start(start), .n(n), .d(d), .busy(busy), .done(done),
                                  .q(q), .r(r));
  initial begin
    `VEC_OPEN(fd, "div")
    repeat (2) @(posedge clk);
    rst_n = 1;
    while ($fscanf(fd, "%h %h %h %h\n", n, d, eq, erm) == 4) begin
      @(negedge clk) start = 1;
      @(negedge clk) start = 0;
      while (!done) @(negedge clk);
      `CHECK("div", q == eq && r == erm, $sformatf("n=%0d d=%0d got %0d r %0d exp %0d r %0d", n, d, q, r, eq, erm))
    end
    `REPORT("div")
  end
endmodule
