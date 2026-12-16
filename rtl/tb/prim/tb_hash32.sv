`include "tb_util.svh"
// Pipelined hash32: one input per cycle, results checked in order; also checks the package function.
module tb_hash32;
  import wm_pkg::*;
  logic clk = 0, rst_n = 0, iv = 0, ov;
  logic [31:0] x, h, ex;
  logic [31:0] q [$];
  int fd, ntest, nerr, done_in;
  always #5 clk = ~clk;
  wm_hash32 dut (.clk(clk), .rst_n(rst_n), .in_valid(iv), .x(x), .out_valid(ov), .h(h));
  always @(posedge clk) if (ov) begin
    ex = q.pop_front();
    `CHECK("hash32", h == ex, $sformatf("got %h exp %h", h, ex))
  end
  initial begin
    `VEC_OPEN(fd, "hash32")
    repeat (2) @(posedge clk);
    rst_n = 1;
    while (!$feof(fd)) begin
      logic [31:0] xi, hi;
      if ($fscanf(fd, "%h %h\n", xi, hi) != 2) break;
      `CHECK("hash32_fn", hash32(xi) == hi, $sformatf("fn x=%h", xi))
      @(negedge clk);
      iv = 1; x = xi; q.push_back(hi);
    end
    @(negedge clk) iv = 0;
    repeat (6) @(posedge clk);
    `CHECK("hash32", q.size() == 0, "outputs missing")
    `REPORT("hash32")
  end
endmodule
