`include "tb_util.svh"
// ARX: checks stream base and key derivation (package functions) and the 6-stage pipeline.
module tb_arx32;
  import wm_pkg::*;
  logic clk = 0, rst_n = 0, iv = 0, ov;
  logic [15:0] keys [6];
  logic [31:0] x, h, ex;
  logic [31:0] q [$];
  int fd, ntest, nerr;
  always #5 clk = ~clk;
  wm_arx32 #(.ROUNDS(6), .PIPE(1)) dut (.clk(clk), .rst_n(rst_n), .keys(keys), .in_valid(iv), .x(x),
                                         .out_valid(ov), .h(h));
  always @(posedge clk) if (ov) begin
    ex = q.pop_front();
    `CHECK("arx32", h == ex, $sformatf("got %h exp %h", h, ex))
  end
  initial begin
    logic [31:0] seed, stream, base, xi, hi;
    logic [15:0] k [6];
    `VEC_OPEN(fd, "arx32")
    repeat (2) @(posedge clk);
    rst_n = 1;
    while ($fscanf(fd, "%h %h %h %h %h %h %h %h %h %h %h\n", seed, stream, base, k[0], k[1], k[2], k[3], k[4],
                   k[5], xi, hi) == 11) begin
      `CHECK("rng_base", rng_base(seed, stream) == base, $sformatf("seed %0d stream %0d", seed, stream))
      for (int i = 0; i < 6; i++)
        `CHECK("arx_key", hash32(base + 32'(i) + 1) [15:0] == k[i], $sformatf("key %0d", i))
      // keys only change between groups: drain the pipe before loading new keys
      if (keys[0] != k[0] || keys[5] != k[5]) begin
        @(negedge clk) iv = 0;
        repeat (8) @(posedge clk);
        keys = k;
      end
      @(negedge clk);
      iv = 1; x = xi; q.push_back(hi);
    end
    @(negedge clk) iv = 0;
    repeat (8) @(posedge clk);
    `CHECK("arx32", q.size() == 0, "outputs missing")
    `REPORT("arx32")
  end
endmodule
