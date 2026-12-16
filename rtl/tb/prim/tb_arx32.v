`timescale 1ns/1ps
`include "tb_util.v"
// ARX: checks stream base and key derivation (package functions) and the 6-stage pipeline.
module tb_arx32;
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  reg clk = 0, rst_n = 0, iv = 0;
  wire ov;
  reg [95:0] keys;  // key i occupies bits 16*i +: 16
  reg [31:0] x, ex;
  wire [31:0] h;
  // Expected outputs in arrival order. At most one outstanding word per pipe stage.
  reg [31:0] q[0:15];
  integer rd = 0, wr = 0;
  integer fd, ntest = 0, nerr = 0;
  always #5 clk = ~clk;
  wm_arx32 #(.ROUNDS(6), .PIPE(1)) dut (.clk(clk), .rst_n(rst_n), .keys(keys), .in_valid(iv), .x(x),
                                         .out_valid(ov), .h(h));
  always @(posedge clk) if (ov) begin
    if (rd == wr) begin $display("FATAL: unexpected pipeline output"); $finish; end
    ex = q[rd[3:0]];
    rd = rd + 1;
    `CHECK("arx32", h == ex, ("got %h exp %h", h, ex))
  end
  initial begin : stimulus
    reg [31:0] seed, stream, base, xi, hi;
    reg [15:0] k[0:5];
    integer i;
    reg [31:0] key_hash;
    `VEC_OPEN(fd, "arx32")
    repeat (2) @(posedge clk);
    #1 rst_n = 1;  // release after the active clock edge
    while ($fscanf(fd, "%h %h %h %h %h %h %h %h %h %h %h\n", seed, stream, base, k[0], k[1], k[2], k[3], k[4],
                   k[5], xi, hi) == 11) begin
      `CHECK("rng_base", rng_base(seed, stream) == base, ("seed %0d stream %0d", seed, stream))
      for (i = 0; i < 6; i = i + 1) begin
        key_hash = hash32(base + i + 1);
        `CHECK("arx_key", key_hash[15:0] == k[i], ("key %0d", i))
      end
      // keys only change between groups: drain the pipe before loading new keys
      if (keys !== {k[5], k[4], k[3], k[2], k[1], k[0]}) begin
        @(negedge clk) iv = 0;
        repeat (8) @(posedge clk);
        keys = {k[5], k[4], k[3], k[2], k[1], k[0]};
      end
      @(negedge clk);
      iv = 1; x = xi;
      if (wr - rd >= 16) begin $display("FATAL: expected-output queue full"); $finish; end
      q[wr[3:0]] = hi;
      wr = wr + 1;
    end
    @(negedge clk) iv = 0;
    repeat (8) @(posedge clk);
    `CHECK("arx32", rd == wr, ("outputs missing"))
    `REPORT("arx32")
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("arx32.vcd");
    $dumpvars(0, tb_arx32);
  end
`endif
  initial begin
    #5000000;
    $display("FATAL: testbench watchdog expired");
    $finish;
  end
endmodule
