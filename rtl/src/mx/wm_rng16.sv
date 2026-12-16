// 16 ARX draws per cycle (streams 3-4): u[l] = arx32(idx + l), registered (one cycle latency).
// Combinational 6 rounds here; a 6-stage pipelined version (wm_arx32) is a timing option.
module wm_rng16
  import wm_pkg::*;
(
  input  logic        clk,
  input  logic        en,
  input  logic [15:0] keys [6],
  input  logic [31:0] idx,
  output logic [31:0] u [16]
);
  always_ff @(posedge clk)
    if (en) for (int l = 0; l < 16; l++) u[l] <= arx32(idx + 32'(l), keys);
endmodule
