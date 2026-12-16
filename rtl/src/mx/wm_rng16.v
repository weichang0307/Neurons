// 16 ARX draws per cycle (streams 3-4): u[l] = arx32(idx + l), registered (one cycle latency).
// Combinational 6 rounds here; a 6-stage pipelined version (wm_arx32) is a timing option.
module wm_rng16
(
  input wire clk,
  input wire en,
  input wire [95:0] keys,
  input wire [31:0] idx,
  output reg [511:0] u
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE

  // Explicit width and signedness of intermediate results.
  function automatic signed [31:0] to_s32(input signed [31:0] value);
    to_s32 = value;
  endfunction

  always @(posedge clk)
    begin : loop_l_1 integer l; if (en) for (l = 0; l < 16; l = l + 1) u[32*l +: 32] <= arx32(idx + to_s32(l), keys); end
endmodule
