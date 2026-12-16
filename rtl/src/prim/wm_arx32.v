// ARX counter hash (streams 3-4): ROUNDS Speck32-style rounds, one pipeline stage per round when PIPE = 1.
module wm_arx32
#(
  parameter integer ROUNDS = 6,
  parameter [0:0] PIPE   = 1
) (
  input wire clk,
  input wire rst_n,
  input wire [(ROUNDS * 16) - 1:0] keys,
  input wire in_valid,
  input wire [31:0] x,
  output wire out_valid,
  output wire [31:0] h
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  genvar r;

  wire [31:0] st[0:(ROUNDS+1)-1];
  wire vl[0:(ROUNDS+1)-1];
  assign st[0] = x;
  assign vl[0] = in_valid;
  generate
  for (r = 0; r < ROUNDS; r = r + 1) begin : g_round
    if (PIPE) begin : g_ff
      reg [31:0] stage;
      reg valid;
      assign st[r+1] = stage;
      assign vl[r+1] = valid;
      always @(posedge clk) stage <= arx_round(st[r], keys[16*r +: 16]);
      always @(posedge clk or negedge rst_n)
        if (!rst_n) valid <= 1'b0; else valid <= vl[r];
    end else begin : g_comb
      assign st[r+1] = arx_round(st[r], keys[16*r +: 16]);
      assign vl[r+1] = vl[r];
    end
  end
  endgenerate
  assign h         = st[ROUNDS];
  assign out_valid = vl[ROUNDS];
endmodule
