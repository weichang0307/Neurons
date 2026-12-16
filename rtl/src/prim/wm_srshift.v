// Stochastic right shift: floor((x + r) / 2^k), r = the 32 random bits u aligned to the top of the k dropped
// bits (r = u >> (32-k) for k <= 32, u << (k-32) otherwise); k >= 62 gives 0.
// Internal width covers r < 2^62 exactly; synthesis trims nothing here, a narrower variant is a later optimization.
module wm_srshift #(
  parameter integer W  = 40,
  parameter integer WO = 40
) (
  input wire signed [W-1:0] x,
  input wire [6:0] k,
  input wire [31:0] u,
  output reg signed [WO-1:0] y
);

  localparam integer WT = (W > 63 ? W : 63) + 2;
  reg signed [WT-1:0] r, sum;
  always @* begin
    if (k <= 7'd32) r = ({30'b0, u} >> (7'd32 - k));
    else            r = {{(WT-32){1'b0}}, u} << (k - 7'd32);
    sum = x + r;
    if (k >= 7'd62) y = 0;
    else            y = (sum >>> k);
  end
endmodule
