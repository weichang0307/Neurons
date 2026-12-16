// Stochastic right shift: floor((x + r) / 2^k), r = the 32 random bits u aligned to the top of the k dropped
// bits (r = u >> (32-k) for k <= 32, u << (k-32) otherwise); k >= 62 gives 0.
// Internal width covers r < 2^62 exactly; synthesis trims nothing here, a narrower variant is a later optimization.
module wm_srshift #(
  parameter int W  = 40,
  parameter int WO = 40
) (
  input  logic signed [W-1:0]  x,
  input  logic        [6:0]    k,
  input  logic        [31:0]   u,
  output logic signed [WO-1:0] y
);
  localparam int WT = (W > 63 ? W : 63) + 2;
  logic signed [WT-1:0] r, sum;
  always_comb begin
    if (k <= 7'd32) r = WT'({30'b0, u} >> (7'd32 - k));
    else            r = WT'(u) << (k - 7'd32);
    sum = WT'(x) + r;
    if (k >= 7'd62) y = '0;
    else            y = WO'(sum >>> k);
  end
endmodule
