// 16 x 8 MAC array: acc[l][q] (+)= p[l] * q[q], exact 40-bit accumulators.
// F: p = W column slice, q = x_b[k];  B: p = W row slice, q = delta_b[i];  G: p = x_b[16t + l], q = delta'_b[i].
// first = 1 starts a new sum. Bounds (golden shapes, K or M <= 384): |sum| < 2^39, so no overflow.
module wm_mac_array (
  input  logic               clk,
  input  logic               en,
  input  logic               first,
  input  logic signed [15:0] p   [16],
  input  logic signed [19:0] q   [8],
  output logic signed [39:0] acc [16][8]
);
  always_ff @(posedge clk)
    if (en)
      for (int l = 0; l < 16; l++)
        for (int b = 0; b < 8; b++)
          acc[l][b] <= (first ? 40'sd0 : acc[l][b]) + 40'(p[l]) * 40'(q[b]);
endmodule
