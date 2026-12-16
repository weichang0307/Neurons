// 16 x 8 MAC array: acc[l][q] (+)= p[l] * q[q], exact 40-bit accumulators.
// F: p = W column slice, q = x_b[k];  B: p = W row slice, q = delta_b[i];  G: p = x_b[16t + l], q = delta'_b[i].
// first = 1 starts a new sum. Bounds (golden shapes, K or M <= 384): |sum| < 2^39, so no overflow.
module wm_mac_array (
  input wire clk,
  input wire en,
  input wire first,
  input wire [255:0] p,
  input wire [159:0] q,
  output reg [5119:0] acc
);

  // Explicit width and signedness of intermediate results.
  function automatic signed [39:0] to_s40(input signed [39:0] value);
    to_s40 = value;
  endfunction

  always @(posedge clk)
  begin : mac_update
    integer l, b;
    if (en)
      for (l = 0; l < 16; l = l + 1)
        for (b = 0; b < 8; b = b + 1)
          acc[40*((l)*8 + (b)) +: 40] <= (first ? 40'sd0 : $signed(acc[40*((l)*8 + (b)) +: 40])) + to_s40($signed(p[16*l +: 16])) * to_s40($signed(q[20*b +: 20]));
  end
endmodule
