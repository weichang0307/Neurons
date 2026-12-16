// rshift_round(x, s) = (x + 2^(s-1)) >>> s, round half up; s = 0 is the identity; s is clamped to 62.
// For s >= W the result is 0 for every W-bit x.
module wm_rshift_round #(
  parameter integer W  = 40,   // input width
  parameter integer WO = 40    // output width (caller guarantees the result fits)
) (
  input wire signed [W-1:0] x,
  input wire [6:0] s,
  output reg signed [WO-1:0] y
);

  reg signed [W:0] sum;
  reg signed [W:0] half;
  reg [6:0] sc;
  always @* begin
    sc   = (s > 7'd62) ? 7'd62 : s;
    half = 0;
    if (sc != 0 && sc <= W) half[sc-1] = 1'b1;
    sum  = $signed({x[W-1], x}) + half;
    if ((sc) >= W) y = 0;
    else               y = (sum >>> sc);
  end
endmodule
