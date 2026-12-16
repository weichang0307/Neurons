// rshift_round(x, s) = (x + 2^(s-1)) >>> s, round half up; s = 0 is the identity; s is clamped to 62.
// For s >= W the result is 0 for every W-bit x.
module wm_rshift_round #(
  parameter int W  = 40,   // input width
  parameter int WO = 40    // output width (caller guarantees the result fits)
) (
  input  logic signed [W-1:0]  x,
  input  logic        [6:0]    s,
  output logic signed [WO-1:0] y
);
  logic signed [W:0] sum;
  logic signed [W:0] half;
  logic        [6:0] sc;
  always_comb begin
    sc   = (s > 7'd62) ? 7'd62 : s;
    half = '0;
    if (sc != 0 && int'(sc) <= W) half[sc-1] = 1'b1;
    sum  = $signed({x[W-1], x}) + half;
    if (int'(sc) >= W) y = '0;
    else               y = WO'(sum >>> sc);
  end
endmodule
