// One lane of requant(): shift by the vector shift s (nearest or stochastic), saturate to b bits.
// s comes from wm_requant_shift (computed from the vector's max bit length in a first pass).
module wm_requant_lane #(
  parameter int W = 40
) (
  input  logic signed [W-1:0] m,
  input  logic        [6:0]   s,
  input  logic                stoch,   // 1: srshift with u, 0: round half up
  input  logic        [31:0]  u,
  input  logic                b16,     // 1: 16-bit result, 0: 8-bit
  output logic signed [15:0]  q
);
  logic signed [W-1:0] yn, ys, y;
  wm_rshift_round #(.W(W), .WO(W)) u_n (.x(m), .s(s), .y(yn));
  wm_srshift      #(.W(W), .WO(W)) u_s (.x(m), .k(s), .u(u), .y(ys));
  always_comb begin
    logic signed [W-1:0] lim;
    y   = stoch ? ys : yn;
    lim = b16 ? W'(32767) : W'(127);
    if (y > lim)       q = 16'(lim);
    else if (y < -lim) q = 16'(-lim);
    else               q = 16'(y);
  end
endmodule
