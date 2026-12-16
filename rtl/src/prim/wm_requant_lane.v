// One lane of requant(): shift by the vector shift s (nearest or stochastic), saturate to b bits.
// s comes from wm_requant_shift (computed from the vector's max bit length in a first pass).
module wm_requant_lane #(
  parameter integer W = 40
) (
  input wire signed [W-1:0] m,
  input wire [6:0] s,
  input wire stoch,   // 1: srshift with u, 0: round half up
  input wire [31:0] u,
  input wire b16,     // 1: 16-bit result, 0: 8-bit
  output reg signed [15:0] q
);

  wire signed [W-1:0] yn, ys;
  reg signed [W-1:0] y;
  wm_rshift_round #(.W(W), .WO(W)) u_n (.x(m), .s(s), .y(yn));
  wm_srshift      #(.W(W), .WO(W)) u_s (.x(m), .k(s), .u(u), .y(ys));
  always @* begin : calculate
    reg signed [W-1:0] lim;
    y   = stoch ? ys : yn;
    lim = b16 ? 32767 : 127;
    if (y > lim)       q = lim;
    else if (y < -lim) q = -lim;
    else               q = y;
  end
endmodule
