// shift(x, k) = x * 2^k: left shift for k >= 0 (caller guarantees no overflow of WO),
// rshift_round(x, -k) for k < 0 (amount clamped to 62).
module wm_shift #(
  parameter integer W  = 40,
  parameter integer WO = 64,
  parameter integer KW = 24     // signed shift-amount width
) (
  input wire signed [W-1:0] x,
  input wire signed [KW-1:0] k,
  output reg signed [WO-1:0] y
);

  localparam signed [KW-1:0] MAX_SHIFT = 62;
  wire signed [WO-1:0] x_ext = x;
  reg [6:0] rs;
  wire signed [WO-1:0] yr;
  always @* rs = (k <= -MAX_SHIFT) ? 7'd62 : (k < 0 ? -k : 7'd0);
  wm_rshift_round #(.W(W), .WO(WO)) u_rr (.x(x), .s(rs), .y(yr));
  always @* begin
    if (k >= 0) y = x_ext <<< (k > MAX_SHIFT ? 7'd62 : k);
    else        y = yr;
  end
endmodule
