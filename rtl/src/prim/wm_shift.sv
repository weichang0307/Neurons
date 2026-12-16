// shift(x, k) = x * 2^k: left shift for k >= 0 (caller guarantees no overflow of WO),
// rshift_round(x, -k) for k < 0 (amount clamped to 62).
module wm_shift #(
  parameter int W  = 40,
  parameter int WO = 64,
  parameter int KW = 24     // signed shift-amount width
) (
  input  logic signed [W-1:0]  x,
  input  logic signed [KW-1:0] k,
  output logic signed [WO-1:0] y
);
  logic [6:0] rs;
  logic signed [WO-1:0] yr;
  always_comb rs = (k <= -KW'(62)) ? 7'd62 : (k < 0 ? 7'(-k) : 7'd0);
  wm_rshift_round #(.W(W), .WO(WO)) u_rr (.x(x), .s(rs), .y(yr));
  always_comb begin
    if (k >= 0) y = WO'(x) <<< (k > KW'(62) ? 7'd62 : 7'(k));
    else        y = yr;
  end
endmodule
