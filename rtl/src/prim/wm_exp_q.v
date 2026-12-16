// exp(z), z <= 0 in Q12 -> Q15 (planner softmax weights).
//   y = rshift_round(z * LOG2E_Q14, 14); k = floor(y / 4096); f = y - 4096 k
//   v = E2[f >> 6] + rshift_round((E2[(f >> 6) + 1] - E2[f >> 6]) * (f & 63), 6)      (Q15, [2^15, 2^16))
//   result = rshift_round(v, clamp(-k, 0, 62))
module wm_exp_q
#(
  parameter integer ZW = 32
) (
  input wire signed [ZW-1:0] z,
  output reg [16:0] w
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE

  localparam integer PW = ZW + 16;
  localparam signed [PW-1:0] LOG2E_P = LOG2E_Q14;
  localparam signed [PW-1:0] HALF_P = 1 << 13;
  localparam signed [PW-1:0] LIMIT_P = 62;
  reg signed [PW-1:0] p, yy;
  reg signed [PW-1:0] kk;
  reg [6:0] sh;
  reg signed [17:0] v;
  wire signed [17:0] wr;
  wm_rshift_round #(.W(18), .WO(18)) u_out (.x(v), .s(sh), .y(wr));
  always @* begin : calculate
    reg [11:0] f;
    reg signed [17:0] t0, t1;
    reg signed [24:0] prod;
    p    = z * LOG2E_P;
    yy   = (p + HALF_P) >>> 14;
    kk   = yy >>> 12;
    f    = yy[11:0];
    t0   = e2_t({1'b0, f[11:6]});
    t1   = e2_t({1'b0, f[11:6]} + 7'd1);
    prod = (t1 - t0) * $signed({19'b0, f[5:0]});
    v    = (t0 + ((prod + 25'sd32) >>> 6));
    sh   = (kk >= 0) ? 7'd0 : ((kk < -LIMIT_P) ? 7'd62 : -kk);
    w    = wr;
  end
endmodule
