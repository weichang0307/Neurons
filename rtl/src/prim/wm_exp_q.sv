// exp(z), z <= 0 in Q12 -> Q15 (planner softmax weights).
//   y = rshift_round(z * LOG2E_Q14, 14); k = floor(y / 4096); f = y - 4096 k
//   v = E2[f >> 6] + rshift_round((E2[(f >> 6) + 1] - E2[f >> 6]) * (f & 63), 6)      (Q15, [2^15, 2^16))
//   result = rshift_round(v, clamp(-k, 0, 62))
module wm_exp_q
  import wm_pkg::*;
#(
  parameter int ZW = 32
) (
  input  logic signed [ZW-1:0] z,
  output logic        [16:0]   w
);
  localparam int PW = ZW + 16;
  logic signed [PW-1:0] p, yy;
  logic signed [PW-1:0] kk;
  logic        [6:0]    sh;
  logic signed [17:0]   v;
  logic signed [17:0]   wr;
  wm_rshift_round #(.W(18), .WO(18)) u_out (.x(v), .s(sh), .y(wr));
  always_comb begin
    logic [11:0] f;
    logic signed [17:0] t0, t1;
    logic signed [24:0] prod;
    p    = PW'(z) * PW'(LOG2E_Q14);
    yy   = (p + PW'(1 << 13)) >>> 14;
    kk   = yy >>> 12;
    f    = yy[11:0];
    t0   = e2_t({1'b0, f[11:6]});
    t1   = e2_t({1'b0, f[11:6]} + 7'd1);
    prod = (25'(t1) - 25'(t0)) * $signed({19'b0, f[5:0]});
    v    = 18'(25'(t0) + ((prod + 25'sd32) >>> 6));
    sh   = (kk >= 0) ? 7'd0 : ((kk < -PW'(62)) ? 7'd62 : 7'(-kk));
    w    = 17'(wr);
  end
endmodule
