// tanh / sigmoid lane: 32-segment piecewise-linear table on [-4, 4] (TANH_T, Q14), input converted to Q12.
//   k  = clamp(e + 12 + p, -62, 40), p = -1 for sigmoid
//   xq = shift(m, k) (|m| pre-clamped to 2^20 when k > 0); sat = |xq| >= 4*2^12
//   u  = clamp(xq, +-4*2^12) + 4*2^12; i = min(u >> 10, 31); f = u - (i << 10)
//   y  = T[i] + rshift_round((T[i+1] - T[i]) * f, 10)                (tanh, Q14, exponent -14)
//   sigmoid: y + 2^14 (Q15, exponent -15). slope = sat ? 0 : (T[i+1] - T[i]) << 2 (both modes).
module wm_tanh_pwl
  import wm_pkg::*;
#(
  parameter int W = 40
) (
  input  logic signed [W-1:0]  m,
  input  logic signed [EW-1:0] e,
  input  logic                 sig,     // 1: sigmoid
  output logic signed [15:0]   y,
  output logic signed [17:0]   slope
);
  logic signed [EW-1:0] k;
  logic        [6:0]    rs;
  logic signed [W-1:0]  xr;
  wm_rshift_round #(.W(W), .WO(W)) u_rr (.x(m), .s(rs), .y(xr));

  // input conversion shift (separate block: its result feeds the right-shift instance)
  always_comb begin
    logic signed [EW-1:0] kk;
    kk = e + EW'(12) - (sig ? EW'(1) : EW'(0));
    k  = (kk < -EW'(62)) ? -EW'(62) : ((kk > EW'(40)) ? EW'(40) : kk);
    rs = (k < 0) ? 7'(-k) : 7'd0;
  end

  always_comb begin
    logic signed [35:0]   xl, mc;
    logic signed [16:0]   xc;        // clamped Q12, [-16384, 16384]
    logic                 sat;
    logic        [15:0]   u;
    logic        [5:0]    i;
    logic        [10:0]   f;
    logic signed [15:0]   t0, t1;
    logic signed [16:0]   d;
    logic signed [28:0]   prod;
    logic signed [16:0]   ip;
    xl  = '0;
    mc  = '0;
    // Q12 value with saturation detection, without a 60-bit shifter
    sat = 1'b0;
    xc  = '0;
    if (k > 0) begin
      if (m == 0) xc = '0;
      else if (k >= 15) begin
        sat = 1'b1;
        xc  = m[W-1] ? -17'sd16384 : 17'sd16384;
      end else begin
        mc = (m > W'(1 << 20)) ? 36'sd1048576 : ((m < -W'(1 << 20)) ? -36'sd1048576 : 36'(m));
        xl = mc <<< k[3:0];
        if (xl >= 36'sd16384)       begin sat = 1'b1; xc =  17'sd16384; end
        else if (xl <= -36'sd16384) begin sat = 1'b1; xc = -17'sd16384; end
        else                        xc = 17'(xl);
      end
    end else begin
      if (xr >= W'(16384))       begin sat = 1'b1; xc =  17'sd16384; end
      else if (xr <= -W'(16384)) begin sat = 1'b1; xc = -17'sd16384; end
      else                       xc = 17'(xr);
    end
    u     = 16'(xc + 17'sd16384);
    i     = (u[15:10] > 6'd31) ? 6'd31 : u[15:10];
    f     = 11'(u - {i[4:0], 10'b0});
    t0    = tanh_t(i);
    t1    = tanh_t(i + 6'd1);
    d     = 17'(t1) - 17'(t0);
    prod  = d * $signed({1'b0, f});
    ip    = 17'((prod + 29'sd512) >>> 10);
    y     = 16'(17'(t0) + ip + (sig ? 17'sd16384 : 17'sd0));
    slope = sat ? 18'sd0 : 18'(d) <<< 2;
  end
endmodule
