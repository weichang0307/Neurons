// tanh / sigmoid lane: 32-segment piecewise-linear table on [-4, 4] (TANH_T, Q14), input converted to Q12.
//   k  = clamp(e + 12 + p, -62, 40), p = -1 for sigmoid
//   xq = shift(m, k) (|m| pre-clamped to 2^20 when k > 0); sat = |xq| >= 4*2^12
//   u  = clamp(xq, +-4*2^12) + 4*2^12; i = min(u >> 10, 31); f = u - (i << 10)
//   y  = T[i] + rshift_round((T[i+1] - T[i]) * f, 10)                (tanh, Q14, exponent -14)
//   sigmoid: y + 2^14 (Q15, exponent -15). slope = sat ? 0 : (T[i+1] - T[i]) << 2 (both modes).
module wm_tanh_pwl
#(
  parameter integer W = 40
) (
  input wire signed [W-1:0] m,
  input wire signed [23:0] e,
  input wire sig,     // 1: sigmoid
  output reg signed [15:0] y,
  output reg signed [17:0] slope
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE

  localparam signed [W-1:0] M_LIMIT = 1 << 20;
  localparam signed [W-1:0] X_LIMIT = 16384;
  reg signed [EW-1:0] k;
  reg [6:0] rs;
  wire signed [W-1:0] xr;
  wm_rshift_round #(.W(W), .WO(W)) u_rr (.x(m), .s(rs), .y(xr));

  // input conversion shift (separate block: its result feeds the right-shift instance)
  always @* begin : calculate
    reg signed [EW-1:0] kk;
    kk = e + 24'sd12 - (sig ? 24'sd1 : 24'sd0);
    k  = (kk < -24'sd62) ? -24'sd62 : ((kk > 24'sd40) ? 24'sd40 : kk);
    rs = (k < 0) ? -k : 7'd0;
  end

  always @* begin : interpolate
    reg signed [35:0] xl, mc;
    reg signed [16:0] xc;        // clamped Q12, [-16384, 16384]
    reg sat;
    reg [15:0] u;
    reg [5:0] i;
    reg [10:0] f;
    reg signed [15:0] t0, t1;
    reg signed [16:0] d;
    reg signed [28:0] prod;
    reg signed [16:0] ip;
    xl  = 0;
    mc  = 0;
    // Q12 value with saturation detection, without a 60-bit shifter
    sat = 1'b0;
    xc  = 0;
    if (k > 0) begin
      if (m == 0) xc = 0;
      else if (k >= 15) begin
        sat = 1'b1;
        xc  = m[W-1] ? -17'sd16384 : 17'sd16384;
      end else begin
        mc = (m > M_LIMIT) ? 36'sd1048576 : ((m < -M_LIMIT) ? -36'sd1048576 : m);
        xl = mc <<< k[3:0];
        if (xl >= 36'sd16384)       begin sat = 1'b1; xc =  17'sd16384; end
        else if (xl <= -36'sd16384) begin sat = 1'b1; xc = -17'sd16384; end
        else                        xc = xl;
      end
    end else begin
      if (xr >= X_LIMIT)       begin sat = 1'b1; xc =  17'sd16384; end
      else if (xr <= -X_LIMIT) begin sat = 1'b1; xc = -17'sd16384; end
      else                       xc = xr;
    end
    u     = (xc + 17'sd16384);
    i     = (u[15:10] > 6'd31) ? 6'd31 : u[15:10];
    f     = (u - {i[4:0], 10'b0});
    t0    = tanh_t(i);
    t1    = tanh_t(i + 6'd1);
    d     = t1 - t0;
    prod  = d * $signed({1'b0, f});
    ip    = ((prod + 29'sd512) >>> 10);
    y     = (t0 + ip + (sig ? 17'sd16384 : 17'sd0));
    slope = sat ? 18'sd0 : d <<< 2;
  end
endmodule
