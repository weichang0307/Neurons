// align(a, b) exponent logic: e_r = max(min(ea, eb), max(ea, eb) - 30, top - 60),
// top = max(ea + bitlen(max|ma|), eb + bitlen(max|mb|)). Shift amounts ka = ea - e_r, kb = eb - e_r (<= 30)
// are applied per element with wm_shift.
module wm_align_exp
(
  input wire signed [23:0] ea,
  input wire signed [23:0] eb,
  input wire [6:0] bla,
  input wire [6:0] blb,
  output reg signed [23:0] er,
  output reg signed [23:0] ka,
  output reg signed [23:0] kb
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE

  localparam signed [EW-1:0] GAP = MAX_ALIGN;
  localparam signed [EW-1:0] GUARD = TOP_GUARD;
  always @* begin : calculate
    reg signed [EW-1:0] lo, hi, ta, tb, top;
    lo  = (ea < eb) ? ea : eb;
    hi  = (ea < eb) ? eb : ea;
    ta  = ea + bla;
    tb  = eb + blb;
    top = (ta > tb) ? ta : tb;
    er  = lo;
    if (hi - GAP > er) er = hi - GAP;
    if (top - GUARD > er) er = top - GUARD;
    ka  = ea - er;
    kb  = eb - er;
  end
endmodule
