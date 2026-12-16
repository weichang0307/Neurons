// align(a, b) exponent logic: e_r = max(min(ea, eb), max(ea, eb) - 30, top - 60),
// top = max(ea + bitlen(max|ma|), eb + bitlen(max|mb|)). Shift amounts ka = ea - e_r, kb = eb - e_r (<= 30)
// are applied per element with wm_shift.
module wm_align_exp
  import wm_pkg::*;
(
  input  logic signed [EW-1:0] ea,
  input  logic signed [EW-1:0] eb,
  input  logic        [6:0]    bla,
  input  logic        [6:0]    blb,
  output logic signed [EW-1:0] er,
  output logic signed [EW-1:0] ka,
  output logic signed [EW-1:0] kb
);
  always_comb begin
    logic signed [EW-1:0] lo, hi, ta, tb, top;
    lo  = (ea < eb) ? ea : eb;
    hi  = (ea < eb) ? eb : ea;
    ta  = ea + EW'(bla);
    tb  = eb + EW'(blb);
    top = (ta > tb) ? ta : tb;
    er  = lo;
    if (hi - EW'(MAX_ALIGN) > er) er = hi - EW'(MAX_ALIGN);
    if (top - EW'(TOP_GUARD) > er) er = top - EW'(TOP_GUARD);
    ka  = ea - er;
    kb  = eb - er;
  end
endmodule
