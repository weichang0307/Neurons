// log8 code source: L_s = floor((L_v + (u >> 27)) / 32), L_v = log2(v) * 256 approximated as
// (ve + k) * 256 + LG64[f6], k = bitlen(vm) - 1, f6 = the 6 bits below the leading one. vm > 0.
module wm_log16_sqrt
#(
  parameter integer VW = 64
) (
  input wire [VW-1:0] vm,
  input wire signed [23:0] ve,
  input wire [31:0] u,
  output reg signed [28:0] ls
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE

  always @* begin : find_top_bit
    integer i;
    integer k;
    reg [VW-1:0] sh;
    reg [5:0] f6;
    reg signed [EW+9:0] lv;
    k = 0;
    for (i = 0; i < VW; i = i + 1) if (vm[i]) k = i;
    sh = (k >= 6) ? (vm >> (k - 6)) : (vm << (6 - k));
    f6 = sh[5:0];
    lv = (ve + k) * 256 + lg64_t(f6);
    ls = ((lv + {{(EW+5){1'b0}}, u[31:27]}) >>> 5);
  end
endmodule
