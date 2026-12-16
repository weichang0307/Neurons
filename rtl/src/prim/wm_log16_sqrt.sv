// log8 code source: L_s = floor((L_v + (u >> 27)) / 32), L_v = log2(v) * 256 approximated as
// (ve + k) * 256 + LG64[f6], k = bitlen(vm) - 1, f6 = the 6 bits below the leading one. vm > 0.
module wm_log16_sqrt
  import wm_pkg::*;
#(
  parameter int VW = 64
) (
  input  logic        [VW-1:0] vm,
  input  logic signed [EW-1:0] ve,
  input  logic        [31:0]   u,
  output logic signed [EW+4:0] ls
);
  always_comb begin
    int k;
    logic [VW-1:0] sh;
    logic [5:0] f6;
    logic signed [EW+9:0] lv;
    k = 0;
    for (int i = 0; i < VW; i++) if (vm[i]) k = i;
    sh = (k >= 6) ? (vm >> (k - 6)) : (vm << (6 - k));
    f6 = sh[5:0];
    lv = ((EW+10)'(ve) + (EW+10)'(k)) * 256 + (EW+10)'(lg64_t(f6));
    ls = (EW+5)'((lv + (EW+10)'(u[31:27])) >>> 5);
  end
endmodule
