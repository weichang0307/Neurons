`include "tb_util.svh"
// 16-lane requant: bit lengths -> vector max -> shift -> 16 lanes (the composition the requant unit uses).
module tb_requant;
  import wm_pkg::*;
  localparam int L = 16;
  logic signed [39:0]   m  [L];
  logic        [31:0]   u  [L];
  logic signed [15:0]   q  [L], eq [L];
  logic        [6:0]    bl [L];
  logic signed [EW-1:0] e, ee [L], e_out;
  logic                 stoch, b16, st_r [L], b_r [L];
  logic        [6:0]    blmax, s;
  int fd, ntest, nerr;
  for (genvar j = 0; j < L; j++) begin : g
    wm_bitlen #(.W(40)) u_bl (.x(m[j]), .bl(bl[j]));
    wm_requant_lane #(.W(40)) u_q (.m(m[j]), .s(s), .stoch(stoch), .u(u[j]), .b16(b16), .q(q[j]));
  end
  always_comb begin
    blmax = '0;
    for (int j = 0; j < L; j++) if (bl[j] > blmax) blmax = bl[j];
  end
  wm_requant_shift u_s (.bl_max(blmax), .b16(b16), .s(s));
  assign e_out = e + EW'(s);
  initial begin
    int n;
    `VEC_OPEN(fd, "requant")
    forever begin
      for (int j = 0; j < L; j++) begin
        n = $fscanf(fd, "%h %h %h %h %h %h %h\n", m[j], e, u[j], st_r[j], b_r[j], eq[j], ee[j]);
        if (n != 7) `REPORT("requant")
      end
      stoch = st_r[0];
      b16   = b_r[0];
      #1;
      for (int j = 0; j < L; j++)
        `CHECK("requant", q[j] == eq[j] && e_out == ee[j],
               $sformatf("lane %0d m=%0d s=%0d st=%0d b16=%0d got %0d/%0d exp %0d/%0d", j, m[j], s, stoch, b16,
                         q[j], e_out, eq[j], ee[j]))
    end
  end
endmodule
