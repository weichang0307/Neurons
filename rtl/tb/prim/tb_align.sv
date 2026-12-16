`include "tb_util.svh"
// align of two 4-element vectors: bit lengths -> vector max -> exponent logic -> per-element shifts.
module tb_align;
  import wm_pkg::*;
  localparam int L = 4;
  logic signed [39:0]   a [L], b [L];
  logic signed [63:0]   ya [L], yb [L], xa [L], xb [L];
  logic        [6:0]    bla [L], blb [L];
  logic signed [EW-1:0] ea, eb, er, ka, kb, xer [L];
  logic        [6:0]    ma, mb;
  int fd, ntest, nerr;
  for (genvar j = 0; j < L; j++) begin : g
    wm_bitlen #(.W(40)) u_ba (.x(a[j]), .bl(bla[j]));
    wm_bitlen #(.W(40)) u_bb (.x(b[j]), .bl(blb[j]));
    wm_shift #(.W(40), .WO(64), .KW(EW)) u_sa (.x(a[j]), .k(ka), .y(ya[j]));
    wm_shift #(.W(40), .WO(64), .KW(EW)) u_sb (.x(b[j]), .k(kb), .y(yb[j]));
  end
  always_comb begin
    ma = '0; mb = '0;
    for (int j = 0; j < L; j++) begin
      if (bla[j] > ma) ma = bla[j];
      if (blb[j] > mb) mb = blb[j];
    end
  end
  wm_align_exp u_ae (.ea(ea), .eb(eb), .bla(ma), .blb(mb), .er(er), .ka(ka), .kb(kb));
  initial begin
    int n;
    `VEC_OPEN(fd, "align")
    forever begin
      for (int j = 0; j < L; j++) begin
        n = $fscanf(fd, "%h %h %h %h %h %h %h\n", a[j], ea, b[j], eb, xa[j], xb[j], xer[j]);
        if (n != 7) `REPORT("align")
      end
      #1;
      for (int j = 0; j < L; j++)
        `CHECK("align", ya[j] == xa[j] && yb[j] == xb[j] && er == xer[j],
               $sformatf("lane %0d ea=%0d eb=%0d got %0d %0d er %0d exp %0d %0d er %0d", j, ea, eb, ya[j], yb[j],
                         er, xa[j], xb[j], xer[j]))
    end
  end
endmodule
