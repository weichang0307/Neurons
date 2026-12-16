`timescale 1ns/1ps
`include "tb_util.v"
// align of two 4-element vectors: bit lengths -> vector max -> exponent logic -> per-element shifts.
module tb_align;
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  localparam integer L = 4;
  reg signed [39:0] a[0:(L)-1], b[0:(L)-1];
  wire signed [63:0] ya[0:(L)-1], yb[0:(L)-1];
  reg signed [63:0] xa[0:(L)-1], xb[0:(L)-1];
  wire [6:0] bla[0:(L)-1], blb[0:(L)-1];
  reg signed [EW-1:0] ea, eb, xer[0:(L)-1];
  wire signed [EW-1:0] er, ka, kb;
  reg [6:0] ma, mb;
  integer fd, ntest = 0, nerr = 0;
  genvar j;
  generate
  for (j = 0; j < L; j = j + 1) begin : g
    wire [5:0] a_bits, b_bits;
    assign bla[j] = {1'b0, a_bits};
    assign blb[j] = {1'b0, b_bits};
    wm_bitlen #(.W(40)) u_ba (.x(a[j]), .bl(a_bits));
    wm_bitlen #(.W(40)) u_bb (.x(b[j]), .bl(b_bits));
    wm_shift #(.W(40), .WO(64), .KW(EW)) u_sa (.x(a[j]), .k(ka), .y(ya[j]));
    wm_shift #(.W(40), .WO(64), .KW(EW)) u_sb (.x(b[j]), .k(kb), .y(yb[j]));
  end
  endgenerate
  always @* begin : find_max
    integer j;
    ma = 0; mb = 0;
    for (j = 0; j < L; j = j + 1) begin
      if (bla[j] > ma) ma = bla[j];
      if (blb[j] > mb) mb = blb[j];
    end
  end
  wm_align_exp u_ae (.ea(ea), .eb(eb), .bla(ma), .blb(mb), .er(er), .ka(ka), .kb(kb));
  initial begin : stimulus
    integer n, j;
    `VEC_OPEN(fd, "align")
    forever begin
      for (j = 0; j < L; j = j + 1) begin
        n = $fscanf(fd, "%h %h %h %h %h %h %h\n", a[j], ea, b[j], eb, xa[j], xb[j], xer[j]);
        if (n != 7) begin
          `REPORT("align")
          disable stimulus;
        end
      end
      #1;
      for (j = 0; j < L; j = j + 1)
        `CHECK("align", ya[j] == xa[j] && yb[j] == xb[j] && er == xer[j],
               ("lane %0d ea=%0d eb=%0d got %0d %0d er %0d exp %0d %0d er %0d", j, ea, eb, ya[j], yb[j],
                         er, xa[j], xb[j], xer[j]))
    end
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("align.vcd");
    $dumpvars(0, tb_align);
  end
`endif
  initial begin
    #5000000;
    $display("FATAL: testbench watchdog expired");
    $finish;
  end
endmodule
