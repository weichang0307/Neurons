// Gradient-buffer block update (golden GradBuf.add with 16-element blocks):
//   new = requant(align_add(buffer block, contribution block), 16 bits, stochastic stream 3)
// Two pipeline stages after the buffer read data arrive:
//   stage 1: bit lengths, exponent alignment, aligned add (64-bit)
//   stage 2: vector max -> shift s, stochastic rounding with 16 draws, saturation -> write back
// The caller issues the buffer read and the draws (u must arrive in stage 2, one cycle after stage 1).
module wm_gbuf_add
#(
  parameter integer AW = 15
) (
  input wire clk,
  input wire rst_n,
  // stage 1 inputs (buffer read data + contribution)
  input wire v1,
  input wire [AW-1:0] a1,
  input wire [255:0] bm,
  input wire signed [24-1:0] be,
  input wire [639:0] g,
  input wire signed [24-1:0] ge,
  // stage 2 draws
  input wire [511:0] u,
  // write back
  output reg wv,
  output reg [AW-1:0] wa,
  output reg [255:0] wm,
  output reg signed [24-1:0] we_
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  genvar l;

  // Explicit width and signedness of intermediate results.
  function automatic [6:0] to_u7(input [6:0] value);
    to_u7 = value;
  endfunction
  function automatic [23:0] to_u24(input [23:0] value);
    to_u24 = value;
  endfunction
  function automatic signed [15:0] to_s16(input signed [15:0] value);
    to_s16 = value;
  endfunction

  // ---- stage 1
  wire [4:0] blb[0:15];
  wire [5:0] blg[0:15];
  reg [6:0] mxb, mxg;
  wire signed [EW-1:0] er, ka, kb;
  wire signed [63:0] sa[0:15], sg[0:15];
  generate
  for (l = 0; l < 16; l = l + 1) begin : g_s1
    wm_bitlen #(.W(16)) u_bb (.x($signed(bm[16*l +: 16])), .bl(blb[l]));
    wm_bitlen #(.W(40)) u_bg (.x($signed(g[40*l +: 40])),  .bl(blg[l]));
    wm_shift #(.W(16), .WO(64), .KW(EW)) u_sa (.x($signed(bm[16*l +: 16])), .k(ka), .y(sa[l]));
    wm_shift #(.W(40), .WO(64), .KW(EW)) u_sg (.x($signed(g[40*l +: 40])),  .k(kb), .y(sg[l]));
  end
  endgenerate
  always @* begin : loop_l_1
    integer l;
    mxb = 0; mxg = 0;
    for (l = 0; l < 16; l = l + 1) begin
      if (to_u7(blb[l]) > mxb) mxb = to_u7(blb[l]);
      if (to_u7(blg[l]) > mxg) mxg = to_u7(blg[l]);
    end
  end
  wm_align_exp u_al (.ea(be), .eb(ge), .bla(mxb), .blb(mxg), .er(er), .ka(ka), .kb(kb));

  reg v2;
  reg [AW-1:0] a2;
  reg signed [63:0] s2[0:15];
  reg signed [EW-1:0] e2;
  always @(posedge clk or negedge rst_n)
    if (!rst_n) v2 <= 1'b0; else v2 <= v1;
  always @(posedge clk) begin : loop_l_2
    integer l;
    a2 <= a1;
    e2 <= er;
    for (l = 0; l < 16; l = l + 1) s2[l] <= sa[l] + sg[l];
  end

  // ---- stage 2
  wire [6:0] bl2[0:15];
  reg [6:0] mx2;
  wire [6:0] sh;
  wire signed [63:0] r2[0:15];
  generate
  for (l = 0; l < 16; l = l + 1) begin : g_s2
    wm_bitlen #(.W(64)) u_bl (.x(s2[l]), .bl(bl2[l]));
    wm_srshift #(.W(64), .WO(64)) u_sr (.x(s2[l]), .k(sh), .u(u[32*l +: 32]), .y(r2[l]));
  end
  endgenerate
  always @* begin : loop_l_3
    integer l;
    mx2 = 0;
    for (l = 0; l < 16; l = l + 1) if (bl2[l] > mx2) mx2 = bl2[l];
  end
  wm_requant_shift u_rs (.bl_max(mx2), .b16(1'b1), .s(sh));
  always @* begin : loop_l_4
    integer l;
    wv  = v2;
    wa  = a2;
    we_ = e2 + to_u24(sh);
    for (l = 0; l < 16; l = l + 1)
      wm[16*l +: 16] = (r2[l] > 64'sd32767) ? 16'sd32767 : ((r2[l] < -64'sd32767) ? -16'sd32767 : to_s16(r2[l]));
  end
endmodule
