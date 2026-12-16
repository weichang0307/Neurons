// Gradient-buffer block update (golden GradBuf.add with 16-element blocks):
//   new = requant(align_add(buffer block, contribution block), 16 bits, stochastic stream 3)
// Two pipeline stages after the buffer read data arrive:
//   stage 1: bit lengths, exponent alignment, aligned add (64-bit)
//   stage 2: vector max -> shift s, stochastic rounding with 16 draws, saturation -> write back
// The caller issues the buffer read and the draws (u must arrive in stage 2, one cycle after stage 1).
module wm_gbuf_add
  import wm_pkg::*;
#(
  parameter int AW = 15
) (
  input  logic               clk,
  input  logic               rst_n,
  // stage 1 inputs (buffer read data + contribution)
  input  logic               v1,
  input  logic [AW-1:0]      a1,
  input  logic signed [15:0] bm [16],
  input  logic signed [EW-1:0] be,
  input  logic signed [39:0] g  [16],
  input  logic signed [EW-1:0] ge,
  // stage 2 draws
  input  logic [31:0]        u  [16],
  // write back
  output logic               wv,
  output logic [AW-1:0]      wa,
  output logic signed [15:0] wm [16],
  output logic signed [EW-1:0] we_
);
  // ---- stage 1
  logic [4:0]  blb [16];
  logic [5:0]  blg [16];
  logic [6:0]  mxb, mxg;
  logic signed [EW-1:0] er, ka, kb;
  logic signed [63:0] sa [16], sg [16];
  for (genvar l = 0; l < 16; l++) begin : g_s1
    wm_bitlen #(.W(16)) u_bb (.x(bm[l]), .bl(blb[l]));
    wm_bitlen #(.W(40)) u_bg (.x(g[l]),  .bl(blg[l]));
    wm_shift #(.W(16), .WO(64), .KW(EW)) u_sa (.x(bm[l]), .k(ka), .y(sa[l]));
    wm_shift #(.W(40), .WO(64), .KW(EW)) u_sg (.x(g[l]),  .k(kb), .y(sg[l]));
  end
  always_comb begin
    mxb = '0; mxg = '0;
    for (int l = 0; l < 16; l++) begin
      if (7'(blb[l]) > mxb) mxb = 7'(blb[l]);
      if (7'(blg[l]) > mxg) mxg = 7'(blg[l]);
    end
  end
  wm_align_exp u_al (.ea(be), .eb(ge), .bla(mxb), .blb(mxg), .er(er), .ka(ka), .kb(kb));

  logic               v2;
  logic [AW-1:0]      a2;
  logic signed [63:0] s2 [16];
  logic signed [EW-1:0] e2;
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) v2 <= 1'b0; else v2 <= v1;
  always_ff @(posedge clk) begin
    a2 <= a1;
    e2 <= er;
    for (int l = 0; l < 16; l++) s2[l] <= sa[l] + sg[l];
  end

  // ---- stage 2
  logic [6:0] bl2 [16];
  logic [6:0] mx2, sh;
  logic signed [63:0] r2 [16];
  for (genvar l = 0; l < 16; l++) begin : g_s2
    wm_bitlen #(.W(64)) u_bl (.x(s2[l]), .bl(bl2[l]));
    wm_srshift #(.W(64), .WO(64)) u_sr (.x(s2[l]), .k(sh), .u(u[l]), .y(r2[l]));
  end
  always_comb begin
    mx2 = '0;
    for (int l = 0; l < 16; l++) if (bl2[l] > mx2) mx2 = bl2[l];
  end
  wm_requant_shift u_rs (.bl_max(mx2), .b16(1'b1), .s(sh));
  always_comb begin
    wv  = v2;
    wa  = a2;
    we_ = e2 + EW'(sh);
    for (int l = 0; l < 16; l++)
      wm[l] = (r2[l] > 64'sd32767) ? 16'sd32767 : ((r2[l] < -64'sd32767) ? -16'sd32767 : 16'(r2[l]));
  end
endmodule
