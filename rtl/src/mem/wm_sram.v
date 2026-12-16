// Generic SRAM: one read port, one write port, one-cycle read latency, read data held until the next read.
// A read and a write of the same address in one cycle returns the old data.
//
// Simulation (default): behavioral array.
// Synthesis (+define+WM_SRAM_MACRO): instantiates a fixed-name macro SRAM_<DEPTH>x<W> per shape. Design Compiler
// leaves these unresolved, i.e. as black boxes (area from the memory compiler / estimate, not from DC). For a
// simulation of the macro path, syn/sram_models.v supplies behavioral SRAM_* modules.
// Macro port convention: CLK, RE, RA, Q (read), WE, WA, D (write); all active high.
module wm_sram #(
  parameter integer DEPTH = 1024,
  parameter integer W     = 32
) (
  input  wire                     clk,
  input  wire                     re,
  input  wire [$clog2(DEPTH)-1:0] raddr,
  output wire [W-1:0]             rdata,
  input  wire                     we,
  input  wire [$clog2(DEPTH)-1:0] waddr,
  input  wire [W-1:0]             wdata
);
`ifdef WM_SRAM_MACRO
  generate
    if (DEPTH == 16384 && W == 16) begin : g_m          // weight bank
      SRAM_16384x16  u_m (.CLK(clk), .RE(re), .RA(raddr), .Q(rdata), .WE(we), .WA(waddr), .D(wdata));
    end else if (DEPTH == 1024 && W == 256) begin : g_m // lane bank
      SRAM_1024x256  u_m (.CLK(clk), .RE(re), .RA(raddr), .Q(rdata), .WE(we), .WA(waddr), .D(wdata));
    end else if (DEPTH == 4096 && W == 64) begin : g_m  // microcode
      SRAM_4096x64   u_m (.CLK(clk), .RE(re), .RA(raddr), .Q(rdata), .WE(we), .WA(waddr), .D(wdata));
    end else if (DEPTH == 4608 && W == 32) begin : g_m  // stage slot
      SRAM_4608x32   u_m (.CLK(clk), .RE(re), .RA(raddr), .Q(rdata), .WE(we), .WA(waddr), .D(wdata));
    end else if (DEPTH == 16384 && W == 128) begin : g_m // AdamW m bytes / codes
      SRAM_16384x128 u_m (.CLK(clk), .RE(re), .RA(raddr), .Q(rdata), .WE(we), .WA(waddr), .D(wdata));
    end else if (DEPTH == 16384 && W == 256) begin : g_m // gradient mantissas
      SRAM_16384x256 u_m (.CLK(clk), .RE(re), .RA(raddr), .Q(rdata), .WE(we), .WA(waddr), .D(wdata));
    end else if (DEPTH == 16384 && W == 24) begin : g_m  // gradient exponents
      SRAM_16384x24  u_m (.CLK(clk), .RE(re), .RA(raddr), .Q(rdata), .WE(we), .WA(waddr), .D(wdata));
    end else begin : g_m
      wm_sram_shape_not_supported u_m ();
    end
  endgenerate
`else
  reg [W-1:0] mem [0:DEPTH-1];
  reg [W-1:0] q;
  assign rdata = q;
  always @(posedge clk) begin
    if (re) q <= mem[raddr];
    if (we) mem[waddr] <= wdata;
  end
`endif
endmodule
