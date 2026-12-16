`timescale 1ns/1ps
`include "tb_util.v"
// 16-lane requant: bit lengths -> vector max -> shift -> 16 lanes (the composition the requant unit uses).
module tb_requant;
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  localparam integer L = 16;
  reg signed [39:0] m[0:(L)-1];
  reg [31:0] u[0:(L)-1];
  wire signed [15:0] q[0:(L)-1];
  reg signed [15:0] eq[0:(L)-1];
  wire [6:0] bl[0:(L)-1];
  reg signed [EW-1:0] e, ee[0:(L)-1];
  wire signed [EW-1:0] e_out;
  reg stoch, b16, st_r[0:(L)-1], b_r[0:(L)-1];
  reg [6:0] blmax;
  wire [6:0] s;
  integer fd, ntest = 0, nerr = 0;
  genvar j;
  generate
  for (j = 0; j < L; j = j + 1) begin : g
    wire [5:0] m_bits;
    assign bl[j] = {1'b0, m_bits};
    wm_bitlen #(.W(40)) u_bl (.x(m[j]), .bl(m_bits));
    wm_requant_lane #(.W(40)) u_q (.m(m[j]), .s(s), .stoch(stoch), .u(u[j]), .b16(b16), .q(q[j]));
  end
  endgenerate
  always @* begin : find_max
    integer j;
    blmax = 0;
    for (j = 0; j < L; j = j + 1) if (bl[j] > blmax) blmax = bl[j];
  end
  wm_requant_shift u_s (.bl_max(blmax), .b16(b16), .s(s));
  assign e_out = e + {{(EW-7){1'b0}}, s};
  initial begin : stimulus
    integer n, j;
    `VEC_OPEN(fd, "requant")
    forever begin
      for (j = 0; j < L; j = j + 1) begin
        n = $fscanf(fd, "%h %h %h %h %h %h %h\n", m[j], e, u[j], st_r[j], b_r[j], eq[j], ee[j]);
        if (n != 7) begin
          `REPORT("requant")
          disable stimulus;
        end
      end
      stoch = st_r[0];
      b16   = b_r[0];
      #1;
      for (j = 0; j < L; j = j + 1)
        `CHECK("requant", q[j] == eq[j] && e_out == ee[j],
               ("lane %0d m=%0d s=%0d st=%0d b16=%0d got %0d/%0d exp %0d/%0d", j, m[j], s, stoch, b16,
                         q[j], e_out, eq[j], ee[j]))
    end
  end
`ifdef WM_WAVE
  initial begin
    $dumpfile("requant.vcd");
    $dumpvars(0, tb_requant);
  end
`endif
  initial begin
    #5000000;
    $display("FATAL: testbench watchdog expired");
    $finish;
  end
endmodule
