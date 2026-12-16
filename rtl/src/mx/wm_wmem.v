// Weight memory: 16 single-port banks of 16-bit words with a diagonal skew, so a 16-element tile row and a
// 16-element tile column are both one conflict-free read (modes F and B share one copy of W).
// Layout of an R x C tensor at base: column tile t = c / 16; element (r, c) lives in bank (r + c) mod 16 at
// address base + t*R + r. Row read (col = 0): all banks at raddr, word l = column l of that row.
// Column read (col = 1): raddr = base + t*R + r0 (r0 a multiple of 16), bank j at raddr + ((j - rot) mod 16);
// word l = row r0 + l. rot = row mod 16 (row read) or column mod 16 (column read). One cycle read latency.
module wm_wmem
#(
  parameter integer DEPTH = 4096
) (
  input wire clk,
  input wire re,
  input wire col,
  input wire [$clog2(DEPTH)-1:0] raddr,
  input wire [3:0] rot,
  output reg [255:0] rdata,
  // row write (host LOAD, optimizer): word l = column l of row waddr's tile row, rotation = row mod 16
  input wire we,
  input wire [$clog2(DEPTH)-1:0] waddr,
  input wire [3:0] wrot,
  input wire [255:0] wdata
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  localparam integer AW = $clog2(DEPTH);

  // Explicit width and signedness of intermediate results.
  function automatic signed [3:0] to_s4(input signed [3:0] value);
    to_s4 = value;
  endfunction
  function automatic [AW-1:0] to_uAW(input [AW-1:0] value);
    to_uAW = value;
  endfunction

`ifdef WM_SRAM_MACRO
  wire [255:0] qf;
  reg  [3:0]   rot_q;
  genvar j;
  generate
    for (j = 0; j < 16; j = j + 1) begin : g_bank
      wire [3:0]    off = j - rot;                 // bank j reads raddr + ((j - rot) mod 16) in a column read
      wire [3:0]    wl  = j - wrot;                // bank j takes write word l = (j - wrot) mod 16
      wire [AW-1:0] ra  = col ? raddr + {{(AW-4){1'b0}}, off} : raddr;
      wm_sram #(.DEPTH(DEPTH), .W(16)) u_bank (
        .clk(clk), .re(re), .raddr(ra), .rdata(qf[16*j +: 16]),
        .we(we), .waddr(waddr), .wdata(wdata[16*wl +: 16]));
    end
  endgenerate
  always @(posedge clk) if (re) rot_q <= rot;
  always @* begin : rd_rot
    integer l;
    reg [3:0] b;
    for (l = 0; l < 16; l = l + 1) begin b = l + rot_q; rdata[16*l +: 16] = qf[16*b +: 16]; end
  end
`else
  reg [15:0] mem[0:15][0:(DEPTH)-1];      // behavioral banks (replaced by SRAM macros in synthesis)
  reg [15:0] q[0:15];
  reg [3:0] rot_q;
  always @(posedge clk) begin : loop_l_1
    integer l;
    if (re) begin : loop_j_2
      integer j;
      for (j = 0; j < 16; j = j + 1) begin : calc_3
        reg [AW-1:0] a;
        a = col ? raddr + to_uAW((to_s4(j) - rot) & 4'hF) : raddr;
        q[j] <= mem[j][a];
      end
      rot_q <= rot;
    end
    if (we) for (l = 0; l < 16; l = l + 1) mem[to_s4(l) + wrot][waddr] <= $signed(wdata[16*l +: 16]);
  end
  always @* begin : loop_l_4 integer l; for (l = 0; l < 16; l = l + 1) rdata[16*l +: 16] = $signed(q[to_s4(l) + rot_q]); end
`endif
endmodule
