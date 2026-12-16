// Weight memory: 16 single-port banks of 16-bit words with a diagonal skew, so a 16-element tile row and a
// 16-element tile column are both one conflict-free read (modes F and B share one copy of W).
// Layout of an R x C tensor at base: column tile t = c / 16; element (r, c) lives in bank (r + c) mod 16 at
// address base + t*R + r. Row read (col = 0): all banks at raddr, word l = column l of that row.
// Column read (col = 1): raddr = base + t*R + r0 (r0 a multiple of 16), bank j at raddr + ((j - rot) mod 16);
// word l = row r0 + l. rot = row mod 16 (row read) or column mod 16 (column read). One cycle read latency.
module wm_wmem
  import wm_pkg::*;
#(
  parameter int DEPTH = 4096,
  localparam int AW = $clog2(DEPTH)
) (
  input  logic                clk,
  input  logic                re,
  input  logic                col,
  input  logic [AW-1:0]       raddr,
  input  logic [3:0]          rot,
  output logic signed [15:0]  rdata [16],
  // row write (host LOAD, optimizer): word l = column l of row waddr's tile row, rotation = row mod 16
  input  logic                we,
  input  logic [AW-1:0]       waddr,
  input  logic [3:0]          wrot,
  input  logic signed [15:0]  wdata [16]
);
  logic [15:0] mem [16][DEPTH];      // behavioral banks (replaced by SRAM macros in synthesis)
  logic [15:0] q   [16];
  logic [3:0]  rot_q;
  always_ff @(posedge clk) begin
    if (re) begin
      for (int j = 0; j < 16; j++) begin
        logic [AW-1:0] a;
        a = col ? raddr + AW'((4'(j) - rot) & 4'hF) : raddr;
        q[j] <= mem[j][a];
      end
      rot_q <= rot;
    end
    if (we) for (int l = 0; l < 16; l++) mem[4'(l) + wrot][waddr] <= wdata[l];
  end
  always_comb for (int l = 0; l < 16; l++) rdata[l] = $signed(q[4'(l) + rot_q]);
endmodule
