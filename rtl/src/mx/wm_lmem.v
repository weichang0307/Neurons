// Lane memory: 8 lane banks, each word = 16 elements x 16 bits (one vector slice). One read address shared by
// all lanes (every lane returns its word), one write port (one lane per cycle). One cycle read latency.
module wm_lmem #(
  parameter integer DEPTH = 1024
) (
  input wire clk,
  input wire re,
  input wire [$clog2(DEPTH)-1:0] raddr,
  output reg [2047:0] rdata,
  input wire we,
  input wire [2:0] wlane,
  input wire [$clog2(DEPTH)-1:0] waddr,
  input wire [255:0] wdata
);
  localparam integer AW = $clog2(DEPTH);

`ifdef WM_SRAM_MACRO
  wire [2047:0] qf;
  genvar b;
  generate
    for (b = 0; b < 8; b = b + 1) begin : g_bank
      wm_sram #(.DEPTH(DEPTH), .W(256)) u_bank (
        .clk(clk), .re(re), .raddr(raddr), .rdata(qf[256*b +: 256]),
        .we(we && wlane == b), .waddr(waddr), .wdata(wdata));
    end
  endgenerate
  always @* rdata = qf;
`else
  reg [255:0] mem[0:7][0:(DEPTH)-1];
  reg [255:0] q[0:7];
  always @(posedge clk) begin : loop_b_l_1
    integer b, l;
    if (re) for (b = 0; b < 8; b = b + 1) q[b] <= mem[b][raddr];
    if (we) for (l = 0; l < 16; l = l + 1) mem[wlane][waddr][16*l +: 16] <= $signed(wdata[16*l +: 16]);
  end
  always @* begin : loop_b_l_2 integer b, l; for (b = 0; b < 8; b = b + 1) for (l = 0; l < 16; l = l + 1) rdata[16*((b)*16 + (l)) +: 16] = $signed(q[b][16*l +: 16]); end
`endif
endmodule
