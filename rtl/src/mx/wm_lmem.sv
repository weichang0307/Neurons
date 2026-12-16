// Lane memory: 8 lane banks, each word = 16 elements x 16 bits (one vector slice). One read address shared by
// all lanes (every lane returns its word), one write port (one lane per cycle). One cycle read latency.
module wm_lmem #(
  parameter int DEPTH = 1024,
  localparam int AW = $clog2(DEPTH)
) (
  input  logic               clk,
  input  logic               re,
  input  logic [AW-1:0]      raddr,
  output logic signed [15:0] rdata [8][16],
  input  logic               we,
  input  logic [2:0]         wlane,
  input  logic [AW-1:0]      waddr,
  input  logic signed [15:0] wdata [16]
);
  logic [255:0] mem [8][DEPTH];
  logic [255:0] q   [8];
  always_ff @(posedge clk) begin
    if (re) for (int b = 0; b < 8; b++) q[b] <= mem[b][raddr];
    if (we) for (int l = 0; l < 16; l++) mem[wlane][waddr][16*l +: 16] <= wdata[l];
  end
  always_comb for (int b = 0; b < 8; b++) for (int l = 0; l < 16; l++) rdata[b][l] = $signed(q[b][16*l +: 16]);
endmodule
