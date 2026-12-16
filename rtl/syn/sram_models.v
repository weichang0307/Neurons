// Behavioral models of the SRAM macros SRAM_<DEPTH>x<W> (simulation of the WM_SRAM_MACRO path only; not for
// synthesis, where the macros are black boxes). Same behavior as wm_sram: 1R1W, one-cycle read latency, read
// data held until the next read, old data on a read and write of the same address.

module SRAM_16384x16 (
  input  wire CLK, RE, WE,
  input  wire [13:0] RA, WA,
  output reg  [15:0] Q,
  input  wire [15:0] D
);
  reg [15:0] mem [0:16383];
  always @(posedge CLK) begin
    if (RE) Q <= mem[RA];
    if (WE) mem[WA] <= D;
  end
endmodule

module SRAM_1024x256 (
  input  wire CLK, RE, WE,
  input  wire [9:0] RA, WA,
  output reg  [255:0] Q,
  input  wire [255:0] D
);
  reg [255:0] mem [0:1023];
  always @(posedge CLK) begin
    if (RE) Q <= mem[RA];
    if (WE) mem[WA] <= D;
  end
endmodule

module SRAM_4096x64 (
  input  wire CLK, RE, WE,
  input  wire [11:0] RA, WA,
  output reg  [63:0] Q,
  input  wire [63:0] D
);
  reg [63:0] mem [0:4095];
  always @(posedge CLK) begin
    if (RE) Q <= mem[RA];
    if (WE) mem[WA] <= D;
  end
endmodule

module SRAM_4608x32 (
  input  wire CLK, RE, WE,
  input  wire [12:0] RA, WA,
  output reg  [31:0] Q,
  input  wire [31:0] D
);
  reg [31:0] mem [0:4607];
  always @(posedge CLK) begin
    if (RE) Q <= mem[RA];
    if (WE) mem[WA] <= D;
  end
endmodule

module SRAM_16384x128 (
  input  wire CLK, RE, WE,
  input  wire [13:0] RA, WA,
  output reg  [127:0] Q,
  input  wire [127:0] D
);
  reg [127:0] mem [0:16383];
  always @(posedge CLK) begin
    if (RE) Q <= mem[RA];
    if (WE) mem[WA] <= D;
  end
endmodule

module SRAM_16384x256 (
  input  wire CLK, RE, WE,
  input  wire [13:0] RA, WA,
  output reg  [255:0] Q,
  input  wire [255:0] D
);
  reg [255:0] mem [0:16383];
  always @(posedge CLK) begin
    if (RE) Q <= mem[RA];
    if (WE) mem[WA] <= D;
  end
endmodule

module SRAM_16384x24 (
  input  wire CLK, RE, WE,
  input  wire [13:0] RA, WA,
  output reg  [23:0] Q,
  input  wire [23:0] D
);
  reg [23:0] mem [0:16383];
  always @(posedge CLK) begin
    if (RE) Q <= mem[RA];
    if (WE) mem[WA] <= D;
  end
endmodule
