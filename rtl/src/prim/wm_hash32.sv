// hash32 (lowbias32), pipelined: 3 register stages (after each multiply, then output). 1 draw per cycle.
module wm_hash32 (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        in_valid,
  input  logic [31:0] x,
  output logic        out_valid,
  output logic [31:0] h
);
  logic [31:0] s1, s2;
  logic        v1, v2;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      {v1, v2, out_valid} <= '0;
    end else begin
      v1 <= in_valid;
      v2 <= v1;
      out_valid <= v2;
    end
  end
  always_ff @(posedge clk) begin
    s1 <= (x ^ (x >> 16)) * 32'h7FEB352D;
    s2 <= (s1 ^ (s1 >> 15)) * 32'h846CA68B;
    h  <= s2 ^ (s2 >> 16);
  end
endmodule
