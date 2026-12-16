// requant shift: s = max(0, bitlen(max|m|) - (bits-1)); the caller supplies the vector's max bit length.
module wm_requant_shift (
  input wire [6:0] bl_max,
  input wire b16,
  output reg [6:0] s
);

  reg [6:0] keep;
  always @* begin
    keep = b16 ? 7'd15 : 7'd7;
    s    = (bl_max > keep) ? bl_max - keep : 7'd0;
  end
endmodule
