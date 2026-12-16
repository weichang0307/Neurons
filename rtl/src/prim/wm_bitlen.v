// Number of bits of |x| (0 for x = 0). bitlen(-2^(W-1)) = W.
module wm_bitlen #(
  parameter integer W  = 40
) (
  input wire signed [W-1:0] x,
  output reg [$clog2(W + 1)-1:0] bl
);
  localparam integer BW = $clog2(W + 1);

  reg [W-1:0] a;
  integer i;
  always @* begin
    a  = x[W-1] ? -x : x;
    bl = {BW{1'b0}};
    for (i = 0; i < W; i = i + 1) begin
      if (a[i]) bl = i + 1;
    end
  end
endmodule
