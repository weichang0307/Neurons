// Number of bits of |x| (0 for x = 0). bitlen(-2^(W-1)) = W.
module wm_bitlen #(
  parameter  int W  = 40,
  localparam int BW = $clog2(W + 1)
) (
  input  logic signed [W-1:0] x,
  output logic        [BW-1:0] bl
);
  logic [W-1:0] a;
  always_comb begin
    a  = x[W-1] ? W'(-x) : W'(x);
    bl = '0;
    for (int i = 0; i < W; i++) if (a[i]) bl = BW'(i + 1);
  end
endmodule
