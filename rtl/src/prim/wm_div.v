// Unsigned restoring divider: q = floor(n / d), r = n mod d (d != 0). One quotient bit per cycle (WN cycles).
module wm_div #(
  parameter integer WN = 64,
  parameter integer WD = 48
) (
  input wire clk,
  input wire rst_n,
  input wire start,
  input wire [WN-1:0] n,
  input wire [WD-1:0] d,
  output reg busy,
  output reg done,
  output reg [WN-1:0] q,
  output reg [WD-1:0] r
);

  localparam integer CW = $clog2(WN + 1);
  reg [WD-1:0] dd;
  reg [CW-1:0] cnt;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      busy <= 1'b0; done <= 1'b0; cnt <= 0; q <= 0; r <= 0; dd <= 0;
    end else begin
      done <= 1'b0;
      if (start) begin
        busy <= 1'b1; cnt <= WN; q <= n; r <= 0; dd <= d;
      end else if (busy) begin : calculate
        reg [WD:0] t;
        t = {r, q[WN-1]};
        if (t >= {1'b0, dd}) begin r <= (t - {1'b0, dd}); q <= {q[WN-2:0], 1'b1}; end
        else                 begin r <= t;              q <= {q[WN-2:0], 1'b0}; end
        cnt <= cnt - 1'b1;
        if (cnt == 1) begin busy <= 1'b0; done <= 1'b1; end
      end
    end
  end
endmodule
