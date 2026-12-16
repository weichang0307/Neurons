// Unsigned restoring divider: q = floor(n / d), r = n mod d (d != 0). One quotient bit per cycle (WN cycles).
module wm_div #(
  parameter int WN = 64,
  parameter int WD = 48
) (
  input  logic          clk,
  input  logic          rst_n,
  input  logic          start,
  input  logic [WN-1:0] n,
  input  logic [WD-1:0] d,
  output logic          busy,
  output logic          done,
  output logic [WN-1:0] q,
  output logic [WD-1:0] r
);
  localparam int CW = $clog2(WN + 1);
  logic [WD-1:0] dd;
  logic [CW-1:0] cnt;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      busy <= 1'b0; done <= 1'b0; cnt <= '0; q <= '0; r <= '0; dd <= '0;
    end else begin
      done <= 1'b0;
      if (start) begin
        busy <= 1'b1; cnt <= CW'(WN); q <= n; r <= '0; dd <= d;
      end else if (busy) begin
        logic [WD:0] t;
        t = {r, q[WN-1]};
        if (t >= {1'b0, dd}) begin r <= WD'(t - {1'b0, dd}); q <= {q[WN-2:0], 1'b1}; end
        else                 begin r <= WD'(t);              q <= {q[WN-2:0], 1'b0}; end
        cnt <= cnt - 1'b1;
        if (cnt == 1) begin busy <= 1'b0; done <= 1'b1; end
      end
    end
  end
endmodule
