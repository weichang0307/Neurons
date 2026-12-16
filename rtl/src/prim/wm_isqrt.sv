// floor(sqrt(v)), exact; digit-by-digit, one result bit per cycle (W/2 cycles after start).
module wm_isqrt #(
  parameter int W = 96          // operand width (even)
) (
  input  logic             clk,
  input  logic             rst_n,
  input  logic             start,
  input  logic [W-1:0]     v,
  output logic             busy,
  output logic             done,     // one-cycle pulse, root valid from then until the next start
  output logic [W/2-1:0]   root
);
  localparam int CW = $clog2(W / 2 + 1);
  logic [W-1:0]   rem_v;            // remaining operand bits, consumed two at a time from the top
  logic [W/2+1:0] rem;              // partial remainder
  logic [CW-1:0]  cnt;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      busy <= 1'b0; done <= 1'b0; cnt <= '0; rem <= '0; root <= '0; rem_v <= '0;
    end else begin
      done <= 1'b0;
      if (start) begin
        busy <= 1'b1; cnt <= CW'(W / 2); rem <= '0; root <= '0; rem_v <= v;
      end else if (busy) begin
        logic [W/2+3:0] r2, trial;
        r2    = {rem, rem_v[W-1:W-2]};
        trial = (W/2+4)'({root, 2'b01});
        if (r2 >= trial) begin rem <= (W/2+2)'(r2 - trial); root <= {root[W/2-2:0], 1'b1}; end
        else             begin rem <= (W/2+2)'(r2);         root <= {root[W/2-2:0], 1'b0}; end
        rem_v <= rem_v << 2;
        cnt   <= cnt - 1'b1;
        if (cnt == 1) begin busy <= 1'b0; done <= 1'b1; end
      end
    end
  end
endmodule
