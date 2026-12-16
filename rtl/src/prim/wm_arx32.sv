// ARX counter hash (streams 3-4): ROUNDS Speck32-style rounds, one pipeline stage per round when PIPE = 1.
module wm_arx32
  import wm_pkg::*;
#(
  parameter int ROUNDS = 6,
  parameter bit PIPE   = 1
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic [15:0] keys [ROUNDS],
  input  logic        in_valid,
  input  logic [31:0] x,
  output logic        out_valid,
  output logic [31:0] h
);
  logic [31:0] st [ROUNDS+1];
  logic        vl [ROUNDS+1];
  assign st[0] = x;
  assign vl[0] = in_valid;
  for (genvar r = 0; r < ROUNDS; r++) begin : g_round
    if (PIPE) begin : g_ff
      always_ff @(posedge clk) st[r+1] <= arx_round(st[r], keys[r]);
      always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) vl[r+1] <= 1'b0; else vl[r+1] <= vl[r];
    end else begin : g_comb
      assign st[r+1] = arx_round(st[r], keys[r]);
      assign vl[r+1] = vl[r];
    end
  end
  assign h         = st[ROUNDS];
  assign out_valid = vl[ROUNDS];
endmodule
