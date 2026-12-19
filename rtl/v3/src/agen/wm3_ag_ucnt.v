// ============================================================================================================
// wm3_ag_ucnt: the TRAIN_B unit counter. Walks u = 0 .. N_UNITS-1 and gives each unit's tensor and block
// (ti, R, C) for wm3_ag_grad and wm3_ag_unit, without a unit table: C counts to cb, then R to rb, then ti.
// ============================================================================================================
`timescale 1ns/1ps
module wm3_ag_ucnt (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       start,         // restarts at unit 0, also while running
    input  wire       adv,           // take the current unit
    output wire       v,
    output reg  [9:0] u,
    output reg  [4:0] ti,
    output reg  [4:0] R,
    output reg  [4:0] C,
    output reg        done
);
    /* verilator lint_off UNUSEDPARAM */
    `include "wm3_layout.vh"
    /* verilator lint_on UNUSEDPARAM */

    reg run;
    assign v = run;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            run <= 1'b0; done <= 1'b0; u <= 10'd0; ti <= 5'd0; R <= 5'd0; C <= 5'd0;
        end else begin
            done <= 1'b0;
            if (start) begin run <= 1'b1; u <= 10'd0; ti <= 5'd0; R <= 5'd0; C <= 5'd0; end   // (re)start at unit 0
            else if (run && adv) begin
                u <= u + 10'd1;
                if (C != t_cb(ti) - 5'd1) C <= C + 5'd1;
                else begin
                    C <= 5'd0;
                    if (R != t_rb(ti) - 5'd1) R <= R + 5'd1;
                    else begin R <= 5'd0; ti <= ti + 5'd1; end
                end
                if (u == N_UNITS - 10'd1) begin run <= 1'b0; done <= 1'b1; end
            end
        end
    end
endmodule
