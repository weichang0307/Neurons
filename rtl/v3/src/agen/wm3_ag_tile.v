// ============================================================================================================
// wm3_ag_tile: port-B address stream of a MATVEC (hardware report H8.1, patterns P1 and P2)
//
// For W tensor `tensor`: E_T first; then
//   mode 1 (y = W x):    per row block R: the bias block's exponent entry and its 4 words, then per tile C of
//                        the row the tile's exponent entry and its 64 words (tiles follow each other in SRAM)
//   mode 2 (y = W^T x):  per column block C, per row block R: the tile's exponent entry and its 64 words
//                        (next R = + cb * 64 words)
// One access per cycle while `adv` is high (the consumer takes it). Incremental pointers, no multiplier.
// Reference: rtl/v3/scripts/agen_model.py gen_tile.
// ============================================================================================================
`timescale 1ns/1ps
module wm3_ag_tile (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [4:0]  tensor,
    input  wire        mode2,
    input  wire [17:0] base_w,
    input  wire        adv,
    output reg         v,
    output reg  [2:0]  kind,         // 0 word, 1 exponent entry, 2 E_T entry
    output reg  [1:0]  sub,          // 0 tile, 1 bias
    output reg  [1:0]  sel,          // 16-bit field of an entry
    output reg  [17:0] addr,
    output reg         done,
    output wire        busy
);
    /* verilator lint_off UNUSEDPARAM */
    `include "wm3_layout.vh"
    /* verilator lint_on UNUSEDPARAM */

    localparam [2:0] P_IDLE = 3'd0, P_ET = 3'd1, P_BEXP = 3'd2, P_BW = 3'd3, P_TEXP = 3'd4, P_TW = 3'd5;
    reg [2:0]  ph;
    reg        m2;
    reg [4:0]  ti, rb, cb, R, C;
    reg [5:0]  w;
    reg [17:0] tbase, colbase, bptr, cb64;
    reg [9:0]  tu, colu, bu;
    assign busy = ph != P_IDLE;

    always @(*) begin
        v = 1'b1; kind = 3'd0; sub = 2'd0; sel = 2'd0; addr = 18'd0;
        case (ph)
            P_ET:   begin kind = 3'd2; sel = ti[1:0]; addr = base_w + W_ET_OFF + {15'd0, ti[4:2]}; end
            P_BEXP: begin kind = 3'd1; sub = 2'd1; sel = bu[1:0]; addr = base_w + W_EXP_OFF + {10'd0, bu[9:2]}; end
            P_BW:   begin sub = 2'd1; addr = base_w + bptr; end
            P_TEXP: begin kind = 3'd1; sel = tu[1:0]; addr = base_w + W_EXP_OFF + {10'd0, tu[9:2]}; end
            P_TW:   addr = base_w + tbase + {12'd0, w};
            default: v = 1'b0;
        endcase
    end

    wire last_r = (R == rb - 5'd1);
    wire last_c = (C == cb - 5'd1);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ph <= P_IDLE; done <= 1'b0;
        end else begin
            done <= 1'b0;
            if (ph == P_IDLE) begin
                if (start) begin
                    ti <= tensor; m2 <= mode2; rb <= t_rb(tensor); cb <= t_cb(tensor); R <= 5'd0; C <= 5'd0;
                    w <= 6'd0; tbase <= t_uoff(tensor); colbase <= t_uoff(tensor); tu <= t_u0(tensor);
                    colu <= t_u0(tensor); bu <= t_u0(t_bias(tensor)); bptr <= t_uoff(t_bias(tensor));
                    cb64 <= {7'd0, t_cb(tensor), 6'd0};
                    ph <= P_ET;
                end
            end else if (adv) begin
                case (ph)
                    P_ET: ph <= m2 ? P_TEXP : P_BEXP;
                    P_BEXP: begin w <= 6'd0; ph <= P_BW; end
                    P_BW: begin
                        bptr <= bptr + 18'd1;
                        w <= w + 6'd1;
                        if (w == 6'd3) begin w <= 6'd0; bu <= bu + 10'd1; ph <= P_TEXP; end
                    end
                    P_TEXP: begin w <= 6'd0; ph <= P_TW; end
                    P_TW: begin
                        w <= w + 6'd1;
                        if (w == 6'd63) begin
                            w <= 6'd0;
                            if (!m2) begin                         // row-block major: the next tile follows
                                tbase <= tbase + 18'd64; tu <= tu + 10'd1;
                                if (!last_c) begin C <= C + 5'd1; ph <= P_TEXP; end
                                else if (!last_r) begin C <= 5'd0; R <= R + 5'd1; ph <= P_BEXP; end
                                else begin ph <= P_IDLE; done <= 1'b1; end
                            end else begin                         // column-block major
                                if (!last_r) begin
                                    R <= R + 5'd1; tbase <= tbase + cb64; tu <= tu + {5'd0, cb}; ph <= P_TEXP;
                                end else if (!last_c) begin
                                    R <= 5'd0; C <= C + 5'd1; tbase <= colbase + 18'd64; colbase <= colbase + 18'd64;
                                    tu <= colu + 10'd1; colu <= colu + 10'd1; ph <= P_TEXP;
                                end else begin ph <= P_IDLE; done <= 1'b1; end
                            end
                        end
                    end
                    default: ph <= P_IDLE;
                endcase
            end
        end
    end
endmodule
