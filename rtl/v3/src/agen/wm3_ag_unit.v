// ============================================================================================================
// wm3_ag_unit: port-B address stream of a UNITIO (hardware report H8.1, pattern P5): one AdamW unit's
//   W exponent entry, W words (64 for a tile, 4 for a bias block), m exponent entry, m words (32 / 2),
//   sqrt(v) code words (32 / 2), unit top entry; load or store.
// The lane-memory side: TRAIN_B unit elements are lane-interleaved (element 8k + l in lane l, position k).
// A W word (4 elements of 16 bit) fills 4 lanes at one position, so 8 consecutive W words fill one lane word in
// all 8 banks: laddr = slot + w / 8, gather position w mod 8. An m / code word (8 elements of 8 bit) is one
// position of all 8 lanes: laddr = slot + w / 4, position w mod 4. A fixed-wiring gather / scatter buffer of
// one lane word per bank (512 bit) sits between port B and port L (H8 note on UNITIO).
// Reference: rtl/v3/scripts/agen_model.py gen_unit.
// ============================================================================================================
`timescale 1ns/1ps
module wm3_ag_unit (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [9:0]  unit,
    input  wire [4:0]  tensor,
    input  wire        store,
    input  wire [29:0] slots,        // lane-memory words of the W, m and code slots (10 bit each)
    input  wire [17:0] base_w,
    input  wire [17:0] base_opt,
    input  wire        adv,
    output reg         v,
    output reg  [2:0]  kind,
    output reg  [1:0]  sub,          // 0 W, 1 m, 2 code / top
    output reg  [1:0]  sel,
    output reg         we,
    output reg  [7:0]  be,
    output reg  [17:0] addr,
    output reg  [9:0]  laddr,
    output reg  [2:0]  lane,         // gather position
    output reg         done,
    output wire        busy
);
    /* verilator lint_off UNUSEDPARAM */
    `include "wm3_layout.vh"
    /* verilator lint_on UNUSEDPARAM */

    localparam [2:0] P_IDLE = 3'd0, P_WE = 3'd1, P_WW = 3'd2, P_ME = 3'd3, P_MW = 3'd4, P_CW = 3'd5, P_TE = 3'd6;
    reg [2:0]  ph;
    reg [9:0]  u;
    reg        st, tile;
    reg [17:0] woff, ooff;
    reg [5:0]  wi;
    reg [29:0] sl;
    assign busy = ph != P_IDLE;

    wire [9:0] du = unit - t_u0(tensor);
    wire       nt = t_tile(tensor);
    wire [5:0] w_last = tile ? 6'd63 : 6'd3;
    wire [5:0] o_last = tile ? 6'd31 : 6'd1;
    wire [7:0] ebe = st ? (8'h03 << {u[1:0], 1'b0}) : 8'd0;
    wire [17:0] eix = {10'd0, u[9:2]};

    always @(*) begin
        v = 1'b1; kind = 3'd0; sub = 2'd0; sel = 2'd0; we = st; be = st ? 8'hFF : 8'd0; addr = 18'd0;
        laddr = 10'd0; lane = 3'd0;
        case (ph)
            P_WE: begin kind = 3'd1; sel = u[1:0]; be = ebe; addr = base_w + W_EXP_OFF + eix; end
            P_WW: begin addr = base_w + woff + {12'd0, wi}; laddr = sl[9:0] + {7'd0, wi[5:3]}; lane = wi[2:0]; end
            P_ME: begin kind = 3'd1; sub = 2'd1; sel = u[1:0]; be = ebe; addr = base_opt + O_MEXP_OFF + eix; end
            P_MW: begin
                sub = 2'd1; addr = base_opt + ooff + {12'd0, wi};
                laddr = sl[19:10] + {6'd0, wi[5:2]}; lane = {1'b0, wi[1:0]};
            end
            P_CW: begin
                sub = 2'd2; addr = base_opt + O_V0 + ooff + {12'd0, wi};
                laddr = sl[29:20] + {6'd0, wi[5:2]}; lane = {1'b0, wi[1:0]};
            end
            P_TE: begin kind = 3'd1; sub = 2'd2; sel = u[1:0]; be = ebe; addr = base_opt + O_TOP_OFF + eix; end
            default: begin v = 1'b0; we = 1'b0; be = 8'd0; end
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ph <= P_IDLE; done <= 1'b0;
        end else begin
            done <= 1'b0;
            if (ph == P_IDLE) begin
                if (start) begin
                    u <= unit; st <= store; tile <= nt; sl <= slots; wi <= 6'd0;
                    woff <= t_uoff(tensor) + (nt ? {2'd0, du, 6'd0} : {6'd0, du, 2'd0});
                    ooff <= t_omoff(tensor) + (nt ? {3'd0, du, 5'd0} : {7'd0, du, 1'b0});
                    ph <= P_WE;
                end
            end else if (adv) begin
                wi <= wi + 6'd1;
                case (ph)
                    P_WE: begin wi <= 6'd0; ph <= P_WW; end
                    P_WW: if (wi == w_last) begin wi <= 6'd0; ph <= P_ME; end
                    P_ME: begin wi <= 6'd0; ph <= P_MW; end
                    P_MW: if (wi == o_last) begin wi <= 6'd0; ph <= P_CW; end
                    P_CW: if (wi == o_last) begin wi <= 6'd0; ph <= P_TE; end
                    P_TE: begin ph <= P_IDLE; done <= 1'b1; end
                    default: ph <= P_IDLE;
                endcase
            end
        end
    end
endmodule
