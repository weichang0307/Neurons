// ============================================================================================================
// wm3_ag_field: port-B address stream of a LOAD / STORE of one record field (hardware report H8.1, pattern P3)
//
// The field descriptor (generated constant logic, wm3_layout.vh fdesc) gives the region, the lane stride ls, the
// record stride rs and record variable (none, t or i), the word offset and count, the exponent entry and the
// lane rule (enabled lanes / lane 0 only / one block). Per lane the record base is
//     base[region] + lane * ls + rec * rs,        rec = var + dt   (24 for s8_tail)
// and the stream is the exponent entry (if any), then the data words base + off + w with lane-memory word
// slot + w. The s8 field of record 24 (the window tail) sits at word 1 (spec 7.3).
// Reference: rtl/v3/scripts/agen_model.py gen_field.
// ============================================================================================================
`timescale 1ns/1ps
module wm3_ag_field (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,
    input  wire [1:0]   cmd,          // 0 INFER, 1 REFRESH, 2 TRAIN_A
    input  wire [5:0]   fid,
    input  wire         store,
    input  wire [4:0]   var,          // t or i of the enclosing loop
    input  wire [7:0]   en,
    input  wire [9:0]   slot,         // lane-memory word of the vector slot
    input  wire [125:0] bases,        // 7 region bases x 18: IO, TIN, SACT, SDLT, RIN, RX0, ROUT
    input  wire         adv,
    output reg          v,
    output reg  [2:0]   kind,         // 0 word, 1 exponent entry
    output reg  [1:0]   sel,
    output reg          we,
    output reg  [7:0]   be,
    output reg  [17:0]  addr,
    output reg  [9:0]   laddr,
    output wire [2:0]   lane,
    output wire [92:0]  desc,         // the field descriptor of the running transfer (for the data path)
    output reg          done,
    output wire         busy
);
    /* verilator lint_off UNUSEDPARAM */
    `include "wm3_layout.vh"
    /* verilator lint_on UNUSEDPARAM */

    localparam [1:0] P_IDLE = 2'd0, P_LANE = 2'd1, P_EXP = 2'd2, P_DATA = 2'd3;
    reg [1:0]  ph;
    reg [92:0] d;
    assign desc = d;
    reg        st;
    reg [7:0]  en_r;
    reg [9:0]  slot_r;
    reg [2:0]  b;
    reg [17:0] lbase, offe;
    reg [6:0]  wi;
    assign busy = ph != P_IDLE;
    assign lane = b;

    wire [13:0] d_ls    = d[FD_LS +: FD_LS_W];
    wire [6:0]  d_nw    = d[FD_NW +: FD_NW_W];
    wire        d_expv  = d[FD_EXP_V];
    wire [8:0]  d_expw  = d[FD_EXP_W +: FD_EXP_W_W];
    wire [1:0]  d_expf  = d[FD_EXP_F +: FD_EXP_F_W];
    wire        d_full  = d[FD_EXP_FULL];
    wire [1:0]  d_lanes = d[FD_LANES +: FD_LANES_W];
    wire [7:0]  d_be    = d[FD_BE +: FD_BE_W];

    // the descriptor of the starting command, and its record number
    wire [92:0] nd     = fdesc({cmd, fid});
    wire [1:0]  n_var  = nd[FD_VAR +: FD_VAR_W];
    wire [4:0]  n_rec  = nd[FD_REC24] ? 5'd24 : (n_var != 2'd0 ? var + {4'd0, nd[FD_DT]} : 5'd0);
    wire [2:0]  n_reg  = nd[FD_REGION +: FD_REGION_W];
    wire [17:0] n_base = bases[18 * n_reg +: 18];
    wire [13:0] n_roff  = n_rec * nd[FD_RS +: FD_RS_W];            // rec * rs < 2^14
    wire [17:0] n_rbase = n_base + {4'd0, n_roff};
    wire [16:0] n_off  = (nd[FD_TAIL] && n_rec == 5'd24) ? 17'd1 : nd[FD_OFF +: FD_OFF_W];

    wire lane_on = (d_lanes == 2'd0) ? en_r[b] : (d_lanes == 2'd2 || en_r[0]);
    wire last_lane = (d_lanes != 2'd0) || (b == 3'd7);

    always @(*) begin
        v = 1'b0; kind = 3'd0; sel = 2'd0; we = 1'b0; be = 8'd0; addr = 18'd0; laddr = 10'd0;
        case (ph)
            P_EXP: begin
                v = 1'b1; kind = 3'd1; sel = d_expf; we = st; addr = lbase + {9'd0, d_expw};
                be = st ? (d_full ? 8'hFF : (8'h03 << {d_expf, 1'b0})) : 8'd0;
            end
            P_DATA: begin
                v = 1'b1; we = st; be = st ? d_be : 8'd0; addr = lbase + offe + {11'd0, wi};
                laddr = (d_lanes == 2'd2) ? 10'd0 : slot_r + {3'd0, wi};
            end
            default: ;
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ph <= P_IDLE; done <= 1'b0;
        end else begin
            done <= 1'b0;
            case (ph)
                P_IDLE: if (start) begin
                    d <= nd; st <= store; en_r <= en; slot_r <= slot; b <= 3'd0; wi <= 7'd0;
                    lbase <= n_rbase; offe <= {1'b0, n_off}; ph <= P_LANE;
                end
                P_LANE: begin                                   // one cycle per lane: take it or skip it
                    if (lane_on) ph <= d_expv ? P_EXP : P_DATA;
                    else if (last_lane) begin ph <= P_IDLE; done <= 1'b1; end
                    else begin b <= b + 3'd1; lbase <= lbase + {4'd0, d_ls}; end
                end
                P_EXP: if (adv) ph <= P_DATA;
                P_DATA: if (adv) begin
                    wi <= wi + 7'd1;
                    if (wi == d_nw - 7'd1) begin
                        wi <= 7'd0;
                        if (last_lane) begin ph <= P_IDLE; done <= 1'b1; end
                        else begin b <= b + 3'd1; lbase <= lbase + {4'd0, d_ls}; ph <= P_LANE; end
                    end
                end
                default: ph <= P_IDLE;
            endcase
        end
    end
endmodule
