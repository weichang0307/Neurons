// ============================================================================================================
// wm3_ag_grad: port-B address stream of a GRADUNIT (hardware report H8.1, pattern P4), the TRAIN_B record walk
// of one unit (ti, R, C):
//   the tensor's E_g entry; then per lane b, per step t (0..23):
//     the TRAIN_IN header word (only for tensors with an assimilate pair); its v_t flag (bit 31) comes back
//       L_LAT = 2 cycles later and decides whether the assimilate pairs are taken
//     per gradient pair (wm3_layout.vh gpair, spec 7.2): the delta field's exponent entry and its words of row
//       block R (up to 4), then, for a weight tile, the input field's exponent entry and its words of column
//       block C (up to 4) from the activation record (t or t+1; s8 of record 24 at word 1) or TRAIN_IN
// Record pointers are running sums (delta records are contiguous over b and t: + DLT_REC per step).
// Reference: rtl/v3/scripts/agen_model.py gen_grad.
// ============================================================================================================
`timescale 1ns/1ps
module wm3_ag_grad (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [4:0]  tensor,
    input  wire [4:0]  R,
    input  wire [4:0]  C,
    input  wire [17:0] base_sact,
    input  wire [17:0] base_sdlt,
    input  wire [17:0] base_tin,
    input  wire        adv,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [63:0] rdata,        // only bit 31 (the v_t flag of the header word) is used
    /* verilator lint_on UNUSEDSIGNAL */
    output reg         v,
    output reg  [2:0]  kind,         // 0 word, 1 exponent entry, 3 E_g entry, 4 TRAIN_IN header
    output reg  [1:0]  sub,          // 0 delta, 1 input
    output reg  [1:0]  sel,
    output reg  [17:0] addr,
    output wire [2:0]  lane,
    output wire        rlast,        // the last word of a gradient record (delta words of a bias, else input words)
    output reg         done,
    output wire        busy
);
    /* verilator lint_off UNUSEDPARAM */
    `include "wm3_layout.vh"
    /* verilator lint_on UNUSEDPARAM */

    localparam [3:0] P_IDLE = 4'd0, P_EG = 4'd1, P_BT = 4'd2, P_HDR = 4'd3, P_WV = 4'd4, P_PAIR = 4'd5,
                     P_DEXP = 4'd6, P_DW = 4'd7, P_XEXP = 4'd8, P_XW = 4'd9;
    reg [3:0]  ph;
    reg [4:0]  ti, t;
    reg [2:0]  b;
    reg [1:0]  p;
    reg [1:0]  wi;
    reg        cnt, vflag, bias;
    reg [50:0] gp0, gp1;
    reg [6:0]  r4, c4;                // 4R, 4C
    reg [17:0] dptr, tptr, aptr, tact;
    assign busy = ph != P_IDLE;
    assign lane = b;

    wire [50:0] gp = p[0] ? gp1 : gp0;
    wire        g_valid = gp[GP_VALID], g_asm = gp[GP_ASM];
    wire [3:0]  g_didx = gp[GP_DIDX +: GP_DIDX_W];
    wire [8:0]  g_doff = gp[GP_DOFF +: GP_DOFF_W];
    wire [6:0]  g_dw = gp[GP_DW +: GP_DW_W];
    wire        g_tin = gp[GP_XREG];
    wire [8:0]  g_xoff = gp[GP_XOFF +: GP_XOFF_W];
    wire [5:0]  g_xnw = gp[GP_XNW +: GP_XNW_W];
    wire        g_xexpv = gp[GP_XEXP_V];
    wire [8:0]  g_xexpw = gp[GP_XEXP_W +: GP_XEXP_W_W];
    wire [1:0]  g_xexpf = gp[GP_XEXP_F +: GP_XEXP_F_W];
    wire        g_xdt = gp[GP_XDT];
    wire        has_asm = gp0[GP_ASM] | gp1[GP_ASM];

    // words of this block: min(4, total - 4 * block) - 1
    wire [6:0] d_left = g_dw - r4;
    wire [6:0] x_left = {1'b0, g_xnw} - c4;
    wire [1:0] d_last = (d_left >= 7'd4) ? 2'd3 : d_left[1:0] - 2'd1;
    wire [1:0] x_last = (x_left >= 7'd4) ? 2'd3 : x_left[1:0] - 2'd1;
    // input record base and data offset (s8 of record 24 at word 1)
    wire        tail = !g_tin && g_xdt && t == 5'd23;
    wire [17:0] rx = g_tin ? tptr : aptr + tact + (g_xdt ? ACT_REC : 18'd0);
    wire [17:0] xoffe = tail ? 18'd1 : {9'd0, g_xoff};

    assign rlast = (ph == P_DW && bias && wi == d_last) || (ph == P_XW && wi == x_last);

    always @(*) begin
        v = 1'b1; kind = 3'd0; sub = 2'd0; sel = 2'd0; addr = 18'd0;
        case (ph)
            P_EG:   begin kind = 3'd3; sel = ti[1:0]; addr = base_sdlt + EG_OFF + {15'd0, ti[4:2]}; end
            P_HDR:  begin kind = 3'd4; sel = 2'd1; addr = tptr; end
            P_DEXP: begin kind = 3'd1; sel = g_didx[1:0]; addr = dptr + {16'd0, g_didx[3:2]}; end
            P_DW:   addr = dptr + {9'd0, g_doff} + {11'd0, r4} + {16'd0, wi};
            P_XEXP: begin kind = 3'd1; sub = 2'd1; sel = g_xexpf; addr = rx + {9'd0, g_xexpw}; end
            P_XW:   begin sub = 2'd1; addr = rx + xoffe + {11'd0, c4} + {16'd0, wi}; end
            default: v = 1'b0;
        endcase
    end

    // next step (b, t) or the end; pointers advance with it
    task next_bt;
        begin
            dptr <= dptr + DLT_REC;
            if (t != 5'd23) begin
                t <= t + 5'd1; tptr <= tptr + 18'd7; tact <= tact + ACT_REC; ph <= P_BT;
            end else if (b != 3'd7) begin
                t <= 5'd0; b <= b + 3'd1; tptr <= tptr + 18'd14; tact <= 18'd0; aptr <= aptr + ACT_LS; ph <= P_BT;
            end else begin
                ph <= P_IDLE; done <= 1'b1;
            end
        end
    endtask

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ph <= P_IDLE; done <= 1'b0;
        end else begin
            done <= 1'b0;
            case (ph)
                P_IDLE: if (start) begin
                    ti <= tensor; bias <= !t_tile(tensor); r4 <= {R, 2'b0}; c4 <= {C, 2'b0};
                    gp0 <= gpair({t_key(tensor), 1'b0}); gp1 <= gpair({t_key(tensor), 1'b1});
                    b <= 3'd0; t <= 5'd0; dptr <= base_sdlt; tptr <= base_tin; aptr <= base_sact; tact <= 18'd0;
                    ph <= P_EG;
                end
                P_EG: if (adv) ph <= P_BT;
                P_BT: begin p <= 2'd0; vflag <= 1'b0; ph <= has_asm ? P_HDR : P_PAIR; end
                P_HDR: if (adv) begin cnt <= 1'b0; ph <= P_WV; end
                P_WV: begin                                    // wait for the header word (L_LAT = 2)
                    cnt <= 1'b1;
                    if (cnt) begin vflag <= rdata[31]; ph <= P_PAIR; end
                end
                P_PAIR: begin                                  // take, skip or finish the pair p
                    if (p == 2'd2 || !g_valid) next_bt;
                    else if (g_asm && !vflag) p <= p + 2'd1;
                    else begin wi <= 2'd0; ph <= P_DEXP; end
                end
                P_DEXP: if (adv) ph <= P_DW;
                P_DW: if (adv) begin
                    wi <= wi + 2'd1;
                    if (wi == d_last) begin
                        wi <= 2'd0;
                        if (bias) begin p <= p + 2'd1; ph <= P_PAIR; end
                        else ph <= g_xexpv ? P_XEXP : P_XW;
                    end
                end
                P_XEXP: if (adv) ph <= P_XW;
                P_XW: if (adv) begin
                    wi <= wi + 2'd1;
                    if (wi == x_last) begin wi <= 2'd0; p <= p + 2'd1; ph <= P_PAIR; end
                end
                default: ph <= P_IDLE;
            endcase
        end
    end
endmodule
