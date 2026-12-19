// ============================================================================================================
// wm3_jx_gu: the GRADUNIT job of TRAIN_B (hardware report H3.9, §12.5 integration): Delta-W of one unit
// (tensor, row block R, column block C) from the gradient records, rounded to 16 bits. Reference:
// golden_v3.weight_grad.
//   The record walk (wm3_ag_grad) fills a 2-entry record buffer: per record the delta block (16 values, its
//   exponent) and, for a weight tile, the input block (16 values, its exponent); missing words stay 0 (padding).
//   Per record of a tile: 16 OUTER issues (delta_i times the 16 inputs, into accumulator row i); of a bias:
//   one issue (1 times the 16 deltas, into row 0; H3.10). Shift E_g - (e_delta + e_input), saturating 40-bit
//   accumulators. A record whose words are in starts right after the previous one.
//   W_a's input is TRAIN_IN's 16-bit a, re-rounded per record to 8 bits (nearest, exponent -14 + s; G10).
//   Then two drains: the first finds bitlen(max |acc|) (OR of the magnitudes), the second rounds every value
//   to 16 bits (s = max(0, bitlen - 15), round half up, saturated) and writes it lane-interleaved: element
//   i = 8k + l of the unit (tile: i = 16 row + column; bias: row 0) to lane l, position k of the slot d.
//   Exponent E_g + s.
// ============================================================================================================
`timescale 1ns/1ps
// buses whose fields are used in part, and status outputs of sub-blocks that the job does not need
/* verilator lint_off UNUSEDSIGNAL */
module wm3_jx_gu (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [4:0]    tensor,
    input  wire [4:0]    R,
    input  wire [4:0]    C,
    input  wire [11:0]   d_addr,
    input  wire [17:0]   base_sact,
    input  wire [17:0]   base_sdlt,
    input  wire [17:0]   base_tin,
    output reg           done,
    output wire          b_en,
    output wire [17:0]   b_addr,
    input  wire [63:0]   b_rdata,
    output reg           l_en,
    output reg  [7:0]    l_we,
    output reg  [9:0]    l_addr,
    output reg  [511:0]  l_wdata,
    output reg           m_valid,
    output reg  [3:0]    m_sel,
    output reg  [5:0]    m_shift,
    output reg  [31:0]   m_a,
    output reg  [255:0]  m_b,
    output reg           m_clr,
    output reg           m_drain,
    input  wire [639:0]  m_out,
    output reg           ef_we,
    output reg  [127:0]  ef_val
);
    /* verilator lint_off UNUSEDPARAM */
    `include "wm3_layout.vh"
    /* verilator lint_on UNUSEDPARAM */

    // ---------------------------------------------------------------- producer: the record walk
    wire        g_v, g_done, g_busy, g_rlast;
    wire [2:0]  g_kind, g_lane;
    wire [1:0]  g_sub, g_sel;
    wire [17:0] g_addr;
    reg         run, bias, tin, clr1;
    reg  [1:0]  nalloc, ready;
    reg         fslot, cslot;
    reg  [1:0]  pw;
    wire        is_dexp = g_kind == 3'd1 && g_sub == 2'd0;
    wire        g_adv = run && g_v && !(is_dexp && nalloc == 2'd2);
    wm3_ag_grad u_ag (.clk(clk), .rst_n(rst_n), .start(start), .tensor(tensor), .R(R), .C(C), .base_sact(base_sact),
        .base_sdlt(base_sdlt), .base_tin(base_tin), .adv(g_adv), .rdata(b_rdata), .v(g_v), .kind(g_kind),
        .sub(g_sub), .sel(g_sel), .addr(g_addr), .lane(g_lane), .rlast(g_rlast), .done(g_done), .busy(g_busy));
    assign b_en = g_adv;
    assign b_addr = g_addr;

    reg        q1v, q2v, q1r, q2r, q1t, q2t;
    reg [2:0]  q1k, q2k;
    reg [1:0]  q1u, q2u, q1s, q2s, q1w, q2w;
    reg [15:0] dbuf [0:31];                              // slot s, value i at 16 s + i
    reg [15:0] xbuf [0:31];
    reg [15:0] edb [0:1];
    reg [15:0] exb [0:1];
    reg [15:0] eg;

    // ---------------------------------------------------------------- consumer
    localparam [3:0] C_IDLE = 4'd0, C_REC = 4'd1, C_ISS = 4'd2, C_WAIT = 4'd3, C_D1 = 4'd4, C_D2 = 4'd5,
                     C_FIN = 4'd6, C_EF = 4'd7, C_A8 = 4'd8;
    reg [3:0]  cs;
    reg [3:0]  i;                                        // delta row of the issue
    reg [4:0]  rw;                                        // drain row
    reg        dv1;
    reg [3:0]  dr1;
    reg [1:0]  wcnt;
    reg        gdone;                                    // the walk has ended
    reg [38:0] mag;                                      // OR of |acc|
    reg [5:0]  s;
    reg [9:0]  dw;                                       // the slot's first lane word
    wire       ilast = bias || i == 4'd15;               // a bias record is one issue (H3.10)
    wire [3:0] rl = bias ? 4'd0 : 4'd15;                 // the last drained row
    reg [255:0] keep_even;                               // an even row's rounded values (16 x 16 bit)
    wire signed [17:0] esum = $signed({{2{edb[cslot][15]}}, edb[cslot]}) + (bias ? 18'sd0 : $signed({{2{exb[cslot][15]}}, exb[cslot]}));
    wire signed [17:0] shf = $signed({{2{eg[15]}}, eg}) - esum;

    integer l, q;
    always @(*) begin
        m_valid = cs == C_ISS; m_sel = cs == C_ISS ? i : rw[3:0];
        m_shift = shf > 18'sd63 ? 6'd63 : shf[5:0];
        m_a = {16'd0, bias ? 16'd1 : dbuf[{cslot, i}]};
        m_b = 256'd0;
        for (l = 0; l < 16; l = l + 1) m_b[16 * l +: 16] = bias ? dbuf[{cslot, l[3:0]}] : xbuf[{cslot, l[3:0]}];
        m_clr = clr1;                                    // the cycle after start (the core's port select is set)
        m_drain = (cs == C_D1 || cs == C_D2) && !rw[4] && (!bias || rw == 5'd0);
    end

    // bitlen of the magnitude OR, the rounding shift
    function [5:0] bitlen;
        input [38:0] x;
        integer k;
        begin
            bitlen = 6'd0;
            for (k = 0; k < 39; k = k + 1) if (x[k]) bitlen = k[5:0] + 6'd1;
        end
    endfunction
    function [15:0] rnd;                                  // rsr(x, s) saturated to +-32767
        input [39:0] x;
        input [5:0] sh;
        reg signed [40:0] y;
        begin
            y = ($signed({x[39], x}) + (sh == 6'd0 ? 41'sd0 : ($signed(41'd1) <<< (sh - 6'd1)))) >>> sh;
            rnd = y > 41'sd32767 ? 16'sd32767 : y < -41'sd32767 ? -16'sd32767 : y[15:0];
        end
    endfunction
    function [38:0] mabs;
        input [39:0] x;
        begin
            mabs = x[39] ? (~x[38:0] + 39'd1) : x[38:0];
        end
    endfunction

    // magnitude OR of a drained row (a bias: column 0 only)
    reg [38:0] rowmag;
    always @(*) begin
        rowmag = 39'd0;
        for (l = 0; l < 16; l = l + 1) rowmag = rowmag | mabs(m_out[40 * l +: 40]);
    end
    // W_a input: s8 = max(0, bitlen(max |a|) - 7), values rsr(a, s8) saturated to +-127
    reg [38:0] amag;
    reg [5:0]  s8;
    always @(*) begin
        amag = 39'd0;
        for (l = 0; l < 16; l = l + 1) amag = amag | {23'd0, mabs16(xbuf[{cslot, l[3:0]}])};
        s8 = bitlen(amag) > 6'd7 ? bitlen(amag) - 6'd7 : 6'd0;
    end
    function [15:0] mabs16;
        input [15:0] x;
        begin
            mabs16 = x[15] ? -x : x;
        end
    endfunction
    function [15:0] rnd8;
        input [15:0] x;
        input [5:0] sh;
        reg signed [17:0] y;
        begin
            y = ($signed({{2{x[15]}}, x}) + (sh == 6'd0 ? 18'sd0 : ($signed(18'd1) <<< (sh - 6'd1)))) >>> sh;
            rnd8 = y > 18'sd127 ? 16'sd127 : y < -18'sd127 ? -16'sd127 : y[15:0];
        end
    endfunction
    // rounded values of the drained row (16 columns)
    reg [255:0] rrow;
    always @(*) begin
        for (l = 0; l < 16; l = l + 1) rrow[16 * l +: 16] = rnd(m_out[40 * l +: 40], s);
    end

    // lane-memory writes of the second drain
    always @(*) begin
        l_en = 1'b0; l_we = 8'd0; l_addr = 10'd0; l_wdata = 512'd0;
        if (cs == C_D2 && dv1) begin
            if (!bias && dr1[0]) begin                        // rows 2j, 2j+1: one lane word, all banks
                l_en = 1'b1; l_we = 8'hFF; l_addr = dw + {7'd0, dr1[3:1]};
                for (l = 0; l < 8; l = l + 1)
                    l_wdata[64 * l +: 64] = {rrow[16 * (l + 8) +: 16], rrow[16 * l +: 16],
                                             keep_even[16 * (l + 8) +: 16], keep_even[16 * l +: 16]};
            end else if (bias) begin                            // a bias: row 0 holds its 16 values, 2 per lane
                l_en = 1'b1; l_we = 8'hFF; l_addr = dw;
                for (l = 0; l < 8; l = l + 1) l_wdata[64 * l +: 64] = {32'd0, rrow[16 * (l + 8) +: 16], rrow[16 * l +: 16]};
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            run <= 1'b0; nalloc <= 2'd0; ready <= 2'd0; fslot <= 1'b0; cslot <= 1'b0; pw <= 2'd0; q1v <= 1'b0;
            q2v <= 1'b0; cs <= C_IDLE; done <= 1'b0; ef_we <= 1'b0; ef_val <= 128'd0; dv1 <= 1'b0; gdone <= 1'b0;
            bias <= 1'b0; clr1 <= 1'b0;
        end else begin
            done <= 1'b0; ef_we <= 1'b0; clr1 <= start;
            // -------- producer
            q1v <= g_adv && (g_kind != 3'd4); q1k <= g_kind; q1u <= g_sub; q1s <= g_sel; q1w <= pw;
            q1t <= fslot; q1r <= g_rlast;
            q2v <= q1v; q2k <= q1k; q2u <= q1u; q2s <= q1s; q2w <= q1w; q2t <= q1t; q2r <= q1r;
            if (g_adv) begin
                if (g_kind == 3'd1) pw <= 2'd0;
                else if (g_kind == 3'd0) pw <= pw + 2'd1;
                if (is_dexp)                                 // a new record: clear its entry (padding = 0)
                    for (q = 0; q < 16; q = q + 1) begin dbuf[{fslot, q[3:0]}] <= 16'd0; xbuf[{fslot, q[3:0]}] <= 16'd0; end
                if (g_rlast) fslot <= ~fslot;
            end
            if (q2v) begin
                case (q2k)
                    3'd3: eg <= b_rdata[16 * q2s +: 16];
                    3'd1: if (q2u == 2'd0) edb[q2t] <= b_rdata[16 * q2s +: 16]; else exb[q2t] <= b_rdata[16 * q2s +: 16];
                    3'd0: begin
                        for (q = 0; q < 4; q = q + 1)
                            if (q2u == 2'd0) dbuf[{q2t, q2w, 2'b00} + q[4:0]] <= b_rdata[16 * q +: 16];
                            else xbuf[{q2t, q2w, 2'b00} + q[4:0]] <= b_rdata[16 * q +: 16];
                        if (q2r) ready[q2t] <= 1'b1;
                    end
                    default: ;
                endcase
            end
            begin : alloc
                reg [1:0] na;
                na = nalloc;
                if (g_adv && is_dexp) na = na + 2'd1;
                if (cs == C_ISS && ilast) na = na - 2'd1;
                nalloc <= na;
            end
            if (g_done) begin run <= 1'b0; gdone <= 1'b1; end
            // -------- consumer
            dv1 <= m_drain; dr1 <= rw[3:0];
            case (cs)
                C_IDLE: if (start) begin
                    run <= 1'b1; gdone <= 1'b0; bias <= !t_tile(tensor); tin <= tensor == 5'd0; cslot <= 1'b0; ready <= 2'd0;
                    dw <= {1'b0, d_addr[10:2]}; mag <= 39'd0;
                    cs <= C_REC;
                end
                C_REC: begin
                    if (ready[cslot]) begin i <= 4'd0; cs <= tin ? C_A8 : C_ISS; end
                    else if (gdone && nalloc == 2'd0 && !q1v && !q2v) begin wcnt <= 2'd0; cs <= C_WAIT; end
                end
                C_A8: begin                                      // a8 = round_bfp(a, -14, 8), nearest
                    for (q = 0; q < 16; q = q + 1) xbuf[{cslot, q[3:0]}] <= rnd8(xbuf[{cslot, q[3:0]}], s8);
                    exb[cslot] <= -16'sd14 + {10'd0, s8};
                    cs <= C_ISS;
                end
                C_ISS: begin
                    i <= i + 4'd1;
                    if (ilast) begin                             // the next record follows at once if it is in
                        ready[cslot] <= 1'b0; cslot <= ~cslot; i <= 4'd0;
                        cs <= !ready[~cslot] ? C_REC : tin ? C_A8 : C_ISS;
                    end
                end
                C_WAIT: begin                                    // ACC_LAT = 3
                    wcnt <= wcnt + 2'd1;
                    if (wcnt == 2'd2) begin rw <= 5'd0; cs <= C_D1; end
                end
                C_D1: begin                                      // drain 1: the magnitude OR
                    if (!rw[4]) rw <= rw + 5'd1;
                    if (dv1) mag <= mag | rowmag;
                    if (dv1 && dr1 == rl) begin rw <= 5'd0; cs <= C_FIN; end
                end
                C_FIN: begin                                     // s from the full OR (all 16 rows in)
                    s <= bitlen(mag) > 6'd15 ? bitlen(mag) - 6'd15 : 6'd0;
                    cs <= C_D2;
                end
                C_D2: begin                                      // drain 2: round and write
                    if (!rw[4]) rw <= rw + 5'd1;
                    if (dv1) begin
                        if (!dr1[0]) keep_even <= rrow;
                    end
                    if (dv1 && dr1 == rl) begin
                        for (l = 0; l < 8; l = l + 1) ef_val[16 * l +: 16] <= eg + {10'd0, s};
                        ef_we <= 1'b1; cs <= C_EF;
                    end
                end
                C_EF: begin done <= 1'b1; cs <= C_IDLE; end
                default: cs <= C_IDLE;
            endcase
        end
    end
endmodule
/* verilator lint_on UNUSEDSIGNAL */
