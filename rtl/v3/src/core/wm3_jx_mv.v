// ============================================================================================================
// wm3_jx_mv: the MATVEC job (y = W x mode 1, y = W^T x mode 2) on the MAC engine (hardware report H2, H3.1,
// §12.5 integration). Reference: golden_v3.matvec.
//
// Producer: the tile stream of wm3_ag_tile fills a 2-tile weight buffer (with each tile's unit exponent), a
//   1-block bias buffer and E_T, ahead of the issue (the only overlap kept by H3.1). Port-B data comes 2 cycles
//   after its access (MEM_LAT); a tile or bias block is taken only when its buffer entry is free.
// Consumer, per output block (mode 1: row block R; mode 2: column block C):
//   mode 1: wait for the bias block, init the 16 accumulator rows: per lane l the bias on the grid
//           g_l = e_x,l + E_T (bias_term: left shift saturated at 40 bits, or right shift round half up);
//   mode 2: clear the accumulators;
//   per tile along the reduction axis: read the 16 input values of every lane (4 lane words, port L), then
//   128 DOT issues (16 rows / columns x 8 pairs) with shift E_T - e_tile; a tile with shift > 30 adds nothing
//   and is skipped;
//   drain the 16 rows into staging words 512 + (d - 2048) + 16 block + r of the enabled lanes (bits 0-39).
// At the end the exponent g_l goes to the exponent file (operand d).
// ============================================================================================================
`timescale 1ns/1ps
// buses whose fields are used in part, and status outputs of sub-blocks that the job does not need
/* verilator lint_off UNUSEDSIGNAL */
module wm3_jx_mv (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [4:0]    tensor,
    input  wire          mode2,
    input  wire [7:0]    lane_en,
    input  wire [11:0]   a_addr,       // input vector (vector slot, 16-bit values)
    input  wire [11:0]   d_addr,       // result (staging)
    input  wire [127:0]  ea_val,       // the input's exponent per lane
    input  wire [17:0]   base_w,
    output reg           done,
    // port B
    output wire          b_en,
    output wire [17:0]   b_addr,
    input  wire [63:0]   b_rdata,
    // port L
    output reg           l_en,
    output reg  [7:0]    l_we,
    output reg  [9:0]    l_addr,
    output reg  [511:0]  l_wdata,
    input  wire [511:0]  l_rdata,
    // MAC engine
    output reg           m_valid,
    output reg           m_last,
    output reg  [3:0]    m_sel,
    output reg  [5:0]    m_shift,
    output reg  [31:0]   m_a,
    output reg  [255:0]  m_b,
    output reg           m_init,
    output reg  [639:0]  m_init_data,
    output reg           m_clr,
    output reg           m_drain,
    input  wire          m_out_valid,
    input  wire [639:0]  m_out,
    // exponent-file write (operand d)
    output reg           ef_we,
    output reg  [127:0]  ef_val
);
    /* verilator lint_off UNUSEDPARAM */
    `include "wm3_layout.vh"
    /* verilator lint_on UNUSEDPARAM */

    // ---------------------------------------------------------------- producer
    wire        t_v, t_done, t_busy;
    wire [2:0]  t_kind;
    wire [1:0]  t_sub, t_sel;
    wire [17:0] t_addr;
    reg         b_alloc, b_ready, et_v;
    reg  [1:0]  nalloc, ready;
    reg         fslot, cslot;
    reg  [5:0]  pw;                                     // producer word counter
    reg         run;
    wire        is_texp = t_kind == 3'd1 && t_sub == 2'd0;
    wire        is_bexp = t_kind == 3'd1 && t_sub == 2'd1;
    wire        t_adv = run && t_v && !(is_texp && nalloc == 2'd2) && !(is_bexp && b_alloc);
    wm3_ag_tile u_ag (.clk(clk), .rst_n(rst_n), .start(start), .tensor(tensor), .mode2(mode2), .base_w(base_w),
        .adv(t_adv), .v(t_v), .kind(t_kind), .sub(t_sub), .sel(t_sel), .addr(t_addr), .done(t_done),
        .busy(t_busy));
    assign b_en = t_adv;
    assign b_addr = t_addr;

    reg        q1v, q2v;
    reg [2:0]  q1k, q2k;
    reg [1:0]  q1u, q2u, q1s, q2s;
    reg [5:0]  q1w, q2w;
    reg        q1t, q2t;
    reg [15:0] wbuf [0:511];                            // 2 tiles x 256 mantissas, [slot][row][col]
    reg [15:0] wexp [0:1];
    reg [15:0] bbuf [0:15];
    reg [15:0] bexp, et;

    // ---------------------------------------------------------------- consumer
    localparam [3:0] C_IDLE = 4'd0, C_ET = 4'd1, C_BLK = 4'd2, C_INIT = 4'd3, C_XRD = 4'd4, C_TW = 4'd5,
                     C_ISS = 4'd6, C_WAIT = 4'd7, C_DRAIN = 4'd8, C_FIN = 4'd9;
    reg [3:0]  cs;
    reg        m2;
    reg [7:0]  en;
    reg [4:0]  nblk, nred, blk, k;
    reg [8:0]  xa;                                       // input word address
    reg [8:0]  da;                                       // staging word of the block's row 0
    reg [15:0] xe [0:7];
    reg [15:0] xbuf [0:127];                             // lane l, value i at 16 l + i
    reg [4:0]  r;                                        // row (init, drain) or tile row / column (issue)
    reg [2:0]  p;
    reg [2:0]  xc;                                       // input words requested / received
    reg [1:0]  wcnt;
    reg        dv1;                                      // a drain in flight (the MAC answers 1 cycle later)
    reg [3:0]  dr1;
    reg        skip;
    wire signed [16:0] sh_full = $signed({et[15], et}) - $signed({wexp[cslot][15], wexp[cslot]});

    // bias_term for one lane: the bias block value bm with exponent bexp on the grid g
    function [39:0] bias;
        input [15:0] bm;
        input [15:0] be;
        input [15:0] g_;
        reg signed [16:0] kk;
        reg signed [55:0] up;
        reg signed [39:0] x;
        reg [5:0] s;
        begin
            kk = $signed({be[15], be}) - $signed({g_[15], g_});
            if (kk >= 0) begin
                up = $signed({{40{bm[15]}}, bm}) <<< (kk > 17'sd40 ? 6'd40 : kk[5:0]);
                bias = up > 56'sd549755813887 ? 40'sd549755813887 :
                       up < -56'sd549755813887 ? -40'sd549755813887 : up[39:0];
            end else begin
                s = (-kk > 17'sd31) ? 6'd31 : -kk[5:0];
                x = $signed({{24{bm[15]}}, bm}) + ($signed(40'd1) <<< (s - 6'd1));
                bias = x >>> s;
            end
        end
    endfunction

    // issue operands
    wire [8:0] wb = {cslot, 8'd0};
    integer l;
    always @(*) begin
        m_a = 32'd0; m_b = 256'd0;
        for (l = 0; l < 8; l = l + 1) begin
            m_b[32 * l +: 16] = xbuf[16 * l + 2 * p];
            m_b[32 * l + 16 +: 16] = xbuf[16 * l + 2 * p + 1];
        end
        if (!m2) begin
            m_a[15:0] = wbuf[wb + {1'b0, r[3:0], 4'd0} + {5'd0, p, 1'b0}];
            m_a[31:16] = wbuf[wb + {1'b0, r[3:0], 4'd0} + {5'd0, p, 1'b1}];
        end else begin
            m_a[15:0] = wbuf[wb + {1'b0, p, 1'b0, 4'd0} + {5'd0, r[3:0]}];
            m_a[31:16] = wbuf[wb + {1'b0, p, 1'b1, 4'd0} + {5'd0, r[3:0]}];
        end
    end

    always @(*) begin
        m_valid = cs == C_ISS && !skip; m_last = p == 3'd7; m_sel = r[3:0];
        m_shift = sh_full[5:0];
        m_init = cs == C_INIT && b_ready && !m2;
        m_clr = cs == C_INIT && m2;
        m_drain = cs == C_DRAIN && !r[4];
        m_init_data = 640'd0;
        for (l = 0; l < 8; l = l + 1) m_init_data[40 * l +: 40] = bias(bbuf[r[3:0]], bexp, xe[l] + et);
        l_en = 1'b0; l_we = 8'd0; l_addr = 10'd0; l_wdata = 512'd0;
        if (cs == C_XRD && xc < 3'd4) begin l_en = 1'b1; l_addr = {1'b0, xa} + {7'd0, xc}; end
        if (dv1) begin                                      // the drained row (1 cycle after the drain)
            l_en = 1'b1; l_we = en; l_addr = 10'd512 + {1'b0, da} + {6'd0, dr1};
            for (l = 0; l < 8; l = l + 1) l_wdata[64 * l +: 64] = {24'd0, m_out[40 * l +: 40]};
        end
    end

    integer q;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            run <= 1'b0; b_alloc <= 1'b0; b_ready <= 1'b0; et_v <= 1'b0; nalloc <= 2'd0; ready <= 2'd0;
            fslot <= 1'b0; cslot <= 1'b0; pw <= 6'd0; q1v <= 1'b0; q2v <= 1'b0; cs <= C_IDLE; done <= 1'b0;
            ef_we <= 1'b0; ef_val <= 128'd0; dv1 <= 1'b0; skip <= 1'b0;
        end else begin
            done <= 1'b0; ef_we <= 1'b0;
            // -------- producer: accept, then the data 2 cycles later
            q1v <= t_adv; q1k <= t_kind; q1u <= t_sub; q1s <= t_sel; q1w <= pw; q1t <= fslot;
            q2v <= q1v; q2k <= q1k; q2u <= q1u; q2s <= q1s; q2w <= q1w; q2t <= q1t;
            if (t_adv) begin
                if (t_kind == 3'd1) pw <= 6'd0;
                else if (t_kind == 3'd0) pw <= pw + 6'd1;
                if (t_kind == 3'd0 && t_sub == 2'd0 && pw == 6'd63) fslot <= ~fslot;
            end
            if (q2v) begin
                case (q2k)
                    3'd2: begin et <= b_rdata[16 * q2s +: 16]; et_v <= 1'b1; end
                    3'd1: if (q2u == 2'd1) bexp <= b_rdata[16 * q2s +: 16]; else wexp[q2t] <= b_rdata[16 * q2s +: 16];
                    default: begin
                        for (q = 0; q < 4; q = q + 1)
                            if (q2u == 2'd1) bbuf[{q2w[1:0], 2'd0} + q[3:0]] <= b_rdata[16 * q +: 16];
                            else wbuf[{q2t, q2w, 2'd0} + q[8:0]] <= b_rdata[16 * q +: 16];
                        if (q2u == 2'd1 && q2w == 6'd3) b_ready <= 1'b1;
                        if (q2u == 2'd0 && q2w == 6'd63) ready[q2t] <= 1'b1;
                    end
                endcase
            end
            // allocation and release (a tile entry is allocated with its exponent access, a bias with its own)
            begin : alloc
                reg [1:0] na;
                na = nalloc;
                if (t_adv && is_texp) na = na + 2'd1;
                if (cs == C_ISS && ((skip) || (r == 5'd15 && p == 3'd7)) ) na = na - 2'd1;
                nalloc <= na;
            end
            if (t_adv && is_bexp) b_alloc <= 1'b1;
            if (t_done) run <= 1'b0;
            // -------- drain pipe
            dv1 <= m_drain; dr1 <= r[3:0];
            // -------- consumer
            case (cs)
                C_IDLE: if (start) begin
                    run <= 1'b1; m2 <= mode2; en <= lane_en; et_v <= 1'b0; b_ready <= 1'b0; ready <= 2'd0;
                    cslot <= 1'b0;
                    nblk <= mode2 ? t_cb(tensor) : t_rb(tensor); nred <= mode2 ? t_rb(tensor) : t_cb(tensor);
                    blk <= 5'd0; da <= d_addr[8:0];
                    for (l = 0; l < 8; l = l + 1) xe[l] <= ea_val[16 * l +: 16];
                    cs <= C_ET;
                end
                C_ET: if (et_v) cs <= C_BLK;
                C_BLK: begin r <= 5'd0; k <= 5'd0; cs <= C_INIT; end
                C_INIT: begin
                    if (m2) begin cs <= C_XRD; xc <= 3'd0; xa <= {a_addr[10:2]}; end
                    else if (b_ready) begin
                        r <= r + 5'd1;
                        if (r == 5'd15) begin
                            b_ready <= 1'b0; b_alloc <= 1'b0; cs <= C_XRD; xc <= 3'd0;
                            xa <= {a_addr[10:2]};
                        end
                    end
                end
                C_XRD: begin                                   // 4 input words of block k, all lanes
                    xc <= xc + 3'd1;                           // reads in cycles 0-3, data in cycles 2-5
                    if (xc >= 3'd2)
                        for (l = 0; l < 8; l = l + 1)
                            for (q = 0; q < 4; q = q + 1)
                                xbuf[16 * l + 4 * {29'd0, xc - 3'd2} + q] <= l_rdata[64 * l + 16 * q +: 16];
                    if (xc == 3'd5) cs <= C_TW;
                end
                C_TW: if (ready[cslot]) begin
                    r <= 5'd0; p <= 3'd0; skip <= sh_full > 17'sd30; cs <= C_ISS;
                end
                C_ISS: begin
                    if (skip || (r == 5'd15 && p == 3'd7)) begin
                        ready[cslot] <= 1'b0; cslot <= ~cslot; skip <= 1'b0;
                        k <= k + 5'd1;
                        if (k == nred - 5'd1) begin wcnt <= 2'd0; cs <= C_WAIT; end
                        else begin cs <= C_XRD; xc <= 3'd0; xa <= xa + 9'd4; end
                    end else begin
                        p <= p + 3'd1;
                        if (p == 3'd7) r <= r + 5'd1;
                    end
                end
                C_WAIT: begin                                  // ACC_LAT = 3
                    wcnt <= wcnt + 2'd1;
                    if (wcnt == 2'd2) begin r <= 5'd0; cs <= C_DRAIN; end
                end
                C_DRAIN: begin
                    if (!r[4]) r <= r + 5'd1;
                    if (dv1 && dr1 == 4'd15) begin
                        blk <= blk + 5'd1; da <= da + 9'd16;
                        if (blk == nblk - 5'd1) begin
                            for (l = 0; l < 8; l = l + 1) ef_val[16 * l +: 16] <= xe[l] + et;
                            ef_we <= 1'b1; cs <= C_FIN;
                        end else cs <= C_BLK;
                    end
                end
                C_FIN: begin done <= 1'b1; cs <= C_IDLE; end
                default: cs <= C_IDLE;
            endcase
        end
    end
endmodule
/* verilator lint_on UNUSEDSIGNAL */
