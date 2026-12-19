// ============================================================================================================
// wm3_vec: vector unit of the WM-chip v3 core (hardware design report H5, H7, G20)
//
// Runs one vector-unit pass (a VPASS step-table entry, resolved by the sequencer) over the lane memory (port L,
// spec 7.1b): 8 lanes in step (H5.1), one wm3_vlane each. A pass reads up to two source vectors a, b and writes
// a destination d (and d2 for the σ / tanh slopes and ENC's nonzero flags).
//
// Lane-memory values (spec 7.1b): an address below 2048 is a vector value (16 bit, 4 per word: word addr >> 2,
// bits 16 * (addr & 3)); an address 2048 + s is staging value s (word 512 + s, bits 0-39, and bits 40-55 the
// value's own exponent when the operand's exponent index is 15 = per element; otherwise those bits are written 0).
// Per-lane exponents come from the exponent file (ea_in, eb_in); the results' exponents go out on ed_val /
// ed2_val with done (the sequencer writes them to the exponent file for the enabled lanes).
//
// A pass runs in groups of 4 elements, overlapped (G21 b):
//   GRP   the first group's word addresses
//   RD    read the words it needs, one per cycle: a (1-2 vector words or up to 4 staging words), b, and the old
//         destination words (vector class only: a word is shared by 4 values, so it is read, merged, written);
//         go on once the last data is in (L_LAT = 2)
//   CMP   4 elements into the lanes, results 3 cycles later (7 cycles); reductions (MAX, MAXU, CODE) here.
//         Meanwhile the next group's words are read into the second read set, after the last group's writes.
//   then  this group's writes (write enable = lane_en) run beside the next group's CMP, which starts at once if
//         its data is in. Port L takes one access per cycle, writes first, so a staging result is written before
//         the next group's result replaces it. Only a pass with a second destination (8 writes) waits in WR.
// A vector-class destination word shared by two groups (an unaligned slot) is taken from the last group's
// merged copy, not from the read made before that group wrote it.
// CODE takes two sweeps (the unit maximum T_n first, then the codes). MAX and MAXU only reduce.
// ============================================================================================================
module wm3_vec (
    input  wire               clk,
    input  wire               rst_n,
    // pass (held stable while busy is low and start is high)
    input  wire               start,
    input  wire [4:0]         op,
    input  wire [8:0]         len,          // values per lane read (NEG writes k values, CONST one)
    input  wire [11:0]        a_addr,
    input  wire [11:0]        b_addr,
    input  wire [11:0]        d_addr,
    input  wire [11:0]        d2_addr,
    input  wire               a_pe,         // operand exponents per element (exponent index 15)
    input  wire               b_pe,
    input  wire               d_pe,
    input  wire               d2_pe,
    input  wire               d2_v,         // d2 present
    input  wire               bsc,          // b is one value per lane, used for every element
    input  wire [5:0]         bits,
    input  wire               sto,
    input  wire               acc,
    input  wire signed [15:0] k,
    input  wire signed [7:0]  ke,
    input  wire signed [15:0] reg_m,        // SF16 register of SCALE
    input  wire signed [15:0] reg_e,
    input  wire [7:0]         lane_en,
    input  wire signed [15:0] tu,           // T of the unit's stored codes (TRAIN_B)
    input  wire signed [15:0] tn_in,        // T of the new codes (TRAIN_B, from CODE)
    input  wire [31:0]        ctr_in,       // RNG_CTR
    input  wire [8*24-1:0]    top_in,       // MAX registers (per lane)
    input  wire [8*24-1:0]    emin_in,
    input  wire [8*16-1:0]    ea_in,        // exponent file: a's and b's exponents per lane
    input  wire [8*16-1:0]    eb_in,
    // result (valid with done)
    output reg                busy,
    output reg                done,
    output reg  [8*24-1:0]    top_out,
    output reg  [8*24-1:0]    emin_out,
    output reg  signed [15:0] tn_out,
    output reg  [31:0]        ctr_out,
    output reg  [8*16-1:0]    ed_val,
    output reg  [8*16-1:0]    ed2_val,
    output reg  [47:0]        sq_out,       // SQSUM: sum of squares over the enabled lanes
    // port L (spec 7.1b)
    output reg                l_en,
    output reg  [7:0]         l_we,
    output reg  [9:0]         l_addr,
    output reg  [511:0]       l_wdata,
    input  wire [511:0]       l_rdata
);
    // high bits of wide intermediates are dropped on purpose (results are 40 / 16 / 10 bit)
    /* verilator lint_off UNUSEDSIGNAL */
    /* verilator lint_off UNUSEDPARAM */
    `include "wm3_step_defs.vh"
    /* verilator lint_on UNUSEDPARAM */

    localparam [2:0] S_IDLE = 3'd0, S_SETUP = 3'd1, S_GRP = 3'd2, S_RD = 3'd3, S_CMP = 3'd5,
                     S_WR = 3'd6, S_FIN = 3'd7;
    localparam signed [23:0] NEG_INF = -24'sd1048576;      // "no nonzero element" (MAXU)

    // ---------------------------------------------------------------- latched pass
    reg [2:0]  st;
    reg [4:0]  p_op;
    reg [8:0]  p_len, p_nd;
    reg [11:0] p_a, p_b, p_d, p_d2;
    reg        p_ape, p_bpe, p_dpe, p_d2pe, p_d2v, p_bsc, p_sto, p_acc;
    reg [5:0]  p_bits;
    reg signed [15:0] p_k, p_regm, p_rege, p_tu, p_tn;
    reg signed [7:0]  p_ke;
    reg [7:0]  p_en;
    reg [31:0] p_ctr;
    reg [8*24-1:0] p_top, p_emin, p_er;
    reg [8*16-1:0] p_ea, p_eb;
    reg        sweep;                                      // CODE: 0 = maximum, 1 = codes

    wire uses_a = (p_op != OP_CONST);
    wire uses_b = (p_op == OP_ADD) || (p_op == OP_SUB) || (p_op == OP_MUL) || (p_op == OP_MASK) ||
                  (p_op == OP_ADDF) || (p_op == OP_MULN16) || (p_op == OP_CODE);
    wire reduce = (p_op == OP_MAX) || (p_op == OP_MAXU) || (p_op == OP_CODE && !sweep);
    wire lred   = (p_op == OP_SQSUM);                    // reduction of the lane results (H6.1)
    wire has_d  = !reduce && !lred;
    wire has_d2 = !reduce && p_d2v;
    wire [8:0] n_tot = reduce ? p_len : p_nd;

    // ---------------------------------------------------------------- group geometry
    reg [8:0] i0;                                          // first element of the group
    // the geometry is formed for the current group (S_GRP) or, while it computes, for the next one (prefetch)
    wire [8:0] gx = (st == S_CMP) ? i0 + 9'd4 : i0;

    // words of operand range [i0, min(i0 + 3, n - 1)] of an operand at addr: vector class -> lo / hi word;
    // staging class -> word of element i0 (the others follow)
    function [9:0] vword;
        input [11:0] addr;
        input [8:0] i;
        reg [11:0] x;
        begin x = addr + {3'd0, i}; vword = {1'b0, x[10:2]}; end
    endfunction

    function [9:0] sword;
        input [11:0] addr;
        input [8:0] i;
        reg [11:0] x;
        begin x = addr - 12'd2048 + {3'd0, i}; sword = 10'd512 + x[9:0]; end
    endfunction

    // read slots: 0-3 a, 4-7 b, 8-9 d (old words), 10-11 d2 (old words)
    reg [9:0]  rd_a [0:11];
    // write slots: 0-3 d, 4-7 d2
    reg [9:0]  wr_a [0:7];
    reg [9:0]  wa_lo, wb_lo, wd_lo, we_lo;                 // first vector word of each operand in the group

    reg [8:0]  la, lb, ld;                                 // last element of the group per operand
    reg        ea_, eb_, ed_;                              // operand empty in this group
    always @(*) begin
        la = (gx + 9'd3 < p_len) ? gx + 9'd3 : p_len - 9'd1;
        lb = p_bsc ? 9'd0 : la;
        ld = (gx + 9'd3 < p_nd) ? gx + 9'd3 : p_nd - 9'd1;
        ea_ = !uses_a || (gx >= p_len);
        eb_ = !uses_b || (!p_bsc && gx >= p_len);
        ed_ = !has_d || (gx >= p_nd);
    end

    // the group's read slots (0-3 a, 4-7 b, 8-9 old d words, 10-11 old d2 words) and write slots (0-3 d, 4-7 d2)
    reg [11:0]   g_rv;
    reg [7:0]    g_wv;
    reg [12*10-1:0] g_rda;
    reg [8*10-1:0]  g_wra;
    integer q;
    always @(*) begin
        g_rv = 12'd0; g_wv = 8'd0; g_rda = {(12*10){1'b0}}; g_wra = {(8*10){1'b0}};
        if (!ea_) begin
            if (p_a < 12'd2048) begin
                g_rv[0] = 1'b1; g_rda[0 +: 10] = vword(p_a, gx);
                if (vword(p_a, la) != vword(p_a, gx)) begin g_rv[1] = 1'b1; g_rda[10 +: 10] = vword(p_a, la); end
            end else
                for (q = 0; q < 4; q = q + 1)
                    if (gx + q[8:0] <= la) begin g_rv[q] = 1'b1; g_rda[10*q +: 10] = sword(p_a, gx + q[8:0]); end
        end
        if (!eb_) begin
            if (p_b < 12'd2048) begin
                g_rv[4] = 1'b1; g_rda[40 +: 10] = vword(p_b, p_bsc ? 9'd0 : gx);
                if (!p_bsc && vword(p_b, lb) != vword(p_b, gx)) begin g_rv[5] = 1'b1; g_rda[50 +: 10] = vword(p_b, lb); end
            end else
                for (q = 0; q < 4; q = q + 1)
                    if ((p_bsc && q == 0) || (!p_bsc && gx + q[8:0] <= lb)) begin
                        g_rv[4 + q] = 1'b1; g_rda[10*(4 + q) +: 10] = sword(p_b, p_bsc ? 9'd0 : gx + q[8:0]);
                    end
        end
        if (!ed_) begin                                    // vector class: old words read, merged, written
            if (p_d < 12'd2048) begin
                g_rv[8] = 1'b1; g_rda[80 +: 10] = vword(p_d, gx); g_wv[0] = 1'b1; g_wra[0 +: 10] = vword(p_d, gx);
                if (vword(p_d, ld) != vword(p_d, gx)) begin
                    g_rv[9] = 1'b1; g_rda[90 +: 10] = vword(p_d, ld); g_wv[1] = 1'b1; g_wra[10 +: 10] = vword(p_d, ld);
                end
            end else
                for (q = 0; q < 4; q = q + 1)
                    if (gx + q[8:0] <= ld) begin g_wv[q] = 1'b1; g_wra[10*q +: 10] = sword(p_d, gx + q[8:0]); end
            if (has_d2) begin
                if (p_d2 < 12'd2048) begin
                    g_rv[10] = 1'b1; g_rda[100 +: 10] = vword(p_d2, gx); g_wv[4] = 1'b1; g_wra[40 +: 10] = vword(p_d2, gx);
                    if (vword(p_d2, ld) != vword(p_d2, gx)) begin
                        g_rv[11] = 1'b1; g_rda[110 +: 10] = vword(p_d2, ld);
                        g_wv[5] = 1'b1; g_wra[50 +: 10] = vword(p_d2, ld);
                    end
                end else
                    for (q = 0; q < 4; q = q + 1)
                        if (gx + q[8:0] <= ld) begin g_wv[4 + q] = 1'b1; g_wra[10*(4 + q) +: 10] = sword(p_d2, gx + q[8:0]); end
            end
        end
    end

    // ROUND target exponents, and the MAX results, per lane
    reg [8*24-1:0] er_c, mx_top, mx_emin;
    reg signed [23:0] tp, em, t_l, e_l;
    always @(*) begin
        for (q = 0; q < 8; q = q + 1) begin
            tp = $signed(p_top[24*q +: 24]) - $signed({18'd0, p_bits}) + 24'sd1;
            em = $signed(p_emin[24*q +: 24]);
            er_c[24*q +: 24] = (em > tp) ? em : tp;
            e_l = {{8{p_ea[16*q + 15]}}, p_ea[16*q +: 16]};
            t_l = e_l + $signed({18'd0, bitlen40(orr[40*q +: 40])});
            mx_top[24*q +: 24]  = (p_acc && $signed(p_top[24*q +: 24]) > t_l) ? p_top[24*q +: 24] : t_l;
            mx_emin[24*q +: 24] = (p_acc && $signed(p_emin[24*q +: 24]) < e_l) ? p_emin[24*q +: 24] : e_l;
        end
    end

    // ---------------------------------------------------------------- buffers
    reg [512*24-1:0] rbuf;                                 // 2 sets of 12 read slots (d, d2 slots merged in place)
    reg        s;                                          // the current group's set
    reg        rs;                                         // the set reads go to
    wire [9:0] sb = s ? 10'd12 : 10'd0;                      // first slot of the current set
    reg        pf;                                         // the next group's reads are issued (prefetch)
    reg [7:0]  pend_wn, pend_wc;                           // write slots of the next / current group ...
    reg [8*10-1:0] wr_n, wr_c;                             // ... and their words
    reg [9:0]  wsb;                                        // first slot of the set being written
    reg [9:0]  wa_n, wb_n, wd_n, we_n;
    reg        cp_d, cp_d2, cp_ds, cp_d2s;                 // shared destination word: copy from the last group
    reg [512*4-1:0]  obuf, o2buf;                          // staging-class results
    reg [11:0] pend_r;
    reg [7:0]  pend_w;
    reg [4:0]  tag0, tag1;
    reg        tv0, tv1;
    reg [2:0]  cc;

    // lowest set bit
    function [3:0] low12;
        input [11:0] m;
        integer i;
        begin
            low12 = 4'd0;
            for (i = 11; i >= 0; i = i - 1) if (m[i]) low12 = i[3:0];
        end
    endfunction

    // ---------------------------------------------------------------- operands of element j of the group
    wire [8:0] ej  = i0 + {7'd0, cc[1:0]};                 // element fed this cycle
    wire [8:0] ebj = p_bsc ? 9'd0 : ej;
    reg  [8*40-1:0] opa, opb;
    reg  [8*16-1:0] oea, oeb;
    reg  [11:0] pa, pb;
    reg  [511:0] wa, wb;
    integer l;
    always @(*) begin
        pa = p_a + {3'd0, ej};
        pb = p_b + {3'd0, ebj};
        if (p_a < 12'd2048) wa = ({1'b0, pa[10:2]} == wa_lo) ? rbuf[512 * sb +: 512] : rbuf[512 * (sb + 10'd1) +: 512];
        else                wa = rbuf[512 * (sb + {8'd0, cc[1:0]}) +: 512];
        if (p_b < 12'd2048) wb = ({1'b0, pb[10:2]} == wb_lo) ? rbuf[512 * (sb + 10'd4) +: 512] : rbuf[512 * (sb + 10'd5) +: 512];
        else                wb = rbuf[512 * (sb + 10'd4 + (p_bsc ? 10'd0 : {8'd0, cc[1:0]})) +: 512];
        for (l = 0; l < 8; l = l + 1) begin
            if (p_a < 12'd2048) begin
                opa[40*l +: 40] = {{24{wa[64*l + 16*pa[1:0] + 15]}}, wa[64*l + 16*pa[1:0] +: 16]};
                oea[16*l +: 16] = p_ea[16*l +: 16];
            end else begin
                opa[40*l +: 40] = wa[64*l +: 40];
                oea[16*l +: 16] = p_ape ? wa[64*l + 40 +: 16] : p_ea[16*l +: 16];
            end
            if (p_b < 12'd2048) begin
                opb[40*l +: 40] = {{24{wb[64*l + 16*pb[1:0] + 15]}}, wb[64*l + 16*pb[1:0] +: 16]};
                oeb[16*l +: 16] = p_eb[16*l +: 16];
            end else begin
                opb[40*l +: 40] = wb[64*l +: 40];
                oeb[16*l +: 16] = p_bpe ? wb[64*l + 40 +: 16] : p_eb[16*l +: 16];
            end
        end
    end

    wire feed = (st == S_CMP) && (cc < 3'd4) && (ej < n_tot);

    // ---------------------------------------------------------------- the 8 lanes
    wire [7:0]       lv;
    wire [8*2-1:0]   lj;
    wire [8*40-1:0]  ld_, ld2_;
    wire [8*16-1:0]  lx_, lx2_;
    genvar gl;
    generate
        for (gl = 0; gl < 8; gl = gl + 1) begin : g_lane
            wm3_vlane u_lane (
                .clk(clk), .op(p_op), .bits(p_bits), .sto(p_sto), .k(p_k), .ke(p_ke), .regm(p_regm),
                .rege(p_rege), .tu(p_tu), .tn(p_tn), .ctr(p_ctr), .len(p_len), .er(p_er[24*gl +: 24]),
                .lane(gl[2:0]), .in_v(feed && !reduce), .in_j(cc[1:0]), .idx(ej),
                .a(opa[40*gl +: 40]), .ea(oea[16*gl +: 16]), .b(opb[40*gl +: 40]), .eb(oeb[16*gl +: 16]),
                .out_v(lv[gl]), .out_j(lj[2*gl +: 2]), .d(ld_[40*gl +: 40]), .xd(lx_[16*gl +: 16]),
                .d2(ld2_[40*gl +: 40]), .xd2(lx2_[16*gl +: 16]));
        end
    endgenerate

    // ---------------------------------------------------------------- reductions
    reg [8*40-1:0] orr;                                    // MAX: OR of magnitudes per lane
    reg [47:0]     sq_acc;                                 // SQSUM
    reg [47:0]     sq_tree;                                // the 8-input adder tree
    always @(*) begin
        sq_tree = sq_acc;
        for (l = 0; l < 8; l = l + 1)
            if (p_en[l]) sq_tree = sq_tree + {8'd0, ld_[40*l +: 40]};
    end
    reg signed [23:0] u_top, u_emin;                       // MAXU
    reg signed [39:0] c_best;                              // CODE sweep 0
    reg        c_found;

    function [5:0] bitlen40;
        input [39:0] x;
        integer i;
        begin
            bitlen40 = 6'd0;
            for (i = 0; i < 40; i = i + 1) if (x[i]) bitlen40 = i[5:0] + 6'd1;
        end
    endfunction

    function [39:0] mag40;
        input [39:0] x;
        begin mag40 = x[39] ? (~x + 40'd1) : x; end
    endfunction

    reg signed [23:0] r_t, r_e, cand_t, cand_e;
    reg signed [39:0] r_b;
    reg        r_f;
    reg signed [23:0] ext_e;
    always @(*) begin
        r_t = u_top; r_e = u_emin; r_b = c_best; r_f = c_found;
        cand_t = 24'sd0; cand_e = 24'sd0; ext_e = 24'sd0;
        for (l = 0; l < 8; l = l + 1) begin
            ext_e = {{8{oea[16*l + 15]}}, oea[16*l +: 16]};
            cand_t = ext_e + $signed({18'd0, bitlen40(mag40(opa[40*l +: 40]))});
            if (opa[40*l +: 40] != 40'd0 && cand_t > r_t) r_t = cand_t;
            if (ext_e < r_e) r_e = ext_e;
            if (opb[40*l +: 40] != 40'd0 && (!r_f || $signed(opa[40*l +: 40]) > r_b)) begin
                r_b = opa[40*l +: 40]; r_f = 1'b1;
            end
        end
        cand_e = r_e;
    end

    // ---------------------------------------------------------------- results into the destination buffers
    reg [11:0] pd, pd2;
    reg [1:0]  oj;
    always @(*) begin
        oj = lj[1:0];
        pd  = p_d  + {3'd0, i0} + {10'd0, oj};
        pd2 = p_d2 + {3'd0, i0} + {10'd0, oj};
    end

    // ---------------------------------------------------------------- write data of the lowest pending write slot
    reg [2:0] wsl;
    always @(*) begin
        wsl = 3'd0;
        for (l = 7; l >= 0; l = l - 1) if (pend_w[l]) wsl = l[2:0];
    end

    // port L (combinational from the registered state): one access per cycle, writes before reads
    wire wr_go = (st == S_RD || st == S_CMP || st == S_WR) && pend_w != 8'd0;
    wire rd_go = (st == S_RD || st == S_CMP) && pend_r != 12'd0 && !wr_go;
    always @(*) begin
        l_en = 1'b0; l_we = 8'd0; l_addr = 10'd0; l_wdata = 512'd0;
        if (wr_go) begin                                   // writes first (the last group's, during this compute)
            l_en = 1'b1; l_we = p_en; l_addr = wr_a[wsl];
            case (wsl)
                3'd0, 3'd1, 3'd2, 3'd3:
                    l_wdata = (p_d < 12'd2048) ? rbuf[512 * (wsb + 10'd8 + {9'd0, wsl[0]}) +: 512] : obuf[512 * wsl[1:0] +: 512];
                default:
                    l_wdata = (p_d2 < 12'd2048) ? rbuf[512 * (wsb + 10'd10 + {9'd0, wsl[0]}) +: 512] : o2buf[512 * wsl[1:0] +: 512];
            endcase
        end else if (rd_go) begin
            l_en = 1'b1; l_addr = rd_a[low12(pend_r)];
        end
    end

    // ---------------------------------------------------------------- control
    // the next group becomes the current one (its reads went to the other set)
    task promote;
        begin
            i0 <= i0 + 9'd4; s <= ~s;
            wr_c <= wr_n; pend_wc <= pend_wn; wa_lo <= wa_n; wb_lo <= wb_n; wd_lo <= wd_n; we_lo <= we_n;
            cp_d  <= has_d && p_d < 12'd2048 && wd_n == vword(p_d, i0 + 9'd3);
            cp_ds <= vword(p_d, i0 + 9'd3) != wd_lo;
            cp_d2 <= has_d2 && p_d2 < 12'd2048 && we_n == vword(p_d2, i0 + 9'd3);
            cp_d2s <= vword(p_d2, i0 + 9'd3) != we_lo;
        end
    endtask
    integer j;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; busy <= 1'b0; done <= 1'b0;
            tv0 <= 1'b0; tv1 <= 1'b0;
        end else begin
            done <= 1'b0;
            // read data return (L_LAT = 2)
            tv0 <= rd_go;
            if (wr_go) pend_w[wsl] <= 1'b0;
            if (rd_go) pend_r[low12(pend_r)] <= 1'b0;
            tag0 <= (rs ? 5'd12 : 5'd0) + {1'b0, low12(pend_r)};
            tv1 <= tv0; tag1 <= tag0;
            if (tv1) rbuf[512 * tag1 +: 512] <= l_rdata;

            case (st)
            S_IDLE: if (start) begin
                p_op <= op; p_len <= len; p_a <= a_addr; p_b <= b_addr; p_d <= d_addr; p_d2 <= d2_addr;
                p_nd <= (op == OP_NEG) ? k[8:0] : ((op == OP_CONST) ? 9'd1 : len);
                p_ape <= a_pe; p_bpe <= b_pe; p_dpe <= d_pe; p_d2pe <= d2_pe; p_d2v <= d2_v; p_bsc <= bsc;
                p_bits <= bits; p_sto <= sto; p_acc <= acc; p_k <= k; p_ke <= ke; p_regm <= reg_m;
                p_rege <= reg_e; p_en <= lane_en; p_tu <= tu; p_tn <= tn_in; p_ctr <= ctr_in;
                p_top <= top_in; p_emin <= emin_in; p_ea <= ea_in; p_eb <= eb_in;
                busy <= 1'b1; sweep <= 1'b0; st <= S_SETUP;
            end
            S_SETUP: begin
                p_er <= er_c;
                orr <= {(8*40){1'b0}}; sq_acc <= 48'd0; u_top <= NEG_INF; u_emin <= 24'sd8388607; c_best <= 40'sd0;
                c_found <= 1'b0;
                i0 <= 9'd0; s <= 1'b0; pf <= 1'b0; cp_d <= 1'b0; cp_d2 <= 1'b0; pend_w <= 8'd0; st <= S_GRP;
            end
            S_GRP: begin
                for (j = 0; j < 12; j = j + 1) rd_a[j] <= g_rda[10*j +: 10];
                wr_c <= g_wra; pend_wc <= g_wv;
                wa_lo <= vword(p_a, i0); wb_lo <= vword(p_b, p_bsc ? 9'd0 : i0);
                wd_lo <= vword(p_d, i0); we_lo <= vword(p_d2, i0);
                pend_r <= g_rv; rs <= s;
                st <= S_RD;
            end
            S_RD: begin                                    // issue the reads left; go once the last data is in
                if (pend_r == 12'd0 && !tv0) begin cc <= 3'd0; st <= S_CMP; end
            end
            S_CMP: begin
                // the next group's geometry (gx = i0 + 4) and reads, into the other set, while this one computes
                if (cc == 3'd0) begin
                    // a destination word shared with the last group: take its merged copy (its reads are in)
                    if (cp_d)  rbuf[512 * (sb + 10'd8) +: 512]  <= rbuf[512 * ((s ? 10'd0 : 10'd12) + (cp_ds ? 10'd9 : 10'd8)) +: 512];
                    if (cp_d2) rbuf[512 * (sb + 10'd10) +: 512] <= rbuf[512 * ((s ? 10'd0 : 10'd12) + (cp_d2s ? 10'd11 : 10'd10)) +: 512];
                    cp_d <= 1'b0; cp_d2 <= 1'b0;
                    pf <= i0 + 9'd4 < n_tot;
                    if (i0 + 9'd4 < n_tot) begin
                        for (j = 0; j < 12; j = j + 1) rd_a[j] <= g_rda[10*j +: 10];
                        wr_n <= g_wra; pend_r <= g_rv; pend_wn <= g_wv; rs <= ~s;
                        wa_n <= vword(p_a, gx); wb_n <= vword(p_b, p_bsc ? 9'd0 : gx);
                        wd_n <= vword(p_d, gx); we_n <= vword(p_d2, gx);
                    end
                end
                // reductions on the element fed this cycle
                if (feed && reduce) begin
                    if (p_op == OP_MAX)
                        for (l = 0; l < 8; l = l + 1) orr[40*l +: 40] <= orr[40*l +: 40] | mag40(opa[40*l +: 40]);
                    if (p_op == OP_MAXU) begin u_top <= r_t; u_emin <= cand_e; end
                    if (p_op == OP_CODE) begin c_best <= r_b; c_found <= r_f; end
                end
                // lane results 3 cycles after their element
                if (lv[0] && lred) begin
                    sq_acc <= sq_tree; ed_val <= lx_;
                end
                if (lv[0] && !lred) begin
                    for (l = 0; l < 8; l = l + 1) begin
                        if (p_d < 12'd2048)
                            rbuf[512 * ({22'd0, sb} + (({1'b0, pd[10:2]} == wd_lo) ? 8 : 9)) + 64*l + 16*pd[1:0] +: 16]
                                <= ld_[40*l +: 16];
                        else
                            obuf[512 * oj + 64*l +: 64] <= {8'd0, (p_dpe ? lx_[16*l +: 16] : 16'd0), ld_[40*l +: 40]};
                        if (has_d2) begin
                            if (p_d2 < 12'd2048)
                                rbuf[512 * ({22'd0, sb} + (({1'b0, pd2[10:2]} == we_lo) ? 10 : 11)) + 64*l + 16*pd2[1:0] +: 16]
                                    <= ld2_[40*l +: 16];
                            else
                                o2buf[512 * oj + 64*l +: 64] <= {8'd0, (p_d2pe ? lx2_[16*l +: 16] : 16'd0),
                                                                 ld2_[40*l +: 40]};
                        end
                        ed_val[16*l +: 16] <= lx_[16*l +: 16];
                        ed2_val[16*l +: 16] <= lx2_[16*l +: 16];
                    end
                end
                cc <= cc + 3'd1;
                if (cc == 3'd6) begin                      // results in: this group's writes start
                    for (j = 0; j < 8; j = j + 1) wr_a[j] <= wr_c[10*j +: 10];
                    pend_w <= pend_wc; wsb <= sb;
                    // the next group computes at once if its data is in; the writes go on beside it (they come
                    // first on port L, so each staging result is written before the next group's replaces it)
                    if (pf && pend_r == 12'd0 && !tv0 && pend_wc[7:4] == 4'd0) begin
                        promote; cc <= 3'd0;
                    end else st <= S_WR;
                end
            end
            S_WR: begin                                    // one write per cycle; the last one also moves on
                if ((pend_w & (pend_w - 8'd1)) != 8'd0) ;
                else if (pf) begin promote; st <= S_RD; end    // the next group: its reads are issued or in
                else if (p_op == OP_CODE && !sweep) begin
                    sweep <= 1'b1; i0 <= 9'd0; p_tn <= c_found ? c_best[15:0] : 16'sd0; st <= S_GRP;
                end else st <= S_FIN;
            end
            S_FIN: begin
                top_out <= p_top; emin_out <= p_emin; tn_out <= p_tn; ctr_out <= p_ctr; sq_out <= sq_acc;
                if (p_op == OP_MAX) begin top_out <= mx_top; emin_out <= mx_emin; end
                if (p_op == OP_MAXU)
                    for (l = 0; l < 8; l = l + 1) begin
                        top_out[24*l +: 24] <= u_top; emin_out[24*l +: 24] <= u_emin;
                    end
                if ((p_op == OP_ROUND && p_sto) || p_op == OP_ENC)
                    ctr_out <= p_ctr + {20'd0, p_len, 3'b000};
                busy <= 1'b0; done <= 1'b1; st <= S_IDLE;
            end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule
