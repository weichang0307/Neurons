// ============================================================================================================
// wm3_vlane: one lane of the WM-chip v3 vector unit (hardware design report H5, H7, G20)
//
// Computes one element per cycle of a vector-unit pass, in 3 pipeline stages (G20):
//   stage 1  operand select, the lane multiplier (16 x 16, 18-bit operands), table lookups (tanh, 2^(j/8),
//            2^(-j/16)), the ARX32 draw, ENC's leading-one position
//   stage 2  line up and add (sum rules H5.2 / G11), shifts and rounding offsets
//   stage 3  saturate / clamp, final formatting
// A result leaves 3 cycles after its operands enter (out_v). The pass constants (op ... er) are held stable by
// wm3_vec for the whole pass. Element formulas: golden model neurons/hw/golden_v3.py, its interpreter
// neurons/hw/golden_v3_jobs.py, and the plain-integer form in rtl/v3/scripts/vec_model.py.
// ============================================================================================================
module wm3_vlane (
    input  wire               clk,
    // pass constants
    input  wire [4:0]         op,
    input  wire [5:0]         bits,
    input  wire               sto,
    input  wire signed [15:0] k,
    input  wire signed [7:0]  ke,
    input  wire signed [15:0] regm,
    input  wire signed [15:0] rege,
    input  wire signed [15:0] tu,
    input  wire signed [15:0] tn,
    input  wire [31:0]        ctr,
    input  wire [8:0]         len,
    input  wire signed [23:0] er,           // ROUND: target exponent of this lane, max(emin, top - (bits - 1))
    input  wire [2:0]         lane,
    // one element per cycle
    input  wire               in_v,
    input  wire [1:0]         in_j,         // position in the group, returned with the result
    input  wire [8:0]         idx,          // element index in the pass (draw counter, NEG padding)
    input  wire signed [39:0] a,
    input  wire signed [15:0] ea,
    input  wire signed [39:0] b,
    input  wire signed [15:0] eb,
    // result
    output reg                out_v,
    output reg  [1:0]         out_j,
    output reg  signed [39:0] d,
    output reg  signed [15:0] xd,
    output reg  signed [39:0] d2,
    output reg  signed [15:0] xd2
);
    // high bits of wide intermediates are dropped on purpose (results are 40 / 16 / 10 bit)
    /* verilator lint_off UNUSEDSIGNAL */
    /* verilator lint_off UNUSEDPARAM */
    `include "wm3_step_defs.vh"
    `include "wm3_vec_tables.vh"
    /* verilator lint_on UNUSEDPARAM */

    // ---------------------------------------------------------------- helpers
    function signed [63:0] rsr64;           // round-half-up arithmetic right shift, shift clamped to 62
        input signed [63:0] x;
        input signed [23:0] s;
        reg [5:0] sc;
        begin
            if (s <= 0) rsr64 = x;
            else begin
                sc = (s > 24'sd62) ? 6'd62 : s[5:0];
                rsr64 = (x + (64'sd1 <<< (sc - 6'd1))) >>> sc;
            end
        end
    endfunction

    function [5:0] bitlen64;                // bits of a non-negative value (0 for 0)
        input [63:0] x;
        integer i;
        begin
            bitlen64 = 6'd0;
            for (i = 0; i < 63; i = i + 1)
                if (x[i]) bitlen64 = i[5:0] + 6'd1;
        end
    endfunction

    function [31:0] arx32;                  // spec 9.4: L = (rotr7(L) + R) ^ k; R = rotl2(R) ^ L, 6 rounds
        input [31:0] x;
        reg [15:0] l, r;
        begin
            l = x[31:16]; r = x[15:0];
            l = ({l[6:0], l[15:7]} + r) ^ ARX_K0; r = {r[13:0], r[15:14]} ^ l;
            l = ({l[6:0], l[15:7]} + r) ^ ARX_K1; r = {r[13:0], r[15:14]} ^ l;
            l = ({l[6:0], l[15:7]} + r) ^ ARX_K2; r = {r[13:0], r[15:14]} ^ l;
            l = ({l[6:0], l[15:7]} + r) ^ ARX_K3; r = {r[13:0], r[15:14]} ^ l;
            l = ({l[6:0], l[15:7]} + r) ^ ARX_K4; r = {r[13:0], r[15:14]} ^ l;
            l = ({l[6:0], l[15:7]} + r) ^ ARX_K5; r = {r[13:0], r[15:14]} ^ l;
            arx32 = {l, r};
        end
    endfunction

    function signed [63:0] max64;
        input signed [63:0] x, y;
        begin max64 = (x > y) ? x : y; end
    endfunction

    function signed [23:0] max24;
        input signed [23:0] x, y;
        begin max24 = (x > y) ? x : y; end
    endfunction

    function signed [23:0] min24;
        input signed [23:0] x, y;
        begin min24 = (x < y) ? x : y; end
    endfunction

    function signed [63:0] clamp64;
        input signed [63:0] x, lo, hi;
        begin clamp64 = (x < lo) ? lo : ((x > hi) ? hi : x); end
    endfunction

    // ---------------------------------------------------------------- stage 1
    wire signed [63:0] a64 = {{24{a[39]}}, a};
    wire signed [63:0] b64 = {{24{b[39]}}, b};
    wire signed [23:0] ea24 = {{8{ea[15]}}, ea};
    wire signed [23:0] eb24 = {{8{eb[15]}}, eb};

    reg signed [63:0] xp, xc, uu, ff;
    reg        [4:0]  i5;
    reg signed [15:0] t0, t1;
    reg signed [17:0] dt, mx, my;
    reg signed [15:0] ls, slope;
    reg signed [63:0] mc;
    reg        [5:0]  kb, f6;
    reg        [31:0] draw;
    always @(*) begin
        // piecewise linear tanh (sigma uses x / 2 rounded half up)
        xp = (op == OP_SIGMOID) ? rsr64(a64, 24'sd1) : a64;
        xc = clamp64(xp, -64'sd16384, 64'sd16384);
        uu = xc + 64'sd16384;
        i5 = (uu[15:10] > 6'd31) ? 5'd31 : uu[14:10];
        ff = uu - {49'd0, i5, 10'd0};
        t0 = tanh_t({1'b0, i5});
        t1 = tanh_t({1'b0, i5} + 6'd1);
        dt = {{2{t1[15]}}, t1} - {{2{t0[15]}}, t0};
        slope = (xc >= 64'sd16384 || xc <= -64'sd16384) ? 16'sd0 : $signed({dt[13:0], 2'b00});
        // log8 helpers
        ls = (op == OP_DEC) ? (tu - a[15:0]) : (tn - b[15:0]);
        // the lane multiplier
        mx = a[17:0];
        my = b[17:0];
        case (op)
            OP_MULK:   my = {{2{k[15]}}, k};
            OP_SCALE:  my = {{2{regm[15]}}, regm};
            OP_MULN16: my = {2'b00, n16_t(ls[3:0])};
            OP_SQSUM:  my = a[17:0];                    // NormAcc (H6.1): A · A
            OP_SIGMOID, OP_TANH: begin mx = dt; my = ff[17:0]; end
            default: ;
        endcase
        // ENC: leading-one position and the 6 fraction bits
        mc = (a64 < 64'sd1) ? 64'sd1 : a64;
        kb = bitlen64(mc) - 6'd1;
        f6 = (kb >= 6'd6) ? mc[kb - 6'd1 -: 6] : (mc[5:0] << (6'd6 - kb));
        draw = arx32(ctr + {20'd0, idx, 3'b000} + {29'd0, lane});
    end

    reg               v1;
    reg [1:0]         j1;
    reg [8:0]         idx1;
    reg signed [63:0] a1, b1, prod1;
    reg signed [23:0] ea1, eb1;
    reg [31:0]        r1;
    reg signed [15:0] t01, slope1, ls1;
    reg [5:0]         kb1, f61;
    always @(posedge clk) begin
        v1 <= in_v; j1 <= in_j; idx1 <= idx;
        a1 <= a64; b1 <= b64; ea1 <= ea24; eb1 <= eb24;
        prod1 <= $signed(mx) * $signed(my);         // signed: both operands sign-extended to 64 bits
        r1 <= draw; t01 <= t0; slope1 <= slope; ls1 <= ls; kb1 <= kb; f61 <= f6;
    end

    // ---------------------------------------------------------------- stage 2
    reg signed [63:0] s2c, d2c, bb, ta, tb, msk;
    reg signed [23:0] x2c, x22c, e2, ec, wc, kr, kq, w1, w2, ka, kbb;
    reg               satc;
    reg [5:0]         kr6;
    always @(*) begin
        s2c = 64'sd0; d2c = 64'sd0; x2c = ea1; x22c = 24'sd0; satc = 1'b0;
        bb = 64'sd0; ta = 64'sd0; tb = 64'sd0; msk = 64'sd0; e2 = 24'sd0; ec = 24'sd0; wc = 24'sd0;
        kr = 24'sd0; kq = 24'sd0; w1 = 24'sd0; w2 = 24'sd0; ka = 24'sd0; kbb = 24'sd0; kr6 = 6'd0;
        case (op)
            OP_ADD, OP_SUB: begin                             // sum rule H5.2: line up on the coarser term
                e2 = max24(ea1, eb1);
                bb = (op == OP_SUB) ? -b1 : b1;
                s2c = rsr64(a1, e2 - ea1) + rsr64(bb, e2 - eb1);
                x2c = e2;
            end
            OP_ADDF: begin                                    // AdamW sums G11: finer grid, capped
                w1 = $signed({{8{k[15]}}, k}); w2 = $signed({{16{ke[7]}}, ke});
                bb = sto ? -b1 : b1;
                ec = max24(ea1, eb1);
                wc = (ea1 >= eb1) ? w1 : w2;
                if (w1 != w2 && ea1 == eb1) wc = max24(w1, w2);
                e2 = max24(min24(ea1, eb1), ec - max24(24'sd0, 24'sd39 - wc));
                ka = ea1 - e2; kbb = eb1 - e2;
                ta = (ka >= 0) ? (a1 <<< ((ka > 24'sd39) ? 6'd39 : ka[5:0])) : rsr64(a1, -ka);
                tb = (kbb >= 0) ? (bb <<< ((kbb > 24'sd39) ? 6'd39 : kbb[5:0])) : rsr64(bb, -kbb);
                s2c = ta + tb;
                x2c = e2;
            end
            OP_MUL:    begin s2c = prod1; x2c = ea1 + eb1; end
            OP_SQSUM:  begin s2c = prod1; x2c = ea1 + ea1; end
            OP_MULK:   begin s2c = prod1; x2c = ea1 + $signed({{16{ke[7]}}, ke}); end
            OP_SCALE:  begin s2c = prod1; x2c = ea1 + $signed({{8{rege[15]}}, rege}); end
            OP_MASK:   s2c = (b1 > 0) ? a1 : 64'sd0;
            OP_RELU:   s2c = (a1 > 0) ? a1 : 64'sd0;
            OP_NEG:    s2c = (idx1 < len) ? -a1 : 64'sd0;
            OP_COPY:   s2c = a1;
            OP_ONE_MINUS: begin s2c = 64'sd32768 - a1; x2c = -24'sd15; end
            OP_TO_Q12: begin
                kq = ea1 + 24'sd12;
                s2c = (kq >= 0) ? (clamp64(a1, -64'sd1048576, 64'sd1048576) <<< ((kq > 24'sd20) ? 5'd20 : kq[4:0]))
                                : rsr64(a1, -kq);
                x2c = -24'sd12;
            end
            OP_TANH:    begin s2c = $signed({{48{t01[15]}}, t01}) + rsr64(prod1, 24'sd10); x2c = -24'sd14;
                              d2c = $signed({{48{slope1[15]}}, slope1}); x22c = -24'sd14; end
            OP_SIGMOID: begin s2c = $signed({{48{t01[15]}}, t01}) + rsr64(prod1, 24'sd10) + 64'sd16384; x2c = -24'sd15;
                              d2c = $signed({{48{slope1[15]}}, slope1}); x22c = -24'sd16; end
            OP_CONST:  begin s2c = $signed({{48{k[15]}}, k}); x2c = $signed({{16{ke[7]}}, ke}); end
            OP_ROUND: begin                                   // to er, nearest or stochastic (spec 9.1, G7)
                kr = er - ea1;
                x2c = er;
                if (kr >= 0) begin
                    kr6 = (kr > 24'sd63) ? 6'd63 : kr[5:0];
                    if (sto) begin
                        msk = (kr >= 24'sd32) ? 64'sh00000000FFFFFFFF : ((64'sd1 <<< kr6) - 64'sd1);
                        s2c = (a1 + $signed({32'd0, r1} & msk)) >>> kr6;
                    end else
                        s2c = rsr64(a1, kr);
                end else if (a1 != 64'sd0 && kr <= -24'sd24)
                    satc = 1'b1;                              // shifted far left: saturates
                else
                    s2c = a1 <<< (-kr[4:0]);
            end
            OP_RSR:    begin s2c = rsr64(a1, $signed({{8{k[15]}}, k})); x2c = ea1 + $signed({{8{k[15]}}, k}); end
            OP_DEC:    begin s2c = (a1 == 64'sd255) ? 64'sd0 : $signed({48'd0, p8_t(ls1[2:0])});
                             x2c = ($signed({{8{ls1[15]}}, ls1}) >>> 3) - 24'sd14; end
            OP_ENC:    begin e2 = ea1 + $signed({18'd0, kb1});
                             s2c = ($signed({{40{e2[23]}}, e2}) <<< 8) + $signed({48'd0, lg64_t(f61)});
                             x2c = 24'sd0; d2c = (a1 > 0) ? 64'sd1 : 64'sd0; end
            OP_CODE:   begin s2c = (b1 != 0) ? clamp64($signed({{48{tn[15]}}, tn}) - a1, 64'sd0, 64'sd254) : 64'sd255;
                             x2c = 24'sd0; end
            OP_MULN16: begin s2c = rsr64(prod1, 24'sd8);
                             x2c = ea1 - 24'sd6 - ($signed({{8{ls1[15]}}, ls1}) >>> 4); end
            default: ;
        endcase
    end

    reg               v2;
    reg [1:0]         j2;
    reg signed [63:0] s2, d22;
    reg signed [23:0] x2, x22;
    reg               sat2, neg2;
    reg [4:0]         r52;
    always @(posedge clk) begin
        v2 <= v1; j2 <= j1; s2 <= s2c; d22 <= d2c; x2 <= x2c; x22 <= x22c;
        sat2 <= satc; neg2 <= a1[63]; r52 <= r1[31:27];
    end

    // ---------------------------------------------------------------- stage 3
    reg signed [63:0] lim, dc;
    always @(*) begin
        lim = (64'sd1 <<< (bits - 6'd1)) - 64'sd1;
        case (op)
            OP_ADD, OP_SUB, OP_ADDF:
                dc = clamp64(s2, -64'sd549755813887, 64'sd549755813887);
            OP_ROUND:  dc = sat2 ? (neg2 ? -lim : lim) : clamp64(s2, -lim, lim);
            OP_TO_Q12: dc = clamp64(s2, -64'sd16384, 64'sd16384);
            OP_ENC:    dc = (s2 + $signed({59'd0, r52})) >>> 5;
            default:   dc = s2;
        endcase
    end

    always @(posedge clk) begin
        out_v <= v2; out_j <= j2;
        d <= dc[39:0]; xd <= x2[15:0];
        d2 <= d22[39:0]; xd2 <= x22[15:0];
    end
endmodule
