// ============================================================================================================
// wm3_scalar: scalar unit of the WM-chip v3 core (hardware design report H6)
//
// Small sequential logic beside the vector unit, one command at a time (start ... done):
//   CLR    clear the E_g and E_T registers (start of TRAIN_A / TRAIN_B)
//   EGMAX  E_g[t] = max(E_g[t], e_delta + e_input) over the enabled lanes (H6.5; no input: e_input = 0)
//   ETMAX  E_T[t] = max(E_T[t], e) (TRAIN_B, each stored unit's new exponent)
//   NPUT   store unit u's sum of squares S (from the vector unit's SQSUM, H6.1) and its exponent 2e into
//          lane-memory word 896 + u / 8, bank u mod 8: bits 0-39 S, bits 40-55 the exponent (H6.2)
//   CLIP   the gradient norm and the clip factor from the stored sums (H6.2, H6.3, spec 9.3):
//            sweep 1  E_c = max over nonzero S of (E + bitlen S) - 47
//            sweep 2  tot = sum of S lined up on E_c (left shift exact, right shift round half up)
//            E_c made even (tot doubled); R = isqrt(tot * 2^32), bit-serial, one result bit per cycle
//            ||g|| = R * 2^(E_c / 2 - 16);  GNORM = ||g|| in SF16
//            c = min(1, CLIP / ||g||) in SF16: Q = floor(CLIP_M * 2^64 / R), bit-serial, one bit per cycle
//          SF16 (M, E): M <= 32767 on the finest grid, round half up (golden_v3.frac16).
// The reference is golden_v3.clip_from_sums; its E_g / E_T bookkeeping is in golden_v3_jobs (EgMax, UnitIO).
// ============================================================================================================
module wm3_scalar (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire [2:0]         cmd,
    input  wire [4:0]         tensor,       // EGMAX, ETMAX
    input  wire [8*16-1:0]    ea_in,        // EGMAX: exponents of the delta per lane
    input  wire [8*16-1:0]    eb_in,        // EGMAX: exponents of the input per lane
    input  wire               b_v,          // EGMAX: the input is present
    input  wire [7:0]         lane_en,      // EGMAX: enabled lanes
    input  wire signed [15:0] e_in,         // ETMAX: the exponent; NPUT: the sum's exponent 2e
    input  wire [9:0]         unit,         // NPUT: unit index; CLIP: number of units
    input  wire [39:0]        s_in,         // NPUT: the unit's sum of squares (< 2^39)
    input  wire signed [15:0] clip_m,       // CLIP register (SF16)
    input  wire signed [15:0] clip_e,
    output reg                busy,
    output reg                done,
    output reg  signed [15:0] gnorm_m,      // CLIP results
    output reg  signed [15:0] gnorm_e,
    output reg  signed [15:0] c_m,
    output reg  signed [15:0] c_e,
    input  wire [4:0]         rd_tensor,    // E_g / E_T read port (the sequencer writes the tables to SRAM)
    output wire signed [15:0] eg_rd,
    output wire signed [15:0] et_rd,
    // port L (spec 7.1b), read latency 2
    output reg                l_en,
    output reg  [7:0]         l_we,
    output reg  [9:0]         l_addr,
    output reg  [511:0]       l_wdata,
    input  wire [511:0]       l_rdata
);
    // wide intermediates are cut to their used bits on purpose
    /* verilator lint_off UNUSEDSIGNAL */
    localparam [2:0] C_CLR = 3'd0, C_EGMAX = 3'd1, C_ETMAX = 3'd2, C_NPUT = 3'd3, C_CLIP = 3'd4;
    localparam [3:0] S_IDLE = 4'd0, S_RD1 = 4'd1, S_EC = 4'd2, S_RD2 = 4'd3, S_PAR = 4'd4, S_SQRT = 4'd5,
                     S_GN = 4'd6, S_DIV = 4'd7, S_C = 4'd8, S_FIN = 4'd9;
    localparam [9:0] SUM_BASE = 10'd896;
    localparam integer NT = 20;

    // ---------------------------------------------------------------- E_g, E_T registers
    reg signed [15:0] eg [0:NT-1];
    reg signed [15:0] et [0:NT-1];
    reg [NT-1:0]      eg_v, et_v;
    assign eg_rd = eg_v[rd_tensor] ? eg[rd_tensor] : 16'sd0;
    assign et_rd = et_v[rd_tensor] ? et[rd_tensor] : 16'sd0;

    reg signed [16:0] eg_c, eg_x;                          // EGMAX candidate over the enabled lanes
    reg               eg_any;
    integer l;
    always @(*) begin
        eg_c = -17'sd65536; eg_any = 1'b0; eg_x = 17'sd0;
        for (l = 0; l < 8; l = l + 1)
            if (lane_en[l]) begin
                eg_x = $signed({ea_in[16*l + 15], ea_in[16*l +: 16]})
                     + (b_v ? $signed({eb_in[16*l + 15], eb_in[16*l +: 16]}) : 17'sd0);
                if (!eg_any || eg_x > eg_c) eg_c = eg_x;
                eg_any = 1'b1;
            end
    end

    // ---------------------------------------------------------------- helpers
    function [6:0] bitlen80;
        input [79:0] x;
        integer i;
        begin
            bitlen80 = 7'd0;
            for (i = 0; i < 80; i = i + 1) if (x[i]) bitlen80 = i[6:0] + 7'd1;
        end
    endfunction

    // SF16 of Q * 2^a (+ a nonzero remainder below Q's last bit when sticky): M <= 32767 on the finest grid,
    // round half up. Result {M, E}.
    function [31:0] sf16;
        input [79:0]        q;
        input signed [23:0] a;
        input               sticky;
        reg [6:0]  bl;
        reg [6:0]  s;
        reg [79:0] hi, lo;
        reg [79:0] m;
        reg signed [23:0] e;
        begin
            bl = bitlen80(q);
            if (q == 80'd0) sf16 = 32'd0;
            else if (bl <= 7'd15) begin
                m = q << (7'd15 - bl);
                e = a - $signed({17'd0, 7'd15 - bl});
                sf16 = {m[15:0], e[15:0]};
            end else begin
                s = bl - 7'd15;
                hi = q >> s;
                lo = q & ((80'd1 << s) - 80'd1);
                if (hi == 80'd32767 && (lo != 80'd0 || sticky)) s = s + 7'd1;
                m = ((q >> (s - 7'd1)) + 80'd1) >> 1;
                e = a + $signed({17'd0, s});
                sf16 = {m[15:0], e[15:0]};
            end
        end
    endfunction

    // ---------------------------------------------------------------- the stored sums of one word
    reg  [9:0]  n_u;                                       // units
    reg  [7:0]  nw, wi;                                    // words, issue counter
    reg         tv0, tv1;
    reg  [6:0]  tw0, tw1;
    reg signed [23:0] top, ec;
    reg         found;
    reg  [63:0] tot;

    reg  [39:0] sv;
    reg signed [23:0] ev, tcand, k, nk;
    reg signed [23:0] w_top;
    reg         w_found;
    reg  [63:0] w_sum, sh;
    always @(*) begin
        w_top = top; w_found = found; w_sum = 64'd0; sv = 40'd0; ev = 24'sd0; tcand = 24'sd0; k = 24'sd0; nk = 24'sd0;
        sh = 64'd0;
        for (l = 0; l < 8; l = l + 1) begin
            sv = l_rdata[64*l +: 40];
            ev = $signed({{8{l_rdata[64*l + 55]}}, l_rdata[64*l + 40 +: 16]});
            if ({tw1, l[2:0]} < {n_u}) begin
                tcand = ev + $signed({17'd0, bitlen80({40'd0, sv})});
                if (sv != 40'd0 && (!w_found || tcand > w_top)) begin w_top = tcand; w_found = 1'b1; end
                k = ev - ec;
                if (k >= 0) sh = {24'd0, sv} << ((k > 24'sd40) ? 6'd40 : k[5:0]);
                else if (k < -24'sd62) sh = 64'd0;
                else begin nk = -k; sh = ({24'd0, sv} + (64'd1 << (nk[5:0] - 6'd1))) >> nk[5:0]; end
                w_sum = w_sum + sh;
            end
        end
    end

    // ---------------------------------------------------------------- square root and division (shared counter)
    reg  [95:0] op_r, res_r, one_r;                        // isqrt: radicand, root, bit
    reg  [79:0] num, q;                                    // division: CLIP_M * 2^64 / R
    reg  [48:0] rem;
    reg  [47:0] rr;                                        // R
    reg  [6:0]  it;
    reg signed [23:0] p;                                   // ||g|| = R * 2^p
    reg  [3:0]  st;
    reg  [31:0] gn_sf, c_sf;

    wire [95:0] trial = res_r + one_r;
    wire [48:0] rem2  = {rem[47:0], num[79]};
    reg signed [23:0] ca;
    always @(*) begin
        gn_sf = sf16({32'd0, rr}, p, 1'b0);
        ca = $signed({{8{clip_e[15]}}, clip_e}) - p - 24'sd64;
        c_sf = sf16(q, ca, rem != 49'd0);
    end

    // ---------------------------------------------------------------- port L
    always @(*) begin
        l_en = 1'b0; l_we = 8'd0; l_addr = 10'd0; l_wdata = 512'd0;
        if (st == S_IDLE && start && cmd == C_NPUT) begin
            l_en = 1'b1; l_we = 8'd1 << unit[2:0]; l_addr = SUM_BASE + {3'd0, unit[9:3]};
            l_wdata = {8{8'd0, e_in, s_in}};
        end else if ((st == S_RD1 || st == S_RD2) && wi < nw) begin
            l_en = 1'b1; l_addr = SUM_BASE + {2'd0, wi};
        end
    end

    // ---------------------------------------------------------------- control
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; busy <= 1'b0; done <= 1'b0; eg_v <= {NT{1'b0}}; et_v <= {NT{1'b0}};
            tv0 <= 1'b0; tv1 <= 1'b0;
        end else begin
            done <= 1'b0;
            tv0 <= l_en && l_we == 8'd0; tw0 <= wi[6:0];
            tv1 <= tv0; tw1 <= tw0;
            case (st)
            S_IDLE: if (start) begin
                case (cmd)
                C_CLR: begin eg_v <= {NT{1'b0}}; et_v <= {NT{1'b0}}; done <= 1'b1; end
                C_EGMAX: begin
                    if (eg_any && (!eg_v[tensor] || $signed(eg_c[15:0]) > eg[tensor])) begin
                        eg[tensor] <= eg_c[15:0]; eg_v[tensor] <= 1'b1;
                    end
                    done <= 1'b1;
                end
                C_ETMAX: begin
                    if (!et_v[tensor] || e_in > et[tensor]) begin et[tensor] <= e_in; et_v[tensor] <= 1'b1; end
                    done <= 1'b1;
                end
                C_NPUT: done <= 1'b1;                      // the write goes out this cycle
                C_CLIP: begin
                    n_u <= unit; nw <= {1'b0, unit[9:3]} + {7'd0, unit[2:0] != 3'd0}; wi <= 8'd0;
                    top <= 24'sd0; found <= 1'b0; tot <= 64'd0;
                    busy <= 1'b1; st <= S_RD1;
                end
                default: done <= 1'b1;
                endcase
            end
            S_RD1: begin                                   // sweep 1: E_c
                if (wi < nw) wi <= wi + 8'd1;
                if (tv1) begin top <= w_top; found <= w_found; end
                if (wi == nw && !tv0 && !tv1) st <= S_EC;
            end
            S_EC: begin
                if (!found) begin
                    gnorm_m <= 16'sd0; gnorm_e <= 16'sd0; c_m <= 16'sd16384; c_e <= -16'sd14; st <= S_FIN;
                end else begin
                    ec <= top - 24'sd47; wi <= 8'd0; st <= S_RD2;
                end
            end
            S_RD2: begin                                   // sweep 2: the sum on E_c
                if (wi < nw) wi <= wi + 8'd1;
                if (tv1) tot <= tot + w_sum;
                if (wi == nw && !tv0 && !tv1) st <= S_PAR;
            end
            S_PAR: begin                                   // E_c even; radicand tot * 2^32
                if (ec[0]) begin
                    op_r <= {tot[62:0], 33'd0}; p <= ((ec - 24'sd1) >>> 1) - 24'sd16;
                end else begin
                    op_r <= {tot[63:0], 32'd0}; p <= (ec >>> 1) - 24'sd16;
                end
                res_r <= 96'd0; one_r <= 96'd1 << 94; it <= 7'd0; st <= S_SQRT;
            end
            S_SQRT: begin                                  // one root bit per cycle
                if (op_r >= trial) begin op_r <= op_r - trial; res_r <= (res_r >> 1) + one_r; end
                else res_r <= res_r >> 1;
                one_r <= one_r >> 2;
                it <= it + 7'd1;
                if (it == 7'd47) st <= S_GN;
            end
            S_GN: begin
                rr <= res_r[47:0];
                num <= {clip_m[15:0], 64'd0}; q <= 80'd0; rem <= 49'd0; it <= 7'd0;
                st <= S_DIV;
            end
            S_DIV: begin                                   // one quotient bit per cycle (restoring)
                gnorm_m <= gn_sf[31:16]; gnorm_e <= gn_sf[15:0];
                if (rem2 >= {1'b0, rr}) begin rem <= rem2 - {1'b0, rr}; q <= {q[78:0], 1'b1}; end
                else begin rem <= rem2; q <= {q[78:0], 1'b0}; end
                num <= {num[78:0], 1'b0};
                it <= it + 7'd1;
                if (it == 7'd79) st <= S_C;
            end
            S_C: begin
                if (clip_m == 16'sd0) begin c_m <= 16'sd0; c_e <= 16'sd0; end
                else if (ca >= 0 || $signed({17'd0, bitlen80(q)}) > -ca) begin c_m <= 16'sd16384; c_e <= -16'sd14; end
                else begin c_m <= c_sf[31:16]; c_e <= c_sf[15:0]; end
                st <= S_FIN;
            end
            S_FIN: begin busy <= 1'b0; done <= 1'b1; st <= S_IDLE; end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule
