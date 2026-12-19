// ============================================================================================================
// wm3_mac: MAC engine of the WM-chip v3 core (hardware design report, decision H2)
//
// 16 signed 16x16-bit multipliers, one bank of 16 x 16 accumulators (40-bit, saturating). One bank is enough
// because the sequencer never accumulates while it drains (H3.1: one thing at a time).
// The engine only handles integer mantissas: every block exponent is tracked by the sequencer, which passes
// one right-shift amount per issue (`shift`) and reads the drained accumulators with the exponent it computed.
//
// Two operating modes (`outer`):
//
//   outer = 0   DOT mode, used for y = W x (mode 1) and d_in = W^T d (mode 2).
//               8 lanes x 2 products: lane l computes a0*b[2l] + a1*b[2l+1].
//               Mode 1 feeds two weights of one row  W[r][c], W[r][c+1] with b = x_l[c], x_l[c+1];
//               mode 2 feeds two weights of one column W[r][c], W[r+1][c] with b = d_l[r], d_l[r+1].
//               Each lane keeps an exact partial sum over the products of one tile row (or column); on `last`
//               the partial is shifted right by `shift` (round half up) and added to acc[sel][l].
//               `lane_en` masks lanes whose result must not be written (blind-span windows).
//
//   outer = 1   OUTER mode, used for dW += d * input^T (mode 3).
//               a0 (one d value) times b[j] (16 inputs of one record): each exact product is shifted right by
//               `shift` (round half up) and added to acc[sel][j], j = 0..15. lane_en and last are ignored.
//
// Accumulator access outside the pipeline (these act at the clock edge of their own issue cycle):
//   init   : write one row acc[init_sel][0..15] = init_data (bias load or zero)
//   clr    : zero all 256 accumulators
//   drain  : read row acc[drain_sel][0..15]; appears on out_data in the next cycle
//
// Timing. An accumulate issued in cycle t writes the array at the end of cycle t+2, so a drain issued in cycle
// t+3 or later sees it (ACC_LAT = 3). init and clr write at the end of their issue cycle. The sequencer must not
// init or clear while accumulates are in flight, and must not issue init and clr on the same cycle.
//
// Rounding: rsr(x, s) = x if s = 0, else (x + 2^(s-1)) >>> min(s, 62)  (arithmetic, round half up).
// Saturation: acc + addend is clamped to +-(2^39 - 1).
// ============================================================================================================
module wm3_mac (
    input  wire          clk,
    input  wire          rst_n,
    // issue port
    input  wire          in_valid,
    input  wire          outer,          // 0 = DOT (modes 1, 2), 1 = OUTER (mode 3)
    input  wire          last,           // DOT: last issue of a tile row / column
    input  wire [3:0]    acc_sel,        // accumulator row
    input  wire [5:0]    shift,          // right shift before accumulation (round half up)
    input  wire [7:0]    lane_en,        // DOT: lanes written on `last`
    input  wire [31:0]   a_in,           // 2 x 16 bit: a0 = [15:0], a1 = [31:16]
    input  wire [255:0]  b_in,           // 16 x 16 bit: b[j] = [16j+15:16j]
    // accumulator init / clear
    input  wire          init_valid,
    input  wire [3:0]    init_sel,
    input  wire [639:0]  init_data,      // 16 x 40 bit
    input  wire          clr_valid,
    // drain
    input  wire          drain_valid,
    input  wire [3:0]    drain_sel,
    output reg           out_valid,
    output reg  [639:0]  out_data        // 16 x 40 bit: column j = [40j+39:40j]
);

    localparam integer AW = 40;          // accumulator width
    localparam integer PW = 38;          // partial / addend width (16 products of 2^30 fit in 36 bits)

    // ---------------------------------------------------------------- helpers
    function signed [PW-1:0] rsr;        // round-half-up arithmetic right shift
        input signed [PW-1:0] x;
        input [5:0] s;
        reg signed [63:0] xe;
        reg [5:0] sc;
        begin
            if (s == 6'd0) rsr = x;
            else begin
                sc = (s > 6'd62) ? 6'd62 : s;
                xe = {{(64-PW){x[PW-1]}}, x};
                xe = xe + (64'sd1 <<< (sc - 6'd1));
                xe = xe >>> sc;
                rsr = xe[PW-1:0];
            end
        end
    endfunction

    function [AW-1:0] sat_add;           // saturating acc + addend
        input signed [AW-1:0] a;
        input signed [PW-1:0] b;
        reg signed [AW:0] s;
        begin
            s = {a[AW-1], a} + {{(AW+1-PW){b[PW-1]}}, b};
            if (s > $signed({2'b00, {(AW-1){1'b1}}}))       sat_add = {1'b0, {(AW-1){1'b1}}};
            else if (s < -$signed({2'b00, {(AW-1){1'b1}}})) sat_add = {1'b1, {(AW-2){1'b0}}, 1'b1};
            else                                              sat_add = s[AW-1:0];
        end
    endfunction

    function signed [31:0] mul16;        // signed 16 x 16 -> 32
        input [15:0] a;
        input [15:0] b;
        reg [31:0] p;
        begin
            p = {{16{a[15]}}, a} * {{16{b[15]}}, b};   // low 32 bits of the sign-extended product
            mul16 = p;
        end
    endfunction

    function signed [PW-1:0] sx;         // sign-extend a 32-bit product to the partial width
        input [31:0] x;
        begin
            sx = {{(PW-32){x[31]}}, x};
        end
    endfunction

    integer i, j, k;

    // ---------------------------------------------------------------- stage 1: multiply
    reg               s1_valid, s1_outer, s1_last;
    reg  [3:0]        s1_sel;
    reg  [5:0]        s1_shift;
    reg  [7:0]        s1_lane;
    reg signed [31:0] s1_prod [0:15];


    // control: reset; data: no reset (written before use)
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) s1_valid <= 1'b0;
        else        s1_valid <= in_valid;
    end

    always @(posedge clk) begin
        if (in_valid) begin
            s1_outer <= outer; s1_last <= last;
            s1_sel <= acc_sel; s1_shift <= shift; s1_lane <= lane_en;
            for (i = 0; i < 16; i = i + 1)
                // multiplier i: OUTER uses a0 for all; DOT uses a0 for even i, a1 for odd i
                s1_prod[i] <= mul16((outer || i[0] == 1'b0) ? a_in[15:0] : a_in[31:16], b_in[16*i +: 16]);
        end
    end

    // ---------------------------------------------------------------- stage 2: pair sum, partials, shift
    reg               s2_wr;
    reg  [3:0]        s2_sel;
    reg  [15:0]       s2_colen;
    reg signed [PW-1:0] s2_add  [0:15];
    reg signed [PW-1:0] psum    [0:7];       // DOT partial sums, one per lane
    reg signed [PW-1:0] lane_sum [0:7];

    always @(*) begin
        for (k = 0; k < 8; k = k + 1)
            lane_sum[k] = psum[k] + sx(s1_prod[2*k]) + sx(s1_prod[2*k+1]);
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_wr <= 1'b0;
            for (i = 0; i < 8; i = i + 1) psum[i] <= {PW{1'b0}};
        end else begin
            s2_wr <= s1_valid && (s1_outer || s1_last);
            if (s1_valid && !s1_outer)
                for (i = 0; i < 8; i = i + 1) psum[i] <= s1_last ? {PW{1'b0}} : lane_sum[i];
        end
    end

    always @(posedge clk) begin
        if (s1_valid) begin
            s2_sel   <= s1_sel;
            s2_colen <= s1_outer ? 16'hFFFF : {8'h00, s1_lane};
            for (i = 0; i < 16; i = i + 1)
                s2_add[i] <= rsr(s1_outer ? sx(s1_prod[i]) : (i < 8 ? lane_sum[i % 8] : {PW{1'b0}}), s1_shift);
        end
    end

    // ---------------------------------------------------------------- stage 3: accumulator array
    reg [AW-1:0] acc [0:255];                // index = row*16 + col

    always @(posedge clk) begin                // no reset: the sequencer clears the bank before use
        if (clr_valid)
            for (i = 0; i < 256; i = i + 1) acc[i] <= {AW{1'b0}};
        if (init_valid)
            for (j = 0; j < 16; j = j + 1) acc[{init_sel, j[3:0]}] <= init_data[AW*j +: AW];
        if (s2_wr)
            for (j = 0; j < 16; j = j + 1)
                if (s2_colen[j])
                    acc[{s2_sel, j[3:0]}] <= sat_add(acc[{s2_sel, j[3:0]}], s2_add[j]);
    end

    // ---------------------------------------------------------------- drain
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) out_valid <= 1'b0;
        else        out_valid <= drain_valid;
    end

    always @(posedge clk) begin
        if (drain_valid)
            for (j = 0; j < 16; j = j + 1) out_data[AW*j +: AW] <= acc[{drain_sel, j[3:0]}];
    end

endmodule
