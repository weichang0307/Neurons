// ============================================================================================================
// wm3_jx_ui: the UNITIO job of TRAIN_B (hardware report §11.5, §12.5): one AdamW unit's W (16-bit), m (8-bit,
// signed) and sqrt(v) codes (8-bit) between the SRAM and the lane memory, with their exponent entries and the
// unit top T. Reference: golden_v3_jobs.CoreB.unit_io.
// A unit's element i = 8k + l lives in lane l, position k. The address stream (wm3_ag_unit) gives each SRAM
// word's lane word and its position in the 512-bit gather buffer:
//   W word w   = elements 4w .. 4w+3 -> lanes 4 (w mod 2) .. +3, position (w / 2) mod 4
//   m / code w = elements 8w .. 8w+7 -> lanes 0 .. 7, position w mod 4
//   load : words are gathered; a full lane word (or the unit's last word) is written to all 8 banks; then the
//          exponents go to the exponent file (W -> operand a, m -> b, codes -> d with 0) and T to t_u
//   store: every word's lane word is read (port L, latency 2) and the SRAM word assembled from it; the
//          exponent entries come from operands a (W) and b (m), the top from T_n of the vector unit
// ============================================================================================================
`timescale 1ns/1ps
// buses whose fields are used in part, and status outputs of sub-blocks that the job does not need
/* verilator lint_off UNUSEDSIGNAL */
module wm3_jx_ui (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire          store,
    input  wire [9:0]    unit,
    input  wire [4:0]    tensor,
    input  wire [11:0]   sa_w,         // W slot
    input  wire [11:0]   sa_m,         // m slot
    input  wire [11:0]   sa_c,         // code slot
    input  wire [127:0]  ea_val,
    input  wire [127:0]  eb_val,
    input  wire [15:0]   tn,
    input  wire [17:0]   base_w,
    input  wire [17:0]   base_opt,
    output reg           done,
    output reg           b_en,
    output reg           b_we,
    output reg  [7:0]    b_be,
    output reg  [17:0]   b_addr,
    output reg  [63:0]   b_wdata,
    input  wire [63:0]   b_rdata,
    output reg           l_en,
    output reg  [7:0]    l_we,
    output reg  [9:0]    l_addr,
    output reg  [511:0]  l_wdata,
    input  wire [511:0]  l_rdata,
    output reg           ef_we,
    output reg  [1:0]    ef_sel,
    output reg  [127:0]  ef_val,
    output reg  [15:0]   tu            // T of the unit's stored codes (for DEC)
);
    wire        a_v, a_we, a_done, a_busy;
    wire [2:0]  a_kind, a_lane;
    wire [1:0]  a_sub, a_sel;
    wire [7:0]  a_be;
    wire [17:0] a_addr_b;
    wire [9:0]  a_laddr;
    reg         run, st, tile;
    /* verilator lint_off UNUSEDPARAM */
    `include "wm3_layout.vh"
    /* verilator lint_on UNUSEDPARAM */
    wm3_ag_unit u_ag (.clk(clk), .rst_n(rst_n), .start(start), .unit(unit), .tensor(tensor), .store(store),
        .slots({sa_c[11:2], sa_m[11:2], sa_w[11:2]}), .base_w(base_w), .base_opt(base_opt), .adv(1'b1),
        .v(a_v), .kind(a_kind), .sub(a_sub), .sel(a_sel), .we(a_we), .be(a_be), .addr(a_addr_b),
        .laddr(a_laddr), .lane(a_lane), .done(a_done), .busy(a_busy));

    // the access pipe (data in stage 2), and the last word of each part (bias units fill partial lane words)
    reg        p1v, p2v;
    reg [2:0]  p1k, p2k, p1l, p2l;
    reg [1:0]  p1u, p2u, p1s, p2s;
    reg [7:0]  p1b, p2b;
    reg [17:0] p1a, p2a;
    reg [9:0]  p1w, p2w;
    reg [511:0] gb;                          // gather buffer: lane l, position p at 64 l + 16 p
    reg [15:0] e_w, e_m;
    reg [2:0]  fin;

    // load: the gather buffer with the current word merged in
    reg [511:0] gnext;
    integer l, q;
    always @(*) begin
        gnext = gb;
        if (p2u == 2'd0)
            for (q = 0; q < 4; q = q + 1) gnext[64 * (4 * p2l[0] + q) + 16 * p2l[2:1] +: 16] = b_rdata[16 * q +: 16];
        else
            for (l = 0; l < 8; l = l + 1)
                gnext[64 * l + 16 * p2l[1:0] +: 16] = p2u == 2'd1 ? {{8{b_rdata[8 * l + 7]}}, b_rdata[8 * l +: 8]}
                                                                  : {8'd0, b_rdata[8 * l +: 8]};
    end
    // store: the SRAM word from the lane word read for it
    reg [63:0] sw;
    always @(*) begin
        sw = 64'd0;
        if (p2k == 3'd1)
            sw = {4{p2u == 2'd0 ? ea_val[15:0] : p2u == 2'd1 ? eb_val[15:0] : tn}};
        else if (p2u == 2'd0)
            for (q = 0; q < 4; q = q + 1) sw[16 * q +: 16] = l_rdata[64 * (4 * p2l[0] + q) + 16 * p2l[2:1] +: 16];
        else
            for (l = 0; l < 8; l = l + 1) sw[8 * l +: 8] = l_rdata[64 * l + 16 * p2l[1:0] +: 8];
    end
    // a lane word is complete at position 3 (tile) or after the part's last word (bias: W 4 words, m 2 words)
    wire wfull = p2u == 2'd0 ? (p2l == (tile ? 3'd7 : 3'd3)) : (p2l[1:0] == (tile ? 2'd3 : 2'd1));

    always @(*) begin
        b_en = 1'b0; b_we = 1'b0; b_be = 8'd0; b_addr = 18'd0; b_wdata = 64'd0;
        l_en = 1'b0; l_we = 8'd0; l_addr = 10'd0; l_wdata = 512'd0;
        if (!st) begin
            b_en = a_v && run; b_addr = a_addr_b;
            if (p2v && p2k == 3'd0 && wfull) begin
                l_en = 1'b1; l_we = 8'hFF; l_addr = p2w; l_wdata = gnext;
            end
        end else begin
            if (a_v && run && a_kind == 3'd0) begin l_en = 1'b1; l_addr = a_laddr; end
            if (p2v) begin b_en = 1'b1; b_we = 1'b1; b_be = p2b; b_addr = p2a; b_wdata = sw; end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            run <= 1'b0; st <= 1'b0; p1v <= 1'b0; p2v <= 1'b0; done <= 1'b0; ef_we <= 1'b0; ef_sel <= 2'd0;
            ef_val <= 128'd0; tu <= 16'd0; gb <= 512'd0; fin <= 3'd0; e_w <= 16'd0; e_m <= 16'd0;
        end else begin
            done <= 1'b0; ef_we <= 1'b0;
            p1v <= a_v && run; p1k <= a_kind; p1l <= a_lane; p1u <= a_sub; p1s <= a_sel; p1b <= a_be; p1a <= a_addr_b;
            p1w <= a_laddr;
            p2v <= p1v; p2k <= p1k; p2l <= p1l; p2u <= p1u; p2s <= p1s; p2b <= p1b; p2a <= p1a; p2w <= p1w;
            if (start) begin run <= 1'b1; st <= store; fin <= 3'd0; tile <= t_tile(tensor); end
            if (a_done) begin run <= 1'b0; fin <= 3'd1; end
            if (p2v && !st) begin
                if (p2k == 3'd0) gb <= gnext;
                else case (p2u)
                    2'd0: e_w <= b_rdata[16 * p2s +: 16];
                    2'd1: e_m <= b_rdata[16 * p2s +: 16];
                    default: tu <= b_rdata[16 * p2s +: 16];
                endcase
            end
            // after the stream: 2 cycles for the pipe, then (load) the 3 exponent writes, then done
            if (fin != 3'd0 && !run) begin
                fin <= fin + 3'd1;
                if (fin == 3'd3 && !st) begin ef_we <= 1'b1; ef_sel <= 2'd0; ef_val <= {8{e_w}}; end
                if (fin == 3'd4 && !st) begin ef_we <= 1'b1; ef_sel <= 2'd1; ef_val <= {8{e_m}}; end
                if (fin == 3'd5 && !st) begin ef_we <= 1'b1; ef_sel <= 2'd2; ef_val <= 128'd0; end
                if (fin == 3'd6) begin done <= 1'b1; fin <= 3'd0; end
            end
        end
    end
endmodule
/* verilator lint_on UNUSEDSIGNAL */
