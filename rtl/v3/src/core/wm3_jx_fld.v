// ============================================================================================================
// wm3_jx_fld: record-field jobs between port B (SRAM) and port L (lane memory): LOAD, STORE, ZERO and the
// E_g table store of TRAIN_A (hardware report §12.5, integration).
//
//   LOAD   the field stream of wm3_ag_field reads port B; 2 cycles later (MEM_LAT) each data word is written
//          to its lane's bank (same 4-value packing), each exponent entry is kept per lane. Special formats
//          (wm3_layout.vh spec): header words go to the sequencer's flags (INFER also keeps e_obs = field 1),
//          w = field 1 low byte, r = field 2, an activation record's r_hat = field 1 of word 415.
//          At the end the per-lane exponents go to the exponent file: the entries read, or the field's constant
//          (-14, -4, -12, 0), or INFER's e_obs.
//   STORE  the field stream reads the lane word (port L, latency 2) and writes port B 2 cycles later; values
//          from min(nval, len) on are written as 0; exponent entries come from operand a's exponents. INFER's
//          r_hat word is {0, e, r_hat, e_o} (e_o kept from the o_hat store); an activation r_hat sits in fields
//          1 (value) and 2 (exponent) of word 415.
//   ZERO   writes 0 to the slot's words in the enabled lanes; exponent -128 (ZERO_EXP).
//   E_g    (STORE of field Eg) the 20 E_g registers of the scalar unit, 4 per word, 8 words.
// ============================================================================================================
`timescale 1ns/1ps
// buses whose fields are used in part, and status outputs of sub-blocks that the job does not need
/* verilator lint_off UNUSEDSIGNAL */
module wm3_jx_fld (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [1:0]    op,           // 0 LOAD, 1 STORE, 2 ZERO, 3 E_T store (end of TRAIN_B)
    input  wire [17:0]   et_base,      // W + W_ET_OFF
    input  wire [1:0]    cmd,          // 0 INFER, 1 REFRESH, 2 TRAIN_A
    input  wire [5:0]    fid,
    input  wire [4:0]    var,
    input  wire [7:0]    lane_en,
    input  wire [11:0]   a_addr,
    input  wire [11:0]   d_addr,
    input  wire [8:0]    len,
    input  wire [127:0]  ea_val,
    input  wire [125:0]  fbases,       // IO, TIN, SACT, SDLT, RIN, RX0, ROUT
    output reg           done,
    // port B
    output reg           b_en,
    output reg           b_we,
    output reg  [7:0]    b_be,
    output reg  [17:0]   b_addr,
    output reg  [63:0]   b_wdata,
    input  wire [63:0]   b_rdata,
    // port L
    output reg           l_en,
    output reg  [7:0]    l_we,
    output reg  [9:0]    l_addr,
    output reg  [511:0]  l_wdata,
    input  wire [511:0]  l_rdata,
    // E_g registers of the scalar unit
    output reg  [4:0]    eg_tensor,
    input  wire [15:0]   eg_val,
    // header words (flags) and the exponent-file write
    output reg           hdr_we,
    output reg  [2:0]    hdr_lane,
    output reg  [63:0]   hdr_word,
    output reg           ef_we,
    output reg  [127:0]  ef_val
);
    /* verilator lint_off UNUSEDPARAM */
    `include "wm3_layout.vh"
    /* verilator lint_on UNUSEDPARAM */

    localparam [2:0] S_IDLE = 3'd0, S_RUN = 3'd1, S_DRAIN = 3'd2, S_ZERO = 3'd3, S_EG = 3'd4, S_FIN = 3'd5;
    reg [2:0]  st;
    reg        is_st;
    reg [1:0]  dr;                        // drain counter (pipe depth 2)
    reg [9:0]  slot;
    reg [8:0]  nkeep;                     // values kept by a store: min(nval, len)
    reg [15:0] e_obs, e_o;
    reg [15:0] e_l [0:7];
    reg [9:0]  zw, znw, zbase;
    reg [2:0]  egw;
    reg        et;                   // E_T store: 5 words at et_base (E_g: 8 words in SCR_DELTA)
    reg [1:0]  egq;
    reg [47:0] egacc;

    // ---------------------------------------------------------------- the field stream
    wire        a_v, a_we, a_done, a_busy;
    wire [2:0]  a_kind, a_lane;
    wire [1:0]  a_sel;
    wire [7:0]  a_be;
    wire [17:0] a_addr_b;
    wire [9:0]  a_laddr;
    wire [92:0] desc;
    wire [92:0] ndesc = fdesc({cmd, fid});                     // descriptor of the starting job
    wire [1:0]  n_lanes = ndesc[FD_LANES +: FD_LANES_W];
    wire [8:0]  n_nval = ndesc[FD_NVAL +: FD_NVAL_W];
    wire        ag_start = start && op != 2'd2 && n_lanes != 2'd2;
    wm3_ag_field u_ag (.clk(clk), .rst_n(rst_n), .start(ag_start), .cmd(cmd), .fid(fid), .store(op == 2'd1),
        .var(var), .en(lane_en), .slot(op == 2'd1 ? {1'b0, a_addr[10:2]} : {1'b0, d_addr[10:2]}), .bases(fbases),
        .adv(1'b1), .v(a_v), .kind(a_kind), .sel(a_sel), .we(a_we), .be(a_be), .addr(a_addr_b), .laddr(a_laddr),
        .lane(a_lane), .desc(desc), .done(a_done), .busy(a_busy));
    wire [2:0]  d_esrc = desc[FD_ESRC +: FD_ESRC_W];
    wire [2:0]  d_spec = desc[FD_SPEC +: FD_SPEC_W];
    wire [8:0]  d_nval = desc[FD_NVAL +: FD_NVAL_W];

    // two-stage pipe of accepted accesses: the data arrives (port B read, port L read) in stage 2
    reg        p1v, p2v;
    reg [2:0]  p1k, p2k, p1l, p2l;
    reg [1:0]  p1s, p2s;
    reg [7:0]  p1b, p2b;
    reg [17:0] p1a, p2a;
    reg [9:0]  p1w, p2w;

    function [15:0] f16;
        input [63:0] w;
        input [1:0] s;
        begin
            f16 = w[16 * s +: 16];
        end
    endfunction
    // a store's word: values at index >= nkeep are 0
    function [63:0] keep;
        input [63:0] w;
        input [9:0] wi;
        integer q;
        begin
            for (q = 0; q < 4; q = q + 1)
                keep[16 * q +: 16] = ({wi, 2'd0} + q[11:0] < {3'd0, nkeep}) ? w[16 * q +: 16] : 16'd0;
        end
    endfunction

    wire [63:0]  lw = l_rdata[64 * p2l +: 64];          // the lane word of a store (stage 2)
    wire [15:0]  ea_l = ea_val[16 * p2l +: 16];
    wire [15:0]  ea_0 = ea_val[15:0];
    reg  [63:0]  ld_word;                                // a load's lane word (stage 2)
    always @(*) begin
        case (d_spec)
            3'd1, 3'd2: ld_word = 64'd0;                                  // header / v: flags only
            3'd3:       ld_word = {56'd0, b_rdata[23:16]};                // w: field 1 low byte
            3'd4:       ld_word = {48'd0, f16(b_rdata, 2'd2)};            // r: field 2
            3'd5:       ld_word = {48'd0, f16(b_rdata, 2'd1)};            // activation r_hat: field 1
            default:    ld_word = b_rdata;
        endcase
    end
    reg [63:0] st_word;
    always @(*) begin
        if (p2k == 3'd1) st_word = (p2b == 8'hFF) ? {48'd0, ea_l} : {4{ea_l}};
        else case (d_spec)
            3'd7:    st_word = {16'd0, ea_0, lw[15:0], e_o};             // INFER r_hat
            3'd5:    st_word = {16'd0, ea_l, lw[15:0], 16'd0};           // activation r_hat (fields 1, 2)
            default: st_word = keep(lw, p2w - slot);
        endcase
    end

    integer l;
    always @(*) begin
        b_en = 1'b0; b_we = 1'b0; b_be = 8'd0; b_addr = 18'd0; b_wdata = 64'd0;
        l_en = 1'b0; l_we = 8'd0; l_addr = 10'd0; l_wdata = 512'd0;
        hdr_we = 1'b0; hdr_lane = p2l; hdr_word = b_rdata;
        if (st == S_RUN || st == S_DRAIN) begin
            if (!is_st) begin
                b_en = a_v; b_addr = a_addr_b;                            // read
                if (p2v && p2k == 3'd0) begin
                    l_en = 1'b1; l_we = 8'd1 << p2l; l_addr = p2w; l_wdata = {8{ld_word}};
                    hdr_we = d_spec >= 3'd1 && d_spec <= 3'd4;
                end
            end else begin
                if (a_v && a_kind == 3'd0) begin l_en = 1'b1; l_addr = a_laddr; end
                if (p2v) begin b_en = 1'b1; b_we = 1'b1; b_be = p2b; b_addr = p2a; b_wdata = st_word; end
            end
        end else if (st == S_ZERO) begin
            l_en = 1'b1; l_we = lane_en; l_addr = zbase + zw;
        end else if (st == S_EG && egq == 2'd3) begin
            b_en = 1'b1; b_we = 1'b1; b_be = 8'hFF; b_addr = (et ? et_base : fbases[18 * 3 +: 18] + EG_OFF) + {15'd0, egw};
            b_wdata = {eg_tensor < 5'd20 ? eg_val : 16'd0, egacc};
        end
    end
    always @(*) eg_tensor = {egw, egq};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; done <= 1'b0; ef_we <= 1'b0; ef_val <= 128'd0; p1v <= 1'b0; p2v <= 1'b0;
            e_obs <= 16'd0; e_o <= 16'd0; is_st <= 1'b0; dr <= 2'd0; slot <= 10'd0; nkeep <= 9'd0;
            zw <= 10'd0; znw <= 10'd0; zbase <= 10'd0; egw <= 3'd0; egq <= 2'd0; egacc <= 48'd0; et <= 1'b0;
            for (l = 0; l < 8; l = l + 1) e_l[l] <= 16'd0;
        end else begin
            done <= 1'b0; ef_we <= 1'b0;
            // the access pipe
            p1v <= a_v && (st == S_RUN); p1k <= a_kind; p1l <= a_lane; p1s <= a_sel; p1b <= a_be; p1a <= a_addr_b;
            p1w <= a_laddr;
            p2v <= p1v; p2k <= p1k; p2l <= p1l; p2s <= p1s; p2b <= p1b; p2a <= p1a; p2w <= p1w;
            if (p2v && !is_st) begin
                if (p2k == 3'd1) e_l[p2l] <= f16(b_rdata, p2s);
                if (p2k == 3'd0 && d_spec == 3'd1) e_obs <= f16(b_rdata, 2'd1);
                if (p2k == 3'd0 && d_spec == 3'd5) e_l[p2l] <= f16(b_rdata, 2'd2);      // activation r_hat
            end
            case (st)
                S_IDLE: if (start) begin
                    is_st <= op == 2'd1; et <= op == 2'd3;
                    slot <= op == 2'd1 ? {1'b0, a_addr[10:2]} : {1'b0, d_addr[10:2]};
                    nkeep <= (n_nval < len) ? n_nval : len;
                    if (op == 2'd1 && ndesc[FD_SPEC +: FD_SPEC_W] == 3'd6) e_o <= ea_val[15:0];
                    if (op == 2'd2) begin
                        zw <= 10'd0;
                        if (d_addr[11]) begin zbase <= 10'd512 + {1'b0, d_addr[8:0]}; znw <= {1'b0, len}; end
                        else begin zbase <= {1'b0, d_addr[10:2]}; znw <= {3'd0, len[8:2]} + {9'd0, len[1:0] != 2'd0}; end
                        st <= S_ZERO;
                    end else if (op == 2'd3 || n_lanes == 2'd2) begin
                        egw <= 3'd0; egq <= 2'd0; st <= S_EG;
                    end else st <= S_RUN;
                end
                S_RUN: if (a_done) begin dr <= 2'd0; st <= S_DRAIN; end
                S_DRAIN: begin
                    dr <= dr + 2'd1;
                    if (dr == 2'd2) begin
                        if (!is_st) begin
                            for (l = 0; l < 8; l = l + 1)
                                case (d_esrc)
                                    3'd0: ef_val[16 * l +: 16] <= e_l[l];
                                    3'd1: ef_val[16 * l +: 16] <= -16'sd14;
                                    3'd2: ef_val[16 * l +: 16] <= -16'sd4;
                                    3'd3: ef_val[16 * l +: 16] <= -16'sd12;
                                    3'd5: ef_val[16 * l +: 16] <= e_obs;
                                    default: ef_val[16 * l +: 16] <= 16'd0;
                                endcase
                            ef_we <= 1'b1;
                        end
                        st <= S_FIN;
                    end
                end
                S_ZERO: begin
                    zw <= zw + 10'd1;
                    if (zw == znw - 10'd1) begin ef_val <= {8{16'hFF80}}; ef_we <= 1'b1; st <= S_FIN; end
                end
                S_EG: begin
                    egq <= egq + 2'd1;
                    case (egq)
                        2'd0: egacc[15:0] <= eg_tensor < 5'd20 ? eg_val : 16'd0;
                        2'd1: egacc[31:16] <= eg_tensor < 5'd20 ? eg_val : 16'd0;
                        2'd2: egacc[47:32] <= eg_tensor < 5'd20 ? eg_val : 16'd0;
                        default: if (egw == (et ? 3'd4 : 3'd7)) st <= S_FIN; else egw <= egw + 3'd1;
                    endcase
                end
                S_FIN: begin done <= 1'b1; st <= S_IDLE; end
                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
/* verilator lint_on UNUSEDSIGNAL */
