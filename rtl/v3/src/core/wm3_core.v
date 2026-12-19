// ============================================================================================================
// wm3_core: the WM-chip v3 core (hardware report §12.5, integration). AXI4-Lite registers, the step sequencer,
// and the blocks that run its jobs:
//   LOAD, STORE, ZERO        wm3_jx_fld (record fields, port B <-> port L)
//   MATVEC                   wm3_jx_mv (weight tiles -> MAC engine -> staging)
//   VPASS                    wm3_vec (vector unit)
//   EGMAX, NORMACC, CLIP     wm3_scalar (scalar unit)
//   GRADUNIT, UNITIO         TRAIN_B controllers
// Exactly one job runs at a time (H3.1), so each memory port is a plain multiplexer on the running job.
// The lane memory (port L) and the SRAM (port B) are outside the core (spec 7.1, 7.1b).
// ============================================================================================================
`timescale 1ns/1ps
// buses whose fields are used in part, and status outputs of sub-blocks that the job does not need
/* verilator lint_off UNUSEDSIGNAL */
module wm3_core (
    input  wire          clk,
    input  wire          rst_n,
    // AXI4-Lite slave
    input  wire [11:0]   s_awaddr,
    input  wire          s_awvalid,
    output wire          s_awready,
    input  wire [31:0]   s_wdata,
    input  wire [3:0]    s_wstrb,
    input  wire          s_wvalid,
    output wire          s_wready,
    output wire [1:0]    s_bresp,
    output wire          s_bvalid,
    input  wire          s_bready,
    input  wire [11:0]   s_araddr,
    input  wire          s_arvalid,
    output wire          s_arready,
    output wire [31:0]   s_rdata,
    output wire [1:0]    s_rresp,
    output wire          s_rvalid,
    input  wire          s_rready,
    output wire          irq,
    // port B: SRAM, 64 bit, read latency 2
    output reg           mem_en,
    output reg           mem_we,
    output reg  [7:0]    mem_be,
    output reg  [17:0]   mem_addr,
    output reg  [63:0]   mem_wdata,
    input  wire [63:0]   mem_rdata,
    // port L: lane memory, 8 banks x 64 bit, one address, read latency 2
    output reg           l_en,
    output reg  [7:0]    l_we,
    output reg  [9:0]    l_addr,
    output reg  [511:0]  l_wdata,
    input  wire [511:0]  l_rdata
);
    /* verilator lint_off UNUSEDPARAM */
    `include "wm3_step_defs.vh"
    `include "wm3_layout.vh"
    /* verilator lint_on UNUSEDPARAM */

    // ---------------------------------------------------------------- registers and sequencer
    wire         cmd_start, core_done;
    wire [2:0]   cmd_code;
    wire [161:0] bases;
    wire [23:0]  r_alpha, r_lrwd, r_clip, r_kobs, r_krew;
    wire [31:0]  rng_ctr;
    reg          ctr_we;
    reg  [31:0]  ctr_in;
    reg          gnorm_we;
    reg  [23:0]  gnorm_in;
    wire         seq_busy, seq_done;
    reg          etrun;                                 // TRAIN_B: the E_T store after the last step
    wire         core_busy_o;                           // through the E_T store (no idle cycle before it)
    wm3_regs u_regs (.clk(clk), .rst_n(rst_n), .s_awaddr(s_awaddr), .s_awvalid(s_awvalid), .s_awready(s_awready),
        .s_wdata(s_wdata), .s_wstrb(s_wstrb), .s_wvalid(s_wvalid), .s_wready(s_wready), .s_bresp(s_bresp),
        .s_bvalid(s_bvalid), .s_bready(s_bready), .s_araddr(s_araddr), .s_arvalid(s_arvalid), .s_arready(s_arready),
        .s_rdata(s_rdata), .s_rresp(s_rresp), .s_rvalid(s_rvalid), .s_rready(s_rready), .irq(irq),
        .cmd_start(cmd_start), .cmd_code(cmd_code), .core_busy(core_busy_o), .core_done(core_done),
        .gnorm_we(gnorm_we), .gnorm_in(gnorm_in), .ctr_we(ctr_we), .ctr_in(ctr_in), .bases(bases),
        .r_alpha(r_alpha), .r_lrwd(r_lrwd), .r_clip(r_clip), .r_kobs(r_kobs), .r_krew(r_krew), .rng_ctr(rng_ctr));

    wire         job_start;
    wire [145:0] entry;
    wire [9:0]   var;
    wire [7:0]   lane_en;
    reg          job_done;
    wire         hdr_we;
    wire [2:0]   hdr_lane;
    wire [63:0]  hdr_word;
    wire [127:0] ea_val, eb_val, ed_val, ed2_val;
    reg          ef_we;
    reg  [1:0]   ef_sel;
    reg  [127:0] ef_val;
    reg          max_we;
    wire [191:0] top, emin, v_top, v_emin;
    wire signed [15:0] reg_m, reg_e;
    reg  [23:0]  r_c;                                   // clip factor c (CLIP), SF16
    wm3_seq u_seq (.clk(clk), .rst_n(rst_n), .start(cmd_start), .cmd(cmd_code), .busy(seq_busy), .done(seq_done),
        .job_start(job_start), .entry(entry), .var(var), .lane_en(lane_en), .job_done(job_done),
        .hdr_we(hdr_we), .hdr_lane(hdr_lane), .hdr_word(hdr_word), .ea_val(ea_val), .eb_val(eb_val),
        .ed_val(ed_val), .ed2_val(ed2_val), .ef_we(ef_we), .ef_sel(ef_sel), .ef_lanes(8'hFF), .ef_val(ef_val),
        .max_we(max_we), .top_in(v_top), .emin_in(v_emin), .top(top), .emin(emin), .r_kobs(r_kobs),
        .r_krew(r_krew), .r_clip(r_clip), .r_alpha(r_alpha), .r_lrwd(r_lrwd), .r_c(r_c), .reg_m(reg_m),
        .reg_e(reg_e));

    // the running command (0 INFER, 1 REFRESH, 2 TRAIN_A, 3 TRAIN_B: the field descriptors' numbering)
    reg [1:0] ccmd;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) ccmd <= 2'd0;
        else if (cmd_start) ccmd <= cmd_code == 3'd1 ? 2'd0 : cmd_code == 3'd4 ? 2'd1 : cmd_code == 3'd2 ? 2'd2 : 2'd3;

    // ---------------------------------------------------------------- the job's fields
    wire [3:0]  kind = entry[F_KIND_LSB +: F_KIND_W];
    wire [4:0]  op = entry[F_OP_LSB +: F_OP_W];
    wire [4:0]  tensor = entry[F_TENSOR_LSB +: F_TENSOR_W];
    wire [5:0]  fid = entry[F_FIELD_LSB +: F_FIELD_W];
    wire [8:0]  len = entry[F_LEN_LSB +: F_LEN_W];
    wire [11:0] a_a = entry[F_A_LSB +: F_A_W], b_a = entry[F_B_LSB +: F_B_W];
    wire [11:0] d_a = entry[F_D_LSB +: F_D_W], d2_a = entry[F_D2_LSB +: F_D2_W];
    wire [3:0]  ea = entry[F_EA_LSB +: F_EA_W], eb = entry[F_EB_LSB +: F_EB_W];
    wire [3:0]  ed = entry[F_ED_LSB +: F_ED_W], ed2 = entry[F_ED2_LSB +: F_ED2_W];
    wire        d2v = entry[F_D2V_LSB];
    wire [17:0] base_w = bases[0 +: 18];
    wire [17:0] base_opt = bases[18 +: 18];
    wire [125:0] fbases = {bases[8 * 18 +: 18], bases[7 * 18 +: 18], bases[6 * 18 +: 18], bases[3 * 18 +: 18],
                           bases[2 * 18 +: 18], bases[4 * 18 +: 18], bases[5 * 18 +: 18]};

    localparam [2:0] U_NONE = 3'd0, U_FLD = 3'd1, U_MV = 3'd2, U_VEC = 3'd3, U_SCAL = 3'd4, U_GU = 3'd5,
                     U_NA = 3'd6, U_UI = 3'd7;
    reg [2:0] unit;                                     // the block running the job
    wire st_fld = job_start && (kind == K_LOAD || kind == K_STORE || kind == K_ZERO);
    wire st_mv  = job_start && kind == K_MATVEC;
    wire st_vec = job_start && kind == K_VPASS;
    wire st_eg  = job_start && kind == K_EGMAX;
    wire st_gu  = job_start && kind == K_GRADUNIT;
    wire st_na  = job_start && kind == K_NORMACC;
    wire st_cl  = job_start && kind == K_CLIP;
    wire st_ui  = job_start && kind == K_UNITIO;
    wire et_start = seq_done && ccmd == 2'd3;
    assign core_busy_o = seq_busy || etrun || et_start;

    // ---------------------------------------------------------------- TRAIN_B: the unit of the loop variable
    // The unit loops count u up from 0 by one, so the unit counter follows the loop variable: it restarts while
    // the variable is 0 and steps when it goes up.
    wire [4:0] ut, uR, uC;
    wire       uc_v, uc_done;
    wire [9:0] uc_u;
    reg  [9:0] var_q;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) var_q <= 10'd0;
        else var_q <= var;
    wm3_ag_ucnt u_ucnt (.clk(clk), .rst_n(rst_n), .start(var == 10'd0), .adv(var != var_q), .v(uc_v), .u(uc_u),
        .ti(ut), .R(uR), .C(uC), .done(uc_done));
    wire       ulen = entry[F_ULEN_LSB];
    wire [8:0] vlen = (ulen || kind == K_NORMACC) ? (t_tile(ut) ? 9'd32 : 9'd2) : len;

    // ---------------------------------------------------------------- field jobs
    wire        f_done, f_ben, f_bwe, f_len, f_hdr_we, f_efwe;
    wire [7:0]  f_bbe, f_lwe;
    wire [17:0] f_baddr;
    wire [63:0] f_bwdata;
    wire [9:0]  f_laddr;
    wire [511:0] f_lwdata;
    wire [4:0]  f_egt;
    wire [127:0] f_efval;
    wire signed [15:0] eg_rd, et_rd;
    wm3_jx_fld u_fld (.clk(clk), .rst_n(rst_n), .start(st_fld || et_start),
        .op(et_start ? 2'd3 : kind == K_LOAD ? 2'd0 : kind == K_STORE ? 2'd1 : 2'd2), .et_base(base_w + W_ET_OFF),
        .cmd(ccmd), .fid(fid), .var(var[4:0]), .lane_en(lane_en), .a_addr(a_a), .d_addr(d_a), .len(len),
        .ea_val(ea_val), .fbases(fbases), .done(f_done), .b_en(f_ben), .b_we(f_bwe), .b_be(f_bbe),
        .b_addr(f_baddr), .b_wdata(f_bwdata), .b_rdata(mem_rdata), .l_en(f_len), .l_we(f_lwe), .l_addr(f_laddr),
        .l_wdata(f_lwdata), .l_rdata(l_rdata), .eg_tensor(f_egt), .eg_val(etrun ? et_rd : eg_rd), .hdr_we(hdr_we),
        .hdr_lane(hdr_lane), .hdr_word(hdr_word), .ef_we(f_efwe), .ef_val(f_efval));

    // ---------------------------------------------------------------- MATVEC
    wire        m_done, m_ben, m_len, m_efwe;
    wire [17:0] m_baddr;
    wire [7:0]  m_lwe;
    wire [9:0]  m_laddr;
    wire [511:0] m_lwdata;
    wire [127:0] m_efval;
    wire        mac_v, mac_last, mac_init, mac_clr, mac_drain, mac_ov;
    wire [3:0]  mac_sel;
    wire [5:0]  mac_shift;
    wire [31:0] mac_a;
    wire [255:0] mac_b;
    wire [639:0] mac_init_data, mac_out;
    wm3_jx_mv u_mv (.clk(clk), .rst_n(rst_n), .start(st_mv), .tensor(tensor), .mode2(entry[F_MODE_LSB]),
        .lane_en(lane_en), .a_addr(a_a), .d_addr(d_a), .ea_val(ea_val), .base_w(base_w), .done(m_done),
        .b_en(m_ben), .b_addr(m_baddr), .b_rdata(mem_rdata), .l_en(m_len), .l_we(m_lwe), .l_addr(m_laddr),
        .l_wdata(m_lwdata), .l_rdata(l_rdata), .m_valid(mac_v), .m_last(mac_last), .m_sel(mac_sel),
        .m_shift(mac_shift), .m_a(mac_a), .m_b(mac_b), .m_init(mac_init), .m_init_data(mac_init_data),
        .m_clr(mac_clr), .m_drain(mac_drain), .m_out_valid(mac_ov), .m_out(mac_out), .ef_we(m_efwe),
        .ef_val(m_efval));
    // ---------------------------------------------------------------- GRADUNIT (MAC engine in OUTER mode)
    wire        g_done, g_ben, g_len, g_efwe, g_mv, g_mclr, g_mdrain;
    wire [17:0] g_baddr;
    wire [7:0]  g_lwe;
    wire [9:0]  g_laddr;
    wire [511:0] g_lwdata;
    wire [127:0] g_efval;
    wire [3:0]  g_msel;
    wire [5:0]  g_mshift;
    wire [31:0] g_ma;
    wire [255:0] g_mb;
    wm3_jx_gu u_gu (.clk(clk), .rst_n(rst_n), .start(st_gu), .tensor(ut), .R(uR), .C(uC), .d_addr(a_a),
        .base_sact(bases[2 * 18 +: 18]), .base_sdlt(bases[3 * 18 +: 18]), .base_tin(bases[4 * 18 +: 18]),
        .done(g_done), .b_en(g_ben), .b_addr(g_baddr), .b_rdata(mem_rdata), .l_en(g_len), .l_we(g_lwe),
        .l_addr(g_laddr), .l_wdata(g_lwdata), .m_valid(g_mv), .m_sel(g_msel), .m_shift(g_mshift), .m_a(g_ma),
        .m_b(g_mb), .m_clr(g_mclr), .m_drain(g_mdrain), .m_out(mac_out), .ef_we(g_efwe), .ef_val(g_efval));
    wire gsel = unit == U_GU;
    wm3_mac u_mac (.clk(clk), .rst_n(rst_n), .in_valid(gsel ? g_mv : mac_v), .outer(gsel), .last(mac_last),
        .acc_sel(gsel ? g_msel : mac_sel), .shift(gsel ? g_mshift : mac_shift), .lane_en(8'hFF),
        .a_in(gsel ? g_ma : mac_a), .b_in(gsel ? g_mb : mac_b), .init_valid(!gsel && mac_init), .init_sel(mac_sel),
        .init_data(mac_init_data), .clr_valid(gsel ? g_mclr : mac_clr), .drain_valid(gsel ? g_mdrain : mac_drain),
        .drain_sel(gsel ? g_msel : mac_sel), .out_valid(mac_ov), .out_data(mac_out));

    // ---------------------------------------------------------------- UNITIO
    wire        u_done, u_ben, u_bwe, u_len, u_efwe;
    wire [7:0]  u_bbe, u_lwe;
    wire [17:0] u_baddr;
    wire [63:0] u_bwdata;
    wire [9:0]  u_laddr;
    wire [511:0] u_lwdata;
    wire [1:0]  u_efsel;
    wire [127:0] u_efval;
    wire [15:0] u_tu;
    wire        u_store = entry[F_STORE_LSB];
    wm3_jx_ui u_ui (.clk(clk), .rst_n(rst_n), .start(st_ui), .store(u_store), .unit(var), .tensor(ut),
        .sa_w(a_a), .sa_m(b_a), .sa_c(d_a), .ea_val(ea_val), .eb_val(eb_val), .tn(tn), .base_w(base_w),
        .base_opt(base_opt), .done(u_done), .b_en(u_ben), .b_we(u_bwe), .b_be(u_bbe), .b_addr(u_baddr),
        .b_wdata(u_bwdata), .b_rdata(mem_rdata), .l_en(u_len), .l_we(u_lwe), .l_addr(u_laddr), .l_wdata(u_lwdata),
        .l_rdata(l_rdata), .ef_we(u_efwe), .ef_sel(u_efsel), .ef_val(u_efval), .tu(u_tu));

    // ---------------------------------------------------------------- vector unit
    wire        v_busy, v_done, v_len;
    wire [7:0]  v_lwe;
    wire [9:0]  v_laddr;
    wire [511:0] v_lwdata;
    wire signed [15:0] v_tn;
    wire [31:0] v_ctr;
    wire [127:0] v_ed, v_ed2;
    wire [47:0] v_sq;
    reg  signed [15:0] tn;
    wm3_vec u_vec (.clk(clk), .rst_n(rst_n), .start(st_vec || st_na), .op(kind == K_NORMACC ? OP_SQSUM : op),
        .len(vlen), .a_addr(a_a), .b_addr(b_a),
        .d_addr(d_a), .d2_addr(d2_a), .a_pe(ea == 4'd15), .b_pe(eb == 4'd15), .d_pe(ed == 4'd15),
        .d2_pe(ed2 == 4'd15), .d2_v(d2v), .bsc(entry[F_BSC_LSB]), .bits(entry[F_BITS_LSB +: F_BITS_W]),
        .sto(entry[F_STO_LSB]), .acc(entry[F_ACC_LSB]), .k(entry[F_K_LSB +: F_K_W]), .ke(entry[F_KE_LSB +: F_KE_W]),
        .reg_m(reg_m), .reg_e(reg_e), .lane_en(lane_en), .tu(u_tu), .tn_in(tn), .ctr_in(rng_ctr),
        .top_in(top), .emin_in(emin), .ea_in(ea_val), .eb_in(eb_val), .busy(v_busy), .done(v_done),
        .top_out(v_top), .emin_out(v_emin), .tn_out(v_tn), .ctr_out(v_ctr), .ed_val(v_ed), .ed2_val(v_ed2),
        .sq_out(v_sq), .l_en(v_len), .l_we(v_lwe), .l_addr(v_laddr), .l_wdata(v_lwdata), .l_rdata(l_rdata));

    // ---------------------------------------------------------------- scalar unit
    wire        s_busy, s_done, s_len;
    wire [7:0]  s_lwe;
    wire [9:0]  s_laddr;
    wire [511:0] s_lwdata;
    wire signed [15:0] s_gm, s_ge, s_cm, s_ce;
    wire        s_clr = cmd_start && (cmd_code == 3'd2 || cmd_code == 3'd3);
    // NORMACC: NPUT after the SQSUM pass; UNITIO store: ETMAX with the stored W exponent; CLIP
    reg         s_np, s_etx;                            // start pulses of NPUT, ETMAX
    reg  [39:0] s_sq;
    wire [2:0]  s_cmd = s_clr ? 3'd0 : st_eg ? 3'd1 : s_etx ? 3'd2 : s_np ? 3'd3 : 3'd4;
    wire [15:0] ea0 = ea_val[15:0];
    wm3_scalar u_scal (.clk(clk), .rst_n(rst_n), .start(st_eg || s_clr || s_np || s_etx || st_cl), .cmd(s_cmd),
        .tensor(unit == U_UI ? ut : tensor), .ea_in(ea_val), .eb_in(eb_val), .b_v(t_tile(tensor)),
        .lane_en(lane_en), .e_in(s_np ? {ea0[14:0], 1'b0} : ea0),
        .unit(st_cl ? t_u0(5'd19) + 10'd1 : var), .s_in(s_sq), .clip_m(r_clip[15:0]),
        .clip_e({{8{r_clip[23]}}, r_clip[23:16]}),
        .busy(s_busy), .done(s_done), .gnorm_m(s_gm), .gnorm_e(s_ge), .c_m(s_cm), .c_e(s_ce),
        .rd_tensor(f_egt), .eg_rd(eg_rd), .et_rd(et_rd), .l_en(s_len), .l_we(s_lwe), .l_addr(s_laddr),
        .l_wdata(s_lwdata), .l_rdata(l_rdata));

    // ---------------------------------------------------------------- job completion
    // A vector pass ends by writing its result exponents (d, then d2) into the exponent file.
    reg [1:0] vf;                                       // 1: write d, 2: write d2, then done
    reg       vw_d, vw_d2;
    reg [127:0] ved, ved2;
    wire writes_d = !(op == OP_NOP || op == OP_MAX || op == OP_MAXU || op == OP_SQSUM);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            unit <= U_NONE; vf <= 2'd0; tn <= 16'sd0; vw_d <= 1'b0; vw_d2 <= 1'b0; ved <= 128'd0; ved2 <= 128'd0;
        end else begin
            if (job_start)
                unit <= st_fld ? U_FLD : st_mv ? U_MV : st_vec ? U_VEC : (st_eg || st_cl) ? U_SCAL : st_gu ? U_GU
                      : st_na ? U_NA : st_ui ? U_UI : U_NONE;
            if (et_start) unit <= U_FLD;
            if (v_done && unit == U_VEC) begin vf <= 2'd1; vw_d <= writes_d; vw_d2 <= d2v; ved <= v_ed; ved2 <= v_ed2; tn <= v_tn; end
            else if (vf == 2'd1) vf <= 2'd2;
            else if (vf == 2'd2) vf <= 2'd0;
            if (cmd_start) tn <= 16'sd0;
        end
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s_np <= 1'b0; s_etx <= 1'b0; s_sq <= 40'd0; etrun <= 1'b0; r_c <= 24'd0; gnorm_we <= 1'b0;
            gnorm_in <= 24'd0;
        end else begin
            s_np <= unit == U_NA && v_done;
            if (v_done) s_sq <= v_sq[39:0];
            s_etx <= unit == U_UI && u_done && u_store;
            gnorm_we <= 1'b0;
            if (unit == U_SCAL && s_done && kind == K_CLIP) begin
                r_c <= {s_ce[7:0], s_cm}; gnorm_in <= {s_ge[7:0], s_gm}; gnorm_we <= 1'b1;
            end
            if (cmd_start) r_c <= 24'd0;
            if (et_start) etrun <= 1'b1;
            else if (etrun && f_done) etrun <= 1'b0;
        end
    end
    assign core_done = etrun ? f_done : (seq_done && ccmd != 2'd3);

    always @(*) begin
        job_done = (f_done && !etrun) || m_done || vf == 2'd2 || g_done
                || ((unit == U_SCAL || unit == U_NA) && s_done) || (unit == U_UI && u_done && !u_store)
                || (unit == U_UI && s_done);
        ef_we = 1'b0; ef_sel = 2'd2; ef_val = 128'd0;
        if (f_efwe) begin ef_we = 1'b1; ef_val = f_efval; end
        else if (m_efwe) begin ef_we = 1'b1; ef_val = m_efval; end
        else if (g_efwe) begin ef_we = 1'b1; ef_sel = 2'd0; ef_val = g_efval; end
        else if (u_efwe) begin ef_we = 1'b1; ef_sel = u_efsel; ef_val = u_efval; end
        else if (vf == 2'd1) begin ef_we = vw_d; ef_val = ved; end
        else if (vf == 2'd2) begin ef_we = vw_d2; ef_sel = 2'd3; ef_val = ved2; end
        max_we = v_done && unit == U_VEC;
        ctr_we = v_done && unit == U_VEC; ctr_in = v_ctr;
    end

    // ---------------------------------------------------------------- memory ports
    always @(*) begin
        mem_en = 1'b0; mem_we = 1'b0; mem_be = 8'd0; mem_addr = 18'd0; mem_wdata = 64'd0;
        l_en = 1'b0; l_we = 8'd0; l_addr = 10'd0; l_wdata = 512'd0;
        case (unit)
            U_FLD: begin
                mem_en = f_ben; mem_we = f_bwe; mem_be = f_bbe; mem_addr = f_baddr; mem_wdata = f_bwdata;
                l_en = f_len; l_we = f_lwe; l_addr = f_laddr; l_wdata = f_lwdata;
            end
            U_MV: begin
                mem_en = m_ben; mem_addr = m_baddr;
                l_en = m_len; l_we = m_lwe; l_addr = m_laddr; l_wdata = m_lwdata;
            end
            U_VEC: begin l_en = v_len; l_we = v_lwe; l_addr = v_laddr; l_wdata = v_lwdata; end
            U_SCAL: begin l_en = s_len; l_we = s_lwe; l_addr = s_laddr; l_wdata = s_lwdata; end
            U_NA: if (s_len) begin l_en = 1'b1; l_we = s_lwe; l_addr = s_laddr; l_wdata = s_lwdata; end
                  else begin l_en = v_len; l_we = v_lwe; l_addr = v_laddr; l_wdata = v_lwdata; end
            U_GU: begin
                mem_en = g_ben; mem_addr = g_baddr;
                l_en = g_len; l_we = g_lwe; l_addr = g_laddr; l_wdata = g_lwdata;
            end
            U_UI: begin
                mem_en = u_ben; mem_we = u_bwe; mem_be = u_bbe; mem_addr = u_baddr; mem_wdata = u_bwdata;
                l_en = u_len; l_we = u_lwe; l_addr = u_laddr; l_wdata = u_lwdata;
            end
            default: ;
        endcase
    end
endmodule
/* verilator lint_on UNUSEDSIGNAL */
