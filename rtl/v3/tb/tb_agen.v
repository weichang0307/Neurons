// Testbench of the address generators: replays build/agen/agen_cmd.hex and compares every access taken with
// the expected stream (agen_exp.hex) from the golden-checked reference model. The consumer takes accesses on a
// pseudo-random 3-in-4 pattern; GRADUNIT header reads are answered from agen_tin.hex with L_LAT = 2.
`timescale 1ns/1ps
module tb_agen;
    reg clk = 0, rst_n = 0;
    always #2.5 clk = ~clk;

    reg [255:0] cmds [0:4095];
    reg [63:0]  exps [0:524287];
    reg [83:0]  tin  [0:2047];
    reg [31:0]  meta [0:2];

    localparam [17:0] TINB = 18'd254000;
    wire [125:0] bases = {18'd600, 18'd300, 18'd10, 18'd174000, 18'd93000, TINB, 18'd5};

    reg [255:0] c;
    wire [2:0]  c_gen = c[2:0];
    wire [4:0]  c_a = c[7:3];
    wire [5:0]  c_b = c[13:8];
    wire        c_st = c[14];
    wire [4:0]  c_var = c[19:15];
    wire [7:0]  c_en = c[27:20];
    wire [9:0]  c_slot = c[37:28];
    wire        c_m2 = c[38];
    wire [9:0]  c_u = c[48:39];
    wire [4:0]  c_ti = c[53:49], c_R = c[58:54], c_C = c[63:59];
    wire [29:0] c_slots = c[93:64];
    wire [19:0] c_n = c[113:94];
    wire [23:0] c_e0 = c[137:114];

    reg go;
    reg [2:0] sel_g;
    reg adv;
    reg [63:0] rdata;
    reg [17:0] a1;

    // generators
    wire t_v, t_done, t_busy; wire [2:0] t_kind; wire [1:0] t_sub, t_sel; wire [17:0] t_addr;
    wm3_ag_tile ut (.clk(clk), .rst_n(rst_n), .start(go && sel_g == 3'd0), .tensor(c_a), .mode2(c_m2),
        .base_w(18'd0), .adv(adv && sel_g == 3'd0), .v(t_v), .kind(t_kind), .sub(t_sub), .sel(t_sel),
        .addr(t_addr), .done(t_done), .busy(t_busy));
    wire f_v, f_done, f_busy, f_we; wire [2:0] f_kind, f_lane; wire [1:0] f_sel; wire [7:0] f_be;
    wire [17:0] f_addr; wire [9:0] f_laddr;
    wm3_ag_field uf (.clk(clk), .rst_n(rst_n), .start(go && sel_g == 3'd1), .cmd(c_a[1:0]), .fid(c_b),
        .store(c_st), .var(c_var), .en(c_en), .slot(c_slot), .bases(bases), .adv(adv && sel_g == 3'd1),
        .v(f_v), .kind(f_kind), .sel(f_sel), .we(f_we), .be(f_be), .addr(f_addr), .laddr(f_laddr),
        .lane(f_lane), .desc(), .done(f_done), .busy(f_busy));
    wire g_v, g_done, g_busy; wire [2:0] g_kind, g_lane; wire [1:0] g_sub, g_sel; wire [17:0] g_addr;
    wm3_ag_grad ug (.clk(clk), .rst_n(rst_n), .start(go && sel_g == 3'd2), .tensor(c_ti), .R(c_R), .C(c_C),
        .base_sact(18'd93000), .base_sdlt(18'd174000), .base_tin(TINB), .adv(adv && sel_g == 3'd2),
        .rdata(rdata), .v(g_v), .kind(g_kind), .sub(g_sub), .sel(g_sel), .addr(g_addr), .lane(g_lane), .rlast(),
        .done(g_done), .busy(g_busy));
    wire n_v, n_done, n_busy, n_we; wire [2:0] n_kind, n_lane; wire [1:0] n_sub, n_sel; wire [7:0] n_be;
    wire [17:0] n_addr; wire [9:0] n_laddr;
    wm3_ag_unit un (.clk(clk), .rst_n(rst_n), .start(go && sel_g == 3'd3), .unit(c_u), .tensor(c_ti),
        .store(c_st), .slots(c_slots), .base_w(18'd0), .base_opt(18'd46000), .adv(adv && sel_g == 3'd3),
        .v(n_v), .kind(n_kind), .sub(n_sub), .sel(n_sel), .we(n_we), .be(n_be), .addr(n_addr),
        .laddr(n_laddr), .lane(n_lane), .done(n_done), .busy(n_busy));
    wire k_v, k_done; wire [9:0] k_u; wire [4:0] k_ti, k_R, k_C;
    wm3_ag_ucnt uk (.clk(clk), .rst_n(rst_n), .start(go && sel_g == 3'd4), .adv(adv && sel_g == 3'd4),
        .v(k_v), .u(k_u), .ti(k_ti), .R(k_R), .C(k_C), .done(k_done));

    // the selected generator's access, packed like the expected stream (without the last bit)
    reg vv, busy; reg [46:0] ent; reg [17:0] raddr;
    always @(*) begin
        vv = 0; busy = 0; ent = 0; raddr = 0;
        case (sel_g)
            3'd0: begin vv = t_v; busy = t_busy;
                  ent = {3'd0, 10'd0, t_addr, 8'd0, 1'b0, t_sel, t_sub, t_kind}; end
            3'd1: begin vv = f_v; busy = f_busy;
                  ent = {f_lane, f_laddr, f_addr, f_be, f_we, f_sel, 2'd0, f_kind}; end
            3'd2: begin vv = g_v; busy = g_busy; raddr = g_addr;
                  ent = {g_lane, 10'd0, g_addr, 8'd0, 1'b0, g_sel, g_sub, g_kind}; end
            3'd3: begin vv = n_v; busy = n_busy;
                  ent = {n_lane, n_laddr, n_addr, n_be, n_we, n_sel, n_sub, n_kind}; end
            default: begin vv = k_v; busy = k_v;
                  ent = {3'd0, k_C, k_ti, 8'd0, k_u, 3'd0, k_R, 1'b0, 2'd0, 2'd0, 3'd0}; end  // (be R, addr u, laddr {C, ti})
        endcase
    end

    // port-B read model for the TRAIN_IN headers (L_LAT = 2)
    always @(posedge clk) begin
        if (vv && adv) a1 <= raddr;
        rdata <= (a1 >= TINB && a1 < TINB + 18'd1400) ? tin[a1 - TINB][63:0] : 64'd0;
    end

    reg [15:0] lfsr = 16'hACE1;
    always @(posedge clk) lfsr <= {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
    reg full;
    initial full = $test$plusargs("full");
    always @(*) adv = full || lfsr[1:0] != 2'd0;

    integer i, n, k, ncmd, errs, tot, cyc, to;
    integer gc [0:4]; integer ga [0:4];
    reg [63:0] e;
    initial begin
        $readmemh("build/agen/agen_meta.hex", meta);
        $readmemh("build/agen/agen_cmd.hex", cmds);
        $readmemh("build/agen/agen_exp.hex", exps);
        $readmemh("build/agen/agen_tin.hex", tin);
        for (i = 0; i < 5; i = i + 1) begin gc[i] = 0; ga[i] = 0; end
        ncmd = meta[0]; errs = 0; tot = 0; cyc = 0; go = 0; sel_g = 0; c = 0;
        repeat (3) @(posedge clk);
        rst_n = 1;
        for (i = 0; i < ncmd; i = i + 1) begin
            @(negedge clk);
            c = cmds[i]; sel_g = c[2:0]; go = 1;
            @(negedge clk);
            go = 0; n = 0; k = c_e0; to = 0;
            while ((n < c_n || busy) && to < 200000) begin
                if (vv && adv) begin
                    e = exps[k];
                    if (n >= c_n || ent !== e[46:0]) begin
                        if (errs < 10)
                            $display("FAIL cmd %0d gen %0d access %0d: got %h want %h", i, c_gen, n, ent, e[46:0]);
                        errs = errs + 1;
                    end
                    n = n + 1; k = k + 1;
                end
                @(negedge clk); to = to + 1; cyc = cyc + 1;
            end
            if (n != c_n) begin
                if (errs < 10) $display("FAIL cmd %0d gen %0d: %0d accesses, want %0d", i, c_gen, n, c_n);
                errs = errs + 1;
            end
            tot = tot + n; gc[c_gen] = gc[c_gen] + to + 1; ga[c_gen] = ga[c_gen] + n;
        end
        for (i = 0; i < 5; i = i + 1)
            $display("gen %0d: %0d accesses in %0d cycles (%s)", i, ga[i], gc[i], full ? "no stalls" : "3/4 taken");
        if (errs == 0) $display("PASS agen: %0d commands, %0d accesses, %0d cycles", ncmd, tot, cyc);
        else $display("FAIL agen: %0d errors", errs);
        $finish;
    end
endmodule
