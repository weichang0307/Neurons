// tb_vec: runs every pass captured by scripts/gen_vec_vectors.py through wm3_vec on a behavioral lane memory
// (port L, 8 banks x 1024 x 64 bit, registered read latency 2) and checks:
//   - every destination word after the pass (all 8 lanes, all 64 bits),
//   - no write outside the destination words,
//   - the exponents for the exponent file (enabled lanes), the MAX registers, T_n and RNG_CTR.
`timescale 1ns/1ps
`ifndef VEC
  `define VEC "build/vec"
`endif
module tb_vec;
    localparam integer MAXP = 4096, MAXWI = 262144, MAXWO = 131072;

    reg clk = 1'b0, rst_n = 1'b0;
    always #2.5 clk = ~clk;

    reg [1023:0] hdr  [0:MAXP-1];
    reg [1023:0] hdr2 [0:MAXP-1];
    reg [527:0]  win  [0:MAXWI-1];
    reg [527:0]  wout [0:MAXWO-1];
    reg [31:0]   meta [0:2];

    // ---------------------------------------------------------------- lane memory (port L)
    reg  [511:0] lmem [0:1023];
    reg          allowed [0:1023];
    wire         l_en;
    wire [7:0]   l_we;
    wire [9:0]   l_addr;
    wire [511:0] l_wdata;
    reg  [511:0] r1, r2;
    reg  [511:0] tmp;
    integer      nbad_wr;
    integer      li;
    always @(posedge clk) begin
        if (l_en && l_we != 8'd0) begin
            tmp = lmem[l_addr];
            for (li = 0; li < 8; li = li + 1)
                if (l_we[li]) tmp[64*li +: 64] = l_wdata[64*li +: 64];
            lmem[l_addr] <= tmp;
            if (!allowed[l_addr]) begin
                nbad_wr = nbad_wr + 1;
                if (nbad_wr < 5) $display("BAD WRITE word %0d", l_addr);
            end
        end else if (l_en)
            r1 <= lmem[l_addr];
        r2 <= r1;
    end

    // ---------------------------------------------------------------- DUT
    reg          start;
    reg [1023:0] h, h2;
    wire         busy, done;
    wire [8*24-1:0] top_out, emin_out;
    wire signed [15:0] tn_out;
    wire [31:0]  ctr_out;
    wire [8*16-1:0] ed_val, ed2_val;
    wire [47:0]  sq_out;

    wm3_vec dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .op(h[4:0]), .len(h[16:8]), .a_addr(h[28:17]), .b_addr(h[40:29]), .d_addr(h[52:41]), .d2_addr(h[64:53]),
        .a_pe(h[68:65] == 4'd15), .b_pe(h[72:69] == 4'd15), .d_pe(h[76:73] == 4'd15), .d2_pe(h[80:77] == 4'd15),
        .d2_v(h[1001]), .bsc(h[1000]), .bits(h[86:81]), .sto(h[87]), .acc(h[88]), .k(h[104:89]), .ke(h[112:105]),
        .reg_m(h[128:113]), .reg_e(h[144:129]), .lane_en(h[152:145]), .tu(h[168:153]), .tn_in(h[184:169]),
        .ctr_in(h[216:185]), .top_in(h[408:217]), .emin_in(h[600:409]), .ea_in(h[728:601]), .eb_in(h[856:729]),
        .busy(busy), .done(done), .top_out(top_out), .emin_out(emin_out), .tn_out(tn_out), .ctr_out(ctr_out),
        .ed_val(ed_val), .ed2_val(ed2_val), .sq_out(sq_out),
        .l_en(l_en), .l_we(l_we), .l_addr(l_addr), .l_wdata(l_wdata), .l_rdata(r2));

    // ---------------------------------------------------------------- run
    integer np, p, i, wi0, nwi, wo0, nwo, nerr, nfail, cyc, tot_cyc, tot_val, l, bad, opn;
    integer cyc_op [0:31];
    integer prt_op [0:31];
    integer prt;
    always @(posedge clk) if (l_en) prt = prt + 1;
    integer val_op [0:31];
    reg [527:0] e;
    initial begin
        $readmemh({`VEC, "/vec_meta.hex"}, meta);
        $readmemh({`VEC, "/vec_hdr.hex"}, hdr);
        $readmemh({`VEC, "/vec_hdr2.hex"}, hdr2);
        $readmemh({`VEC, "/vec_win.hex"}, win);
        $readmemh({`VEC, "/vec_wout.hex"}, wout);
        np = meta[0]; nerr = 0; nfail = 0; tot_cyc = 0; tot_val = 0; nbad_wr = 0;
        for (i = 0; i < 32; i = i + 1) begin cyc_op[i] = 0; val_op[i] = 0; prt_op[i] = 0; end
        prt = 0;
        start = 1'b0; h = 1024'd0;
        for (i = 0; i < 1024; i = i + 1) begin lmem[i] = {8{64'h5a5a5a5a5a5a5a5a}}; allowed[i] = 1'b0; end
        repeat (3) @(posedge clk);
        #1 rst_n = 1'b1;
        for (p = 0; p < np; p = p + 1) begin
            @(negedge clk);
            h = hdr[p]; h2 = hdr2[p];
            wi0 = h2[711:688]; nwi = h2[727:712]; wo0 = h2[751:728]; nwo = h2[767:752];
            for (i = 0; i < nwi; i = i + 1) lmem[win[wi0 + i][9:0]] = win[wi0 + i][527:10];
            for (i = 0; i < nwo; i = i + 1) allowed[wout[wo0 + i][9:0]] = 1'b1;
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;
            cyc = 1; i = prt;
            while (!done) begin @(negedge clk); cyc = cyc + 1; end
            opn = h[4:0];
            prt_op[opn] = prt_op[opn] + prt - i;
            tot_cyc = tot_cyc + cyc; tot_val = tot_val + h[16:8];
            cyc_op[opn] = cyc_op[opn] + cyc; val_op[opn] = val_op[opn] + h[16:8];
            bad = 0;
            for (i = 0; i < nwo; i = i + 1) begin
                e = wout[wo0 + i];
                allowed[e[9:0]] = 1'b0;
                if (lmem[e[9:0]] !== e[527:10]) begin
                    bad = bad + 1;
                    if (nfail < 4) for (l = 0; l < 8; l = l + 1)
                        if (lmem[e[9:0]][64*l +: 64] !== e[10 + 64*l +: 64])
                            $display("  pass %0d op %0d word %0d lane %0d: got %h want %h", p, opn, e[9:0], l,
                                     lmem[e[9:0]][64*l +: 64], e[10 + 64*l +: 64]);
                end
            end
            for (l = 0; l < 8; l = l + 1) if (h[145 + l]) begin
                if (opn != 1 && opn != 16 && h[76:73] != 4'd15 && ed_val[16*l +: 16] !== h2[16*l +: 16]) begin
                    bad = bad + 1;
                    if (nfail < 4) $display("  pass %0d op %0d lane %0d ed got %0d want %0d", p, opn, l,
                                            $signed(ed_val[16*l +: 16]), $signed(h2[16*l +: 16]));
                end
                if (h[1001] && h[80:77] != 4'd15 && ed2_val[16*l +: 16] !== h2[128 + 16*l +: 16]) bad = bad + 1;
            end
            if (top_out !== h2[447:256] || emin_out !== h2[639:448]) begin
                bad = bad + 1;
                if (nfail < 4) $display("  pass %0d op %0d top/emin got %h %h want %h %h", p, opn, top_out, emin_out,
                                        h2[447:256], h2[639:448]);
            end
            if (opn == 24 && sq_out !== h2[815:768]) begin
                bad = bad + 1;
                if (nfail < 4) $display("  pass %0d SQSUM got %0d want %0d", p, sq_out, h2[815:768]);
            end
            if (tn_out !== h2[655:640] || ctr_out !== h2[687:656]) begin
                bad = bad + 1;
                if (nfail < 4) $display("  pass %0d op %0d tn/ctr got %0d %h want %0d %h", p, opn, tn_out, ctr_out,
                                        $signed(h2[655:640]), h2[687:656]);
            end
            if (bad != 0) begin
                nfail = nfail + 1;
                if (nfail <= 8) $display("MISMATCH pass %0d op %0d (%0d errors)", p, opn, bad);
            end
            nerr = nerr + bad;
        end
        for (i = 0; i < 32; i = i + 1)
            if (val_op[i] != 0) $display("  op %2d: %7d values per lane, %8d cycles, %0d.%02d cycles per value, port L %0d.%02d", i,
                                         val_op[i], cyc_op[i], cyc_op[i] / val_op[i], (100 * cyc_op[i] / val_op[i]) % 100,
                                         prt_op[i] / val_op[i], (100 * prt_op[i] / val_op[i]) % 100);
        if (nfail == 0 && nbad_wr == 0)
            $display("PASS vec %0d passes, %0d values per lane, %0d cycles", np, tot_val, tot_cyc);
        else
            $display("FAIL vec %0d of %0d passes wrong, %0d stray writes", nfail, np, nbad_wr);
        $finish;
    end
endmodule
