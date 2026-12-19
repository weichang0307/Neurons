// End-to-end testbench of the core: SRAM and lane-memory models (read latency 2), the host's register writes
// over AXI4-Lite, one command, then the whole SRAM image compared with the golden model's (build/core/).
// Debug aid: after every job the lane-memory values the golden job wrote are summed into a checksum and
// compared, which names the first job that differs. Select the command with +cmd=infer|refresh|train_a|train_b.
`timescale 1ns/1ps
module tb_core;
    reg clk = 0, rst_n = 0;
    always #2.5 clk = ~clk;
    localparam integer IMG = 256000;

    reg  [11:0] awaddr = 0, araddr = 0;
    reg  [31:0] wdata = 0;
    reg         awvalid = 0, wvalid = 0, arvalid = 0;
    wire        awready, wready, bvalid, arready, rvalid, irq;
    wire [1:0]  bresp, rresp;
    wire [31:0] rdata;
    wire        mem_en, mem_we, l_en;
    wire [7:0]  mem_be, l_we;
    wire [17:0] mem_addr;
    wire [63:0] mem_wdata;
    reg  [63:0] mem_rdata;
    wire [9:0]  l_addr;
    wire [511:0] l_wdata;
    reg  [511:0] l_rdata;
    wm3_core dut (.clk(clk), .rst_n(rst_n), .s_awaddr(awaddr), .s_awvalid(awvalid), .s_awready(awready),
        .s_wdata(wdata), .s_wstrb(4'hF), .s_wvalid(wvalid), .s_wready(wready), .s_bresp(bresp), .s_bvalid(bvalid),
        .s_bready(1'b1), .s_araddr(araddr), .s_arvalid(arvalid), .s_arready(arready), .s_rdata(rdata),
        .s_rresp(rresp), .s_rvalid(rvalid), .s_rready(1'b1), .irq(irq), .mem_en(mem_en), .mem_we(mem_we),
        .mem_be(mem_be), .mem_addr(mem_addr), .mem_wdata(mem_wdata), .mem_rdata(mem_rdata), .l_en(l_en),
        .l_we(l_we), .l_addr(l_addr), .l_wdata(l_wdata), .l_rdata(l_rdata));

    // ---------------------------------------------------------------- memories
    reg [63:0] sram [0:IMG - 1];
    reg [63:0] want [0:IMG - 1];
    reg [63:0] lm [0:8191];                      // bank b, word w at 1024 b + w
    reg [17:0] ma1;
    reg [9:0]  la1;
    reg [63:0] m1;
    integer b, i;
    always @(posedge clk) begin
        if (mem_en && mem_we) begin
            for (i = 0; i < 8; i = i + 1)
                if (mem_be[i]) sram[mem_addr][8 * i +: 8] <= mem_wdata[8 * i +: 8];
        end
        ma1 <= mem_addr;
        m1 <= (mem_en && !mem_we) ? sram[mem_addr] : 64'hBAD0BAD0BAD0BAD0;
        mem_rdata <= m1;
        if (l_en) for (b = 0; b < 8; b = b + 1) if (l_we[b]) lm[1024 * b + l_addr] <= l_wdata[64 * b +: 64];
        la1 <= l_addr;
        for (b = 0; b < 8; b = b + 1) l_rdata[64 * b +: 64] <= lm[1024 * b + la1];
    end

    task axw(input [11:0] a, input [31:0] d);
        begin
            @(negedge clk); awaddr = a; wdata = d; awvalid = 1; wvalid = 1;
            @(posedge clk); while (!(awready && wready)) @(posedge clk);
            @(negedge clk); awvalid = 0; wvalid = 0;
            while (!bvalid) @(negedge clk);
        end
    endtask

    // ---------------------------------------------------------------- per-job checksum
    reg [191:0] jobs [0:32767];
    reg [43:0]  cfg [0:31];
    function [63:0] csum;
        input [30:0] reg_;
        integer l, k;
        reg [63:0] s, v;
        reg [11:0] a;
        reg [9:0] n;
        begin
            s = 0; a = reg_[12:1]; n = reg_[22:13];
            for (k = 0; k < n; k = k + 1)
                for (l = 0; l < 8; l = l + 1) if (reg_[23 + l]) begin
                    if (!reg_[0]) v = {48'd0, lm[1024 * l + ((a + k) >> 2)][16 * ((a + k) & 3) +: 16]};
                    else v = {8'd0, lm[1024 * l + 512 + a + k][55:0]};
                    s = s + v * (8 * k + l + 1);
                end
            csum = s;
        end
    endfunction

    reg [8*16-1:0] name;
    integer njobs, nj, ncfg, errs, mism, cyc, r, w;
    reg [63:0] cs;
    reg [191:0] jw;
    integer ucyc [0:8]; integer mvi, mvx, mvt, mvd, mvb, gui, gur;
    initial begin
        if (!$value$plusargs("cmd=%s", name)) name = "infer";
        for (w = 0; w < 8192; w = w + 1) lm[w] = (w % 1024) < 512 ? 64'h5A5A5A5A5A5A5A5A : 64'h00_5A5A_0000005A5A;
        for (w = 0; w < IMG; w = w + 1) begin sram[w] = 0; want[w] = 0; end
        for (w = 0; w < 32768; w = w + 1) jobs[w] = 192'h0;
        for (w = 0; w < 32; w = w + 1) cfg[w] = 44'h0;
        case (name)
            "infer": begin $readmemh("build/core/infer_img0.hex", sram); $readmemh("build/core/infer_img1.hex", want);
                     $readmemh("build/core/infer_jobs.hex", jobs); $readmemh("build/core/infer_cfg.hex", cfg); end
            "refresh": begin $readmemh("build/core/refresh_img0.hex", sram); $readmemh("build/core/refresh_img1.hex", want);
                     $readmemh("build/core/refresh_jobs.hex", jobs); $readmemh("build/core/refresh_cfg.hex", cfg); end
            "train_a": begin $readmemh("build/core/train_a_img0.hex", sram); $readmemh("build/core/train_a_img1.hex", want);
                     $readmemh("build/core/train_a_jobs.hex", jobs); $readmemh("build/core/train_a_cfg.hex", cfg); end
            default: begin $readmemh("build/core/train_b_img0.hex", sram); $readmemh("build/core/train_b_img1.hex", want);
                     $readmemh("build/core/train_b_jobs.hex", jobs); $readmemh("build/core/train_b_cfg.hex", cfg); end
        endcase
        njobs = 0; while (njobs < 32768 && jobs[njobs] != 192'h0) njobs = njobs + 1;
        ncfg = 0; while (ncfg < 32 && cfg[ncfg] != 44'h0) ncfg = ncfg + 1;
        repeat (3) @(posedge clk);
        rst_n = 1;
        for (w = 0; w < ncfg; w = w + 1) axw(cfg[w][43:32], cfg[w][31:0]);   // the last one is CMD
        errs = 0; nj = 0; cyc = 0; mvi = 0; gui = 0; gur = 0; mvx = 0; mvt = 0; mvd = 0; mvb = 0;
        for (w = 0; w < 9; w = w + 1) ucyc[w] = 0;
        while ((dut.core_busy_o || nj == 0) && cyc < 50000000) begin
            @(negedge clk); cyc = cyc + 1;
            ucyc[dut.u_seq.st == 2'd3 ? {1'b0, dut.unit} : 4'd8] = ucyc[dut.u_seq.st == 2'd3 ? {1'b0, dut.unit} : 4'd8] + 1;
            if (dut.unit == 3'd2 && dut.u_seq.st == 2'd3) begin
                if (dut.u_mv.cs == 4'd6) mvi = mvi + 1;
                else if (dut.u_mv.cs == 4'd4) mvx = mvx + 1;
                else if (dut.u_mv.cs == 4'd5) mvt = mvt + 1;
                else if (dut.u_mv.cs == 4'd8 || dut.u_mv.cs == 4'd7) mvd = mvd + 1;
                else mvb = mvb + 1;
            end
            if (dut.unit == 3'd5 && dut.u_seq.st == 2'd3) begin if (dut.g_mv) gui = gui + 1; else if (dut.u_gu.cs == 4'd1) gur = gur + 1; end
            if (dut.job_done) begin
                // checksum one cycle later (the last write lands at this edge)
                @(negedge clk); cyc = cyc + 1;
                jw = jobs[nj];
                if (nj < njobs) begin
                    cs = 0;
                    for (r = 0; r < jw[10:9]; r = r + 1) cs = cs + csum(jw[11 + 31 * r +: 31]);
                    if (cs !== jw[167:104]) begin
                        if (errs < 5) $display("FAIL job %0d (pc %0d): lane-memory checksum %h, want %h", nj, jw[8:0], cs, jw[167:104]);
                        if (errs == 0) $writememh("build/core/lm_dump.hex", lm);
                        errs = errs + 1;
                    end
                end
                nj = nj + 1;
            end
        end
        repeat (10) @(negedge clk);
        mism = 0;
        for (w = 0; w < IMG; w = w + 1)
            if (sram[w] !== want[w]) begin
                if (mism < 5) $display("FAIL SRAM word %0d: %h, want %h", w, sram[w], want[w]);
                mism = mism + 1;
            end
        $display("cycles: fld %0d, matvec %0d (issue %0d, input %0d, tile wait %0d, drain %0d, bias/other %0d), vec %0d, scalar %0d, gradunit %0d, normacc %0d, unitio %0d, other %0d, sequencer and E_T store %0d",
                 ucyc[1], ucyc[2], mvi, mvx, mvt, mvd, mvb, ucyc[3], ucyc[4], ucyc[5], ucyc[6], ucyc[7], ucyc[0], ucyc[8]);
        if (gui != 0) $display("gradunit: %0d issues, %0d cycles waiting for a record", gui, gur);
        if (nj != njobs) $display("FAIL %0d jobs ran, want %0d", nj, njobs);
        if (errs == 0 && mism == 0 && nj == njobs)
            $display("PASS core %0s: %0d jobs, SRAM image matches, %0d cycles", name, nj, dut.u_regs.cycles);
        else $display("FAIL core %0s: %0d job checksums, %0d SRAM words differ (%0d cycles)", name, errs, mism, cyc);
        $finish;
    end
endmodule
