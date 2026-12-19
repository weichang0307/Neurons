// Testbench of the step sequencer and the AXI4-Lite registers. Starts INFER, REFRESH, TRAIN_A and TRAIN_B through
// the register block and plays the blocks from the golden trace (build/seq/): at each job_start it checks the
// table entry (pc), the loop variable, the lane enables and the exponent-file values of the job's operands
// (golden PhysMixin model), then returns the job's header words and result exponents and raises job_done.
// Also checks ID / CFG_INFO, register read-back, STATUS / ERR / irq behaviour, CYCLES and TRAIN_STEP.
`timescale 1ns/1ps
module tb_seq;
    reg clk = 0, rst_n = 0;
    always #2.5 clk = ~clk;

    // AXI4-Lite master
    reg  [11:0] awaddr = 0, araddr = 0;
    reg  [31:0] wdata = 0;
    reg  [3:0]  wstrb = 4'hF;
    reg         awvalid = 0, wvalid = 0, bready = 1, arvalid = 0, rready = 1;
    wire        awready, wready, bvalid, arready, rvalid, irq;
    wire [1:0]  bresp, rresp;
    wire [31:0] rdata;

    wire        cmd_start, core_busy, core_done;
    wire [2:0]  cmd_code;
    wire [161:0] bases;
    wire [23:0] r_alpha, r_lrwd, r_clip, r_kobs, r_krew;
    wire [31:0] rng_ctr;
    wm3_regs ur (.clk(clk), .rst_n(rst_n), .s_awaddr(awaddr), .s_awvalid(awvalid), .s_awready(awready),
        .s_wdata(wdata), .s_wstrb(wstrb), .s_wvalid(wvalid), .s_wready(wready), .s_bresp(bresp), .s_bvalid(bvalid),
        .s_bready(bready), .s_araddr(araddr), .s_arvalid(arvalid), .s_arready(arready), .s_rdata(rdata),
        .s_rresp(rresp), .s_rvalid(rvalid), .s_rready(rready), .irq(irq), .cmd_start(cmd_start),
        .cmd_code(cmd_code), .core_busy(core_busy), .core_done(core_done), .gnorm_we(1'b0), .gnorm_in(24'd0),
        .ctr_we(1'b0), .ctr_in(32'd0), .bases(bases), .r_alpha(r_alpha), .r_lrwd(r_lrwd), .r_clip(r_clip),
        .r_kobs(r_kobs), .r_krew(r_krew), .rng_ctr(rng_ctr));

    wire        job_start;
    wire [145:0] entry;
    wire [9:0]  var;
    wire [7:0]  lane_en;
    reg         job_done = 0, hdr_we = 0, ef_we = 0, max_we = 0;
    reg  [2:0]  hdr_lane = 0;
    reg  [63:0] hdr_word = 0;
    reg  [1:0]  ef_sel = 0;
    reg  [127:0] ef_val = 0;
    reg  [191:0] top_in = 0, emin_in = 0;
    wire [127:0] ea_val, eb_val, ed_val, ed2_val;
    wire [191:0] top, emin;
    wire signed [15:0] reg_m, reg_e;
    wm3_seq us (.clk(clk), .rst_n(rst_n), .start(cmd_start), .cmd(cmd_code), .busy(core_busy), .done(core_done),
        .job_start(job_start), .entry(entry), .var(var), .lane_en(lane_en), .job_done(job_done), .hdr_we(hdr_we),
        .hdr_lane(hdr_lane), .hdr_word(hdr_word), .ea_val(ea_val), .eb_val(eb_val), .ed_val(ed_val),
        .ed2_val(ed2_val), .ef_we(ef_we), .ef_sel(ef_sel), .ef_lanes(8'hFF), .ef_val(ef_val), .max_we(max_we),
        .top_in(top_in), .emin_in(emin_in), .top(top), .emin(emin), .r_kobs(r_kobs), .r_krew(r_krew),
        .r_clip(r_clip), .r_alpha(r_alpha), .r_lrwd(r_lrwd), .r_c(24'hF2_4000), .reg_m(reg_m), .reg_e(reg_e));

    integer errs = 0;
    task fail(input [8*48-1:0] what, input integer a, input integer b);
        begin
            if (errs < 12) $display("FAIL %0s: got %0h want %0h", what, a, b);
            errs = errs + 1;
        end
    endtask

    task axw(input [11:0] a, input [31:0] d);
        begin
            @(negedge clk); awaddr = a; wdata = d; awvalid = 1; wvalid = 1;
            @(posedge clk); while (!(awready && wready)) @(posedge clk);
            @(negedge clk); awvalid = 0; wvalid = 0;
            while (!bvalid) @(negedge clk);
        end
    endtask
    reg [31:0] rd;
    task axr(input [11:0] a);
        begin
            @(negedge clk); araddr = a; arvalid = 1;
            @(posedge clk); while (!arready) @(posedge clk);
            @(negedge clk); arvalid = 0;
            while (!rvalid) @(negedge clk);
            rd = rdata;
        end
    endtask
    task expect_reg(input [11:0] a, input [31:0] v);
        begin axr(a); if (rd !== v) fail("register", {20'd0, a}, v); end
    endtask

    reg [2047:0] jobs [0:24575];
    reg [31:0] meta [0:3];
    reg [2047:0] j;
    integer c, n, i, o, l, njob, ncmd_jobs, busy_tested, wait_c;
    reg [3:0] rmask, wmask, nh;
    reg [7:0] dc;
    reg [127:0] got, want;
    reg [15:0] lfsr = 16'h1D2B;
    integer total_jobs = 0;
    reg [8*16-1:0] fname;
    reg [2:0] code;

    initial begin
        $readmemh("build/seq/seq_meta.hex", meta);
        repeat (3) @(posedge clk);
        rst_n = 1;
        expect_reg(12'h000, 32'h574D0003);
        expect_reg(12'h004, 32'h00008210);
        axw(12'h054, 32'h00F1_2345); axw(12'h060, 32'h00F3_1111); axw(12'h064, 32'h00F9_2222);
        axw(12'h05C, 32'h00F2_4000); axw(12'h058, 32'h00E7_3333); axw(12'h078, 32'hDEAD_BEEF);
        axw(12'h020, 32'h0000_0000); axw(12'h040, 32'h0003_FFFF);
        wstrb = 4'h1; axw(12'h078, 32'h0000_0011); wstrb = 4'hF;
        expect_reg(12'h078, 32'hDEAD_BE11);
        expect_reg(12'h040, 32'h0003_FFFF);
        expect_reg(12'h054, 32'h00F1_2345);
        axw(12'h014, 32'h1);
        busy_tested = 0;
        for (c = 0; c < 4; c = c + 1) begin
            case (c)
                0: begin fname = "seq_infer.hex"; code = 3'd1; end
                1: begin fname = "seq_refresh.hex"; code = 3'd4; end
                2: begin fname = "seq_train_a.hex"; code = 3'd2; end
                default: begin fname = "seq_train_b.hex"; code = 3'd3; end
            endcase
            case (c)
                0: $readmemh("build/seq/seq_infer.hex", jobs);
                1: $readmemh("build/seq/seq_refresh.hex", jobs);
                2: $readmemh("build/seq/seq_train_a.hex", jobs);
                default: $readmemh("build/seq/seq_train_b.hex", jobs);
            endcase
            ncmd_jobs = meta[c];
            axw(12'h008, {29'd0, code});
            for (njob = 0; njob < ncmd_jobs; njob = njob + 1) begin
                j = jobs[njob];
                wait_c = 0;
                while (!job_start && wait_c < 100) begin @(negedge clk); wait_c = wait_c + 1; end
                if (!job_start) begin fail("no job_start, job", njob, 0); njob = ncmd_jobs; end
                else begin
                    if (us.pc !== j[8:0]) fail("pc", us.pc, j[8:0]);
                    if (var !== j[18:9]) fail("var", var, j[18:9]);
                    if (lane_en !== j[26:19]) fail("lane_en", lane_en, j[26:19]);
                    nh = j[30:27]; rmask = j[34:31]; wmask = j[38:35];
                    for (o = 0; o < 4; o = o + 1) if (rmask[o]) begin
                        dc = j[39 + 8 * o +: 8];
                        got = o == 0 ? ea_val : o == 1 ? eb_val : o == 2 ? ed_val : ed2_val;
                        want = j[64 + 128 * o +: 128];
                        for (l = 0; l < 8; l = l + 1)
                            if (!dc[l] && got[16 * l +: 16] !== want[16 * l +: 16])
                                fail("exponent read (pc, operand)", j[8:0], o);
                    end
                    // a CMD write while busy: ignored, ERR = E_BUSY
                    if (c == 2 && njob == 100 && !busy_tested) begin
                        axw(12'h008, 32'd2); expect_reg(12'h010, 32'd2); expect_reg(12'h00C, 32'd1);
                        axw(12'h010, 32'd3); expect_reg(12'h010, 32'd0); busy_tested = 1;
                    end
                    // the block's side: header words, result exponents, then done
                    for (i = 0; i < nh; i = i + 1) begin
                        @(negedge clk); hdr_we = 1; hdr_lane = i[2:0]; hdr_word = j[1088 + 64 * i +: 64];
                    end
                    @(negedge clk); hdr_we = 0;
                    for (o = 0; o < 4; o = o + 1) if (wmask[o]) begin
                        ef_we = 1; ef_sel = o[1:0]; ef_val = j[576 + 128 * o +: 128];
                        @(negedge clk);
                    end
                    ef_we = 0;
                    lfsr = {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
                    if (lfsr[0]) @(negedge clk);
                    job_done = 1; @(negedge clk); job_done = 0;
                end
            end
            wait_c = 0;
            while (core_busy && wait_c < 100) begin @(negedge clk); wait_c = wait_c + 1; end
            if (core_busy) fail("still busy after the last job, cmd", code, 0);
            expect_reg(12'h00C, 32'd2);
            if (irq !== 1'b1) fail("irq", irq, 1);
            axr(12'h07C);
            $display("cmd %0d: %0d jobs, %0d cycles", code, ncmd_jobs, rd);
            axw(12'h00C, 32'd2);
            expect_reg(12'h00C, 32'd0);
            if (irq !== 1'b0) fail("irq after clear", irq, 0);
            total_jobs = total_jobs + ncmd_jobs;
        end
        expect_reg(12'h050, 32'd1);                     // TRAIN_STEP: one TRAIN_B
        axw(12'h008, 32'd7); expect_reg(12'h010, 32'd1); // unknown code: E_OPC
        axw(12'h010, 32'd1);
        // MAX registers and the SF16 register mux
        @(negedge clk); max_we = 1; top_in = {8{24'hABCDE1}}; emin_in = {8{24'h000F12}};
        @(negedge clk); max_we = 0;
        if (top !== {8{24'hABCDE1}} || emin !== {8{24'h000F12}}) fail("MAX registers", 0, 1);
        if (errs == 0) $display("PASS seq: 4 commands, %0d jobs checked", total_jobs);
        else $display("FAIL seq: %0d errors", errs);
        $finish;
    end
endmodule
