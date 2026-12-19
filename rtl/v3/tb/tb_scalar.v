// tb_scalar: replays the command stream of scripts/gen_scalar_vectors.py through wm3_scalar on a behavioral lane
// memory (port L, 8 banks x 1024 x 64 bit, read latency 2) and checks every CLIP result (GNORM, c) and the
// E_g / E_T registers.
`timescale 1ns/1ps
`ifndef SCAL
  `define SCAL "build/scalar"
`endif
module tb_scalar;
    localparam integer MAXC = 131072;
    reg clk = 1'b0, rst_n = 1'b0;
    always #2.5 clk = ~clk;

    reg [511:0] cmds [0:MAXC-1];
    reg [31:0]  meta [0:0];

    reg  [511:0] lmem [0:1023];
    wire         l_en;
    wire [7:0]   l_we;
    wire [9:0]   l_addr;
    wire [511:0] l_wdata;
    reg  [511:0] r1, r2, tmp;
    integer      li;
    always @(posedge clk) begin
        if (l_en && l_we != 8'd0) begin
            tmp = lmem[l_addr];
            for (li = 0; li < 8; li = li + 1)
                if (l_we[li]) tmp[64*li +: 64] = l_wdata[64*li +: 64];
            lmem[l_addr] <= tmp;
        end else if (l_en)
            r1 <= lmem[l_addr];
        r2 <= r1;
    end

    reg  [511:0] c;
    reg          start;
    reg  [4:0]   rd_t;
    wire         busy, done;
    wire signed [15:0] gnorm_m, gnorm_e, c_m, c_e, eg_rd, et_rd;

    wm3_scalar dut (
        .clk(clk), .rst_n(rst_n), .start(start), .cmd(c[2:0]), .tensor(c[7:3]), .ea_in(c[306:179]),
        .eb_in(c[434:307]), .b_v(c[82]), .lane_en(c[81:74]), .e_in(c[73:58]), .unit(c[17:8]), .s_in(c[57:18]),
        .clip_m(c[98:83]), .clip_e(c[114:99]), .busy(busy), .done(done), .gnorm_m(gnorm_m), .gnorm_e(gnorm_e),
        .c_m(c_m), .c_e(c_e), .rd_tensor(rd_t), .eg_rd(eg_rd), .et_rd(et_rd),
        .l_en(l_en), .l_we(l_we), .l_addr(l_addr), .l_wdata(l_wdata), .l_rdata(r2));

    integer n, i, nerr, nclip, nchk, cyc, clip_cyc;
    initial begin
        $readmemh({`SCAL, "/scalar_meta.hex"}, meta);
        $readmemh({`SCAL, "/scalar_cmd.hex"}, cmds);
        n = meta[0]; nerr = 0; nclip = 0; nchk = 0; clip_cyc = 0;
        start = 1'b0; c = 512'd0; rd_t = 5'd0;
        for (i = 0; i < 1024; i = i + 1) lmem[i] = {8{64'h5a5a5a5a5a5a5a5a}};
        repeat (3) @(posedge clk);
        #1 rst_n = 1'b1;
        for (i = 0; i < n; i = i + 1) begin
            @(negedge clk);
            c = cmds[i];
            if (c[2:0] == 3'd5 || c[2:0] == 3'd6) begin     // check a register
                rd_t = c[7:3];
                #1;
                nchk = nchk + 1;
                if ((c[2:0] == 3'd5 ? eg_rd : et_rd) !== $signed(c[73:58])) begin
                    nerr = nerr + 1;
                    $display("  %s[%0d] got %0d want %0d", c[2:0] == 3'd5 ? "E_g" : "E_T", c[7:3],
                             c[2:0] == 3'd5 ? eg_rd : et_rd, $signed(c[73:58]));
                end
            end else begin
                start = 1'b1;
                @(negedge clk);
                start = 1'b0;
                cyc = 1;
                while (!done) begin @(negedge clk); cyc = cyc + 1; end
                if (c[2:0] == 3'd4) begin
                    nclip = nclip + 1; clip_cyc = clip_cyc + cyc;
                    if (gnorm_m !== $signed(c[130:115]) || gnorm_e !== $signed(c[146:131]) ||
                        c_m !== $signed(c[162:147]) || c_e !== $signed(c[178:163])) begin
                        nerr = nerr + 1;
                        $display("  CLIP %0d (%0d units): GNORM %0d,%0d c %0d,%0d  want %0d,%0d  %0d,%0d", nclip,
                                 c[17:8], gnorm_m, gnorm_e, c_m, c_e, $signed(c[130:115]), $signed(c[146:131]),
                                 $signed(c[162:147]), $signed(c[178:163]));
                    end
                    if (nclip == 1) $display("  CLIP of TRAIN_B (%0d units): %0d cycles", c[17:8], cyc);
                end
            end
        end
        if (nerr == 0)
            $display("PASS scalar %0d commands, %0d clips (%0d cycles), %0d register checks", n, nclip, clip_cyc, nchk);
        else
            $display("FAIL scalar %0d errors", nerr);
        $finish;
    end
endmodule
