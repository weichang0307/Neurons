// ============================================================================================================
// wm3_regs: the AXI4-Lite control registers (spec 8): 32-bit data, 12-bit address, one transaction at a time.
//   CMD write: starts a command (codes 1..4); while busy it is ignored and ERR = E_BUSY (2); an unknown code
//   sets ERR = E_OPC (1). STATUS: bit 0 busy, bit 1 done (write 1 to clear). ERR: write 1s to clear.
//   irq = IRQ_EN[0] and STATUS.done. CYCLES counts the cycles of the last command. TRAIN_STEP counts completed
//   TRAIN_Bs. GNORM is written by the core at the end of TRAIN_B; RNG_CTR by the host or the core.
// ============================================================================================================
`timescale 1ns/1ps
module wm3_regs (
    input  wire          clk,
    input  wire          rst_n,
    // AXI4-Lite slave
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [11:0]   s_awaddr,         // word addresses: bits [1:0] ignored
    input  wire          s_awvalid,
    output wire          s_awready,
    input  wire [31:0]   s_wdata,
    input  wire [3:0]    s_wstrb,
    input  wire          s_wvalid,
    output wire          s_wready,
    output wire [1:0]    s_bresp,
    output reg           s_bvalid,
    input  wire          s_bready,
    input  wire [11:0]   s_araddr,
    /* verilator lint_on UNUSEDSIGNAL */
    input  wire          s_arvalid,
    output wire          s_arready,
    output reg  [31:0]   s_rdata,
    output wire [1:0]    s_rresp,
    output reg           s_rvalid,
    input  wire          s_rready,
    output wire          irq,
    // core side
    output reg           cmd_start,
    output reg  [2:0]    cmd_code,
    input  wire          core_busy,
    input  wire          core_done,
    input  wire          gnorm_we,
    input  wire [23:0]   gnorm_in,
    input  wire          ctr_we,
    input  wire [31:0]   ctr_in,
    output wire [161:0]  bases,        // 9 x 18: W, OPT, SACT, SDLT, TIN, IIO, RIN, RX0, ROUT
    output wire [23:0]   r_alpha,
    output wire [23:0]   r_lrwd,
    output wire [23:0]   r_clip,
    output wire [23:0]   r_kobs,
    output wire [23:0]   r_krew,
    output wire [31:0]   rng_ctr
);
    reg        st_done, irq_en;
    reg [1:0]  err;
    reg [17:0] base [0:8];
    reg [31:0] train_step, cycles, ctr;
    reg [23:0] alpha, lrwd, clip, kobs, krew, gnorm;
    reg        last_b;                          // the running command is TRAIN_B

    genvar gi;
    generate for (gi = 0; gi < 9; gi = gi + 1) begin : g_b
        assign bases[18 * gi +: 18] = base[gi];
    end endgenerate
    assign {r_alpha, r_lrwd, r_clip, r_kobs, r_krew, rng_ctr} = {alpha, lrwd, clip, kobs, krew, ctr};
    assign irq = irq_en & st_done;
    assign s_bresp = 2'b00;
    assign s_rresp = 2'b00;

    wire busy = core_busy | cmd_start;
    wire wr = s_awvalid && s_wvalid && !s_bvalid;
    assign s_awready = wr;
    assign s_wready = wr;
    assign s_arready = !s_rvalid;
    wire [31:0] bm = {{8{s_wstrb[3]}}, {8{s_wstrb[2]}}, {8{s_wstrb[1]}}, {8{s_wstrb[0]}}};
    wire [9:0] wa = s_awaddr[11:2];
    // the addressed register's current value, and its new value after the byte-masked write
    reg  [31:0] wcur;
    always @(*) begin
        case (wa)
            10'h014: wcur = train_step;
            10'h015: wcur = {8'd0, alpha};
            10'h016: wcur = {8'd0, lrwd};
            10'h017: wcur = {8'd0, clip};
            10'h018: wcur = {8'd0, kobs};
            10'h019: wcur = {8'd0, krew};
            10'h01E: wcur = ctr;
            default: wcur = (wa >= 10'h008 && wa <= 10'h010) ? {14'd0, base[wa[3:0] - 4'd8]} : 32'd0;
        endcase
    end
    wire [31:0] wnew = (wcur & ~bm) | (s_wdata & bm);
    wire [9:0] ra = s_araddr[11:2];

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s_bvalid <= 1'b0; s_rvalid <= 1'b0; s_rdata <= 32'd0; cmd_start <= 1'b0; cmd_code <= 3'd0;
            st_done <= 1'b0; irq_en <= 1'b0; err <= 2'd0; train_step <= 32'd0; cycles <= 32'd0; ctr <= 32'd0;
            alpha <= 24'd0; lrwd <= 24'd0; clip <= 24'd0; kobs <= 24'd0; krew <= 24'd0; gnorm <= 24'd0;
            last_b <= 1'b0;
            for (i = 0; i < 9; i = i + 1) base[i] <= 18'd0;
        end else begin
            cmd_start <= 1'b0;
            if (core_busy) cycles <= cycles + 32'd1;
            if (core_done) begin
                st_done <= 1'b1;
                if (last_b) train_step <= train_step + 32'd1;
            end
            if (gnorm_we) gnorm <= gnorm_in;
            if (ctr_we) ctr <= ctr_in;
            if (s_bvalid && s_bready) s_bvalid <= 1'b0;
            if (wr) begin
                s_bvalid <= 1'b1;
                case (wa)
                    10'h002: begin                                         // CMD
                        if (busy) err <= 2'd2;
                        else if (s_wdata[7:0] < 8'd1 || s_wdata[7:0] > 8'd4) err <= 2'd1;
                        else begin
                            cmd_start <= 1'b1; cmd_code <= s_wdata[2:0]; cycles <= 32'd0;
                            last_b <= s_wdata[2:0] == 3'd3;
                        end
                    end
                    10'h003: if (s_wstrb[0] && s_wdata[1]) st_done <= 1'b0;   // STATUS: done W1C
                    10'h004: if (s_wstrb[0]) err <= err & ~s_wdata[1:0];      // ERR W1C
                    10'h005: if (s_wstrb[0]) irq_en <= s_wdata[0];
                    10'h014: train_step <= wnew;
                    10'h015: alpha <= wnew[23:0];
                    10'h016: lrwd <= wnew[23:0];
                    10'h017: clip <= wnew[23:0];
                    10'h018: kobs <= wnew[23:0];
                    10'h019: krew <= wnew[23:0];
                    10'h01E: ctr <= wnew;
                    default: if (wa >= 10'h008 && wa <= 10'h010) base[wa[3:0] - 4'd8] <= wnew[17:0];
                endcase
            end
            if (s_rvalid && s_rready) s_rvalid <= 1'b0;
            if (s_arvalid && !s_rvalid) begin
                s_rvalid <= 1'b1;
                case (ra)
                    10'h000: s_rdata <= 32'h574D0003;
                    10'h001: s_rdata <= 32'h00008210;                         // 8 lanes, MEM_LAT 2, 16 MACs
                    10'h003: s_rdata <= {30'd0, st_done, busy};
                    10'h004: s_rdata <= {30'd0, err};
                    10'h005: s_rdata <= {31'd0, irq_en};
                    10'h014: s_rdata <= train_step;
                    10'h015: s_rdata <= {8'd0, alpha};
                    10'h016: s_rdata <= {8'd0, lrwd};
                    10'h017: s_rdata <= {8'd0, clip};
                    10'h018: s_rdata <= {8'd0, kobs};
                    10'h019: s_rdata <= {8'd0, krew};
                    10'h01A: s_rdata <= {8'd0, gnorm};
                    10'h01E: s_rdata <= ctr;
                    10'h01F: s_rdata <= cycles;
                    default: s_rdata <= (ra >= 10'h008 && ra <= 10'h010) ? {14'd0, base[ra[3:0] - 4'd8]} : 32'd0;
                endcase
            end
        end
    end
endmodule
