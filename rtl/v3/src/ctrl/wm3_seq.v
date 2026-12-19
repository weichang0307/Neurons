// ============================================================================================================
// wm3_seq: the step sequencer (hardware report H9). Walks the constant step table (wm3_step_rom) from the
// command's first entry to its END:
//   LOOP      loads the loop counter (k iterations) and the loop variable (0, or k-1 counting down)
//   ENDLOOP   next iteration (jump back to the entry after the LOOP) or fall through
//   any job   latches the lane enables, pulses job_start, waits for job_done, goes to the next entry
// It also keeps the core state the jobs share:
//   flags     per-lane v and first, set from the header words that LOADs read (INFER: header bit 0 = v,
//             bit 1 = first, lane 0; TRAIN_IN: field 1 bit 15 = v_t, per lane)
//   lane_en   lanes on (INFER lane 0, other commands all 8) and the entry's condition (first, not first, v)
//   exponent file   15 entries x 8 lanes x 16 bit (index 15 means per-element exponents, not in the file).
//             The job's operands a, b, d, d2 read it (ea..ed2 values, stable during the job); a job writes the
//             exponents of its results through ef_we (operand select, lanes), masked by lane_en
//   MAX registers   top and emin of the vector unit, taken from it when a MAX pass ends
//   reg_m, reg_e    the SF16 register an entry names (K_OBS, K_REW, CLIP, ALPHA, LRWD, C)
// One level of loops (the table has no nested loops). Per job: 2 cycles of control (fetch, start).
// ============================================================================================================
`timescale 1ns/1ps
module wm3_seq (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [2:0]    cmd,          // command code (spec 6): 1 INFER, 2 TRAIN_A, 3 TRAIN_B, 4 REFRESH
    output wire          busy,
    output reg           done,
    // the current job
    output reg           job_start,
    output reg  [145:0]  entry,
    output reg  [9:0]    var,
    output reg  [7:0]    lane_en,
    input  wire          job_done,
    // header words read by LOADs (flags)
    input  wire          hdr_we,
    input  wire [2:0]    hdr_lane,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [63:0]   hdr_word,     // INFER: bits 0, 1; TRAIN_IN: bit 31
    /* verilator lint_on UNUSEDSIGNAL */
    // exponent file
    output wire [127:0]  ea_val,
    output wire [127:0]  eb_val,
    output wire [127:0]  ed_val,
    output wire [127:0]  ed2_val,
    input  wire          ef_we,
    input  wire [1:0]    ef_sel,       // operand written: 0 a, 1 b, 2 d, 3 d2
    input  wire [7:0]    ef_lanes,
    input  wire [127:0]  ef_val,
    // MAX registers of the vector unit
    input  wire          max_we,
    input  wire [191:0]  top_in,
    input  wire [191:0]  emin_in,
    output reg  [191:0]  top,
    output reg  [191:0]  emin,
    // SF16 registers ([15:0] M, [23:16] E)
    input  wire [23:0]   r_kobs,
    input  wire [23:0]   r_krew,
    input  wire [23:0]   r_clip,
    input  wire [23:0]   r_alpha,
    input  wire [23:0]   r_lrwd,
    input  wire [23:0]   r_c,
    output reg  signed [15:0] reg_m,
    output reg  signed [15:0] reg_e
);
    /* verilator lint_off UNUSEDPARAM */
    `include "wm3_step_defs.vh"
    /* verilator lint_on UNUSEDPARAM */

    localparam [1:0] S_IDLE = 2'd0, S_FETCH = 2'd1, S_EXEC = 2'd2, S_WAIT = 2'd3;
    reg [1:0]  st;
    reg [8:0]  pc;
    reg        infer, lrev;
    reg [9:0]  cnt;
    reg [7:0]  fv, ff;                     // flags v, first
    reg [15:0] ef [0:119];                 // exponent file: entry i, lane l at 8 i + l
    assign busy = st != S_IDLE;

    wire [145:0] rom;
    wm3_step_rom u_rom (.pc(pc), .entry(rom));

    wire [3:0] kind = entry[F_KIND_LSB +: F_KIND_W];
    wire [1:0] cond = entry[F_COND_LSB +: F_COND_W];
    wire [3:0] ea = entry[F_EA_LSB +: F_EA_W], eb = entry[F_EB_LSB +: F_EB_W];
    wire [3:0] ed = entry[F_ED_LSB +: F_ED_W], ed2 = entry[F_ED2_LSB +: F_ED2_W];
    wire [9:0] k = entry[F_K_LSB +: 10];
    wire [8:0] jmp = entry[F_JMP_LSB +: 9];

    // lanes of a job: lanes on, then the condition (CONDS: "", first, not_first, v)
    wire [7:0] on = infer ? 8'h01 : 8'hFF;
    wire [7:0] en_c = cond == 2'd1 ? on & ff : cond == 2'd2 ? on & ~ff : cond == 2'd3 ? on & fv : on;

    // exponent-file reads (index 15: none)
    function [127:0] rd;
        input [3:0] i;
        integer l;
        begin
            rd = 128'd0;
            for (l = 0; l < 8; l = l + 1)
                if (i != 4'd15) rd[16 * l +: 16] = ef[{i[3:0], 3'd0} + l[6:0]];
        end
    endfunction
    assign ea_val = rd(ea);
    assign eb_val = rd(eb);
    assign ed_val = rd(ed);
    assign ed2_val = rd(ed2);
    wire [3:0] wi = ef_sel == 2'd0 ? ea : ef_sel == 2'd1 ? eb : ef_sel == 2'd2 ? ed : ed2;

    always @(*) begin
        case (entry[F_REG_LSB +: F_REG_W])
            REG_K_OBS: {reg_e, reg_m} = {{8{r_kobs[23]}}, r_kobs};
            REG_K_REW: {reg_e, reg_m} = {{8{r_krew[23]}}, r_krew};
            REG_CLIP:  {reg_e, reg_m} = {{8{r_clip[23]}}, r_clip};
            REG_ALPHA: {reg_e, reg_m} = {{8{r_alpha[23]}}, r_alpha};
            REG_LRWD:  {reg_e, reg_m} = {{8{r_lrwd[23]}}, r_lrwd};
            REG_C:     {reg_e, reg_m} = {{8{r_c[23]}}, r_c};
            default:   {reg_e, reg_m} = 32'd0;
        endcase
    end

    integer l;
    always @(posedge clk) begin                          // exponent file (no reset: written before read)
        if (ef_we && wi != 4'd15)
            for (l = 0; l < 8; l = l + 1)
                if (ef_lanes[l] && lane_en[l]) ef[{wi, 3'd0} + l[6:0]] <= ef_val[16 * l +: 16];
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; done <= 1'b0; job_start <= 1'b0; pc <= 9'd0; entry <= 146'd0; var <= 10'd0;
            lane_en <= 8'd0; cnt <= 10'd0; lrev <= 1'b0; infer <= 1'b0; fv <= 8'd0; ff <= 8'd0;
            top <= 192'd0; emin <= 192'd0;
        end else begin
            done <= 1'b0;
            job_start <= 1'b0;
            if (max_we) begin top <= top_in; emin <= emin_in; end
            if (hdr_we) begin
                if (infer) begin fv[0] <= hdr_word[0]; ff[0] <= hdr_word[1]; end
                else fv[hdr_lane] <= hdr_word[31];
            end
            case (st)
                S_IDLE: if (start) begin
                    pc <= cmd == 3'd1 ? PC_INFER : cmd == 3'd2 ? PC_TRAIN_A : cmd == 3'd3 ? PC_TRAIN_B : PC_REFRESH;
                    infer <= cmd == 3'd1; fv <= 8'd0; ff <= 8'd0; var <= 10'd0;
                    top <= 192'd0; emin <= 192'd0;
                    st <= S_FETCH;
                end
                S_FETCH: begin entry <= rom; st <= S_EXEC; end
                S_EXEC: begin
                    case (kind)
                        K_END: begin st <= S_IDLE; done <= 1'b1; end
                        K_LOOP: begin
                            cnt <= k - 10'd1; lrev <= entry[F_REV_LSB];
                            var <= entry[F_REV_LSB] ? k - 10'd1 : 10'd0;
                            pc <= pc + 9'd1; st <= S_FETCH;
                        end
                        K_ENDLOOP: begin
                            if (cnt != 10'd0) begin
                                cnt <= cnt - 10'd1; var <= lrev ? var - 10'd1 : var + 10'd1; pc <= jmp;
                            end else begin pc <= pc + 9'd1; var <= 10'd0; end    // after the loop: no variable
                            st <= S_FETCH;
                        end
                        default: begin lane_en <= en_c; job_start <= 1'b1; st <= S_WAIT; end
                    endcase
                end
                S_WAIT: if (job_done) begin pc <= pc + 9'd1; st <= S_FETCH; end
                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
