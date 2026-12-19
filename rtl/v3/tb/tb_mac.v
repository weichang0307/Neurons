// tb_mac: replays build/vec/mac_stim.hex cycle by cycle into wm3_mac and checks every drained row against
// build/vec/mac_exp.hex (both written by scripts/gen_mac_vectors.py).
`timescale 1ns/1ps
`ifndef VEC
  `define VEC "build/vec"
`endif
module tb_mac;
    localparam integer MAXC = 8192, MAXO = 1024;

    reg clk = 1'b0, rst_n = 1'b0;
    always #2.5 clk = ~clk;                      // 200 MHz

    reg [1023:0] stim [0:MAXC-1];
    reg [639:0]  expv [0:MAXO-1];
    reg [31:0]   meta [0:1];

    reg [1023:0] w;
    wire [639:0] out_data;
    wire         out_valid;

    wm3_mac dut (
        .clk(clk), .rst_n(rst_n),
        .in_valid(w[0]), .outer(w[1]), .last(w[2]), .acc_sel(w[6:3]), .shift(w[12:7]), .lane_en(w[20:13]),
        .init_valid(w[21]), .init_sel(w[25:22]), .clr_valid(w[26]),
        .drain_valid(w[27]), .drain_sel(w[31:28]),
        .a_in(w[63:32]), .b_in(w[319:64]), .init_data(w[959:320]),
        .out_valid(out_valid), .out_data(out_data));

    integer ncyc, nout, t, k, j, nerr, ncheck;

    initial begin
        $readmemh({`VEC, "/mac_meta.hex"}, meta);
        $readmemh({`VEC, "/mac_stim.hex"}, stim);
        $readmemh({`VEC, "/mac_exp.hex"}, expv);
        ncyc = meta[0]; nout = meta[1];
        w = 1024'd0; k = 0; nerr = 0; ncheck = 0;
        repeat (3) @(posedge clk);
        #1 rst_n = 1'b1;
        for (t = 0; t < ncyc + 2; t = t + 1) begin
            @(negedge clk);
            w = (t < ncyc) ? stim[t] : 1024'd0;
        end
        @(posedge clk); #1;
        if (k != nout) begin
            $display("FAIL mac: %0d drained rows, expected %0d", k, nout);
            nerr = nerr + 1;
        end
        if (nerr == 0) $display("PASS mac %0d rows, %0d values, %0d cycles", k, ncheck, ncyc);
        else           $display("FAIL mac %0d of %0d values wrong", nerr, ncheck);
        $finish;
    end

    // check drained rows as they come out
    always @(posedge clk) begin
        #1;
        if (rst_n && out_valid) begin
            for (j = 0; j < 16; j = j + 1) begin
                ncheck = ncheck + 1;
                if (out_data[40*j +: 40] !== expv[k][40*j +: 40]) begin
                    nerr = nerr + 1;
                    if (nerr <= 10)
                        $display("MISMATCH row %0d col %0d: got %h exp %h", k, j, out_data[40*j +: 40],
                                 expv[k][40*j +: 40]);
                end
            end
            k = k + 1;
        end
    end
endmodule
