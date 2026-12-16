// DMA unit (phase 7, spec 6.2 receive / send): one dma_desc_t per start. Moves a little-endian byte stream between
// FIFO_IN / a stage slot (in) or FIFO_OUT (out) and the lane memory, exponent memory, weight memory, tensor exponent
// table or the system registers. One element (or exponent byte, or 32-bit value) per cycle at most.
//
// Input stream: 32-bit words are appended to an 8-byte queue; the unit fetches exactly ceil(bytes / 4) words of
// the instruction (bytes from the descriptor), so the rest of the last word is dropped and the next instruction
// starts at a word boundary. Output stream: bytes are packed into words; the last word is zero-padded.
// Walk order (VEC, EXP, Q32): lane, vector, element; TEN: exponent byte, then row-major elements.
module wm_dma
#(
  parameter integer LDEPTH = 1024,
  parameter integer WDEPTH = 16384,
  parameter integer SDEPTH = 4608        // 32-bit words per stage slot
) (
  input wire clk,
  input wire rst_n,
  input wire start,
  input wire [109:0] desc,
  input wire [7:0] arg0,
  input wire [15:0] arg1,
  input wire abort,
  output wire busy,
  output reg done,
  // FIFO_IN (head word) and FIFO_OUT
  input wire fi_valid,
  input wire [31:0] fi_data,
  output reg fi_pop,
  input wire fo_ready,
  output reg fo_push,
  output reg [31:0] fo_data,
  // stage memory read (one cycle latency)
  output reg st_re,
  output reg st_slot,
  output reg [$clog2(SDEPTH)-1:0] st_raddr,
  input wire [31:0] st_rdata,
  // lane memory (one cycle read latency) and exponent memory
  output reg lm_re,
  output reg [$clog2(LDEPTH)-1:0] lm_raddr,
  input wire [2047:0] lm_rdata,
  output reg lm_we,
  output reg [2:0] lm_wlane,
  output reg [$clog2(LDEPTH)-1:0] lm_waddr,
  output reg [255:0] lm_wdata,
  input wire [((8 * LDEPTH) * 24) - 1:0] expf,
  output reg ex_we,
  output reg [2:0] ex_lane,
  output reg [$clog2(LDEPTH)-1:0] ex_addr,
  output reg signed [24-1:0] ex_wdata,
  // weight memory row port (one cycle read latency) and tensor exponent table
  output reg w_re,
  output reg [$clog2(WDEPTH)-1:0] w_raddr,
  output reg [3:0] w_rot,
  input wire [255:0] w_rdata,
  output reg w_we,
  output reg [$clog2(WDEPTH)-1:0] w_waddr,
  output reg [3:0] w_wrot,
  output reg [255:0] w_wdata,
  input wire [1535:0] texp,
  output reg tx_we,
  output reg [5:0] tx_idx,
  output reg signed [24-1:0] tx_data,
  // system registers
  output reg rw_we,
  output reg [5:0] rw_idx,
  output reg [31:0] rw_data,
  output reg [5:0] rr_idx,
  input wire [31:0] rr_data,
  // AdamW state (optimizer unit): per-tensor header and 16-byte block halves (one cycle read latency)
  output reg ah_we,
  output reg ah_sel,
  output reg [5:0] ah_ti,
  output reg [31:0] ah_wdata,
  input wire [63:0] ah_rdata,
  output reg am_we,
  output reg am_half,
  output reg [$clog2(WDEPTH)-1:0] am_addr,
  output reg [127:0] am_wdata,
  output reg am_re,
  input wire [255:0] am_rq
);
  `define WM_IN_MODULE
  `include "wm_pkg.v"
  `undef WM_IN_MODULE
  localparam integer LA = $clog2(LDEPTH);
  localparam integer WA = $clog2(WDEPTH);
  localparam integer SA = $clog2(SDEPTH);

  // Explicit width and signedness of intermediate results.
  function automatic [3:0] to_u4(input [3:0] value);
    to_u4 = value;
  endfunction
  function automatic [LA-1:0] to_uLA(input [LA-1:0] value);
    to_uLA = value;
  endfunction
  function automatic [WA-1:0] to_uWA(input [WA-1:0] value);
    to_uWA = value;
  endfunction
  function automatic [31:0] to_u32(input [31:0] value);
    to_u32 = value;
  endfunction
  function automatic [2:0] to_u3(input [2:0] value);
    to_u3 = value;
  endfunction
  function automatic [15:0] to_u16(input [15:0] value);
    to_u16 = value;
  endfunction
  function automatic signed [23:0] to_s24(input signed [23:0] value);
    to_s24 = value;
  endfunction
  function automatic [5:0] to_u6(input [5:0] value);
    to_u6 = value;
  endfunction
  function automatic signed [3:0] to_s4(input signed [3:0] value);
    to_s4 = value;
  endfunction
  function automatic [SA-1:0] to_uSA(input [SA-1:0] value);
    to_uSA = value;
  endfunction
  function automatic signed [31:0] to_s32(input signed [31:0] value);
    to_s32 = value;
  endfunction
  function automatic [63:0] to_u64(input [63:0] value);
    to_u64 = value;
  endfunction
  function automatic [19:0] to_u20(input [19:0] value);
    to_u20 = value;
  endfunction

  localparam [2:0] S_IDLE = 3'd0, S_RUN = 3'd1, S_RD = 3'd2, S_RD2 = 3'd3, S_WR2 = 3'd4,
                     S_FLUSH = 3'd5;
  reg [2:0] st;
  reg [109:0] d;
  assign busy = (st != S_IDLE);

  // ---------------------------------------------------------------- walk state
  reg [3:0] nl;
  reg [6:0] nv;
  reg [2:0] l;
  reg [6:0] v;
  reg [15:0] i;                      // element (VEC, Q32, REG) or flat tensor index (TEN)
  reg [9:0] r, c;                   // TEN row, column
  reg [9:0] rows_e, cols_e;         // TEN walk shape (bias: ceil(n / 16) x 16)
  reg [15:0] tot;                    // TEN elements
  reg [1:0] ph;                     // 0 exponent before, 1 elements, 2 exponent after, 3 pad
  reg rv;                     // out: read buffer holds the current word
  reg signed [15:0] wb[0:15];
  reg [255:0] wb2;
  reg signed [15:0] rb[0:15], rb2[0:15];
  reg [LA-1:0] av;                   // current vector address
  reg [19:0] wtot, wcnt;             // in: words of the instruction, words fetched
  reg [LA-1:0] wa_q;                 // Q32 split: lo word address and lane of the pending second write
  reg [2:0] l_q;
  reg wr2_fin;                // the pending second write is the last one

  // ---------------------------------------------------------------- byte queues
  reg [63:0] bq; reg [3:0] bn;     // in
  reg [63:0] ob; reg [3:0] on_;    // out
  reg spend;                  // stage read in flight
  reg [2:0] take, give;
  reg [31:0] gv;                     // bytes given (low first)

  // current item
  reg it_last_el, it_word_end, fire, need_rd;
  reg [2:0] nb;                     // bytes of the item
  reg [3:0] pos;                    // element position in its word
  reg [LA-1:0] wa;                   // word address of the current element
  reg [WA-1:0] twa;                  // TEN tile-row address
  reg [WA-1:0] gba;                  // ADM gradient-block address
  reg [9:0] nbk;                  // ADM blocks per row
  always @* begin : calc_1
    reg is_exp;
    is_exp = 1'b0;
    nb = 3'd2; pos = to_u4(i); wa = av + to_uLA(i >> 4);
    twa = to_uWA(d[`WM_DMA_DESC_W_BASE]) + to_uWA(to_u32(c >> 4) * to_u32(rows_e)) + to_uWA(r);
    gba = to_uWA(d[`WM_DMA_DESC_W_BASE]) + to_uWA(to_u32(r) * to_u32(nbk)) + to_uWA(c >> 4);
    case (d[`WM_DMA_DESC_KIND])
      DK_VEC: begin
        is_exp = (ph == 2'd0) || (ph == 2'd2);
        nb = (ph == 2'd0 && d[`WM_DMA_DESC_EXPM] == 2'd3) ? 3'd0 : (is_exp ? 3'd1 : ((ph == 2'd3) ? to_u3(d[`WM_DMA_DESC_PAD]) : 3'd2));
      end
      DK_EXP: begin nb = 3'd1; is_exp = 1'b1; end
      DK_Q32: begin
        nb = 3'd4;
        if (d[`WM_DMA_DESC_HOFF] == 0) begin pos = to_u4({i[2:0], 1'b0}); wa = av + to_uLA(i >> 3); end
      end
      DK_TEN: begin nb = (ph == 2'd0) ? 3'd1 : 3'd2; pos = to_u4(c); end
      DK_REG, DK_AHD: nb = 3'd4;
      DK_ADM: begin nb = 3'd1; pos = to_u4(c); end
      default: ;
    endcase
    it_last_el  = (d[`WM_DMA_DESC_KIND] == DK_TEN || d[`WM_DMA_DESC_KIND] == DK_ADM) ? (i == tot - 1'b1) : (i == to_u16(d[`WM_DMA_DESC_N]) - 1'b1);
    it_word_end = (d[`WM_DMA_DESC_KIND] == DK_TEN || d[`WM_DMA_DESC_KIND] == DK_ADM) ? (c[3:0] == 4'hF || c == cols_e - 1'b1 || it_last_el)
                : ((d[`WM_DMA_DESC_KIND] == DK_Q32 && d[`WM_DMA_DESC_HOFF] == 0) ? (pos == 4'd14 || it_last_el) : (pos == 4'hF || it_last_el));
    // out: element items need the word in the read buffer
    need_rd = d[`WM_DMA_DESC_DIR] && !rv && ((d[`WM_DMA_DESC_KIND] == DK_VEC && ph == 2'd1) || d[`WM_DMA_DESC_KIND] == DK_Q32 || (d[`WM_DMA_DESC_KIND] == DK_TEN && ph == 2'd1)
                               || d[`WM_DMA_DESC_KIND] == DK_ADM);
    if (d[`WM_DMA_DESC_DIR]) fire = (st == S_RUN) && !need_rd && (on_ <= 4'd4);
    else       fire = (st == S_RUN) && (bn >= to_u4(nb));
    take = (!d[`WM_DMA_DESC_DIR] && fire) ? nb : 3'd0;
    give = ( d[`WM_DMA_DESC_DIR] && fire) ? nb : 3'd0;
  end

  // values of the item (in: from the byte queue; out: to the byte queue)
  wire signed [15:0] m16;
  wire signed [7:0] b8;
  wire [31:0] w32;
  assign m16 = $signed(bq[15:0]);
  assign b8  = $signed(bq[7:0]);
  assign w32 = bq[31:0];
  always @* begin
    gv = 0;
    case (d[`WM_DMA_DESC_KIND])
      DK_VEC: if (ph == 2'd1) gv = to_u32($unsigned(rb[pos])); else if (ph != 2'd3) gv = to_u32(expf[24*((l)*LDEPTH + (av)) +: 8]);
      DK_EXP: gv = to_u32(expf[24*((l)*LDEPTH + (av)) +: 8]);
      DK_Q32: gv = (d[`WM_DMA_DESC_HOFF] == 0) ? {rb[pos], rb[pos + 1'b1]} : {rb[pos], rb2[pos]};
      DK_TEN: gv = (ph == 2'd0) ? to_u32(texp[24*(d[`WM_DMA_DESC_TI]) +: 8]) : to_u32($unsigned(rb[pos]));
      DK_REG: gv = rr_data;
      DK_AHD: gv = ah_rdata[32*(i[0]) +: 32];
      DK_ADM: gv = to_u32(rb[pos][7:0]);
      default: ;
    endcase
  end

  // ---------------------------------------------------------------- memory ports
  always @* begin : loop_e_2
    integer e;
    reg [255:0] wn;
    for (e = 0; e < 16; e = e + 1) wn[16*e +: 16] = wb[e];
    if (d[`WM_DMA_DESC_KIND] == DK_Q32) begin
      wn[16*pos +: 16] = $signed(w32[31:16]);
      if (d[`WM_DMA_DESC_HOFF] == 0) wn[16*(pos + 1'b1) +: 16] = $signed(w32[15:0]);
    end else wn[16*pos +: 16] = m16;
    // reads
    lm_re = 1'b0; lm_raddr = wa;
    w_re = 1'b0; w_raddr = twa; w_rot = r[3:0];
    am_re = 1'b0; am_addr = gba;
    if (st == S_RUN && need_rd) begin
      if (d[`WM_DMA_DESC_KIND] == DK_TEN) w_re = 1'b1;
      else if (d[`WM_DMA_DESC_KIND] == DK_ADM) am_re = 1'b1;
      else lm_re = 1'b1;
    end
    if (st == S_RD && d[`WM_DMA_DESC_KIND] == DK_Q32 && d[`WM_DMA_DESC_HOFF] != 0) begin lm_re = 1'b1; lm_raddr = wa + to_uLA(d[`WM_DMA_DESC_HOFF]); end
    // writes
    lm_we = 1'b0; lm_wlane = l; lm_waddr = wa; lm_wdata = wn;
    if (!d[`WM_DMA_DESC_DIR] && fire && it_word_end && (d[`WM_DMA_DESC_KIND] == DK_VEC && ph == 2'd1 || d[`WM_DMA_DESC_KIND] == DK_Q32)) lm_we = 1'b1;
    if (st == S_WR2) begin lm_we = 1'b1; lm_wlane = l_q; lm_waddr = wa_q + to_uLA(d[`WM_DMA_DESC_HOFF]); lm_wdata = wb2; end
    ex_we = !d[`WM_DMA_DESC_DIR] && fire && (d[`WM_DMA_DESC_KIND] == DK_EXP || (d[`WM_DMA_DESC_KIND] == DK_VEC && (ph == 2'd0 || ph == 2'd2)));
    ex_lane = l; ex_addr = av; ex_wdata = (d[`WM_DMA_DESC_EXPM] == 2'd3) ? to_s24($signed(d[`WM_DMA_DESC_TI])) : to_s24(b8);
    w_we = !d[`WM_DMA_DESC_DIR] && fire && d[`WM_DMA_DESC_KIND] == DK_TEN && ph == 2'd1 && it_word_end;
    w_waddr = twa; w_wrot = r[3:0]; w_wdata = wn;
    tx_we = !d[`WM_DMA_DESC_DIR] && fire && d[`WM_DMA_DESC_KIND] == DK_TEN && ph == 2'd0;
    tx_idx = d[`WM_DMA_DESC_TI]; tx_data = to_s24(b8);
    rw_we = !d[`WM_DMA_DESC_DIR] && fire && d[`WM_DMA_DESC_KIND] == DK_REG;
    rw_idx = to_u6(d[`WM_DMA_DESC_ADDR]) + to_u6(i); rw_data = w32;
    rr_idx = to_u6(d[`WM_DMA_DESC_ADDR]) + to_u6(i);
    ah_we = !d[`WM_DMA_DESC_DIR] && fire && d[`WM_DMA_DESC_KIND] == DK_AHD;
    ah_sel = i[0]; ah_ti = d[`WM_DMA_DESC_TI]; ah_wdata = w32;
    am_we = !d[`WM_DMA_DESC_DIR] && fire && d[`WM_DMA_DESC_KIND] == DK_ADM && it_word_end;
    am_half = d[47];
    for (e = 0; e < 16; e = e + 1) am_wdata[8*e +: 8] = (to_s4(e) == pos) ? bq[7:0] : wb[e][7:0];
    // input word fetch
    fi_pop = 1'b0; st_re = 1'b0; st_slot = arg0[0]; st_raddr = to_uSA(d[`WM_DMA_DESC_SOFF]) + to_uSA(wcnt);
    if (st != S_IDLE && st != S_FLUSH && !d[`WM_DMA_DESC_DIR] && wcnt < wtot && bn - to_u4(take) <= 4'd4) begin
      if (d[`WM_DMA_DESC_STAGE]) st_re = !spend;
      else         fi_pop = fi_valid;
    end
    fo_push = (on_ >= 4'd4) && fo_ready;
    fo_data = ob[31:0];
  end

  // ---------------------------------------------------------------- control
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0; bn <= 0; on_ <= 0; spend <= 1'b0;
    end else begin
      done <= 1'b0;
      // input queue: consume, then append a fetched word
      begin : calc_3
        reg [63:0] q;
        reg [3:0] n;
        q = bq >> (8 * to_s32(take));
        n = bn - to_u4(take);
        if (fi_pop || (spend)) begin
          q = q | (to_u64(fi_pop ? fi_data : st_rdata) << (8 * to_s32(n)));
          n = n + 4'd4;
        end
        bq <= q; bn <= n;
        spend <= st_re;
        if (fi_pop || st_re) wcnt <= wcnt + 1'b1;
      end
      // output queue: append given bytes, then push a full word
      begin : calc_4
        reg [63:0] q;
        reg [3:0] n;
        q = ob; n = on_;
        if (fo_push) begin q = q >> 32; n = n - 4'd4; end
        if (give != 0) begin
          q = q | ((to_u64(gv) & ((64'd1 << (8 * to_s32(give))) - 1'b1)) << (8 * to_s32(n)));
          n = n + to_u4(give);
        end
        ob <= q; on_ <= n;
      end
      case (st)
        S_IDLE: if (start) begin : loop_e_5
          integer e;
          reg [3:0] nl_; reg [6:0] nv_;
          reg [31:0] per, bytes;
          nl_ = desc[`WM_DMA_DESC_NL_ARG] ? arg0[3:0] : desc[`WM_DMA_DESC_NL];
          nv_ = desc[`WM_DMA_DESC_NV_ARG] ? arg1[6:0] : desc[`WM_DMA_DESC_NV];
          d <= desc; nl <= nl_; nv <= nv_;
          l <= 0; v <= 0; i <= 0; r <= 0; c <= 0; rv <= 1'b0; av <= desc[`WM_DMA_DESC_ADDR];
          for (e = 0; e < 16; e = e + 1) begin wb[e] <= 0; wb2[16*e +: 16] <= 0; end
          nbk    <= (desc[`WM_DMA_DESC_COLS] + 10'd15) >> 4;
          rows_e <= desc[`WM_DMA_DESC_BIAS] ? (desc[`WM_DMA_DESC_N] + 10'd15) >> 4 : desc[`WM_DMA_DESC_ROWS];
          cols_e <= desc[`WM_DMA_DESC_BIAS] ? 10'd16 : desc[`WM_DMA_DESC_COLS];
          tot    <= desc[`WM_DMA_DESC_BIAS] ? to_u16(desc[`WM_DMA_DESC_N]) : to_u16(to_u32(desc[`WM_DMA_DESC_ROWS]) * to_u32(desc[`WM_DMA_DESC_COLS]));
          case (desc[`WM_DMA_DESC_KIND])
            DK_VEC: per = to_u32(desc[`WM_DMA_DESC_N]) * 2 + ((desc[`WM_DMA_DESC_EXPM] == 2'd1 || desc[`WM_DMA_DESC_EXPM] == 2'd2) ? 1 : 0) + to_u32(desc[`WM_DMA_DESC_PAD]);
            DK_EXP: per = 1;
            DK_Q32: per = to_u32(desc[`WM_DMA_DESC_N]) * 4;
            default: per = 0;
          endcase
          case (desc[`WM_DMA_DESC_KIND])
            DK_TEN: bytes = 1 + 2 * (desc[`WM_DMA_DESC_BIAS] ? to_u32(desc[`WM_DMA_DESC_N]) : to_u32(desc[`WM_DMA_DESC_ROWS]) * to_u32(desc[`WM_DMA_DESC_COLS]));
            DK_REG, DK_AHD: bytes = 4 * to_u32(desc[`WM_DMA_DESC_N]);
            DK_ADM: bytes = to_u32(desc[`WM_DMA_DESC_ROWS]) * to_u32(desc[`WM_DMA_DESC_COLS]);
            default: bytes = per * to_u32(nl_) * to_u32(nv_);
          endcase
          wtot <= to_u20((bytes + 3) >> 2); wcnt <= 0;
          ph <= (desc[`WM_DMA_DESC_KIND] == DK_TEN || (desc[`WM_DMA_DESC_KIND] == DK_VEC && desc[47])) ? 2'd0 : 2'd1;
          st <= S_RUN;
        end
        S_RUN: begin
          if (need_rd) st <= S_RD;
          if (fire) begin : calc_6
            reg adv_vec;                             // vector finished
            adv_vec = 1'b0;
            if (d[`WM_DMA_DESC_KIND] == DK_VEC || d[`WM_DMA_DESC_KIND] == DK_Q32) begin
              if (ph == 2'd1) begin
                if (!d[`WM_DMA_DESC_DIR]) begin
                  if (d[`WM_DMA_DESC_KIND] == DK_Q32) begin
                    wb[pos] <= $signed(w32[31:16]);
                    if (d[`WM_DMA_DESC_HOFF] == 0) wb[pos + 1'b1] <= $signed(w32[15:0]); else wb2[16*pos +: 16] <= $signed(w32[15:0]);
                  end else wb[pos] <= m16;
                  if (it_word_end) begin : loop_e_7
                    integer e;
                    for (e = 0; e < 16; e = e + 1) wb[e] <= 0;
                    if (d[`WM_DMA_DESC_KIND] == DK_Q32 && d[`WM_DMA_DESC_HOFF] != 0) begin st <= S_WR2; wa_q <= wa; l_q <= l; wr2_fin <= 1'b0; end
                  end
                end
                if (it_word_end) rv <= 1'b0;
                if (it_last_el) begin
                  i <= 0;
                  if (d[`WM_DMA_DESC_KIND] == DK_VEC && d[`WM_DMA_DESC_EXPM] == 2'd2) ph <= 2'd2;
                  else if (d[`WM_DMA_DESC_KIND] == DK_VEC && d[`WM_DMA_DESC_PAD] != 0) ph <= 2'd3;
                  else adv_vec = 1'b1;
                end else i <= i + 1'b1;
              end else if (ph == 2'd0) ph <= 2'd1;
              else if (ph == 2'd2) begin if (d[`WM_DMA_DESC_PAD] != 0) ph <= 2'd3; else adv_vec = 1'b1; end
              else adv_vec = 1'b1;
            end else if (d[`WM_DMA_DESC_KIND] == DK_EXP) adv_vec = 1'b1;
            else if (d[`WM_DMA_DESC_KIND] == DK_REG || d[`WM_DMA_DESC_KIND] == DK_AHD) begin
              if (it_last_el) st <= S_FLUSH; else i <= i + 1'b1;
            end else begin                               // DK_TEN, DK_ADM
              if (ph == 2'd0) ph <= 2'd1;
              else begin
                if (!d[`WM_DMA_DESC_DIR]) begin : loop_e_8
                  integer e;
                  wb[pos] <= (d[`WM_DMA_DESC_KIND] == DK_ADM) ? to_u16(bq[7:0]) : m16;
                  if (it_word_end) for (e = 0; e < 16; e = e + 1) wb[e] <= 0;
                end
                if (it_word_end) rv <= 1'b0;
                if (it_last_el) st <= S_FLUSH;
                else begin
                  i <= i + 1'b1;
                  if (c == cols_e - 1'b1) begin c <= 0; r <= r + 1'b1; end
                  else c <= c + 1'b1;
                end
              end
            end
            if (adv_vec) begin
              ph <= (d[`WM_DMA_DESC_KIND] == DK_VEC && d[47]) ? 2'd0 : 2'd1;
              rv <= 1'b0;
              if (v == nv - 1'b1) begin
                v <= 0; av <= d[`WM_DMA_DESC_ADDR];
                if (l == to_u3(nl - 1'b1)) begin
                  if (d[`WM_DMA_DESC_KIND] == DK_Q32 && d[`WM_DMA_DESC_HOFF] != 0 && !d[`WM_DMA_DESC_DIR]) wr2_fin <= 1'b1;   // lo word still to write
                  else st <= S_FLUSH;
                end
                else l <= l + 1'b1;
              end else begin
                v <= v + 1'b1; av <= av + d[`WM_DMA_DESC_VS];
              end
            end
          end
        end
        S_RD: begin : loop_e_9
          integer e;
          for (e = 0; e < 16; e = e + 1)
            rb[e] <= (d[`WM_DMA_DESC_KIND] == DK_TEN) ? $signed(w_rdata[16*e +: 16])
                   : (d[`WM_DMA_DESC_KIND] == DK_ADM) ? to_u16(am_rq[(d[47] ? 128 : 0) + 8 * e +: 8]) : $signed(lm_rdata[16*((l)*16 + (e)) +: 16]);
          if (d[`WM_DMA_DESC_KIND] == DK_Q32 && d[`WM_DMA_DESC_HOFF] != 0) st <= S_RD2;
          else begin rv <= 1'b1; st <= S_RUN; end
        end
        S_RD2: begin : loop_e_10
          integer e;
          for (e = 0; e < 16; e = e + 1) rb2[e] <= $signed(lm_rdata[16*((l)*16 + (e)) +: 16]);
          rv <= 1'b1; st <= S_RUN;
        end
        S_WR2: begin : loop_e_11
          integer e;
          for (e = 0; e < 16; e = e + 1) wb2[16*e +: 16] <= 0;
          st <= wr2_fin ? S_FLUSH : S_RUN;
        end
        S_FLUSH: begin
          // in: drop the rest of the last word; out: pad and push the last word
          if (!d[`WM_DMA_DESC_DIR]) begin
            if (wcnt == wtot && !spend) begin bn <= 0; st <= S_IDLE; done <= 1'b1; end
          end else if (on_ == 0) begin st <= S_IDLE; done <= 1'b1; end
          else if (on_ < 4'd4 && !fo_push) on_ <= 4'd4;
        end
        default: st <= S_IDLE;
      endcase
      if (abort) begin st <= S_IDLE; bn <= 0; on_ <= 0; spend <= 1'b0; end
    end
  end
endmodule
